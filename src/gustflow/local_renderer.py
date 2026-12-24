from contextlib import contextmanager
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
import torch
from .cuda_backend import _cupy_view, _require_cuda_float32

@lru_cache(None)
def kernels():
    import cupy as cp
    names = ('tile_candidates', 'tile_basis_forward', 'tile_basis_backward', 'tile_weight_backward', 'gather_tile_weights', 'tile_layout')
    module = cp.RawModule(code=Path(__file__).with_name('local_kernels.cu').read_text(), options=('--std=c++14', '--use_fast_math'), name_expressions=names)
    return (cp, *(module.get_function(n) for n in names))

def launch(kernel, blocks, threads, tensors, integers):
    cp = kernels()[0]
    device = tensors[0].device
    with cp.cuda.Device(device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
        kernel((blocks,), (threads,), tuple((_cupy_view(cp, t) for t in tensors)) + tuple((np.int32(v) for v in integers)))

class LocalBasis(torch.autograd.Function):

    @staticmethod
    def forward(ctx, xyz, valid, ids, counts, inverse, centers, scales, rotation, width):
        _require_cuda_float32(xyz, centers, scales, rotation)
        tiles, voxels = valid.shape
        n = centers.shape[0]
        basis = centers.new_empty((tiles, width, voxels))
        launch(kernels()[2], min((basis.numel() + 255) // 256, 65535), 256, (xyz, valid, ids, counts, centers, scales, rotation, basis), (tiles, width, ids.shape[1], voxels))
        ctx.save_for_backward(xyz, valid, inverse, counts, centers, scales, rotation, basis)
        return basis

    @staticmethod
    def backward(ctx, upstream):
        xyz, valid, inverse, counts, centers, scales, rotation, basis = ctx.saved_tensors
        gc, gs, gr = (torch.zeros_like(t) for t in (centers, scales, rotation))
        tiles, width, voxels = basis.shape
        launch(kernels()[3], centers.shape[0], 256, (xyz, valid, inverse, centers, scales, rotation, basis, upstream.contiguous(), gc, gs, gr), (width, centers.shape[0], voxels, tiles))
        return (None, None, None, None, None, gc, gs, gr, None)

class LocalWeights(torch.autograd.Function):

    @staticmethod
    def forward(ctx, weights, gather_ids, inverse, tiles, width):
        n = weights.shape[-1]
        ctx.save_for_backward(inverse)
        ctx.shape, ctx.tiles, ctx.width = (weights.shape, tiles, width)
        output = weights.new_empty(tiles, weights.shape[0] * weights.shape[1], width)
        launch(kernels()[5], min((output.numel() + 255) // 256, 65535), 256, (weights.contiguous(), gather_ids, output), (tiles, output.shape[1], width, n, gather_ids.shape[1]))
        return output

    @staticmethod
    def backward(ctx, upstream):
        inverse, = ctx.saved_tensors
        channels, frames, n = ctx.shape
        gradient = upstream.new_empty(channels, frames, n)
        launch(kernels()[4], n, 256, (upstream.transpose(1, 2).contiguous(), inverse, gradient), (ctx.tiles, ctx.width, channels * frames, n))
        return (gradient, None, None, None, None)

class TileLayout(torch.autograd.Function):

    @staticmethod
    def forward(ctx, voxel_ids, order, voxels, *groups):
        dimensions, size = groups[0].shape[1:]
        output = groups[0].new_empty(dimensions, voxels)
        ctx.save_for_backward(voxel_ids, order)
        ctx.shapes = [g.shape for g in groups]
        ctx.voxels = voxels
        offset = 0
        for group in groups:
            launch(kernels()[6], min((group.numel() + 255) // 256, 65535), 256, (group.contiguous(), voxel_ids, order, output), (group.shape[0], dimensions, size, voxels, offset, 0))
            offset += group.shape[0]
        return output

    @staticmethod
    def backward(ctx, upstream):
        voxel_ids, order = ctx.saved_tensors
        upstream = upstream.contiguous()
        gradients = []
        offset = 0
        for shape in ctx.shapes:
            gradient = upstream.new_empty(shape)
            launch(kernels()[6], min((gradient.numel() + 255) // 256, 65535), 256, (upstream, voxel_ids, order, gradient), (*shape, ctx.voxels, offset, 1))
            gradients.append(gradient)
            offset += shape[0]
        return (None, None, None, *gradients)

class LocalGaussianRenderer(torch.nn.Module):

    def __init__(self, shape, coords):
        super().__init__()
        self.shape = tuple(shape)
        self.tile_shape = (8, 8, 4)
        self.grid = tuple(((n + b - 1) // b for n, b in zip(shape, self.tile_shape)))
        axes = [torch.arange(n, device=coords.device) for n in self.grid]
        tiles = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        axes = [torch.arange(n, device=coords.device) for n in self.tile_shape]
        local = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        indices = tiles[:, None, :] * torch.tensor(self.tile_shape, device=coords.device) + local[None]
        valid = (indices < torch.tensor(shape, device=coords.device)).all(-1)
        clamped = torch.minimum(indices, torch.tensor(shape, device=coords.device) - 1)
        flat = (clamped[..., 0] * shape[1] + clamped[..., 1]) * shape[2] + clamped[..., 2]
        xyz = coords[flat].contiguous()
        self.register_buffer('xyz', xyz, persistent=False)
        self.register_buffer('valid', valid.int().contiguous(), persistent=False)
        self.register_buffer('lo', xyz.amin(1).contiguous(), persistent=False)
        self.register_buffer('hi', xyz.amax(1).contiguous(), persistent=False)
        self.register_buffer('voxel_ids', torch.where(valid, flat, -1).int().contiguous(), persistent=False)
        self.last_width = 0

    def forward(self, centers, scales, rotation, weights):
        centers, scales, rotation = (x.contiguous() for x in (centers, scales, rotation))
        n, tiles = (centers.shape[0], self.valid.shape[0])
        with torch.no_grad():
            extents = 4.0 * (rotation.square() * scales.square()[:, None, :]).sum(-1).sqrt()
            ids = torch.zeros((tiles, n), device=centers.device, dtype=torch.int32)
            counts = torch.empty(tiles, device=centers.device, dtype=torch.int32)
            inverse = torch.full((n, tiles), -1, device=centers.device, dtype=torch.int32)
            launch(kernels()[1], tiles, 256, (self.lo, self.hi, centers, extents, ids, counts, inverse), (n, tiles))
            order = torch.argsort(counts, stable=True)
            boundaries = [i * tiles // min(4, tiles) for i in range(min(4, tiles) + 1)]
            endpoints = torch.tensor([b - 1 for b in boundaries[1:]], device=centers.device)
            widths = [max(1, int(x)) for x in counts[order[endpoints]].cpu().tolist()]
            widths = [min(n, (w + 63) // 64 * 64) for w in widths]
            self.last_width = max(widths)
        outputs = []
        for group, width in enumerate(widths):
            selected = order[boundaries[group]:boundaries[group + 1]]
            xyz, valid = (self.xyz[selected], self.valid[selected])
            group_ids, group_counts, reverse = (ids[selected], counts[selected], inverse[:, selected].contiguous())
            group_tiles = valid.shape[0]
            basis = LocalBasis.apply(xyz, valid, group_ids, group_counts, reverse, centers, scales, rotation, width)
            gathered = LocalWeights.apply(weights, group_ids, reverse, group_tiles, width)
            outputs.append(torch.bmm(gathered, basis))
        return TileLayout.apply(self.voxel_ids, order, self.shape[0] * self.shape[1] * self.shape[2], *outputs).reshape(*weights.shape[:2], *self.shape)

# The fast path shares the spatial tiling, input validation, optimizer and callbacks.
@lru_cache(None)
def _fit_stream(index):
    return torch.cuda.Stream(device=index)


@contextmanager
def fit_stream(device):
    with torch.cuda.device(device):
        current = torch.cuda.current_stream()
        stream = _fit_stream(torch.cuda.current_device())
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            current.wait_stream(stream)


@lru_cache(None)
def _fused_kernels(device, n, channels, batch):
    import cupy as cp
    options = ('--std=c++17', '--use_fast_math', '-DGUST_FUSED', f'-DN={n}', f'-DPIECE={batch}',
               f'-DFF={channels}', f'-DDD={channels+1}', '-DFW=4', '-DBW=8')
    module = cp.RawModule(code=Path(__file__).with_name('local_kernels.cu').read_text(encoding='ascii'), options=options)
    names = 'candidates ranges build compact forward derivative reverse dbasis dweights attrs trans unpack'
    return {name: module.get_function(name) for name in names.split()}


def _arg(t):
    if isinstance(t, torch.Tensor):
        return np.uint64(t.data_ptr())
    return np.int32(t) if isinstance(t, int) else np.float32(t)


class PositiveProduct(torch.autograd.Function):
    """Scales are strictly positive. Avoid the synchronizing zero check in prod backward."""

    @staticmethod
    def forward(ctx, x):
        y = x.prod(-1)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        return grad[:, None] * (y[:, None] / x)


class FusedRenderer:
    """Render all voxels directly and reuse tile storage for the ordered backward pass."""

    @staticmethod
    def supports(model):
        # Each of the four reduction groups needs at least one spatial tile.
        n = model.active_primitives
        tiles = len(model.local_renderer.valid)
        padded = (3 * model.frames + 16) // 16 * 16
        return (torch.cuda.get_device_capability(model.coords.device)[0] >= 8
                and 256 <= n <= 32768 and n % 256 == 0 and 2 <= model.frames <= 31
                and 4 <= tiles < 32768 and tiles * padded * 256 < 2**31)

    def __init__(self, model, x, w, norm, tv):
        import cupy as cp

        self.count = count = int(model.active_primitives)
        self.graphs = None
        self.iter = 0
        self.model = model
        self.tv = tuple(map(float, tv))
        self.r = r = model.local_renderer
        self.M = M = len(r.valid)
        self.F = F = model.frames * 3
        self.D = D = F + 1
        nu = (D + 15) // 16 * 16
        self.lanes = 4 if F >= 64 and int(np.prod(model.spatial_shape)) % 4 == 0 else 1
        self.invnorm = 1.0 / norm
        self.stream = cp.cuda.Stream.from_external(torch.cuda.current_stream())

        def buf(*shape, dtype=torch.int32):
            return torch.empty(shape, device=x.device, dtype=dtype)

        self.buf = buf
        self.labels = buf(M, count, dtype=torch.int16)
        self.counts = buf(M)
        self.flags = buf(count // 32, M, 2)
        self._set_piece(count)
        self.den = buf(M, 256, dtype=torch.float)
        self.attr = buf(count, 16, dtype=torch.float)
        self.W = buf(count, nu)
        self.G = buf(M, nu, 256).zero_()
        self.blocks = buf((count // 16) * M, 2)
        self.row = torch.arange(M, device=x.device, dtype=torch.int32)
        ids = r.voxel_ids.long().clamp_min(0)

        # Relative offsets give forward/backward neighbours without a full adjacency tensor.
        def pack(z):
            return z.reshape(F, -1)[:, ids].permute(1, 0, 2).contiguous()

        self.x, self.w = map(pack, (x, w))
        base = (
            torch.arange(M, device=x.device)[:, None] * (256 * F) + torch.arange(256, device=x.device)[None, :]
        )
        inv = torch.empty(x.shape[2:], device=x.device, dtype=torch.long)
        mask = r.voxel_ids >= 0
        inv.view(-1)[ids[mask]] = base[mask]
        nb = []
        for sign in (1, -1):
            for axis in range(3):
                diff = inv.roll(-sign, dims=axis) - inv
                diff.select(axis, -1 if sign == 1 else 0).zero_()
                nb.append(diff.ravel()[ids].int())
        self.nb = torch.stack(nb)

    def _set_piece(self, size):
        self.piece = size
        self.groups = self.count // size
        self.ker = _fused_kernels(self.labels.device.index, self.count, self.F, size)
        self.offset = self.buf(self.groups, self.M + 1)
        self.offset[:, 0] = 0
        self.ranges = self.buf(self.groups, self.M)
        self.pairs = self.buf(size, self.M, 2)
        self.length = self.buf(size, 4)

    def launch(self, name, grid, block, *args):
        self.ker[name](
            (grid,) if isinstance(grid, int) else grid,
            (block,) if isinstance(block, int) else block,
            tuple(map(_arg, args)),
            stream=self.stream,
        )

    def prepare(self):
        self.ctx = self.model.render_inputs()
        with torch.no_grad():
            self.index_tiles(*self.ctx)

    def index_tiles(self, c, s, R, W):
        r, M, D, k = self.r, self.M, self.D, self.launch
        ext = 4.0 * (R.square() * s.square()[:, None, :]).sum(-1).sqrt()
        k("candidates", M, 256, r.lo, r.hi, c, ext, self.labels, self.counts, self.flags, M)
        order = torch.argsort(self.counts, stable=True)
        self.order = order.int()
        k("ranges", ((M + 127) // 128, self.groups), 128, self.flags, self.counts, self.ranges, M)
        torch.cumsum(self.ranges, 1, dtype=torch.int32, out=self.offset[:, 1:])
        self.sizes = self.offset[:, -1].contiguous()
        k("attrs", self.count // 128, 128, c, s, R, self.attr)
        k("trans", (self.count // 32, (D + 31) // 32), (32, 8), W, self.W)

    def render(self, phi):
        r, M, k = self.r, self.M, self.launch
        k("forward", (M, 4), 128, r.xyz, r.valid, self.labels, self.counts, self.attr, self.W, phi, self.den)

    @torch.no_grad()
    def gradients(self):
        r, M, D, F, b, k = self.r, self.M, self.D, self.F, self.buf, self.launch
        c, s, R, W = self.ctx
        sizes = self.sizes.tolist()
        PIECE = self.piece
        maxsize = max(sizes)
        if maxsize > 8388607:
            raise OverflowError("Too many tile intersections for 32-bit addressing")
        order = self.order
        k("build", (M, self.groups), 32, self.flags, self.offset, self.blocks, M)
        # Once the derivative is written, reuse the phase storage for the basis gradient.
        H = b(max(maxsize, M * F), 256, dtype=torch.float)
        phi = H[: M * F].view(M, F, 256)
        self.render(phi)
        k("derivative", (M, 4), (64, self.lanes), self.row, self.nb, r.valid,
          phi, self.den, self.x, self.w, self.invnorm, self.G, M, D, F, *self.tv)
        dA = b(maxsize, D, dtype=torch.float)
        gc, gs, gr = (t.new_empty(4, *t.shape) for t in (c, s, R))
        gw = torch.empty_like(W)
        for g, nr in enumerate(sizes):
            k("compact", PIECE // 8, 256, order, self.flags, self.offset, self.pairs, self.length, M, g)
            if nr:
                k("reverse", nr // 16, 256, r.xyz, r.valid, self.labels, self.counts,
                  self.blocks, self.attr, self.W, self.G, H, dA, g * (PIECE // 16) * M)
            k("dbasis", 4 * PIECE, 256, self.pairs, self.length, r.xyz, r.valid, c, s, R, H, gc, gs, gr, M, g)
            k("dweights", PIECE, 96, self.pairs, self.length, dA, gw, M, D, F, g)
        return (*[((t[3] + t[2]) + t[1]) + t[0] for t in (gc, gs, gr)], gw)

    def backward(self):
        # A full batch is fastest for the usual inputs. Retry only the current
        # gradient if its workspace exceeds VRAM or the 32-bit kernel limit.
        while True:
            try:
                return self._backward()
            except (torch.cuda.OutOfMemoryError, OverflowError):
                smaller = next((n for n in range(self.piece - 256, 0, -256)
                                if self.count % n == 0), None)
                if smaller is None:
                    raise
            self.graphs = self.ctx = self.static = self.saved_grads = None
            self.model.zero_grad(set_to_none=True)
            self.iter = 0
            self._set_piece(smaller)

    def _backward(self):
        self.iter += 1
        if self.iter <= 2:
            self.prepare()
            torch.autograd.backward(self.ctx, self.gradients())
            return
        # Capture fixed operations only. Every step recomputes tile membership and occupancy.
        if self.graphs is None:
            self.graphs = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
            self.graphs[0].capture_begin()
            try:
                self.prepare()
            finally:
                self.graphs[0].capture_end()
            self.graphs[0].replay()
            self.static = tuple(torch.empty_like(z) for z in self.ctx)
            self.graphs[1].capture_begin()
            try:
                torch.autograd.backward(self.model.render_inputs(), self.static)
            finally:
                self.graphs[1].capture_end()
            self.saved_grads = [p.grad for p in self.model.parameters()]
        else:
            self.graphs[0].replay()
        g = self.gradients()
        for dst, src in zip(self.static, g):
            dst.copy_(src)
        self.graphs[1].replay()
        for p, grad in zip(self.model.parameters(), self.saved_grads):
            p.grad = grad

    @torch.no_grad()
    def phase(self):
        if self.graphs is not None:
            self.graphs[0].replay()
        else:
            self.prepare()
        phi = torch.empty_like(self.x)
        self.render(phi)
        return self.unpack(phi)

    def unpack(self, phi):
        dims = self.model.spatial_shape
        phase = phi.new_empty((3, self.F // 3, *dims))
        self.launch("unpack", self.M, 256, self.r.voxel_ids, phi, phase, math.prod(dims))
        return phase
