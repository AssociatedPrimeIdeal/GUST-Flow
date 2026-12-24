#ifndef GUST_FUSED
extern "C" __global__ void gather_tile_weights(
    const float* weights, const int* ids, float* output,
    int tiles, int D, int K, int N, int id_stride) {
    long long total=(long long)tiles*D*K;
    for(long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        index<total;index+=(long long)blockDim.x*gridDim.x) {
        int slot=index%K, d=(index/K)%D, tile=index/(K*D);
        output[index]=weights[d*N+ids[tile*id_stride+slot]];
    }
}


extern "C" __global__ void tile_layout(
    const float* input, const int* voxel_ids, const long long* order, float* output,
    int tiles, int D, int M, int V, int offset, int reverse) {
    long long total=(long long)tiles*D*M;
    for(long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        index<total;index+=(long long)blockDim.x*gridDim.x) {
        int v=index%M, d=(index/M)%D, tile=index/(M*D);
        int voxel=voxel_ids[order[tile+offset]*M+v];
        if(reverse) output[index]=voxel>=0?input[(long long)d*V+voxel]:0.f;
        else if(voxel>=0) output[(long long)d*V+voxel]=input[index];
    }
}


extern "C" __global__ void tile_weight_backward(
    const float* upstream, const int* inverse, float* gradient,
    int tiles, int K, int D, int N) {
    int j=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32;
    __shared__ float partial[256];
    for(int base=0;base<D;base+=32) {
        int f=base+lane;
        float value=0;
        if(f<D) for(int tile=warp;tile<tiles;tile+=8) {
            int slot=inverse[j*tiles+tile];
            if(slot>=0) value+=upstream[((long long)tile*K+slot)*D+f];
        }
        partial[tid]=value;
        __syncthreads();
        if(warp==0 && f<D) {
            float sum=0;
            for(int w=0;w<8;w++) sum+=partial[32*w+lane];
            gradient[f*N+j]=sum;
        }
        __syncthreads();
    }
}


extern "C" __global__ void tile_candidates(
    const float* lo, const float* hi, const float* centers, const float* extents,
    int* ids, int* counts, int* inverse, int N, int tiles) {
    int tile=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32;
    __shared__ int warp_counts[8];
    __shared__ int base;
    if(tid==0) base=0;
    __syncthreads();
    for(int start=0;start<N;start+=256) {
        int j=start+tid;
        bool hit=j<N;
        if(hit) for(int d=0;d<3;d++)
            hit=hit && (centers[3*j+d]+extents[3*j+d]>=lo[3*tile+d])
                    && (centers[3*j+d]-extents[3*j+d]<=hi[3*tile+d]);
        unsigned mask=__ballot_sync(0xffffffff,hit);
        if(lane==0) warp_counts[warp]=__popc(mask);
        __syncthreads();
        int offset=0;
        for(int w=0;w<warp;w++) offset+=warp_counts[w];
        unsigned before=lane==0?0:((1u<<lane)-1u);
        if(hit) {
            int slot=base+offset+__popc(mask&before);
            ids[tile*N+slot]=j;
            inverse[j*tiles+tile]=slot;
        }
        __syncthreads();
        if(tid==0) for(int w=0;w<8;w++) base+=warp_counts[w];
        __syncthreads();
    }
    if(tid==0) counts[tile]=base;
}

extern "C" __global__ void tile_basis_forward(
    const float* xyz, const int* valid, const int* ids, const int* counts,
    const float* centers, const float* scales, const float* rotation,
    float* basis, int tiles, int K, int N, int M) {
    long long total=(long long)tiles*K*M;
    for(long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        index<total;index+=(long long)gridDim.x*blockDim.x) {
        int v=index%M, slot=(index/M)%K, tile=index/(M*K);
        if(slot>=counts[tile] || !valid[tile*M+v]) {basis[index]=0;continue;}
        int j=ids[tile*N+slot];
        float d[3],u[3]={0,0,0};
        for(int a=0;a<3;a++) d[a]=xyz[(tile*M+v)*3+a]-centers[3*j+a];
        float q=0;
        for(int a=0;a<3;a++) {
            for(int b=0;b<3;b++) u[a]+=d[b]*rotation[j*9+b*3+a];
            float s=scales[j*3+a];q+=u[a]*u[a]/(s*s);
        }
        basis[index]=__expf(-.5f*q);
    }
}


extern "C" __global__ void tile_basis_backward(
    const float* xyz, const int* valid, const int* inverse,
    const float* centers, const float* scales, const float* rotation,
    const float* basis, const float* upstream,
    float* gc, float* gs, float* gr, int K, int N, int M, int tiles) {
    int j=blockIdx.x, tid=threadIdx.x;
    float accum[15]={0};
    for(int tile=0;tile<tiles;tile++) {
      int slot=inverse[j*tiles+tile];
      if(slot<0) continue;
    for(int v=tid;v<M;v+=blockDim.x) {
        if(!valid[tile*M+v]) continue;
        long long index=((long long)tile*K+slot)*M+v;
        float d[3],u[3]={0,0,0},du[3];
        for(int a=0;a<3;a++) d[a]=xyz[(tile*M+v)*3+a]-centers[3*j+a];
        float h=upstream[index]*basis[index];
        for(int a=0;a<3;a++) {
            for(int b=0;b<3;b++) u[a]+=d[b]*rotation[j*9+b*3+a];
            float s=scales[j*3+a];
            du[a]=-h*u[a]/(s*s);
            accum[3+a]+=h*u[a]*u[a]/(s*s*s);
        }
        for(int b=0;b<3;b++) for(int a=0;a<3;a++) {
            accum[b]-=du[a]*rotation[j*9+b*3+a];
            accum[6+b*3+a]+=d[b]*du[a];
        }
    }
    }

    __shared__ float partial[15*8];
    int lane=tid%32, warp=tid/32;
    for(int a=0;a<15;a++) {
        float value=accum[a];
        for(int s=16;s>0;s/=2) value+=__shfl_down_sync(0xffffffff,value,s);
        if(lane==0) partial[a*8+warp]=value;
    }
    __syncthreads();
    if(tid<15) {
        float value=0;
        for(int w=0;w<blockDim.x/32;w++) value+=partial[tid*8+w];
        if(tid<3) gc[3*j+tid]=value;
        else if(tid<6) gs[3*j+tid-3]=value;
        else gr[9*j+tid-6]=value;
    }
}

#else
// Directional GUST, fixed primitive count and 8x8x4 tiles. All intersections are kept.
typedef float T;

// One block per tile. Inverse incidence via 32-bit masks and prefixes.
extern "C" __global__ void candidates(const float *lo, const float *hi, const float *c, const float *e,
                                      unsigned short *ids, int *counts, int2 *flags, int M) {
  int t = blockIdx.x, p = threadIdx.x, l = p % 32, w = p / 32;
  __shared__ int totals[8];
  __shared__ int base;
  if (!p) base = 0;
  __syncthreads();
  for (int a = 0; a < N; a += 256) {
    int j = a + p;
    bool keep = true;
#pragma unroll
    for (int d = 0; d < 3; d++)
      keep = keep & (c[3 * j + d] + e[3 * j + d] >= lo[3 * t + d]) & (c[3 * j + d] - e[3 * j + d] <= hi[3 * t + d]);
    unsigned int mask = __ballot_sync(0xffffffff, keep);
    if (!l) totals[w] = __popc(mask);
    __syncthreads();
    int off = base;
#pragma unroll
    for (int b = 0; b < 8; b++) off += b < w ? totals[b] : 0;
    if (!l) flags[(j / 32) * M + t] = make_int2(mask, off);
    if (keep) ids[t * N + off + __popc(mask & ((1u << l) - 1))] = j;
    __syncthreads();
    if (!p) {
      int sum = base;
#pragma unroll
      for (int b = 0; b < 8; b++) sum += totals[b];
      base = sum;
    }
    __syncthreads();
  }
  if (!p) counts[t] = base;
}

// Pieces of each tile are partitioned by primitive, not by voxel or channel.
// Candidate order within each original tile stays unchanged.
extern "C" __global__ void ranges(const int2 *flags, const int *counts, int *sz, int M) {
  int t = blockIdx.x * blockDim.x + threadIdx.x, group = blockIdx.y;
  if (t < M) {
    int a = flags[group * (PIECE / 32) * M + t].y;
    int b = (group + 1) * PIECE < N ? flags[(group + 1) * (PIECE / 32) * M + t].y : counts[t];
    sz[group * M + t] = ((b - a + 15) >> 4) << 4;
  }
}
extern "C" __global__ void build(const int2 *flags, const int *offset, int2 *blocks, int M) {
  int t = blockIdx.x, g = blockIdx.y;
  int begin = flags[g * (PIECE / 32) * M + t].y;
  int lo = offset[g * (M + 1) + t] >> 4, hi = offset[g * (M + 1) + t + 1] >> 4;
  for (int a = lo + threadIdx.x; a < hi; a += blockDim.x)
    blocks[g * (M * (PIECE / 16)) + a] = make_int2(t, begin + (a - lo) * 16);
}
extern "C" __global__ void compact(const int *order, const int2 *flags, const int *offset, int2 *pairs, int *length,
                                   int M, int group) {
  int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, j = i + group * PIECE;
  int total = 0, bit = j % 32;
  for (int a = lane; a < M + lane; a += 32) {
    int t = a < M ? order[a] : 0;
    int2 f = a < M ? flags[(j / 32) * M + t] : make_int2(0, 0);
    bool active = (f.x & (1u << bit)) != 0;
    unsigned int hits = __ballot_sync(0xffffffff, active);
    if (active) {
      int pos = total + __popc(hits & ((1u << lane) - 1));
      int begin = flags[group * (PIECE / 32) * M + t].y;
      int row = offset[group * (M + 1) + t] + f.y - begin + __popc(f.x & ((1u << bit) - 1));
      pairs[i * M + pos] = make_int2(t + (a << 16), row);
    }
#pragma unroll
    for (int g = 1; g < 4; g++) {
      int upto = g * M / 4 - (a - lane);
      if (upto > 0 && upto <= 32 && !lane) length[i * 4 + g - 1] = total + __popc(hits & (0xffffffffu >> (32 - upto)));
    }
    total += __popc(hits);
  }
  if (!lane) length[i * 4 + 3] = total;
}
extern "C" __global__ void dweights(const int2 *pairs, const int *length, const float *dA, float *gw, int M, int D,
                                    int F, int group) {
  int i = blockIdx.x, j = i + PIECE * group, p = threadIdx.x;
  if (p < F) {
    float vals[4] = {};
    int a = 0;
    for (int g = 0; g < 4; g++) {
      int start = g * M / 4, count = length[i * 4 + g];
      float partial[8] = {};
      for (; a < count; a++) {
        int2 key = pairs[i * M + a];
        int u = key.x >> 16;
        float val = dA[key.y * D + p];
#pragma unroll
        for (int l = 0; l < 8; l++)
          if ((u - start) % 8 == l) partial[l] += val;
      }
      float val = 0;
      for (int l = 0; l < 8; l++) val += partial[l];
      vals[g] = val;
    }
    gw[p * N + j] = ((vals[3] + vals[2]) + vals[1]) + vals[0];
  }
}
// Keep the original four ordered reductions over sorted tiles for each primitive.
extern "C" __global__ void dbasis(const int2 *pairs, const int *length, const float *xyz, const int *valid,
                                  const float *c, const float *s, const float *R, const float *H, float *gc, float *gs,
                                  float *gr, int M, int group) {
  int i = blockIdx.x % PIECE, g = blockIdx.x / PIECE, j = i + group * PIECE, p = threadIdx.x;
  float sum[15] = {};
  int count = length[i * 4 + g];
  for (int a = g ? length[i * 4 + g - 1] : 0; a < count; a++) {
    int2 key = pairs[i * M + a];
    int v = (key.x & 65535) * 256 + p, q = key.y * 256 + p;
    if (!valid[v]) continue;
    float d[3], du[3];
    for (int b = 0; b < 3; b++) d[b] = xyz[v * 3 + b] - c[3 * j + b];
    float h = H[q];
#pragma unroll
    for (int k = 0; k < 3; k++) {
      float u = 0;
      for (int b = 0; b < 3; b++) u += d[b] * R[9 * j + 3 * b + k];
      float sig = s[3 * j + k];
      du[k] = -h * u / (sig * sig);
      sum[3 + k] += h * u * u / (sig * sig * sig);
    }
#pragma unroll
    for (int b = 0; b < 3; b++)
      for (int k = 0; k < 3; k++) {
        sum[b] -= du[k] * R[9 * j + 3 * b + k];
        sum[6 + 3 * b + k] += d[b] * du[k];
      }
  }
  __shared__ float partial[15 * 8];
#pragma unroll
  for (int b = 0; b < 15; b++) {
    float z = sum[b];
    for (int i = 16; i; i >>= 1) z += __shfl_down_sync(0xffffffff, z, i);
    if (!(p % 32)) partial[b * 8 + p / 32] = z;
  }
  __syncthreads();
  if (p < 15) {
    float v = 0;
    for (int i = 0; i < 8; i++) v += partial[p * 8 + i];
    j += N * g;
    if (p < 3)
      gc[j * 3 + p] = v;
    else if (p < 6)
      gs[j * 3 + p - 3] = v;
    else
      gr[j * 9 + p - 6] = v;
  }
}

__device__ __forceinline__ unsigned tf(float x);
__device__ __forceinline__ int gp(int t, int f, int p) {
  constexpr int rem0 = DD % 16, zero = rem0 ? (16 - rem0) : 0, nu = (DD + 15) / 16 * 16;
  int h = f < rem0 ? f : f + zero;
  return t * nu * 256 + h / 8 * 2048 + p / 8 * 64 + h % 8 * 8 + p % 8;
}
__device__ __forceinline__ float wrap(float x) {
  constexpr float pi = 3.14159265358979323846f;
  return x - floorf((x + pi) / (2.f * pi)) * (2.f * pi);
}
__device__ __forceinline__ float sign_edge(float a, float b, float w, float v) {
  float z = wrap((b - a) - wrap(v - w));
  return float(z > 0.f) - float(z < 0.f);
}
// Every valid origin uses its own confidence, with cyclic temporal boundary.
// nb is a relative offset in the tiled [tile,3*T,256] tensor or 0 when missing.
extern "C" __global__ void derivative(const int *order, const int *nb, const int *valid, const float *phi,
                                      const float *den, const float *x, const float *w, const float *invnorm,
                                      unsigned *grad, int M, int D, int F, float wt, float wx, float wy, float wz) {
  int p = threadIdx.x + blockIdx.y * blockDim.x, lane = threadIdx.y, u = blockIdx.x, t = order[u];
  int a = t * 256 + p;
  int n[6];
#pragma unroll
  for (int d = 0; d < 6; d++) n[d] = nb[d * M * 256 + a];
  float facs[] = {wx, wy, wz};
  float cover = den[a], r = fmaxf(cover, 1.e-8f);
  float acc[4] = {};
  int iacc = 0;
  int frames = F / 3;
  for (int f = lane; f < D; f += blockDim.y) {
    if (f >= F || !valid[a]) {
      grad[gp(t, f, p)] = 0;
      continue;
    }
    int i = (t * F + f) * 256 + p;
    int k = f % frames, next = (k + 1 < frames ? 1 : 1 - frames) * 256, prev = (k ? -1 : frames - 1) * 256;
    float y = phi[i], z = x[i], conf = w[i];
    float g = -wt * conf * sign_edge(y, phi[i + next], z, x[i + next]);
#pragma unroll
    for (int j = 0; j < 3; j++)
      if (n[j]) g -= facs[j] * conf * sign_edge(y, phi[i + n[j]], z, x[i + n[j]]);
    g += wt * w[i + prev] * sign_edge(phi[i + prev], y, x[i + prev], z);
#pragma unroll
    for (int j = 0; j < 3; j++)
      if (n[j + 3]) g += facs[j] * w[i + n[j + 3]] * sign_edge(phi[i + n[j + 3]], y, x[i + n[j + 3]], z);
    g *= invnorm[0];
    grad[gp(t, f, p)] = tf(__fdiv_rn(g, r));
    float inc = __fmul_rn(-g, __fdiv_rn(y, r));
#pragma unroll
    for (int l = 0; l < 4; l++)
      if ((iacc % 4) == l) acc[l] += inc;
    iacc++;
  }
  __shared__ float sh[8][256];
  sh[lane][p] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
  __syncthreads();
  if (!lane) {
    float z = blockDim.y == 1 ? sh[0][p] : (sh[0][p] + sh[2][p]) + (sh[1][p] + sh[3][p]);
    grad[gp(t, F, p)] = tf(cover >= 1.e-8f ? z : 0.f);
  }
}

__device__ __forceinline__ unsigned tf(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void mma(float *d, unsigned a, unsigned b, unsigned c, unsigned e, unsigned y, unsigned z) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a), "r"(b), "r"(c), "r"(e), "r"(y), "r"(z));
}

#define D DD
#define F FF
// F: all temporal channels, D: F+1 including coverage. Conventional tensor-core GEMMs
// have a partial K group first. Pad only that group and keep all other K lanes in order.
constexpr int PAD = (D + 7) / 8 * 8;
constexpr int NU = (D + 15) / 16 * 16;
constexpr int rem = D % 16;
constexpr int ZERO = rem ? (16 - rem) : 0;

__device__ __forceinline__ int to_pad(int f) { return f < rem ? f : f + ZERO; }
struct __align__(16) Attr { float4 c, s, a, b; };
extern "C" __global__ void attrs(const float *c, const float *s, const float *R, Attr *at) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  Attr p;
  p.c = make_float4(c[3 * j], c[3 * j + 1], c[3 * j + 2], R[j * 9 + 8]);
  p.s = make_float4(s[3 * j], s[3 * j + 1], s[3 * j + 2], 0);
  p.a = make_float4(R[j * 9], R[j * 9 + 1], R[j * 9 + 2], R[j * 9 + 3]);
  p.b = make_float4(R[j * 9 + 4], R[j * 9 + 5], R[j * 9 + 6], R[j * 9 + 7]);
  at[j] = p;
}
extern "C" __global__ void trans(const float *w, unsigned *W) {
  __shared__ unsigned s[32][33];
  int x = threadIdx.x, y = threadIdx.y;
  int j = blockIdx.x * 32, f = blockIdx.y * 32;
#pragma unroll
  for (int t = 0; t < 32; t += 8) {
    int k = f + y + t;
    s[y + t][x] = tf(k < F ? w[k * N + j + x] : float(k == F));
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < 32; t += 8) {
    if (f + x < NU) W[(j + y + t) * NU + f + x] = s[x][y + t];
  }
}
__device__ __forceinline__ float basis_value(float3 pt, Attr q) {
  float dx = pt.x - q.c.x, dy = pt.y - q.c.y, dz = pt.z - q.c.z;
  float a = __fmaf_rn(dz, q.b.z, __fmaf_rn(dy, q.a.w, __fmul_rn(dx, q.a.x)));
  float b = __fmaf_rn(dz, q.b.w, __fmaf_rn(dy, q.b.x, __fmul_rn(dx, q.a.y)));
  float c = __fmaf_rn(dz, q.c.w, __fmaf_rn(dy, q.b.y, __fmul_rn(dx, q.a.z)));
  float t = 0;
  t += a * a / (q.s.x * q.s.x);
  t += b * b / (q.s.y * q.s.y);
  t += c * c / (q.s.z * q.s.z);
  return __expf(-.5f * t);
}
// One warp owns 16 voxels for all channels, eight primitives at a time.
extern "C" __global__ void forward(const float3 *xyz, const int *valid, const unsigned short *labels, const int *counts,
                                   const Attr *at, const unsigned *W, float *phi, float *den) {
  int tile = blockIdx.x, tid = threadIdx.x, lane = tid % 32, x = lane % 4, y = lane / 4;
  int pix = blockIdx.y * FW * 16 + tid / 32 * 16 + y;
  int v = tile * 256 + pix;
  float3 p0 = xyz[v], p1 = xyz[v + 8];
  int n = counts[tile];
  const unsigned short *ls = labels + tile * N;
  float out[PAD / 8][4] = {};
#pragma unroll 1
  for (int k = 0; k < n; k += 8) {
    int j0 = k + x < n ? ls[k + x] : 0, j1 = k + x + 4 < n ? ls[k + x + 4] : 0;
    Attr g = at[j0], h = at[j1];
    unsigned a = tf(k + x < n ? basis_value(p0, g) : 0.f), b = tf(k + x < n ? basis_value(p1, g) : 0.f);
    unsigned c = tf(k + x + 4 < n ? basis_value(p0, h) : 0.f), e = tf(k + x + 4 < n ? basis_value(p1, h) : 0.f);
#pragma unroll
    for (int i = 0; i < PAD / 8; i++) {
      mma(out[i], a, b, c, e, W[j0 * NU + y + i * 8], W[j1 * NU + y + i * 8]);
    }
  }
  float n0 = __shfl_sync(0xffffffff, out[F / 8][F % 2], (F % 8) / 2, 4);
  float n1 = __shfl_sync(0xffffffff, out[F / 8][F % 2 + 2], (F % 8) / 2, 4);
  bool ok0 = valid[v], ok1 = valid[v + 8];
  if (x == 0) {
    den[v] = ok0 ? n0 : 0;
    den[v + 8] = ok1 ? n1 : 0;
  }
  n0 = fmaxf(n0, 1.e-8f);
  n1 = fmaxf(n1, 1.e-8f);
#pragma unroll
  for (int i = 0; i < PAD / 8; i++) {
    int ch = i * 8 + 2 * x, off = (tile * F + ch) * 256 + pix;
    if (ch < F) {
      phi[off] = ok0 ? __fdiv_rn(out[i][0], n0) : 0.f;
      phi[off + 8] = ok1 ? __fdiv_rn(out[i][2], n1) : 0.f;
    }
    if (ch + 1 < F) {
      phi[off + 256] = ok0 ? __fdiv_rn(out[i][1], n0) : 0.f;
      phi[off + 264] = ok1 ? __fdiv_rn(out[i][3], n1) : 0.f;
    }
  }
}
__device__ __forceinline__ int unpad(int k) { return k < rem ? k : (k < rem + ZERO ? -1 : k - ZERO); }

// Recompute basis in shared memory and form both matrix derivatives in the same block.
extern "C" __global__ void reverse(const float3 *xyz, const int *valid, const unsigned short *labels, const int *counts,
                                   const int2 *blocks, const Attr *at, const unsigned *W, const unsigned *G, float *H,
                                   float *dA, int start) {
  int tid = threadIdx.x, warp = tid / 32, x = tid % 4, y = (tid % 32) / 4;
  int2 tb = blocks[blockIdx.x + start];
  int t = tb.x, lo = tb.y;
  int n = counts[t];
  const unsigned short *ls = labels + t * N + lo;
  int j0 = lo + y < n ? ls[y] : 0, j1 = lo + y + 8 < n ? ls[y + 8] : 0;
  const unsigned *T = G + t * NU * 256;
  constexpr int REP = 256 / BW / 8;
  float acc[REP][4] = {};
#pragma unroll
  for (int l = 0; l < NU; l += 8) {
    int k0 = unpad(l + x), k1 = unpad(l + x + 4);
    unsigned a = k0 < 0 ? 0 : W[j0 * NU + k0], b = k0 < 0 ? 0 : W[j1 * NU + k0], c = k1 < 0 ? 0 : W[j0 * NU + k1],
             e = k1 < 0 ? 0 : W[j1 * NU + k1];
#pragma unroll
    for (int i = 0; i < REP; i++) {
      int p = warp * REP * 8 + i * 8 + y;
      mma(acc[i], a, b, c, e, T[l * 256 + (p / 8) * 64 + 8 * x + y], T[l * 256 + (p / 8) * 64 + 8 * x + 32 + y]);
    }
  }
  __shared__ unsigned B[16][260];
#pragma unroll
  for (int r = 0; r < 2; r++) {
    int row = r * 8 + y;
    int j = r ? j1 : j0;
    Attr q = at[j];
#pragma unroll
    for (int i = 0; i < REP; i++) {
      int p = (warp * REP + i) * 8 + x * 2;
      int v = t * 256 + p;
      float b0 = valid[v] ? basis_value(xyz[v], q) : 0.f, b1 = valid[v + 1] ? basis_value(xyz[v + 1], q) : 0.f;
      B[row][p] = tf(b0);
      B[row][p + 1] = tf(b1);
      *reinterpret_cast<float2 *>(H + ((blockIdx.x * 16 + row) * 256 + p)) =
          make_float2(b0 * acc[i][r * 2], b1 * acc[i][r * 2 + 1]);
    }
  }
  __syncthreads();
  // Each warp computes all sixteen rows and eight or more gradient channels.
  for (int col = warp * 8; col < PAD; col += BW * 8) {
    float out[4] = {};
    int f = col + y;
    int ff = to_pad(f < D ? f : 0);
    const unsigned *u = T + ff / 8 * 2048 + (ff % 8) * 8;
#pragma unroll 8
    for (int k = 0; k < 256; k += 8) {
      mma(out, B[y][k + x], B[y + 8][k + x], B[y][k + 4 + x], B[y + 8][k + 4 + x], u[k * 8 + x], u[k * 8 + x + 4]);
    }
    int c = col + x * 2, a = (blockIdx.x * 16 + y) * D + c;
    if (c < D) {
      dA[a] = out[0];
      dA[a + 8 * D] = out[2];
    }
    if (c + 1 < D) {
      dA[a + 1] = out[1];
      dA[a + 8 * D + 1] = out[3];
    }
  }
}
extern "C" __global__ void unpack(const int *ids, const float *phi, float *phase, int vox) {
  int t = blockIdx.x, p = threadIdx.x, i = ids[256 * t + p];
  if (i >= 0) {
    for (int f = 0; f < F; f++) phase[f * vox + i] = phi[(t * F + f) * 256 + p];
  }
}
#endif
