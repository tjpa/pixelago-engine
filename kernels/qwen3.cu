// A plain Qwen3 text encoder's own kernels (models/qwen3/te.rs): RoPE (rotate-half, as transformers' Qwen3) applied
// while moving a projection's rows [n, heads, d] to the attention's head-major layout [heads, n, d].
#include "half.h"

// o[h][r][j] for j < d/2: x[j] cos - x[j + d/2] sin, and o[h][r][j + d/2]: x[j + d/2] cos + x[j] sin, at angle
// r * invf[j]; `rope` 0: copied unrotated (the values). One block a (row, head), d / 2 threads.
extern "C" __global__ void rope_heads(const float* x, const float* invf, float* o, int n, int heads, int d, int rope) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = d / 2;
  if (j >= half) return;
  const float* xi = x + ((long long)r * heads + h) * d;
  float* oi = o + ((long long)h * n + r) * d;
  float a = xi[j], b = xi[j + half];
  if (rope) {
    float s, c;
    sincosf((float)r * invf[j], &s, &c);
    oi[j] = a * c - b * s;
    oi[j + half] = b * c + a * s;
  } else {
    oi[j] = a;
    oi[j + half] = b;
  }
}

// A cache's cells: f32, or bf16 (half the bytes a decoding step reads; rounded once, as written).
__device__ __forceinline__ float ld(const float* p) { return *p; }
__device__ __forceinline__ float ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

// rope_heads for generation: row r at position pos0 + r, written to o [heads][orows][d] at row o0 + r (a cache, or
// a query buffer with o0 0 and orows n).
template <typename C>
__device__ __forceinline__ void rope_at_t(const float* x, const float* invf, C* o, int n, int heads, int d, int rope,
                                          int pos0, int orows, int o0) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = d / 2;
  if (j >= half) return;
  const float* xi = x + ((long long)r * heads + h) * d;
  C* oi = o + ((long long)h * orows + o0 + r) * d;
  float a = xi[j], b = xi[j + half];
  if (rope) {
    float s, c;
    sincosf((float)(pos0 + r) * invf[j], &s, &c);
    st(oi + j, a * c - b * s);
    st(oi + j + half, b * c + a * s);
  } else {
    st(oi + j, a);
    st(oi + j + half, b);
  }
}

extern "C" __global__ void rope_at(const float* x, const float* invf, float* o, int n, int heads, int d, int rope,
                                   int pos0, int orows, int o0) {
  rope_at_t(x, invf, o, n, heads, d, rope, pos0, orows, o0);
}

extern "C" __global__ void rope_at_bf(const float* x, const float* invf, __nv_bfloat16* o, int n, int heads, int d,
                                      int rope, int pos0, int orows, int o0) {
  rope_at_t(x, invf, o, n, heads, d, rope, pos0, orows, o0);
}

// rope_at for a decoding step's rows (x [rows][heads][d], one block a (row, head)) whose position is on the GPU (a
// replayed decoding step: `pos` the cache rows so far): row r rotated at pos + r + delta (truncated, as the host's),
// written at row `at_pos ? pos + r : r` of o [heads][orows][d].
template <typename C>
__device__ __forceinline__ void rope_at_d_t(const float* x, const float* invf, C* o, int heads, int d, int rope,
                                            const int* pos, float delta, int orows, int at_pos) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = d / 2, p = pos[0] + r;
  if (j >= half) return;
  const float* xi = x + ((long long)r * heads + h) * d;
  C* oi = o + ((long long)h * orows + (at_pos ? p : r)) * d;
  float a = xi[j], b = xi[j + half];
  if (rope) {
    float s, c;
    sincosf((float)(int)((float)p + delta) * invf[j], &s, &c);
    st(oi + j, a * c - b * s);
    st(oi + j + half, b * c + a * s);
  } else {
    st(oi + j, a);
    st(oi + j + half, b);
  }
}

extern "C" __global__ void rope_at_d(const float* x, const float* invf, float* o, int heads, int d, int rope,
                                     const int* pos, float delta, int orows, int at_pos) {
  rope_at_d_t(x, invf, o, heads, d, rope, pos, delta, orows, at_pos);
}

extern "C" __global__ void rope_at_d_bf(const float* x, const float* invf, __nv_bfloat16* o, int heads, int d,
                                        int rope, const int* pos, float delta, int orows, int at_pos) {
  rope_at_d_t(x, invf, o, heads, d, rope, pos, delta, orows, at_pos);
}

// rows [heads][n][d] copied into a cache [heads][cap][d] at rows o0 .. o0 + n. One block a (row, head), d threads.
extern "C" __global__ void to_cache(const float* x, float* c, int n, int d, int cap, int o0) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  if (j < d) c[((long long)h * cap + o0 + r) * d + j] = x[((long long)h * n + r) * d + j];
}

extern "C" __global__ void to_cache_bf(const float* x, __nv_bfloat16* c, int n, int d, int cap, int o0) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  if (j < d) st(c + ((long long)h * cap + o0 + r) * d + j, x[((long long)h * n + r) * d + j]);
}

// a query row's dot with a cached key [128], by a warp (the lanes over the cells), summed in every lane
__device__ __forceinline__ float key_dot(const float* qs, const float* kr, int lane) {
  float d = 0.f;
  for (int c = lane; c < 128; c += 32) d += qs[c] * kr[c];
  return d;
}

__device__ __forceinline__ float key_dot(const float* qs, const __nv_bfloat16* kr, int lane) {
  const unsigned* k2 = (const unsigned*)kr;
  float d = 0.f;
  for (int c = lane; c < 64; c += 32) {
    unsigned w = k2[c];
    d += qs[2 * c] * __uint_as_float(w << 16) + qs[2 * c + 1] * __uint_as_float(w & 0xffff0000u);
  }
  return d;
}

// A decoding step's query rows (q [heads][rows][128], rows the grid's z) over the caches [kv heads][cap][128], heads
// of 128, row r over the first len + r rows (each row sees itself and those before it), split over chunks of 64
// keys: block (head hh, chunk c, row r) scores its keys (a warp a key at a time, the lanes over the cells), and
// writes its partial softmax: the scores' max, the sum of exp(s - max), and the exp-weighted sum of values [128].
// part [rows][heads][chunks][130].
template <typename C>
__device__ __forceinline__ void attn_dec(const float* q, const C* kc, const C* vc, float* part, int g, float scale,
                                         int len, int cap) {
  __shared__ float qs[128], p[64], red[2];
  int hh = blockIdx.x, ch = blockIdx.y, r = blockIdx.z, i = threadIdx.x, wp = i >> 5, lane = i & 31, kvh = hh / g;
  int s0 = ch * 64, n = min(64, len + r - s0);
  qs[i] = q[((long long)hh * gridDim.z + r) * 128 + i];
  __syncthreads();
  const C* kb = kc + (long long)kvh * cap * 128;
  const C* vb = vc + (long long)kvh * cap * 128;
  for (int s = wp; s < n; s += 4) {
    float d = key_dot(qs, kb + (long long)(s0 + s) * 128, lane);
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (lane == 0) p[s] = d * scale;
  }
  __syncthreads();
  if (i < 32) {
    float mx = -3.402823466e38f;
    for (int s = i; s < n; s += 32) mx = fmaxf(mx, p[s]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
    for (int s = i; s < n; s += 32) { float e = expf(p[s] - mx); p[s] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (i == 0) { red[0] = mx; red[1] = sum; }
  }
  __syncthreads();
  float acc = 0.f;
  for (int s = 0; s < n; s++) acc += p[s] * ld(vb + (long long)(s0 + s) * 128 + i);
  float* o = part + (((long long)r * gridDim.x + hh) * gridDim.y + ch) * 130;
  o[2 + i] = acc;
  if (i == 0) { o[0] = red[0]; o[1] = red[1]; }
}

extern "C" __global__ void __launch_bounds__(128) q3_attn_dec(const float* q, const float* kc, const float* vc,
                                                              float* part, int g, float scale, int len, int cap) {
  attn_dec(q, kc, vc, part, g, scale, len, cap);
}

extern "C" __global__ void __launch_bounds__(128) q3_attn_dec_bf(const float* q, const __nv_bfloat16* kc,
                                                                 const __nv_bfloat16* vc, float* part, int g,
                                                                 float scale, int len, int cap) {
  attn_dec(q, kc, vc, part, g, scale, len, cap);
}

// q3_attn_dec over the first pos[0] + 1 rows, its position on the GPU (a replayed decoding step); a grid of chunks
// for the whole cache, those past the rows writing an empty part (max -FLT_MAX, sum 0) that the combine weighs 0.
extern "C" __global__ void __launch_bounds__(128) q3_attn_dec_d(const float* q, const float* kc, const float* vc,
                                                                float* part, int g, float scale, const int* pos,
                                                                int cap) {
  attn_dec(q, kc, vc, part, g, scale, pos[0] + 1, cap);
}

extern "C" __global__ void __launch_bounds__(128) q3_attn_dec_d_bf(const float* q, const __nv_bfloat16* kc,
                                                                   const __nv_bfloat16* vc, float* part, int g,
                                                                   float scale, const int* pos, int cap) {
  attn_dec(q, kc, vc, part, g, scale, pos[0] + 1, cap);
}

// the chunks' partial softmaxes of each row's heads combined (block (head, row)): out [rows][heads * 128]
extern "C" __global__ void __launch_bounds__(128) q3_attn_comb(const float* part, float* out, int chunks) {
  int hh = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  long long rh = (long long)r * gridDim.x + hh;
  const float* pb = part + rh * chunks * 130;
  float mx = -3.402823466e38f;
  for (int c = 0; c < chunks; c++) mx = fmaxf(mx, pb[c * 130]);
  float sum = 0.f, acc = 0.f;
  for (int c = 0; c < chunks; c++) {
    float f = expf(pb[c * 130] - mx);
    sum += pb[c * 130 + 1] * f;
    acc += pb[c * 130 + 2 + i] * f;
  }
  out[rh * 128 + i] = acc / sum;
}

// 8 bf16 (16 bytes) as floats
__device__ __forceinline__ void bf8(uint4 v, float* f) {
  unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

// a float rounded to bf16 and back
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// The most rows a decoding step's wide LoRA kernels take at once (a token and the draft checked with it).
#define LORA_ROWS 4

// lora_down with wide loads: the same sums (bf16(x) times A, f32) for each of x's rows (x [rows][k], rows up to
// LORA_ROWS: A read once for all), each block RB of a member's ranks over the whole row, its 8 warps splitting k,
// every thread 8 values (16 bytes of A) a step. t [rows][3][rank]. k a multiple of 2,048, rank of RB. Grid (rank /
// RB, g), 256 threads.
template <int RB>
__device__ __forceinline__ void lora_down_t(const float* x, const __nv_bfloat16* a0, const __nv_bfloat16* a1,
                                            const __nv_bfloat16* a2, float* t, int k, int rank, int rows) {
  int r = blockIdx.x * RB, g = blockIdx.y;
  const __nv_bfloat16* a = g == 0 ? a0 : (g == 1 ? a1 : a2);
  float s[LORA_ROWS][RB];
#pragma unroll
  for (int q = 0; q < LORA_ROWS; q++)
#pragma unroll
    for (int j = 0; j < RB; j++) s[q][j] = 0.f;
#pragma unroll 2
  for (int c = threadIdx.x; c < k / 8; c += 256) {
    uint4 v[RB];
#pragma unroll
    for (int j = 0; j < RB; j++) v[j] = ((const uint4*)(a + (long long)(r + j) * k))[c];
    float f[RB][8];
#pragma unroll
    for (int j = 0; j < RB; j++) bf8(v[j], f[j]);
#pragma unroll
    for (int q = 0; q < LORA_ROWS; q++) {
      if (q >= rows) break;
      const float* xq = x + (long long)q * k;
      float4 xa = ((const float4*)xq)[2 * c], xb = ((const float4*)xq)[2 * c + 1];
      float xv[8] = {rbf(xa.x), rbf(xa.y), rbf(xa.z), rbf(xa.w), rbf(xb.x), rbf(xb.y), rbf(xb.z), rbf(xb.w)};
#pragma unroll
      for (int j = 0; j < RB; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) s[q][j] += xv[i] * f[j][i];
    }
  }
  __shared__ float red[LORA_ROWS][RB][8];
  int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int q = 0; q < LORA_ROWS; q++)
#pragma unroll
    for (int j = 0; j < RB; j++) {
      for (int o = 16; o > 0; o >>= 1) s[q][j] += __shfl_xor_sync(0xffffffffu, s[q][j], o);
      if (lane == 0) red[q][j][wp] = s[q][j];
    }
  __syncthreads();
  if (threadIdx.x < RB * rows) {
    int q = threadIdx.x / RB, j = threadIdx.x % RB;
    float u = 0.f;
    for (int w = 0; w < 8; w++) u += red[q][j][w];
    t[((long long)q * 3 + g) * rank + r + j] = u;
  }
}

#define LORA_DOWN(NAME, RB)                                                                                         \
  extern "C" __global__ void __launch_bounds__(256) NAME(const float* x, const __nv_bfloat16* a0,                  \
                                                         const __nv_bfloat16* a1, const __nv_bfloat16* a2, float* t, \
                                                         int k, int rank, int rows) {                                \
    lora_down_t<RB>(x, a0, a1, a2, t, k, rank, rows);                                                               \
  }
LORA_DOWN(lora_down_w2, 2)

// lora_up with wide loads: the same sums (bf16(t) times B, f32) for each of t's rows (t [rows][3][rank], y_g
// [rows][n_g]; B read once for all), a half-warp a row of B (its 16 lanes 8 values each: 128 of the rank a step),
// each half-warp R rows, a block 16 R rows. rank a multiple of 128. Grid (widest / (16 R), g), 256 threads.
template <int R>
__device__ __forceinline__ void lora_up_t(const float* t, const __nv_bfloat16* b0, const __nv_bfloat16* b1,
                                          const __nv_bfloat16* b2, float* y0, float* y1, float* y2, int n0, int n1,
                                          int n2, float s0, float s1, float s2, int rank, int rows) {
  int g = blockIdx.y;
  const __nv_bfloat16* b = g == 0 ? b0 : (g == 1 ? b1 : b2);
  float* y = g == 0 ? y0 : (g == 1 ? y1 : y2);
  int n = g == 0 ? n0 : (g == 1 ? n1 : n2);
  float sc = g == 0 ? s0 : (g == 1 ? s1 : s2);
  int hw = threadIdx.x >> 4, l = threadIdx.x & 15, row0 = blockIdx.x * 16 * R + hw * R;
  if (blockIdx.x * 16 * R >= n) return;
  float s[LORA_ROWS][R];
#pragma unroll
  for (int q = 0; q < LORA_ROWS; q++)
#pragma unroll
    for (int j = 0; j < R; j++) s[q][j] = 0.f;
  for (int c = l; c < rank / 8; c += 16) {
    uint4 v[R];
#pragma unroll
    for (int j = 0; j < R; j++)
      v[j] = row0 + j < n ? ((const uint4*)(b + (long long)(row0 + j) * rank))[c] : make_uint4(0, 0, 0, 0);
    float f[R][8];
#pragma unroll
    for (int j = 0; j < R; j++) bf8(v[j], f[j]);
#pragma unroll
    for (int q = 0; q < LORA_ROWS; q++) {
      if (q >= rows) break;
      const float* tg = t + ((long long)q * 3 + g) * rank;
      float tv[8];
#pragma unroll
      for (int i = 0; i < 8; i++) tv[i] = rbf(tg[c * 8 + i]);
#pragma unroll
      for (int j = 0; j < R; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) s[q][j] += tv[i] * f[j][i];
    }
  }
#pragma unroll
  for (int q = 0; q < LORA_ROWS; q++) {
    if (q >= rows) break;
#pragma unroll
    for (int j = 0; j < R; j++) {
      for (int o = 8; o > 0; o >>= 1) s[q][j] += __shfl_xor_sync(0xffffffffu, s[q][j], o);
      if (l == j && row0 + j < n) y[(long long)q * n + row0 + j] += sc * s[q][j];
    }
  }
}

#define LORA_UP(NAME, R)                                                                                            \
  extern "C" __global__ void __launch_bounds__(256)                                                                 \
      NAME(const float* t, const __nv_bfloat16* b0, const __nv_bfloat16* b1, const __nv_bfloat16* b2, float* y0,    \
           float* y1, float* y2, int n0, int n1, int n2, float s0, float s1, float s2, int rank, int rows) {        \
    lora_up_t<R>(t, b0, b1, b2, y0, y1, y2, n0, n1, n2, s0, s1, s2, rank, rows);                                    \
  }
LORA_UP(lora_up_w1, 1)

// a bf16 [r][k] (a LoRA's A) as f32 [k][r], for its product with B
extern "C" __global__ void q3_t_bf16(const __nv_bfloat16* a, float* o, int r, int k) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)r * k) return;
  int row = (int)(i / k), c = (int)(i % k);
  o[(long long)c * r + row] = __bfloat162float(a[i]);
}

// y += a x (n values)
extern "C" __global__ void q3_axpy(float* y, const float* x, float a, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}

// A LoRA's side product for one row, for up to three projections that share their input (a group: q, k, v; gate,
// up; o; down), in two launches instead of three a projection. Pointers for the group's members come as three
// slots (unused ones null).
//
// lora_down: t[g][r] = sum_k bf16(x[k]) A_g[r][k], f32 sums (x rounded to bf16 as the bf16 product takes it). One
// block a (r, g), 256 threads striding k (a multiple of 2).
extern "C" __global__ void lora_down(const float* x, const __nv_bfloat16* a0, const __nv_bfloat16* a1,
                                     const __nv_bfloat16* a2, float* t, int k, int rank) {
  int r = blockIdx.x, g = blockIdx.y;
  const __nv_bfloat16* a = g == 0 ? a0 : (g == 1 ? a1 : a2);
  const __nv_bfloat16* ar = a + (long long)r * k;
  float s = 0.f;
  for (int i = threadIdx.x; i < k; i += blockDim.x)
    s += __bfloat162float(__float2bfloat16_rn(x[i])) * __bfloat162float(ar[i]);
  __shared__ float red[32];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (threadIdx.x == 0) t[g * rank + r] = s;
  }
}

// lora_up: y_g[n] += sc_g * sum_r bf16(t[g][r]) B_g[n][r], for n < n_g. One warp an output row (rank a multiple of
// 32), 8 warps a block; blocks along x over the widest member's rows, y the member.
extern "C" __global__ void lora_up(const float* t, const __nv_bfloat16* b0, const __nv_bfloat16* b1,
                                   const __nv_bfloat16* b2, float* y0, float* y1, float* y2, int n0, int n1, int n2,
                                   float s0, float s1, float s2, int rank) {
  int g = blockIdx.y;
  const __nv_bfloat16* b = g == 0 ? b0 : (g == 1 ? b1 : b2);
  float* y = g == 0 ? y0 : (g == 1 ? y1 : y2);
  int n = g == 0 ? n0 : (g == 1 ? n1 : n2);
  float sc = g == 0 ? s0 : (g == 1 ? s1 : s2);
  int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= n) return;
  const __nv_bfloat16* br = b + (long long)row * rank;
  const float* tg = t + g * rank;
  float s = 0.f;
  for (int i = lane; i < rank; i += 32) s += __bfloat162float(__float2bfloat16_rn(tg[i])) * __bfloat162float(br[i]);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if (lane == 0) y[row] += sc * s;
}
