// FLUX.2's DiT (models/flux2/dit.rs): the latent to tokens and back, the modulated LayerNorm, q/k RMSNorm with RoPE
// on adjacent pairs written into the attention's head-major layout, SwiGLU, and the gated residuals. Activations are
// F32.
#include "half.h"

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// [c][p] -> [p][c] (the latent's channels-first image to one token a pixel), and back
extern "C" __global__ void chw_to_tokens(const float* x, float* o, u64 c, u64 p) {
  GRID_STRIDE(i, c * p) { u64 ch = i / p, px = i % p; o[px * c + ch] = x[i]; }
}
extern "C" __global__ void tokens_to_chw(const float* x, float* o, u64 c, u64 p) {
  GRID_STRIDE(i, c * p) { u64 ch = i / p, px = i % p; o[i] = x[px * c + ch]; }
}

// the sum of v over the block (256 threads)
__device__ float block_sum(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float t = threadIdx.x < 8 ? sh[threadIdx.x] : 0.f;
  if (w == 0)
    for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  if (threadIdx.x == 0) sh[8] = t;
  __syncthreads();
  return sh[8];
}

// o = LayerNorm(x) (no affine, eps) * (1 + scale) + shift, over rows of d; shift and scale: d values each. One block of
// 256 threads a row; mean, then the variance of x - mean.
extern "C" __global__ void __launch_bounds__(256) ln_mod(const float* x, const float* shift, const float* scale, float* o, int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c];
  float mean = block_sum(s, sh) / d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) { float t = xr[c] - mean; v += t * t; }
  float rstd = rsqrtf(block_sum(v, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) orow[c] = (xr[c] - mean) * rstd * (1.f + scale[c]) + shift[c];
}

// One head of one row of a projection (src row r at src + r * ld + col + head * 128), RMS-normalized with weight w
// (null: none) and eps, rotated by RoPE on adjacent pairs (pe: per row 64 (cos, sin) pairs; null: none), written to
// o[head][row_off + r][0..128] (head stride n_all * 128). One block (64 threads, a pair each) a (row, head).
extern "C" __global__ void qk_rope(const float* src, long long ld, int col, const float* w, float eps, const float* pe,
                                   float* o, int n_all, int row_off) {
  __shared__ float sh[2];
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const float* x = src + (long long)r * ld + col + h * 128;
  float a = x[2 * j], b = x[2 * j + 1];
  if (w) {
    float ss = a * a + b * b;
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((j & 31) == 0) sh[j >> 5] = ss;
    __syncthreads();
    float rms = rsqrtf((sh[0] + sh[1]) / 128.f + eps);
    a = a * rms * w[2 * j];
    b = b * rms * w[2 * j + 1];
  }
  if (pe) {
    const float* p = pe + ((long long)(row_off + r) * 64 + j) * 2;
    float c = p[0], s = p[1];
    float a2 = c * a - s * b, b2 = s * a + c * b;
    a = a2; b = b2;
  }
  float* out = o + ((long long)h * n_all + row_off + r) * 128;
  out[2 * j] = a;
  out[2 * j + 1] = b;
}

// out[r][off + c] = silu(a) * b, a = src[r][col + c], b = src[r][col + f + c], c < f (torch's chunk(2) then
// silu(first) * second)
extern "C" __global__ void swiglu(const float* src, long long ld, int col, float* out, long long out_ld, int out_off, u64 rows, u64 f) {
  GRID_STRIDE(i, rows * f) {
    u64 r = i / f, c = i % f;
    float a = src[r * ld + col + c], b = src[r * ld + col + f + c];
    out[r * out_ld + out_off + c] = a / (1.f + __expf(-a)) * b;
  }
}

// x[r][c] += gate[c] * y[r][c], over rows of d
extern "C" __global__ void gate_add(float* x, const float* y, const float* gate, u64 rows, u64 d) {
  GRID_STRIDE(i, rows * d) x[i] += gate[i % d] * y[i];
}

// x - sigma * v: the denoised estimate from the predicted velocity
extern "C" __global__ void denoised(const float* x, const float* v, float* o, float sigma, u64 n) {
  GRID_STRIDE(i, n) o[i] = x[i] - sigma * v[i];
}
