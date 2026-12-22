// Ideogram 4.6's diffusion model (models/ideogram/dit.rs): the packed latent to the model's tokens and back, the text
// encoder's taps interleaved, RMSNorm with the (1 + scale) modulation, the gated residual through a second RMSNorm,
// the final layer's LayerNorm, q/k/v to heads of 256 with a per-head RMSNorm and rotate-half RoPE, a row bias and the
// latent statistics' per-channel affine map. Activations are F32.

#include "half.h"

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// The packed latent ([128][H][W], channel ch * 4 + py * 2 + px) as tokens [H * W][128], a cell a token, element
// (py * 2 + px) * 32 + ch.
extern "C" __global__ void ig_tokens(const float* x, float* o, int h, int w) {
  const int hw = h * w;
  GRID_STRIDE(i, (u64)hw * 128) {
    int t = i / 128, e = i % 128;
    int p = e / 32, ch = e % 32;
    o[i] = x[(long long)(ch * 4 + p) * hw + t];
  }
}

// The inverse, negated (the model's velocity points from noise to the image; the engine's from the image to noise):
// tokens [H * W][128] from row `off` of `t` -> x [128][H][W].
extern "C" __global__ void ig_untokens(const float* t, float* x, int h, int w, int off) {
  const int hw = h * w;
  GRID_STRIDE(i, (u64)hw * 128) {
    int c = i / hw, cell = i % hw;
    int ch = c / 4, p = c % 4;
    x[i] = -t[((long long)off + cell) * 128 + p * 32 + ch];
  }
}

// A reference's packed latent ([128][H][W], H and W even) as 4x4 tokens of the unpacked latent: token (R, C) takes
// cells (2R + dr, 2C + dc), element ((2 dr + py) * 4 + 2 dc + px) * 32 + ch from channel ch * 4 + py * 2 + px.
extern "C" __global__ void ig_ref_tokens(const float* x, float* o, int h, int w) {
  const int gw = w / 2, n = (h / 2) * gw;
  GRID_STRIDE(i, (u64)n * 512) {
    int t = i / 512, e = i % 512;
    int R = t / gw, C = t % gw;
    int pr = e / 128, pc = (e / 32) % 4, ch = e % 32;
    int dr = pr / 2, py = pr % 2, dc = pc / 2, px = pc % 2;
    o[i] = x[((long long)(ch * 4 + py * 2 + px) * h + 2 * R + dr) * w + 2 * C + dc];
  }
}

// The text encoder's taps side by side ([T][taps * width], tap k's state at k * width) interleaved as the model reads
// them: o[t][u * taps + k] = x[t][k * width + u].
extern "C" __global__ void ig_interleave(const float* x, float* o, int taps, int width, u64 n) {
  const u64 row = (u64)taps * width;
  GRID_STRIDE(i, n) {
    u64 t = i / row, e = i % row;
    u64 u = e / taps, k = e % taps;
    o[i] = x[t * row + k * width + u];
  }
}

// x[r][c] += b[c]
extern "C" __global__ void ig_bias(float* x, const float* b, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += b[i % d];
}

// o = bf16(silu(g) * up), n values: the MLP's down projection's input, for a LoRA's side product on it
extern "C" __global__ void ig_swiglu_bf16(const float* g, const float* up, __nv_bfloat16* o, u64 n) {
  GRID_STRIDE(i, n) {
    float v = g[i];
    o[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)) * up[i]);
  }
}

// x[c][...] = x[c][...] * a[c] + b[c], `plane` values a channel (the latent statistics' change of normalization)
extern "C" __global__ void ig_affine(float* x, const float* a, const float* b, u64 plane, u64 n) {
  GRID_STRIDE(i, n) {
    u64 c = i / plane;
    x[i] = x[i] * a[c] + b[c];
  }
}

__device__ float block_sum(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  int wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (lane == 0) sh[wp] = v;
  __syncthreads();
  float t = threadIdx.x < 8 ? sh[threadIdx.x] : 0.f;
  if (wp == 0)
    for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  if (threadIdx.x == 0) sh[8] = t;
  __syncthreads();
  return sh[8];
}

// o = RMSNorm(x) * w, then * (1 + scale) when `scale` is given (d values, shared by every row); one block of 256
// threads a row of d.
extern "C" __global__ void __launch_bounds__(256) ig_norm_scale(const float* x, const float* w, const float* scale,
                                                               float* o, int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c] * xr[c];
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float v = xr[c] * r * w[c];
    orow[c] = scale ? v * (1.f + scale[c]) : v;
  }
}

// The gated residual: x += tanh(gate) * RMSNorm(y) * w (gate and w: d values); one block of 256 threads a row.
extern "C" __global__ void __launch_bounds__(256) ig_gated_norm_add(float* x, const float* y, const float* w,
                                                                   const float* gate, int d, float eps) {
  __shared__ float sh[9];
  const float* yr = y + (long long)blockIdx.x * d;
  float* xr = x + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += yr[c] * yr[c];
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) xr[c] += tanhf(gate[c]) * (yr[c] * r * w[c]);
}

// The final layer's norm: o = LayerNorm(x) (no weight, no bias) * (1 + scale); one block of 256 threads a row.
extern "C" __global__ void __launch_bounds__(256) ig_layer_norm_scale(const float* x, const float* scale, float* o,
                                                                     int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c];
  float mean = block_sum(s, sh) / d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) {
    float a = xr[c] - mean;
    v += a * a;
  }
  float r = rsqrtf(block_sum(v, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) orow[c] = (xr[c] - mean) * r * (1.f + scale[c]);
}

// Heads of 256 from a projection's rows: head h of row t is src[t * ld + col + h * 256 ..] -> o [H][T][256]. With `w`
// (256 values): an RMSNorm per head first; with `rope` ([T][128][2]: cos, sin of frequency j for row t): rotate-half
// RoPE, element d < 128 -> x[d] cos_d - x[d + 128] sin_d, element d >= 128 -> x[d] cos_(d-128) + x[d - 128] sin_(d-128).
// One block of 256 threads a (row, head).
extern "C" __global__ void __launch_bounds__(256) ig_heads(const float* src, long long ld, int col, const float* w,
                                                           const float* rope, float* o, int T, float eps) {
  __shared__ float sh[9];
  __shared__ float v[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  float x = src[(long long)t * ld + col + h * 256 + d];
  if (w) {
    float r = rsqrtf(block_sum(x * x, sh) / 256.f + eps);
    x = x * r * w[d];
  }
  if (rope) {
    v[d] = x;
    __syncthreads();
    int j = d & 127;
    float c = rope[((long long)t * 128 + j) * 2], s = rope[((long long)t * 128 + j) * 2 + 1];
    x = d < 128 ? x * c - v[d + 128] * s : x * c + v[d - 128] * s;
  }
  o[((long long)h * T + t) * 256 + d] = x;
}
