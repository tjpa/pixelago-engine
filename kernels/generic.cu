// Generic kernels: one simple kernel per op, enough to bring up any model correctly. Hot paths get fused kernels later;
// a test checks each fused kernel against these. All take element counts as 64-bit values and use grid-stride loops.
#include "half.h"

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

extern "C" __global__ void add_f32(const float* a, const float* b, float* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = a[i] + b[i];
}

extern "C" __global__ void mul_f32(const float* a, const float* b, float* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = a[i] * b[i];
}

// SiLU: x * sigmoid(x)
extern "C" __global__ void silu_f32(const float* a, float* o, u64 n) {
  GRID_STRIDE(i, n) { float x = a[i]; o[i] = x / (1.0f + __expf(-x)); }
}

extern "C" __global__ void bf16_to_f32(const __nv_bfloat16* a, float* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = __bfloat162float(a[i]);
}

// round to nearest even, as torch's .to(bfloat16)
extern "C" __global__ void f32_to_bf16(const float* a, __nv_bfloat16* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = __float2bfloat16_rn(a[i]);
}

extern "C" __global__ void f16_to_f32(const __half* a, float* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = __half2float(a[i]);
}

extern "C" __global__ void f32_to_f16(const float* a, __half* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = __float2half_rn(a[i]);
}

// RMSNorm over rows of d: o = x / sqrt(mean(x^2) + eps) * w, one block of 256 threads a row, w optional (null: 1)
extern "C" __global__ void __launch_bounds__(256) rms_norm_f32(const float* x, const float* w, float* o, int d, float eps) {
  __shared__ float part[8];
  const float* xr = x + (u64)blockIdx.x * d;
  float* orow = o + (u64)blockIdx.x * d;
  float s = 0.0f;
  for (int i = threadIdx.x; i < d; i += 256) { float v = xr[i]; s += v * v; }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
  __syncthreads();
  float t = 0.0f;
  for (int i = 0; i < 8; i++) t += part[i];
  float r = rsqrtf(t / (float)d + eps);
  for (int i = threadIdx.x; i < d; i += 256) orow[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// o[r][off + c] = x[r][c]: x's rows into columns off.. of o's (rows of width w and wo)
extern "C" __global__ void copy_cols_f32(const float* x, float* o, u64 rows, u64 w, u64 wo, u64 off) {
  GRID_STRIDE(i, rows * w) { u64 r = i / w, c = i % w; o[r * wo + off + c] = x[i]; }
}

// o[r][c] = bf16(bf16(x[r][c]) * s[c]): an input scaled a column at a time as a bf16 activation is (AWQ's
// pre_quant_scale, itself bf16, applied before the product), the result held in F32
extern "C" __global__ void scale_cols_bf16(const float* x, const float* s, float* o, u64 rows, u64 w) {
  GRID_STRIDE(i, rows * w) {
    float a = __bfloat162float(__float2bfloat16_rn(x[i]));
    o[i] = __bfloat162float(__float2bfloat16_rn(a * s[i % w]));
  }
}

// torch's timestep embedding (max period 10000) on the GPU, as torch computes it there: freqs = exp(neg_ln * i / half)
// in f32 (neg_ln = -ln(10000) as f32), then [cos | sin] of t * freqs. With CUDA's own expf, cosf and sinf (as
// PyTorch's kernels call them), the same bits on every system.
extern "C" __global__ void timestep_embed_f32(float t, float neg_ln, int half, float* o) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) return;
  float f = expf(neg_ln * (float)i / (float)half);
  float a = t * f;
  o[i] = cosf(a);
  o[half + i] = sinf(a);
}
