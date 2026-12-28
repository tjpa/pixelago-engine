#include "half.h"
// The shared linear's kernels (models::linear), after kernels/fx_kernels.cu (NT, hadamard).

// an int8 convrot weight [n, k] (rotated, a scale a row) dequantized, rotated back and rounded to bf16, as F32 (a text
// encoder's F32 product takes it so), one 256-wide chunk of a row a block: the same arithmetic in the same order as
// dequantizing (moss_deq8), rotating (zi8_rot) and rounding, so the same values
extern "C" __global__ void __launch_bounds__(NT) lin_i8_f32(const signed char* q, const float* ws, float* o, int k) {
  __shared__ float chunk[256];
  const int per = k / 256;
  const long long row = blockIdx.x / per, at = row * k + (long long)(blockIdx.x % per) * 256;
  const float s = ws[row];
  for (int c = threadIdx.x; c < 256; c += NT) chunk[c] = (float)q[at + c] * s;
  __syncthreads();
  hadamard(chunk, 256);
  for (int c = threadIdx.x; c < 256; c += NT) o[at + c] = __bfloat162float(__float2bfloat16_rn(chunk[c]));
}

// as lin_i8_f32 for any convrot group size g (a power of 4 up to 256: the Hadamard matrix h4 (x) ... (x) h4 / sqrt(g)
// over each g inputs, one radix-4 pass a base-4 digit; sc = 1 / sqrt(g), exact), one row a block, the row in shared
// memory (k floats)
extern "C" __global__ void __launch_bounds__(NT) lin_i8_f32_g(const signed char* q, const float* ws, float* o, int k,
                                                              int g, float sc) {
  extern __shared__ float row[];
  const long long at = (long long)blockIdx.x * k;
  const float s = ws[blockIdx.x];
  for (int c = threadIdx.x; c < k; c += NT) row[c] = (float)q[at + c] * s;
  __syncthreads();
  const int quads = g / 4;
  for (int stride = 1; stride < g; stride *= 4) {
    for (int t = threadIdx.x; t < k / 4; t += NT) {
      const int grp = t / quads, within = t % quads, low = within % stride, high = within / stride;
      float* b = row + grp * g + high * stride * 4 + low;
      const float a0 = b[0], a1 = b[stride], a2 = b[2 * stride], a3 = b[3 * stride];
      b[0] = a0 + a1 + a2 - a3;
      b[stride] = a0 + a1 - a2 + a3;
      b[2 * stride] = a0 - a1 + a2 + a3;
      b[3 * stride] = a1 + a2 + a3 - a0;
    }
    __syncthreads();
  }
  for (int c = threadIdx.x; c < k; c += NT) o[at + c] = __bfloat162float(__float2bfloat16_rn(row[c] * sc));
}

// ---- a LoRA beside a product (models::lora::Beside): n values, 256 threads a block ----

// o = x as bf16 (int8 values fit it exactly)
extern "C" __global__ void lora_wide(const signed char* x, __nv_bfloat16* o, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = __float2bfloat16_rn((float)x[i]);
}

// an int8 product's sums plus the LoRA's, which is in their units
extern "C" __global__ void lora_add_i32(int* c, const float* x, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] += (int)lrintf(x[i]);
}

// an F32 product plus the LoRA's
extern "C" __global__ void lora_add_f32(float* c, const float* x, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] += x[i];
}
