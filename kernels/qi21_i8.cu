// Qwen-Image 2.1's int8 convrot blocks, fused (models/qi21/dit.rs; compiled after fx_kernels.cu and zimage_i8.cu,
// whose helpers and kernels they use: hadamard, quantize, block_sum; zi8_qk for the heads). The same arithmetic as the
// unfused path (LayerNorm and modulation, rotation and row quantization of a linear's input; dequantization
// c * xs[row] * ws[col] of its int32 output), without the F32 round trips between. One block of NT (256) threads a row
// unless noted; a row lives in shared memory while a kernel works on it.
//   qi8_lnq      LayerNorm * (1 + scale), rotation, quantization (the block's q, k and v input)
//   qi8_q        a row rotated and quantized (the attention output: to_out's input)
//   qi8_res_lnq  x += gate1 * dq(c) (to_out's output), then qi8_lnq of the new row with scale2 (the MLP's input)
//   qi8_swiq     silu(dq(gate)) * dq(up) from the fused gate_up product (rows of 2f: the gate first), rotated and
//                quantized (out's input)
//   qi8_res      x += gate2 * dq(c) (out's output), a grid-stride loop

// LayerNorm of the shared row (no affine) times (1 + scale), rotated and quantized into q8, xs at row r
__device__ void qi8_ln_rot_q(float* row, const float* scale, unsigned* q8, float* xs, int d, float eps, float* red) {
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) s += row[c];
  float mean = block_sum(s, red) / (float)d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) {
    float t = row[c] - mean;
    v += t * t;
  }
  float inv = rsqrtf(block_sum(v, red) / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT) row[c] = (row[c] - mean) * inv * (1.f + scale[c]);
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs, red);
}

extern "C" __global__ void __launch_bounds__(NT) qi8_lnq(const float* x, const float* scale, unsigned* q8, float* xs,
                                                        int d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  for (int c = threadIdx.x; c < d; c += NT) row[c] = xr[c];
  __syncthreads();
  qi8_ln_rot_q(row, scale, q8, xs, d, eps, red);
}

extern "C" __global__ void __launch_bounds__(NT) qi8_q(const float* x, unsigned* q8, float* xs, int d) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  for (int c = threadIdx.x; c < d; c += NT) row[c] = xr[c];
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs, red);
}

extern "C" __global__ void __launch_bounds__(NT) qi8_res_lnq(float* x, const int* c, const float* xs, const float* ws,
                                                            const float* gate, const float* scale, unsigned* q8,
                                                            float* xs2, int d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  float* xr = x + r * d;
  for (int i = threadIdx.x; i < d; i += NT) {
    float v = xr[i] + gate[i] * ((float)c[r * d + i] * (s * ws[i]));
    xr[i] = v;
    row[i] = v;
  }
  __syncthreads();
  qi8_ln_rot_q(row, scale, q8, xs2, d, eps, red);
}

extern "C" __global__ void __launch_bounds__(NT) qi8_swiq(const int* c, const float* xs, const float* ws, unsigned* q8,
                                                         float* xs2, int f) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  const int* cr = c + r * 2 * f;
  for (int i = threadIdx.x; i < f; i += NT) {
    float g = (float)cr[i] * (s * ws[i]), u = (float)cr[f + i] * (s * ws[f + i]);
    row[i] = g / (1.f + __expf(-g)) * u;
  }
  __syncthreads();
  hadamard(row, f);
  quantize(row, f, blockIdx.x, q8, xs2, red);
}

extern "C" __global__ void qi8_res(float* x, const int* c, const float* xs, const float* ws, const float* gate, int d,
                                   unsigned long long n) {
  for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long r = i / d, col = i % d;
    x[i] += gate[col] * ((float)c[i] * (xs[r] * ws[col]));
  }
}
