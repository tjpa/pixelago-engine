// Krea 2's int8 convrot blocks, fused (models/krea2/dit.rs; compiled after fx_kernels.cu and zimage_i8.cu, whose helpers
// and kernels they use: hadamard, quantize, block_sum; zi8_qk for the heads, zi8_swiq for the MLP). The same arithmetic
// as the unfused path (norm and modulation, rotation and row quantization of a linear's input; dequantization
// c * xs[row] * ws[col] of its int32 output), without the F32 round trips between. One block of NT (256) threads a row
// unless noted; a row lives in shared memory while a kernel works on it.
//   k2i_nq      RMSNorm * w * (1 + scale) + shift, rotation, quantization (the block's q, k, v and gate input)
//   k2i_gateq   attention's output times sigmoid(dq(gate)), rotated and quantized (wo's input)
//   k2i_res_nq  x += pregate * dq(c) (wo's output), then k2i_nq of the new row with the post- norm (the MLP's input)
//   k2i_res     x += postgate * dq(c) (down's output), a grid-stride loop

extern "C" __global__ void __launch_bounds__(NT) k2i_nq(const float* x, const float* w, const float* scale,
                                                       const float* shift, unsigned* q8, float* xs, int d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) { float v = xr[c]; row[c] = v; ss += v * v; }
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT) row[c] = row[c] * inv * w[c] * (1.f + scale[c]) + shift[c];
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs, red);
}

extern "C" __global__ void __launch_bounds__(NT) k2i_gateq(const float* o, const int* cg, const float* xs,
                                                          const float* wsg, unsigned* q8, float* xs2, int d) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  for (int i = threadIdx.x; i < d; i += NT) {
    float g = (float)cg[r * d + i] * (s * wsg[i]);
    row[i] = o[r * d + i] / (1.f + expf(-g));
  }
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs2, red);
}

extern "C" __global__ void __launch_bounds__(NT) k2i_res_nq(float* x, const int* c, const float* xs, const float* ws,
                                                           const float* gate, const float* w, const float* scale,
                                                           const float* shift, unsigned* q8, float* xs2, int d,
                                                           float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  float* xr = x + r * d;
  float ss = 0.f;
  for (int i = threadIdx.x; i < d; i += NT) {
    float v = xr[i] + gate[i] * ((float)c[r * d + i] * (s * ws[i]));
    xr[i] = v;
    row[i] = v;
    ss += v * v;
  }
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)d + eps);
  for (int i = threadIdx.x; i < d; i += NT) row[i] = row[i] * inv * w[i] * (1.f + scale[i]) + shift[i];
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs2, red);
}

extern "C" __global__ void k2i_res(float* x, const int* c, const float* xs, const float* ws, const float* gate, int d,
                                   unsigned long long n) {
  for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long r = i / d, col = i % d;
    x[i] += gate[col] * ((float)c[i] * (xs[r] * ws[col]));
  }
}
