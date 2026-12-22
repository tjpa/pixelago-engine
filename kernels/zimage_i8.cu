// Z-Image's int8 convrot blocks, fused (models/zimage/dit.rs; compiled after fx_kernels.cu, whose helpers they use:
// hadamard, quantize, block_sum). The same arithmetic as the unfused path (norm, rotation and row quantization of a
// linear's input; dequantization c * xs[row] * ws[col] of its int32 output), without the F32 round trips between.
// One block of NT (256) threads a row unless noted; a row lives in shared memory while a kernel works on it.
//   zi8_nq       RMSNorm (times 1 + scale, or plain), Hadamard rotation, int8 row quantization
//   zi8_qk       one head of q, k or v from the int32 qkv product: dequantized, RMS-normalized, RoPE (64 threads)
//   zi8_gate_add x += tanh(gate) * RMSNorm(dq(c) * vs) * w (the gated residual through the block's second norm)
//   zi8_swiq     silu(dq(c1)) * dq(c3), rotated and quantized (the FFN's w2 input)

// x row -> RMSNorm(x) * w (* (1 + scale)) -> rotated -> q8, xs
extern "C" __global__ void __launch_bounds__(NT) zi8_nq(const float* x, const float* w, const float* scale, unsigned* q8,
                                                       float* xs, int d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) { float v = xr[c]; row[c] = v; ss += v * v; }
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT) {
    float v = row[c] * inv * w[c];
    row[c] = scale ? v * (1.f + scale[c]) : v;
  }
  __syncthreads();
  hadamard(row, d);
  quantize(row, d, blockIdx.x, q8, xs, red);
}

// One head of one row of the int32 qkv product (row r at c + r * ld, the head's 128 columns from col + head * 128),
// dequantized with xs[r] and ws[col...], RMS-normalized with weight nw (null: none) and eps, rotated by RoPE on
// adjacent pairs (pe: per row 64 (cos, sin) pairs; null: none), written to o[head][r][0..128]. As flux2.cu's qk_rope.
extern "C" __global__ void zi8_qk(const int* c, const float* xs, const float* ws, long long ld, int col, const float* nw,
                                  float eps, const float* pe, float* o, int n_all) {
  __shared__ float sh[2];
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const int* cr = c + (long long)r * ld + col + h * 128;
  const float* wr = ws + col + h * 128;
  float s = xs[r];
  float a = (float)cr[2 * j] * (s * wr[2 * j]), b = (float)cr[2 * j + 1] * (s * wr[2 * j + 1]);
  if (nw) {
    float q = a * a + b * b;
    for (int k = 16; k > 0; k >>= 1) q += __shfl_xor_sync(0xffffffffu, q, k);
    if ((j & 31) == 0) sh[j >> 5] = q;
    __syncthreads();
    float rms = rsqrtf((sh[0] + sh[1]) / 128.f + eps);
    a = a * rms * nw[2 * j];
    b = b * rms * nw[2 * j + 1];
  }
  if (pe) {
    const float* p = pe + ((long long)r * 64 + j) * 2;
    float cs = p[0], sn = p[1];
    float a2 = cs * a - sn * b, b2 = sn * a + cs * b;
    a = a2; b = b2;
  }
  float* out = o + ((long long)h * n_all + r) * 128;
  out[2 * j] = a;
  out[2 * j + 1] = b;
}

// x += tanh(gate) * RMSNorm(dq(c) * vs) * w (gate null: no tanh(gate); vs: v_scale(m), m null: 1)
extern "C" __global__ void __launch_bounds__(NT) zi8_gate_add(float* x, const int* c, const float* xs, const float* ws,
                                                             const float* w, const float* gate, int d, float eps,
                                                             const unsigned* m) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r] * (m ? fmaxf(__uint_as_float(*m) / 16384.f, 1.f) : 1.f);
  const int* cr = c + r * d;
  float ss = 0.f;
  for (int i = threadIdx.x; i < d; i += NT) { float v = (float)cr[i] * (s * ws[i]); row[i] = v; ss += v * v; }
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)d + eps);
  float* xr = x + r * d;
  for (int i = threadIdx.x; i < d; i += NT) {
    float v = row[i] * inv * w[i];
    xr[i] += gate ? tanhf(gate[i]) * v : v;
  }
}

// silu(dq(c1)) * dq(c3) over a row of f, rotated and quantized into q8, xs2
extern "C" __global__ void __launch_bounds__(NT) zi8_swiq(const int* c1, const int* c3, const float* xs, const float* ws1,
                                                         const float* ws3, unsigned* q8, float* xs2, int f) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  for (int i = threadIdx.x; i < f; i += NT) {
    float a = (float)c1[r * f + i] * (s * ws1[i]), b = (float)c3[r * f + i] * (s * ws3[i]);
    row[i] = a / (1.f + __expf(-a)) * b;
  }
  __syncthreads();
  hadamard(row, f);
  quantize(row, f, blockIdx.x, q8, xs2, red);
}

// rows of k F32 values rotated in place by the 256-wide Hadamard blocks (its own inverse: an int8 convrot weight,
// dequantized, back to the original basis)
extern "C" __global__ void __launch_bounds__(NT) zi8_rot(float* x, int k) {
  extern __shared__ float row[];
  float* xr = x + (long long)blockIdx.x * k;
  for (int c = threadIdx.x; c < k; c += NT) row[c] = xr[c];
  __syncthreads();
  hadamard(row, k);
  for (int c = threadIdx.x; c < k; c += NT) xr[c] = row[c];
}
