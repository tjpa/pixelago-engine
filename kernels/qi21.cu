// Qwen-Image 2.1's diffusion model (models/qi21/dit.rs): the latent to tokens (one a latent cell) and back, LayerNorm
// with a modulation's scale (no shift), q/k/v to heads with a per-head RMSNorm and RoPE on adjacent pairs (written at a
// row offset, so the text's cached keys and the image's share one buffer), the fused SwiGLU's halves, tanh, tanh GELU
// and the gated residual. Activations are F32.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// [ch][H][W] -> tokens [H * W][ch]
extern "C" __global__ void qi_to_tokens(const float* x, float* o, int ch, int hw) {
  GRID_STRIDE(i, (u64)hw * ch) {
    int t = i / ch, c = i % ch;
    o[i] = x[(long long)c * hw + t];
  }
}

// tokens [H * W][ch] -> [ch][H][W]
extern "C" __global__ void qi_from_tokens(const float* t, float* x, int ch, int hw) {
  GRID_STRIDE(i, (u64)hw * ch) {
    int c = i / hw, p = i % hw;
    x[i] = t[(long long)p * ch + c];
  }
}

// x = gelu(x), tanh's approximation
extern "C" __global__ void qi_gelu_tanh(float* x, u64 n) {
  GRID_STRIDE(i, n) {
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  }
}

// x = tanh(x)
extern "C" __global__ void qi_tanh(float* x, u64 n) {
  GRID_STRIDE(i, n) x[i] = tanhf(x[i]);
}

// o [n][f] = silu(gu[:, :f]) * gu[:, f:] (the fused gate_up's product: the gate first, then up)
extern "C" __global__ void qi_swiglu(const float* gu, float* o, int f, u64 n) {
  GRID_STRIDE(i, n) {
    u64 r = i / f, c = i % f;
    float g = gu[r * 2 * f + c], u = gu[r * 2 * f + f + c];
    o[i] = g / (1.f + expf(-g)) * u;
  }
}

// x[r][c] += gate[c] * y[r][c]
extern "C" __global__ void qi_gated_add(float* x, const float* y, const float* gate, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += gate[i % d] * y[i];
}

__device__ float qi_block_sum(float v, float* sh) {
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

// o = LayerNorm(x) (no affine), then * (1 + scale) when `scale` is given (d values, shared by every row); one block of
// 256 threads a row of d.
extern "C" __global__ void __launch_bounds__(256) qi_ln_mod(const float* x, const float* scale, float* o, int d,
                                                           float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c];
  float mean = qi_block_sum(s, sh) / d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) {
    float t = xr[c] - mean;
    v += t * t;
  }
  float r = rsqrtf(qi_block_sum(v, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float y = (xr[c] - mean) * r;
    orow[c] = scale ? y * (1.f + scale[c]) : y;
  }
}

// Heads from a projection's rows: src [T][H * 128] -> o [H][TO][128] at rows off .. off + T. With `w` (128 values): an
// RMSNorm per head first; with `rope` ([T][64][2]: cos, sin for row t): RoPE on adjacent pairs, (a, b) ->
// (a cos - b sin, a sin + b cos). One block of 128 threads a (row, head).
extern "C" __global__ void __launch_bounds__(128) qi_heads(const float* src, const float* w, const float* rope,
                                                           float* o, int H, int T, int TO, int off, float eps) {
  __shared__ float sh[4];
  __shared__ float v[128];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  float x = src[(long long)t * H * 128 + h * 128 + d];
  if (w) {
    float s = x * x;
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((d & 31) == 0) sh[d >> 5] = s;
    __syncthreads();
    float tot = sh[0] + sh[1] + sh[2] + sh[3];
    x = x * rsqrtf(tot / 128.f + eps) * w[d];
  }
  if (rope) {
    v[d] = x;
    __syncthreads();
    int p = d >> 1;
    float c = rope[((long long)t * 64 + p) * 2], s = rope[((long long)t * 64 + p) * 2 + 1];
    float a = v[p * 2], b = v[p * 2 + 1];
    x = (d & 1) ? a * s + b * c : a * c - b * s;
  }
  o[((long long)h * TO + off + t) * 128 + d] = x;
}

// o [H][TO][128] rows 0 .. T = the cached [H][T][128]
// rows 0 .. TO of heads [H][T][128] into [H][TO][128]
extern "C" __global__ void qi_take_rows(const float* c, float* o, int T, int TO, u64 n) {
  GRID_STRIDE(i, n) {
    u64 h = i / ((u64)TO * 128), r = i % ((u64)TO * 128);
    o[i] = c[h * (u64)T * 128 + r];
  }
}

extern "C" __global__ void qi_put_rows(const float* c, float* o, int T, int TO, u64 n) {
  GRID_STRIDE(i, n) {
    u64 h = i / ((u64)T * 128), r = i % ((u64)T * 128);
    o[h * (u64)TO * 128 + r] = c[i];
  }
}

// qi_preview: the denoised estimate x - sigma * v (v guided: vu + cfg (vc - vu)) projected to RGB with Qwen-Image
// 2.1's latent-to-RGB factors (64 channels, a pixel a latent cell), then (rgb + 1) / 2 clamped to 0..1, as bytes.
// out: [h, w, 3].
__constant__ float QI_RGB[192] = {
    -0.0158f, -0.0115f, -0.0174f, 0.003f, 0.012f, 0.0027f, 0.0637f, 0.047f, -0.0127f, 0.036f, 0.0661f, -0.003f,
    0.0159f, 0.0181f, 0.0082f, 0.0132f, 0.0326f, 0.0169f, 0.0191f, 0.0261f, 0.0136f, -0.0146f, -0.0276f, -0.0361f,
    0.0187f, -0.0024f, -0.0072f, -0.1059f, -0.009f, 0.035f, -0.0195f, -0.0226f, -0.0138f, -0.0295f, 0.0024f, -0.0215f,
    0.0191f, -0.0393f, -0.0001f, -0.0144f, -0.0166f, -0.0272f, 0.0389f, 0.043f, 0.0445f, -0.0153f, -0.0336f, 0.0031f,
    0.0339f, 0.0122f, 0.022f, -0.0136f, -0.0078f, -0.012f, -0.034f, -0.0282f, -0.0245f, -0.0133f, -0.0176f, -0.0133f,
    0.0109f, -0.0087f, 0.0096f, -0.001f, 0.0044f, 0.0016f, 0.0301f, 0.0053f, 0.0361f, -0.0281f, -0.0205f, -0.0032f,
    -0.0725f, 0.0002f, 0.016f, -0.0036f, 0.0158f, 0.0807f, 0.0087f, 0.004f, -0.0053f, -0.026f, 0.0183f, -0.0077f,
    -0.0039f, -0.0035f, -0.0107f, -0.0026f, 0.0172f, 0.0237f, 0.0088f, 0.0078f, 0.0078f, -0.0087f, -0.031f, -0.0122f,
    -0.0027f, 0.0018f, 0.0094f, -0.0064f, 0.0292f, -0.0256f, 0.0594f, 0.1049f, 0.118f, 0.0103f, -0.0103f, -0.0026f,
    -0.0091f, 0.0025f, -0.0015f, 0.0178f, 0.0243f, 0.0292f, -0.0063f, -0.0012f, 0.0202f, 0.0452f, 0.0246f, 0.0143f,
    0.0149f, 0.027f, 0.0052f, 0.1484f, 0.0801f, 0.0804f, -0.012f, 0.004f, 0.001f, 0.0181f, 0.0051f, -0.0021f,
    0.0132f, 0.005f, 0.0019f, 0.0291f, 0.002f, 0.0092f, 0.0066f, -0.041f, -0.1314f, -0.1153f, -0.0629f, -0.0802f,
    0.0258f, 0.0378f, 0.0298f, 0.0375f, 0.1139f, 0.0468f, -0.0142f, -0.0126f, -0.0276f, 0.0339f, 0.0153f, 0.0138f,
    0.0346f, 0.0211f, 0.0267f, 0.0369f, -0.0431f, -0.0993f, -0.0052f, -0.0092f, 0.0056f, -0.0279f, 0.041f, -0.0357f,
    0.0036f, 0.0017f, -0.0083f, -0.0441f, -0.0367f, -0.0454f, -0.0001f, -0.0092f, -0.0001f, -0.0222f, -0.0183f, -0.0051f,
    0.0039f, 0.0053f, -0.0184f, -0.0094f, -0.0075f, -0.0143f, -0.0066f, -0.0088f, -0.0063f, 0.022f, 0.0074f, 0.01f,
};
__constant__ float QI_RGB_BIAS[3] = {-0.1228f, -0.1869f, -0.3083f};
extern "C" __global__ void qi_preview(const float* x, const float* vc, const float* vu, float cfg, float sigma,
                                      unsigned char* out, int h, int w) {
  long long hw = (long long)h * w;
  GRID_STRIDE(p, (u64)hw) {
    float rgb[3] = {QI_RGB_BIAS[0], QI_RGB_BIAS[1], QI_RGB_BIAS[2]};
    for (int c = 0; c < 64; c++) {
      long long i = c * hw + p;
      float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
      float d = x[i] - sigma * v;
      for (int k = 0; k < 3; k++) rgb[k] += d * QI_RGB[c * 3 + k];
    }
    for (int k = 0; k < 3; k++) out[p * 3 + k] = (unsigned char)(fminf(fmaxf((rgb[k] + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
  }
}
