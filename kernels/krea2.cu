// Krea 2's diffusion model (models/krea2/dit.rs): the latent to 2x2 patch tokens and back, RMSNorm (its weight stored
// zero-centred: 1 + w, added on the host) with AdaLN-single modulation, q/k/v to heads with a per-head RMSNorm and
// RoPE on adjacent pairs, the sigmoid gate, the gated residual, the mix of the text encoder's 12 layers, a row bias
// and tanh GELU. Activations are F32.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// [ch][H][W] -> tokens [(H/2)(W/2)][ch * 4], token (r, c) = the 2x2 patch at (2r, 2c), element ch * 4 + py * 2 + px
extern "C" __global__ void k2_patchify(const float* x, float* o, int ch, int h, int w) {
  const int hw = (h / 2) * (w / 2), k = ch * 4;
  GRID_STRIDE(i, (u64)hw * k) {
    int t = i / k, e = i % k, r = t / (w / 2), c = t % (w / 2);
    int chn = e / 4, py = (e / 2) % 2, px = e % 2;
    o[i] = x[((long long)chn * h + 2 * r + py) * w + 2 * c + px];
  }
}

// the inverse: tokens [(H/2)(W/2)][ch * 4] (from row `off` of `t`) -> x [ch][H][W]
extern "C" __global__ void k2_unpatchify(const float* t, float* x, int ch, int h, int w, int off) {
  GRID_STRIDE(i, (u64)ch * h * w) {
    int chn = i / (h * w), y = (i / w) % h, xx = i % w;
    int r = y / 2, py = y % 2, c = xx / 2, px = xx % 2;
    long long tok = off + (long long)r * (w / 2) + c;
    x[i] = t[tok * (ch * 4) + chn * 4 + py * 2 + px];
  }
}

// x[r][c] += b[c]
extern "C" __global__ void k2_bias(float* x, const float* b, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += b[i % d];
}

// x = gelu(x), tanh's approximation
extern "C" __global__ void k2_gelu_tanh(float* x, u64 n) {
  GRID_STRIDE(i, n) {
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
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

// o = RMSNorm(x) * w, then * (1 + scale) + shift when `scale` is given (scale and shift: d values each, shared by every
// row); one block of 256 threads a row of d.
extern "C" __global__ void __launch_bounds__(256) k2_norm_mod(const float* x, const float* w, const float* scale,
                                                             const float* shift, float* o, int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c] * xr[c];
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float v = xr[c] * r * w[c];
    orow[c] = scale ? v * (1.f + scale[c]) + shift[c] : v;
  }
}

// Heads from a projection's rows: src [G * T rows][H * 128] (group g's T rows, H heads side by side) -> o [G * H][T][128]
// (head h of group g at g * H + h). With `w` (128 values): an RMSNorm per head first; with `rope` ([T][64][2]: cos, sin
// for row t): RoPE on adjacent pairs, (a, b) -> (a cos - b sin, a sin + b cos). One block of 128 threads a (row, head).
extern "C" __global__ void __launch_bounds__(128) k2_heads(const float* src, const float* w, const float* rope,
                                                           float* o, int G, int H, int T, float eps) {
  __shared__ float sh[9];
  __shared__ float v[128];
  const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int g = row / T, t = row % T;
  float x = src[(long long)row * H * 128 + h * 128 + d];
  if (w) {
    // block_sum over 128 threads: the four warps' sums (sh[4..7] stay as the last call left them, so clear them)
    if (d < 9) sh[d] = 0.f;
    __syncthreads();
    float s = x * x;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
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
  o[(((long long)g * H + h) * T + t) * 128 + d] = x;
}

// a = a * sigmoid(g), both [n]
extern "C" __global__ void k2_sigmoid_gate(float* a, const float* g, u64 n) {
  GRID_STRIDE(i, n) a[i] *= 1.f / (1.f + expf(-g[i]));
}

// x[r][c] += gate[c] * y[r][c] (gate null: 1)
extern "C" __global__ void k2_gated_add(float* x, const float* y, const float* gate, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += (gate ? gate[i % d] : 1.f) * y[i];
}

// The text adapter's mix of the layers: x [T][L][d] -> o [T][d], o[t][c] = sum_l p[l] x[t][l][c]
extern "C" __global__ void k2_mix_layers(const float* x, const float* p, float* o, int L, int d, u64 n) {
  GRID_STRIDE(i, n) {
    u64 t = i / d, c = i % d;
    float s = 0.f;
    for (int l = 0; l < L; l++) s += p[l] * x[(t * L + l) * d + c];
    o[i] = s;
  }
}

// o[c] = a[c] + b[c] (the per-block modulation: the shared vector plus the block's own)
extern "C" __global__ void k2_add(const float* a, const float* b, float* o, u64 n) {
  GRID_STRIDE(i, n) o[i] = a[i] + b[i];
}

// k2_preview: the denoised estimate x - sigma * v (v guided: vu + cfg (vc - vu)) projected to RGB with the Wan 2.1
// latent's RGB preview factors (16 channels, a pixel a latent cell), then (rgb + 1) / 2 clamped to 0..1, as bytes.
// out: [h, w, 3].
__constant__ float K2_RGB[48] = {-0.1299f, -0.1692f, 0.2932f, 0.0671f, 0.0406f, 0.0442f, 0.3568f, 0.2548f, 0.1747f, 0.0372f, 0.2344f, 0.1420f,
                                 0.0313f, 0.0189f, -0.0328f, 0.0296f, -0.0956f, -0.0665f, -0.3477f, -0.4059f, -0.2925f, 0.0166f, 0.1902f, 0.1975f,
                                 -0.0412f, 0.0267f, -0.1364f, -0.1293f, 0.0740f, 0.1636f, 0.0680f, 0.3019f, 0.1128f, 0.0032f, 0.0581f, 0.0639f,
                                 -0.1251f, 0.0927f, 0.1699f, 0.0060f, -0.0633f, 0.0005f, 0.3477f, 0.2275f, 0.2950f, 0.1984f, 0.0913f, 0.1861f};
__constant__ float K2_RGB_BIAS[3] = {-0.1835f, -0.0868f, -0.3360f};
extern "C" __global__ void k2_preview(const float* x, const float* vc, const float* vu, float cfg, float sigma, unsigned char* out, int h, int w) {
  long long hw = (long long)h * w;
  GRID_STRIDE(p, (u64)hw) {
    float rgb[3] = {K2_RGB_BIAS[0], K2_RGB_BIAS[1], K2_RGB_BIAS[2]};
    for (int c = 0; c < 16; c++) {
      long long i = c * hw + p;
      float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
      float d = x[i] - sigma * v;
      for (int k = 0; k < 3; k++) rgb[k] += d * K2_RGB[c * 3 + k];
    }
    for (int k = 0; k < 3; k++) out[p * 3 + k] = (unsigned char)(fminf(fmaxf((rgb[k] + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
  }
}
