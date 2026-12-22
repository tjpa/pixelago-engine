// Z-Image's DiT (models/zimage/dit.rs: Lumina's NextDiT with Z-Image's modulation): the latent to 2x2 patch tokens
// and back, RMSNorm with modulation, the gated residual through the block's second norm, and a row bias. Activations
// are F32.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// [16][H][W] -> tokens [(H/2)(W/2)][64], token (r, c) = rows of the 2x2 patch at (2r, 2c), element (py * 2 + px) * 16 + ch
extern "C" __global__ void zi_patchify(const float* x, float* o, int ch, int h, int w) {
  const int hw = (h / 2) * (w / 2), k = ch * 4;
  GRID_STRIDE(i, (u64)hw * k) {
    int t = i / k, e = i % k, r = t / (w / 2), c = t % (w / 2);
    int py = e / (2 * ch), px = (e / ch) % 2, chn = e % ch;
    o[i] = x[((long long)chn * h + 2 * r + py) * w + 2 * c + px];
  }
}

// the inverse, negated: tokens [(H/2)(W/2)][64] (the first rows of `t`, starting at row `off`) -> -x [16][H][W]
extern "C" __global__ void zi_unpatchify_neg(const float* t, float* x, int ch, int h, int w, int off) {
  GRID_STRIDE(i, (u64)ch * h * w) {
    int chn = i / (h * w), y = (i / w) % h, xx = i % w;
    int r = y / 2, py = y % 2, c = xx / 2, px = xx % 2;
    long long tok = off + (long long)r * (w / 2) + c;
    x[i] = -t[tok * (ch * 4) + (py * 2 + px) * ch + chn];
  }
}

// x[r][c] += b[c]
extern "C" __global__ void zi_bias(float* x, const float* b, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += b[i % d];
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

// o = RMSNorm(x) * w * (1 + scale) (scale null: no modulation), over rows of d; one block of 256 threads a row
extern "C" __global__ void __launch_bounds__(256) zi_rms_mod(const float* x, const float* w, const float* scale, float* o, int d, float eps) {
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

// V's scale for the FP16 attention (ops::attention): m holds the largest |v| (as its bits; zi_absmax), the scale is
// max(m / 16384, 1), so a layer whose values stay in FP16's range is untouched
__device__ __forceinline__ float v_scale(const unsigned* m) { return fmaxf(__uint_as_float(*m) / 16384.f, 1.f); }

extern "C" __global__ void zi_zero(unsigned* m) { *m = 0u; }

// *m = max(*m, |v| bits) over n values (a non-negative float's bits order as the float)
extern "C" __global__ void zi_absmax(const float* v, unsigned* m, u64 n) {
  unsigned best = 0u;
  GRID_STRIDE(i, n) best = max(best, __float_as_uint(fabsf(v[i])));
  for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
  if ((threadIdx.x & 31) == 0) atomicMax(m, best);
}

// v /= v_scale(m)
extern "C" __global__ void zi_vscale(float* v, const unsigned* m, u64 n) {
  float s = 1.f / v_scale(m);
  GRID_STRIDE(i, n) v[i] *= s;
}

// x += tanh(gate) * RMSNorm(y * ys) * w (gate null: no tanh(gate); ys: v_scale(m), m null: 1), over rows of d; one
// block of 256 threads a row
extern "C" __global__ void __launch_bounds__(256) zi_gate_add(float* x, const float* y, const float* w, const float* gate, int d, float eps, const unsigned* m) {
  __shared__ float sh[9];
  const float* yr = y + (long long)blockIdx.x * d;
  float* xr = x + (long long)blockIdx.x * d;
  float ys = m ? v_scale(m) : 1.f;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) { float t = yr[c] * ys; s += t * t; }
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float v = yr[c] * ys * r * w[c];
    xr[c] += gate ? tanhf(gate[c]) * v : v;
  }
}

// a[i] = silu(a[i]) * b[i] (the FFN's w1 and w3 outputs; torch's F.silu(x1) * x3)
extern "C" __global__ void zi_silu_mul(float* a, const float* b, u64 n) {
  GRID_STRIDE(i, n) {
    float v = a[i];
    a[i] = v / (1.f + __expf(-v)) * b[i];
  }
}

// o[r][c] = src[c] for every row r of d (a pad token repeated)
extern "C" __global__ void zi_rows(float* o, const float* src, int d, u64 n) {
  GRID_STRIDE(i, n) o[i] = src[i % d];
}

// zi_preview: the denoised estimate x - sigma * v (v guided: vu + cfg (vc - vu)) projected to RGB with the FLUX.1
// latent's RGB preview factors (16 channels, a pixel a latent cell: 1/8 of the image's sides), then (rgb + 1) / 2
// clamped to 0..1, as bytes. out: [h, w, 3] u8.
__constant__ float ZI_RGB[48] = {-0.0346f, 0.0244f, 0.0681f, 0.0034f, 0.0210f, 0.0687f, 0.0275f, -0.0668f, -0.0433f, -0.0174f, 0.0160f, 0.0617f,
                                 0.0859f, 0.0721f, 0.0329f, 0.0004f, 0.0383f, 0.0115f, 0.0405f, 0.0861f, 0.0915f, -0.0236f, -0.0185f, -0.0259f,
                                 -0.0245f, 0.0250f, 0.1180f, 0.1008f, 0.0755f, -0.0421f, -0.0515f, 0.0201f, 0.0011f, 0.0428f, -0.0012f, -0.0036f,
                                 0.0817f, 0.0765f, 0.0749f, -0.1264f, -0.0522f, -0.1103f, -0.0280f, -0.0881f, -0.0499f, -0.1262f, -0.0982f, -0.0778f};
__constant__ float ZI_RGB_BIAS[3] = {-0.0329f, -0.0718f, -0.0851f};
extern "C" __global__ void zi_preview(const float* x, const float* vc, const float* vu, float cfg, float sigma, unsigned char* out, int h, int w) {
  long long hw = (long long)h * w;
  GRID_STRIDE(p, (u64)hw) {
    float rgb[3] = {ZI_RGB_BIAS[0], ZI_RGB_BIAS[1], ZI_RGB_BIAS[2]};
    for (int c = 0; c < 16; c++) {
      long long i = c * hw + p;
      float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
      float d = x[i] - sigma * v;
      for (int k = 0; k < 3; k++) rgb[k] += d * ZI_RGB[c * 3 + k];
    }
    for (int k = 0; k < 3; k++) out[p * 3 + k] = (unsigned char)(fminf(fmaxf((rgb[k] + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
  }
}
