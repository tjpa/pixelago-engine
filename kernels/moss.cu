#include "half.h"
// MOSS-Image row kernels (compiled after fx_kernels.cu, whose helpers they use: hadamard, quantize, block_sum, dq).
// One block of NT (256) threads a row unless noted; rows live in shared memory while a kernel works on them.
//   moss_mnq    RMSNorm (with modulation, or plain), Hadamard rotation, int8 row quantization
//   moss_qkv2   dequantize q, k, v; per-head RMSNorm of q and k; split-half RoPE (hd 128, a block a row, a warp a head)
//   moss_fqkv   the same for F32 q, k, v with biases (the text embedder; a block a row and head)
//   moss_rq     Hadamard rotation and int8 quantization of F32 rows (moss_rq_g: rows wider than shared memory;
//               moss_rq_swiglu: of silu(g) * u, the SwiGLU step before a linear, in one pass)
//   moss_res    gated residual x += gate * dq(c)
//   moss_situq  situ of the [hidden | gate] halves of a dequantized int32 row, rotation, quantization
//   moss_situ   situ of two F32 matrices with biases (the text embedder's FFN)
//   moss_norm   RMSNorm (with modulation, or plain) of F32 rows, F32 out
//   moss_bias   add a bias to every row
//   moss_unpatch  the final [S, 128] rows to the latent [128, H, W]


// situ(h, g) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(h / 25): the soft-capped gated activation
__device__ __forceinline__ float situ(float h, float g) {
  return (4.0f * tanhf(g * 0.25f) * (1.0f / (1.0f + expf(-g)))) * (25.0f * tanhf(h * 0.04f));
}

// in place: row = rmsnorm(row) * w (* (1 + scale) + shift unless plain)
__device__ void moss_norm_row(float* row, int d, const float* w, const float* shift, const float* scale, float eps, float* red) {
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) ss += row[c] * row[c];
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT) {
    float v = row[c] * inv * w[c];
    row[c] = scale ? v * (1.0f + scale[c]) + shift[c] : v;
  }
  __syncthreads();
}

// x [rows, d] -> q8 [rows, d/4 words], xs [rows]. shift, scale: d values (both null: plain). f32: the normed rows
// written as they are to q8 (F32 [rows, d]) for a linear in another format (fx_kernels.cu `emit`)
extern "C" __global__ void __launch_bounds__(NT) moss_mnq(const float* x, const float* w, const float* shift, const float* scale,
                                                         unsigned* q8, float* xs, int d, float eps, int f32) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  for (int c = threadIdx.x; c < d; c += NT) row[c] = xr[c];
  __syncthreads();
  moss_norm_row(row, d, w, shift, scale, eps, red);
  emit(row, d, blockIdx.x, (float*)q8, xs, red, f32);
}

// rows of F32 -> rotated, quantized
extern "C" __global__ void __launch_bounds__(NT) moss_rq(const float* a, unsigned* q8, float* xs, int k) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* ar = a + (long long)blockIdx.x * k;
  for (int c = threadIdx.x; c < k; c += NT) row[c] = ar[c];
  __syncthreads();
  hadamard(row, k);
  quantize(row, k, blockIdx.x, q8, xs, red);
}

// moss_rq of silu(g) * u (SiLU as the generic silu_f32 computes it): the SwiGLU product never leaves shared memory
extern "C" __global__ void __launch_bounds__(NT) moss_rq_swiglu(const float* g, const float* u, unsigned* q8, float* xs, int k) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* gr = g + (long long)blockIdx.x * k;
  const float* ur = u + (long long)blockIdx.x * k;
  for (int c = threadIdx.x; c < k; c += NT) {
    float x = gr[c];
    row[c] = x / (1.0f + __expf(-x)) * ur[c];
  }
  __syncthreads();
  hadamard(row, k);
  quantize(row, k, blockIdx.x, q8, xs, red);
}

// moss_rq for rows too wide for shared memory: each row rotated in its own row of `scratch` (global, [rows, k])
extern "C" __global__ void __launch_bounds__(NT) moss_rq_g(const float* a, float* scratch, unsigned* q8, float* xs, int k) {
  __shared__ float red[NT / 32];
  const float* ar = a + (long long)blockIdx.x * k;
  float* row = scratch + (long long)blockIdx.x * k;
  for (int c = threadIdx.x; c < k; c += NT) row[c] = ar[c];
  __syncthreads();
  hadamard(row, k);
  quantize(row, k, blockIdx.x, q8, xs, red);
}

// per-head RMSNorm with weight, then split-half RoPE with this row's table (cs: hd/2 cos then hd/2 sin), in place
__device__ void moss_head(float* h, int hd, const float* nw, const float* cs, float eps, float* red) {
  float ss = 0.f;
  for (int c = threadIdx.x; c < hd; c += NT) ss += h[c] * h[c];
  ss = block_sum(ss, red);
  float inv = rsqrtf(ss / (float)hd + eps);
  for (int c = threadIdx.x; c < hd; c += NT) h[c] = h[c] * inv * nw[c];
  __syncthreads();
  int half = hd / 2;
  float a = 0.f, b = 0.f;
  int j = threadIdx.x;
  if (j < half) { a = h[j]; b = h[j + half]; }
  __syncthreads();
  if (j < half) {
    float co = cs[j], si = cs[half + j];
    h[j] = co * a - si * b;
    h[j + half] = si * a + co * b;
  }
  __syncthreads();
}

// the text embedder's q, k, v (block: row r, head hh): f [rows, 3 * heads * hd] F32 with bias b; qn, kn [hd]; rope
// [rows, hd] (cos | sin per row); out qh, kh, vh [heads, rows, hd] F32
extern "C" __global__ void __launch_bounds__(NT) moss_fqkv(const float* f, const float* b, const float* qn, const float* kn,
                                                          const float* rope, float* qh, float* kh, float* vh,
                                                          int rows, int heads, int hd, float eps) {
  __shared__ float h[256];
  __shared__ float red[NT / 32];
  int r = blockIdx.x, hh = blockIdx.y, d = heads * hd;
  const float* fr = f + (long long)r * 3 * d;
  const float* cs = rope + (long long)r * hd;
  long long o = ((long long)hh * rows + r) * hd;
  for (int part = 0; part < 3; part++) {
    int off = part * d + hh * hd;
    for (int i = threadIdx.x; i < hd; i += NT) h[i] = fr[off + i] + b[off + i];
    __syncthreads();
    if (part < 2) moss_head(h, hd, part == 0 ? qn : kn, cs, eps, red);
    float* dst = part == 0 ? qh : part == 1 ? kh : vh;
    for (int i = threadIdx.x; i < hd; i += NT) dst[o + i] = h[i];
    __syncthreads();
  }
}

// x [rows, d] += gate[col] * dq(c[row, col]) (gate null: 1); f32: c is F32 already (dqx)
extern "C" __global__ void __launch_bounds__(NT) moss_res(float* x, const int* c, const float* xs, const float* ws,
                                                         const float* gate, int d, int f32) {
  long long r = blockIdx.x;
  float s = xs[r];
  for (int i = threadIdx.x; i < d; i += NT) {
    float v = dqx((unsigned)c[r * d + i], s, ws[i], f32);
    x[r * d + i] += gate ? gate[i] * v : v;
  }
}

// c [rows, 2f] int32 -> a = situ(dq(c[:, :f]), dq(c[:, f:])), rotated and quantized into q8, xs2 (f32: c F32 in, a
// F32 out)
extern "C" __global__ void __launch_bounds__(NT) moss_situq(const int* c, const float* xs, const float* ws, unsigned* q8,
                                                           float* xs2, int f, int f32) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  const int* cr = c + r * 2 * f;
  for (int i = threadIdx.x; i < f; i += NT)
    row[i] = situ(dqx((unsigned)cr[i], s, ws[i], f32), dqx((unsigned)cr[f + i], s, ws[f + i], f32));
  __syncthreads();
  emit(row, f, blockIdx.x, (float*)q8, xs2, red, f32);
}

// a = situ(up + bu, gate + bg), element by element over rows x f
extern "C" __global__ void moss_situ(const float* up, const float* bu, const float* gt, const float* bg, float* a, int f, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    int col = (int)(i % f);
    a[i] = situ(up[i] + bu[col], gt[i] + bg[col]);
  }
}

// out = rmsnorm(x) * w (* (1 + scale) + shift unless plain), F32 rows
extern "C" __global__ void __launch_bounds__(NT) moss_norm(const float* x, const float* w, const float* shift, const float* scale,
                                                          float* out, int d, float eps) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const float* xr = x + (long long)blockIdx.x * d;
  for (int c = threadIdx.x; c < d; c += NT) row[c] = xr[c];
  __syncthreads();
  moss_norm_row(row, d, w, shift, scale, eps, red);
  for (int c = threadIdx.x; c < d; c += NT) out[(long long)blockIdx.x * d + c] = row[c];
}

// x [rows, d] += b
extern "C" __global__ void moss_bias(float* x, const float* b, int d, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) x[i] += b[i % d];
}

// rows [h * w, ch] (image tokens, row-major over the image) -> latent [ch, h, w]
extern "C" __global__ void moss_unpatch(const float* rows, float* lat, int ch, long long hw) {
  long long n = (long long)ch * hw;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long c = i / hw, p = i % hw;
    lat[i] = rows[p * ch + c];
  }
}

// latent [ch, h, w] -> columns off..off + ch of rows [h * w, total]
extern "C" __global__ void moss_patch(const float* lat, float* rows, int ch, long long hw, int total, int off) {
  long long n = (long long)ch * hw;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long p = i / ch, c = i % ch;
    rows[p * total + off + c] = lat[c * hw + p];
  }
}

// dst[off + i] = src[i], i < n (F32 cells)
extern "C" __global__ void moss_copy(const float* src, float* dst, long long off, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) dst[off + i] = src[i];
}

// moss_qkv2: c [rows, 3 * heads * hd] int32 (q | k | v; f32: F32 already), xs [rows], ws [3 * heads * hd] weight scales; otherwise as
// moss_fqkv (hd 128). One block of 256 threads a row: warp w takes heads w, w + 8, w + 16, ...; lane l
// keeps dims l, l + 32, l + 64, l + 96 (RoPE pairs (j, j + 64) stay in the lane), reductions by shuffles.
extern "C" __global__ void __launch_bounds__(256) moss_qkv2(const int* c, const float* xs, const float* ws, const float* qn,
                                                           const float* kn, const float* rope, float* qh, float* kh, float* vh,
                                                           int rows, int heads, float eps, int f32) {
  int r = blockIdx.x, warp = threadIdx.x >> 5, l = threadIdx.x & 31, d = heads * 128;
  const int* cr = c + (long long)r * 3 * d;
  float s = xs[r];
  const float* cs = rope + (long long)r * 128;
  float co0 = cs[l], co1 = cs[l + 32], si0 = cs[64 + l], si1 = cs[64 + l + 32];
  for (int hh = warp; hh < heads; hh += 8) {
    long long o = ((long long)hh * rows + r) * 128;
    for (int part = 0; part < 3; part++) {
      int off = part * d + hh * 128;
      float v[4];
      for (int m = 0; m < 4; m++) v[m] = dqx((unsigned)cr[off + l + 32 * m], s, ws[off + l + 32 * m], f32);
      float* dst = part == 0 ? qh : part == 1 ? kh : vh;
      if (part < 2) {
        const float* nw = part == 0 ? qn : kn;
        float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
        float inv = rsqrtf(ss / 128.0f + eps);
        for (int m = 0; m < 4; m++) v[m] = v[m] * inv * nw[l + 32 * m];
        // pairs (l, l + 64) and (l + 32, l + 96): frequencies j = l and j = l + 32
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        v[0] = co0 * a0 - si0 * b0;
        v[2] = si0 * a0 + co0 * b0;
        v[1] = co1 * a1 - si1 * b1;
        v[3] = si1 * a1 + co1 * b1;
      }
      for (int m = 0; m < 4; m++) dst[o + l + 32 * m] = v[m];
    }
  }
}

// moss_rnq: moss_res then moss_mnq of the new rows: x += gate * dq(c) (written back), then the RMSNorm (modulated or
// plain) of the new row, Hadamard rotation and int8 quantization into q8, xs2. One read of x instead of two. f32: c
// F32 in and the normed row F32 out, for a linear in another format.
extern "C" __global__ void __launch_bounds__(NT) moss_rnq(float* x, const int* c, const float* xs, const float* ws,
                                                         const float* gate, const float* w, const float* shift,
                                                         const float* scale, unsigned* q8, float* xs2, int d, float eps,
                                                         int f32) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  for (int i = threadIdx.x; i < d; i += NT) {
    float v = dqx((unsigned)c[r * d + i], s, ws[i], f32);
    float nx = x[r * d + i] + (gate ? gate[i] * v : v);
    x[r * d + i] = nx;
    row[i] = nx;
  }
  __syncthreads();
  moss_norm_row(row, d, w, shift, scale, eps, red);
  emit(row, d, blockIdx.x, (float*)q8, xs2, red, f32);
}

// o = c * xs[row] * ws[col] (int32 rows of d cells to F32)
extern "C" __global__ void moss_dq(const int* c, const float* xs, const float* ws, float* o, int d, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    o[i] = (float)c[i] * (xs[i / d] * ws[i % d]);
}

// LoRA merging. moss_deq8: w [n, k] int8 with row scales ws -> F32. moss_req8: F32 rows -> int8 (round half to even,
// scale max |v| / 127 a row), one block a row.
extern "C" __global__ void moss_deq8(const signed char* w, const float* ws, float* o, int k, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    o[i] = (float)w[i] * ws[i / k];
}
extern "C" __global__ void __launch_bounds__(NT) moss_req8(const float* f, signed char* w, float* ws, int k) {
  __shared__ float red[NT / 32];
  const float* fr = f + (long long)blockIdx.x * k;
  float am = 0.f;
  for (int c = threadIdx.x; c < k; c += NT) am = fmaxf(am, fabsf(fr[c]));
  am = block_max(am, red);
  float s = fmaxf(am / 127.0f, 1e-30f);
  for (int c = threadIdx.x; c < k; c += NT) w[(long long)blockIdx.x * k + c] = (signed char)fminf(fmaxf(rintf(fr[c] / s), -128.f), 127.f);
  if (threadIdx.x == 0) ws[blockIdx.x] = s;
}

// keys or values of the image/text tokens and of the references, one tensor: dst [heads, s + r, 128] F32 from
// a [heads, s, 128] F32 and b [heads, r, 128] FP16
extern "C" __global__ void moss_kv_cat(float* dst, const float* a, const __half* b, int heads, long long s, long long r) {
  long long n = (long long)heads * (s + r) * 128;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long c = i % 128, row = (i / 128) % (s + r), h = i / (128 * (s + r));
    dst[i] = row < s ? a[(h * s + row) * 128 + c] : __half2float(b[(h * r + row - s) * 128 + c]);
  }
}

// moss_preview: the denoised estimate x - sigma * v (v guided: vu + cfg (vc - vu)) projected to RGB with the
// FLUX.2 latent_rgb_factors: the 128 channels are 32 channels at twice the resolution (channel c * 4 + i * 2 + j is
// pixel (2y + i, 2x + j)), each mixed to RGB, then (rgb + 1) / 2 clamped to 0..1, as bytes. out: [2h, 2w, 3] u8.
__constant__ float MOSS_RGB[96] = {0.0058f, 0.0113f, 0.0073f, 0.0495f, 0.0443f, 0.0836f, -0.0099f, 0.0096f, 0.0644f, 0.2144f, 0.3009f, 0.3652f, 0.0166f, -0.0039f, -0.0054f, 0.0157f, 0.0103f, -0.0160f, -0.0398f, 0.0902f, -0.0235f, -0.0052f, 0.0095f, 0.0109f, -0.3527f, -0.2712f, -0.1666f, -0.0301f, -0.0356f, -0.0180f, -0.0107f, 0.0078f, 0.0013f, 0.0746f, 0.0090f, -0.0941f, 0.0156f, 0.0169f, 0.0070f, -0.0034f, -0.0040f, -0.0114f, 0.0032f, 0.0181f, 0.0080f, -0.0939f, -0.0008f, 0.0186f, 0.0018f, 0.0043f, 0.0104f, 0.0284f, 0.0056f, -0.0127f, -0.0024f, -0.0022f, -0.0030f, 0.1207f, -0.0026f, 0.0065f, 0.0128f, 0.0101f, 0.0142f, 0.0137f, -0.0072f, -0.0007f, 0.0095f, 0.0092f, -0.0059f, 0.0000f, -0.0077f, -0.0049f, -0.0465f, -0.0204f, -0.0312f, 0.0095f, 0.0012f, -0.0066f, 0.0290f, -0.0034f, 0.0025f, 0.0220f, 0.0169f, -0.0048f, -0.0332f, -0.0457f, -0.0468f, -0.0085f, 0.0389f, 0.0609f, -0.0076f, 0.0003f, -0.0043f, -0.0111f, -0.0460f, -0.0614f};
__constant__ float MOSS_RGB_BIAS[3] = {-0.0329f, -0.0718f, -0.0851f};
extern "C" __global__ void moss_preview(const float* x, const float* vc, const float* vu, float cfg, float sigma,
                                        unsigned char* out, int h, int w) {
  long long hw = (long long)h * w, n = 4 * hw;
  for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; p < n; p += (long long)gridDim.x * blockDim.x) {
    int py = (int)(p / (2 * w)), px = (int)(p % (2 * w));
    long long cell = (long long)(py >> 1) * w + (px >> 1);
    int sub = (py & 1) * 2 + (px & 1);
    float r = MOSS_RGB_BIAS[0], g = MOSS_RGB_BIAS[1], b = MOSS_RGB_BIAS[2];
    for (int c = 0; c < 32; c++) {
      long long i = (long long)(c * 4 + sub) * hw + cell;
      float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
      float d = x[i] - sigma * v;
      r += d * MOSS_RGB[c * 3];
      g += d * MOSS_RGB[c * 3 + 1];
      b += d * MOSS_RGB[c * 3 + 2];
    }
    out[p * 3] = (unsigned char)(fminf(fmaxf((r + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
    out[p * 3 + 1] = (unsigned char)(fminf(fmaxf((g + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
    out[p * 3 + 2] = (unsigned char)(fminf(fmaxf((b + 1.f) * 0.5f, 0.f), 1.f) * 255.f);
  }
}
