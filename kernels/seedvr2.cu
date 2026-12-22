// SeedVR2's diffusion model (models/seedvr2/dit.rs): the noisy latent and its conditioning to 2x2 patch tokens and the
// output back, RMSNorm with AdaLN-single modulation, the gathering of each attention window's queries, keys and values
// (the window's image tokens, then the text's) with a per-head RMSNorm and RoPE, and the scattering of the windows'
// outputs back (the text's averaged over the windows), a row bias, a gated residual, SiLU and tanh GELU. Activations
// are F32.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// the noisy latent x [16][H][W] and the conditioning c [17][H][W] -> tokens [(H/2)(W/2)][4 * 33], token (r, q) the 2x2
// patch at (2r, 2q), element (py * 2 + px) * 33 + channel (x's 16 channels, then c's 17)
extern "C" __global__ void sv_patchify(const float* x, const float* c, float* o, int h, int w) {
  const int hw = (h / 2) * (w / 2), k = 4 * 33;
  GRID_STRIDE(i, (u64)hw * k) {
    int t = i / k, e = i % k, r = t / (w / 2), q = t % (w / 2);
    int p = e / 33, ch = e % 33, py = p / 2, px = p % 2;
    long long at = (long long)(2 * r + py) * w + 2 * q + px;
    o[i] = ch < 16 ? x[(long long)ch * h * w + at] : c[(long long)(ch - 16) * h * w + at];
  }
}

// tokens [(H/2)(W/2)][4 * 16] -> x [16][H][W], element (py * 2 + px) * 16 + channel
extern "C" __global__ void sv_unpatchify(const float* t, float* x, int h, int w) {
  GRID_STRIDE(i, (u64)16 * h * w) {
    int ch = i / (h * w), y = (i / w) % h, xx = i % w;
    long long tok = (long long)(y / 2) * (w / 2) + xx / 2;
    x[i] = t[tok * 64 + ((y % 2) * 2 + xx % 2) * 16 + ch];
  }
}

// x[r][c] += b[c]
extern "C" __global__ void sv_bias(float* x, const float* b, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += b[i % d];
}

// x = silu(x)
extern "C" __global__ void sv_silu(float* x, u64 n) {
  GRID_STRIDE(i, n) {
    float v = x[i];
    x[i] = v / (1.f + expf(-v));
  }
}

// x = gelu(x), tanh's approximation
extern "C" __global__ void sv_gelu_tanh(float* x, u64 n) {
  GRID_STRIDE(i, n) {
    float v = x[i];
    x[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  }
}

// A branch's modulation for one layer (attention 0, MLP 1) from the timestep's emb ([d][2][3]: per channel, per layer,
// shift, scale, gate) and the block's own (shift, scale, gate: d values each, any null for none): o [3][d] = shift,
// scale, gate, each the sum.
extern "C" __global__ void sv_mods(const float* emb, const float* shift, const float* scale, const float* gate,
                                   float* o, int layer, int d) {
  GRID_STRIDE(c, (u64)d) {
    const float* e = emb + c * 6 + layer * 3;
    o[c] = e[0] + (shift ? shift[c] : 0.f);
    o[d + c] = e[1] + (scale ? scale[c] : 0.f);
    o[2 * d + c] = e[2] + (gate ? gate[c] : 0.f);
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

// o = RMSNorm(x) (times `w` when given), then * scale + shift when `mods` is given ([3][d]: shift, scale, gate); one
// block of 256 threads a row of d.
extern "C" __global__ void __launch_bounds__(256) sv_norm_mod(const float* x, const float* w, const float* mods,
                                                             float* o, int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c] * xr[c];
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float v = xr[c] * r;
    if (w) v *= w[c];
    orow[c] = mods ? v * mods[d + c] + mods[c] : v;
  }
}

// x[r][c] += y[r][c] * gate[c] (`mods`' third row)
extern "C" __global__ void sv_gated_add(float* x, const float* y, const float* mods, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += y[i] * mods[2 * d + i % d];
}

// The windows of one run (G windows of T rows each: the window's image tokens, then the text's) gathered from the
// projections: vid [N][3 * H * 128] and txt [L][3 * H * 128] (q, k, v side by side, each H heads of 128); idx [G * T]
// says each row's token (>= 0: an image token; -1 - l: text token l). o [3][G * H][T][128] (q, k, v; head h of window
// g at g * H + h). q and k are RMSNormed per head (the image's rows by wq_v / wk_v, the text's by wq_t / wk_t) and
// rotated by rope ([G * T][64][2]: cos, sin of each adjacent pair). One block of 128 threads a (row, head, q/k/v).
extern "C" __global__ void __launch_bounds__(128) sv_gather(const float* vid, const float* txt, const int* idx,
                                                            const float* rope, const float* wq_v, const float* wk_v,
                                                            const float* wq_t, const float* wk_t, float* o, int G,
                                                            int H, int T, float eps) {
  __shared__ float sh[4];
  __shared__ float v[128];
  const int row = blockIdx.x, h = blockIdx.y, part = blockIdx.z, d = threadIdx.x;
  const int g = row / T, t = row % T, tok = idx[row];
  const long long ld = 3LL * H * 128;
  const float* src = tok >= 0 ? vid + tok * ld : txt + (long long)(-1 - tok) * ld;
  float x = src[part * H * 128 + h * 128 + d];
  if (part < 2) {
    const float* w = tok >= 0 ? (part == 0 ? wq_v : wk_v) : (part == 0 ? wq_t : wk_t);
    float s = x * x;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if ((d & 31) == 0) sh[d >> 5] = s;
    __syncthreads();
    x = x * rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / 128.f + eps) * w[d];
    v[d] = x;
    __syncthreads();
    int p = d >> 1;
    float c = rope[((long long)row * 64 + p) * 2], sn = rope[((long long)row * 64 + p) * 2 + 1];
    float a = v[p * 2], b = v[p * 2 + 1];
    x = (d & 1) ? a * sn + b * c : a * c - b * sn;
  }
  long long G_H = (long long)G * H;
  o[((part * G_H + (long long)g * H + h) * T + t) * 128 + d] = x;
}

// The run's attention output o [G * T][D] back: each image row to its token's row of vid_out [N][D]
extern "C" __global__ void sv_scatter(const float* o, const int* idx, float* vid_out, int D, u64 n) {
  GRID_STRIDE(i, n) {
    long long row = i / D;
    int tok = idx[row];
    if (tok >= 0) vid_out[(long long)tok * D + i % D] = o[i];
  }
}

// ... and the text's rows (rows nv .. nv + L of each window), summed over the run's G windows and times `inv` (one
// over every window of the pass), added to txt_out [L][D]
extern "C" __global__ void sv_text_mean(const float* o, float* txt_out, int G, int T, int nv, int L, int D, float inv) {
  GRID_STRIDE(i, (u64)L * D) {
    int l = i / D, c = i % D;
    float s = 0.f;
    for (int g = 0; g < G; g++) s += o[((long long)g * T + nv + l) * D + c];
    txt_out[i] += s * inv;
  }
}
