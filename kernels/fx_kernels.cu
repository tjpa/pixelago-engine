// Fused row kernels for the DiT block, each replacing a chain of elementwise and row operations. Arrays are 32-bit
// cells (F32 as bits, or U32); one block of 256 threads a row (qkv: a row and a head).
// Every kernel takes the same arguments: six arrays and a parameter block (U32; F32 parameters as bits).
//   nq   norm + modulation, Hadamard rotation, int8 row quantization       x, P, m, q8, xs
//   rq   Hadamard rotation, int8 row quantization                          a, q8, xs
//   rnq  gated residual, then nq of the new rows                           x, c, P, xs, m, q8
//   sq   SwiGLU of the int32 GEMM output, rotation, quantization           c, P, xs, q8
//   res  gated residual, with per-segment sums of squares of the new rows  x, c, P, xs, m, ps
//   qkv  dequantize q, k, v; RMS-normalize q and k per head; RoPE          c, P, xs, qh, kh, vh
//   tq   (text encoder) one of q, k, v: dequantize, per-head norm, RoPE    c, P, xs, invf, o
//   s2q  (text encoder) SwiGLU of two int32 GEMM outputs, rotation, quant  cg, cu, P, xs, q8, rot
//   vnorm (VAE) RMSNorm with weight, F32 out                               x, P, out
//   vqkv  (VAE) bias, q/k RMS norm per head, 2D RoPE, tile-head-major q/k/v  c, P, invf, qh, kh, vh
//   bresn (VAE) bias, gated residual, then optionally RMSNorm into out      h, c, P, out
//   bsw   (VAE) bias, SwiGLU                                               c, P, out
//   vblend (VAE) the tiles' blend into the image                          dt, b0, b1, plan
//   noise  standard normal noise from a seed (counter-based, Box-Muller)   out
// nq, rnq and res take a `plain` flag: no modulation and no gate (the text encoder's norms and residuals), which is
// what modulation 0 and gate 1 compute.
// The formulas and operation order follow the unfused operations, one tensor operation at a time; sums run in a
// different order, so results can differ in the last bits.

struct Px { unsigned v[12]; };

#define NT 256

__device__ __forceinline__ float fb(unsigned u) { return __uint_as_float(u); }

// dequantize a GEMM output cell: int32 times (row scale times column weight scale)
__device__ __forceinline__ float dq(unsigned c, float xsv, float w) { return (float)(int)c * (xsv * w); }

// A product's value: an int32 one dequantized (dq), or, for linears in another format (f32 set: their products made by
// the shared linear, already F32), the value itself.
__device__ __forceinline__ float dqx(unsigned c, float xsv, float w, unsigned f32) {
  return f32 ? __uint_as_float(c) : dq(c, xsv, w);
}


__device__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < NT / 32; i++) s += red[i];
  __syncthreads();
  return s;
}

template <int BT = NT>
__device__ float block_max(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < BT / 32; i++) s = fmaxf(s, red[i]);
  __syncthreads();
  return s;
}

// row (k cells, k a multiple of 256) times the 256 x 256 Hadamard matrix of each 256-cell chunk: H = h4 (x) h4 (x)
// h4 (x) h4 / 16, h4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], one radix-4 pass a base-4 digit
template <int BT = NT>
__device__ void hadamard(float* row, int k) {
  for (int st = 0; st < 4; st++) {
    int stride = 1 << (2 * st);
    for (int g = threadIdx.x; g < k / 4; g += BT) {
      int chunk = g >> 6, within = g & 63, low = within % stride, high = within / stride;
      float* b = row + chunk * 256 + high * stride * 4 + low;
      float a0 = b[0], a1 = b[stride], a2 = b[2 * stride], a3 = b[3 * stride];
      b[0] = a0 + a1 + a2 - a3;
      b[stride] = a0 + a1 - a2 + a3;
      b[2 * stride] = a0 - a1 + a2 + a3;
      b[3 * stride] = a1 + a2 + a3 - a0;
    }
    __syncthreads();
  }
  for (int c = threadIdx.x; c < k; c += BT) row[c] *= 0.0625f;
  __syncthreads();
}

// row r of k cells to int8 (round half to even, clamped), 4 a word little-endian into q8 (k / 4 words a row), and its
// scale max(max |v| / 127, 1e-30) into xs[r]
template <int BT = NT>
__device__ void quantize(const float* row, int k, int r, unsigned* q8, float* xs, float* red) {
  float am = 0.f;
  for (int c = threadIdx.x; c < k; c += BT) am = fmaxf(am, fabsf(row[c]));
  am = block_max<BT>(am, red);
  float s = fmaxf(am / 127.0f, 1e-30f);
  for (int wd = threadIdx.x; wd < k / 4; wd += BT) {
    unsigned word = 0;
    for (int i = 0; i < 4; i++) {
      float q = fminf(fmaxf(rintf(row[4 * wd + i] / s), -128.f), 127.f);
      word |= (unsigned)(((int)q + 256) & 255) << (8 * i);
    }
    q8[(long long)r * (k / 4) + wd] = word;
  }
  if (threadIdx.x == 0) xs[r] = s;
}

// A row ready for the next product: rotated and quantized for an int8 convrot linear, or (f32) written as it is to
// out (F32, k a row) for a linear in another format, which the shared linear multiplies.
template <int BT = NT>
__device__ void emit(float* row, int k, int r, float* out, float* xs, float* red, unsigned f32) {
  if (f32) {
    for (int c = threadIdx.x; c < k; c += BT) out[(long long)r * k + c] = row[c];
    return;
  }
  hadamard<BT>(row, k);
  quantize<BT>(row, k, r, (unsigned*)out, xs, red);
}

// RMSNorm with modulation of row (d cells) in place: h = x * inv * w[c] * (1 + m[soff + t + c]) + m[hoff + t + c]
__device__ void norm_mod(float* row, int d, float ss, float eps, const float* P, int woff, const float* m, int soff,
                         int hoff, int t) {
  float inv = 1.0f / sqrtf(ss / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT)
    row[c] = ((row[c] * inv) * P[woff + c]) * (1.0f + m[soff + t + c]) + m[hoff + t + c];
  __syncthreads();
}

// RMSNorm of row (d cells) in place, no modulation: h = x * inv * w[c]
__device__ void norm_plain(float* row, int d, float ss, float eps, const float* P, int woff) {
  float inv = 1.0f / sqrtf(ss / (float)d + eps);
  for (int c = threadIdx.x; c < d; c += NT) row[c] = (row[c] * inv) * P[woff + c];
  __syncthreads();
}

// nq. p: d, tt, eps, woff, soff, hoff, ts, plain, f32 (the output in F32: `emit`)
extern "C" __global__ void __launch_bounds__(NT) fx_nq(float* x, float* P, float* m, float* q8, float* xs, float* a5, Px p) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  int r = blockIdx.x, d = p.v[0], t = r < (int)p.v[1] ? (int)p.v[6] : 0;
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) { float v = x[(long long)r * d + c]; row[c] = v; ss += v * v; }
  ss = block_sum(ss, red);
  if (p.v[7]) norm_plain(row, d, ss, fb(p.v[2]), P, p.v[3]);
  else norm_mod(row, d, ss, fb(p.v[2]), P, p.v[3], m, p.v[4], p.v[5], t);
  emit(row, d, r, q8, xs, red, p.v[8]);
}

// rq. p: k
extern "C" __global__ void __launch_bounds__(NT) fx_rq(float* a, float* q8, float* xs, float* a3, float* a4, float* a5, Px p) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  int r = blockIdx.x, k = p.v[0];
  for (int c = threadIdx.x; c < k; c += NT) row[c] = a[(long long)r * k + c];
  __syncthreads();
  hadamard(row, k);
  quantize(row, k, r, (unsigned*)q8, xs, red);
}

// rnq: x[r, c] += m[goff + t + c] * dq(cc[r, c], xs[r], P[wres + c]), then nq of the new row.
// p: d, tt, eps, wres, goff, wn, soff, hoff, ts, plain, f32 (products and the output in F32: `emit`)
extern "C" __global__ void __launch_bounds__(NT) fx_rnq(float* x, float* cc, float* P, float* xs, float* m, float* q8, Px p) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  int r = blockIdx.x, d = p.v[0], t = r < (int)p.v[1] ? (int)p.v[8] : 0;
  float xsv = xs[r];
  const unsigned* c = (const unsigned*)cc + (long long)r * d;
  float ss = 0.f;
  for (int j = threadIdx.x; j < d; j += NT) {
    float g = dqx(c[j], xsv, P[p.v[3] + j], p.v[10]);
    float v = x[(long long)r * d + j] + (p.v[9] ? g : g * m[p.v[4] + t + j]);
    x[(long long)r * d + j] = v;
    row[j] = v;
    ss += v * v;
  }
  ss = block_sum(ss, red);
  if (p.v[9]) norm_plain(row, d, ss, fb(p.v[2]), P, p.v[5]);
  else norm_mod(row, d, ss, fb(p.v[2]), P, p.v[5], m, p.v[6], p.v[7], t);
  emit(row, d, r, q8, xs, red, p.v[10]);
}

// sq: a[c] = silu(dq(cc[r, c])) * dq(cc[r, f + c]) (cc 2f a row, weight scales P[woff + c], P[woff + f + c]), then rq.
// p: f, woff, f32
// (1,024 threads a block: its row of f floats in shared memory allows one block an SM, so the block is the SM's warps)
#define SQT 1024
extern "C" __global__ void __launch_bounds__(SQT) fx_sq(float* cc, float* P, float* xs, float* q8, float* a4, float* a5, Px p) {
  extern __shared__ float row[];
  __shared__ float red[SQT / 32];
  int r = blockIdx.x, f = p.v[0], wo = p.v[1];
  float xsv = xs[r];
  const unsigned* c = (const unsigned*)cc + (long long)r * 2 * f;
  for (int j = threadIdx.x; j < f; j += SQT) {
    float g = dqx(c[j], xsv, P[wo + j], p.v[2]), u = dqx(c[f + j], xsv, P[wo + f + j], p.v[2]);
    row[j] = (g / (1.0f + expf(-g))) * u;
  }
  __syncthreads();
  emit<SQT>(row, f, r, q8, xs, red, p.v[2]);
}

// res: x[r, c] += m[goff + t + c] * dq(cc[r, c], xs[r], P[woff + c]); ps[r * nseg + s] = sum of the new x^2 over
// segment s. p: d, tt, woff, goff, ts, nseg, plain, f32
extern "C" __global__ void __launch_bounds__(NT) fx_res(float* x, float* cc, float* P, float* xs, float* m, float* ps, Px p) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, d = p.v[0], t = r < (int)p.v[1] ? (int)p.v[4] : 0, nseg = p.v[5], seg = d / nseg;
  float xsv = xs[r];
  const unsigned* c = (const unsigned*)cc + (long long)r * d;
  for (int s = 0; s < nseg; s++) {
    float ss = 0.f;
    for (int j = s * seg + threadIdx.x; j < (s + 1) * seg; j += NT) {
      float g = dqx(c[j], xsv, P[p.v[2] + j], p.v[7]);
      float v = x[(long long)r * d + j] + (p.v[6] ? g : g * m[p.v[3] + t + j]);
      x[(long long)r * d + j] = v;
      ss += v * v;
    }
    ss = block_sum(ss, red);
    if (threadIdx.x == 0) ps[r * nseg + s] = ss;
  }
}

// qkv: one block of 128 threads a (row, head). q and k: dq, RMS-normalized over the head's 128 values (eps), times the
// q / k norm weights, RoPE on dims 0..47 paired with 48..95 (each row's position, time, row and column, three floats at
// xs[poff + 3 * row]; frequencies P[0..16)); v: dq. Head-major outputs [head][row][128]. The product may be of some of
// the s rows only: cc's first is row r0 (xs is every row's); and the outputs of some of the heads: from head h0.
// p: nc, ao, s, r0, poff, eps, h0, wsoff, qnoff, knoff, heads (made), f32
extern "C" __global__ void __launch_bounds__(128) fx_qkv(float* cc, float* P, float* xs, float* qh, float* kh, float* vh, Px p) {
  __shared__ float y[128];
  __shared__ float red[4];
  int r = blockIdx.x + p.v[3], hd = blockIdx.y + p.v[6], j = threadIdx.x;
  int nc = p.v[0], ao = p.v[1], s = p.v[2], wsoff = p.v[7];
  float eps = fb(p.v[5]), xsv = xs[r];
  const unsigned* c = (const unsigned*)cc + (long long)blockIdx.x * nc;
  long long ob = ((long long)blockIdx.y * s + r) * 128;
  const float* pos = xs + p.v[4] + (long long)r * 3;
  float pt = pos[0], ph = pos[1], pw = pos[2];
  for (int w = 0; w < 2; w++) {
    int coff = w * ao, noff = w == 0 ? p.v[8] : p.v[9];
    float* o = w == 0 ? qh : kh;
    float f = dqx(c[coff + hd * 128 + j], xsv, P[wsoff + coff + hd * 128 + j], p.v[11]);
    float v = f * f;
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float ss = red[0] + red[1] + red[2] + red[3];
    float inv = 1.0f / sqrtf(ss / 128.0f + eps);
    y[j] = (f * inv) * P[noff + j];
    __syncthreads();
    if (j < 48) {
      float ang = (j < 16 ? pt : j < 32 ? ph : pw) * P[j % 16];
      float cs = cosf(ang), sn = sinf(ang), a = y[j], b = y[j + 48];
      o[ob + j] = a * cs - b * sn;
      o[ob + j + 48] = b * cs + a * sn;
    } else if (j >= 96) {
      o[ob + j] = y[j];
    }
    __syncthreads();
  }
  vh[ob + j] = dqx(c[2 * ao + hd * 128 + j], xsv, P[wsoff + 2 * ao + hd * 128 + j], p.v[11]);
}

// tq: one of the text encoder's q, k, v, one block of 128 threads a (row, head): dequantize (weight scales at
// P[woff + head * 128 + j]); if norm, RMS-normalize over the head (eps) times P[noff + j], then RoPE on the pairs
// (j, j + 64), angle row * invf[j], or with own the row's own angles invf[row * 64 + j] (a prompt with pictures);
// head-major output o[(head * s + row) * 128 + j]. p: nc, nh, s, eps, norm, woff, noff, own
extern "C" __global__ void __launch_bounds__(128) fx_tq(float* cc, float* P, float* xs, float* invf, float* o, float* a5, Px p) {
  __shared__ float y[128];
  __shared__ float red[4];
  int r = blockIdx.x, hd = blockIdx.y, j = threadIdx.x;
  int nc = p.v[0], s = p.v[2], norm = p.v[4], woff = p.v[5], noff = p.v[6];
  float f = dq(((const unsigned*)cc)[(long long)r * nc + hd * 128 + j], xs[r], P[woff + hd * 128 + j]);
  long long ob = ((long long)hd * s + r) * 128;
  if (!norm) { o[ob + j] = f; return; }
  float v = f * f;
  for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
  if ((j & 31) == 0) red[j >> 5] = v;
  __syncthreads();
  float ss = red[0] + red[1] + red[2] + red[3];
  float inv = 1.0f / sqrtf(ss / 128.0f + fb(p.v[3]));
  y[j] = (f * inv) * P[noff + j];
  __syncthreads();
  if (j < 64) {
    float ang = p.v[7] ? invf[(long long)r * 64 + j] : (float)r * invf[j];
    float cs = cosf(ang), sn = sinf(ang), a = y[j], b = y[j + 64];
    o[ob + j] = a * cs - b * sn;
    o[ob + j + 64] = b * cs + a * sn;
  }
}

// s2q: a[c] = silu(dq(cg[r, c])) * dq(cu[r, c]) (weight scales P[wg + c], P[wu + c]), rotated and quantized like rq,
// a 256-cell chunk at a time through rot (rows too long for shared memory). p: f, wg, wu
extern "C" __global__ void __launch_bounds__(NT) fx_s2q(float* cg, float* cu, float* P, float* xs, float* q8, float* rot, Px p) {
  __shared__ float chunk[256];
  __shared__ float red[NT / 32];
  int r = blockIdx.x, f = p.v[0], wg = p.v[1], wu = p.v[2], j = threadIdx.x;
  float xsv = xs[r];
  const unsigned* g = (const unsigned*)cg + (long long)r * f;
  const unsigned* u = (const unsigned*)cu + (long long)r * f;
  float* rr = rot + (long long)r * f;
  for (int c0 = 0; c0 < f; c0 += 256) {
    float gv = dq(g[c0 + j], xsv, P[wg + c0 + j]), uv = dq(u[c0 + j], xsv, P[wu + c0 + j]);
    chunk[j] = (gv / (1.0f + expf(-gv))) * uv;
    __syncthreads();
    hadamard(chunk, 256);
    rr[c0 + j] = chunk[j];
    __syncthreads();
  }
  quantize(rr, f, r, (unsigned*)q8, xs, red);
}

// vnorm: out[r, c] = x[r, c] * inv * P[woff + c]. p: d, eps, woff
extern "C" __global__ void __launch_bounds__(NT) fx_vnorm(float* x, float* P, float* out, float* a3, float* a4, float* a5, Px p) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, d = p.v[0], woff = p.v[2];
  const float* xr = x + (long long)r * d;
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) ss += xr[c] * xr[c];
  ss = block_sum(ss, red);
  float inv = 1.0f / sqrtf(ss / (float)d + fb(p.v[1]));
  for (int c = threadIdx.x; c < d; c += NT) out[(long long)r * d + c] = (xr[c] * inv) * P[woff + c];
}

// vqkv: one block of 64 threads a (row, head) of a VAE's attention (nh heads of 64, rows of nh * 192: head h's q, k, v
// at h * 192 + {0, 64, 128}). x = c + bias (P[boff + col]); q and k: x * inv (RMS over the head, eps), then RoPE on
// the pairs (j, j + 8 * axes), 8 pairs an axis, angle 2 pi * id * invf[j mod 8] with id the token's place along the
// axis mapped to (-1, 1): its row and column on its 16 x 16 tile (an image's decoder, nt = 0: two axes), or its latent
// frame of nt, then its row and column (a video's: three); 0 for the tokens past the grid (the registers); v: x.
// Outputs [tile * nh + head][t][64]. p: eps, boff, ntok (tokens a tile, the registers with them), nh, nt
extern "C" __global__ void __launch_bounds__(64) fx_vqkv(float* cc, float* P, float* invf, float* qh, float* kh, float* vh, Px p) {
  __shared__ float y[64];
  __shared__ float red[2];
  int row = blockIdx.x, hd = blockIdx.y, j = threadIdx.x, ntok = p.v[2], nh = p.v[3], nt = p.v[4];
  int tile = row / ntok, t = row % ntok, axes = nt ? 3 : 2, half = 8 * axes;
  float eps = fb(p.v[0]);
  long long cb = (long long)row * (nh * 192) + hd * 192;
  int bb = p.v[1] + hd * 192;
  long long ob = (((long long)tile * nh + hd) * ntok + t) * 64;
  bool img = t < (nt ? nt : 1) * 256;
  float id = 0.f;
  if (img && j < half) {
    int axis = j / 8 + (nt ? 0 : 1);
    if (axis == 0) id = (((float)(t / 256) + 0.5f) / (float)nt) * 2.0f - 1.0f;
    else if (axis == 1) id = (((float)(t % 256 / 16) + 0.5f) / 16.0f) * 2.0f - 1.0f;
    else id = (((float)(t % 16) + 0.5f) / 16.0f) * 2.0f - 1.0f;
  }
  for (int part = 0; part < 2; part++) {
    float x = cc[cb + part * 64 + j] + P[bb + part * 64 + j];
    float v = x * x;
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float inv = 1.0f / sqrtf((red[0] + red[1]) / 64.0f + eps);
    y[j] = x * inv;
    __syncthreads();
    float* o = part == 0 ? qh : kh;
    if (j < half) {
      float ang = (6.2831855f * id) * invf[j % 8];
      float cs = cosf(ang), sn = sinf(ang), a = y[j], b = y[j + half];
      o[ob + j] = a * cs - b * sn;
      o[ob + j + half] = b * cs + a * sn;
    } else if (j >= 2 * half) {
      o[ob + j] = y[j];
    }
    __syncthreads();
  }
  vh[ob + j] = cc[cb + 128 + j] + P[bb + 128 + j];
}

// bresn: h[r, c] += (c[r, c] + P[boff + c]) * P[goff + c]; then, if donorm, out[r, c] = h * inv * P[noff + c].
// p: d, eps, boff, goff, noff, donorm
extern "C" __global__ void __launch_bounds__(NT) fx_bresn(float* h, float* cc, float* P, float* out, float* a4, float* a5, Px p) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x, d = p.v[0];
  float* hr = h + (long long)r * d;
  const float* cr = cc + (long long)r * d;
  float ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) {
    float v = hr[c] + (cr[c] + P[p.v[2] + c]) * P[p.v[3] + c];
    hr[c] = v;
    ss += v * v;
  }
  if (!p.v[5]) return;
  ss = block_sum(ss, red);
  float inv = 1.0f / sqrtf(ss / (float)d + fb(p.v[1]));
  for (int c = threadIdx.x; c < d; c += NT) out[(long long)r * d + c] = (hr[c] * inv) * P[p.v[4] + c];
}

// bsw: out[r, c] = silu(c[r, c] + P[boff + c]) * (c[r, f + c] + P[boff + f + c]), c rows of 2f. p: f, boff
extern "C" __global__ void __launch_bounds__(NT) fx_bsw(float* cc, float* P, float* out, float* a3, float* a4, float* a5, Px p) {
  int r = blockIdx.x, f = p.v[0], bo = p.v[1];
  const float* cr = cc + (long long)r * 2 * f;
  for (int c = threadIdx.x; c < f; c += NT) {
    float g = cr[c] + P[bo + c], u = cr[f + c] + P[bo + f + c];
    out[(long long)r * f + c] = (g / (1.0f + expf(-g))) * u;
  }
}

// vblend (VAE): the tiles' ordered blend (a tiled decode's), all at once: one block a (channel, canvas row), each
// pixel's value from the tile rows and tile columns over it (two at most, three on some sides), with the unfused operations exactly
// (separate multiply and add, IEEE division), written to both band buffers (finalize reads either).
// arrays: dt (tiles, [tile][3][256][256]), b0, b1, plan (ny, nx, ys[ny], xs[nx], yo[ny-1], xo[nx-1], in pixels)
// p: w, h; rows: 3 * h
__device__ __forceinline__ float vb_tile(const float* dt, const unsigned* pl, int i, int j, int c, int y, int x, float vprev) {
  int ny = pl[0], nx = pl[1];
  int r = y - (int)pl[2 + i], col = x - (int)pl[2 + ny + j];
  float d = dt[((long long)(i * nx + j) * 3 + c) * 65536 + r * 256 + col];
  if (i > 0) {
    int oy = pl[2 + ny + nx + i - 1];
    if (r < oy) {
      float wy = __fdiv_rn((float)r, (float)oy);
      return __fadd_rn(__fmul_rn(vprev, __fsub_rn(1.0f, wy)), __fmul_rn(d, wy));
    }
  }
  return d;
}

// band i's value at (y, x), given the bands' above it there (used only in its vertical overlap): the tiles over x
// blended in order, each into those before it
__device__ __forceinline__ float vb_band(const float* dt, const unsigned* pl, int i, int c, int y, int x, float vprev) {
  int ny = pl[0], nx = pl[1];
  const unsigned* xs = pl + 2 + ny;
  int j = 0;
  while ((int)xs[j] + 256 <= x) j++;
  float v = vb_tile(dt, pl, i, j, c, y, x, vprev);
  for (j++; j < nx && (int)xs[j] <= x; j++) {
    float t = vb_tile(dt, pl, i, j, c, y, x, vprev);
    int ox = pl[2 + ny + nx + (ny - 1) + j - 1], col = x - (int)xs[j];
    if (col < ox) {
      float wx = __fdiv_rn((float)col, (float)ox);
      v = __fadd_rn(__fmul_rn(v, __fsub_rn(1.0f, wx)), __fmul_rn(t, wx));
    } else {
      v = t;
    }
  }
  return v;
}

extern "C" __global__ void __launch_bounds__(NT) fx_vblend(float* dt, float* b0, float* b1, float* plan, float* a4, float* a5, Px p) {
  const unsigned* pl = (const unsigned*)plan;
  int w = p.v[0], h = p.v[1], c = blockIdx.x / h, y = blockIdx.x % h, ny = pl[0];
  int first = 0;
  while ((int)pl[2 + first] + 256 <= y) first++;
  for (int x = threadIdx.x; x < w; x += NT) {
    float v = vb_band(dt, pl, first, c, y, x, 0.f);
    for (int i = first + 1; i < ny && (int)pl[2 + i] <= y; i++) v = vb_band(dt, pl, i, c, y, x, v);
    long long o = ((long long)c * h + y) * w + x;
    b0[o] = v; b1[o] = v;
  }
}

// noise: out[0 .. n) ~ N(0, 1) from seed, the same for the same seed on any GPU run. Pair j of cells (2j, 2j + 1) comes
// from one 64-bit splitmix64 hash of (seed, j): two 24-bit uniforms in (0, 1), then Box-Muller. One block of NT threads
// covers NT pairs; rows = ceil(n / (2 NT)).
__device__ __forceinline__ unsigned long long nz_mix(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

extern "C" __global__ void __launch_bounds__(NT) fx_noise(float* out, float* a1, float* a2, float* a3, float* a4, float* a5, Px p) {
  unsigned n = p.v[0];
  unsigned long long j = (unsigned long long)blockIdx.x * NT + threadIdx.x;
  if (2 * j >= n) return;
  unsigned long long h = nz_mix(nz_mix((unsigned long long)p.v[1]) ^ j);
  float u1 = ((float)(h >> 40) + 0.5f) * 5.9604645e-8f;               // (0, 1), 2^-24
  float u2 = ((float)((h >> 16) & 0xFFFFFFull) + 0.5f) * 5.9604645e-8f;
  float r = sqrtf(-2.0f * logf(u1));
  float s, c;
  sincospif(2.0f * u2, &s, &c);
  out[2 * j] = r * c;
  if (2 * j + 1 < n) out[2 * j + 1] = r * s;
}
