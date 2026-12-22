// Simple kernels whose results are fixed bit for bit: one thread an item, sequential sums, F32 throughout, every
// operation in a set order. This file is compiled with --fmad=false (no fused multiply-adds), and exp / cos / sin /
// sqrt are CUDA's expf / cosf / sinf / sqrtf.
// Arrays are F32 (as 32-bit cells); item counts are passed as n.

typedef unsigned int u32;

#define ITEM(i, n) u32 i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;

// N.dq with isf = true (the refiner: the GEMM output is already F32)
// N.silu
__device__ __forceinline__ float silu_b(float g) { return g / (1.0f + expf(-g)); }

// ENm: h[r, j] = ((x * inv) * w[j]) * (1 + sc[mb + j]) + sh[mb + j], mb = r < tt ? d : 0,
// inv = 1 / sqrt(sum_j x^2 / d + eps) (sum in order). item = row
extern "C" __global__ void b_norm(const float* x, const float* w, const float* sc, const float* sh, float* h, u32 d,
                                  u32 tt, float eps, u32 n) {
  ITEM(r, n);
  const float* xr = x + (unsigned long long)r * d;
  float ss = 0.0f;
  for (u32 j = 0; j < d; j++) { float f = xr[j]; ss = ss + f * f; }
  float inv = 1.0f / sqrtf(ss / (float)d + eps);
  u32 mb = r < tt ? d : 0;
  float* hr = h + (unsigned long long)r * d;
  for (u32 j = 0; j < d; j++) hr[j] = ((xr[j] * inv) * w[j]) * (1.0f + sc[mb + j]) + sh[mb + j];
}

// EQk with isf: q or k of (row, head): per-head RMSNorm with weight nw, then RoPE on pairs (j, j + 48), j < 48, angle
// pick3(j) * invf[j mod 16] (text rows: (r, 0, 0); image rows: (tt, (p / gw) * pstep, (p mod gw) * pstep)).
// item = row * heads + head; out[(head * s + row) * 128 + j]
extern "C" __global__ void b_qk(const float* c, const float* nw, const float* invf, float* o, u32 nc, u32 coff, u32 s,
                                u32 tt, u32 gw, float eps, float pstep, u32 heads, u32 n) {
  ITEM(i, n);
  u32 r = i / heads, hd = i % heads;
  u32 cb = r * nc + (coff + hd * 128);
  u32 ob = (hd * s + r) * 128;
  float ss = 0.0f;
  for (u32 j = 0; j < 128; j++) { float f = c[cb + j]; ss = ss + f * f; }
  float inv = 1.0f / sqrtf(ss / 128.0f + eps);
  for (u32 j = 0; j < 128; j++) o[ob + j] = (c[cb + j] * inv) * nw[j];
  bool img = r >= tt;
  u32 p = r - tt;
  float pt = img ? (float)tt : (float)r;
  float ph = img ? (float)(p / gw) * pstep : 0.0f;
  float pw = img ? (float)(p % gw) * pstep : 0.0f;
  for (u32 j = 0; j < 48; j++) {
    float ang = (j < 16 ? pt : j < 32 ? ph : pw) * invf[j % 16];
    float cs = cosf(ang), sn = sinf(ang);
    float a = o[ob + j], b = o[ob + j + 48];
    o[ob + j] = a * cs - b * sn;
    o[ob + j + 48] = b * cs + a * sn;
  }
}

// EV with isf: v of (row, head), head-major. item = row * heads + head
extern "C" __global__ void b_v(const float* c, float* o, u32 nc, u32 coff, u32 s, u32 heads, u32 n) {
  ITEM(i, n);
  u32 r = i / heads, hd = i % heads;
  u32 cb = r * nc + (coff + hd * 128), ob = (hd * s + r) * 128;
  for (u32 j = 0; j < 128; j++) o[ob + j] = c[cb + j];
}

// ERs with isf: x[r, j] = x + c[r, j] * g[gb + j], gb = r < tt ? d : 0. item = row
extern "C" __global__ void b_res(float* x, const float* c, const float* g, u32 d, u32 tt, u32 n) {
  ITEM(r, n);
  unsigned long long base = (unsigned long long)r * d;
  u32 gb = r < tt ? d : 0;
  for (u32 j = 0; j < d; j++) x[base + j] = x[base + j] + c[base + j] * g[gb + j];
}

// ESw with isf: a[r, j] = silu(c[r, j]) * c[r, f + j] (c 2f a row). item = row
extern "C" __global__ void b_swiglu(const float* c, float* a, u32 f, u32 n) {
  ITEM(r, n);
  const float* cr = c + (unsigned long long)r * 2 * f;
  float* ar = a + (unsigned long long)r * f;
  for (u32 j = 0; j < f; j++) ar[j] = silu_b(cr[j]) * cr[f + j];
}

// EBc: dst[(doff + r) * m + j] = src[r * m + j] + b[j]. item = row
extern "C" __global__ void b_bias(const float* src, const float* b, float* dst, u32 m, u32 doff, u32 n) {
  ITEM(r, n);
  for (u32 j = 0; j < m; j++) dst[(unsigned long long)(doff + r) * m + j] = src[(unsigned long long)r * m + j] + b[j];
}

// EPa: p[r, f] = lat[f / 4, 2 * hh + (f / 2) mod 2, 2 * ww + f mod 2], r = hh * gw + ww, 96 features. item = row
extern "C" __global__ void b_patchify(const float* lat, float* p, u32 l, u32 gw, u32 n) {
  ITEM(r, n);
  u32 hh = r / gw, ww = r % gw;
  for (u32 f = 0; f < 96; f++)
    p[r * 96 + f] = lat[(f / 4) * (l * l) + (2 * hh + (f / 2) % 2) * l + (2 * ww + f % 2)];
}

// N.ELin{8}: o[i] = (sum_k w[i * 8 + k] * x[k]) + b[i], the sum in order from 0. item = i
extern "C" __global__ void b_lin8(const float* w, const float* b, const float* x, float* o, u32 n) {
  ITEM(i, n);
  float acc = 0.0f;
  for (u32 k = 0; k < 8; k++) acc = acc + w[(unsigned long long)i * 8 + k] * x[k];
  o[i] = acc + b[i];
}

// EAd: out[i] = (sum_k w[go * 8 + k] * te[k]) + b[go], go = (i / d) * (ex * d) + c * d + i mod d. item = i
extern "C" __global__ void b_adaln(const float* w, const float* b, const float* te, float* o, u32 c, u32 d, u32 ex,
                                   u32 n) {
  ITEM(i, n);
  u32 go = (i / d) * (ex * d) + c * d + i % d;
  float acc = 0.0f;
  for (u32 k = 0; k < 8; k++) acc = acc + w[go * 8 + k] * te[k];
  o[i] = acc + b[go];
}

// EHd: out[i] = use ? w[i] + w[off + i] : w[i]. item = i
extern "C" __global__ void b_head(const float* w, float* o, u32 off, u32 use, u32 n) {
  ITEM(i, n);
  o[i] = use ? w[i] + w[off + i] : w[i];
}

// EEu: lat[c, y, x] = lat + dt * (-out[tt + (y / 2) * gw + x / 2, c * 4 + (y mod 2) * 2 + x mod 2]). item = cell
extern "C" __global__ void b_euler(float* lat, const float* out, u32 l, u32 gw, u32 tt, float dt, u32 n) {
  ITEM(i, n);
  u32 c = i / (l * l), y = (i % (l * l)) / l, x = i % l;
  u32 row = tt + ((y / 2) * gw + x / 2);
  u32 f = (c * 4 + (y % 2) * 2) + x % 2;
  lat[i] = lat[i] + dt * (-out[row * 96 + f]);
}

// ---- the VAE decoder's kernels ----

// EGa: row (tile, t) = z[c, y0 + t / 16, x0 + t mod 16] * std[c] + mean[c] (stat: mean 24 | std 24; ys, xs: tile
// starts in latent cells). item = tile * 256 + t
extern "C" __global__ void b_gather(const float* lat, const float* st, const u32* ys, const u32* xs, float* o, u32 lw,
                                    u32 lh, u32 ntx, u32 n) {
  ITEM(i, n);
  u32 tile = i / 256, t = i % 256;
  u32 y0 = ys[tile / ntx], x0 = xs[tile % ntx];
  u32 src = (y0 + t / 16) * lw + (x0 + t % 16), plane = lw * lh;
  for (u32 c = 0; c < 24; c++) o[i * 24 + c] = lat[src + c * plane] * st[24 + c] + st[c];
}

// EVp: h[tile * 261 + t] = emb[tile * 256 + t] (t < 256), reg[min(t - 256, 3)] (t < 260), 0 (t = 260). item = row
extern "C" __global__ void b_pack(const float* emb, const float* reg, float* h, u32 d, u32 n) {
  ITEM(i, n);
  u32 t = i % 261;
  float* hr = h + (unsigned long long)i * d;
  if (t < 256) {
    const float* s = emb + (unsigned long long)((i / 261) * 256 + t) * d;
    for (u32 j = 0; j < d; j++) hr[j] = s[j];
  } else {
    u32 k = t - 256 < 3 ? t - 256 : 3;
    const float* s = reg + (unsigned long long)k * d;
    for (u32 j = 0; j < d; j++) hr[j] = t == 260 ? 0.0f : s[j];
  }
}

// ELn: LayerNorm with weight and bias, sums in order. item = row
extern "C" __global__ void b_layernorm(const float* x, const float* w, const float* b, float* o, u32 d, float eps, u32 n) {
  ITEM(r, n);
  const float* xr = x + (unsigned long long)r * d;
  float sm = 0.0f;
  for (u32 j = 0; j < d; j++) sm = sm + xr[j];
  float mu = sm / (float)d;
  float var = 0.0f;
  for (u32 j = 0; j < d; j++) { float dv = xr[j] - mu; var = var + dv * dv; }
  float rs = 1.0f / sqrtf(var / (float)d + eps);
  float* orow = o + (unsigned long long)r * d;
  for (u32 j = 0; j < d; j++) orow[j] = ((xr[j] - mu) * rs) * w[j] + b[j];
}

// un_item: tile pixel D[tile][c][y][x] = out[(tile * 261 + (y / 16) * 16 + x / 16) * 768 + c * 256 + (y % 16) * 16 + x % 16]
extern "C" __global__ void b_unpatch(const float* out, float* d, u32 n) {
  ITEM(i, n);
  u32 tile = i / 196608, c = (i % 196608) / 65536, y = (i % 65536) / 256, x = i % 256;
  u32 src = (tile * 261 + ((y / 16) * 16 + x / 16)) * 768 + ((c * 256 + (y % 16) * 16) + x % 16);
  d[i] = out[src];
}

// F32.clamp(x, lo, hi) = F32.min(F32.max(x, lo), hi)
__device__ __forceinline__ float clamp_b(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

// EFi: canvas pixel from the buffer of its row band's parity, times std plus mean, clamped to [0, 1].
// item = c * h * w + y * w + x
extern "C" __global__ void b_finalize(const float* b0, const float* b1, const u32* band, const float* st, float* o,
                                      u32 w, u32 h, u32 n) {
  ITEM(i, n);
  u32 c = i / (w * h), y = (i % (w * h)) / w;
  float v = band[y] == 0 ? b0[i] : b1[i];
  o[i] = clamp_b(v * st[3 + c] + st[c], 0.0f, 1.0f);
}

// EPp's bytes: RGB interleaved, byte k = trunc(clamp(255 * fin[(k mod 3) * w * h + k / 3], 0, 255)). item = byte
extern "C" __global__ void b_rgb8(const float* fin, unsigned char* o, u32 w, u32 h, u32 n) {
  ITEM(k, n);
  float v = fin[(k % 3) * (w * h) + k / 3];
  o[k] = (unsigned char)(u32)clamp_b(v * 255.0f, 0.0f, 255.0f);
}
