// A Qwen3.5-family language model generating text (models::qwen35::lm), compiled after fp8.cu (e4m3_value, E2M1).
// Rows are tokens; a call runs T rows at positions p0 .. p0 + T - 1, carrying each layer's state between calls (the
// DeltaNet layers' conv window and recurrent state, the attention layers' key and value cache).
//   lm_fp4_gemv     y = W x for an NVFP4 weight, exactly, for a few rows of x (a warp an output)
//   lm_fp4_to_f32   an NVFP4 weight expanded to F32, exactly (e2m1 * e4m3 * g)
//   lm_embed        rows of a bf16 embedding table to F32
//   lm_conv         causal depthwise conv (kernel 4) over the rows after the carried window, then SiLU
//   lm_conv_keep    the window's update: the last 3 inputs
//   lm_delta        the gated delta rule from the carried state, which it updates
//   lm_attn_prep    q or k of one head from an F32 projection: (1 + w) RMSNorm, split-half RoPE on the first rot cells,
//                   into the cache (or q's buffer) at its position; v copied into the cache
//   lm_attn         causal grouped-query attention of the rows over the cache, head size 256
//   lm_gate         o *= sigmoid(gate), the gate interleaved per head in the q projection

typedef unsigned int u32;

// y[mi * n + r] = sum_k W[r][k] x[mi * k + k'] for mi < m (m <= 4). W [n, k] NVFP4 in the files' layout (two e2m1
// values a byte, the high nibble first; one e4m3 scale per 16 values in cuBLAS's blocked layout; g the tensor scale),
// each value e2m1 * e4m3 * g in F32, sums in F32. A warp an output row, a lane a block of 16 values at a time.
extern "C" __global__ void lm_fp4_gemv(const u8* w, const u8* bs, float g, const float* x, float* y, int n, int k, int m) {
  int r = (int)((blockIdx.x * (u64)blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
  if (r >= n) return;
  int per = k / 16, col_tiles = (per + 3) / 4, rr = r % 128;
  const u8* row = w + (u64)r * (k / 2);
  u64 tile0 = (u64)(r / 128) * col_tiles;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int b = lane; b < per; b += 32) {
    float s = e4m3_value(bs[(tile0 + b / 4) * 512 + (rr % 32) * 16 + (rr / 32) * 4 + b % 4]) * g;
    uint2 v = *(const uint2*)(row + (u64)b * 8);
    u32 words[2] = {v.x, v.y};
    for (int mi = 0; mi < m; mi++) {
      const float* xb = x + (u64)mi * k + (u64)b * 16;
      float part = 0.f;
      for (int q = 0; q < 2; q++)
        for (int j = 0; j < 4; j++) {
          u8 byte = (u8)(words[q] >> (8 * j));
          int i = (q * 4 + j) * 2;
          part += E2M1[byte >> 4] * xb[i] + E2M1[byte & 15] * xb[i + 1];
        }
      acc[mi] += part * s;
    }
  }
  for (int mi = 0; mi < m; mi++) {
    float a = acc[mi];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) y[(u64)mi * n + r] = a;
  }
}

// W [rows, cols] NVFP4 (as above) to F32, exactly
extern "C" __global__ void lm_fp4_to_f32(const u8* w, const u8* bs, float g, float* o, u64 rows, u64 cols) {
  u64 n = rows * cols, sc = cols / 16, col_tiles = (sc + 3) / 4;
  GRID_STRIDE(i, n) {
    u64 r = i / cols, c = i % cols;
    u8 byte = w[i / 2];
    u8 nib = (c & 1) ? (byte & 15) : (byte >> 4);
    u64 b = c / 16, tile = (r / 128) * col_tiles + b / 4, rr = r % 128;
    o[i] = E2M1[nib] * (e4m3_value(bs[tile * 512 + (rr % 32) * 16 + (rr / 32) * 4 + b % 4]) * g);
  }
}

// o[t][c] = table[ids[t]][c] (bf16 to F32)
extern "C" __global__ void lm_embed(const __nv_bfloat16* table, const u32* ids, float* o, int d, int t_len) {
  u64 n = (u64)d * t_len;
  GRID_STRIDE(i, n) o[i] = __bfloat162float(table[(u64)ids[i / d] * d + i % d]);
}

// o[t][c] = silu(sum_k w[c][k] * in(t - 3 + k, c)), in(s, c) = x[s][c] for s >= 0, the carried window win[3 + s][c] for
// s < 0 (win: the 3 inputs before this call's first row, oldest first; zeros at the start)
extern "C" __global__ void lm_conv(const float* x, const float* win, const float* w, float* o, int d, int t_len) {
  u64 n = (u64)d * t_len;
  GRID_STRIDE(i, n) {
    int t = (int)(i / d), c = (int)(i % d);
    float s = 0.f;
    for (int k = 0; k < 4; k++) {
      int tt = t - 3 + k;
      float v = tt >= 0 ? x[(u64)tt * d + c] : win[(u64)(3 + tt) * d + c];
      s += w[c * 4 + k] * v;
    }
    o[i] = s / (1.0f + expf(-s));
  }
}

// the window after this call: its 3 newest inputs (from this call's rows, then the old window), oldest first
extern "C" __global__ void lm_conv_keep(const float* x, float* win, int d, int t_len) {
  // (one thread a channel: reads the old window before overwriting it)
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d) return;
  float v[3];
  for (int j = 0; j < 3; j++) {
    int s = t_len - 3 + j;  // the input at this call's row s (old window if negative)
    v[j] = s >= 0 ? x[(u64)s * d + c] : win[(u64)(3 + s) * d + c];
  }
  for (int j = 0; j < 3; j++) win[(u64)j * d + c] = v[j];
}

// lm_conv_keep's window as it is after the first t_keep rows of the call, written to out (win unchanged).
extern "C" __global__ void lm_conv_keep_to(const float* x, const float* win, float* out, int d, int t_keep) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= d) return;
  for (int j = 0; j < 3; j++) {
    int s = t_keep - 3 + j;
    out[(u64)j * d + c] = s >= 0 ? x[(u64)s * d + c] : win[(u64)(3 + s) * d + c];
  }
}

// The gated delta rule from the carried state (q35_delta's arithmetic): mixed rows [T, 2 kd + vd] (q | k | v after
// the conv), a and b [T, vh], A_log and dt_bias [vh]; out [T, vh * 128]; state [vh][128][128] (key i, value j), read
// at the start and written at the end; keep (if not null) the state after the first keep_at tokens.
extern "C" __global__ void __launch_bounds__(128) lm_delta(const float* mixed, const float* a, const float* b,
                                                          const float* a_log, const float* dt_bias, float* out,
                                                          float* state, int t_len, int kh, int vh, float* keep,
                                                          int keep_at) {
  __shared__ float qs[128], ks[128], rq[4], rk[4];
  int h = blockIdx.x, j = threadIdx.x, khh = h / (vh / kh);
  int kd = kh * 128, row = 2 * kd + vh * 128;
  float* st = state + (u64)h * 128 * 128;
  float S[128];
  for (int i = 0; i < 128; i++) S[i] = st[i * 128 + j];
  float A = -expf(a_log[h]), dtb = dt_bias[h];
  for (int t = 0; t < t_len; t++) {
    const float* m = mixed + (u64)t * row;
    float qv = m[khh * 128 + j], kv = m[kd + khh * 128 + j], vv = m[2 * kd + h * 128 + j];
    float sq = qv * qv, sk = kv * kv;
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
    if ((j & 31) == 0) { rq[j >> 5] = sq; rk[j >> 5] = sk; }
    __syncthreads();
    float nq = fmaxf(sqrtf(rq[0] + rq[1] + rq[2] + rq[3]), 1e-12f), nk = fmaxf(sqrtf(rk[0] + rk[1] + rk[2] + rk[3]), 1e-12f);
    qs[j] = qv / nq * 0.08838834764831845f;
    ks[j] = kv / nk;
    __syncthreads();
    float av = a[(u64)t * vh + h] + dtb;
    float sp = av > 20.f ? av : log1pf(expf(av));
    float decay = expf(A * sp), beta = 1.0f / (1.0f + expf(-b[(u64)t * vh + h]));
    float kvd = 0.f;
    for (int i = 0; i < 128; i++) { S[i] *= decay; kvd += S[i] * ks[i]; }
    float u = beta * (vv - kvd);
    float o = 0.f;
    for (int i = 0; i < 128; i++) { S[i] += ks[i] * u; o += S[i] * qs[i]; }
    out[(u64)t * vh * 128 + h * 128 + j] = o;
    // (the state after the first keep_at tokens, for a rewind)
    if (keep && t == keep_at - 1)
      for (int i = 0; i < 128; i++) keep[(u64)h * 128 * 128 + i * 128 + j] = S[i];
    __syncthreads();
  }
  for (int i = 0; i < 128; i++) st[i * 128 + j] = S[i];
}

// block (row r, head hh): hd cells of an F32 projection c [rows, stride] at r * stride + hh * hstride; wn non-null: (1 + w)
// RMSNorm (wn holds 1 + w) and split-half RoPE on the first rot cells at position p0 + r (inverse frequencies
// invf[rot / 2]). Written to out [heads, cap, hd] at row p0 + r (a cache) or, `qbuf`, [heads, rows, hd] at row r.
// `mp` non-null: each row's three positions (t, h, w: [rows][3], a prompt with pictures), interleaved as Qwen3.5's
// MRoPE takes them (sections 11, 11, 10 of the 32 frequencies): frequency j by h when j % 3 == 1 and j < 33, by w
// when j % 3 == 2 and j < 30, else by t.
extern "C" __global__ void __launch_bounds__(256) lm_attn_prep(const float* c, const float* wn, const float* invf, float* out,
                                                              int rows, int stride, int hstride, int hd, int rot,
                                                              float eps, int p0, int cap, int qbuf, const int* mp) {
  __shared__ float hv[256];
  __shared__ float red[8];
  int r = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
  float v = i < hd ? c[(u64)r * stride + hh * hstride + i] : 0.f;
  if (wn) {
    float s = v * v;
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((i & 31) == 0) red[i >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 8; k++) t += red[k];
    v = v * rsqrtf(t / (float)hd + eps) * (i < hd ? wn[i] : 0.f);
  }
  hv[i] = v;
  __syncthreads();
  if (wn && i < rot) {
    int half = rot / 2, j = i % half;
    int at = p0 + r;
    if (mp) {
      int axis = (j % 3 == 1 && j < 33) ? 1 : (j % 3 == 2 && j < 30) ? 2 : 0;
      at = mp[r * 3 + axis];
    }
    float ang = (float)at * invf[j];
    float co = cosf(ang), si = sinf(ang);
    v = i < half ? hv[i] * co - hv[i + half] * si : hv[i] * co + hv[i - half] * si;
  }
  if (i < hd) {
    u64 at = qbuf ? ((u64)hh * rows + r) * hd + i : ((u64)hh * cap + p0 + r) * hd + i;
    out[at] = v;
  }
}

// block (row r, head hh): causal attention of query row r (position p0 + r) over cache rows 0 .. p0 + r of kv head
// hh / g, head size 256 (a thread a cell); q [heads, rows, 256], caches [kv heads, cap, 256]; out [rows, heads * 256];
// scratch [heads, rows, p0 + rows]
extern "C" __global__ void __launch_bounds__(256) lm_attn(const float* q, const float* kc, const float* vc, float* out,
                                                         float* scratch, int rows, int heads, int g, float scale, int p0,
                                                         int cap) {
  __shared__ float qs[256];
  __shared__ float red[8];
  int r = blockIdx.x, hh = blockIdx.y, i = threadIdx.x, kvh = hh / g, len = p0 + r + 1, span = p0 + rows;
  qs[i] = q[((u64)hh * rows + r) * 256 + i];
  __syncthreads();
  float* p = scratch + ((u64)hh * rows + r) * span;
  const float* kb = kc + (u64)kvh * cap * 256;
  const float* vb = vc + (u64)kvh * cap * 256;
  for (int s = i; s < len; s += 256) {
    float d = 0.f;
    for (int c = 0; c < 256; c++) d += qs[c] * kb[(u64)s * 256 + c];
    p[s] = d * scale;
  }
  __syncthreads();
  float mx = -3.402823466e38f;
  for (int s = i; s < len; s += 256) mx = fmaxf(mx, p[s]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((i & 31) == 0) red[i >> 5] = mx;
  __syncthreads();
  mx = red[0];
  for (int k2 = 1; k2 < 8; k2++) mx = fmaxf(mx, red[k2]);
  __syncthreads();
  float sum = 0.f;
  for (int s = i; s < len; s += 256) { float e = expf(p[s] - mx); p[s] = e; sum += e; }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if ((i & 31) == 0) red[i >> 5] = sum;
  __syncthreads();
  float tot = 0.f;
  for (int k2 = 0; k2 < 8; k2++) tot += red[k2];
  __syncthreads();
  float acc = 0.f;
  for (int s = 0; s < len; s++) acc += p[s] * vb[(u64)s * 256 + i];
  out[(u64)r * heads * 256 + hh * 256 + i] = acc / tot;
}

// o [rows, heads * hd] *= sigmoid(gate), gate cells at row * stride + h * hstride + hd + c of the F32 q projection
extern "C" __global__ void lm_gate(float* o, const float* c, int heads, int hd, int stride, int hstride, u64 n) {
  GRID_STRIDE(i, n) {
    u64 r = i / (heads * hd);
    int rem = (int)(i % (heads * hd)), h = rem / hd, cc = rem % hd;
    float gt = c[r * stride + h * hstride + hd + cc];
    o[i] *= 1.0f / (1.0f + expf(-gt));
  }
}

// lm_fp4_gemv with x staged in shared memory (m * k floats, dynamic): a block of 16 warps covers 64 output rows, a warp
// 4 rows at once (four weight streams in flight, sharing each read of x); each lane takes 8 values (4 bytes of a
// row, half a scale block) a step, a warp 256 values a step. Same arithmetic.
extern "C" __global__ void __launch_bounds__(512) lm_fp4_gemv_s(const u8* w, const u8* bs, float g, const float* x,
                                                               float* y, int n, int k, int m) {
  extern __shared__ float xs[];
  // (the e2m1 values in shared memory: constant memory serializes a warp's lookups of different entries)
  __shared__ float e2[16];
  if (threadIdx.x < 16) e2[threadIdx.x] = E2M1[threadIdx.x];
  for (int i = threadIdx.x; i < m * k; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  const int R = 4;
  int r0 = (blockIdx.x * 16 + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
  if (r0 >= n) return;
  int col_tiles = (k / 16 + 3) / 4;
  const u8* rows[R];
  u64 sb[R];
  for (int q = 0; q < R; q++) {
    int r = min(r0 + q, n - 1), rr = r % 128;
    rows[q] = w + (u64)r * (k / 2);
    sb[q] = (u64)(r / 128) * col_tiles * 512 + (rr % 32) * 16 + (rr / 32) * 4;
  }
  float acc[R][4];
  for (int q = 0; q < R; q++)
    for (int mi = 0; mi < 4; mi++) acc[q][mi] = 0.f;
  for (int c = lane * 8; c < k; c += 256) {
    int b = c / 16;
    u64 so = (u64)(b / 4) * 512 + b % 4;
    u32 word[R];
    float s[R];
    for (int q = 0; q < R; q++) {
      word[q] = *(const u32*)(rows[q] + c / 2);
      s[q] = e4m3_value(bs[sb[q] + so]) * g;
    }
    for (int mi = 0; mi < m; mi++) {
      const float4* xv = (const float4*)(xs + mi * k + c);
      float4 a = xv[0], bq = xv[1];
      float xa[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
      for (int q = 0; q < R; q++) {
        float part = 0.f;
        for (int j = 0; j < 4; j++) {
          u8 byte = (u8)(word[q] >> (8 * j));
          part += e2[byte >> 4] * xa[2 * j] + e2[byte & 15] * xa[2 * j + 1];
        }
        acc[q][mi] += part * s[q];
      }
    }
  }
  for (int q = 0; q < R; q++) {
    if (r0 + q >= n) break;
    for (int mi = 0; mi < m; mi++) {
      float a = acc[q][mi];
      for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) y[(u64)mi * n + r0 + q] = a;
    }
  }
}

// One query row (decoding; row qr of q [heads, qrows, 256]) over the cache, split over chunks of 64 keys (flash-decoding): block (head hh, chunk c)
// scores its keys (a warp a key at a time, the lanes over the 256 cells), and writes its partial softmax: the
// scores' max m, the sum of exp(s - m), and the exp-weighted sum of values [256]. part [heads, chunks, 258].
extern "C" __global__ void __launch_bounds__(256) lm_attn_dec(const float* q, const float* kc, const float* vc, float* part,
                                                             int heads, int g, float scale, int len, int cap,
                                                             int qrows, int qr) {
  __shared__ float qs[256], p[64], red[2];
  int hh = blockIdx.x, ch = blockIdx.y, i = threadIdx.x, wp = i >> 5, lane = i & 31, kvh = hh / g;
  int s0 = ch * 64, n = min(64, len - s0);
  qs[i] = q[((u64)hh * qrows + qr) * 256 + i];
  __syncthreads();
  const float* kb = kc + (u64)kvh * cap * 256;
  const float* vb = vc + (u64)kvh * cap * 256;
  for (int s = wp; s < n; s += 8) {
    const float* kr = kb + (u64)(s0 + s) * 256;
    float d = 0.f;
    for (int c = lane; c < 256; c += 32) d += qs[c] * kr[c];
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (lane == 0) p[s] = d * scale;
  }
  __syncthreads();
  if (i < 32) {
    float mx = -3.402823466e38f;
    for (int s = i; s < n; s += 32) mx = fmaxf(mx, p[s]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
    for (int s = i; s < n; s += 32) { float e = expf(p[s] - mx); p[s] = e; sum += e; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (i == 0) { red[0] = mx; red[1] = sum; }
  }
  __syncthreads();
  float acc = 0.f;
  for (int s = 0; s < n; s++) acc += p[s] * vb[(u64)(s0 + s) * 256 + i];
  float* o = part + ((u64)hh * gridDim.y + ch) * 258;
  o[2 + i] = acc;
  if (i == 0) { o[0] = red[0]; o[1] = red[1]; }
}

// the chunks' partial softmaxes of each head combined: out [heads * 256]
extern "C" __global__ void __launch_bounds__(256) lm_attn_comb(const float* part, float* out, int chunks) {
  int hh = blockIdx.x, i = threadIdx.x;
  const float* pb = part + (u64)hh * chunks * 258;
  float mx = -3.402823466e38f;
  for (int c = 0; c < chunks; c++) mx = fmaxf(mx, pb[c * 258]);
  float sum = 0.f, acc = 0.f;
  for (int c = 0; c < chunks; c++) {
    float f = expf(pb[c * 258] - mx);
    sum += pb[c * 258 + 1] * f;
    acc += pb[c * 258 + 2 + i] * f;
  }
  out[(u64)hh * 256 + i] = acc / sum;
}

// lm_fp4_gemv_s with 16-byte weight loads: a lane takes 32 values of a row a step (16 bytes, two scale blocks), a
// warp 1024; x staged in shared memory as float4s laid out so that a warp's 32 lanes read 32 consecutive float4s
// (lane l's j-th float4 of 1024-value block c at c * 256 + j * 32 + l: no bank conflicts). A block of 16 warps covers
// 64 rows, a warp 4 at once. k a multiple of 1024. Same arithmetic.
#define LMV_R 1
#define LMV_T 512
template <int R, int M>
__device__ __forceinline__ void gemv_v(const u8* w, const u8* bs, float g, const float* x, float* y, int n, int k,
                                       int k0, int kf) {
  // (columns k0 .. k0 + k of rows kf long: a window, for rows of x too long to stage whole)
  const int m = M;
  extern __shared__ float4 xs4[];
  __shared__ float e2[16];
  if (threadIdx.x < 16) e2[threadIdx.x] = E2M1[threadIdx.x];
  int k4 = k / 4;
  for (int i = threadIdx.x; i < m * k4; i += blockDim.x) {
    int mi = i / k4, p = i % k4, c = p / 256, q = p % 256;
    xs4[mi * k4 + c * 256 + (q % 8) * 32 + q / 8] = ((const float4*)x)[(u64)mi * (kf / 4) + k0 / 4 + p];
  }
  __syncthreads();
  int r0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
  if (r0 >= n) return;
  int col_tiles = (kf / 16 + 3) / 4;
  const u8* rows[R];
  u64 sb[R];
  for (int q = 0; q < R; q++) {
    int r = min(r0 + q, n - 1), rr = r % 128;
    rows[q] = w + (u64)r * (kf / 2) + k0 / 2;
    sb[q] = (u64)(r / 128) * col_tiles * 512 + (rr % 32) * 16 + (rr / 32) * 4;
  }
  float acc[R][M];
  for (int q = 0; q < R; q++)
    for (int mi = 0; mi < M; mi++) acc[q][mi] = 0.f;
  // (software pipelined: the next step's weights and scales are loaded before this step's sums)
  uint4 wq[R];
  unsigned short sp[R];
  auto load = [&](int c) {
    int b0 = k0 / 16 + c * 64 + lane * 2;
    u64 so = (u64)(b0 / 4) * 512 + b0 % 4;
    for (int q = 0; q < R; q++) {
      wq[q] = *(const uint4*)(rows[q] + (u64)c * 512 + lane * 16);
      sp[q] = *(const unsigned short*)(bs + sb[q] + so);
    }
  };
  int steps = k / 1024;
  load(0);
  for (int c = 0; c < steps; c++) {
    uint4 cw[R];
    float s0[R], s1[R];
    for (int q = 0; q < R; q++) {
      cw[q] = wq[q];
      s0[q] = e4m3_value((u8)(sp[q] & 255)) * g;
      s1[q] = e4m3_value((u8)(sp[q] >> 8)) * g;
    }
    if (c + 1 < steps) load(c + 1);
    // (the step's 32 weight values decoded once, for every input row)
    float wv[R][32];
    for (int q = 0; q < R; q++) {
      u32 words[4] = {cw[q].x, cw[q].y, cw[q].z, cw[q].w};
      if (M == 1) {
        for (int t = 0; t < 4; t++)
          for (int j = 0; j < 4; j++) {
            u8 byte = (u8)(words[t] >> (8 * j));
            wv[q][t * 8 + j * 2] = e2[byte >> 4];
            wv[q][t * 8 + j * 2 + 1] = e2[byte & 15];
          }
      } else {
        // (several input rows: the shared-memory lookups would compete with x's reads, so the values are built in
        // registers: an e2m1 magnitude's f32 top two bytes from two 8-entry byte tables, the sign from the code;
        // the same values as E2M1)
        for (int t = 0; t < 4; t++) {
          u32 wd = words[t], mg = wd & 0x77777777u;
          u32 hb[2] = {__byte_perm(0x3F3F3F00u, 0x40404040u, mg), __byte_perm(0x3F3F3F00u, 0x40404040u, mg >> 16)};
          u32 lb[2] = {__byte_perm(0xC0800000u, 0xC0804000u, mg), __byte_perm(0xC0800000u, 0xC0804000u, mg >> 16)};
          for (int nib = 0; nib < 8; nib++) {
            int kk = nib & 3, half = nib >> 2;
            u32 bits = (__byte_perm(lb[half], hb[half], (kk << 8) | ((4 + kk) << 12)) & 0xFFFF0000u) |
                       ((wd << (28 - 4 * nib)) & 0x80000000u);
            // (nibble 2j + 1 of a word is its byte j's high nibble: the first of that byte's two values)
            wv[q][t * 8 + (nib >> 1) * 2 + ((nib & 1) ? 0 : 1)] = __int_as_float(bits);
          }
        }
      }
    }
    for (int mi = 0; mi < m; mi++) {
      const float4* xr = xs4 + mi * k4 + c * 256 + lane;
      float xa[32];
      for (int j = 0; j < 8; j++) {
        float4 v = xr[j * 32];
        xa[4 * j] = v.x;
        xa[4 * j + 1] = v.y;
        xa[4 * j + 2] = v.z;
        xa[4 * j + 3] = v.w;
      }
      for (int q = 0; q < R; q++) {
        float p0 = 0.f, p1 = 0.f;
        for (int t = 0; t < 4; t++)
          for (int j = 0; j < 4; j++) {
            int i = t * 8 + j * 2;
            float v = wv[q][i] * xa[i] + wv[q][i + 1] * xa[i + 1];
            if (t < 2) p0 += v; else p1 += v;
          }
        acc[q][mi] += p0 * s0[q] + p1 * s1[q];
      }
    }
  }
  for (int q = 0; q < R; q++) {
    if (r0 + q >= n) break;
    for (int mi = 0; mi < m; mi++) {
      float a = acc[q][mi];
      for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) y[(u64)mi * n + r0 + q] = a;
    }
  }
}
extern "C" __global__ void __launch_bounds__(LMV_T) lm_fp4_gemv_v(const u8* w, const u8* bs, float g, const float* x,
                                                               float* y, int n, int k, int m, int k0, int kf) {
  switch (m) {
    case 1: gemv_v<1, 1>(w, bs, g, x, y, n, k, k0, kf); break;
    case 2: gemv_v<1, 2>(w, bs, g, x, y, n, k, k0, kf); break;
    case 3: gemv_v<1, 3>(w, bs, g, x, y, n, k, k0, kf); break;
    default: gemv_v<1, 4>(w, bs, g, x, y, n, k, k0, kf); break;
  }
}

// the same with a warp on R rows (a block on 16 R rows): the staged x serves more rows, for several input rows
extern "C" __global__ void __launch_bounds__(LMV_T) lm_fp4_gemv_v2(const u8* w, const u8* bs, float g, const float* x,
                                                                float* y, int n, int k, int m, int k0, int kf) {
  switch (m) {
    case 1: gemv_v<2, 1>(w, bs, g, x, y, n, k, k0, kf); break;
    case 2: gemv_v<2, 2>(w, bs, g, x, y, n, k, k0, kf); break;
    case 3: gemv_v<2, 3>(w, bs, g, x, y, n, k, k0, kf); break;
    default: gemv_v<2, 4>(w, bs, g, x, y, n, k, k0, kf); break;
  }
}

// x += y, then o = rmsnorm(x) * w (a row a block of 256): add_f32 then rms_norm_f32 in one, the same arithmetic
extern "C" __global__ void __launch_bounds__(256) lm_add_norm(float* x, const float* y, const float* w, float* o, int d,
                                                             float eps) {
  __shared__ float part[8];
  float* xr = x + (u64)blockIdx.x * d;
  const float* yr = y + (u64)blockIdx.x * d;
  float* orow = o + (u64)blockIdx.x * d;
  float s = 0.0f;
  for (int i = threadIdx.x; i < d; i += 256) {
    float v = xr[i] + yr[i];
    xr[i] = v;
    s += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
  __syncthreads();
  float t = 0.0f;
  for (int i = 0; i < 8; i++) t += part[i];
  float r = rsqrtf(t / (float)d + eps);
  for (int i = threadIdx.x; i < d; i += 256) orow[i] = xr[i] * r * w[i];
}

// o = silu(g) * u (silu_f32 then mul_f32 in one, the same arithmetic)
extern "C" __global__ void lm_silu_mul(const float* g, const float* u, float* o, u64 n) {
  GRID_STRIDE(i, n) {
    float x = g[i];
    float s = x / (1.0f + __expf(-x));
    o[i] = s * u[i];
  }
}

// Causal grouped-query attention of a prompt's rows over the cache, tiled (flash attention in F32): a block takes 32
// query rows of one head and walks the keys 16 at a time through shared memory, keeping each row's running max, sum
// and output (online softmax). 256 threads: thread t holds row t / 8's scores for keys (t % 8) * 2 .. + 2 of a tile,
// and its output cells (t % 8) + 8 i, i < 32. q [heads, rows, 256], caches [kv heads, cap, 256]; out [rows, heads * 256].
// Query row r is at position p0 + r and sees cache rows 0 .. p0 + r. Head size 256.
#define AQ 32
#define AK 16
extern "C" __global__ void __launch_bounds__(256) lm_attn_tile(const float* q, const float* kc, const float* vc, float* out,
                                                              int rows, int heads, int g, float scale, int p0, int cap) {
  // (dynamic shared memory, 65 KB: Q [AQ][257], K [AK][257] padded against bank conflicts, V [AK][256])
  extern __shared__ float sm_a[];
  float (*Qs)[257] = (float (*)[257])sm_a;
  float (*Ks)[257] = (float (*)[257])(sm_a + AQ * 257);
  float (*Vs)[256] = (float (*)[256])(sm_a + AQ * 257 + AK * 257);
  int hh = blockIdx.y, kvh = hh / g, r0 = blockIdx.x * AQ, t = threadIdx.x;
  int row = t / 8, l8 = t % 8;
  const float* kb = kc + (u64)kvh * cap * 256;
  const float* vb = vc + (u64)kvh * cap * 256;
  for (int i = t; i < AQ * 256; i += 256) {
    int rr = i / 256, c = i % 256;
    Qs[rr][c] = r0 + rr < rows ? q[((u64)hh * rows + r0 + rr) * 256 + c] * scale : 0.f;
  }
  float m = -3.402823466e38f, l = 0.f, o[32];
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  int qpos = p0 + r0 + row;
  int last = min(p0 + r0 + AQ - 1, p0 + rows - 1);  // the block's last query position: keys past it never count
  for (int s0 = 0; s0 <= last; s0 += AK) {
    __syncthreads();
    for (int i = t; i < AK * 256; i += 256) {
      int kk = i / 256, c = i % 256, s = s0 + kk;
      bool in = s <= last;
      Ks[kk][c] = in ? kb[(u64)s * 256 + c] : 0.f;
      Vs[kk][c] = in ? vb[(u64)s * 256 + c] : 0.f;
    }
    __syncthreads();
    float sc[2];
    for (int j = 0; j < 2; j++) {
      int kk = l8 * 2 + j, s = s0 + kk;
      float d = 0.f;
      for (int c = 0; c < 256; c++) d += Qs[row][c] * Ks[kk][c];
      sc[j] = s <= qpos ? d : -3.402823466e38f;
    }
    // the tile's max over the row's 8 threads, then the running softmax
    float tm = fmaxf(sc[0], sc[1]);
    for (int off = 4; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, off));
    float mn = fmaxf(m, tm);
    float a = expf(m - mn);
    float p[2], ps = 0.f;
    for (int j = 0; j < 2; j++) {
      p[j] = sc[j] == -3.402823466e38f ? 0.f : expf(sc[j] - mn);
      ps += p[j];
    }
    for (int off = 4; off > 0; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
    l = l * a + ps;
    m = mn;
    for (int i = 0; i < 32; i++) o[i] *= a;
    // the row's 16 probabilities, gathered from its 8 threads
    for (int kk = 0; kk < AK; kk++) {
      float pk = __shfl_sync(0xffffffffu, p[kk % 2], (t & 31 & ~7) | (kk / 2));
      for (int i = 0; i < 32; i++) o[i] += pk * Vs[kk][l8 + 8 * i];
    }
  }
  if (r0 + row < rows) {
    float inv = 1.0f / l;
    for (int i = 0; i < 32; i++) out[(u64)(r0 + row) * heads * 256 + hh * 256 + l8 + 8 * i] = o[i] * inv;
  }
}

// out [rows, 2d] = [a | b], a and b [rows, d] (the MTP layer's input: the normed embedding, then the normed hidden)
extern "C" __global__ void lm_cat2(const float* a, const float* b, float* out, int d, u64 n) {
  u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  u64 r = i / (2 * (u64)d), c = i % (2 * (u64)d);
  out[i] = c < (u64)d ? a[r * d + c] : b[r * d + c - d];
}

// y += t (n values): a split linear's partial sums
extern "C" __global__ void lm_add(float* y, const float* t, u64 n) {
  u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += t[i];
}

// y [rows, n] = x [rows, k] . w [n, k]^T in F32 for a few rows and a small n (the DeltaNet layers' a and b
// projections in a draft's check): a block an output value, its sum over k reduced in the block
extern "C" __global__ void __launch_bounds__(256) lm_small_mm(const float* x, const float* w, float* y, int n, int k) {
  __shared__ float red[8];
  int j = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const float* xr = x + (u64)r * k;
  const float* wr = w + (u64)j * k;
  float s = 0.f;
  for (int c = i; c < k; c += 256) s += xr[c] * wr[c];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((i & 31) == 0) red[i >> 5] = s;
  __syncthreads();
  if (i == 0) {
    float t = 0.f;
    for (int q = 0; q < 8; q++) t += red[q];
    y[(u64)r * n + j] = t;
  }
}

// x [m, k] . W^T for a few rows (m <= 4), W int8 [n, kf] with a scale per row (s [n]): columns k0 .. k0 + k (a window,
// for rows of x too long to stage whole; k a multiple of 512). A warp a row: a lane takes 16 values (16 bytes) a
// step, a warp 512; x staged in shared memory as float4s laid out so that a warp's lanes read consecutive float4s
// (lane l's j-th float4 of 512-value block c at c * 128 + j * 32 + l). The sum over the window times the row's scale.
template <int M>
__device__ __forceinline__ void gemv_i8(const signed char* w, const float* s, const float* x, float* y, int n, int k,
                                        int k0, int kf) {
  extern __shared__ float4 xs4[];
  int k4 = k / 4;
  for (int i = threadIdx.x; i < M * k4; i += blockDim.x) {
    int mi = i / k4, p = i % k4, c = p / 128, q = p % 128;
    xs4[mi * k4 + c * 128 + (q % 4) * 32 + q / 4] = ((const float4*)x)[(u64)mi * (kf / 4) + k0 / 4 + p];
  }
  __syncthreads();
  int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= n) return;
  const signed char* row = w + (u64)r * kf + k0;
  float acc[M];
  for (int mi = 0; mi < M; mi++) acc[mi] = 0.f;
  int steps = k / 512;
  uint4 nxt = *(const uint4*)(row + lane * 16);
  for (int c = 0; c < steps; c++) {
    uint4 cur = nxt;
    if (c + 1 < steps) nxt = *(const uint4*)(row + (u64)(c + 1) * 512 + lane * 16);
    float wv[16];
    u32 words[4] = {cur.x, cur.y, cur.z, cur.w};
    for (int t = 0; t < 4; t++)
      for (int b = 0; b < 4; b++) wv[t * 4 + b] = (float)(signed char)(words[t] >> (8 * b));
    for (int mi = 0; mi < M; mi++) {
      const float4* xr = xs4 + mi * k4 + c * 128 + lane;
      float p = 0.f;
      for (int j = 0; j < 4; j++) {
        float4 v = xr[j * 32];
        p += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[mi] += p;
    }
  }
  float sc = s[r];
  for (int mi = 0; mi < M; mi++) {
    float a = acc[mi];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) y[(u64)mi * n + r] = a * sc;
  }
}

extern "C" __global__ void __launch_bounds__(512) lm_i8_gemv(const signed char* w, const float* s, const float* x,
                                                            float* y, int n, int k, int m, int k0, int kf) {
  switch (m) {
    case 1: gemv_i8<1>(w, s, x, y, n, k, k0, kf); break;
    case 2: gemv_i8<2>(w, s, x, y, n, k, k0, kf); break;
    case 3: gemv_i8<3>(w, s, x, y, n, k, k0, kf); break;
    default: gemv_i8<4>(w, s, x, y, n, k, k0, kf); break;
  }
}

// an int8 weight with a scale per row expanded to F32: out [n, k] = w * s[row]
extern "C" __global__ void lm_i8_to_f32(const signed char* w, const float* s, float* out, u64 k, u64 total) {
  u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) out[i] = (float)w[i] * s[i / k];
}

// x rotated by Hadamard blocks of 256 (convrot; the regular 4x4 Hadamard's Kronecker powers over 16, as W4A8 files'
// weights are rotated): out [rows, k] = x [rows, k] with each block of 256
// times H (symmetric). Block (block of 256, row), 64 threads: four butterfly stages in shared memory.
extern "C" __global__ void __launch_bounds__(64) lm_rot256(const float* x, float* out, int k) {
  __shared__ float v[256];
  int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float* src = x + (u64)r * k + b * 256;
  for (int i = t; i < 256; i += 64) v[i] = src[i];
  __syncthreads();
  for (int st = 0; st < 4; st++) {
    int stride = 1 << (2 * st), low = t % stride, high = t / stride;
    float* p = v + high * stride * 4 + low;
    float a0 = p[0], a1 = p[stride], a2 = p[2 * stride], a3 = p[3 * stride];
    p[0] = a0 + a1 + a2 - a3;
    p[stride] = a0 + a1 - a2 + a3;
    p[2 * stride] = a0 - a1 + a2 + a3;
    p[3 * stride] = a1 + a2 + a3 - a0;
    __syncthreads();
  }
  float* dst = out + (u64)r * k + b * 256;
  for (int i = t; i < 256; i += 64) dst[i] = v[i] * 0.0625f;
}

// x [m, k] . W^T for a few rows (m <= 4), W W4A8 (the asym_w4a8_int8 format, in its rotated basis: x rotated first):
// codes [n, kf / 2] two a byte, the even column in the low nibble; each value round(cb[code] * s_rel[row, group of 16])
// (on the int8 grid, clamped to +-127) times s_ch[row]. Columns k0 .. k0 + k (a window; k a multiple of 1024). A warp
// a row: a lane takes 32 values (16 bytes, two groups) a step, a warp 1024; x staged as lm_fp4_gemv_v stages it.
template <int M>
__device__ __forceinline__ void gemv_w4(const u8* w, const u8* srel, const float* sch, const float* cbg, const float* x,
                                        float* y, int n, int k, int k0, int kf) {
  extern __shared__ float4 xs4[];
  __shared__ float cb[16];
  if (threadIdx.x < 16) cb[threadIdx.x] = cbg[threadIdx.x];
  int k4 = k / 4;
  for (int i = threadIdx.x; i < M * k4; i += blockDim.x) {
    int mi = i / k4, p = i % k4, c = p / 256, q = p % 256;
    xs4[mi * k4 + c * 256 + (q % 8) * 32 + q / 8] = ((const float4*)x)[(u64)mi * (kf / 4) + k0 / 4 + p];
  }
  __syncthreads();
  int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= n) return;
  const u8* row = w + (u64)r * (kf / 2) + k0 / 2;
  const u8* srow = srel + (u64)r * (kf / 16) + k0 / 16;
  float acc[M];
  for (int mi = 0; mi < M; mi++) acc[mi] = 0.f;
  int steps = k / 1024;
  uint4 nxt = *(const uint4*)(row + lane * 16);
  unsigned short snxt = *(const unsigned short*)(srow + lane * 2);
  for (int c = 0; c < steps; c++) {
    uint4 cur = nxt;
    unsigned short sc = snxt;
    if (c + 1 < steps) {
      nxt = *(const uint4*)(row + (u64)(c + 1) * 512 + lane * 16);
      snxt = *(const unsigned short*)(srow + (c + 1) * 64 + lane * 2);
    }
    float s0 = e4m3_value((u8)(sc & 255)), s1 = e4m3_value((u8)(sc >> 8));
    float wv[32];
    u32 words[4] = {cur.x, cur.y, cur.z, cur.w};
    for (int t = 0; t < 4; t++)
      for (int b = 0; b < 4; b++) {
        u8 byte = (u8)(words[t] >> (8 * b));
        int i = t * 8 + b * 2;
        float s = i < 16 ? s0 : s1;
        wv[i] = fminf(fmaxf(rintf(cb[byte & 15] * s), -127.f), 127.f);
        wv[i + 1] = fminf(fmaxf(rintf(cb[byte >> 4] * s), -127.f), 127.f);
      }
    for (int mi = 0; mi < M; mi++) {
      const float4* xr = xs4 + mi * k4 + c * 256 + lane;
      float p = 0.f;
      for (int j = 0; j < 8; j++) {
        float4 v = xr[j * 32];
        p += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
      }
      acc[mi] += p;
    }
  }
  float scale = sch[r];
  for (int mi = 0; mi < M; mi++) {
    float a = acc[mi];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) y[(u64)mi * n + r] = a * scale;
  }
}

extern "C" __global__ void __launch_bounds__(512) lm_w4_gemv(const u8* w, const u8* srel, const float* sch,
                                                            const float* cb, const float* x, float* y, int n, int k,
                                                            int m, int k0, int kf) {
  switch (m) {
    case 1: gemv_w4<1>(w, srel, sch, cb, x, y, n, k, k0, kf); break;
    case 2: gemv_w4<2>(w, srel, sch, cb, x, y, n, k, k0, kf); break;
    case 3: gemv_w4<3>(w, srel, sch, cb, x, y, n, k, k0, kf); break;
    default: gemv_w4<4>(w, srel, sch, cb, x, y, n, k, k0, kf); break;
  }
}

// a W4A8 weight expanded to F32 in its rotated basis (for a prompt's matmul, x rotated first): out [n, k]
extern "C" __global__ void lm_w4_to_f32(const u8* w, const u8* srel, const float* sch, const float* cb, float* out,
                                        u64 k, u64 total) {
  u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  u64 r = i / k, c = i % k;
  u8 byte = w[r * (k / 2) + c / 2];
  int code = (c & 1) ? (byte >> 4) : (byte & 15);
  float s = e4m3_value(srel[r * (k / 16) + c / 16]);
  out[i] = fminf(fmaxf(rintf(cb[code] * s), -127.f), 127.f) * sch[r];
}
