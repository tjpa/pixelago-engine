// Qwen3.5 text encoder kernels (compiled after fx_kernels.cu and moss.cu, whose helpers they use). Prompt-length
// work: one block a row (or a row and head) unless noted.
//   q35_dq        dequantize int32 GEMM rows: o = c * xs[row] * ws[col]
//   q35_conv      causal depthwise conv (kernel 4, no bias) over time, then SiLU          (grid-stride over cells)
//   q35_delta     the gated delta rule, recurrently, one block of 128 threads a value head
//   q35_gnorm     per-head RMSNorm with weight, times silu(z)                              (a block a row and head)
//   q35_attn_prep q or k of one head: dequantize, (1 + w) RMSNorm, split-half RoPE on the first rot dims
//   q35_attn      causal grouped-query attention, head size 256                           (a block a query row and head)
//   q35_gate      o *= sigmoid(gate) (the gate interleaved per head in the q projection), F32
//   q35_swiglu_q  silu(dq(g)) * dq(u), rotated and quantized

extern "C" __global__ void q35_dq(const int* c, const float* xs, const float* ws, float* o, int d, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long r = i / d;
    int col = (int)(i % d);
    o[i] = (float)c[i] * (xs[r] * ws[col]);
  }
}

// o[t][c] = silu(sum_k w[c][k] * x[t - 3 + k][c]), x rows of d cells, w [d][4]
extern "C" __global__ void q35_conv(const float* x, const float* w, float* o, int d, int t_len) {
  long long n = (long long)d * t_len;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    int t = (int)(i / d), c = (int)(i % d);
    float s = 0.f;
    for (int k = 0; k < 4; k++) {
      int tt = t - 3 + k;
      if (tt >= 0) s += w[c * 4 + k] * x[(long long)tt * d + c];
    }
    o[i] = s / (1.0f + expf(-s));
  }
}

// mixed rows [T, 2 kd + vd] (q | k | v after conv), a and b [T, vh], A_log [vh], dt_bias [vh]; out [T, vh * 128].
// Value head h reads key head h / (vh / kh). q and k are L2-normalized, q scaled by 1/sqrt(128). State S[i][j] (key i,
// value j): thread j keeps column j. Each step: S *= exp(g); kv = S^T k; u = beta (v - kv); S += k u^T; o = S^T q.
extern "C" __global__ void __launch_bounds__(128) q35_delta(const float* mixed, const float* a, const float* b,
                                                           const float* a_log, const float* dt_bias, float* out,
                                                           int t_len, int kh, int vh) {
  __shared__ float qs[128], ks[128], red[4];
  int h = blockIdx.x, j = threadIdx.x, khh = h / (vh / kh);
  int kd = kh * 128, row = 2 * kd + vh * 128;
  float S[128];
  for (int i = 0; i < 128; i++) S[i] = 0.f;
  float A = -expf(a_log[h]), dtb = dt_bias[h];
  for (int t = 0; t < t_len; t++) {
    const float* m = mixed + (long long)t * row;
    float qv = m[khh * 128 + j], kv = m[kd + khh * 128 + j], vv = m[2 * kd + h * 128 + j];
    // L2 norms of q and k (F.normalize: x / max(|x|, 1e-12))
    float sq = qv * qv, sk = kv * kv;
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
    __shared__ float rq[4], rk[4];
    if ((j & 31) == 0) { rq[j >> 5] = sq; rk[j >> 5] = sk; }
    __syncthreads();
    float nq = fmaxf(sqrtf(rq[0] + rq[1] + rq[2] + rq[3]), 1e-12f), nk = fmaxf(sqrtf(rk[0] + rk[1] + rk[2] + rk[3]), 1e-12f);
    qs[j] = qv / nq * 0.08838834764831845f;
    ks[j] = kv / nk;
    __syncthreads();
    float av = a[(long long)t * vh + h] + dtb;
    float sp = av > 20.f ? av : log1pf(expf(av));
    float decay = expf(A * sp), beta = 1.0f / (1.0f + expf(-b[(long long)t * vh + h]));
    float kvd = 0.f;
    for (int i = 0; i < 128; i++) { S[i] *= decay; kvd += S[i] * ks[i]; }
    float u = beta * (vv - kvd);
    float o = 0.f;
    for (int i = 0; i < 128; i++) { S[i] += ks[i] * u; o += S[i] * qs[i]; }
    out[(long long)t * vh * 128 + h * 128 + j] = o;
    __syncthreads();
  }
  (void)red;
}

// block (row r, head h): o[r, h*128 + c] = rmsnorm(o[r, h, :]) * w[c] * silu(z[r, h*128 + c]), in place
extern "C" __global__ void __launch_bounds__(128) q35_gnorm(float* o, const float* z, const float* w, int heads, float eps) {
  __shared__ float red[4];
  long long base = ((long long)blockIdx.x * heads + blockIdx.y) * 128;
  int c = threadIdx.x;
  float v = o[base + c], s = v * v;
  for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
  if ((c & 31) == 0) red[c >> 5] = s;
  __syncthreads();
  float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
  float g = z[base + c];
  o[base + c] = v * inv * w[c] * (g / (1.0f + expf(-g)));
}

// block (row r, head h) of a projection c [rows, stride] (int32), head slice at h * hstride: dequantize hd cells,
// RMSNorm with (1 + w) weights (wn holds 1 + w), split-half RoPE on the first rot cells (pairs (j, j + rot/2)) at
// position r with inverse frequencies invf[rot/2]; out [heads, rows, hd]. wn null: no norm, no RoPE (v).
extern "C" __global__ void __launch_bounds__(256) q35_attn_prep(const int* c, const float* xs, const float* ws, const float* wn,
                                                               const float* invf, float* out, int rows, int stride,
                                                               int hstride, int hd, int rot, float eps) {
  __shared__ float h[256];
  __shared__ float red[8];
  int r = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
  long long off = (long long)r * stride + hh * hstride;
  float v = i < hd ? (float)c[off + i] * (xs[r] * ws[hh * hstride + i]) : 0.f;
  if (wn) {
    float s = v * v;
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((i & 31) == 0) red[i >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 8; k++) t += red[k];
    v = v * rsqrtf(t / (float)hd + eps) * wn[i];
  }
  h[i] = v;
  __syncthreads();
  if (wn && i < rot) {
    int half = rot / 2, j = i % half;
    float ang = (float)r * invf[j];
    float co = cosf(ang), si = sinf(ang);
    v = i < half ? h[i] * co - h[i + half] * si : h[i] * co + h[i - half] * si;
  }
  if (i < hd) out[((long long)hh * rows + r) * hd + i] = v;
}

// block (query row r, head h): causal attention over keys 0..r of kv head h / g, head size 256 (a thread a dim);
// out [rows, heads * 256]
extern "C" __global__ void __launch_bounds__(256) q35_attn(const float* q, const float* k, const float* v, float* out,
                                                          float* scratch, int rows, int heads, int g, float scale) {
  __shared__ float qs[256];
  __shared__ float red[8];
  int r = blockIdx.x, hh = blockIdx.y, i = threadIdx.x, kvh = hh / g;
  qs[i] = q[((long long)hh * rows + r) * 256 + i];
  __syncthreads();
  float* p = scratch + ((long long)hh * rows + r) * rows;  // this row's scores
  const float* kb = k + (long long)kvh * rows * 256;
  const float* vb = v + (long long)kvh * rows * 256;
  for (int s = i; s <= r; s += 256) {
    float d = 0.f;
    for (int c = 0; c < 256; c++) d += qs[c] * kb[(long long)s * 256 + c];
    p[s] = d * scale;
  }
  __syncthreads();
  float mx = -3.402823466e38f;
  for (int s = i; s <= r; s += 256) mx = fmaxf(mx, p[s]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((i & 31) == 0) red[i >> 5] = mx;
  __syncthreads();
  mx = red[0];
  for (int k2 = 1; k2 < 8; k2++) mx = fmaxf(mx, red[k2]);
  __syncthreads();
  float sum = 0.f;
  for (int s = i; s <= r; s += 256) { float e = expf(p[s] - mx); p[s] = e; sum += e; }
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if ((i & 31) == 0) red[i >> 5] = sum;
  __syncthreads();
  float tot = 0.f;
  for (int k2 = 0; k2 < 8; k2++) tot += red[k2];
  __syncthreads();
  float acc = 0.f;
  for (int s = 0; s <= r; s++) acc += p[s] * vb[(long long)s * 256 + i];
  out[(long long)r * heads * 256 + hh * 256 + i] = acc / tot;
}

// o [rows, heads * hd] *= sigmoid(gate), gate cells at row * stride + h * hstride + hd + c of the int32 q projection
extern "C" __global__ void q35_gate(float* o, const int* c, const float* xs, const float* ws, int heads, int hd,
                                   int stride, int hstride, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long r = i / (heads * hd);
    int rem = (int)(i % (heads * hd)), h = rem / hd, cc = rem % hd;
    int col = h * hstride + hd + cc;
    float g = (float)c[r * stride + col] * (xs[r] * ws[col]);
    o[i] *= 1.0f / (1.0f + expf(-g));
  }
}

// a = silu(dq(g)) * dq(u) over f cells, rotated and quantized
extern "C" __global__ void __launch_bounds__(NT) q35_swiglu_q(const int* g, const int* u, const float* xs, const float* wg,
                                                             const float* wu, unsigned* q8, float* xs2, int f) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  long long r = blockIdx.x;
  float s = xs[r];
  for (int i = threadIdx.x; i < f; i += NT) {
    float gv = (float)g[r * f + i] * (s * wg[i]), uv = (float)u[r * f + i] * (s * wu[i]);
    row[i] = gv / (1.0f + expf(-gv)) * uv;
  }
  __syncthreads();
  hadamard(row, f);
  quantize(row, f, blockIdx.x, q8, xs2, red);
}
