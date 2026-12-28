// LTX-2.5's diffusion model (compiled after fx_kernels.cu, whose helpers it uses: hadamard, quantize, emit, block_sum,
// dqx). One block of NT (256) threads a row unless noted. A product's rows come as int32 with a scale a row (xs) and a
// column (ws), or (f32) as F32; the next product's rows leave rotated and in int8, or as F32: `emit`.
//   ltx_norm    a gated residual, then RMSNorm without a weight (or LayerNorm), modulated or not, for one or two products
//   ltx_res     gated residual
//   ltx_heads   one of q, k, v: bias, RMSNorm over all heads at once, RoPE with frequencies of each head's own
//   ltx_gate    the attention's output times 2 sigmoid(logit) a row and head
//   ltx_gelu    bias, GELU (tanh)
//   ltx_bias    adds a row to every row
//   ltx_transpose, ltx_sound   between latents and rows
//
// A modulation value is a block's own table plus what the timestep gives: tab[c] + ada[g * stride + c], where a row r of
// the stream belongs to group g = (r0 + r) / per (a latent frame, when frames have sigmas of their own).

__device__ __forceinline__ unsigned short to_bf16(float v) {
  unsigned b = __float_as_uint(v);
  return (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

// ltx_norm's arguments. x [rows, d]. c not null: first x += gate * (c + bias), written back (gtab null: no gate; the
// gate's own groups gper, gstride). Then the rows normalized (kind: 0 RMSNorm, 1 LayerNorm, 2 not) into one or two
// outputs (out2 null: one), each with its modulation (shift, scale; null: none), as int8 with a scale a row or F32, and
// in BF16 to bf when not null.
struct Out {
  const float *tsh, *ash, *tsc, *asc;
  float* out;
  float* xs;
  unsigned short* bf;
};
struct NormArgs {
  float* x;
  const unsigned* c;
  const float *xs, *ws, *bias, *gtab, *gada;
  Out a, b;
  long long stride, gstride;
  int per, gper, d, kind, cf32, af32, bf32;
  float eps;
};

__device__ void norm_out(float* row, const float* from, const Out& o, long long g, int d, long long r, float* red, int f32) {
  for (int c = threadIdx.x; c < d; c += NT) {
    float v = from[c];
    if (o.tsh) v = v * (1.f + (o.tsc[c] + o.asc[g + c])) + (o.tsh[c] + o.ash[g + c]);
    row[c] = v;
    if (o.bf) o.bf[r * d + c] = to_bf16(v);
  }
  __syncthreads();
  emit(row, d, r, o.out, o.xs, red, f32);
}

extern "C" __global__ void __launch_bounds__(NT) ltx_norm(NormArgs p) {
  extern __shared__ float row[];   // d values; twice that for two outputs
  __shared__ float red[NT / 32];
  const int d = p.d;
  const long long r = blockIdx.x, g = r / p.per * p.stride, gg = r / p.gper * p.gstride;
  float* xr = p.x + r * d;
  float* base = p.b.out ? row + d : row;
  const float s = p.c && !p.cf32 ? p.xs[r] : 0.f;
  float sum = 0.f, ss = 0.f;
  for (int c = threadIdx.x; c < d; c += NT) {
    float v = xr[c];
    if (p.c) {
      float y = dqx(p.c[r * d + c], s, p.cf32 ? 0.f : p.ws[c], p.cf32);
      if (p.bias) y += p.bias[c];
      if (p.gtab) y *= p.gtab[c] + p.gada[gg + c];
      v += y;
      xr[c] = v;
    }
    base[c] = v;
    sum += v;
    ss += v * v;
  }
  float mean = 0.f, inv = 1.f;
  if (p.kind == 1) {
    mean = block_sum(sum, red) / (float)d;
    ss = 0.f;
    for (int c = threadIdx.x; c < d; c += NT) { float v = base[c] - mean; ss += v * v; }
  }
  if (p.kind != 2) inv = rsqrtf(block_sum(ss, red) / (float)d + p.eps);
  for (int c = threadIdx.x; c < d; c += NT) base[c] = (base[c] - mean) * inv;
  __syncthreads();
  norm_out(row, base, p.a, g, d, r, red, p.af32);
  if (p.b.out) {
    __syncthreads();
    norm_out(row, base, p.b, g, d, r, red, p.bf32);
  }
}

// x += gate * (c + bias), rows of d. tab null: no gate; bias null: none. r0: the first row's place in its stream.
extern "C" __global__ void ltx_res(float* x, const unsigned* c, const float* xs, const float* ws, const float* bias,
    const float* tab, const float* ada, long long stride, int per, int r0, int d, int f32) {
  const long long r = blockIdx.x, g = (r0 + r) / per * stride;
  const float s = f32 ? 0.f : xs[r];
  for (int k = threadIdx.x; k < d; k += blockDim.x) {
    float v = dqx(c[r * d + k], s, f32 ? 0.f : ws[k], f32);
    if (bias) v += bias[k];
    if (tab) v *= tab[k] + ada[g + k];
    x[r * d + k] += v;
  }
}

// c [rows, heads * hd] -> o [nh, rows, hd] F32, heads h0 .. h0 + nh. nw null: no norm. cs null: no RoPE; else the
// pairs (j, j + hd / 2) of all the heads, head after head, turn at pad frequencies of 0 and then at each frequency
// for each axis in turn: cs [entries, nf, 2] (cos, sin), idx [rows, axes] the row's entry on each axis.
extern "C" __global__ void __launch_bounds__(NT) ltx_heads(const unsigned* c, const float* xs, const float* ws,
    const float* bias, const float* nw, float eps, const float2* cs, const int* idx, int axes, int nf, int pad, float* o,
    int rows, int heads, int hd, int h0, int nh, int f32) {
  __shared__ float red[NT / 32];
  const int r = blockIdx.x, d = heads * hd, half = hd / 2;
  const unsigned* cr = c + (long long)r * d;
  const float s = f32 ? 0.f : xs[r];
  auto val = [&](int k) { return dqx(cr[k], s, f32 ? 0.f : ws[k], f32) + bias[k]; };
  float inv = 1.f;
  if (nw) {
    float ss = 0.f;
    for (int k = threadIdx.x; k < d; k += NT) { float v = val(k); ss += v * v; }
    inv = rsqrtf(block_sum(ss, red) / (float)d + eps);
  }
  for (int p = threadIdx.x; p < nh * half; p += NT) {
    const int h = p / half, j = p % half, k = (h0 + h) * hd + j, gp = (h0 + h) * half + j - pad;
    float a = val(k), b = val(k + half);
    if (nw) { a = a * inv * nw[k]; b = b * inv * nw[k + half]; }
    if (cs && gp >= 0) {
      float2 t = cs[(long long)idx[(long long)r * axes + gp % axes] * nf + gp / axes];
      float a2 = a * t.x - b * t.y;
      b = a * t.y + b * t.x;
      a = a2;
    }
    float* q = o + ((long long)h * rows + r) * hd;
    q[j] = a;
    q[j + half] = b;
  }
}

// o [rows, heads * hd] times 2 sigmoid(g [rows, heads] + bias) -> out
extern "C" __global__ void __launch_bounds__(NT) ltx_gate(const float* o, const float* g, const float* bias, float* out,
    float* xs, int heads, int hd, int f32) {
  extern __shared__ float row[];
  __shared__ float red[NT / 32];
  const long long r = blockIdx.x;
  const int d = heads * hd;
  for (int k = threadIdx.x; k < d; k += NT) {
    int h = k / hd;
    row[k] = o[r * d + k] * (2.f / (1.f + expf(-(g[r * heads + h] + bias[h]))));
  }
  __syncthreads();
  emit(row, d, r, out, xs, red, f32);
}

// gelu(c + bias) -> out. bias null: none. Rows of 16,384 (64 KiB of shared memory: three blocks a processor), so a
// block has GT threads.
#define GT 1024
extern "C" __global__ void __launch_bounds__(GT) ltx_gelu(const unsigned* c, const float* xs, const float* ws,
    const float* bias, float* out, float* xs2, int k, int f32in, int f32) {
  extern __shared__ float row[];
  __shared__ float red[GT / 32];
  const long long r = blockIdx.x;
  const float s = f32in ? 0.f : xs[r];
  for (int i = threadIdx.x; i < k; i += GT) {
    float v = dqx(c[r * k + i], s, f32in ? 0.f : ws[i], f32in);
    if (bias) v += bias[i];
    // (1 + tanh u) / 2 = 1 / (1 + 2^(-2 u log2 e))
    row[i] = v * __frcp_rn(1.f + exp2f(-2.302208198f * (v + 0.044715f * v * v * v)));
  }
  __syncthreads();
  if (f32) {
    emit<GT>(row, k, r, out, xs2, red, f32);
    return;
  }
  hadamard<GT>(row, k);
  // (`quantize` with the scale's reciprocal: a division for each value took as long as the rotation)
  float am = 0.f;
  for (int i = threadIdx.x; i < k; i += GT) am = fmaxf(am, fabsf(row[i]));
  am = block_max<GT>(am, red);
  const float sc = fmaxf(am / 127.f, 1e-30f), inv = 1.f / sc;
  for (int w = threadIdx.x; w < k / 4; w += GT) {
    unsigned word = 0;
    for (int i = 0; i < 4; i++) word |= (unsigned)(__float2int_rn(row[4 * w + i] * inv) & 255) << (8 * i);
    ((unsigned*)out)[r * (k / 4) + w] = word;
  }
  if (threadIdx.x == 0) xs2[r] = sc;
}

extern "C" __global__ void ltx_bias(float* x, const float* b, int d, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    x[i] += b[i % d];
}

// o [cols, rows] = x [rows, cols] transposed
extern "C" __global__ void ltx_transpose(const float* x, float* o, long long rows, long long cols, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    o[i] = x[i % rows * cols + i / rows];
}

// the sound's latent [ch, t, bins] to rows [t, ch * bins], or (back) the rows to the latent
extern "C" __global__ void ltx_sound(const float* x, float* o, long long t, int bins, int d, int back, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long r = i / d, k = i % d, l = (k / bins * t + r) * bins + k % bins;
    if (back) o[l] = x[i]; else o[i] = x[l];
  }
}

// A video [ch, frames, cells] with frames held to `clean`, by each frame's two numbers `by`. Toward the model (v null):
// clean + by1 (x - clean). Back from it: by0 v + by1 (x - clean).
extern "C" __global__ void ltx_hold(const float* x, const float* v, const float* clean, float* o, const float* by,
    int cells, int frames, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    const float* b = by + 2 * (i / cells % frames);
    // (a frame made freely is left as it is, not rounded)
    if (v) o[i] = b[1] == 0.f ? v[i] : b[0] * v[i] + b[1] * (x[i] - clean[i]);
    else o[i] = b[1] == 1.f ? x[i] : clean[i] + b[1] * (x[i] - clean[i]);
  }
}
