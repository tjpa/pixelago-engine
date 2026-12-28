// Gemma 4's own kernels (models/ltx/te.rs): its causal attention, its MLP's gate, and the scaled residual that ends a
// layer.

// One head's row of causal attention over heads of 256 or 512, all in f32: row r of head h sees the keys
// max(0, r - window + 1) ..= r (window 0: all up to r), its scores q . k as they are (no 1 / sqrt(d): Gemma normalizes
// q and k), each group of g query heads sharing a key and value head. q [heads][n][hd], k and v [heads / g][n][hd], o
// [n][heads * hd]. One block a (row, head), 256 threads: 64 keys at a time, a warp scoring a key at a time, then the
// softmax carried on from the keys before (its running maximum, sum and weighted values).
extern "C" __global__ void __launch_bounds__(256) g4_attn(const float* q, const float* k, const float* v, float* o,
                                                          int n, int heads, int g, int hd, int window) {
  __shared__ float qs[512], p[64], red[2];
  const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x, wp = i >> 5, lane = i & 31, two = hd > 256;
  const float* qr = q + ((long long)h * n + r) * hd;
  const float* kb = k + (long long)(h / g) * n * hd;
  const float* vb = v + (long long)(h / g) * n * hd;
  qs[i] = qr[i];
  if (two) qs[i + 256] = qr[i + 256];
  __syncthreads();
  const int from = window > 0 && r + 1 > window ? r + 1 - window : 0;
  float mx = -3.402823466e38f, sum = 0.f, a0 = 0.f, a1 = 0.f;
  for (int s0 = from; s0 <= r; s0 += 64) {
    const int m = min(64, r + 1 - s0);
    for (int s = wp; s < m; s += 8) {
      const float* kr = kb + (long long)(s0 + s) * hd;
      float d = 0.f;
      for (int c = lane; c < hd; c += 32) d += qs[c] * kr[c];
      for (int w = 16; w > 0; w >>= 1) d += __shfl_xor_sync(0xffffffffu, d, w);
      if (lane == 0) p[s] = d;
    }
    __syncthreads();
    if (i < 32) {
      float t = mx;
      for (int s = i; s < m; s += 32) t = fmaxf(t, p[s]);
      for (int w = 16; w > 0; w >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, w));
      float z = 0.f;
      for (int s = i; s < m; s += 32) z += p[s] = expf(p[s] - t);
      for (int w = 16; w > 0; w >>= 1) z += __shfl_xor_sync(0xffffffffu, z, w);
      if (i == 0) red[0] = t, red[1] = z;
    }
    __syncthreads();
    // (the first keys' `mx` is below any score: what came before weighs nothing)
    const float f = expf(mx - red[0]);
    mx = red[0];
    sum = sum * f + red[1];
    a0 *= f;
    a1 *= f;
    for (int s = 0; s < m; s++) {
      const float* vr = vb + (long long)(s0 + s) * hd;
      a0 += p[s] * vr[i];
      if (two) a1 += p[s] * vr[i + 256];
    }
    __syncthreads();
  }
  float* or_ = o + ((long long)r * heads + h) * hd;
  or_[i] = a0 / sum;
  if (two) or_[i + 256] = a1 / sum;
}

// o = gelu(gate) * up, GELU by its tanh approximation
extern "C" __global__ void g4_gate(const float* gate, const float* up, float* o, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = gate[i];
  o[i] = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))) * up[i];
}

// x = (x + y) * s, in place
extern "C" __global__ void g4_res(float* x, const float* y, float s, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = (x[i] + y[i]) * s;
}

// rows of d: x = x * s + b, in place (b one value a column; null: none)
extern "C" __global__ void g4_scale_bias(float* x, const float* b, float s, int d, unsigned long long n) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * s + (b ? b[i % d] : 0.f);
}

// one of `n` states into the interleaved rows the projections read: o[r][c * n + l] = x[r][c]. One block a row, 256
// threads.
extern "C" __global__ void g4_interleave(const float* x, float* o, int d, int n, int l) {
  const float* xr = x + (long long)blockIdx.x * d;
  float* or_ = o + (long long)blockIdx.x * d * n;
  for (int c = threadIdx.x; c < d; c += blockDim.x) or_[(long long)c * n + l] = xr[c];
}
