// Qwen3-VL's vision tower (models/qwen3/vision.rs, with its deepstack mergers): LayerNorm with a bias, a row bias,
// GELU (tanh's or erf's), q/k/v to heads with 2D rotate-half RoPE from a table of angles, and the rotate-half RoPE of
// the language model at three-axis positions. Activations are F32.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

__device__ float vl_block_sum(float v, float* sh) {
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

// o = (x - mean) / sqrt(var + eps) * w + b over rows of d; one block of 256 threads a row
extern "C" __global__ void __launch_bounds__(256) vl_layer_norm(const float* x, const float* w, const float* b, float* o,
                                                                int d, float eps) {
  __shared__ float sh[9];
  const float* xr = x + (long long)blockIdx.x * d;
  float* orow = o + (long long)blockIdx.x * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c];
  float mean = vl_block_sum(s, sh) / d;
  float v = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) {
    float t = xr[c] - mean;
    v += t * t;
  }
  float r = rsqrtf(vl_block_sum(v, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) orow[c] = (xr[c] - mean) * r * w[c] + b[c];
}

// x[r][c] += b[c]
extern "C" __global__ void vl_bias(float* x, const float* b, int d, u64 n) {
  GRID_STRIDE(i, n) x[i] += b[i % d];
}

// x = gelu(x): erf's (exact) or tanh's approximation
extern "C" __global__ void vl_gelu(float* x, int exact, u64 n) {
  GRID_STRIDE(i, n) {
    float v = x[i];
    x[i] = exact ? 0.5f * v * (1.f + erff(v * 0.70710678118654752f))
                 : 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  }
}

// One of q, k, v from the fused qkv rows ([n][3 * heads * hd]: q, then k, then v), as heads [heads][n][hd], rotated
// half by half when `ang` is given ([n][hd / 2] angles: (a, b) at (j, j + hd/2) -> (a cos - b sin, b cos + a sin)).
// One block of hd / 2 threads a (row, head).
// (`hp`: the output's head width, hd or more, the rest left as it is: zeros for a padded head)
extern "C" __global__ void vl_heads(const float* qkv, const float* ang, float* o, int n, int heads, int hd, int part, int hp) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = hd / 2;
  const float* xi = qkv + (long long)r * 3 * heads * hd + (long long)part * heads * hd + h * hd;
  float* oi = o + ((long long)h * n + r) * hp;
  float a = xi[j], b = xi[j + half];
  if (ang) {
    float s, c;
    sincosf(ang[(long long)r * half + j], &s, &c);
    oi[j] = a * c - b * s;
    oi[j + half] = b * c + a * s;
  } else {
    oi[j] = a;
    oi[j + half] = b;
  }
}

// The language model's q, k or v rows ([n][heads * hd]) as heads [heads][n][hd], rotated half by half at angles `ang`
// ([n][hd / 2]: each row's own, the three-axis positions' interleaved frequencies) when `rope` is set.
extern "C" __global__ void vl_rope_heads(const float* x, const float* ang, float* o, int n, int heads, int hd, int rope) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x, half = hd / 2;
  if (j >= half) return;
  const float* xi = x + ((long long)r * heads + h) * hd;
  float* oi = o + ((long long)h * n + r) * hd;
  float a = xi[j], b = xi[j + half];
  if (rope) {
    float s, c;
    sincosf(ang[(long long)r * half + j], &s, &c);
    oi[j] = a * c - b * s;
    oi[j + half] = b * c + a * s;
  } else {
    oi[j] = a;
    oi[j + half] = b;
  }
}

// Attention's rows of padded heads ([n][heads * hp]) back to the heads' own width ([n][heads * hd]).
extern "C" __global__ void vl_unpad_heads(const float* a, float* o, int n, int heads, int hd, int hp) {
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  o[((long long)r * heads + h) * hd + j] = a[((long long)r * heads + h) * hp + j];
}
