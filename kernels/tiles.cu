// Tiled VAE passes (src/models/tiles.rs): a tile's output blended into the whole on the GPU, in the same f32 operations
// as the host's blend (each product and sum rounded on its own, as separate tensor operations do them: no
// contractions).
typedef unsigned long long u64;

// The weight of cell i of a tile's side of len cells feathered over fe cells: rising over the first fe and falling over
// the last (1 when the side is no longer than fe). Each factor (t + 1) / fe is divided in f64 and rounded to f32.
__device__ float feather(int i, int len, int fe) {
  float m = 1.0f;
  if (fe >= len) return m;
  if (i < fe) m = __fmul_rn(m, (float)((double)(i + 1) / (double)fe));
  int j = len - 1 - i;
  if (j < fe) m = __fmul_rn(m, (float)((double)(j + 1) / (double)fe));
  return m;
}

// For y < ly, x < lx and each of c channels: out[ch][oy + y][ox + x] += p[ch][y][x] * m and (channel 0)
// div[oy + y][ox + x] += m, with m = feather(y, th, fe) * feather(x, tw, fe). p is c x th x tw; out's planes are
// `plane` cells, its rows ow wide.
extern "C" __global__ void tile_blend(float* out, float* div, const float* p, int c, int ow, u64 plane, int oy, int ox,
                                      int th, int tw, int ly, int lx, int fe) {
  u64 n = (u64)c * ly * lx;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    int x = (int)(i % lx);
    u64 r = i / lx;
    int y = (int)(r % ly), ch = (int)(r / ly);
    float m = __fmul_rn(feather(y, th, fe), feather(x, tw, fe));
    u64 o = (u64)(oy + y) * ow + ox + x;
    out[ch * plane + o] = __fadd_rn(out[ch * plane + o], __fmul_rn(p[((u64)ch * th + y) * tw + x], m));
    if (ch == 0) div[o] = __fadd_rn(div[o], m);
  }
}

// acc[i] = out[i] / div[i % plane] (first) or acc[i] + out[i] / div[i % plane], for i < n.
extern "C" __global__ void tile_norm(float* acc, const float* out, const float* div, u64 plane, u64 n, int first) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    float v = __fdiv_rn(out[i], div[i % plane]);
    acc[i] = first ? v : __fadd_rn(acc[i], v);
  }
}

// acc[i] = (first ? 0 : acc[i]) + v[i]: a pass's output added to the sum of the passes.
extern "C" __global__ void tile_add(float* acc, const float* v, u64 n, int first) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    acc[i] = first ? v[i] : __fadd_rn(acc[i], v[i]);
}

// acc[i] /= k: the sum of the passes to their mean.
extern "C" __global__ void tile_mean(float* acc, u64 n, float k) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    acc[i] = __fdiv_rn(acc[i], k);
}
