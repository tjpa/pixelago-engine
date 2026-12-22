// Element-wise kernels here are grid-stride loops: the launcher (blocks_for) caps the grid.
// Convolution support for the conv VAEs: im2col for 3x3 convolutions (padding 1, stride 1), per-channel bias,
// GroupNorm (optionally followed by SiLU) and 2x nearest upsampling. Activations are F32 [C, H, W] (one image).
typedef unsigned long long u64;

// col[c * 9 + ky * 3 + kx][j] = x[c][y + ky - 1][x + kx - 1] (0 outside), for pixels p0 + j, j < pc
extern "C" __global__ void im2col3_f32(const float* x, float* col, int c, int h, int w, u64 p0, int pc) {
  // one grid row a (channel, tap): its pc columns along x, so a thread's position takes one 32-bit divide and the
  // writes are contiguous (the 64-bit divides and remainders of a flat index made this compute-bound)
  int r = blockIdx.y, k = r % 9, ch = r / 9, dy = k / 3 - 1, dx = k % 3 - 1;
  const float* xc = x + (u64)ch * h * w;
  float* cr = col + (u64)r * pc;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < pc; j += gridDim.x * blockDim.x) {
    unsigned p = (unsigned)(p0 + j);
    int y = (int)(p / (unsigned)w) + dy, xx = (int)(p % (unsigned)w) + dx;
    float v = (y >= 0 && y < h && xx >= 0 && xx < w) ? xc[y * w + xx] : 0.0f;
    cr[j] = v;
  }
}

// o[ch][p] += b[ch]
extern "C" __global__ void bias_ch_f32(float* o, const float* b, u64 hw, u64 n) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) o[i] += b[i / hw];
}

// GroupNorm over many blocks a group (one block a group leaves most of a large GPU idle on a VAE's big activations):
// two passes (the mean, then the variance about it), each group's n = cpg * hw values cut into `sl` slices.
// gn_part: one block a (slice, group), its partial sum of x (mean null) or of (x - mean)^2 into part[group * sl +
// slice]. gn_stat: one thread a group, its partials summed in f64: stat[group] = the mean (which 0) or 1 / sqrt(var +
// eps) (which 1). gn_apply: y = (x - mean) * rstd * gamma[ch] + beta[ch], then SiLU if silu != 0.
extern "C" __global__ void __launch_bounds__(256) gn_part(const float* x, const float* mean, float* part, int cpg, u64 hw, int sl) {
  __shared__ float red[8];
  int g = blockIdx.y, sc = blockIdx.x;
  u64 n = (u64)cpg * hw, base = (u64)g * n;
  u64 lo = n * sc / sl, hi = n * (sc + 1) / sl;
  float m = mean ? mean[g] : 0.0f;
  float s = 0.0f;
  for (u64 i = lo + threadIdx.x; i < hi; i += 256) {
    float v = x[base + i];
    if (mean) { v -= m; v *= v; }
    s += v;
  }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) { float t = 0.0f; for (int k = 0; k < 8; k++) t += red[k]; part[g * sl + sc] = t; }
}

extern "C" __global__ void gn_stat(const float* part, float* stat, int groups, int sl, u64 n, float eps, int which) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= groups) return;
  double t = 0.0;
  for (int k = 0; k < sl; k++) t += (double)part[g * sl + k];
  stat[g] = which == 0 ? (float)(t / (double)n) : rsqrtf((float)(t / (double)n) + eps);
}

// gn_moments: one block a (slice, group): the sum and the sum of squares, in f64, of the group's values inside a
// window (rows y0 .. y0 + wh and columns x0 .. x0 + ww of each of its cpg channels, planes h x w), into
// part[(group * sl + slice) * 2] and the next.
extern "C" __global__ void __launch_bounds__(256) gn_moments(const float* x, double* part, int cpg, int h, int w, int y0,
                                                             int x0, int wh, int ww, int sl) {
  __shared__ double r1[8], r2[8];
  int g = blockIdx.y, sc = blockIdx.x;
  u64 plane = (u64)wh * ww, n = (u64)cpg * plane;
  u64 lo = n * sc / sl, hi = n * (sc + 1) / sl;
  double s = 0.0, q = 0.0;
  for (u64 i = lo + threadIdx.x; i < hi; i += 256) {
    u64 c = i / plane, r = i % plane;
    int yy = (int)(r / ww), xx = (int)(r % ww);
    double v = x[(((u64)g * cpg + c) * h + y0 + yy) * w + x0 + xx];
    s += v;
    q += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, off);
    q += __shfl_xor_sync(0xffffffffu, q, off);
  }
  if ((threadIdx.x & 31) == 0) { r1[threadIdx.x >> 5] = s; r2[threadIdx.x >> 5] = q; }
  __syncthreads();
  if (threadIdx.x == 0) {
    double a = 0.0, b = 0.0;
    for (int k = 0; k < 8; k++) { a += r1[k]; b += r2[k]; }
    part[((u64)g * sl + sc) * 2] = a;
    part[((u64)g * sl + sc) * 2 + 1] = b;
  }
}

extern "C" __global__ void gn_apply(const float* x, float* o, const float* gamma, const float* beta, const float* mean,
                                    const float* rstd, int cpg, u64 hw, u64 total, int silu) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
    int ch = (int)(i / hw), g = ch / cpg;
    float y = (x[i] - mean[g]) * rstd[g] * gamma[ch] + beta[ch];
    if (silu) y = y / (1.0f + expf(-y));
    o[i] = y;
  }
}

// A window copied between two [c][h][w] arrays: o[ch][dy + y][dx + x] = s[ch][sy + y][sx + x] for y < ny, x < nx
// (n = c * ny * nx).
extern "C" __global__ void copy_window(const float* s, float* o, int sh, int sw, int sy, int sx, int dh, int dw, int dy,
                                       int dx, int ny, int nx, u64 n) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    u64 plane = (u64)ny * nx, ch = i / plane, r = i % plane;
    int y = (int)(r / nx), x = (int)(r % nx);
    o[(ch * dh + dy + y) * dw + dx + x] = s[(ch * sh + sy + y) * sw + sx + x];
  }
}

// o[c][2y + a][2x + b] = x[c][y][x]
extern "C" __global__ void upsample2_f32(const float* x, float* o, int h, int w, u64 n) {
  u64 w2 = 2 * (u64)w;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    u64 r = i / w2;
    int xo = (int)(i % w2), yo = (int)(r % (2 * h));
    u64 ch = r / (2 * h);
    o[i] = x[(ch * h + yo / 2) * w + xo / 2];
  }
}

// o[c][p] = x[c][p] * s[c] + m[c]
extern "C" __global__ void scale_shift_ch_f32(const float* x, float* o, const float* s, const float* m, u64 hw, u64 n) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    u64 c = i / hw;
    o[i] = x[i] * s[c] + m[c];
  }
}

// [(c pi pj), h, w] -> [c, 2h, 2w] with o[c][2y + pi][2x + pj] = x[(c * 4 + pi * 2 + pj)][y][x]
extern "C" __global__ void unpatch2_f32(const float* x, float* o, int h, int w, u64 n) {
  u64 w2 = 2 * (u64)w;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    u64 r = i / w2;
    int xo = (int)(i % w2), yo = (int)(r % (2 * h));
    u64 c = r / (2 * h);
    o[i] = x[((c * 4 + (yo & 1) * 2 + (xo & 1)) * h + yo / 2) * w + xo / 2];
  }
}

// each row of length n (one block a row): x = softmax(x * scale), in place
extern "C" __global__ void __launch_bounds__(1024) softmax_rows_f32(float* x, int n, float scale) {
  __shared__ float part[32];
  __shared__ float stat;
  float* row = x + (u64)blockIdx.x * n;
  float m = -3.402823466e38f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i] * scale);
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) { float t = -3.402823466e38f; for (int k = 0; k < (int)(blockDim.x >> 5); k++) t = fmaxf(t, part[k]); stat = t; }
  __syncthreads();
  float mx = stat, s = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) { float e = expf(row[i] * scale - mx); row[i] = e; s += e; }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) { float t = 0.0f; for (int k = 0; k < (int)(blockDim.x >> 5); k++) t += part[k]; stat = 1.0f / t; }
  __syncthreads();
  float r = stat;
  for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] *= r;
}

// [c, h, w] in -1..1 -> interleaved 8-bit (RGB, RGBA, a plane): round(clamp((x + 1) / 2, 0, 1) * 255)
extern "C" __global__ void to_rgb8_f32(const float* x, unsigned char* o, u64 hw, u64 ch) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < ch * hw; i += (u64)gridDim.x * blockDim.x) {
    u64 p = i / ch, c = i % ch;
    float v = fminf(fmaxf((x[c * hw + p] + 1.0f) * 0.5f, 0.0f), 1.0f);
    o[i] = (unsigned char)rintf(v * 255.0f);
  }
}

// im2col for a 3x3 convolution with stride 2 and padding 1 on the right and bottom only (the VAE encoder's
// downsampling): col[c * 9 + ky * 3 + kx][j] = x[c][2 oy + ky][2 ox + kx] (0 past the edge), output pixel p0 + j
extern "C" __global__ void im2col3s2_f32(const float* x, float* col, int c, int h, int w, u64 p0, int pc) {
  u64 total = (u64)c * 9 * pc;
  int wo = w / 2;
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x) {
    int j = (int)(i % pc);
    u64 r = i / pc;
    int k = (int)(r % 9), ch = (int)(r / 9);
    u64 p = p0 + j;
    int y = 2 * (int)(p / wo) + k / 3, xx = 2 * (int)(p % wo) + k % 3;
    col[i] = (y < h && xx < w) ? x[((u64)ch * h + y) * w + xx] : 0.0f;
  }
}

// [c, 2h, 2w] -> [4c, h, w], channel c * 4 + pi * 2 + pj holding x[c][2y + pi][2x + pj] (unpatch2's inverse)
extern "C" __global__ void patch2_f32(const float* x, float* o, int h, int w, u64 n) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
    u64 hw = (u64)h * w;
    u64 c4 = i / hw, p = i % hw;
    int y = (int)(p / w), xx = (int)(p % w);
    u64 c = c4 / 4;
    int pi = (int)(c4 % 4) / 2, pj = (int)(c4 % 2);
    o[i] = x[(c * 2 * h + 2 * y + pi) * 2 * w + 2 * xx + pj];
  }
}

// interleaved 8-bit RGB [h, w, 3] -> F32 [3, h, w] in -1..1 (v / 255 * 2 - 1)
extern "C" __global__ void rgb8_to_f32(const unsigned char* rgb, float* o, u64 hw) {
  for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < 3 * hw; i += (u64)gridDim.x * blockDim.x) {
    u64 c = i / hw, p = i % hw;
    o[i] = (float)rgb[p * 3 + c] / 255.0f * 2.0f - 1.0f;
  }
}
