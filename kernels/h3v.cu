// MiniMax-H3's video model: its latents to rows and back, and its video VAE's
// tokens and frames. One thread an item; arrays are F32.

#include "half.h"

typedef unsigned int u32;
typedef unsigned long long u64;

#define ITEM(i, n) u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;

// ---- the model's rows ----

// row (f, gy, gx) of 96: channel c, then the 2 x 2 patch's (y, x). lat [24, frames, h, w]. item = value
extern "C" __global__ void v_patchify(const float* lat, float* o, u32 h, u32 w, u32 frames, u64 n) {
  ITEM(i, n);
  u32 col = i % 96, gw = w / 2, gh = h / 2;
  u64 r = i / 96;
  u32 gx = r % gw, gy = r / gw % gh, f = r / gw / gh;
  o[i] = lat[(((u64)(col / 4) * frames + f) * h + 2 * gy + col / 2 % 2) * w + 2 * gx + col % 2];
}

// v_patchify's inverse, negated: the model's output is the velocity toward the data, the sampler's away from it.
// item = latent cell
extern "C" __global__ void v_velocity(const float* rows, float* o, u32 h, u32 w, u32 frames, u64 n) {
  ITEM(i, n);
  u32 x = i % w, y = i / w % h;
  u64 plane = i / w / h;
  u32 f = plane % frames, c = plane / frames;
  o[i] = -rows[(((u64)f * (h / 2) + y / 2) * (w / 2) + x / 2) * 96 + c * 4 + y % 2 * 2 + x % 2];
}

// the sound's rows, 32 channels each, one ear's then the other's: lat [32, 2, t] times `carry`. item = value
extern "C" __global__ void v_audio_rows(const float* lat, float* o, float carry, u32 t, u64 n) {
  ITEM(i, n);
  u32 c = i % 32, r = i / 32;
  o[i] = lat[(u64)c * 2 * t + r] * carry;
}

// the sound's velocity along the video's sigma, from the model's along its own (rows, negated as v_velocity) and the
// carried latent: (1 - scale) x + (1 + (scale - 1) sigma) v, x = lat * carry. item = latent cell
extern "C" __global__ void v_audio_velocity(const float* rows, const float* lat, float* o, float carry, float scale,
                                            float sigma, u32 t, u64 n) {
  ITEM(i, n);
  u32 c = i / (2 * t), r = i % (2 * t);
  o[i] = (1.0f - scale) * (lat[i] * carry) - (1.0f + (scale - 1.0f) * sigma) * rows[(u64)r * 32 + c];
}

// ---- the video VAE ----

// the tokens of tiles `first ..` of a run of nf latent frames from frame f0: row (tile, frame, y, x) of 24 channels, out
// of the model's scale (st: mean 24 | std 24). A frame past the last repeats it. item = row
extern "C" __global__ void v_gather(const float* lat, const float* st, const u32* ys, const u32* xs, float* o, u32 lw,
                                    u32 lh, u32 frames, u32 ntx, u32 first, u32 f0, u32 nf, u64 n) {
  ITEM(i, n);
  u32 t = i % (nf * 256), tile = first + i / (nf * 256);
  u32 f = f0 + t / 256, y = ys[tile / ntx] + t % 256 / 16, x = xs[tile % ntx] + t % 16;
  if (f >= frames) f = frames - 1;
  for (u32 c = 0; c < 24; c++) o[i * 24 + c] = lat[(((u64)c * frames + f) * lh + y) * lw + x] * st[24 + c] + st[c];
}

// a tile's rows: its `grid` tokens, the 4 registers, a zero row. item = row
extern "C" __global__ void v_pack(const float* emb, const float* reg, float* h, u32 d, u32 grid, u64 n) {
  ITEM(i, n);
  u32 ntok = grid + 5, t = i % ntok;
  u64 tile = i / ntok;
  float* hr = h + i * d;
  const float* s = t < grid ? emb + (tile * grid + t) * d : reg + (u64)(t - grid) * d;
  for (u32 j = 0; j < d; j++) hr[j] = t == grid + 4 ? 0.0f : s[j];
}

// frame f of every tile's pixels [tile][3][256][256] from its tokens' outputs (ntok rows a tile of 3 colours x 4 frames
// x 16 x 16), F16. item = pixel value
extern "C" __global__ void v_unpatch(const __half* out, float* d, u32 ntok, u32 f, u64 n) {
  ITEM(i, n);
  u32 tile = i / 196608, c = i % 196608 / 65536, y = i % 65536 / 256, x = i % 256;
  u64 row = (u64)tile * ntok + (f / 4) * 256 + y / 16 * 16 + x / 16;
  d[i] = __half2float(out[row * 3072 + c * 1024 + f % 4 * 256 + y % 16 * 16 + x % 16]);
}

// a frame's bytes, RGB interleaved: planes `a`, or a blend of `b` (the frame as the run before made it) into them, wa
// of a and the rest of b; times std plus mean (st: mean 3 | std 3). item = byte
extern "C" __global__ void v_frame(const float* a, const float* b, const float* st, unsigned char* o, float wa, u64 px,
                                   u64 n) {
  ITEM(i, n);
  u32 c = i % 3;
  u64 at = c * px + i / 3;
  float v = b ? b[at] * (1.0f - wa) + a[at] * wa : a[at];
  v = fminf(fmaxf(v * st[3 + c] + st[c], 0.0f), 1.0f);
  o[i] = (unsigned char)(v * 255.0f + 0.5f);
}

// ---- the video VAE's encoder, on one frame ----

// a 3 x 3 convolution's columns: col[ch * 9 + k][j] is what tap k of output place p0 + j reads of channel ch, places off
// the picture mirrored about its edge. stride 1 is padded by one all round, 2 by one below and to the right
extern "C" __global__ void e_cols(const float* x, float* col, int c, int h, int w, int stride, u64 p0, int pc) {
  int wo = w / stride, pad = stride == 1;
  ITEM(i, (u64)c * 9 * pc);
  u64 r = i / pc, p = p0 + i % pc;
  int k = (int)(r % 9), ch = (int)(r / 9);
  int y = (int)(p / wo) * stride + k / 3 - pad, xx = (int)(p % wo) * stride + k % 3 - pad;
  y = y < 0 ? -y : y >= h ? 2 * h - 2 - y : y;
  xx = xx < 0 ? -xx : xx >= w ? 2 * w - 2 - xx : xx;
  col[i] = x[((u64)ch * h + y) * w + xx];
}

// ---- the latent upscaler ----

// o[c][t][p] = b[c] + the sum over k of w[c][k] x[c][t + k - taps / 2][p], frames off the video zero. x [c, f, plane].
// One thread a value of o
extern "C" __global__ void u_over_time(const float* x, const float* w, const float* b, float* o, int taps, int f,
                                       u64 plane, u64 n) {
  ITEM(i, n);
  u64 line = i / plane, p = i % plane, c = line / f;
  int t = (int)(line % f);
  float v = b[c];
  for (int k = 0; k < taps; k++) {
    int at = t + k - taps / 2;
    if (at >= 0 && at < f) v += w[c * taps + k] * x[(c * f + at) * plane + p];
  }
  o[i] = v;
}

// planes of hi x wi to h x w, bilinear between the places' centres, the edge's beyond the outermost. One thread a value
// of o
extern "C" __global__ void u_resize(const float* x, float* o, int hi, int wi, int h, int w, u64 n) {
  ITEM(i, n);
  int xo = (int)(i % w), yo = (int)(i / w % h);
  const float* s = x + i / ((u64)h * w) * hi * wi;
  float fy = fmaxf((yo + 0.5f) * ((float)hi / h) - 0.5f, 0.0f), fx = fmaxf((xo + 0.5f) * ((float)wi / w) - 0.5f, 0.0f);
  int y0 = (int)fy < hi - 1 ? (int)fy : hi - 1, x0 = (int)fx < wi - 1 ? (int)fx : wi - 1;
  int y1 = y0 + 1 < hi ? y0 + 1 : y0, x1 = x0 + 1 < wi ? x0 + 1 : x0;
  float ay = fy - y0, ax = fx - x0;
  float top = s[(u64)y0 * wi + x0] * (1.0f - ax) + s[(u64)y0 * wi + x1] * ax;
  float low = s[(u64)y1 * wi + x0] * (1.0f - ax) + s[(u64)y1 * wi + x1] * ax;
  o[i] = top * (1.0f - ay) + low * ay;
}
