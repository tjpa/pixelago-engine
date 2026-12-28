// MiniMax-H3's video model: its latents to rows and back, its video VAE's tokens and frames, and its audio VAE's
// convolutions and activations. One thread an item; arrays are F32.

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

// ---- the audio VAE: signals are rows of channels, [time, channels] ----

// the inputs of a 1D convolution as rows of a product: o[t][c][k] = x[t + (k - pad) dil][c], 0 past the ends. With
// stride > 1, a transposed convolution's: tap k of output t reads input (t + pad - k) / stride where that is whole.
// item = value
extern "C" __global__ void a_unfold(const float* x, float* o, u32 len, u32 ch, u32 taps, int pad, int dil, int stride,
                                    u64 n) {
  ITEM(i, n);
  int k = i % taps;
  u32 c = i / taps % ch;
  long long t = i / taps / ch, s;
  if (stride > 1) {
    long long u = t + pad - k;
    s = u >= 0 && u % stride == 0 ? u / stride : -1;
  } else {
    s = t + (long long)(k - pad) * dil;
  }
  o[i] = s >= 0 && s < (long long)len ? x[s * ch + c] : 0.0f;
}

// the anti-aliased periodic activation: the signal at twice the rate (12-tap filter fu, edges held), y + sin^2(a y) / b
// with a channel's a = e^alpha, b = e^beta, back to the rate (12-tap filter fd, edges held). item = value
extern "C" __global__ void a_snake(const float* x, const float* alpha, const float* beta, const float* fu, const float* fd,
                                   float* o, u32 len, u32 ch, u64 n) {
  ITEM(i, n);
  u32 c = i % ch;
  long long t = i / ch, last = (long long)len - 1;
  float al = expf(alpha[c]), rb = 1.0f / (expf(beta[c]) + 1e-9f), acc = 0.0f;
  for (int j = 0; j < 12; j++) {
    long long u = 2 * t + j - 5;
    u = u < 0 ? 0 : u > 2 * last + 1 ? 2 * last + 1 : u;
    // a sample at the double rate: the taps of its parity over six inputs
    float y = 0.0f;
    for (int k = (int)(u & 1) ^ 1; k < 12; k += 2) {
      long long s = (u + 5 - k) / 2;
      s = s < 0 ? 0 : s > last ? last : s;
      y += fu[k] * x[s * ch + c];
    }
    y *= 2.0f;
    float sn = sinf(al * y);
    acc += fd[j] * (y + rb * (sn * sn));
  }
  o[i] = acc;
}

// o = (o or 0) + x * f. item = value
extern "C" __global__ void a_add(float* o, const float* x, float f, u32 fresh, u64 n) {
  ITEM(i, n);
  o[i] = (fresh ? 0.0f : o[i]) + x[i] * f;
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

// ---- a LoRA beside an int8 product ----

// o = x as bf16 (int8 values fit it exactly)
extern "C" __global__ void l_wide(const signed char* x, unsigned short* o, u64 n) {
  ITEM(i, n);
  float v = (float)x[i];
  u32 b;
  memcpy(&b, &v, 4);
  o[i] = (unsigned short)(b >> 16);
}

// an int8 product's sums plus the LoRA's, which is in their units
extern "C" __global__ void l_add_i32(int* c, const float* x, u64 n) {
  ITEM(i, n);
  c[i] += (int)lrintf(x[i]);
}

// an F32 product plus the LoRA's
extern "C" __global__ void l_add_f32(float* c, const float* x, u64 n) {
  ITEM(i, n);
  c[i] += x[i];
}
