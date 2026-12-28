// The vocoders' convolutions and activations, and what LTX-2.5's sound VAE does around its convolutions. A signal is rows
// of channels, [time, channels]; a spectrogram a picture, [channels, time, bins]. One thread an item; arrays are F32.

typedef unsigned int u32;
typedef unsigned long long u64;

#define ITEM(i, n) u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;

// ---- vocoders ----

// the inputs of a 1D convolution as rows of a product, from output `first` on: o[t][c][k] = x[t down + k dil - pad][c],
// 0 past the ends. With stride > 1, a transposed convolution's: tap k of output t reads input (t + pad - k) / stride
// where that is whole. item = value
extern "C" __global__ void a_unfold(const float* x, float* o, u32 len, u32 ch, u32 taps, int pad, int dil, int stride,
                                    int down, u64 first, u64 n) {
  ITEM(i, n);
  int k = i % taps;
  u32 c = i / taps % ch;
  long long t = first + i / taps / ch, s;
  if (stride > 1) {
    long long u = t + pad - k;
    s = u >= 0 && u % stride == 0 ? u / stride : -1;
  } else {
    s = t * down + (long long)k * dil - pad;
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

// a plain periodic activation: x + sin^2(a x) / a with a channel's a. item = value
extern "C" __global__ void a_sine(float* x, const float* alpha, u32 ch, u64 n) {
  ITEM(i, n);
  float al = alpha[i % ch], sn = sinf(al * x[i]);
  x[i] += sn * sn / (al + 1e-9f);
}

// rows of scores, those of row `first` on, as the shares of a causal attention: a softmax of s f over the columns up to
// the row's own, 0 after it. s [rows, len]. thread = row
extern "C" __global__ void a_causal(float* s, float f, u32 len, u64 first, u64 rows) {
  ITEM(r, rows);
  float* v = s + r * len;
  u64 last = first + r;
  float top = -3.4e38f, sum = 0.0f;
  for (u64 j = 0; j <= last; j++) top = fmaxf(top, v[j] * f);
  for (u64 j = 0; j <= last; j++) sum += v[j] = expf(v[j] * f - top);
  for (u64 j = 0; j < len; j++) v[j] = j <= last ? v[j] / sum : 0.0f;
}

// o = (o or 0) + x * f. item = value
extern "C" __global__ void a_add(float* o, const float* x, float f, u32 fresh, u64 n) {
  ITEM(i, n);
  o[i] = (fresh ? 0.0f : o[i]) + x[i] * f;
}

// x[t][c] += b[c]. item = value
extern "C" __global__ void a_bias(float* x, const float* b, u32 ch, u64 n) {
  ITEM(i, n);
  x[i] += b[i % ch];
}

// ---- a second vocoder's input and output: sound to its spectrogram, and three times the rate ----

// a frame's samples, a row for each frame of each ear: o[f * 2 + ear][j] = x[(f + 1) hop - taps + j][ear], 0 before the
// start. x [samples, 2]. item = value
extern "C" __global__ void a_frames(const float* x, float* o, u32 taps, u32 hop, u64 n) {
  ITEM(i, n);
  u64 row = i / taps;
  long long s = (long long)(row / 2 + 1) * hop - taps + (long long)(i % taps);
  o[i] = s >= 0 ? x[s * 2 + row % 2] : 0.0f;
}

// the sizes of `bins` complex values a row, their real parts first. item = value
extern "C" __global__ void a_size(const float* x, float* o, u32 bins, u64 n) {
  ITEM(i, n);
  u64 at = i / bins * 2 * bins + i % bins;
  float re = x[at], im = x[at + bins];
  o[i] = sqrtf(re * re + im * im);
}

// x = ln(x), of at least 1e-5. item = value
extern "C" __global__ void a_log(float* x, u64 n) {
  ITEM(i, n);
  x[i] = logf(fmaxf(x[i], 1e-5f));
}

// o += x at three times its rate (43-tap filter f, edges held), then kept in -1 .. 1. x [len, 2]. item = value of o
extern "C" __global__ void a_triple(const float* x, const float* f, float* o, u32 len, u64 n) {
  ITEM(i, n);
  long long m = (long long)(i / 2) + 42, last = (long long)len - 1;
  float acc = 0.0f;
  for (int k = m % 3; k < 43; k += 3) {
    long long s = (m - k) / 3 - 7;
    s = s < 0 ? 0 : s > last ? last : s;
    acc += f[k] * x[s * 2 + i % 2];
  }
  o[i] = fminf(fmaxf(o[i] + acc, -1.0f), 1.0f);
}

// ---- the sound VAE: pictures of [channels, time, bins] ----

// a place's channels over their root mean square, then SiLU. item = place
extern "C" __global__ void s_norm(const float* x, float* o, u32 ch, u64 n) {
  ITEM(i, n);
  float sq = 0.0f;
  for (u32 c = 0; c < ch; c++) sq += x[c * n + i] * x[c * n + i];
  float r = 1.0f / sqrtf(sq / ch + 1e-6f);
  for (u32 c = 0; c < ch; c++) {
    float v = x[c * n + i] * r;
    o[c * n + i] = v / (1.0f + expf(-v));
  }
}

// one row of zeros before each channel's. x [ch, h, w], o [ch, h + 1, w]. item = value of o
extern "C" __global__ void s_before(const float* x, float* o, u32 h, u32 w, u64 n) {
  ITEM(i, n);
  u64 y = i / w % (h + 1), c = i / w / (h + 1);
  o[i] = y ? x[(c * h + y - 1) * w + i % w] : 0.0f;
}

// each channel's first h rows of its h + 1, plus `add` where given. o [ch, h, w]. item = value of o
extern "C" __global__ void s_first(const float* x, const float* add, float* o, u32 h, u32 w, u64 n) {
  ITEM(i, n);
  u64 y = i / w % h, c = i / w / h;
  o[i] = x[(c * (h + 1) + y) * w + i % w] + (add ? add[i] : 0.0f);
}

// twice the rows and twice the bins, each value repeated. o [ch, 2h, 2w]. item = value of o
extern "C" __global__ void s_double(const float* x, float* o, u32 h, u32 w, u64 n) {
  ITEM(i, n);
  u64 col = i % (2 * w), y = i / (2 * w) % (2 * h), c = i / (2 * w) / (2 * h);
  o[i] = x[(c * h + y / 2) * w + col / 2];
}

// every other row from the first and every other bin from the second of x [ch, h, w]. o [ch, (h + 1) / 2, w / 2].
// item = value of o
extern "C" __global__ void s_halve(const float* x, float* o, u32 h, u32 w, u64 n) {
  ITEM(i, n);
  u64 bins = w / 2, rows = (h + 1) / 2, y = i / bins % rows, c = i / bins / rows;
  o[i] = x[(c * h + 2 * y) * w + 2 * (i % bins) + 1];
}

// a spectrogram as a signal: o[t][ear * bins + b] = x[ear][t][b]. item = value
extern "C" __global__ void s_signal(const float* x, float* o, u32 len, u32 bins, u64 n) {
  ITEM(i, n);
  u32 c = i % (2 * bins);
  o[i] = x[((u64)(c / bins) * len + i / (2 * bins)) * bins + c % bins];
}
