// LTX-2.5's video VAE. Its decoder is a transformer over a grid of rows (frame, line, column) whose attention reaches a
// window of the grid, and which runs a few frames at a time (src/models/ltx/video_vae.rs).
//   vd_norm    a residual added (or the rows made), then RMSNorm with a weight and an offset, for the next product
//   vd_qkv     queries, keys and values of a product's rows: bias, RMSNorm a head, RoPE in time, height and width
//   vd_attn    attention of each row over its window
//   vd_gate    silu(gate) * up
//   vd_spread  a product's rows spread over a finer grid
//   vd_pixels  a product's rows as a frame's RGB bytes, or as F32
// The rows are kept in FP16 (they stay under 2, and FP16 has three bits more than BF16 there); products take BF16 and
// give F32. Queries, keys and values are FP16, [head][frame % ring][line][column][64].
#include "half.h"

typedef long long i64;
#define HD 64

__device__ __forceinline__ unsigned pack(float a, float b) {
  __half2 x = __floats2half2_rn(a, b);
  return *(unsigned*)&x;
}

__device__ __forceinline__ float warp_sum(float s) {
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}

// A row a warp. x [n, d]: x += y + yb first when y is given (`fresh`: x = y + yb), written back. Then, when o is given,
// o = x / rms(x) * mul + add (add null: none), BF16 or (f32) F32. y's row for row r is r, or with `fine` (y is a coarser
// grid's product, [lines / 2][columns / 2][4][d], and yb [4][d]) the cell of its
// place, line r / w0 and column r % w0.
struct NormArgs {
  __half* x;
  const float *y, *yb, *mul, *add;
  void* o;
  i64 n;
  int d, fresh, f32, fine, w0;
  float eps;
};
template <int d>
__device__ __forceinline__ void norm_rows(const NormArgs& p) {
  const int lane = threadIdx.x & 31;
  const i64 r = (i64)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= p.n) return;
  __half* xr = p.x + r * d;
  const float *yr = p.y, *yb = p.yb;
  if (yr) {
    if (p.fine) {
      const i64 l = r / p.w0, c = r % p.w0;
      const i64 part = ((l & 1) * 2 + (c & 1)) * d;
      yr += ((l >> 1) * (p.w0 >> 1) + (c >> 1)) * 4 * d + part;
      if (yb) yb += part;
    } else {
      yr += r * d;
    }
  }
  float v[d / 32];
  float ss = 0.f;
  int k = 0;
  for (int c = 2 * lane; c < d; c += 64, k += 2) {
    float a = 0.f, b = 0.f;
    if (!p.fresh) {
      __half2 h = *(const __half2*)(xr + c);
      a = __half2float(h.x);
      b = __half2float(h.y);
    }
    if (yr) {
      a += yr[c];
      b += yr[c + 1];
      if (yb) { a += yb[c]; b += yb[c + 1]; }
      *(__half2*)(xr + c) = __floats2half2_rn(a, b);
    }
    v[k] = a;
    v[k + 1] = b;
    ss += a * a + b * b;
  }
  if (!p.o) return;
  const float inv = 1.f / sqrtf(warp_sum(ss) / (float)d + p.eps);
  k = 0;
  for (int c = 2 * lane; c < d; c += 64, k += 2) {
    float a = v[k] * inv * p.mul[c], b = v[k + 1] * inv * p.mul[c + 1];
    if (p.add) { a += p.add[c]; b += p.add[c + 1]; }
    if (p.f32) {
      ((float2*)p.o)[(r * d + c) >> 1] = make_float2(a, b);
    } else {
      __nv_bfloat16* o = (__nv_bfloat16*)p.o + r * d + c;
      o[0] = __float2bfloat16_rn(a);
      o[1] = __float2bfloat16_rn(b);
    }
  }
}
extern "C" __global__ void __launch_bounds__(256) vd_norm(NormArgs p) {
  if (p.d == 256) norm_rows<256>(p);
  else if (p.d == 512) norm_rows<512>(p);
  else if (p.d == 1024) norm_rows<1024>(p);
  else if (p.d == 2048) norm_rows<2048>(p);
}

// What a stage's attention works on: a grid of `t` frames of `h` lines of `w` columns, its window, and where a frame's
// queries, keys and values lie.
struct Grid {
  __half *q, *k, *v;
  int t, h, w, heads, ring;
  int kt, kh, kw;
  int from;                          // the first frame's place in the video
};

// c [n, 3 d] for the rows from r0 on: a warp a row and head, a lane a pair of values. Each axis turns its share of the
// pairs (8 of time, 12 of height, 12 of width) by the place times 10000^(-pair / pairs).
extern "C" __global__ void __launch_bounds__(256) vd_qkv(const float* c, const float* bias, const float* qw,
    const float* kw, const float* freq, Grid g, i64 r0, i64 n, float qscale, float eps) {
  const int lane = threadIdx.x & 31, d = g.heads * HD;
  const i64 i = (i64)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (i >= n * g.heads) return;
  const i64 r = i / g.heads, at = r0 + r;
  const int hd = (int)(i % g.heads), col = hd * HD + 2 * lane;
  const float* cr = c + r * 3 * d + col;
  float2 q = *(const float2*)cr, k = *(const float2*)(cr + d), v = *(const float2*)(cr + 2 * d);
  q.x += bias[col]; q.y += bias[col + 1];
  k.x += bias[d + col]; k.y += bias[d + col + 1];
  v.x += bias[2 * d + col]; v.y += bias[2 * d + col + 1];
  const float qi = qscale / sqrtf(warp_sum(q.x * q.x + q.y * q.y) / (float)HD + eps);
  const float ki = 1.f / sqrtf(warp_sum(k.x * k.x + k.y * k.y) / (float)HD + eps);
  const int f = (int)(at / ((i64)g.h * g.w)), y = (int)(at / g.w % g.h), x = (int)(at % g.w);
  const float a = (float)(lane < 8 ? g.from + f : lane < 20 ? y : x) * freq[lane];
  const float s = sinf(a), co = cosf(a);
  q.x *= qi * qw[2 * lane]; q.y *= qi * qw[2 * lane + 1];
  k.x *= ki * kw[2 * lane]; k.y *= ki * kw[2 * lane + 1];
  const i64 to = ((((i64)hd * g.ring + f % g.ring) * g.h + y) * g.w + x) * HD + 2 * lane;
  *(__half2*)(g.q + to) = __floats2half2_rn(q.x * co - q.y * s, q.x * s + q.y * co);
  *(__half2*)(g.k + to) = __floats2half2_rn(k.x * co - k.y * s, k.x * s + k.y * co);
  *(__half2*)(g.v + to) = __floats2half2_rn(v.x, v.y);
}

__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Where the window of place i of n starts: centred, moved inwards at the ends.
__device__ __forceinline__ int window(int i, int n, int k) { return max(0, min(min(i, n - 1) - k / 2, n - k)); }

// Attention of the rows of frames f0 .. f0 + nf over their windows: o [nf * h * w, heads * 64], BF16. The scores are
// base-2 exponents (the queries carry the scale). A block takes one head's queries of 2 x 2 warps side by side in height
// and width, of two pairs of frames; a warp takes 2 frames x 2 lines x 4 columns of queries, whose windows together are
// 16 columns wide at most (kw <= 11), one fragment of the products. Keys and values come through shared memory LINES
// lines of a frame at a time. S = Q K^T and O += P V run on tensor cores (FP16 in, F32 sums); the softmax runs as the
// keys come, in F32 (a running maximum and sum a row).
#define LINES 4
#define SPAN 20                       // columns of keys a block holds: a warp's 16, from up to 4 on
#define KST (HD + 8)                  // strides that put a fragment's loads in banks of their own
#define VST (LINES * SPAN + 8)
#define NEG_INF __int_as_float(0xff800000)
extern "C" __global__ void __launch_bounds__(256) vd_attn(Grid g, __nv_bfloat16* o, int f0, int nf) {
  __shared__ __align__(16) __half Ks[LINES * SPAN * KST];    // [line][column][d]
  __shared__ __align__(16) __half Vt[HD * VST];              // [d][line][column]
  const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
  const int hd = blockIdx.z % g.heads;
  const int bf = f0 + (int)(blockIdx.z / g.heads) * 4, by = blockIdx.y * 4, bx = blockIdx.x * 8;
  // this warp's first query, and this thread's two (the same line and column, in either frame)
  const int wf = bf + (wp >> 2) * 2, wy = by + ((wp >> 1) & 1) * 2, wx = bx + (wp & 1) * 4;
  const int qy = wy + (gr >> 2), qx = wx + (gr & 3);
  const int fe = f0 + nf;
  const bool in = qy < g.h && qx < g.w, in0 = in && wf < fe, in1 = in && wf + 1 < fe;
  const i64 frame = (i64)g.h * g.w * HD, head = (i64)hd * g.ring * frame, at = ((i64)qy * g.w + qx) * HD;

  unsigned qa[HD / 16][4];
  {
    const __half *q0 = g.q + head + (wf % g.ring) * frame + at, *q1 = g.q + head + ((wf + 1) % g.ring) * frame + at;
    for (int kk = 0; kk < HD / 16; kk++) {
      const int c = kk * 16 + 2 * t;
      qa[kk][0] = in0 ? *(const unsigned*)(q0 + c) : 0u;
      qa[kk][1] = in1 ? *(const unsigned*)(q1 + c) : 0u;
      qa[kk][2] = in0 ? *(const unsigned*)(q0 + c + 8) : 0u;
      qa[kk][3] = in1 ? *(const unsigned*)(q1 + c + 8) : 0u;
    }
  }
  float acc[HD / 8][4];
  for (int i = 0; i < HD / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  // (a finite floor: a step whose keys are all outside a row's window leaves the row as it is)
  float m0 = -1e6f, m1 = -1e6f, l0 = 0.f, l1 = 0.f;

  // the block's keys, the warp's, and which this thread's rows see
  const int kf0 = window(bf, g.t, g.kt), kf1 = window(min(bf + 3, fe - 1), g.t, g.kt) + g.kt;
  const int ky0 = window(by, g.h, g.kh), ky1 = window(by + 3, g.h, g.kh) + g.kh;
  const int kx0 = window(bx, g.w, g.kw);
  const int tf0 = window(wf, g.t, g.kt), tf1 = window(min(wf + 1, fe - 1), g.t, g.kt), ty = window(qy, g.h, g.kh);
  const int wy0 = window(wy, g.h, g.kh), wy1 = window(wy + 1, g.h, g.kh) + g.kh;
  const int off = (window(wx, g.w, g.kw) - kx0) & ~1;        // (even: a fragment holds two keys side by side)
  const int tx = window(qx, g.w, g.kw) - kx0 - off;
  unsigned see = 0;                                          // bit 2 b + j: key column 8 b + 2 t + j
  for (int b = 0; b < 4; b++) {
    const int c = (b >> 1) * 8 + 2 * t + (b & 1);
    if (c >= tx && c < tx + g.kw) see |= 1u << b;
  }
  const bool alive = wf < fe && wy < g.h && wx < g.w;

  for (int kf = kf0; kf < kf1; kf++) {
    const i64 from = head + (kf % g.ring) * frame;
    const bool f_in0 = kf >= tf0 && kf < tf0 + g.kt, f_in1 = kf >= tf1 && kf < tf1 + g.kt;
    const bool f_warp = alive && kf >= tf0 && kf < tf1 + g.kt;
    for (int y0 = ky0; y0 < ky1; y0 += LINES) {
      __syncthreads();
      for (int i = tid; i < LINES * SPAN * HD / 4; i += 256) {
        const int cell = i / (HD / 4), c = (i % (HD / 4)) * 4, ln = cell / SPAN, x = kx0 + cell % SPAN;
        ushort4 kv = make_ushort4(0, 0, 0, 0), vv = kv;
        if (y0 + ln < ky1 && x < g.w) {
          const i64 a = from + ((i64)(y0 + ln) * g.w + x) * HD + c;
          kv = *(const ushort4*)(g.k + a);
          vv = *(const ushort4*)(g.v + a);
        }
        *(ushort4*)&Ks[cell * KST + c] = kv;
        Vt[(c + 0) * VST + cell].x = vv.x;
        Vt[(c + 1) * VST + cell].x = vv.y;
        Vt[(c + 2) * VST + cell].x = vv.z;
        Vt[(c + 3) * VST + cell].x = vv.w;
      }
      __syncthreads();
      if (!f_warp) continue;
      const int ln0 = max(0, wy0 - y0), ln1 = min(LINES, wy1 - y0);
      if (ln0 >= ln1) continue;

      float s[LINES * 2][4];
      float x0 = NEG_INF, x1 = NEG_INF;
      for (int ln = ln0; ln < ln1; ln++) {
        const bool y_in = y0 + ln >= ty && y0 + ln < ty + g.kh;
        for (int b = 0; b < 2; b++) {
          float* sb = s[ln * 2 + b];
          sb[0] = sb[1] = sb[2] = sb[3] = 0.f;
          const __half* kr = Ks + (ln * SPAN + off + b * 8 + gr) * KST + 2 * t;
          for (int kk = 0; kk < HD / 16; kk++)
            mma(sb, qa[kk], *(const unsigned*)(kr + kk * 16), *(const unsigned*)(kr + kk * 16 + 8));
          // (gr is the key here, and t the pair of keys of the score)
          const bool a = y_in && ((see >> (2 * b)) & 1u), c = y_in && ((see >> (2 * b + 1)) & 1u);
          if (!(a && f_in0)) sb[0] = NEG_INF;
          if (!(c && f_in0)) sb[1] = NEG_INF;
          if (!(a && f_in1)) sb[2] = NEG_INF;
          if (!(c && f_in1)) sb[3] = NEG_INF;
          x0 = fmaxf(x0, fmaxf(sb[0], sb[1]));
          x1 = fmaxf(x1, fmaxf(sb[2], sb[3]));
        }
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      if (x0 > m0 || x1 > m1) {
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1), a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
        m0 = n0; m1 = n1;
        l0 *= a0; l1 *= a1;
        for (int i = 0; i < HD / 8; i++) { acc[i][0] *= a0; acc[i][1] *= a0; acc[i][2] *= a1; acc[i][3] *= a1; }
      }
      for (int ln = ln0; ln < ln1; ln++) {
        unsigned pa[4];
        for (int b = 0; b < 2; b++) {
          const float* sb = s[ln * 2 + b];
          const float p0 = exp2f(sb[0] - m0), p1 = exp2f(sb[1] - m0), p2 = exp2f(sb[2] - m1), p3 = exp2f(sb[3] - m1);
          l0 += p0 + p1;
          l1 += p2 + p3;
          pa[2 * b] = pack(p0, p1);
          pa[2 * b + 1] = pack(p2, p3);
        }
        for (int nb = 0; nb < HD / 8; nb++) {
          const __half* vr = Vt + (nb * 8 + gr) * VST + ln * SPAN + off + 2 * t;
          mma(acc[nb], pa, *(const unsigned*)vr, *(const unsigned*)(vr + 8));
        }
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float i0 = 1.f / l0, i1 = 1.f / l1;
  const int d = g.heads * HD;
  __nv_bfloat16* o0 = o + (((i64)(wf - f0) * g.h + qy) * g.w + qx) * d + hd * HD + 2 * t;
  __nv_bfloat16* o1 = o0 + (i64)g.h * g.w * d;
  for (int nb = 0; nb < HD / 8; nb++) {
    if (in0) {
      o0[nb * 8] = __float2bfloat16_rn(acc[nb][0] * i0);
      o0[nb * 8 + 1] = __float2bfloat16_rn(acc[nb][1] * i0);
    }
    if (in1) {
      o1[nb * 8] = __float2bfloat16_rn(acc[nb][2] * i1);
      o1[nb * 8 + 1] = __float2bfloat16_rn(acc[nb][3] * i1);
    }
  }
}

// o = silu(a) * b, n values
extern "C" __global__ void vd_gate(const float* a, const float* b, __nv_bfloat16* o, i64 n) {
  for (i64 i = (i64)blockIdx.x * 256 + threadIdx.x; i < n; i += (i64)gridDim.x * 256)
    o[i] = __float2bfloat16_rn(a[i] / (1.f + expf(-a[i])) * b[i]);
}

// y [n, c * p] (p = st sh sw) + bias: the rows from r0 on of a grid of h lines of w columns, each spread over st frames,
// sh lines and sw columns of rows of c, less the first `drop` frames: x [.., h sh, w sw, c]
extern "C" __global__ void vd_spread(const float* y, const float* bias, __half* x, int c, int st, int sh, int sw, int h,
    int w, int drop, i64 r0, i64 n) {
  const int p = st * sh * sw;
  const i64 all = n * p * c;
  for (i64 i = (i64)blockIdx.x * 256 + threadIdx.x; i < all; i += (i64)gridDim.x * 256) {
    const int k = (int)(i % c), s = (int)(i / c % p);
    const i64 r = i / c / p, at = r0 + r;
    const i64 f = at / ((i64)h * w) * st + s / (sh * sw) - drop;
    if (f < 0) continue;
    const i64 yy = at / w % h * sh + s / sw % sh, xx = at % w * sw + s % sw;
    x[((f * h * sh + yy) * w * sw + xx) * c + k] = __float2half_rn(y[r * p * c + k * p + s] + bias[k * p + s]);
  }
}

// y [h w, 48] + bias (each row a cell of 4 x 4 pixels: [channel][across][down]) as [4 h][4 w][3], from line y0 and
// column x0 of the pixels on, oh lines of ow; bytes for 0 .. 1, or F32 as they are
extern "C" __global__ void vd_pixels(const float* y, const float* bias, unsigned char* o, float* of, int w, int y0,
    int x0, int oh, int ow) {
  const i64 n = (i64)oh * ow * 3;
  for (i64 i = (i64)blockIdx.x * 256 + threadIdx.x; i < n; i += (i64)gridDim.x * 256) {
    const int c = (int)(i % 3), px = (int)(i / 3 % ow) + x0, py = (int)(i / 3 / ow) + y0;
    const int k = c * 16 + (px & 3) * 4 + (py & 3);
    const float v = y[((i64)(py >> 2) * w + (px >> 2)) * 48 + k] + bias[k];
    if (of) of[i] = v;
    else o[i] = (unsigned char)(fminf(fmaxf(v * 0.5f + 0.5f, 0.f), 1.f) * 255.f + 0.5f);
  }
}

// n values of FP16 as BF16
extern "C" __global__ void vd_bf16(const __half* x, __nv_bfloat16* o, i64 n) {
  for (i64 i = (i64)blockIdx.x * 256 + threadIdx.x; i < n; i += (i64)gridDim.x * 256)
    o[i] = __float2bfloat16_rn(__half2float(x[i]));
}

// ---- the encoder, on one picture: channels first, F32 ----

// o = silu(x / rms over the channels), x [c, n]: a thread a place
extern "C" __global__ void ve_norm(const float* x, float* o, int c, i64 n, float eps) {
  const i64 p = (i64)blockIdx.x * 256 + threadIdx.x;
  if (p >= n) return;
  float ss = 0.f;
  for (int i = 0; i < c; i++) ss += x[i * n + p] * x[i * n + p];
  const float inv = 1.f / sqrtf(ss / (float)c + eps);
  for (int i = 0; i < c; i++) {
    const float v = x[i * n + p] * inv;
    o[i * n + p] = v / (1.f + expf(-v));
  }
}

// A halving: `st` frames (1, or 2: y and y1, x and x1) and s x s places of a channel become channels of one place, of the
// convolution's y [oc / (st s s), h, w], plus x [c, h, w] made so too and averaged down to oc channels in runs.
// o [oc, h / s, w / s]
extern "C" __global__ void ve_halve(const float* y, const float* y1, const float* x, const float* x1, float* o, int c,
                                    int oc, int h, int w, int st, int s) {
  const int ho = h / s, wo = w / s, p = st * s * s, run = c * p / oc;
  const i64 i = (i64)blockIdx.x * 256 + threadIdx.x, hw = (i64)h * w;
  if (i >= (i64)oc * ho * wo) return;
  const int k = (int)(i / ((i64)ho * wo)), yy = (int)(i / wo % ho) * s, xx = (int)(i % wo) * s;
  float sum = 0.f;
  for (int j = k * run; j < (k + 1) * run; j++)
    sum += (j / (s * s) % st ? x1 : x)[(j / p) * hw + (i64)(yy + j / s % s) * w + xx + j % s];
  o[i] = (k / (s * s) % st ? y1 : y)[(k / p) * hw + (i64)(yy + k / s % s) * w + xx + k % s] + sum / (float)run;
}

// the inputs of a convolution of three frames x0, x1, x2 [channels, h, w] (each 3 x 3 places, padded by one with zeros) to
// one: col[(t * channels + c) * 9 + k][j] (rows `ld` apart) is what tap k (line, column) of output place p0 + j reads of
// channel c of frame t. One grid row a tap of 32 channels of a frame, one thread a place
extern "C" __global__ void ve_columns(const float* x0, const float* x1, const float* x2, __half* col, int channels, int h,
                                      int w, i64 p0, int pc, int ld) {
  const int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= pc) return;
  const int sets = (channels + 31) / 32, k = blockIdx.y % 9, set = blockIdx.y / 9 % sets, t = blockIdx.y / 9 / sets;
  const int c0 = set * 32, c1 = c0 + 32 < channels ? c0 + 32 : channels, p = (int)(p0 + j);
  const int xx = p % w + k % 3 - 1, y = p / w + k / 3 - 1;
  const bool in = y >= 0 && y < h && xx >= 0 && xx < w;
  const float* x = (t == 0 ? x0 : t == 1 ? x1 : x2) + (i64)y * w + xx;
  const i64 hw = (i64)h * w;
  for (int c = c0; c < c1; c++)
    col[(((i64)t * channels + c) * 9 + k) * ld + j] = __float2half_rn(in ? x[c * hw] : 0.f);
}

// ---- the latent upscaler: grids of [channels, frames, lines, columns], F32 ----

// the inputs of a convolution of 3 x 3 x 3, or of 3 x 3 in each frame (taps 27 or 9), padded by one with zeros:
// col[c * taps + k][j] (rows `ld` apart) is what tap k (frame, line, column) of output place p0 + j reads of channel c, as BF16, F16 or
// F32 (kind 0, 1, 2). One grid row a tap of 32 channels, one thread a place
extern "C" __global__ void lu_columns(const float* x, void* col, int channels, int taps, int f, int h, int w, i64 p0,
                                      int pc, int ld, int kind) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= pc) return;
  int k = blockIdx.y % taps, c0 = blockIdx.y / taps * 32, c1 = c0 + 32 < channels ? c0 + 32 : channels;
  int dt = taps == 27 ? k / 9 - 1 : 0, dy = k / 3 % 3 - 1, dx = k % 3 - 1;
  unsigned p = (unsigned)(p0 + j), line = p / (unsigned)w;
  int xx = (int)(p % (unsigned)w) + dx, y = (int)(line % (unsigned)h) + dy, t = (int)(line / (unsigned)h) + dt;
  bool in = t >= 0 && t < f && y >= 0 && y < h && xx >= 0 && xx < w;
  i64 size = (i64)f * h * w, from = ((i64)t * h + y) * w + xx;
  for (int c = c0; c < c1; c++) {
    float v = in ? x[c * size + from] : 0.0f;
    i64 to = (i64)(c * taps + k) * ld + j;
    if (kind == 0) ((__nv_bfloat16*)col)[to] = __float2bfloat16_rn(v);
    else if (kind == 1) ((__half*)col)[to] = __float2half_rn(v);
    else ((float*)col)[to] = v;
  }
}

// four channels of a place as the 2 x 2 places it becomes: o[c][t][y][x] = x[4 c + 2 (y % 2) + x % 2][t][y / 2][x / 2].
// x [4 c, f, h, w]. One thread a value of o
extern "C" __global__ void lu_shuffle(const float* x, float* o, int f, int h, int w, i64 n) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int xx = i % (2 * w), y = i / (2 * w) % (2 * h);
  i64 plane = i / (2 * w) / (2 * h), t = plane % f, c = plane / f;
  o[i] = x[(((4 * c + y % 2 * 2 + xx % 2) * f + t) * h + y / 2) * w + xx / 2];
}

// o = silu(x + y). One thread a value
extern "C" __global__ void lu_join(const float* x, const float* y, float* o, i64 n) {
  i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i] + y[i];
  o[i] = v / (1.0f + expf(-v));
}
