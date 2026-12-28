// Faster fused attention, head dimension 128, FlashAttention-2 style like attn_kernel.cu:
//   prep_kv16: K -> FP16 [kvhead][npad][128], V -> FP16 transposed [kvhead][128][npad], once per call
//   attn_h0 (mode 0): S = Q K^T in FP16 (FP32 accumulation), O += P V in FP16 (FP32 accumulation)
//   attn_i8 (mode 3): S = Q K^T in int8 (mma m16n8k32, int32 accumulation) from rotated, pre-quantized Q and K
//     (kmean8, prep_k8r, prep_q8r); P V as mode 0
//   attn_i8v (mode 4) and attn_i8v3: both products in int8 (prep_v8t); attn_i8v3 runs, attn_i8v is its test reference
// Tiles stream into shared memory with cp.async, double-buffered (dynamic shared memory).
#include "half.h"

#define HD 128
#define BM 128
#ifndef BN
#define BN 64
#endif
#define KST (HD + 8)            // halves, K tile row stride (FP16)
#define K8ST (HD + 16)          // bytes, K tile row stride (int8)
#define VST (BN + 8)            // halves, V^T tile row stride
#define VST8 (BN + 16)          // bytes, int8 V^T tile row stride (mode 4)
#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ unsigned pack(float a, float b) {
  __half2 x = __floats2half2_rn(a, b);
  return *(unsigned*)&x;
}
__device__ __forceinline__ void mma16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8(int* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8u(int* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;"); }
__device__ __forceinline__ int q8(float x) { return max(-127, min(127, __float2int_rn(x))); }
__device__ __forceinline__ unsigned pack8(int a, int b, int c, int d) {
  return (unsigned)(a & 255) | ((unsigned)(b & 255) << 8) | ((unsigned)(c & 255) << 16) | ((unsigned)(d & 255) << 24);
}

// K and V of one kv head, a 64-key tile per block: K as FP16 rows, V transposed (rows past n are zero)
extern "C" __global__ void __launch_bounds__(256) prep_kv16(const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k16, __half* __restrict__ vt16, int n, int npad) {
  __shared__ float vs[BN][HD + 1];
  const int h = blockIdx.y, k0 = blockIdx.x * BN, tid = threadIdx.x;
  const float* kh = k + (long long)h * n * HD;
  const float* vh = v + (long long)h * n * HD;
  __half* kd = k16 + (long long)h * npad * HD;
  __half* vd = vt16 + (long long)h * HD * npad;
  for (int i = tid; i < BN * HD; i += 256) {
    int r = i / HD, c = i % HD;
    bool ok = k0 + r < n;
    kd[(long long)(k0 + r) * HD + c] = __float2half_rn(ok ? kh[(long long)(k0 + r) * HD + c] : 0.f);
    vs[r][c] = ok ? vh[(long long)(k0 + r) * HD + c] : 0.f;
  }
  __syncthreads();
  for (int i = tid; i < BN * HD; i += 256) {
    int c = i / BN, r = i % BN;
    vd[(long long)c * npad + k0 + r] = __float2half_rn(vs[r][c]);
  }
}

// ---- int8 Q K^T with a Hadamard rotation (mode 3) ----
// q.k is unchanged when both are multiplied by the same orthogonal matrix; the normalized 128-point Hadamard matrix
// spreads a vector's outlying channels over all 128, so per-row (Q) and per-tile (K) int8 scales lose less. A warp
// rotates one row: lane l holds elements 4l..4l+3; butterflies of span 1 and 2 stay in the lane, spans 4..64 cross
// lanes by shuffles.
__device__ __forceinline__ void rot128(float* x, int lane) {
  float a = x[0], b = x[1], c = x[2], d = x[3];
  float s0 = a + b, s1 = a - b, s2 = c + d, s3 = c - d;
  x[0] = s0 + s2; x[1] = s1 + s3; x[2] = s0 - s2; x[3] = s1 - s3;
  for (int m = 1; m < 32; m <<= 1) {
    bool hi = lane & m;
    for (int i = 0; i < 4; i++) {
      float o = __shfl_xor_sync(0xffffffffu, x[i], m);
      x[i] = hi ? o - x[i] : x[i] + o;
    }
  }
  const float inv = 0.08838834764831845f;   // 1 / sqrt(128)
  for (int i = 0; i < 4; i++) x[i] *= inv;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Q rotated and quantized to int8, one scale a row: q8 [head][n][128], qscale [head][n]; a warp a row
extern "C" __global__ void __launch_bounds__(256) prep_q8r(const float* __restrict__ q, signed char* __restrict__ qo,
    float* __restrict__ qscale, int n) {
  const int h = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= n) return;
  const float* src = q + ((long long)h * n + r) * HD;
  float4 v = *(const float4*)(src + 4 * lane);
  float x[4] = {v.x, v.y, v.z, v.w};
  rot128(x, lane);
  float am = warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
  float sc = fmaxf(am, 1e-30f) / 127.f, inv = 1.f / sc;
  *(unsigned*)(qo + ((long long)h * n + r) * HD + 4 * lane) = pack8(q8(x[0] * inv), q8(x[1] * inv), q8(x[2] * inv), q8(x[3] * inv));
  if (lane == 0) qscale[(long long)h * n + r] = sc;
}

// per kv head, the mean of K over its n keys: a block a head, 8 warps sharing the rows, a lane four columns
extern "C" __global__ void __launch_bounds__(256) kmean8(const float* __restrict__ k, float* __restrict__ mean, int n) {
  __shared__ float4 part[8][32];
  const int h = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* kh = k + (long long)h * n * HD;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int r = w; r < n; r += 8) { float4 v = *(const float4*)(kh + (long long)r * HD + 4 * lane); s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
  part[w][lane] = s;
  __syncthreads();
  if (w == 0) {
    float4 t = part[0][lane];
    for (int i = 1; i < 8; i++) { t.x += part[i][lane].x; t.y += part[i][lane].y; t.z += part[i][lane].z; t.w += part[i][lane].w; }
    *(float4*)(mean + h * HD + 4 * lane) = make_float4(t.x / n, t.y / n, t.z / n, t.w / n);
  }
}

// K smoothed (its head's mean subtracted), rotated, quantized to int8 with one scale a 64-key tile
extern "C" __global__ void __launch_bounds__(256) prep_k8r(const float* __restrict__ k, const float* __restrict__ mean,
    signed char* __restrict__ k8, float* __restrict__ kscale, int n, int npad) {
  __shared__ float4 rows[BN][32];
  __shared__ float red[8];
  const int h = blockIdx.y, k0 = blockIdx.x * BN, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* kh = k + (long long)h * n * HD;
  float4 mu = *(const float4*)(mean + h * HD + 4 * lane);
  for (int r = w; r < BN; r += 8) {
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (k0 + r < n) {
      float4 v = *(const float4*)(kh + (long long)(k0 + r) * HD + 4 * lane);
      x[0] = v.x - mu.x; x[1] = v.y - mu.y; x[2] = v.z - mu.z; x[3] = v.w - mu.w;
      rot128(x, lane);
    }
    rows[r][lane] = make_float4(x[0], x[1], x[2], x[3]);
  }
  __syncthreads();
  signed char* kd = k8 + ((long long)h * npad + k0) * HD;
  for (int r = w; r < BN; r += 8) {   // one scale a key
    float4 x = rows[r][lane];
    float am = warp_max(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    float sc = fmaxf(am, 1e-30f) / 127.f, inv = 1.f / sc;
    *(unsigned*)(kd + r * HD + 4 * lane) = pack8(q8(x.x * inv), q8(x.y * inv), q8(x.z * inv), q8(x.w * inv));
    if (lane == 0) kscale[(long long)h * npad + k0 + r] = sc;
  }
}

// mode 0: FP16 S; mode 3: int8 S from rotated, pre-quantized Q and K;
// mode 4: mode 3's S, and P V in int8 too: P as unsigned 8-bit (round(255 p / the row's largest in the tile), the tile's
// products scaled by that largest), V int8 with a scale a channel, stored
// transposed with each 32-key chunk's keys permuted (prep_v8t) so P's accumulator registers are the A fragment as they are. o as attn_kernel.cu's (row-major output, heads at columns oo + h * HD).
// 2^x by the hardware's approximation, as attn_i8v3's ex2 (so the two int8 kernels' tile scales agree to the bit)
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

template <int MODE>
__device__ __forceinline__ void attn_body(const float* __restrict__ q, const __half* __restrict__ k16,
    const signed char* __restrict__ k8, const float* __restrict__ kscale, const __half* __restrict__ vt16,
    float* __restrict__ o, int n, int npad, int ldo, int oo, float scale_log2, int gq, int nq,
    const signed char* __restrict__ q8g = nullptr, const float* __restrict__ qscale = nullptr,
    const signed char* __restrict__ v8t = nullptr, const float* __restrict__ vscale = nullptr) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int KBYTES = MODE >= 3 ? BN * K8ST : BN * KST * 2;
  constexpr int VBYTES = MODE == 4 ? HD * VST8 : HD * VST * 2;
  constexpr int STAGE = KBYTES + VBYTES + (MODE >= 3 ? BN * 4 : 0);   // modes 3, 4: the tile's key scales last
  const int h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kvh = h / gq;
  const float* qh = q + (long long)h * nq * HD;
  const int r0 = blockIdx.x * BM + w * 16 + g, r1 = r0 + 8;
  const int ntile = npad / BN;

  auto load = [&](int tile, int buf) {
    unsigned char* st = smem + buf * STAGE;
    if (MODE >= 3) {
      const signed char* src = k8 + ((long long)kvh * npad + tile * BN) * HD;
      for (int i = tid; i < BN * HD / 16; i += 256) { int r = i / (HD / 16), c = (i % (HD / 16)) * 16; cp16(st + r * K8ST + c, src + r * HD + c); }
    } else {
      const __half* src = k16 + ((long long)kvh * npad + tile * BN) * HD;
      __half* ks = (__half*)st;
      for (int i = tid; i < BN * HD / 8; i += 256) { int r = i / (HD / 8), c = (i % (HD / 8)) * 8; cp16(ks + r * KST + c, src + r * HD + c); }
    }
    if (MODE == 4) {
      const signed char* vsrc = v8t + (long long)kvh * HD * npad + tile * BN;
      unsigned char* vs = st + KBYTES;
      for (int i = tid; i < HD * BN / 16; i += 256) { int d = i / (BN / 16), c = (i % (BN / 16)) * 16; cp16(vs + d * VST8 + c, vsrc + (long long)d * npad + c); }
    } else {
      const __half* vsrc = vt16 + (long long)kvh * HD * npad + tile * BN;
      __half* vs = (__half*)(st + KBYTES);
      for (int i = tid; i < HD * BN / 8; i += 256) { int d = i / (BN / 8), c = (i % (BN / 8)) * 8; cp16(vs + d * VST + c, vsrc + (long long)d * npad + c); }
    }
    if (MODE >= 3 && tid < BN / 4) cp16(st + KBYTES + VBYTES + tid * 16, kscale + (long long)kvh * npad + tile * BN + tid * 4);
    cp_commit();
  };

  // Q: FP16 A fragments (mode 0), or int8 A fragments with a scale per row (modes 3, 4)
  unsigned qa[HD / 16][4];
  unsigned qb[HD / 32][4];
  float qs0 = 1.f, qs1 = 1.f;
  if (MODE >= 3) {
    const signed char* q0 = q8g + ((long long)h * nq + r0) * HD, *q1 = q8g + ((long long)h * nq + r1) * HD;
    for (int kk = 0; kk < HD / 32; kk++)
      for (int j = 0; j < 2; j++) {
        int c = kk * 32 + j * 16 + 4 * t;
        qb[kk][2 * j] = r0 < nq ? *(const unsigned*)(q0 + c) : 0u;
        qb[kk][2 * j + 1] = r1 < nq ? *(const unsigned*)(q1 + c) : 0u;
      }
    qs0 = r0 < nq ? qscale[(long long)h * nq + r0] : 0.f;
    qs1 = r1 < nq ? qscale[(long long)h * nq + r1] : 0.f;
  } else {
    for (int kk = 0; kk < HD / 16; kk++) {
      int c = kk * 16 + 2 * t;
      float2 a = r0 < nq ? *(const float2*)(qh + (long long)r0 * HD + c) : make_float2(0.f, 0.f);
      float2 b = r1 < nq ? *(const float2*)(qh + (long long)r1 * HD + c) : make_float2(0.f, 0.f);
      float2 a8 = r0 < nq ? *(const float2*)(qh + (long long)r0 * HD + c + 8) : make_float2(0.f, 0.f);
      float2 b8 = r1 < nq ? *(const float2*)(qh + (long long)r1 * HD + c + 8) : make_float2(0.f, 0.f);
      qa[kk][0] = pack(a.x, a.y); qa[kk][1] = pack(b.x, b.y); qa[kk][2] = pack(a8.x, a8.y); qa[kk][3] = pack(b8.x, b8.y);
    }
  }
  float acc[HD / 8][4];
  for (int i = 0; i < HD / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;

  load(0, 0);
  for (int tile = 0; tile < ntile; tile++) {
    const int buf = tile & 1;
    if (tile + 1 < ntile) { load(tile + 1, buf ^ 1); cp_wait1(); } else cp_wait0();
    __syncthreads();
    unsigned char* st = smem + buf * STAGE;
    const int k0 = tile * BN;
    float s[BN / 8][4];
    if (MODE >= 3) {
      const signed char* ks = (const signed char*)st;
      for (int nb = 0; nb < BN / 8; nb++) {
        int c4[4] = {0, 0, 0, 0};
        const signed char* kr = ks + (nb * 8 + g) * K8ST + 4 * t;
        for (int kk = 0; kk < HD / 32; kk++)
          mma8(c4, qb[kk], *(const unsigned*)(kr + kk * 32), *(const unsigned*)(kr + kk * 32 + 16));
        // one scale a key
        const float* kst = (const float*)(st + KBYTES + VBYTES);
        float ka = kst[nb * 8 + 2 * t] * scale_log2, kb = kst[nb * 8 + 2 * t + 1] * scale_log2;
        s[nb][0] = c4[0] * (qs0 * ka); s[nb][1] = c4[1] * (qs0 * kb); s[nb][2] = c4[2] * (qs1 * ka); s[nb][3] = c4[3] * (qs1 * kb);
      }
    } else {
      const __half* ks = (const __half*)st;
      for (int nb = 0; nb < BN / 8; nb++) {
        s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.f;
        const __half* kr = ks + (nb * 8 + g) * KST + 2 * t;
        for (int kk = 0; kk < HD / 16; kk++)
          mma16(s[nb], qa[kk], *(const unsigned*)(kr + kk * 16), *(const unsigned*)(kr + kk * 16 + 8));
        s[nb][0] *= scale_log2; s[nb][1] *= scale_log2; s[nb][2] *= scale_log2; s[nb][3] *= scale_log2;
      }
    }
    float mx0 = NEG_INF, mx1 = NEG_INF;
    for (int nb = 0; nb < BN / 8; nb++) {
      int col = k0 + nb * 8 + 2 * t;
      if (col >= n) { s[nb][0] = NEG_INF; s[nb][2] = NEG_INF; }
      if (col + 1 >= n) { s[nb][1] = NEG_INF; s[nb][3] = NEG_INF; }
      mx0 = fmaxf(mx0, fmaxf(s[nb][0], s[nb][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nb][2], s[nb][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
    float al0 = exp2f(m0 - n0), al1 = exp2f(m1 - n1);
    m0 = n0; m1 = n1;
    // mode 4: P in 1/255ths of the tile's own largest (each row's, so a tile of small probabilities keeps its 255
    // steps), its products scaled by that largest, 2^(tile max - running max); the sums are of what P V uses
    float b0 = n0, b1 = n1, t0 = 1.f, t1 = 1.f;
    if (MODE == 4) {
      b0 = mx0 == NEG_INF ? 0.f : mx0; b1 = mx1 == NEG_INF ? 0.f : mx1;
      t0 = mx0 == NEG_INF ? 0.f : ex2a(mx0 - n0); t1 = mx1 == NEG_INF ? 0.f : ex2a(mx1 - n1);
    }
    float sum0 = 0.f, sum1 = 0.f;
    for (int nb = 0; nb < BN / 8; nb++) {
      if (MODE == 4) {
        s[nb][0] = rintf(ex2a(s[nb][0] - b0) * 255.f); s[nb][1] = rintf(ex2a(s[nb][1] - b0) * 255.f);
        s[nb][2] = rintf(ex2a(s[nb][2] - b1) * 255.f); s[nb][3] = rintf(ex2a(s[nb][3] - b1) * 255.f);
      } else {
        s[nb][0] = exp2f(s[nb][0] - b0); s[nb][1] = exp2f(s[nb][1] - b0);
        s[nb][2] = exp2f(s[nb][2] - b1); s[nb][3] = exp2f(s[nb][3] - b1);
      }
      sum0 += s[nb][0] + s[nb][1]; sum1 += s[nb][2] + s[nb][3];
    }
    // (the tile's sum rounded on its own, so both int8 kernels add it the same way)
    l0 = __fmaf_rn(l0, al0, __fmul_rn(sum0, t0)); l1 = __fmaf_rn(l1, al1, __fmul_rn(sum1, t1));
    const __half* vs = (const __half*)(st + KBYTES);
    if (MODE == 4) {
      const unsigned char* v8s = st + KBYTES;
      for (int i = 0; i < HD / 8; i++) { acc[i][0] *= al0; acc[i][1] *= al0; acc[i][2] *= al1; acc[i][3] *= al1; }
      for (int kk = 0; kk < BN / 32; kk++) {
        unsigned pa[4] = {
          pack8((int)s[4 * kk][0], (int)s[4 * kk][1], (int)s[4 * kk + 1][0], (int)s[4 * kk + 1][1]),
          pack8((int)s[4 * kk][2], (int)s[4 * kk][3], (int)s[4 * kk + 1][2], (int)s[4 * kk + 1][3]),
          pack8((int)s[4 * kk + 2][0], (int)s[4 * kk + 2][1], (int)s[4 * kk + 3][0], (int)s[4 * kk + 3][1]),
          pack8((int)s[4 * kk + 2][2], (int)s[4 * kk + 2][3], (int)s[4 * kk + 3][2], (int)s[4 * kk + 3][3])};
        for (int nb = 0; nb < HD / 8; nb++) {
          const unsigned char* vr = v8s + (nb * 8 + g) * VST8 + kk * 32 + 4 * t;
          int c4[4] = {0, 0, 0, 0};
          mma8u(c4, pa, *(const unsigned*)vr, *(const unsigned*)(vr + 16));
          acc[nb][0] = __fmaf_rn((float)c4[0], t0, acc[nb][0]); acc[nb][1] = __fmaf_rn((float)c4[1], t0, acc[nb][1]);
          acc[nb][2] = __fmaf_rn((float)c4[2], t1, acc[nb][2]); acc[nb][3] = __fmaf_rn((float)c4[3], t1, acc[nb][3]);
        }
      }
    } else {
      for (int i = 0; i < HD / 8; i++) { acc[i][0] *= al0; acc[i][1] *= al0; acc[i][2] *= al1; acc[i][3] *= al1; }
      for (int kk = 0; kk < BN / 16; kk++) {
        unsigned pa[4] = {pack(s[2 * kk][0], s[2 * kk][1]), pack(s[2 * kk][2], s[2 * kk][3]),
                          pack(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
        for (int nb = 0; nb < HD / 8; nb++) {
          const __half* vr = vs + (nb * 8 + g) * VST + kk * 16 + 2 * t;
          mma16(acc[nb], pa, *(const unsigned*)vr, *(const unsigned*)(vr + 8));
        }
      }
    }
    __syncthreads();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  for (int nb = 0; nb < HD / 8; nb++) {
    int c = oo + h * HD + nb * 8 + 2 * t;
    float va = 1.f, vb = 1.f;
    if (MODE == 4) { va = vscale[kvh * HD + nb * 8 + 2 * t]; vb = vscale[kvh * HD + nb * 8 + 2 * t + 1]; }
    if (r0 < nq) *(float2*)(o + (long long)r0 * ldo + c) = make_float2(acc[nb][0] * i0 * va, acc[nb][1] * i0 * vb);
    if (r1 < nq) *(float2*)(o + (long long)r1 * ldo + c) = make_float2(acc[nb][2] * i1 * va, acc[nb][3] * i1 * vb);
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_h0(const float* q, const __half* k16, const signed char* k8,
    const float* kscale, const __half* vt16, float* o, int n, int npad, int ldo, int oo, float scale_log2, int gq,
    int nq) {
  attn_body<0>(q, k16, k8, kscale, vt16, o, n, npad, ldo, oo, scale_log2, gq, nq);
}
extern "C" __global__ void __launch_bounds__(256) attn_i8(const float* q, const signed char* qi8, const float* qscale,
    const signed char* k8, const float* kscale, const __half* vt16, float* o, int n, int npad, int ldo, int oo,
    float scale_log2, int gq, int nq) {
  attn_body<3>(q, nullptr, k8, kscale, vt16, o, n, npad, ldo, oo, scale_log2, gq, nq, qi8, qscale);
}

// attn_i8v3 runs in its place; attn_i8v stays as the reference tests/attention.rs compares it with, bit for bit
extern "C" __global__ void __launch_bounds__(256) attn_i8v(const signed char* qi8, const float* qscale,
    const signed char* k8, const float* kscale, const signed char* v8t, const float* vscale, float* o, int n, int npad,
    int ldo, int oo, float scale_log2, int gq, int nq) {
  attn_body<4>(nullptr, nullptr, k8, kscale, nullptr, o, n, npad, ldo, oo, scale_log2, gq, nq, qi8, qscale, v8t, vscale);
}

// V int8, transposed [h][d][npad], each 32-key chunk permuted: position p holds key 8 (2 (p / 16) + (p % 4) / 2) +
// 2 ((p % 16) / 4) + p % 2 of the chunk (the key whose P sits in A-fragment column p); keys past n are zero.
// A block a 32-key chunk and kv head.
extern "C" __global__ void __launch_bounds__(256) prep_v8t(const float* __restrict__ v, const float* __restrict__ vscale,
    signed char* __restrict__ v8t, int n, int npad) {
  __shared__ float tile[32][HD + 1];   // the chunk's 32 keys, read row by row (coalesced)
  int chunk = blockIdx.x, h = blockIdx.y;
  for (int idx = threadIdx.x; idx < 32 * HD / 4; idx += 256) {
    int kr = idx / (HD / 4), d = (idx % (HD / 4)) * 4, key = chunk * 32 + kr;
    float4 x = key < n ? *(const float4*)(v + ((long long)h * n + key) * HD + d) : make_float4(0.f, 0.f, 0.f, 0.f);
    tile[kr][d] = x.x; tile[kr][d + 1] = x.y; tile[kr][d + 2] = x.z; tile[kr][d + 3] = x.w;
  }
  __syncthreads();
  // four consecutive (permuted) keys of one channel a thread, written as one word
  for (int idx = threadIdx.x; idx < HD * 8; idx += 256) {
    int d = idx / 8, p0 = (idx % 8) * 4;
    int b[4];
    for (int j = 0; j < 4; j++) {
      int p = p0 + j, within = p % 16, i = within % 4;
      int kr = (2 * (p / 16) + i / 2) * 8 + 2 * (within / 4) + i % 2;
      b[j] = q8(tile[kr][d] / vscale[h * HD + d]);
    }
    *(unsigned*)(v8t + ((long long)h * HD + d) * npad + chunk * 32 + p0) = pack8(b[0], b[1], b[2], b[3]);
  }
}

// K's per-head sum and V's per-channel max |v| over a chunk of keys (a block a kv head and chunk of `per` keys): the
// chunk's sums go to ksum[h][chunk] (added in a fixed order by kv_final, so results do not change run to run), the
// maxima into vmax (as int bits: the values are not negative; a max does not depend on order). kv_final turns them
// into the mean and the int8 scale. The all-int8 path uses these in place of kmean8, which walks all keys in one block.
extern "C" __global__ void __launch_bounds__(256) kv_stats(const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ ksum, int* __restrict__ vmax, int n, int per) {
  __shared__ float4 ps[8][32], pm[8][32];
  const int h = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.y * per, r1 = min(n, r0 + per);
  const float* kh = k + (long long)h * n * HD;
  const float* vh = v + (long long)h * n * HD;
  float4 s = make_float4(0.f, 0.f, 0.f, 0.f), m = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int r = r0 + w; r < r1; r += 8) {
    float4 a = *(const float4*)(kh + (long long)r * HD + 4 * lane), b = *(const float4*)(vh + (long long)r * HD + 4 * lane);
    s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w;
    m.x = fmaxf(m.x, fabsf(b.x)); m.y = fmaxf(m.y, fabsf(b.y)); m.z = fmaxf(m.z, fabsf(b.z)); m.w = fmaxf(m.w, fabsf(b.w));
  }
  ps[w][lane] = s; pm[w][lane] = m;
  __syncthreads();
  if (w == 0) {
    float4 t = ps[0][lane], u = pm[0][lane];
    for (int i = 1; i < 8; i++) {
      t.x += ps[i][lane].x; t.y += ps[i][lane].y; t.z += ps[i][lane].z; t.w += ps[i][lane].w;
      u.x = fmaxf(u.x, pm[i][lane].x); u.y = fmaxf(u.y, pm[i][lane].y); u.z = fmaxf(u.z, pm[i][lane].z); u.w = fmaxf(u.w, pm[i][lane].w);
    }
    *(float4*)(ksum + ((long long)h * gridDim.y + blockIdx.y) * HD + 4 * lane) = t;
    int* vm = vmax + h * HD + 4 * lane;
    atomicMax(vm, __float_as_int(u.x)); atomicMax(vm + 1, __float_as_int(u.y));
    atomicMax(vm + 2, __float_as_int(u.z)); atomicMax(vm + 3, __float_as_int(u.w));
  }
}

extern "C" __global__ void kv_final(const float* __restrict__ ksum, const int* __restrict__ vmax, float* __restrict__ mean,
    float* __restrict__ vscale, int n, int total, int chunks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int h = i / HD, d = i % HD;
  float s = 0.f;
  for (int c = 0; c < chunks; c++) s += ksum[((long long)h * chunks + c) * HD + d];
  mean[i] = s / n;
  vscale[i] = fmaxf(__int_as_float(vmax[i]), 1e-30f) / 127.f;
}

// ---- attn_i8v3, both products in int8 (AttnOpts::int8_pv): attn_i8v's arithmetic exactly (int8 S from rotated,
// pre-quantized Q and K; P as unsigned 8-bit in 1/255ths of the row's largest in the tile; V int8 a scale a channel, transposed with each 32-key chunk's
// keys permuted; every F32 rounding in the same order, and 2^x from the same instruction, so its outputs are
// attn_i8v's: MOSS-Image's template gives the same picture to the bit), arranged for the
// tensor cores: 32 query rows a warp (two 16-row tiles sharing each K and V fragment: two independent chains of
// products) and 4 warps a block, two blocks an SM; fragments loaded with ldmatrix; P packed to bytes with byte permutes.
// 30 heads x 4160 rows on an RTX 5090: 0.83 ms with Q, K and V prepared, against attn_i8v's 1.0. (Folding the rescale
// into one multiply-add and the softmax scale into Q's would take it to 0.79, but moves MOSS-Image's picture: 30.4 dB
// from the benchmark's instead of 35.45 (37.75 since P is scaled a tile). Its int8 products peak there at about 930
// TOPS, as fp8 with f16 accumulation does, and fp8 with f32 accumulation at half that, so fp8 P V would gain nothing.)
__device__ __forceinline__ void ldsm4(unsigned* r, const void* p) {
  unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// four values 0..255 (as ints) to one word, the first in the low byte
__device__ __forceinline__ unsigned pack4u(unsigned a, unsigned b, unsigned c, unsigned d) {
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

// 2^x, the hardware's approximation (denormal results flushed to zero: probabilities that small are 0 in 8 bits anyway)
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

#define I8V_ARGS const signed char* __restrict__ q8g, const float* __restrict__ qscale, const signed char* __restrict__ k8, \
    const float* __restrict__ kscale, const signed char* __restrict__ v8t, const float* __restrict__ vscale, \
    float* __restrict__ o, int n, int npad, int ldo, int oo, float scale_log2, int gq, int nq

extern "C" __global__ void __launch_bounds__(128, 2) attn_i8v3(I8V_ARGS) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int KBYTES = BN * K8ST, VBYTES = HD * VST8, STAGE = KBYTES + VBYTES + BN * 4, NT = 128;
  const int h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kvh = h / gq;
  const int ntile = npad / BN;
  const int lrow = lane & 7, lmat = lane >> 3;
  int rr[2][2];
  for (int mt = 0; mt < 2; mt++) { rr[mt][0] = blockIdx.x * 128 + w * 32 + mt * 16 + g; rr[mt][1] = rr[mt][0] + 8; }

  auto load = [&](int tile, int buf) {
    unsigned char* st = smem + buf * STAGE;
    const signed char* src = k8 + ((long long)kvh * npad + tile * BN) * HD;
    for (int i = tid; i < BN * HD / 16; i += NT) { int r = i / (HD / 16), c = (i % (HD / 16)) * 16; cp16(st + r * K8ST + c, src + r * HD + c); }
    const signed char* vsrc = v8t + (long long)kvh * HD * npad + tile * BN;
    unsigned char* vs = st + KBYTES;
    for (int i = tid; i < HD * BN / 16; i += NT) { int d = i / (BN / 16), c = (i % (BN / 16)) * 16; cp16(vs + d * VST8 + c, vsrc + (long long)d * npad + c); }
    if (tid < BN / 4) cp16(st + KBYTES + VBYTES + tid * 16, kscale + (long long)kvh * npad + tile * BN + tid * 4);
    cp_commit();
  };

  unsigned qb[2][HD / 32][4];
  float qs[2][2];
  for (int mt = 0; mt < 2; mt++) {
    const int r0 = rr[mt][0], r1 = rr[mt][1];
    const signed char* q0 = q8g + ((long long)h * nq + r0) * HD, *q1 = q8g + ((long long)h * nq + r1) * HD;
    for (int kk = 0; kk < HD / 32; kk++)
      for (int j = 0; j < 2; j++) {
        int c = kk * 32 + j * 16 + 4 * t;
        qb[mt][kk][2 * j] = r0 < nq ? *(const unsigned*)(q0 + c) : 0u;
        qb[mt][kk][2 * j + 1] = r1 < nq ? *(const unsigned*)(q1 + c) : 0u;
      }
    qs[mt][0] = r0 < nq ? qscale[(long long)h * nq + r0] : 0.f;
    qs[mt][1] = r1 < nq ? qscale[(long long)h * nq + r1] : 0.f;
  }
  float acc[2][HD / 8][4];
  for (int mt = 0; mt < 2; mt++)
    for (int i = 0; i < HD / 8; i++) acc[mt][i][0] = acc[mt][i][1] = acc[mt][i][2] = acc[mt][i][3] = 0.f;
  float m[2][2] = {{NEG_INF, NEG_INF}, {NEG_INF, NEG_INF}}, l[2][2] = {{0.f, 0.f}, {0.f, 0.f}};

  load(0, 0);
  for (int tile = 0; tile < ntile; tile++) {
    const int buf = tile & 1;
    if (tile + 1 < ntile) { load(tile + 1, buf ^ 1); cp_wait1(); } else cp_wait0();
    __syncthreads();
    unsigned char* st = smem + buf * STAGE;
    const int k0 = tile * BN;
    const float* kst = (const float*)(st + KBYTES + VBYTES);
    float s[2][BN / 8][4];
    for (int nb = 0; nb < BN / 8; nb++) {
      unsigned kf[8];
      const unsigned char* kr = st + (nb * 8 + lrow) * K8ST + lmat * 16;
      ldsm4(kf, kr);
      ldsm4(kf + 4, kr + 64);
      int c4[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
      for (int kk = 0; kk < HD / 32; kk++) {
        mma8(c4[0], qb[0][kk], kf[2 * kk], kf[2 * kk + 1]);
        mma8(c4[1], qb[1][kk], kf[2 * kk], kf[2 * kk + 1]);
      }
      float ka = kst[nb * 8 + 2 * t] * scale_log2, kb = kst[nb * 8 + 2 * t + 1] * scale_log2;
      for (int mt = 0; mt < 2; mt++) {
        s[mt][nb][0] = (float)c4[mt][0] * (qs[mt][0] * ka); s[mt][nb][1] = (float)c4[mt][1] * (qs[mt][0] * kb);
        s[mt][nb][2] = (float)c4[mt][2] * (qs[mt][1] * ka); s[mt][nb][3] = (float)c4[mt][3] * (qs[mt][1] * kb);
      }
    }
    if (k0 + BN > n) {
      for (int nb = 0; nb < BN / 8; nb++) {
        int col = k0 + nb * 8 + 2 * t;
        for (int mt = 0; mt < 2; mt++) {
          if (col >= n) { s[mt][nb][0] = NEG_INF; s[mt][nb][2] = NEG_INF; }
          if (col + 1 >= n) { s[mt][nb][1] = NEG_INF; s[mt][nb][3] = NEG_INF; }
        }
      }
    }
    float al[2][2], ts[2][2];
    unsigned pa[2][BN / 32][4];
    for (int mt = 0; mt < 2; mt++) {
      float mx0 = NEG_INF, mx1 = NEG_INF;
      for (int nb = 0; nb < BN / 8; nb++) {
        mx0 = fmaxf(mx0, fmaxf(s[mt][nb][0], s[mt][nb][1]));
        mx1 = fmaxf(mx1, fmaxf(s[mt][nb][2], s[mt][nb][3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      float n0 = fmaxf(m[mt][0], mx0), n1 = fmaxf(m[mt][1], mx1);
      al[mt][0] = ex2(m[mt][0] - n0); al[mt][1] = ex2(m[mt][1] - n1);
      m[mt][0] = n0; m[mt][1] = n1;
      // P in 1/255ths of the tile's own largest (each row's), its products scaled by 2^(tile max - running max)
      const float b0 = mx0 == NEG_INF ? 0.f : mx0, b1 = mx1 == NEG_INF ? 0.f : mx1;
      ts[mt][0] = mx0 == NEG_INF ? 0.f : ex2(mx0 - n0); ts[mt][1] = mx1 == NEG_INF ? 0.f : ex2(mx1 - n1);
      unsigned p[BN / 8][4];
      float sum0 = 0.f, sum1 = 0.f;
      for (int nb = 0; nb < BN / 8; nb++) {
        float e0 = rintf(ex2(s[mt][nb][0] - b0) * 255.f), e1 = rintf(ex2(s[mt][nb][1] - b0) * 255.f);
        float e2 = rintf(ex2(s[mt][nb][2] - b1) * 255.f), e3 = rintf(ex2(s[mt][nb][3] - b1) * 255.f);
        sum0 += e0 + e1; sum1 += e2 + e3;
        p[nb][0] = (unsigned)e0; p[nb][1] = (unsigned)e1; p[nb][2] = (unsigned)e2; p[nb][3] = (unsigned)e3;
      }
      l[mt][0] = __fmaf_rn(l[mt][0], al[mt][0], __fmul_rn(sum0, ts[mt][0]));
      l[mt][1] = __fmaf_rn(l[mt][1], al[mt][1], __fmul_rn(sum1, ts[mt][1]));
      for (int kk = 0; kk < BN / 32; kk++) {
        pa[mt][kk][0] = pack4u(p[4 * kk][0], p[4 * kk][1], p[4 * kk + 1][0], p[4 * kk + 1][1]);
        pa[mt][kk][1] = pack4u(p[4 * kk][2], p[4 * kk][3], p[4 * kk + 1][2], p[4 * kk + 1][3]);
        pa[mt][kk][2] = pack4u(p[4 * kk + 2][0], p[4 * kk + 2][1], p[4 * kk + 3][0], p[4 * kk + 3][1]);
        pa[mt][kk][3] = pack4u(p[4 * kk + 2][2], p[4 * kk + 2][3], p[4 * kk + 3][2], p[4 * kk + 3][3]);
      }
    }
    // P V as attn_i8v adds it (the same F32 roundings in the same order): the output rescaled, then each 32-key
    // half's int32 products added in turn
    for (int mt = 0; mt < 2; mt++)
      for (int nb = 0; nb < HD / 8; nb++) {
        acc[mt][nb][0] *= al[mt][0]; acc[mt][nb][1] *= al[mt][0];
        acc[mt][nb][2] *= al[mt][1]; acc[mt][nb][3] *= al[mt][1];
      }
    const unsigned char* v8s = st + KBYTES;
    for (int kk = 0; kk < BN / 32; kk++)
      for (int nb = 0; nb < HD / 8; nb++) {
        // the 8 channels' 32 keys of this half: two 8 x 16-byte matrices (lanes 0..15 give their rows)
        unsigned vf[2];
        unsigned va = (unsigned)__cvta_generic_to_shared(v8s + (nb * 8 + lrow) * VST8 + kk * 32 + (lmat & 1) * 16);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(vf[0]), "=r"(vf[1]) : "r"(va));
        int c4[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        mma8u(c4[0], pa[0][kk], vf[0], vf[1]);
        mma8u(c4[1], pa[1][kk], vf[0], vf[1]);
        for (int mt = 0; mt < 2; mt++) {
          acc[mt][nb][0] = __fmaf_rn((float)c4[mt][0], ts[mt][0], acc[mt][nb][0]);
          acc[mt][nb][1] = __fmaf_rn((float)c4[mt][1], ts[mt][0], acc[mt][nb][1]);
          acc[mt][nb][2] = __fmaf_rn((float)c4[mt][2], ts[mt][1], acc[mt][nb][2]);
          acc[mt][nb][3] = __fmaf_rn((float)c4[mt][3], ts[mt][1], acc[mt][nb][3]);
        }
      }
    __syncthreads();
  }
  for (int mt = 0; mt < 2; mt++) {
    float l0 = l[mt][0], l1 = l[mt][1];
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float i0 = 1.f / l0, i1 = 1.f / l1;
    const int r0 = rr[mt][0], r1 = rr[mt][1];
    for (int nb = 0; nb < HD / 8; nb++) {
      int c = oo + h * HD + nb * 8 + 2 * t;
      float va = vscale[kvh * HD + nb * 8 + 2 * t], vb = vscale[kvh * HD + nb * 8 + 2 * t + 1];
      if (r0 < nq) *(float2*)(o + (long long)r0 * ldo + c) = make_float2(acc[mt][nb][0] * i0 * va, acc[mt][nb][1] * i0 * vb);
      if (r1 < nq) *(float2*)(o + (long long)r1 * ldo + c) = make_float2(acc[mt][nb][2] * i1 * va, acc[mt][nb][3] * i1 * vb);
    }
  }
}
