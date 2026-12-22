// Fused attention for heads of 256 (Ideogram 4.6), FlashAttention-2 style as attn2_kernel.cu's FP16 mode:
//   prep_kv16_256: K -> FP16 [kvhead][npad][256], V -> FP16 transposed [kvhead][256][npad], once per call (keys past
//     n are zero)
//   attn_h256: o[row][oo + h * 256 + d] = sum_t softmax_t(scale * q[h, row] . k[h / gq, t]) * v[h / gq, t, d], all
//     keys (no mask), one row-major output. A block takes 128 query rows of one head (8 warps, 16 rows each) and
//     computes the scores once for all 256 output columns: Q as FP16 A fragments in registers (64), the output in
//     registers (128), S = Q K^T and O += P V on tensor cores (mma.sync m16n8k16, FP16 inputs, FP32 accumulation),
//     the softmax online in FP32. Tiles of 32 keys stream into shared memory with cp.async, double-buffered (dynamic
//     shared memory, 74,752 bytes).
//   attn_h256_i8: attn_h256 with S = Q K^T in int8 (mma m16n8k32, int32 accumulation) from Q and K rotated by the
//     256-point Hadamard matrix and quantized with a scale a row (prep8r_256; K first smoothed, its head's mean over
//     the keys subtracted by kmean256: softmax ignores a shift that is the same for every key of a row); P V as
//     attn_h256 (dynamic shared memory, 58,624 bytes).
#include "half.h"

#define HD 256
#define BM 128
#define BN 32
#define KST (HD + 8)   // halves, K tile row stride (padded: fragment loads hit distinct banks)
#define VST (BN + 8)   // halves, V^T tile row stride
#define K8ST (HD + 16) // bytes, int8 K tile row stride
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
__device__ __forceinline__ void cp16(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;"); }

// K and V of one kv head, a 32-key tile per block: K as FP16 rows (unless k16 is null), V transposed (rows past n
// zero)
extern "C" __global__ void __launch_bounds__(256) prep_kv16_256(const float* __restrict__ k,
    const float* __restrict__ v, __half* __restrict__ k16, __half* __restrict__ vt16, int n, int npad) {
  __shared__ float vs[BN][HD + 1];
  const int h = blockIdx.y, k0 = blockIdx.x * BN, tid = threadIdx.x;
  const float* kh = k + (long long)h * n * HD;
  const float* vh = v + (long long)h * n * HD;
  __half* kd = k16 ? k16 + (long long)h * npad * HD : nullptr;   // (null: V alone)
  __half* vd = vt16 + (long long)h * HD * npad;
  for (int i = tid; i < BN * HD; i += 256) {
    int r = i / HD, c = i % HD;
    bool ok = k0 + r < n;
    if (kd) kd[(long long)(k0 + r) * HD + c] = __float2half_rn(ok ? kh[(long long)(k0 + r) * HD + c] : 0.f);
    vs[r][c] = ok ? vh[(long long)(k0 + r) * HD + c] : 0.f;
  }
  __syncthreads();
  for (int i = tid; i < BN * HD; i += 256) {
    int c = i / BN, r = i % BN;
    vd[(long long)c * npad + k0 + r] = __float2half_rn(vs[r][c]);
  }
}

// ---- int8 Q K^T ----
// The normalized 256-point Hadamard matrix is orthogonal, so q.k is unchanged when both are rotated by it, and it
// spreads a vector's outlying channels over all 256, so a scale a row loses less. A warp rotates one row: lane l holds
// elements 8l..8l+7; butterflies of span 1, 2 and 4 stay in the lane, spans 8..128 cross lanes by shuffles.
__device__ __forceinline__ void rot256(float* x, int lane) {
  for (int m = 1; m < 8; m <<= 1)
    for (int i = 0; i < 8; i++)
      if (!(i & m)) { float a = x[i], b = x[i + m]; x[i] = a + b; x[i + m] = a - b; }
  for (int m = 1; m < 32; m <<= 1) {
    bool hi = lane & m;
    for (int i = 0; i < 8; i++) {
      float o = __shfl_xor_sync(0xffffffffu, x[i], m);
      x[i] = hi ? o - x[i] : x[i] + o;
    }
  }
  for (int i = 0; i < 8; i++) x[i] *= 0.0625f;   // 1 / sqrt(256)
}
__device__ __forceinline__ int q8(float x) { return max(-127, min(127, __float2int_rn(x))); }
__device__ __forceinline__ unsigned pack8(int a, int b, int c, int d) {
  return (unsigned)(a & 255) | ((unsigned)(b & 255) << 8) | ((unsigned)(c & 255) << 16) | ((unsigned)(d & 255) << 24);
}

// per head, the mean of its n rows: a block a head, 8 warps sharing the rows, a lane eight columns
extern "C" __global__ void __launch_bounds__(256) kmean256(const float* __restrict__ k, float* __restrict__ mean, int n) {
  __shared__ float part[8][HD];
  const int h = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* kh = k + (long long)h * n * HD + 8 * lane;
  float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int r = w; r < n; r += 8) {
    float4 a = *(const float4*)(kh + (long long)r * HD), b = *(const float4*)(kh + (long long)r * HD + 4);
    s[0] += a.x; s[1] += a.y; s[2] += a.z; s[3] += a.w; s[4] += b.x; s[5] += b.y; s[6] += b.z; s[7] += b.w;
  }
  for (int i = 0; i < 8; i++) part[w][8 * lane + i] = s[i];
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < 8; i++) t += part[i][threadIdx.x];
  mean[h * HD + threadIdx.x] = t / n;
}

// rows rotated and quantized to int8, one scale a row: src [head][n][256] (less mean[head] when mean is not null) to
// dst [head][rows][256] and scale [head][rows], rows >= n; rows past n zero. A warp a row.
extern "C" __global__ void __launch_bounds__(256) prep8r_256(const float* __restrict__ src,
    const float* __restrict__ mean, signed char* __restrict__ dst, float* __restrict__ scale, int n, int rows) {
  const int h = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (r >= rows) return;
  float x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (r < n) {
    const float* s = src + ((long long)h * n + r) * HD + 8 * lane;
    float4 a = *(const float4*)s, b = *(const float4*)(s + 4);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    if (mean)
      for (int i = 0; i < 8; i++) x[i] -= mean[h * HD + 8 * lane + i];
    rot256(x, lane);
  }
  float am = 0.f;
  for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(x[i]));
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  float sc = fmaxf(am, 1e-30f) / 127.f, inv = 1.f / sc;
  signed char* d = dst + ((long long)h * rows + r) * HD + 8 * lane;
  *(uint2*)d = make_uint2(pack8(q8(x[0] * inv), q8(x[1] * inv), q8(x[2] * inv), q8(x[3] * inv)),
                          pack8(q8(x[4] * inv), q8(x[5] * inv), q8(x[6] * inv), q8(x[7] * inv)));
  if (lane == 0) scale[(long long)h * rows + r] = r < n ? sc : 0.f;
}

// I8: S = Q K^T in int8 (q8g, qscale, k8, kscale) in place of FP16 (q, k16)
template <bool I8>
__device__ __forceinline__ void body256(const float* __restrict__ q, const signed char* __restrict__ q8g,
    const float* __restrict__ qscale, const __half* __restrict__ k16, const signed char* __restrict__ k8,
    const float* __restrict__ kscale, const __half* __restrict__ vt16, float* __restrict__ o, int n, int npad,
    int ldo, int oo, float scale_log2, int gq) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int KBYTES = I8 ? BN * K8ST : BN * KST * 2, VBYTES = HD * VST * 2;
  constexpr int STAGE = KBYTES + VBYTES + (I8 ? BN * 4 : 0);   // int8: the tile's key scales last
  const int h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kvh = h / gq;
  const float* qh = q + (long long)h * n * HD;
  const int r0 = blockIdx.x * BM + w * 16 + g, r1 = r0 + 8;
  const int ntile = npad / BN;

  auto load = [&](int tile, int buf) {
    unsigned char* st = smem + buf * STAGE;
    if (I8) {
      const signed char* src = k8 + ((long long)kvh * npad + tile * BN) * HD;
      for (int i = tid; i < BN * HD / 16; i += 256) {
        int r = i / (HD / 16), c = (i % (HD / 16)) * 16;
        cp16(st + r * K8ST + c, src + r * HD + c);
      }
      if (tid < BN / 4) cp16(st + KBYTES + VBYTES + tid * 16, kscale + (long long)kvh * npad + tile * BN + tid * 4);
    } else {
      const __half* src = k16 + ((long long)kvh * npad + tile * BN) * HD;
      __half* ks = (__half*)st;
      for (int i = tid; i < BN * HD / 8; i += 256) {
        int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
        cp16(ks + r * KST + c, src + r * HD + c);
      }
    }
    const __half* vsrc = vt16 + (long long)kvh * HD * npad + tile * BN;
    __half* vs = (__half*)(st + KBYTES);
    for (int i = tid; i < HD * BN / 8; i += 256) {
      int d = i / (BN / 8), c = (i % (BN / 8)) * 8;
      cp16(vs + d * VST + c, vsrc + (long long)d * npad + c);
    }
    cp_commit();
  };

  unsigned qa[HD / 16][4];
  unsigned qb[HD / 32][4];
  float qs0 = 0.f, qs1 = 0.f;
  if (I8) {
    const signed char* q0 = q8g + ((long long)h * n + r0) * HD, *q1 = q8g + ((long long)h * n + r1) * HD;
    for (int kk = 0; kk < HD / 32; kk++)
      for (int j = 0; j < 2; j++) {
        int c = kk * 32 + j * 16 + 4 * t;
        qb[kk][2 * j] = r0 < n ? *(const unsigned*)(q0 + c) : 0u;
        qb[kk][2 * j + 1] = r1 < n ? *(const unsigned*)(q1 + c) : 0u;
      }
    if (r0 < n) qs0 = qscale[(long long)h * n + r0] * scale_log2;
    if (r1 < n) qs1 = qscale[(long long)h * n + r1] * scale_log2;
  } else
  for (int kk = 0; kk < HD / 16; kk++) {
    int c = kk * 16 + 2 * t;
    float2 a = r0 < n ? *(const float2*)(qh + (long long)r0 * HD + c) : make_float2(0.f, 0.f);
    float2 b = r1 < n ? *(const float2*)(qh + (long long)r1 * HD + c) : make_float2(0.f, 0.f);
    float2 a8 = r0 < n ? *(const float2*)(qh + (long long)r0 * HD + c + 8) : make_float2(0.f, 0.f);
    float2 b8 = r1 < n ? *(const float2*)(qh + (long long)r1 * HD + c + 8) : make_float2(0.f, 0.f);
    qa[kk][0] = pack(a.x, a.y); qa[kk][1] = pack(b.x, b.y); qa[kk][2] = pack(a8.x, a8.y); qa[kk][3] = pack(b8.x, b8.y);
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
    if (I8) {
      const signed char* ks = (const signed char*)st;
      const float* kst = (const float*)(st + KBYTES + VBYTES);
      for (int nb = 0; nb < BN / 8; nb++) {
        int c4[4] = {0, 0, 0, 0};
        const signed char* kr = ks + (nb * 8 + g) * K8ST + 4 * t;
        for (int kk = 0; kk < HD / 32; kk++)
          mma8(c4, qb[kk], *(const unsigned*)(kr + kk * 32), *(const unsigned*)(kr + kk * 32 + 16));
        float ka = kst[nb * 8 + 2 * t], kb = kst[nb * 8 + 2 * t + 1];
        s[nb][0] = c4[0] * (qs0 * ka); s[nb][1] = c4[1] * (qs0 * kb);
        s[nb][2] = c4[2] * (qs1 * ka); s[nb][3] = c4[3] * (qs1 * kb);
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
    float sum0 = 0.f, sum1 = 0.f;
    for (int nb = 0; nb < BN / 8; nb++) {
      s[nb][0] = exp2f(s[nb][0] - n0); s[nb][1] = exp2f(s[nb][1] - n0);
      s[nb][2] = exp2f(s[nb][2] - n1); s[nb][3] = exp2f(s[nb][3] - n1);
      sum0 += s[nb][0] + s[nb][1]; sum1 += s[nb][2] + s[nb][3];
    }
    l0 = l0 * al0 + sum0;
    l1 = l1 * al1 + sum1;
    const __half* vs = (const __half*)(st + KBYTES);
    for (int i = 0; i < HD / 8; i++) { acc[i][0] *= al0; acc[i][1] *= al0; acc[i][2] *= al1; acc[i][3] *= al1; }
    for (int kk = 0; kk < BN / 16; kk++) {
      unsigned pa[4] = {pack(s[2 * kk][0], s[2 * kk][1]), pack(s[2 * kk][2], s[2 * kk][3]),
                        pack(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      for (int nb = 0; nb < HD / 8; nb++) {
        const __half* vr = vs + (nb * 8 + g) * VST + kk * 16 + 2 * t;
        mma16(acc[nb], pa, *(const unsigned*)vr, *(const unsigned*)(vr + 8));
      }
    }
    __syncthreads();
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  float i0 = 1.f / l0, i1 = 1.f / l1;
  for (int nb = 0; nb < HD / 8; nb++) {
    int c = oo + h * HD + nb * 8 + 2 * t;
    if (r0 < n) *(float2*)(o + (long long)r0 * ldo + c) = make_float2(acc[nb][0] * i0, acc[nb][1] * i0);
    if (r1 < n) *(float2*)(o + (long long)r1 * ldo + c) = make_float2(acc[nb][2] * i1, acc[nb][3] * i1);
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_h256(const float* __restrict__ q,
    const __half* __restrict__ k16, const __half* __restrict__ vt16, float* __restrict__ o, int n, int npad, int ldo,
    int oo, float scale_log2, int gq) {
  body256<false>(q, nullptr, nullptr, k16, nullptr, nullptr, vt16, o, n, npad, ldo, oo, scale_log2, gq);
}

extern "C" __global__ void __launch_bounds__(256) attn_h256_i8(const signed char* __restrict__ q8,
    const float* __restrict__ qscale, const signed char* __restrict__ k8, const float* __restrict__ kscale,
    const __half* __restrict__ vt16, float* __restrict__ o, int n, int npad, int ldo, int oo, float scale_log2,
    int gq) {
  body256<true>(nullptr, q8, qscale, nullptr, k8, kscale, vt16, o, n, npad, ldo, oo, scale_log2, gq);
}
