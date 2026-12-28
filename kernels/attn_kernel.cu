// Fused attention, FlashAttention-2 style, head dimension HD (128: attn_f16, 64: attn_f16_64, 256: attn_f16_256):
//   o[(h / hpg) * gstride + row * ldo + oo + (h % hpg) * HD + d]
//     = sum_t softmax_t(scale * q[h, row] . k[h / gq, t]) * v[h / gq, t, d]
// over all keys t, or (causal) t <= row. q, k, v: F32, head-major ([head][row][HD]), n rows a head of q and nk of k
// and v; k and v have
// heads / gq heads (grouped-query attention: gq query heads share one key/value head). Heads come in groups of hpg
// whose outputs start gstride cells apart (the VAE's tiles); hpg = heads and gstride = 0 for one plain row-major output. A block takes 128 query rows of one head (8 warps,
// 16 rows each) and walks the keys in tiles of 64. S = Q K^T and O += P V run on tensor cores (mma.sync m16n8k16, FP16
// inputs, FP32 accumulation; FP16 keeps TF32's 10-bit mantissa); scores, probabilities and the output stay in
// registers, and the softmax runs online in FP32 (running max and sum per row, the output rescaled as the max grows).
// Head dimension 256 (attn_f16_256) walks tiles of 32 keys, its output in 128 registers a thread; it runs where
// attn256_kernel.cu's faster kernel does not (a causal mask, outputs in groups).
// This file is the kernel source the effect compiles at run time with NVRTC (effs/attn.c embeds it).
#include "half.h"

#define BM 128
// padded row strides of the shared tiles (halves), so fragment loads hit distinct banks: KST = HD + 8, VST = BN + 8
#define NEG_INF __int_as_float(0xff800000)   // -infinity (NVRTC has no math.h)

__device__ __forceinline__ unsigned pack(float a, float b) {
  __half2 x = __floats2half2_rn(a, b);
  return *(unsigned*)&x;
}

__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int HD, int HV, int BN>
__device__ __forceinline__ void attn_body(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, int n, int ldo, int oo, float scale_log2, int gq, int causal,
    int hpg, long long gstride, int kv_len, int nk, int seg, float* part) {
  constexpr int KST = HD + 8, VST = BN + 8;
  __shared__ __align__(16) __half Ks[BN * KST];    // [key][d]
  __shared__ __align__(16) __half Vt[HV * VST];    // [d][key], V transposed (this block's HV columns)
  const int h = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const long long hs = (long long)n * HD, hk = (long long)nk * HD;
  const float* qh = q + h * hs;
  const float* kh = k + (h / gq) * hk;
  const int vz = 0;                                 // this block's first output column
  const float* vh = v + (h / gq) * hk;
  const int r0 = blockIdx.x * BM + w * 16 + g, r1 = r0 + 8;   // this thread's two rows

  unsigned qa[HD / 16][4];                          // Q as A fragments, one per 16 columns
  for (int kk = 0; kk < HD / 16; kk++) {
    int c = kk * 16 + 2 * t;
    float2 a = r0 < n ? *(const float2*)(qh + (long long)r0 * HD + c) : make_float2(0.f, 0.f);
    float2 b = r1 < n ? *(const float2*)(qh + (long long)r1 * HD + c) : make_float2(0.f, 0.f);
    float2 a8 = r0 < n ? *(const float2*)(qh + (long long)r0 * HD + c + 8) : make_float2(0.f, 0.f);
    float2 b8 = r1 < n ? *(const float2*)(qh + (long long)r1 * HD + c + 8) : make_float2(0.f, 0.f);
    qa[kk][0] = pack(a.x, a.y); qa[kk][1] = pack(b.x, b.y); qa[kk][2] = pack(a8.x, a8.y); qa[kk][3] = pack(b8.x, b8.y);
  }
  float acc[HV / 8][4];                             // O: tiles of 8 columns; [0..1] row r0, [2..3] row r1
  for (int i = 0; i < HV / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;

  // keys past kv_len (a padded prompt's padding) are masked; causal: also keys past the block's last row
  const int kn = min(nk, kv_len);
  const int kend = causal ? min(kn, blockIdx.x * BM + BM) : kn;
  // (seg: this block takes only that many keys, from blockIdx.z * seg on, and leaves its parts for attn_join)
  const int kfrom = seg ? blockIdx.z * seg : 0, kto = seg ? min(kend, kfrom + seg) : kend;
  for (int k0 = kfrom; k0 < kto; k0 += BN) {
    __syncthreads();
    if (HV == HD) {
      for (int i = tid; i < BN * HD / 4; i += 256) {
        int row = i / (HD / 4), c = (i % (HD / 4)) * 4;
        bool ok = k0 + row < nk;
        float4 kv = ok ? *(const float4*)(kh + (long long)(k0 + row) * HD + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 vv = ok ? *(const float4*)(vh + (long long)(k0 + row) * HD + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(unsigned*)&Ks[row * KST + c] = pack(kv.x, kv.y);
        *(unsigned*)&Ks[row * KST + c + 2] = pack(kv.z, kv.w);
        Vt[(c + 0) * VST + row] = __float2half_rn(vv.x);
        Vt[(c + 1) * VST + row] = __float2half_rn(vv.y);
        Vt[(c + 2) * VST + row] = __float2half_rn(vv.z);
        Vt[(c + 3) * VST + row] = __float2half_rn(vv.w);
      }
    } else {
      for (int i = tid; i < BN * HD / 4; i += 256) {
        int row = i / (HD / 4), c = (i % (HD / 4)) * 4;
        float4 kv = k0 + row < nk ? *(const float4*)(kh + (long long)(k0 + row) * HD + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(unsigned*)&Ks[row * KST + c] = pack(kv.x, kv.y);
        *(unsigned*)&Ks[row * KST + c + 2] = pack(kv.z, kv.w);
      }
      for (int i = tid; i < BN * HV / 4; i += 256) {
        int row = i / (HV / 4), c = (i % (HV / 4)) * 4;
        float4 vv = k0 + row < nk ? *(const float4*)(vh + (long long)(k0 + row) * HD + vz + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        Vt[(c + 0) * VST + row] = __float2half_rn(vv.x);
        Vt[(c + 1) * VST + row] = __float2half_rn(vv.y);
        Vt[(c + 2) * VST + row] = __float2half_rn(vv.z);
        Vt[(c + 3) * VST + row] = __float2half_rn(vv.w);
      }
    }
    __syncthreads();

    float s[BN / 8][4];                             // S: 8 tiles of 8 keys
    for (int nb = 0; nb < BN / 8; nb++) {
      s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.f;
      const __half* kr = Ks + (nb * 8 + g) * KST + 2 * t;
      for (int kk = 0; kk < HD / 16; kk++)
        mma(s[nb], qa[kk], *(const unsigned*)(kr + kk * 16), *(const unsigned*)(kr + kk * 16 + 8));
    }
    float mx0 = NEG_INF, mx1 = NEG_INF;
    for (int nb = 0; nb < BN / 8; nb++) {
      int col = k0 + nb * 8 + 2 * t;
      int lim0 = causal ? min(kn, r0 + 1) : kn, lim1 = causal ? min(kn, r1 + 1) : kn;   // keys allowed: col < lim
      s[nb][0] = col < lim0 ? s[nb][0] * scale_log2 : NEG_INF;
      s[nb][1] = col + 1 < lim0 ? s[nb][1] * scale_log2 : NEG_INF;
      s[nb][2] = col < lim1 ? s[nb][2] * scale_log2 : NEG_INF;
      s[nb][3] = col + 1 < lim1 ? s[nb][3] * scale_log2 : NEG_INF;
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
    l0 = l0 * al0 + sum0;                           // a partial sum per lane; the four lanes of a row add up at the end
    l1 = l1 * al1 + sum1;
    for (int i = 0; i < HV / 8; i++) { acc[i][0] *= al0; acc[i][1] *= al0; acc[i][2] *= al1; acc[i][3] *= al1; }
    for (int kk = 0; kk < BN / 16; kk++) {          // P as A fragments: two 8-key tiles of S make one 16-key fragment
      unsigned pa[4] = {pack(s[2 * kk][0], s[2 * kk][1]), pack(s[2 * kk][2], s[2 * kk][3]),
                        pack(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      for (int nb = 0; nb < HV / 8; nb++) {
        const __half* vr = Vt + (nb * 8 + g) * VST + kk * 16 + 2 * t;
        mma(acc[nb], pa, *(const unsigned*)vr, *(const unsigned*)(vr + 8));
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  if (seg) {
    // [head][row][segment][2 + HD]: the running maximum and sum, the sums of values
    float* p0 = part + (((long long)h * n + r0) * gridDim.z + blockIdx.z) * (HD + 2);
    float* p1 = part + (((long long)h * n + r1) * gridDim.z + blockIdx.z) * (HD + 2);
    if (lane == 4 * g) {
      if (r0 < n) { p0[0] = m0; p0[1] = l0; }
      if (r1 < n) { p1[0] = m1; p1[1] = l1; }
    }
    for (int nb = 0; nb < HV / 8; nb++) {
      int c = 2 + nb * 8 + 2 * t;
      if (r0 < n) { p0[c] = acc[nb][0]; p0[c + 1] = acc[nb][1]; }
      if (r1 < n) { p1[c] = acc[nb][2]; p1[c + 1] = acc[nb][3]; }
    }
    return;
  }
  float i0 = 1.f / l0, i1 = 1.f / l1;
  float* og = o + (h / hpg) * gstride;
  for (int nb = 0; nb < HV / 8; nb++) {
    int c = oo + (h % hpg) * HD + vz + nb * 8 + 2 * t;
    if (r0 < n) *(float2*)(og + (long long)r0 * ldo + c) = make_float2(acc[nb][0] * i0, acc[nb][1] * i0);
    if (r1 < n) *(float2*)(og + (long long)r1 * ldo + c) = make_float2(acc[nb][2] * i1, acc[nb][3] * i1);
  }
}

extern "C" __global__ void __launch_bounds__(256) attn_f16(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, int n, int ldo, int oo, float scale_log2, int gq, int causal,
    int hpg, long long gstride, int kv_len, int nk, int seg, float* part) {
  attn_body<128, 128, 64>(q, k, v, o, n, ldo, oo, scale_log2, gq, causal, hpg, gstride, kv_len, nk, seg, part);
}

extern "C" __global__ void __launch_bounds__(256) attn_f16_64(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, int n, int ldo, int oo, float scale_log2, int gq, int causal,
    int hpg, long long gstride, int kv_len, int nk, int seg, float* part) {
  attn_body<64, 64, 64>(q, k, v, o, n, ldo, oo, scale_log2, gq, causal, hpg, gstride, kv_len, nk, seg, part);
}

extern "C" __global__ void __launch_bounds__(256) attn_f16_256(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, int n, int ldo, int oo, float scale_log2, int gq, int causal,
    int hpg, long long gstride, int kv_len, int nk, int seg, float* part) {
  attn_body<256, 256, 32>(q, k, v, o, n, ldo, oo, scale_log2, gq, causal, hpg, gstride, kv_len, nk, seg, part);
}

// The parts the segments of keys left (attn_body's seg), joined: a block a row and head, a thread a column.
extern "C" __global__ void attn_join(const float* __restrict__ part, float* __restrict__ o, int n, int hd, int segs,
    int ldo, int oo, int hpg, long long gstride) {
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (d >= hd) return;
  const float* p = part + ((long long)h * n + r) * segs * (hd + 2);
  float m = NEG_INF, l = 0.f, a = 0.f;
  for (int s = 0; s < segs; s++) m = fmaxf(m, p[(long long)s * (hd + 2)]);
  for (int s = 0; s < segs; s++) {
    const float* q = p + (long long)s * (hd + 2);
    float f = exp2f(q[0] - m);
    l += q[1] * f;
    a += q[2 + d] * f;
  }
  o[(h / hpg) * gstride + (long long)r * ldo + oo + (h % hpg) * hd + d] = a / l;
}
