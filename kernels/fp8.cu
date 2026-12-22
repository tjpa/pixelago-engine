// FP8 (e4m3) and NVFP4 weights, as quantized checkpoints store them (FLUX.2 Klein, Qwen3 "fp8mixed"): activations
// quantized to e4m3 with a fixed scale for an fp8 product, and weights expanded to bf16 for a bf16 product, rounding as
// torch's bfloat16 arithmetic does (each product rounded to nearest even).
#include "half.h"

typedef unsigned long long u64;
typedef unsigned char u8;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// An e4m3fn value (sign, 4 exponent bits biased by 7, 3 mantissa bits; no infinities, 0x7f/0xff NaN), exactly.
__device__ __forceinline__ float e4m3_value(u8 b) {
  float s = (b & 0x80) ? -1.0f : 1.0f;
  int e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return __int_as_float(0x7fc00000);
  if (e == 0) return s * (float)m * 0.001953125f;  // m / 8 * 2^-6
  return s * (1.0f + (float)m * 0.125f) * __int_as_float((e - 7 + 127) << 23);
}

// Two floats to e4m3fn, rounded to nearest even and saturated to +-448 (NaN to 0x7f): `hi` to the high byte, `lo` to
// the low. sm_89 and newer convert in hardware; older GPUs (which run no fp8 product, but compile this module for its
// bf16 expansions) the same way in software.
__device__ __forceinline__ u8 e4m3_soft(float x) {
  u8 s = signbit(x) ? 0x80 : 0;
  float a = fabsf(x);
  if (isnan(x)) return 0x7f;
  if (a >= 448.0f) return s | 0x7e;
  if (a < 0.015625f) return s | (u8)rintf(a * 512.0f);  // subnormal steps of 2^-9 (8 steps is 2^-6, code 8)
  int e;
  float m = frexpf(a, &e);  // a = m * 2^e, m in [0.5, 1)
  int r = (int)rintf((m * 2.0f - 1.0f) * 8.0f), be = e - 1 + 7;
  int code = (be << 3) + r;  // a mantissa rounding up to 8 carries into the exponent
  return s | (u8)(code > 0x7e ? 0x7e : code);
}

__device__ __forceinline__ unsigned short e4m3x2(float hi, float lo) {
#if __CUDA_ARCH__ >= 890
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
  return d;
#else
  return (unsigned short)((e4m3_soft(hi) << 8) | e4m3_soft(lo));
#endif
}

// x / scale (as x * (1 / scale)), clamped to the e4m3 range (448), rounded to nearest even: two values a thread. n even.
extern "C" __global__ void quant_e4m3(const float* x, unsigned short* q, float inv_scale, u64 pairs) {
  GRID_STRIDE(i, pairs) {
    float a = fminf(fmaxf(x[2 * i] * inv_scale, -448.0f), 448.0f);
    float b = fminf(fmaxf(x[2 * i + 1] * inv_scale, -448.0f), 448.0f);
    // (element 2i to the low byte: first in memory)
    q[i] = e4m3x2(b, a);
  }
}

// e4m3 weights to bf16: bf16(value) * bf16(scale), rounded to bf16.
extern "C" __global__ void e4m3_to_bf16(const u8* w, __nv_bfloat16* o, float scale, u64 n) {
  float s = __bfloat162float(__float2bfloat16_rn(scale));
  GRID_STRIDE(i, n) o[i] = __float2bfloat16_rn(e4m3_value(w[i]) * s);
}

// e4m3 to f32, times `scale` (for checks).
extern "C" __global__ void e4m3_to_f32(const u8* w, float* o, float scale, u64 n) {
  GRID_STRIDE(i, n) o[i] = e4m3_value(w[i]) * scale;
}

__constant__ float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// NVFP4 weights [rows, cols] to bf16: two e2m1 values a byte, the high nibble first; one e4m3 scale per 16 values,
// stored in cuBLAS's blocked layout (128 x 4 tiles of the [rows, cols / 16] scale matrix, each tile 32 x 16: row r of
// the tile at (r % 32) * 16 + (r / 32) * 4 + c); and a global scale. Rounded as torch does in bf16: scale =
// bf16(bf16(global) * bf16(block)), value = bf16(e2m1 * scale).
extern "C" __global__ void nvfp4_to_bf16(const u8* w, const u8* bscale, float global, __nv_bfloat16* o, u64 rows, u64 cols) {
  u64 n = rows * cols;
  u64 sc = cols / 16;                       // scales per row
  u64 col_tiles = (sc + 3) / 4;
  float g = __bfloat162float(__float2bfloat16_rn(global));
  GRID_STRIDE(i, n) {
    u64 r = i / cols, c = i % cols;
    u8 byte = w[i / 2];
    u8 nib = (c & 1) ? (byte & 15) : (byte >> 4);
    u64 b = c / 16;                         // the scale's column
    u64 tile = (r / 128) * col_tiles + b / 4;
    u64 rr = r % 128, cc = b % 4;
    u64 at = tile * 512 + (rr % 32) * 16 + (rr / 32) * 4 + cc;
    float s = __bfloat162float(__float2bfloat16_rn(g * __bfloat162float(__float2bfloat16_rn(e4m3_value(bscale[at])))));
    o[i] = __float2bfloat16_rn(E2M1[nib] * s);
  }
}

// e2m1 code (0..7) for |v| <= 6, rounded to nearest, ties to the even code (torch's _f32_to_floatx_unpacked)
__device__ __forceinline__ unsigned e2m1_code(float v) {
  if (v <= 0.25f) return 0;
  if (v < 0.75f) return 1;
  if (v <= 1.25f) return 2;
  if (v < 1.75f) return 3;
  if (v <= 2.5f) return 4;
  if (v < 3.5f) return 5;
  if (v <= 5.0f) return 6;
  return 7;
}

// Activations [rows, cols] (F32) to NVFP4 with a per-tensor scale g (a layer's input_scale): per 16 values,
// s = e4m3(min(amax / 6 / g, 448)), the values x / (g * s) clamped to +-6 and rounded to e2m1, two a byte (the high
// nibble first, as the weights are stored); s at its place in cuBLAS's blocked layout (`sc`, zeroed beforehand: its
// padding rows stay 0). One thread a block of 16.
// One block of 16 values `v` (block `b` of row `r`) to NVFP4 with per-tensor scale g: its scale s = e4m3(min(amax / 6 /
// g, 448)) into the blocked layout `sc` (col_tiles 4-wide tiles a row of tiles), the values x / (g * s) clamped to +-6
// and rounded to e2m1, two a byte (the high nibble first) into qr[0..8].
__device__ __forceinline__ void nvfp4_block(const float* v, float g, u8* qr, u8* sc, u64 r, u64 b, u64 col_tiles) {
  float amax = 0.f;
  for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
  float s = fminf(amax / 6.0f / g, 448.0f);
  u8 s8 = (u8)(e4m3x2(0.0f, s) & 0xff);
  float total = g * e4m3_value(s8);
  for (int j = 0; j < 8; j++) {
    unsigned n2[2];
    for (int t = 0; t < 2; t++) {
      float d = total == 0.f ? 0.f : fminf(fmaxf(v[2 * j + t] / total, -6.f), 6.f);
      n2[t] = e2m1_code(fabsf(d)) | (d < 0.f ? 8u : 0u);
    }
    qr[j] = (u8)((n2[0] << 4) | n2[1]);
  }
  u64 tile = (r / 128) * col_tiles + b / 4, rr = r % 128;
  sc[tile * 512 + (rr % 32) * 16 + (rr / 32) * 4 + b % 4] = s8;
}

// Activations [rows, cols] (F32) to NVFP4 with a per-tensor scale g (a layer's input_scale): per 16 values,
// s = e4m3(min(amax / 6 / g, 448)), the values x / (g * s) clamped to +-6 and rounded to e2m1, two a byte (the high
// nibble first, as the weights are stored); s at its place in cuBLAS's blocked layout (`sc`, zeroed beforehand: its
// padding rows stay 0). One thread a block of 16.
extern "C" __global__ void quant_nvfp4(const float* x, u8* q, u8* sc, float g, u64 rows, u64 cols) {
  u64 per = cols / 16, col_tiles = (per + 3) / 4;
  GRID_STRIDE(i, rows * per) {
    u64 r = i / per, b = i % per;
    const float* xr = x + r * cols + b * 16;
    float v[16];
    for (int j = 0; j < 16; j++) v[j] = xr[j];
    nvfp4_block(v, g, q + r * (cols / 2) + b * 8, sc, r, b, col_tiles);
  }
}

// m[0] = max(m[0], |x|) over n values, as their bits (a non-negative float's bits order as the float); m zeroed first
extern "C" __global__ void absmax_f32(const float* x, unsigned* m, u64 n) {
  unsigned best = 0u;
  GRID_STRIDE(i, n) best = max(best, __float_as_uint(fabsf(x[i])));
  for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
  if ((threadIdx.x & 31) == 0) atomicMax(m, best);
}

// A dynamic input scale, for a quantized layer whose file has none: from max |x| (absmax_f32's bits in m),
// s[0] = max(amax / div, the smallest normal) (div: 448 for e4m3, 6 x 448 for NVFP4), s[1] = s[0] * w (the product's
// alpha: w the weight's per-tensor scale), s[2] = 0 (its beta: cuBLASLt reads both from the device).
extern "C" __global__ void dyn_scale(const unsigned* m, float* s, float div, float w) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float v = fmaxf(__uint_as_float(m[0]) / div, 1.17549435e-38f);
    s[0] = v;
    s[1] = v * w;
    s[2] = 0.f;
  }
}

// quant_e4m3 with its scale read from the device (dyn_scale's s[0])
extern "C" __global__ void quant_e4m3_dev(const float* x, unsigned short* q, const float* s, u64 pairs) {
  float inv_scale = 1.f / s[0];
  GRID_STRIDE(i, pairs) {
    float a = fminf(fmaxf(x[2 * i] * inv_scale, -448.0f), 448.0f);
    float b = fminf(fmaxf(x[2 * i + 1] * inv_scale, -448.0f), 448.0f);
    q[i] = e4m3x2(b, a);
  }
}

// quant_nvfp4 with its per-tensor scale read from the device (dyn_scale's s[0])
extern "C" __global__ void quant_nvfp4_dev(const float* x, u8* q, u8* sc, const float* s, u64 rows, u64 cols) {
  float g = s[0];
  u64 per = cols / 16, col_tiles = (per + 3) / 4;
  GRID_STRIDE(i, rows * per) {
    u64 r = i / per, b = i % per;
    const float* xr = x + r * cols + b * 16;
    float v[16];
    for (int j = 0; j < 16; j++) v[j] = xr[j];
    nvfp4_block(v, g, q + r * (cols / 2) + b * 8, sc, r, b, col_tiles);
  }
}
