// The half and bfloat16 types and conversions the kernels use, in place of CUDA's cuda_fp16.h and cuda_bf16.h. Those
// come only with a full CUDA toolkit, and NVRTC does not have them built in, so a machine with just the CUDA libraries
// (the ones the app fetches) could not compile the kernels. Each conversion is the PTX instruction CUDA's own headers
// use for it, so the results are the same bit for bit. The engine hands this file to NVRTC as "half.h".
#pragma once

struct __align__(2) __half { unsigned short x; };
struct __align__(4) __half2 { __half x, y; };
struct __align__(2) __nv_bfloat16 { unsigned short x; };

__device__ __forceinline__ __half __float2half_rn(float f) {
  __half h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h.x) : "f"(f));
  return h;
}

__device__ __forceinline__ float __half2float(__half h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h.x));
  return f;
}

// a in the low half, b in the high half
__device__ __forceinline__ __half2 __floats2half2_rn(float a, float b) {
  __half2 r;
  r.x = __float2half_rn(a);
  r.y = __float2half_rn(b);
  return r;
}

__device__ __forceinline__ float2 __half22float2(__half2 h) {
  return make_float2(__half2float(h.x), __half2float(h.y));
}

// bfloat16 is float's top 16 bits
__device__ __forceinline__ float __bfloat162float(__nv_bfloat16 b) {
  return __uint_as_float((unsigned)b.x << 16);
}

// round to nearest even; NaN becomes the canonical 0x7fff
__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
  __nv_bfloat16 b;
#if __CUDA_ARCH__ >= 800
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b.x) : "f"(f));
#else
  unsigned u = __float_as_uint(f);
  b.x = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fffu : (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
#endif
  return b;
}
