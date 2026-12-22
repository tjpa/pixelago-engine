// Z-Image's NVFP4 blocks, fused (models/zimage/dit.rs; compiled after fp8.cu and zimage.cu, whose helpers they use:
// nvfp4_block, block_sum). The same arithmetic as the unfused path (zi_rms_mod or zi_silu_mul, then quant_nvfp4),
// without the F32 round trip between: the quantized input of a linear multiplied in fp4.
//   zf4_nq    RMSNorm (times 1 + scale, or plain), quantized to NVFP4 (one block of 256 threads a row)
//   zf4_swiq  silu(c1) * c3, quantized to NVFP4 (the FFN's w2 input; one thread a block of 16)

// x row -> RMSNorm(x) * w (* (1 + scale)) -> NVFP4 with per-tensor scale g: q [rows, d / 2], sc blocked (zeroed first)
extern "C" __global__ void __launch_bounds__(256) zf4_nq(const float* x, const float* w, const float* scale, u8* q, u8* sc,
                                                         float g, int d, float eps) {
  __shared__ float sh[9];
  const u64 r = blockIdx.x;
  const float* xr = x + r * d;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) s += xr[c] * xr[c];
  float inv = rsqrtf(block_sum(s, sh) / d + eps);
  const u64 per = d / 16, col_tiles = (per + 3) / 4;
  for (u64 b = threadIdx.x; b < per; b += 256) {
    float v[16];
    for (int j = 0; j < 16; j++) {
      int c = b * 16 + j;
      float t = xr[c] * inv * w[c];
      v[j] = scale ? t * (1.f + scale[c]) : t;
    }
    nvfp4_block(v, g, q + r * (d / 2) + b * 8, sc, r, b, col_tiles);
  }
}

// c1 = silu(c1) * c3 over [rows, cols] (F32), quantized to NVFP4 with per-tensor scale g (sc zeroed first)
extern "C" __global__ void zf4_swiq(const float* c1, const float* c3, u8* q, u8* sc, float g, u64 rows, u64 cols) {
  u64 per = cols / 16, col_tiles = (per + 3) / 4;
  GRID_STRIDE(i, rows * per) {
    u64 r = i / per, b = i % per;
    const float* ar = c1 + r * cols + b * 16;
    const float* br = c3 + r * cols + b * 16;
    float v[16];
    for (int j = 0; j < 16; j++) {
      float a = ar[j];
      v[j] = a / (1.f + __expf(-a)) * br[j];
    }
    nvfp4_block(v, g, q + r * (cols / 2) + b * 8, sc, r, b, col_tiles);
  }
}

// The same three steps reading the fp4 products as bf16 (matmul_nvfp4_to's BF16 output).

// c1 = silu(c1) * c3 (bf16), quantized to NVFP4 with per-tensor scale g (sc zeroed first)
extern "C" __global__ void zf4_swiq_b(const __nv_bfloat16* c1, const __nv_bfloat16* c3, u8* q, u8* sc, float g, u64 rows,
                                      u64 cols) {
  u64 per = cols / 16, col_tiles = (per + 3) / 4;
  GRID_STRIDE(i, rows * per) {
    u64 r = i / per, b = i % per;
    const __nv_bfloat16* ar = c1 + r * cols + b * 16;
    const __nv_bfloat16* br = c3 + r * cols + b * 16;
    float v[16];
    for (int j = 0; j < 16; j++) {
      float a = __bfloat162float(ar[j]);
      v[j] = a / (1.f + __expf(-a)) * __bfloat162float(br[j]);
    }
    nvfp4_block(v, g, q + r * (cols / 2) + b * 8, sc, r, b, col_tiles);
  }
}

// zi_gate_add with y bf16: x += tanh(gate) * RMSNorm(y * ys) * w
extern "C" __global__ void __launch_bounds__(256) zf4_gate_add(float* x, const __nv_bfloat16* y, const float* w,
                                                               const float* gate, int d, float eps, const unsigned* m) {
  __shared__ float sh[9];
  const __nv_bfloat16* yr = y + (long long)blockIdx.x * d;
  float* xr = x + (long long)blockIdx.x * d;
  float ys = m ? v_scale(m) : 1.f;
  float s = 0.f;
  for (int c = threadIdx.x; c < d; c += 256) { float t = __bfloat162float(yr[c]) * ys; s += t * t; }
  float r = rsqrtf(block_sum(s, sh) / d + eps);
  for (int c = threadIdx.x; c < d; c += 256) {
    float v = __bfloat162float(yr[c]) * ys * r * w[c];
    xr[c] += gate ? tanhf(gate[c]) * v : v;
  }
}

// flux2.cu's qk_rope with src bf16: one head of one row, RMS-normalized (w null: none), RoPE (pe null: none), to
// o[head][row_off + r][0..128]. One block (64 threads, a pair each) a (row, head).
extern "C" __global__ void zf4_qk(const __nv_bfloat16* src, long long ld, int col, const float* w, float eps,
                                  const float* pe, float* o, int n_all, int row_off) {
  __shared__ float sh[2];
  int r = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const __nv_bfloat16* x = src + (long long)r * ld + col + h * 128;
  float a = __bfloat162float(x[2 * j]), b = __bfloat162float(x[2 * j + 1]);
  if (w) {
    float ss = a * a + b * b;
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((j & 31) == 0) sh[j >> 5] = ss;
    __syncthreads();
    float rms = rsqrtf((sh[0] + sh[1]) / 128.f + eps);
    a = a * rms * w[2 * j];
    b = b * rms * w[2 * j + 1];
  }
  if (pe) {
    const float* p = pe + ((long long)(row_off + r) * 64 + j) * 2;
    float c = p[0], s = p[1];
    float a2 = c * a - s * b, b2 = s * a + c * b;
    a = a2; b = b2;
  }
  float* out = o + ((long long)h * n_all + row_off + r) * 128;
  out[2 * j] = a;
  out[2 * j + 1] = b;
}
