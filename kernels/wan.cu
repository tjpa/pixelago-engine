// The Wan 2.1 VAE's decoder (models/wan/vae.rs): its RMS norm over channels; and the Wan 2.2 layout's DupUp shortcut,
// as Qwen-Image 2.1's VAE has it.

typedef unsigned long long u64;

#define GRID_STRIDE(i, n) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (u64)gridDim.x * blockDim.x)

// o[c][p] = x[c][p] / max(|x[:, p]|, 1e-12) * sqrt(C) * g[c], then SiLU when `silu`; x [C][P] (P pixels). One thread a
// pixel: the channels it reads are P apart, so a warp's reads of one channel are adjacent.
extern "C" __global__ void wan_rms_ch(const float* x, const float* g, float* o, int C, u64 P, int silu) {
  for (u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x; p < P; p += (u64)gridDim.x * blockDim.x) {
    float s = 0.f;
    for (int c = 0; c < C; c++) {
      float v = x[(u64)c * P + p];
      s += v * v;
    }
    float r = sqrtf((float)C) / fmaxf(sqrtf(s), 1e-12f);
    for (int c = 0; c < C; c++) {
      float v = x[(u64)c * P + p] * r * g[c];
      o[(u64)c * P + p] = silu ? v / (1.f + expf(-v)) : v;
    }
  }
}

// The Wan 2.2 encoder's AvgDown shortcut, added: o [OC][H/fs][W/fs] += the mean of g = IC * ft * fs * fs / OC values,
// output channel oc's k = oc * g .. oc * g + g, each value k at input channel k / F (F = ft * fs * fs), its time slot
// a = (k % F) / (fs * fs) and pixel (fy, fx) in its fs x fs cell; with ft 2 a picture is one frame after a zero frame
// padded in front, so slot 0 is zero.
extern "C" __global__ void wan_avgdown_add(const float* x, float* o, int OC, int H, int W, int ft, int fs, int g) {
  const int Ho = H / fs, Wo = W / fs, F = ft * fs * fs;
  GRID_STRIDE(i, (u64)OC * Ho * Wo) {
    int oc = i / ((u64)Ho * Wo), y = (i / Wo) % Ho, xx = i % Wo;
    float sum = 0.0f;
    for (int j = 0; j < g; j++) {
      int k = oc * g + j, c = k / F, r = k % F, a = r / (fs * fs), fy = (r % (fs * fs)) / fs, fx = r % fs;
      if (ft == 2 && a == 0) continue;
      sum += x[((long long)c * H + y * fs + fy) * W + xx * fs + fx];
    }
    o[i] += sum / (float)g;
  }
}

// The Wan 2.2 decoder's DupUp shortcut, added: o [OC][2H][2W] += x [IC][H][W] repeated, each output channel's 2 x 2
// pixels from the input channel (((oc * ft + ft - 1) * 2 + py) * 2 + px) / rep (rep = OC * ft * 4 / IC; ft 2 when the
// block also upsamples in time, of which one frame's last slice is kept).
extern "C" __global__ void wan_dupup_add(const float* x, float* o, int OC, int H, int W, int ft, int rep) {
  const int H2 = 2 * H, W2 = 2 * W;
  GRID_STRIDE(i, (u64)OC * H2 * W2) {
    int oc = i / ((u64)H2 * W2), y = (i / W2) % H2, xx = i % W2;
    int j = ((oc * ft + ft - 1) * 2 + (y & 1)) * 2 + (xx & 1);
    o[i] += x[((long long)(j / rep) * H + (y >> 1)) * W + (xx >> 1)];
  }
}
