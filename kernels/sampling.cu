// Sampling's element-wise steps (src/sampling/solvers.rs). A prediction is the model's velocity for the prompt (vc)
// and for the negative prompt (vu, null: none), guided as v = vu + cfg (vc - vu); its denoised estimate is x - sigma v.
typedef long long i64;

#define GRID_STRIDE(i, n) for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (i64)gridDim.x * blockDim.x)

// Euler on the velocity: x += dt v
extern "C" __global__ void euler_step(float* x, const float* vc, const float* vu, float cfg, float dt, i64 n) {
  GRID_STRIDE(i, n) {
    float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
    x[i] += dt * v;
  }
}

// The denoised estimate: o = x - sigma v
extern "C" __global__ void denoised(const float* x, const float* vc, const float* vu, float cfg, float sigma, float* o, i64 n) {
  GRID_STRIDE(i, n) {
    float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
    o[i] = x[i] - sigma * v;
  }
}

// o = c0 t0 + c1 t1 + ... (up to 6 terms; a null tensor ends the list); o may be one of the t
extern "C" __global__ void lincomb(float* o, const float* t0, const float* t1, const float* t2, const float* t3,
                                   const float* t4, const float* t5, float c0, float c1, float c2, float c3, float c4,
                                   float c5, i64 n) {
  GRID_STRIDE(i, n) {
    float s = c0 * t0[i];
    if (t1) s += c1 * t1[i];
    if (t2) s += c2 * t2[i];
    if (t3) s += c3 * t3[i];
    if (t4) s += c4 * t4[i];
    if (t5) s += c5 * t5[i];
    o[i] = s;
  }
}

// One ER-SDE-Solver-3 step (coefficients from solvers::er_sde): c = [sigma, cfg, x scale, denoised scale, stage-2
// scale, 1 / (lambda - lambda_prev), stage-3 scale, 2 / (lambda - lambda_prev2), noise scale];
// od and odd keep the last denoised estimate and its difference quotient.
extern "C" __global__ void er_sde_step(float* x, const float* vc, const float* vu, float* od, float* odd, const float* noise,
                                       const float* c, int stage, int last, i64 n) {
  float sigma = c[0], cfg = c[1];
  GRID_STRIDE(i, n) {
    float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
    float xi = x[i], den = xi - sigma * v;
    if (last) {
      x[i] = den;
    } else {
      float y = c[2] * xi + c[3] * den;
      if (stage >= 2) {
        float dd = (den - od[i]) * c[5];
        y += c[4] * dd;
        if (stage >= 3) y += c[6] * ((dd - odd[i]) * c[7]);
        odd[i] = dd;
      }
      if (noise) y += c[8] * noise[i];
      x[i] = y;
    }
    od[i] = den;
  }
}

// Inpainting (sampling::solvers::Inpaint): `m` is the latent's mask, a value a cell (1: sampled, 0: kept), `plane`
// cells; every channel of a cell takes its value. `l` is the latent kept and `nz` the noise sampling started from.

// The latent the model sees at sigma s: x where sampled, the kept latent noised to s elsewhere.
extern "C" __global__ void inpaint_in(float* o, const float* x, const float* nz, const float* l, const float* m, float s,
                                      i64 plane, i64 n) {
  GRID_STRIDE(i, n) {
    float k = m[i % plane];
    float kept = s * nz[i] + (1.0f - s) * l[i];
    o[i] = x[i] * k + kept * (1.0f - k);
  }
}

// The velocity from x toward the denoised estimate with the kept latent outside the mask: the model's guided velocity
// (vu + cfg (vc - vu), or vc) at `xin` (inpaint_in's latent) gives the estimate xin - s v; the cells kept take l; the
// velocity is (x - estimate) / s.
extern "C" __global__ void inpaint_out(float* o, const float* x, const float* xin, const float* vc, const float* vu,
                                       float cfg, const float* l, const float* m, float s, i64 plane, i64 n) {
  GRID_STRIDE(i, n) {
    float k = m[i % plane];
    float v = vu ? vu[i] + cfg * (vc[i] - vu[i]) : vc[i];
    float d = (xin[i] - s * v) * k + l[i] * (1.0f - k);
    o[i] = (x[i] - d) / s;
  }
}
