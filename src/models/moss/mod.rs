//! MOSS-Image: the DiT (and, next, the Qwen3.5 text encoder); its VAE is FLUX.2's (models::flux2).

pub mod dit;
pub mod lora;
pub mod sampler;
pub mod te;

/// The 256-wide Hadamard rotation of each 256-value chunk (h4 (x) h4 (x) h4 (x) h4 / 16, as kernels/fx_kernels.cu
/// applies it); it is its own inverse.
pub fn hadamard(row: &mut [f32]) {
    for chunk in row.chunks_mut(256) {
        for st in 0..4 {
            let stride = 1 << (2 * st);
            for g in 0..64 {
                let (low, high) = (g % stride, g / stride);
                let b = high * stride * 4 + low;
                let (a0, a1, a2, a3) = (
                    chunk[b],
                    chunk[b + stride],
                    chunk[b + 2 * stride],
                    chunk[b + 3 * stride],
                );
                chunk[b] = a0 + a1 + a2 - a3;
                chunk[b + stride] = a0 + a1 - a2 + a3;
                chunk[b + 2 * stride] = a0 - a1 + a2 + a3;
                chunk[b + 3 * stride] = a1 + a2 + a3 - a0;
            }
        }
        for v in chunk.iter_mut() {
            *v *= 0.0625;
        }
    }
}
