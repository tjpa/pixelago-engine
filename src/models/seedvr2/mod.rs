//! SeedVR2 (3B and 7B): a one-step restorer that upscales a picture. The picture, scaled to the size wanted and padded
//! to multiples of 16, is encoded with its VAE (models::flux2::vae, SeedVR2's variant); the diffusion model (`dit`)
//! takes that latent as its condition and goes from noise to the restored latent in one step; the decoded picture is
//! cut back to the scaled size and its colours matched to the scaled picture's (`color`).
pub mod color;
pub mod dit;
pub mod sampler;

use crate::tensor::Tensor;

/// What the diffusion model is conditioned on: the picture's latent and a channel of ones ([17, h, w] F32), and the
/// fixed text the checkpoint carries (the prompt's or the negative prompt's).
pub struct Cond {
    pub cond: Tensor,
    pub text: Tensor,
}
