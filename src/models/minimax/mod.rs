//! MiniMax-H3: a Qwen3-VL-32B text encoder (its first 50 layers) and a diffusion transformer with a token refiner,
//! which comes as an image model (sampled in six Euler steps, with a ViT VAE decoder) and as a video model that makes
//! the picture and its sound together (video.rs; decoded by video_vae.rs and audio_vae.rs).
//!
//! Each step of the image model is fixed kernel for kernel: the same fused kernels with the same parameters, the same cuBLAS products and
//! attention, so a prompt and seed give the same bits.

use crate::device::KernelSource;

pub mod audio_encoder;
pub mod audio_vae;
mod bk;
pub mod frame_encoder;
pub mod latent_upscaler;
pub mod sampler;
pub mod te;
pub mod vae;
pub mod video;
pub mod video_vae;

/// The video model's own kernels.
pub(crate) static H3V: KernelSource = KernelSource {
    name: "h3v",
    src: include_str!("../../../kernels/h3v.cu"),
    no_fma: false,
};
