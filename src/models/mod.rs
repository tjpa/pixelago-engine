//! Model families, each written once over the op library.

pub mod flux2;
pub mod ideogram;
pub mod krea2;
pub mod linear;
pub mod lora;
pub mod ltx;
pub mod minimax;
pub mod moss;
pub mod qi21;
pub mod qwen3;
pub mod qwen35;
pub mod seedvr2;
pub mod sound;
pub mod tiles;
pub(crate) mod vae_tiles;
pub use vae_tiles::Tiling;
pub mod wan;
pub mod zimage;

use crate::Engine;
use crate::error::Result;

/// A model whose weights the engine keeps: what the memory plan asks of every kind alike. A model's weights are
/// parked in host memory or on the GPU; the plan makes a model resident (its weights held on the GPU from one job to
/// the next) while it fits the budget, and evicts it when another needs the room. What a model computes is its own
/// (each node takes the kind it runs); this is only what the executor does without knowing which kind it holds.
pub trait Model {
    /// Holds its weights on the GPU (fetching those that are parked), until evicted.
    fn make_resident(&self, e: &Engine) -> Result<()>;
    /// Lets its weights go from the GPU (they stay parked in host memory, to be fetched again).
    fn evict(&self, e: &Engine) -> Result<()>;
}

/// `Model` for the kinds named, each by its own two methods of those names.
macro_rules! models {
    ($($kind:ty),* $(,)?) => {$(
        impl Model for $kind {
            fn make_resident(&self, e: &Engine) -> Result<()> {
                <$kind>::make_resident(self, e)
            }
            fn evict(&self, e: &Engine) -> Result<()> {
                <$kind>::evict(self, e)
            }
        }
    )*};
}

models!(
    minimax::te::TextEncoder,
    minimax::sampler::Sampler,
    minimax::vae::Vae,
    minimax::video_vae::VideoVae,
    minimax::audio_vae::AudioVae,
    minimax::latent_upscaler::LatentUpscaler,
    ltx::te::TextEncoder,
    ltx::dit::Dit,
    ltx::video_decoder::VideoDecoder,
    ltx::sound_vae::SoundVae,
    ltx::latent_upscaler::LatentUpscaler,
    moss::te::TextEncoder,
    moss::dit::Dit,
    flux2::dit::Dit,
    flux2::vae::Vae,
    qwen3::te::TextEncoder,
    qwen35::lm::Lm,
    zimage::dit::Dit,
    krea2::dit::Dit,
    ideogram::dit::Dit,
    qi21::dit::Dit,
    seedvr2::dit::Dit,
    wan::vae::Vae,
);
