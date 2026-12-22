//! Z-Image (Tongyi-MAI): its DiT and sampling; the text encoder is Qwen3 4B (models::qwen3, `Use::ZImage`), the
//! latents FLUX.1's (flux2::vae, ae.safetensors).
pub mod dit;
pub mod sampler;
