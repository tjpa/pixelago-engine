//! LTX-2.5: a video model that makes the picture and its sound together. Its text encoder is a Gemma 4 12B of its own
//! (te.rs), its diffusion model dit.rs. Its video VAE is a decoder (video_decoder.rs) and an encoder of pictures
//! (frame_encoder.rs); its sound VAE is a decoder (sound_vae.rs) and an encoder (sound_encoder.rs). A video is made at
//! half its size (sampler.rs), upscaled as a latent (latent_upscaler.rs), and sampled again for a few steps. How long it lasts can be
//! left to a small model of its own (duration.rs).

pub mod dit;
pub mod duration;
pub mod frame_encoder;
pub mod latent_upscaler;
mod preview;
pub mod sampler;
pub mod sound_encoder;
pub mod sound_vae;
pub mod te;
pub mod video_decoder;
