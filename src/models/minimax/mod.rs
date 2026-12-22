//! MiniMax-H3-Image (the int8 "convrot" checkpoints): a Qwen3-VL-32B text encoder (its first 50 layers), a
//! diffusion transformer with a token refiner sampled in six Euler steps, and a ViT VAE decoder.
//!
//! Each step is fixed kernel for kernel: the same fused kernels with the same parameters, the same cuBLAS products and
//! attention, so a prompt and seed give the same bits.

mod bk;
pub mod sampler;
pub mod te;
pub mod vae;
