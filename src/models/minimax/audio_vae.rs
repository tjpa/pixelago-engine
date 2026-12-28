//! The audio VAE's decoder (minimax_h3_audio_vae): 40 latent frames of 32 channels a second to 32,000 samples, an ear
//! at a time. A projection, then a vocoder of seven stages (5, 5, 2, 2, 2, 2, 2 times the rate). In F32: the whole decoder
//! is 0.3 GB.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::models::sound::{Conv, Names, Vocoder, channels};
use crate::safetensors::Checkpoint;
use crate::tensor::Tensor;

pub const RATE: u32 = 32_000;
const STAGES: [(usize, usize); 7] = [(5, 9), (5, 9), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)];
const NAMES: Names = Names {
    up: |s| format!("{s}.0"),
    snake: |l, k| format!("activations.{}", 2 * l + k),
    last: "activation_post",
};

/// The decoder, its weights in host memory: they are small, and go to the GPU for a decode only.
pub struct AudioVae {
    /// its file, for the encoder (`audio_encoder`), which is loaded when a sound is to be encoded
    pub path: std::path::PathBuf,
    mean: Vec<f32>,
    std: Vec<f32>,
    project: Conv,
    vocoder: Vocoder,
}

impl AudioVae {
    /// (its weights stay in host memory, each layer's on the GPU while it runs: nothing to hold there)
    pub fn make_resident(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn evict(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<AudioVae> {
        let ck = Checkpoint::open(path)?;
        let shape = &ck.get("decoder.conv_pre.weight")?.shape;
        ensure!(shape.len() == 3, "decoder.conv_pre.weight is {shape:?}");
        Ok(AudioVae {
            path: ck.path.clone(),
            mean: channels(&ck, "latents_mean", 32)?,
            std: channels(&ck, "latents_std", 32)?,
            project: Conv::load(&ck, "dec_in_proj", [shape[1], 32, 1], 1, false, true)?,
            vocoder: Vocoder::load(&ck, "decoder", &NAMES, &STAGES, 1)?,
        })
    }

    /// Decodes a [32, ears, frames] latent: each ear's samples, 800 a latent frame, in -1 .. 1.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<Vec<Vec<f32>>> {
        let [ch, ears, len] = lat.shape.dims3("audio latent")?;
        ensure!(
            ch == 32 && len > 0,
            "an audio latent of {:?}, expected [32, ears, frames]",
            lat.shape
        );
        let z = lat.to_f32()?;
        (0..ears).map(|ear| self.ear(e, &z, [ears, len], ear)).collect()
    }

    fn ear(&self, e: &Engine, z: &[f32], [ears, len]: [usize; 2], ear: usize) -> Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(len * 32);
        for t in 0..len {
            rows.extend((0..32).map(|c| z[(c * ears + ear) * len + t] * self.std[c] + self.mean[c]));
        }
        let x = Tensor::from_f32(&e.dev, [len, 32], &rows)?;
        let v = self.vocoder.run(e, &self.project.run(e, &x)?)?.to_f32()?;
        Ok(v.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect())
    }
}
