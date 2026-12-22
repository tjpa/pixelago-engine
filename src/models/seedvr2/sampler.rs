//! Sampling for SeedVR2: a discrete flow (shift 1, the timestep sigma * 1000), as one step of euler with the simple
//! scheduler restores a picture (the denoised estimate from pure noise). Any of the shared samplers and schedules
//! (crate::sampling) runs, with classifier-free guidance against the checkpoint's negative text above CFG 1. The
//! starting noise is torch.randn for the seed, over its latents (16 channels at /8).

use crate::Engine;
use crate::error::Result;
use crate::models::moss::sampler::Preview;
use crate::models::seedvr2::Cond;
use crate::models::seedvr2::dit::Dit;
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

/// SeedVR2's sampling table.
pub const SAMPLING: ModelSampling = ModelSampling::DiscreteFlow {
    shift: 1.0,
    multiplier: 1000.0,
};

/// Pixels a latent cell covers along a side.
pub const DOWNSCALE: usize = 8;

/// Latent channels.
pub const CH: usize = 16;

/// The starting noise for a latent of h x w cells: torch.randn for the seed.
pub fn noise(e: &Engine, h: usize, w: usize, seed: u32) -> Result<Tensor> {
    Tensor::from_f32(&e.dev, [CH, h, w], &crate::torch_rng::randn(seed as u64, CH * h * w))
}

/// er_sde's noise after step `step`, from the job's seed (the engine's: a stream a step).
pub fn step_noise(e: &Engine, x: &Tensor, seed: u32, step: usize) -> Result<Tensor> {
    let [_, h, w] = x.shape.dims3("latent")?;
    noise(e, h, w, seed ^ (0x9E37_79B9u32.wrapping_mul(step as u32 + 1)))
}

/// The guidance for a sampling: the conditionings (the negative's used above CFG 1) and the CFG scale.
pub struct Guidance<'a> {
    pub cond: &'a Cond,
    pub uncond: Option<&'a Cond>,
    pub cfg: f32,
    /// inpainting: the latent kept outside a mask (none: everything sampled)
    pub inpaint: Option<&'a solvers::Inpaint>,
}

/// Samples from `x` (the starting latent, noise times the first sigma), in place, with `kind` over `sigmas`.
/// `noise(step)` gives er_sde's noise; `each(step, steps, x, preview)` is called after every step (from 1; no
/// preview), and an error from it ends sampling.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    dit: &Dit,
    kind: Sampler,
    g: &Guidance,
    x: &Tensor,
    sigmas: &[f32],
    mut noise: impl FnMut(usize) -> Result<Tensor>,
    mut each: impl FnMut(usize, usize, &Tensor, Option<Preview>) -> Result<()>,
) -> Result<()> {
    let uncond = g.uncond.filter(|_| g.cfg != 1.0);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        let vc = dit.forward(e, x, s, g.cond)?;
        let vu = match uncond {
            Some(u) => Some(dit.forward(e, x, s, u)?),
            None => None,
        };
        Ok(Pred { vc, vu, cfg: g.cfg })
    };
    solvers::sample(
        e,
        kind,
        &SAMPLING,
        x,
        sigmas,
        g.inpaint,
        &mut model,
        &mut noise,
        &mut |k, n, x| each(k, n, x, None),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::schedule::schedule;

    /// One step of the simple schedule goes from 1 to 0: the denoised estimate from pure noise.
    #[test]
    fn one_step_is_the_whole_way() {
        assert_eq!(schedule("simple", &SAMPLING, 1, 0).unwrap(), vec![1.0, 0.0]);
    }
}
