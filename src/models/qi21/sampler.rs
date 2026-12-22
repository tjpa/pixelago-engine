//! Sampling for Qwen-Image 2.1, with its default settings: the base model with the flux shift 0.69, euler and the
//! simple scheduler over 25 steps; Turbo with euler over eight hand-set sigmas (the `turbo` schedule). Any of the
//! shared samplers and schedules (crate::sampling) runs. Classifier-free guidance with a negative prompt (none at CFG
//! 1, the defaults': one model call a step). Each prompt's text runs through the model once (`Dit::prefix`), and every
//! step attends to its cached keys and values. The starting noise is torch.randn for the seed, over its latents (64
//! channels at /16).

use std::cell::RefCell;

use crate::Engine;
use crate::error::Result;
use crate::launch::{arg, blocks_for, launch};
use crate::models::moss::sampler::Preview;
use crate::models::qi21::dit::{CH, Dit, QI21};
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

/// Qwen-Image 2.1's sampling table (the flux shift, at 0.69).
pub const SAMPLING: ModelSampling = ModelSampling::Flux { shift: 0.69 };

/// Pixels a latent cell covers along a side.
pub const DOWNSCALE: usize = 16;

/// Turbo's hand-set sigmas: eight steps.
pub const TURBO: [f32; 9] = [
    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
];

/// The `turbo` schedule for `steps` steps: Turbo's eight sigmas at 8, otherwise read off them evenly (linearly
/// between two of them), so the curve keeps its shape.
pub fn turbo_sigmas(steps: usize) -> Vec<f32> {
    if steps == TURBO.len() - 1 || steps == 0 {
        return TURBO.to_vec();
    }
    let last = (TURBO.len() - 1) as f64;
    (0..=steps)
        .map(|i| {
            let at = i as f64 * last / steps as f64;
            let (k, f) = (at.floor() as usize, at.fract());
            let next = TURBO[(k + 1).min(TURBO.len() - 1)] as f64;
            (TURBO[k] as f64 * (1.0 - f) + next * f) as f32
        })
        .collect()
}

/// The starting noise for a latent of h x w cells (the image's sides / 16): torch.randn for the seed.
pub fn noise(e: &Engine, h: usize, w: usize, seed: u32) -> Result<Tensor> {
    Tensor::from_f32(&e.dev, [CH, h, w], &crate::torch_rng::randn(seed as u64, CH * h * w))
}

/// er_sde's noise after step `step`, from the job's seed (the engine's: a stream a step).
pub fn step_noise(e: &Engine, x: &Tensor, seed: u32, step: usize) -> Result<Tensor> {
    let [_, h, w] = x.shape.dims3("latent")?;
    noise(e, h, w, seed ^ (0x9E37_79B9u32.wrapping_mul(step as u32 + 1)))
}

/// The preview of the denoised estimate x - sigma * v (v guided from `vc` and `vu`): a latent preview, a pixel
/// a latent cell.
pub fn preview(e: &Engine, x: &Tensor, vc: &Tensor, vu: Option<&Tensor>, cfg: f32, sigma: f32) -> Result<Preview> {
    let [_, h, w] = x.shape.dims3("latent")?;
    let out = Tensor::alloc(&e.dev, crate::tensor::DType::I8, [h, w, 3])?;
    let f = e.dev.function(&QI21, "qi_preview")?;
    let (xp, cp, up, op, hh, ww) = (
        x.ptr(),
        vc.ptr(),
        vu.map_or(0, |t| t.ptr()),
        out.ptr(),
        h as i32,
        w as i32,
    );
    launch(
        &e.dev,
        &f,
        (blocks_for(h * w), 1, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&cp),
            arg(&up),
            arg(&cfg),
            arg(&sigma),
            arg(&op),
            arg(&hh),
            arg(&ww),
        ],
    )?;
    Ok(Preview {
        w: w as u32,
        h: h as u32,
        rgb: out.to_bytes()?,
    })
}

/// The guidance for a sampling: the prompt's and the negative prompt's conditionings, and the CFG scale (1: no
/// negative pass).
pub struct Guidance<'a> {
    pub cond: &'a super::Cond,
    pub uncond: Option<&'a super::Cond>,
    pub sampling: ModelSampling,
    pub cfg: f32,
    pub preview: bool,
    /// inpainting: the latent kept outside a mask (none: everything sampled)
    pub inpaint: Option<&'a solvers::Inpaint>,
}

/// Samples from `x` (the starting latent, noise times the first sigma), in place, with `kind` over `sigmas`. `noise(step)`
/// gives er_sde's noise; `each(step, steps, x, preview)` is called after every step (from 1; with the preview of the
/// step's model call when `g.preview`), and an error from it ends sampling.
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
    let [_, lh, lw] = x.shape.dims3("latent")?;
    let prefix = |c: &super::Cond| dit.prefix_with(e, &c.ctx, &c.refs, &c.slots, (lh, lw), &mut |_, _| Ok(()));
    let pc = prefix(g.cond)?;
    let pu = match g.uncond {
        Some(u) if g.cfg != 1.0 => Some(prefix(u)?),
        _ => None,
    };
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        let vc = dit.forward(e, x, s, &pc)?;
        let vu = match &pu {
            Some(p) => Some(dit.forward(e, x, s, p)?),
            None => None,
        };
        if g.preview {
            *last.borrow_mut() = Some(preview(e, x, &vc, vu.as_ref(), g.cfg, s)?);
        }
        Ok(Pred { vc, vu, cfg: g.cfg })
    };
    solvers::sample(
        e,
        kind,
        &g.sampling,
        x,
        sigmas,
        g.inpaint,
        &mut model,
        &mut noise,
        &mut |k, n, x| each(k, n, x, last.borrow_mut().take()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::schedule::schedule;

    /// The base model's schedule is the recorded one (simple over 25 steps at shift 0.69), and `turbo` at 8 steps is
    /// Turbo's sigmas, its curve kept at other counts.
    #[test]
    fn the_schedules_are_the_recorded_ones() {
        let got = schedule("simple", &SAMPLING, 25, 0).unwrap();
        for (k, want) in [(1, 0.979_528_8f32), (12, 0.683_530_15), (24, 0.076_699_9)] {
            assert!((got[k] - want).abs() < 2e-6, "{k}: {} against {want}", got[k]);
        }
        assert_eq!(schedule("turbo", &SAMPLING, 8, 0).unwrap(), TURBO.to_vec());
        let four = turbo_sigmas(4);
        assert_eq!(four, vec![1.0, 0.95418, 0.89508, 0.704534, 0.0]);
        let twelve = turbo_sigmas(12);
        assert_eq!((twelve.len(), twelve[0], twelve[12]), (13, 1.0, 0.0));
        assert!(twelve.windows(2).all(|p| p[0] > p[1]));
    }
}
