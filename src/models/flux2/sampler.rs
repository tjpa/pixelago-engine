//! Sampling for FLUX.2 Klein: by default FLUX.2's own schedule (shifted by an empirical mu from the image's token count
//! and the step count) and Euler; or any of the shared samplers and schedules (crate::sampling, over Klein's Flux
//! sampling table, shift 2.02). Classifier-free guidance with a negative
//! prompt (none at CFG 1: one model call a step), the prompt and the negative in one DiT pass. The starting noise and
//! the previews are FLUX.2 latents' (shared with MOSS-Image: moss::sampler::{noise, preview}).

use std::cell::RefCell;

use crate::Engine;
use crate::error::Result;
use crate::models::flux2::dit::{Cond, Dit};
use crate::models::moss::sampler::{Preview, preview};
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

/// Klein's sampling table (Flux shift 2.02).
pub const SAMPLING: ModelSampling = ModelSampling::Flux { shift: 2.02 };

/// FLUX.2's empirical mu: the schedule's shift for an image of `seq` tokens (pixels / 256) and `steps`.
fn mu(seq: usize, steps: usize) -> f64 {
    let (a1, b1) = (8.73809524e-05, 1.89833333);
    let (a2, b2) = (0.00016927, 0.45666666);
    let s = seq as f64;
    if seq > 4300 {
        return a2 * s + b2;
    }
    let (m200, m10) = (a2 * s + b2, a1 * s + b1);
    let a = (m200 - m10) / 190.0;
    let b = m200 - 200.0 * a;
    a * steps as f64 + b
}

/// FLUX.2's sigmas for `steps` at width x height pixels: e^mu / (e^mu + 1/t - 1) for t from 1 to 0 in `steps`
/// equal parts, in f32 as torch computes it (the last is 0).
pub fn sigmas(steps: usize, width: usize, height: usize) -> Vec<f32> {
    let seq = ((width * height) as f64 / 256.0).round() as usize;
    let em = mu(seq, steps).exp() as f32;
    (0..=steps)
        .map(|i| {
            let t = 1.0f32 - i as f32 / steps as f32;
            if t <= 0.0 { 0.0 } else { em / (em + (1.0 / t - 1.0)) }
        })
        .collect()
}

/// The guidance for a sampling: the prompt's and the negative prompt's conditioning (text states, and reference images
/// for an edit), and the CFG scale (1: no negative pass).
pub struct Guidance<'a> {
    pub cond: Cond<'a>,
    pub uncond: Option<Cond<'a>>,
    pub cfg: f32,
    pub preview: bool,
    /// inpainting: the latent kept outside a mask (none: everything sampled)
    pub inpaint: Option<&'a solvers::Inpaint>,
}

/// Samples from `x` (the starting noise, [128, H, W]: sigma 1), in place, with `kind` over `sigmas`. `noise(step)` gives
/// er_sde's noise; `each(step, steps, x, preview)` is called after every step (from 1; with the preview of the step's
/// last model call when `g.preview`), and an error from it ends sampling.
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
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        // the prompt and the negative prompt in one pass when their shapes agree (as Klein's padded prompts do, with
        // the same references)
        let one = |c: Cond| -> Result<Tensor> { Ok(dit.forward_batch(e, x, s, &[c], &mut |_, _| Ok(()))?.remove(0)) };
        let (vc, vu) = match g.uncond {
            Some(u) if g.cfg != 1.0 && same_shapes(&g.cond, &u) => {
                let mut v = dit.forward_batch(e, x, s, &[g.cond, u], &mut |_, _| Ok(()))?;
                let vu = v.pop();
                (v.pop().unwrap(), vu)
            }
            Some(u) if g.cfg != 1.0 => (one(g.cond)?, Some(one(u)?)),
            _ => (one(g.cond)?, None),
        };
        if g.preview {
            *last.borrow_mut() = Some(preview(e, x, &vc, vu.as_ref(), g.cfg, s)?);
        }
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
        &mut |k, n, x| each(k, n, x, last.borrow_mut().take()),
    )
}

/// Whether two conditionings can share a pass: the same text length and the same references' sizes.
fn same_shapes(a: &Cond, b: &Cond) -> bool {
    a.ctx.shape == b.ctx.shape
        && a.refs.len() == b.refs.len()
        && a.refs.iter().zip(b.refs).all(|(x, y)| x.shape == y.shape)
}

#[cfg(test)]
mod tests {
    use super::sigmas;

    /// FLUX.2's schedule at 1024 x 1024 (the recorded values).
    #[test]
    fn the_schedule_is_flux2s() {
        let want4 = [1.0, 0.9673840403556824, 0.9081438779830933, 0.7671999335289001, 0.0];
        let got = sigmas(4, 1024, 1024);
        for (g, w) in got.iter().zip(want4) {
            assert!((*g as f64 - w).abs() < 2e-7, "{got:?}");
        }
        let want20 = [
            1.0, 0.99419, 0.98781, 0.98078, 0.97299, 0.96431, 0.95458, 0.94359, 0.93109, 0.91673, 0.90007, 0.88052,
            0.85724, 0.82906, 0.79425, 0.75015, 0.69248, 0.61383, 0.5002, 0.3216, 0.0,
        ];
        let got = sigmas(20, 1024, 1024);
        assert_eq!(got.len(), 21);
        for (g, w) in got.iter().zip(want20) {
            assert!((*g as f64 - w).abs() < 1e-5, "{got:?}");
        }
    }
}
