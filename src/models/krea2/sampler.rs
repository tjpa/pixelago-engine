//! Sampling for Krea 2: a Flux sampling table (shift 1.15) and any of the shared samplers and schedules
//! (crate::sampling; Krea 2 Turbo's usual settings are euler with the simple scheduler, 8 steps). Classifier-free
//! guidance with a negative prompt (none at CFG 1, Turbo's: one model call a step). The starting noise is torch.randn
//! for the seed, over Wan 2.1 latents: 16 channels at /8.

use std::cell::RefCell;

use crate::Engine;
use crate::error::Result;
use crate::launch::{arg, blocks_for, launch};
use crate::models::krea2::dit::{CH, Dit, KREA2};
use crate::models::moss::sampler::Preview;
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

/// Krea 2's sampling table for text to image (Flux shift 1.15).
pub const SAMPLING: ModelSampling = ModelSampling::Flux { shift: 1.15 };

/// The sampling table for an image of `w` x `h` pixels with style pictures: the shift follows the image's size
/// (max_shift 1.15 and base_shift 0.5 over 256 to 4096 tokens of 16 x 16 pixels: 1.15 at 1024 x 1024, 0.85 at 768 x
/// 768). Without them, `SAMPLING`.
pub fn sampling_for(w: usize, h: usize, pictures: bool) -> ModelSampling {
    if !pictures {
        return SAMPLING;
    }
    let (max, base, x1, x2) = (1.15f64, 0.5f64, 256.0f64, 4096.0f64);
    let mm = (max - base) / (x2 - x1);
    let b = base - mm * x1;
    ModelSampling::Flux {
        shift: ((w * h) as f64 / (8.0 * 8.0 * 2.0 * 2.0) * mm + b) as f32,
    }
}

/// The starting noise for a latent of h x w cells (the image's sides / 8): torch.randn for the seed.
pub fn noise(e: &Engine, h: usize, w: usize, seed: u32) -> Result<Tensor> {
    Tensor::from_f32(&e.dev, [CH, h, w], &crate::torch_rng::randn(seed as u64, CH * h * w))
}

/// er_sde's noise after step `step`, from the job's seed (the engine's: a stream a step).
pub fn step_noise(e: &Engine, x: &Tensor, seed: u32, step: usize) -> Result<Tensor> {
    let [_, h, w] = x.shape.dims3("latent")?;
    noise(e, h, w, seed ^ (0x9E37_79B9u32.wrapping_mul(step as u32 + 1)))
}

/// The preview of the denoised estimate x - sigma * v (v guided from `vc` and `vu`): Wan 2.1 latents' RGB preview, a
/// pixel a latent cell.
pub fn preview(e: &Engine, x: &Tensor, vc: &Tensor, vu: Option<&Tensor>, cfg: f32, sigma: f32) -> Result<Preview> {
    let [_, h, w] = x.shape.dims3("latent")?;
    let out = Tensor::alloc(&e.dev, crate::tensor::DType::I8, [h, w, 3])?;
    let f = e.dev.function(&KREA2, "k2_preview")?;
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

/// The guidance for a sampling: the prompt's and the negative prompt's text states, and the CFG scale (1: no negative
/// pass).
pub struct Guidance<'a> {
    pub cond: &'a Tensor,
    /// the prompt's reference latents (an Encode edit's pictures), the model's own
    pub refs: &'a [Tensor],
    pub uncond: Option<&'a Tensor>,
    pub uncond_refs: &'a [Tensor],
    /// the sampling table (`sampling_for`)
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
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        let vc = dit.forward_refs(e, x, s, g.cond, g.refs)?;
        let vu = match g.uncond {
            Some(u) if g.cfg != 1.0 => Some(dit.forward_refs(e, x, s, u, g.uncond_refs)?),
            _ => None,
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

    /// The style reference's schedule follows the image's size (recorded at 768 x 768: shift 0.85); at 1024 x 1024 it
    /// is the text-to-image one (shift 1.15), which takes no size.
    #[test]
    fn the_style_references_shift_follows_the_size() {
        let want_768 = [
            1.0, 0.942273, 0.874931, 0.795352, 0.699867, 0.58318, 0.437345, 0.249882, 0.0,
        ];
        let got = schedule("simple", &sampling_for(768, 768, true), 8, 768 * 768).unwrap();
        for (g, w) in got.iter().zip(want_768) {
            assert!((g - w).abs() < 2e-6, "{got:?}");
        }
        let fixed = schedule("simple", &SAMPLING, 8, 0).unwrap();
        assert_eq!(
            schedule("simple", &sampling_for(1024, 1024, true), 8, 0).unwrap(),
            fixed
        );
        assert_eq!(schedule("simple", &sampling_for(768, 768, false), 8, 0).unwrap(), fixed);
    }
}
