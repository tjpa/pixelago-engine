//! Sampling for Z-Image: a discrete-flow sampling table (shift 3) and any of the shared samplers and schedules
//! (crate::sampling; Z-Image's usual settings are res_multistep with the simple scheduler). Classifier-free guidance
//! with a negative prompt (none at CFG 1: one model call a step), the prompt and the negative in one pass (their text
//! lengths may differ: Z-Image's prompts are not padded; Dit::forward_batch). The starting noise is torch.randn for the
//! seed, over FLUX.1 latents: 16 channels at /8.

use std::cell::RefCell;

use crate::Engine;
use crate::error::Result;
use crate::launch::{arg, blocks_for, launch};
use crate::models::moss::sampler::Preview;
use crate::models::zimage::dit::{CH, Dit, ZIMAGE};
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

/// Z-Image's sampling table (discrete flow, shift 3).
pub const SAMPLING: ModelSampling = ModelSampling::DiscreteFlow {
    shift: 3.0,
    multiplier: 1.0,
};

/// The starting noise for a latent of h x w cells (the image's sides / 8): torch.randn for the seed.
pub fn noise(e: &Engine, h: usize, w: usize, seed: u32) -> Result<Tensor> {
    Tensor::from_f32(&e.dev, [CH, h, w], &crate::torch_rng::randn(seed as u64, CH * h * w))
}

/// er_sde's noise after step `step`, from the job's seed (the engine's: a stream a step).
pub fn step_noise(e: &Engine, x: &Tensor, seed: u32, step: usize) -> Result<Tensor> {
    let [_, h, w] = x.shape.dims3("latent")?;
    noise(e, h, w, seed ^ (0x9E37_79B9u32.wrapping_mul(step as u32 + 1)))
}

/// The preview of the denoised estimate x - sigma * v (v guided from `vc` and `vu`): FLUX.1 latents' RGB preview, a
/// pixel a latent cell.
pub fn preview(e: &Engine, x: &Tensor, vc: &Tensor, vu: Option<&Tensor>, cfg: f32, sigma: f32) -> Result<Preview> {
    let [_, h, w] = x.shape.dims3("latent")?;
    let out = Tensor::alloc(&e.dev, crate::tensor::DType::I8, [h, w, 3])?;
    let f = e.dev.function(&ZIMAGE, "zi_preview")?;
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
    pub uncond: Option<&'a Tensor>,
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
        // the prompt and the negative prompt in one pass (their lengths may differ: DiT::forward_batch)
        let (vc, vu) = match g.uncond {
            Some(u) if g.cfg != 1.0 => {
                let mut v = dit.forward_batch(e, x, s, &[g.cond, u], &mut |_, _| Ok(()))?;
                let vu = v.pop();
                (v.pop().unwrap(), vu)
            }
            _ => (dit.forward(e, x, s, g.cond)?, None),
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
