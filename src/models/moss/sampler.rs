//! MOSS-Image sampling: flow matching with the model's shift (5) and classifier-free guidance, with skip-layer guidance
//! (one block left out of the negative prompt's evaluations for the early steps), colour/depth control and edit
//! references, through the shared samplers and schedules (crate::sampling).

use std::cell::RefCell;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

use super::dit::{Dit, MOSS};

/// MOSS-Image's flow shift.
pub const SHIFT: f64 = 5.0;

/// MOSS-Image's sampling table (discrete flow, shift 5, multiplier 1).
pub const SAMPLING: ModelSampling = ModelSampling::DiscreteFlow {
    shift: 5.0,
    multiplier: 1.0,
};

/// The sigma at which a fraction of sampling is done (for a flow model).
pub fn percent_to_sigma(p: f64) -> f64 {
    SAMPLING.percent_to_sigma(p)
}

/// Skip-layer guidance: `layer` is left out of the negative prompt's evaluations while sigma is between the sigmas
/// at fractions `start` and `end` of sampling.
#[derive(Clone, Copy, Debug)]
pub struct Slg {
    pub layer: usize,
    pub start: f64,
    pub end: f64,
}

pub struct Guidance<'a> {
    pub cond: &'a Tensor,
    /// The negative prompt's text states; none means no guidance (cfg is ignored).
    pub uncond: Option<&'a Tensor>,
    pub cfg: f32,
    pub slg: Option<Slg>,
    /// Colour/depth control latents [256, H, W] (strength applied), for both prompts while sigma is between the
    /// sigmas at fractions `start` and `end` of sampling (zeros, no control, outside).
    pub control: Option<Control<'a>>,
    /// Reference images' keys and values (Moss-Image-Edit) for the positive and the negative prompt.
    pub refs: Option<&'a super::dit::RefKv>,
    pub uncond_refs: Option<&'a super::dit::RefKv>,
    /// Make a preview after each step (for `each`).
    pub preview: bool,
    /// inpainting: the latent kept outside a mask (none: everything sampled)
    pub inpaint: Option<&'a solvers::Inpaint>,
}

#[derive(Clone, Copy)]
pub struct Control<'a> {
    pub latents: &'a Tensor,
    pub start: f64,
    pub end: f64,
}

impl Guidance<'_> {
    /// The control latents in effect at `sigma`.
    fn control_at(&self, sigma: f64) -> Option<&Tensor> {
        self.control
            .and_then(|c| (sigma <= percent_to_sigma(c.start) && sigma >= percent_to_sigma(c.end)).then_some(c.latents))
    }
}

/// The starting latent [128, h, w] from a seed: torch.randn on the CPU after torch.manual_seed, over its latent
/// [1, 128, h, w] (torch_rng), so a seed gives the noise torch gives for it (FLUX.2 Klein's too).
pub fn noise(e: &Engine, h: usize, w: usize, seed: u32) -> Result<Tensor> {
    let n = super::dit::CH * h * w;
    Tensor::from_f32(&e.dev, [super::dit::CH, h, w], &crate::torch_rng::randn(seed as u64, n))
}

/// What the image looks like so far: the step's denoised estimate as w x h 8-bit RGB (a FLUX.2 latent's preview:
/// 1/8 of the image's sides).
pub struct Preview {
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
}

/// The preview of the denoised estimate `x - sigma * v`, with v the guided prediction from `vc` and `vu`.
pub fn preview(e: &Engine, x: &Tensor, vc: &Tensor, vu: Option<&Tensor>, cfg: f32, sigma: f32) -> Result<Preview> {
    let [_, h, w] = x.shape.dims3("latent")?;
    // bytes, held as an I8 tensor
    let out = Tensor::alloc(&e.dev, crate::tensor::DType::I8, [2 * h, 2 * w, 3])?;
    let f = e.dev.function(&MOSS, "moss_preview")?;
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
        (blocks_for(4 * h * w), 1, 1),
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
        w: 2 * w as u32,
        h: 2 * h as u32,
        rgb: out.to_bytes()?,
    })
}

/// Samples from `x` (the starting noise, [128, H, W]: sigma 1), in place, with `kind` over `sigmas`: each model call
/// evaluates the prompt and, with a negative prompt, the negative (skip-layer guidance and control in their windows).
/// `noise(step)` gives er_sde's noise; `each(step, steps, x, preview)` is called after every step (with the preview of
/// the step's last model call when `g.preview`), and an error from it ends sampling.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    dit: &Dit,
    x: &Tensor,
    kind: Sampler,
    sigmas: &[f32],
    g: &Guidance,
    mut noise: impl FnMut(usize) -> Result<Tensor>,
    mut each: impl FnMut(usize, usize, &Tensor, Option<Preview>) -> Result<()>,
) -> Result<()> {
    ensure!(sigmas.len() >= 2, "sampling needs at least one step");
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, sig: f32| -> Result<Pred> {
        let vc = dit.forward(e, x, sig, g.cond, None, g.control_at(sig as f64), g.refs)?;
        let vu = match g.uncond {
            Some(u) => {
                let skip = g.slg.and_then(|l| {
                    let (hi, lo) = (percent_to_sigma(l.start), percent_to_sigma(l.end));
                    (sig as f64 <= hi && sig as f64 >= lo).then_some(l.layer)
                });
                Some(dit.forward(e, x, sig, u, skip, g.control_at(sig as f64), g.uncond_refs)?)
            }
            None => None,
        };
        if g.preview {
            *last.borrow_mut() = Some(preview(e, x, &vc, vu.as_ref(), g.cfg, sig)?);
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

/// The noise er_sde adds after step `step`, from the job's seed (the engine's generator, a stream a step).
pub fn step_noise(e: &Engine, x: &Tensor, seed: u32, step: usize) -> Result<Tensor> {
    let [_, h, w] = x.shape.dims3("latent")?;
    noise(e, h, w, seed ^ (0x9E37_79B9u32.wrapping_mul(step as u32 + 1)))
}

/// The control latents for MOSS-Image's colour/depth adapter: each map (8-bit RGB, w x h) encoded by the VAE, a missing
/// one as zeros, as [colour | depth] [256, H/16, W/16], times `strength`. The maps must have the same size.
pub fn control_latents(
    e: &Engine,
    vae: &crate::models::flux2::vae::Vae,
    color: Option<(&[u8], usize, usize)>,
    depth: Option<(&[u8], usize, usize)>,
    strength: f32,
) -> Result<Tensor> {
    let enc = |m: Option<(&[u8], usize, usize)>| -> Result<Option<Vec<f32>>> {
        m.map(|(rgb, w, h)| vae.encode(e, rgb, w, h).and_then(|t| t.to_f32()))
            .transpose()
    };
    let sizes: Vec<(usize, usize)> = [color, depth].iter().flatten().map(|(_, w, h)| (*w, *h)).collect();
    ensure!(!sizes.is_empty(), "control needs a colour map, a depth map, or both");
    ensure!(
        sizes.iter().all(|s| *s == sizes[0]),
        "the colour and depth maps differ in size: {sizes:?}"
    );
    let (w, h) = (sizes[0].0 / 16, sizes[0].1 / 16);
    let n = 128 * w * h;
    let (c, d) = (enc(color)?, enc(depth)?);
    let mut v = vec![0f32; 2 * n];
    for (i, part) in [c, d].into_iter().enumerate() {
        if let Some(p) = part {
            for (o, x) in v[i * n..(i + 1) * n].iter_mut().zip(&p) {
                *o = x * strength;
            }
        }
    }
    Tensor::from_f32(&e.dev, [256, h, w], &v)
}
