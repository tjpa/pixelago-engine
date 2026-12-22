//! Ideogram 4.6's own schedule: logit-normal in the model's time, its mean shifted with the image's size.
//!
//! For `steps` steps, u runs over 0, 1/steps, ... 1; the model's time at u is 1 - sigmoid(mean + std * Phi^-1(u))
//! (Phi^-1 the standard normal's quantile), clamped to [1 / (1 + e^9), 1 / (1 + e^-7.5)], with std 2.25 and mean
//! 1.25 + 0.25 ln(pixels / 512^2). Sampling runs u from 1 down to 0, so time from near 0 (noise) to near 1; the
//! engine's sigma is 1 - time, so the last sigma is about 5.5e-4, not 0 (the model's own end point).

use std::cell::RefCell;

use crate::Engine;
use crate::error::Result;
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler};
use crate::tensor::Tensor;

use super::dit::{Cond, Dit, from_model, velocity_from_model};

/// The model's sampling table for the standard schedulers: sigma = 1 - the model's time, as it is (FLUX's table with
/// no shift).
pub const SAMPLING: ModelSampling = ModelSampling::Flux { shift: 0.0 };

const MU: f64 = 1.25;
const STD: f64 = 2.25;
const ALPHA: f64 = 0.25;
const KNOWN_PIXELS: f64 = 512.0 * 512.0;
/// the schedule's log-SNR range [-15, 18], as times
const LOGSNR_MIN: f64 = -15.0;
const LOGSNR_MAX: f64 = 18.0;

/// The standard normal's quantile (Wichura's algorithm AS 241, PPND16: about 1e-16 relative), -inf at 0, inf at 1.
#[allow(clippy::excessive_precision)] // (the algorithm's published constants, as written)
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q
            * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                + 45921.953931549871457)
                * r
                + 13731.693765509461125)
                * r
                + 1971.5909503065514427)
                * r
                + 133.14166789178437745)
                * r
                + 3.387132872796366608)
            / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                + 21213.794301586595867)
                * r
                + 5394.1960214247511077)
                * r
                + 687.1870074920579083)
                * r
                + 42.313330701600911252)
                * r
                + 1.0);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-r.ln()).sqrt();
    let v = if r <= 5.0 {
        r -= 1.6;
        (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
            + 1.27045825245236838258)
            * r
            + 3.64784832476320460504)
            * r
            + 5.7694972214606914055)
            * r
            + 4.6303378461565452959)
            * r
            + 1.42343711074968357734)
            / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
                + 0.14810397642748007459)
                * r
                + 0.68976733498510000455)
                * r
                + 1.6763848301838038494)
                * r
                + 2.05319162663775882187)
                * r
                + 1.0)
    } else {
        r -= 5.0;
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
            + 0.026532189526576123093)
            * r
            + 0.29656057182850489123)
            * r
            + 1.7848265399172913358)
            * r
            + 5.4637849111641143699)
            * r
            + 6.6579046435011037772)
            / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                + 7.868691311456132591e-4)
                * r
                + 0.0148753612908506148525)
                * r
                + 0.13692988092273580531)
                * r
                + 0.59983220655588793769)
                * r
                + 1.0)
    };
    if q < 0.0 { -v } else { v }
}

/// The model's time at u for a schedule of `mean`.
fn time(u: f32, mean: f64) -> f64 {
    let y = mean + STD * ndtri(u as f64);
    let t = 1.0 - 1.0 / (1.0 + (-y).exp());
    let (lo, hi) = (
        1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp()),
        1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp()),
    );
    t.clamp(lo, hi)
}

/// The `ideogram` schedule's sigmas for `steps` steps at `pixels` (width x height), from the largest down: steps + 1
/// of them, the last about 5.5e-4.
pub fn sigmas(steps: usize, pixels: usize) -> Vec<f32> {
    let steps = steps.max(1);
    let mean = MU + ALPHA * (pixels.max(1) as f64 / KNOWN_PIXELS).ln();
    (0..=steps)
        .rev()
        .map(|i| {
            let u = i as f32 / steps as f32;
            // (the time rounded to f32 as the model is given it, the sigma its complement)
            (1.0 - time(u, mean) as f32 as f64) as f32
        })
        .collect()
}

/// The guidance for a sampling: the prompt's conditioning, a negative prompt's and the CFG scale (the model is made
/// to run without: 1, no negative pass), inpainting.
pub struct Guidance<'a> {
    pub cond: &'a Cond,
    pub uncond: Option<&'a Cond>,
    pub cfg: f32,
    pub preview: bool,
    pub inpaint: Option<&'a solvers::Inpaint>,
}

/// Samples from `x` (the starting noise, [128, H, W], normalized as the model takes it), in place, with `kind` over
/// `sigmas`. `noise(step)` gives er_sde's noise; `each(step, steps, x, preview)` is called after every step.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    dit: &Dit,
    kind: Sampler,
    g: &Guidance,
    x: &Tensor,
    sigmas: &[f32],
    mut noise: impl FnMut(usize) -> Result<Tensor>,
    mut each: impl FnMut(usize, usize, &Tensor, Option<crate::models::moss::sampler::Preview>) -> Result<()>,
) -> Result<()> {
    let last: RefCell<Option<crate::models::moss::sampler::Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        let vc = dit.forward(e, x, s, g.cond)?;
        let vu = match g.uncond {
            Some(u) if g.cfg != 1.0 => Some(dit.forward(e, x, s, u)?),
            _ => None,
        };
        if g.preview {
            // (the preview's colours are FLUX.2's latent's: the latent and the velocity taken back to its
            // normalization)
            let vu2 = vu.as_ref().map(|v| velocity_from_model(e, v)).transpose()?;
            *last.borrow_mut() = Some(crate::models::moss::sampler::preview(
                e,
                &from_model(e, x)?,
                &velocity_from_model(e, &vc)?,
                vu2.as_ref(),
                g.cfg,
                s,
            )?);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The quantile at known points.
    #[test]
    fn ndtri_is_the_normal_quantile() {
        for (p, want) in [
            (0.5, 0.0),
            (0.975, 1.959963984540054),
            (0.025, -1.959963984540054),
            (0.8413447460685429, 1.0),
            (1e-10, -6.361340902404056),
        ] {
            assert!(
                (ndtri(p) - want).abs() < 1e-12,
                "ndtri({p}) = {}, expected {want}",
                ndtri(p)
            );
        }
    }

    /// 12 steps at 1024 x 1024: the times the model's own sampler gives (recorded), as sigmas.
    #[test]
    fn twelve_steps_at_a_megapixel() {
        let t = [
            0.00012339458044152707f64,
            0.008939369581639767,
            0.022460687905550003,
            0.04252630099654198,
            0.07137814909219742,
            0.11204332113265991,
            0.16846105456352234,
            0.24543489515781403,
            0.34809187054634094,
            0.48026734590530396,
            0.6410961151123047,
            0.8198251128196716,
            0.999447226524353,
        ];
        let s = sigmas(12, 1024 * 1024);
        assert_eq!(s.len(), 13);
        for (g, t) in s.iter().zip(t) {
            assert!(((1.0 - *g as f64) - t).abs() < 1e-7, "{s:?}");
        }
    }
}
