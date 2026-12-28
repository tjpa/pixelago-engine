//! Sampling with LTX-2.5: the carried vector (the video's latent, then the sound's), its noise, and the two passes'
//! schedules. The second pass starts from the first's latents, the video's upscaled, with noise mixed in again.
use crate::Engine;
use crate::error::{Result, ensure};
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler, lincomb};
use crate::tensor::{DType, Tensor};

use super::dit::{CH, Dit, Prompt, Video};

/// The distilled model's schedule.
pub const DISTILLED: [f32; 9] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
/// Its second pass's.
pub const REFINE: [f32; 4] = [0.85, 0.725, 0.4219, 0.0];
/// (its sigmas are the times themselves)
const SAMPLING: ModelSampling = ModelSampling::DiscreteFlow {
    shift: 1.0,
    multiplier: 1000.0,
};

/// The noise of a seed: the video's values, then the sound's, drawn on from one generator.
pub fn noise(e: &Engine, v: &Video, seed: u64) -> Result<Tensor> {
    let n = crate::torch_rng::randn_parts(seed, &[v.video_values(), v.sound_values()]).concat();
    Tensor::from_f32(&e.dev, [n.len()], &n)
}

/// The two latents of a carried vector: the video's [128, frames, h, w] and the sound's [8, frames, 16].
pub fn split(e: &Engine, x: &Tensor, v: &Video) -> Result<(Tensor, Tensor)> {
    let (nv, ns) = (v.video_values(), v.sound_values());
    ensure!(x.numel() == nv + ns, "{} values for a video of {v:?}", x.numel());
    let copy = |start: usize, n: usize, shape: [usize; 4]| -> Result<Tensor> {
        let o = Tensor::alloc(&e.dev, DType::F32, [n])?;
        lincomb(e, &o, &[(1.0, &x.slice0(start, n)?)])?;
        o.reshape(shape)
    };
    let sound = copy(nv, ns, [1, 8, v.sound, 16])?.reshape([8, v.sound, 16])?;
    Ok((copy(0, nv, [CH, nv / CH / (v.h * v.w), v.h, v.w])?, sound))
}

/// Two latents as a carried vector (`split`'s inverse), with `noise` mixed in up to `sigma`.
pub fn noised(e: &Engine, v: &Video, (video, sound): (&Tensor, &Tensor), noise: &Tensor, sigma: f32) -> Result<Tensor> {
    let (nv, ns) = (v.video_values(), v.sound_values());
    ensure!(
        video.numel() == nv && sound.numel() == ns && noise.numel() == nv + ns,
        "latents of {:?} and {:?} for a video of {v:?}",
        video.shape,
        sound.shape
    );
    let x = Tensor::alloc(&e.dev, DType::F32, [nv + ns])?;
    let (keep, add) = (1.0 - sigma as f64, sigma as f64);
    for (from, n, lat) in [(0, nv, video), (nv, ns, sound)] {
        let terms = [(keep, &lat.reshape([n])?), (add, &noise.slice0(from, n)?)];
        lincomb(e, &x.slice0(from, n)?, &terms)?;
    }
    Ok(x)
}

/// Samples `x` in place over `sigmas`, at CFG 1. `each(step, steps)` is called after every step, and an error from it
/// ends sampling. A stochastic sampler's noise is drawn from `seed`, a stream a step.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    dit: &Dit,
    prompt: &Prompt,
    v: &Video,
    kind: Sampler,
    x: &Tensor,
    sigmas: &[f32],
    seed: u64,
    each: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let run = dit.run(e, prompt, v)?;
    solvers::sample(
        e,
        kind,
        &SAMPLING,
        x,
        sigmas,
        None,
        &mut |x, s| {
            Ok(Pred {
                vc: run.velocity(e, x, s, None)?,
                vu: None,
                cfg: 1.0,
            })
        },
        &mut |k| noise(e, v, seed ^ 0x9E37_79B9u64.wrapping_mul(k as u64 + 1)),
        &mut |k, n, _| each(k, n),
    )
}
