//! Sampling with LTX-2.5: the carried vector (the video's latent, then the sound's), its noise, the frames held in it,
//! and the passes' schedules. A second pass starts from the first's latents, the video's upscaled, with noise mixed in
//! again.
//!
//! A frame held at strength s keeps s of its picture: it is sampled at 1 - s of the video's sigma. The video's first
//! latent frame is one picture, so one held there takes its place; any other follows the video's own frames as a guide.
//! A clip begins and ends with latent frames of the video and takes their place. (Held as guides instead, its frames came
//! out 0.3 to 1.3 dB further from it, and every one of them made the calls longer.)
use std::cell::RefCell;
use std::ops::Range;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::moss::sampler::Preview;
use crate::ops;
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred, Sampler, lincomb};
use crate::tensor::{DType, Tensor};

use super::dit::{Anew, CH, Dit, FRAMES, LTX, PIXELS, Prompt, SOUND_BINS, SOUND_CH, SOUND_RATE, Video};
use super::te::Features;

/// The distilled model's schedule.
pub const DISTILLED: [f32; 9] = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0];
/// Its second pass's.
pub const REFINE: [f32; 4] = [0.85, 0.725, 0.4219, 0.0];
/// What the standard schedulers and samplers go by.
pub const SAMPLING: ModelSampling = ModelSampling::Flux { shift: 2.37 };

/// `sigmas` for `steps` steps: as they are at their own number, otherwise read evenly off them.
fn read_off(sigmas: &[f32], steps: usize) -> Vec<f32> {
    let last = sigmas.len() - 1;
    if steps == last || steps == 0 {
        return sigmas.to_vec();
    }
    (0..=steps)
        .map(|i| {
            let at = i as f64 * last as f64 / steps as f64;
            let (k, f) = (at.floor() as usize, at.fract());
            (sigmas[k] as f64 * (1.0 - f) + sigmas[(k + 1).min(last)] as f64 * f) as f32
        })
        .collect()
}

pub fn distilled(steps: usize) -> Vec<f32> {
    read_off(&DISTILLED, steps)
}

pub fn refine(steps: usize) -> Vec<f32> {
    read_off(&REFINE, steps)
}

/// The schedule of the model that is not distilled, for a latent of `cells`: evenly spaced, shifted more the larger the
/// latent (e^0.95 at 1024 cells, e^2.05 at 4096), then stretched so the last sigma before 0 is 0.1.
pub fn sigmas(steps: usize, cells: usize) -> Vec<f32> {
    let steps = steps.max(1);
    let shift = 0.95 + (2.05 - 0.95) / (4096.0 - 1024.0) * (cells as f64 - 1024.0);
    let e = shift.exp();
    let at = |i: usize| {
        let s = 1.0 - i as f64 / steps as f64;
        1.0 - e / (e + 1.0 / s - 1.0)
    };
    let stretch = if steps > 1 { 0.9 / at(steps - 1) } else { 1.0 };
    let mut v: Vec<f32> = (0..steps).map(|i| (1.0 - at(i) * stretch) as f32).collect();
    v.push(0.0);
    v
}

/// The number of frames for `seconds` (in hundredths) at `fps`: 8 k + 1, no shorter than asked for.
pub fn frames_for(hundredths: usize, fps: usize) -> usize {
    (hundredths * fps).div_ceil(100 * FRAMES).max(1) * FRAMES + 1
}

/// The noise of a seed: the video's values, then the sound's, drawn on from one generator.
pub fn noise(e: &Engine, v: &Video, seed: u64) -> Result<Tensor> {
    let n = crate::torch_rng::randn_parts(seed, &[v.video_values(), v.sound_values()]).concat();
    Tensor::from_f32(&e.dev, [n.len()], &n)
}

/// A picture or a clip the video shows: from which of its frames on and how many of them, its latent ([128, n, h, w]),
/// and how much of it is kept.
#[derive(Clone)]
pub struct Held {
    pub frame: usize,
    pub frames: usize,
    pub latent: Tensor,
    pub strength: f32,
}

impl Held {
    fn span(&self) -> Range<usize> {
        self.frame..self.frame + self.frames
    }

    /// Its size in latent cells: height and width.
    fn size(&self) -> &[usize] {
        &self.latent.shape.0[2..]
    }

    /// The first of the video's latent frames whose place it takes (None: it follows them as a guide).
    fn place(&self) -> Option<usize> {
        (self.frame == 0 || self.frames > 1).then(|| self.frame.div_ceil(FRAMES))
    }
}

/// The frames taken of a clip of `len` at `clip_fps`, held in a video of `frames` at `fps` from frame `at` on, and the frame
/// they begin at: 8 k + 1 of them at the video's beginning, and 8 k from within it, where they begin with one of its latent
/// frames (8 j + 1, the one at or before `at`). None when fewer than 9, or 8, are left.
pub fn clip_frames(len: usize, clip_fps: f64, at: usize, frames: usize, fps: f64) -> Option<(usize, Vec<usize>)> {
    let (at, one) = match at {
        0 => (0, 1),
        at => ((at - 1) / FRAMES * FRAMES + 1, 0),
    };
    let shown = |i: usize| (i as f64 * clip_fps / fps + 1e-6) as usize;
    let n = (0..frames.saturating_sub(at)).take_while(|i| shown(*i) < len).count();
    let n = n.checked_sub(one)? / FRAMES * FRAMES;
    (n > 0).then(|| (at, (0..n + one).map(shown).collect()))
}

/// A sound the video has, kept as it is: at which of the sound's latent frames it begins, and its latent ([8, n, 16]).
#[derive(Clone)]
pub struct HeldSound {
    pub at: usize,
    pub latent: Tensor,
}

impl HeldSound {
    fn end(&self) -> usize {
        self.at + self.latent.shape.0[1]
    }

    fn span(&self) -> Range<usize> {
        self.at..self.end()
    }

    /// The seconds from which it is heard.
    pub fn from(&self) -> f32 {
        self.at as f32 / SOUND_RATE as f32
    }
}

/// Whether two sounds, or two pictures or clips, can both be held: one ends before the other begins, or just as it does.
fn apart(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.end <= b.start || b.end <= a.start
}

/// What a video is made from: the prompt's features, and the frames and the sounds it holds.
#[derive(Clone)]
pub struct Cond {
    pub text: Features,
    pub held: Vec<Held>,
    pub heard: Vec<HeldSound>,
}

impl Cond {
    /// This with `new` held too, and the frames of what gave way to it: what is at its place, and what is of another size.
    pub fn hold(&self, new: Held) -> (Cond, Vec<usize>) {
        let stays = |k: &Held| apart(&k.span(), &new.span()) && k.size() == new.size();
        let (mut held, gone): (Vec<_>, Vec<_>) = self.held.iter().cloned().partition(stays);
        held.push(new);
        (Cond { held, ..self.clone() }, gone.iter().map(|k| k.frame).collect())
    }

    /// This with the sound `new` held too, and those that gave way to it: the ones heard at the same time.
    pub fn hold_sound(&self, new: HeldSound) -> (Cond, Vec<HeldSound>) {
        let stays = |k: &HeldSound| apart(&k.span(), &new.span());
        let (mut heard, gone): (Vec<_>, Vec<_>) = self.heard.iter().cloned().partition(stays);
        heard.push(new);
        (Cond { heard, ..self.clone() }, gone)
    }

    /// Why what is held does not fit the video `v`, when it does not.
    pub fn misfit(&self, v: &Video) -> Option<String> {
        if let Some(k) = self.heard.iter().find(|k| k.end() > v.sound) {
            let seconds = |n: usize| n as f32 / SOUND_RATE as f32;
            return Some(format!(
                "the conditioning holds a sound from {:.1} to {:.1} seconds, and the latent's video is {:.1} seconds \
                 long. Put a Frame guide between them, with this latent and the sound, to hold as much of it as fits",
                k.from(),
                seconds(k.end()),
                seconds(v.sound)
            ));
        }
        let frames = (v.frames - 1) * FRAMES + 1;
        let off = (self.held.iter()).find(|k| k.size() != [v.h, v.w] || k.span().end > frames)?;
        let [_, _, h, w] = off.latent.shape.dims4("a held frame").ok()?;
        Some(format!(
            "the conditioning holds {} of a video of {} x {}, and the latent is {} x {} with {} frames. Put a Frame \
             guide between them, with this latent, to hold {} at its size",
            match off.frames {
                1 => format!("frame {}", off.frame),
                n => format!("a clip at frames {} to {}", off.frame, off.frame + n - 1),
            },
            w * PIXELS,
            h * PIXELS,
            v.w * PIXELS,
            v.h * PIXELS,
            frames,
            if off.frames == 1 { "the frame" } else { "the clip" }
        ))
    }
}

/// `src` ([128, n, h, w]) as `dst`'s frames from `at` on.
fn put(e: &Engine, dst: &Tensor, src: &Tensor, at: usize) -> Result<()> {
    let [_, all, h, w] = dst.shape.dims4("video latent")?;
    let [_, n, ..] = src.shape.dims4("video latent")?;
    let cells = h * w;
    ops::copy_cols(
        e,
        &src.reshape([CH, n * cells])?,
        &dst.reshape([CH, all * cells])?,
        at * cells,
    )
}

/// Where a sampling starts: the latents with the frames held in their places, as a carried vector.
pub struct Start {
    /// the video, with its guides
    pub v: Video,
    pub latents: Tensor,
    /// how much of each latent frame is made anew (None: all of every one)
    anew: Option<Anew>,
}

impl Start {
    /// `video` [128, frames, h, w] and `sound` [8, frames, 16] of a video `v`, holding `held`
    /// and `heard`.
    pub fn new(
        e: &Engine,
        v: &Video,
        (video, sound): (&Tensor, &Tensor),
        held: &[Held],
        heard: &[HeldSound],
    ) -> Result<Start> {
        ensure!(
            v.guides.is_empty() && video.shape.0 == [CH, v.frames, v.h, v.w] && sound.numel() == v.sound_values(),
            "latents of {:?} and {:?} for a video of {v:?}",
            video.shape,
            sound.shape
        );
        let (placed, guides): (Vec<&Held>, Vec<&Held>) = held.iter().partition(|k| k.place().is_some());
        let mut v = v.clone();
        v.guides = guides.iter().map(|k| k.frame).collect();
        let (nv, ns) = (v.video_values(), v.sound_values());
        let latents = Tensor::alloc(&e.dev, DType::F32, [nv + ns])?;
        let all = latents
            .slice0(0, nv)?
            .reshape([CH, v.frames + v.guides.len(), v.h, v.w])?;
        put(e, &all, video, 0)?;
        let mut anew = vec![1.0; v.frames + v.guides.len()];
        let placed = placed.iter().map(|k| (k.place().unwrap_or(0), v.frames, k));
        let guides = guides.iter().enumerate().map(|(i, k)| (v.frames + i, anew.len(), k));
        for (at, end, k) in placed.chain(guides).collect::<Vec<_>>() {
            let n = k.latent.shape.0.get(1).copied().unwrap_or(0);
            ensure!(
                k.latent.shape.0 == [CH, n, v.h, v.w] && at + n <= end,
                "held frames of {:?} at {at} of {end}",
                k.latent.shape
            );
            put(e, &all, &k.latent, at)?;
            anew[at..at + n].fill((1.0 - k.strength).clamp(0.0, 1.0));
        }
        lincomb(e, &latents.slice0(nv, ns)?, &[(1.0, &sound.reshape([ns])?)])?;
        let mut sound_anew = vec![1.0; v.sound];
        let all = latents.slice0(nv, ns)?.reshape([SOUND_CH, v.sound * SOUND_BINS])?;
        for k in heard {
            let n = k.latent.shape.0.get(1).copied().unwrap_or(0);
            ensure!(
                k.latent.shape.0 == [SOUND_CH, n, SOUND_BINS] && k.at + n <= v.sound,
                "a held sound of {:?} at {} of {}",
                k.latent.shape,
                k.at,
                v.sound
            );
            let rows = k.latent.reshape([SOUND_CH, n * SOUND_BINS])?;
            ops::copy_cols(e, &rows, &all, k.at * SOUND_BINS)?;
            sound_anew[k.at..k.at + n].fill(0.0);
        }
        let anew = (!held.is_empty() || !heard.is_empty()).then_some(Anew {
            video: anew,
            sound: sound_anew,
        });
        Ok(Start { v, latents, anew })
    }

    /// The two latents of a carried vector: the video's [128, frames, h, w], without its guides, and the sound's
    /// [8, frames, 16].
    pub fn split(&self, e: &Engine, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let v = &self.v;
        let (nv, ns) = (v.video_values(), v.sound_values());
        ensure!(x.numel() == nv + ns, "{} values for a video of {v:?}", x.numel());
        let sound = Tensor::alloc(&e.dev, DType::F32, [ns])?;
        lincomb(e, &sound, &[(1.0, &x.slice0(nv, ns)?)])?;
        let video = Tensor::alloc(&e.dev, DType::F32, [CH, v.frames, v.h, v.w])?;
        let (from, to) = (x.reshape([nv + ns])?, video.reshape([video.numel()])?);
        let (all, own) = (nv / CH, to.numel() / CH);
        // (without guides a channel follows the last)
        let runs = if all == own { 1 } else { CH };
        for c in 0..runs {
            let n = own * CH / runs;
            lincomb(e, &to.slice0(c * own, n)?, &[(1.0, &from.slice0(c * all, n)?)])?;
        }
        Ok((video, sound.reshape([SOUND_CH, v.sound, SOUND_BINS])?))
    }

    /// x toward the model with the frames held mixed in (`v` None), or the model's velocity `v` there as the velocity
    /// that takes x to them.
    fn hold(&self, e: &Engine, x: &Tensor, v: Option<&Tensor>, by: impl Fn(f32) -> [f32; 2]) -> Result<Tensor> {
        let anew = self.anew.as_ref().expect("called with frames held");
        let (nv, ns) = (self.v.video_values(), self.v.sound_values());
        let o = Tensor::alloc(&e.dev, DType::F32, [nv + ns])?;
        for (at, n, cells, anew) in [
            (0, nv, self.v.h * self.v.w, &anew.video),
            (nv, ns, SOUND_BINS, &anew.sound),
        ] {
            let by: Vec<f32> = anew.iter().flat_map(|m| by(*m)).collect();
            let by = Tensor::from_f32(&e.dev, [by.len()], &by)?;
            let part = |t: &Tensor| Ok::<_, Error>(t.slice0(at, n)?.ptr());
            let (xp, vp, cp) = (part(x)?, v.map(part).transpose()?.unwrap_or(0), part(&self.latents)?);
            let (op, bp) = (part(&o)?, by.ptr());
            let (cells, frames, items) = (cells as i32, anew.len() as i32, n as i64);
            launch(
                &e.dev,
                &e.dev.function(&LTX, "ltx_hold")?,
                (blocks_for(n), 1, 1),
                256,
                0,
                &mut [
                    arg(&xp),
                    arg(&vp),
                    arg(&cp),
                    arg(&op),
                    arg(&bp),
                    arg(&cells),
                    arg(&frames),
                    arg(&items),
                ],
            )?;
        }
        Ok(o)
    }
}

/// What sampling is guided by: the prompt, and with a scale other than 1 (the video's, the sound's) a negative prompt.
pub struct Guidance<'a> {
    pub cond: &'a Prompt,
    pub uncond: Option<&'a Prompt>,
    pub cfg: f32,
    pub sound_cfg: f32,
}

/// Samples `x` (the start's latents and noise, mixed to the first sigma) in place over `sigmas`. `each(step, steps,
/// preview)` is called after every step, and an error from it ends sampling. A stochastic sampler's noise is drawn from
/// `seed`, a stream a step.
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    dit: &Dit,
    g: &Guidance,
    start: &Start,
    kind: Sampler,
    x: &Tensor,
    sigmas: &[f32],
    seed: u64,
    each: &mut dyn FnMut(usize, usize, Option<Preview>) -> Result<()>,
) -> Result<()> {
    let v = &start.v;
    let cond = dit.run(e, g.cond, v)?;
    let uncond = g.uncond.map(|u| dit.run(e, u, v)).transpose()?;
    let call = |run: &super::dit::Run, x: &Tensor, s: f32| loop {
        match run.velocity(e, x, s, start.anew.as_ref()) {
            Err(Error::OutOfMemory(_)) if run.split_more(e) => {}
            r => return r,
        }
    };
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
        let held = start.anew.is_some();
        let given = held.then(|| start.hold(e, x, None, |m| [0.0, m])).transpose()?;
        let given = given.as_ref().unwrap_or(x);
        let mut vc = call(&cond, given, s)?;
        if let Some(u) = &uncond {
            let vu = call(u, given, s)?;
            let guided = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
            let (nv, ns) = (v.video_values(), v.sound_values());
            for (at, n, k) in [(0, nv, g.cfg as f64), (nv, ns, g.sound_cfg as f64)] {
                let terms = [(k, &vc.slice0(at, n)?), (1.0 - k, &vu.slice0(at, n)?)];
                lincomb(e, &guided.slice0(at, n)?, &terms)?;
            }
            vc = guided;
        }
        if held {
            // (a frame made anew by m: its end is m of what the model points to at sigma m s, and 1 - m of the picture)
            vc = start.hold(e, x, Some(&vc), |m| [m * m, (1.0 - m * m) / s])?;
        }
        *last.borrow_mut() = Some(preview(e, v, x, &vc, s)?);
        Ok(Pred { vc, vu: None, cfg: 1.0 })
    };
    solvers::sample(
        e,
        kind,
        &SAMPLING,
        x,
        sigmas,
        None,
        &mut model,
        &mut |k| noise(e, v, seed ^ 0x9E37_79B9u64.wrapping_mul(k as u64 + 1)),
        &mut |k, n, _| each(k, n, last.borrow_mut().take()),
    )
}

/// What the video's middle latent frame looks like in the end x - s vel: a pixel a latent cell.
fn preview(e: &Engine, v: &Video, x: &Tensor, vel: &Tensor, s: f32) -> Result<Preview> {
    let nv = v.video_values();
    let end = Tensor::alloc(&e.dev, DType::F32, [nv])?;
    lincomb(e, &end, &[(1.0, &x.slice0(0, nv)?), (-s as f64, &vel.slice0(0, nv)?)])?;
    let end = end.to_f32()?;
    let (cells, all, f) = (v.h * v.w, v.frames + v.guides.len(), v.frames / 2);
    let rgb = (0..cells)
        .flat_map(|p| {
            let mut c = super::preview::BIAS;
            for (ch, by) in super::preview::FACTORS.iter().enumerate() {
                let x0 = end[(ch * all + f) * cells + p];
                c.iter_mut().zip(by).for_each(|(c, by)| *c += x0 * by);
            }
            c.map(crate::fma::to_byte)
        })
        .collect();
    Ok(Preview {
        w: v.w as u32,
        h: v.h as u32,
        rgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A length goes up to the next 8 k + 1 frames.
    #[test]
    fn lengths_go_up_to_the_models_own() {
        assert_eq!(frames_for(500, 24), 121);
        assert_eq!(frames_for(501, 24), 129);
        assert_eq!(frames_for(1, 24), 9);
        assert_eq!(frames_for(500, 25), 129);
    }

    /// A clip is taken at the video's rate, in the lengths its latent frames make, and begins with one of the video's.
    #[test]
    fn a_clip_begins_and_ends_with_latent_frames() {
        // (a clip of 30 at the video's own rate)
        let of = |at| clip_frames(30, 24.0, at, 49, 24.0).map(|(at, f)| (at, f.len(), f[f.len() - 1]));
        assert_eq!(of(0), Some((0, 25, 24)));
        assert_eq!(of(1), Some((1, 24, 23)));
        assert_eq!(of(24), Some((17, 24, 23)));
        assert_eq!(of(30), Some((25, 24, 23)));
        assert_eq!(of(48), Some((41, 8, 7)), "as much as fits");
        // (at half and twice the rate)
        assert_eq!(clip_frames(9, 12.0, 0, 49, 24.0).unwrap().1[..5], [0, 0, 1, 1, 2]);
        assert_eq!(clip_frames(9, 48.0, 0, 49, 24.0), None);
        assert_eq!(clip_frames(8, 24.0, 0, 49, 24.0), None);
        assert_eq!(clip_frames(7, 24.0, 9, 49, 24.0), None);
        assert_eq!(clip_frames(100, 24.0, 0, 49, 24.0).unwrap().1.len(), 49);
    }

    /// Sounds that follow each other are both held; one that overlaps another, or lies within it, is not.
    #[test]
    fn sounds_that_overlap_are_not_held_together() {
        for (a, b, both) in [
            (0..25, 25..50, true),
            (0..25, 30..50, true),
            (0..26, 25..50, false),
            (0..50, 10..20, false),
            (5..6, 5..6, false),
        ] {
            assert_eq!((apart(&a, &b), apart(&b, &a)), (both, both), "{a:?} and {b:?}");
        }
    }

    /// The published sigmas at their own number of steps, and their curve at others.
    #[test]
    fn schedules_keep_their_shape() {
        assert_eq!(distilled(8), DISTILLED);
        assert_eq!(refine(3), REFINE);
        let s = distilled(4);
        assert_eq!(s, [1.0, 0.9875, 0.975, 0.725, 0.0]);
        let s = sigmas(20, 4096);
        assert_eq!((s.len(), s[0], s[20]), (21, 1.0, 0.0));
        assert!((s[19] - 0.1).abs() < 1e-6 && s.windows(2).all(|w| w[0] > w[1]));
        assert_eq!(sigmas(1, 4096), [1.0, 0.0]);
    }
}
