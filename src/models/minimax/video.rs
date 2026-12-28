//! MiniMax-H3's video model: the image model's DiT (sampler.rs) over text, sound and video rows at once. A sampler
//! carries both latents as one vector, the video's then the sound's: the sound has a noise schedule of its own (its
//! sigmas shifted by 3, the video's by 12), and is carried scaled so that it follows the video's; `velocity` undoes the
//! scale before the model sees it and gives the velocity of the carried vector.

use std::cell::RefCell;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, launch};
use crate::models::moss::sampler::Preview;
use crate::sampling::schedule::ModelSampling;
use crate::sampling::solvers::{self, Pred};
use crate::tensor::{DType, Tensor};

use super::H3V;
use super::bk;
use super::sampler::{Dims, Part, Rows, Sampler, Work, latent_rgb};

/// Frames a second, and the sound's latent frames a second.
pub const FPS: u32 = 24;
pub const AUDIO_RATE: usize = 40;
/// The video's schedule shift, and the sound's.
pub const SHIFT: f32 = 12.0;
pub const SAMPLING: ModelSampling = ModelSampling::DiscreteFlow {
    shift: SHIFT,
    multiplier: 1000.0,
};
/// The lengths it is trained on, in frames.
pub const TRAINED: std::ops::RangeInclusive<usize> = 124..=362;
const AUDIO_SHIFT: f32 = 3.0;
/// The scale the sound is carried at.
const SCALE: f32 = SHIFT / AUDIO_SHIFT;
/// How a call splits its work, from what is quickest to what holds the least: rows a linear takes at once (a product
/// of the MLP's is 113 KB a row, so 0.9 GB for 8192), and the parts the heads are attended in. The result is the same.
const SPLITS: [(usize, usize); 7] = [
    (8192, 1),
    (8192, 2),
    (8192, 4),
    (8192, 8),
    (4096, 14),
    (2048, 28),
    (2048, 56),
];
/// What a call leaves free on the GPU past its own buffers.
const MARGIN: u64 = 512 << 20;

/// A video latent's sizes: [24, frames, h, w], and the sound's [32, 2, audio].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoShape {
    pub frames: usize,
    pub h: usize,
    pub w: usize,
    pub audio: usize,
}

/// The first number of video frames the model makes (17 k + 5) that lasts `hundredths` of a second.
pub fn frames_for(hundredths: usize) -> usize {
    let n = (hundredths * FPS as usize).div_ceil(100).max(5);
    n + (17 - (n + 12) % 17) % 17
}

impl VideoShape {
    /// The latent of `frames` (17 k + 5) video frames of `width` x `height` pixels (multiples of 32).
    pub fn of(width: usize, height: usize, frames: usize) -> VideoShape {
        VideoShape {
            frames: (frames - 5) / 17 * 5 + 2,
            h: height / 16,
            w: width / 16,
            // (the frames' seconds at 40 a second, rounded)
            audio: (frames * AUDIO_RATE * 2 + FPS as usize) / (2 * FPS as usize),
        }
    }

    /// The shape of a video's latent and its sound's.
    pub fn of_latent(video: &Tensor, audio: &Tensor) -> Result<VideoShape> {
        let ([c, frames, h, w], [ac, ears, audio]) =
            (video.shape.dims4("video latent")?, audio.shape.dims3("audio latent")?);
        ensure!(
            c == 24 && ac == 32 && ears == 2,
            "MiniMax-H3's video latent has 24 channels and its sound's 32 x 2, not {c} and {ac} x {ears}"
        );
        Ok(VideoShape { frames, h, w, audio })
    }

    /// The video frames it decodes to.
    pub fn video_frames(&self) -> usize {
        (self.frames - 2) / 5 * 17 + 5
    }

    pub fn video_values(&self) -> usize {
        24 * self.frames * self.h * self.w
    }

    pub fn audio_values(&self) -> usize {
        64 * self.audio
    }

    /// The carried vector's length.
    pub fn values(&self) -> usize {
        self.video_values() + self.audio_values()
    }

    fn video_rows(&self) -> usize {
        self.frames * (self.h / 2) * (self.w / 2)
    }
}

/// The places of `n` patches along a side of `n` patches of a picture of h x w: 32 to the square root of its area,
/// centred.
fn axis(n: usize, area: f64) -> impl Fn(usize) -> f64 {
    let ratio = 2.0 * n as f64 / area;
    move |i| (i as f64 * (ratio / n as f64) + (1.0 - ratio) / 2.0) * 32.0
}

/// A prompt for the video model: the text encoder's states, which of their rows are pictures (each one's first row and
/// its rows, its opening and closing tokens among them), and the frames it holds.
#[derive(Clone)]
pub struct Cond {
    pub text: Tensor,
    pub pictures: Vec<(usize, usize)>,
    pub held: Vec<Held>,
}

impl Cond {
    pub fn text(text: Tensor) -> Cond {
        Cond {
            text,
            pictures: vec![],
            held: vec![],
        }
    }

    /// `text` with a picture's rows at each of `spans` (first row and rows, without the tokens that open and close
    /// it) and the frames held.
    pub fn with_frames(text: Tensor, spans: &[(usize, usize)], held: Vec<Held>) -> Cond {
        Cond {
            text,
            pictures: spans.iter().map(|&(at, n)| (at - 1, n + 2)).collect(),
            held,
        }
    }

    /// Why this prompt's held frames do not fit a video of `shape`, when they do not.
    pub fn misfit(&self, shape: &VideoShape) -> Option<String> {
        let off = (self.held.iter())
            .find(|k| k.latent.shape.0 != [24, 1, shape.h, shape.w] || k.frame >= shape.video_frames())?;
        let [_, _, h, w] = off.latent.shape.dims4("a held frame").ok()?;
        Some(format!(
            "the prompt's first or last frame was made for another video ({} x {}, frame {}) than the latent's ({} x {}, \
             {} frames): wire the same latent into Encode video prompt and Sample",
            w * 16,
            h * 16,
            off.frame + 1,
            shape.w * 16,
            shape.h * 16,
            shape.video_frames()
        ))
    }
}

/// The prompt's tokens after `pictures` pictures, each a label and one image token between its opening and closing
/// ones (the label a text of its own to the tokenizer).
pub fn prompt_ids(tok: &tokenizers::Tokenizer, prompt: &str, pictures: usize) -> Result<Vec<u32>> {
    use crate::models::qwen3::te::{IMAGE_PAD, VISION_END, VISION_START};
    let ids = |s: &str| -> Result<Vec<u32>> {
        let t = tok
            .encode(s, false)
            .map_err(|e| crate::error::Error::Shape(format!("tokenizer: {e}")))?;
        Ok(t.get_ids().to_vec())
    };
    let mut all = Vec::new();
    for i in 1..=pictures {
        all.extend(ids(&format!("<Picture {i}>: "))?);
        all.extend([VISION_START, IMAGE_PAD, VISION_END]);
    }
    all.extend(ids(prompt)?);
    Ok(all)
}

/// A picture (`rgb`, h x w x 3) at a video's size as h x w x 3 floats in 0..1: stretched to it, or with `cut` the
/// middle of it in the video's shape.
pub fn to_canvas(rgb: &[u8], w: usize, h: usize, cw: usize, ch: usize, cut: bool) -> Vec<f32> {
    let (mut x0, mut y0) = (0, 0);
    if cut {
        let (have, want) = (w as f64 / h as f64, cw as f64 / ch as f64);
        if have > want {
            x0 = ((w as f64 - w as f64 * (want / have)) / 2.0).round_ties_even() as usize;
        } else if have < want {
            y0 = ((h as f64 - h as f64 * (have / want)) / 2.0).round_ties_even() as usize;
        }
    }
    let (iw, ih) = (w - 2 * x0, h - 2 * y0);
    let inner: Vec<u8> = (y0..y0 + ih)
        .flat_map(|y| &rgb[(y * w + x0) * 3..(y * w + x0 + iw) * 3])
        .copied()
        .collect();
    let px = if (iw, ih) == (cw, ch) {
        inner
    } else {
        crate::resize::lanczos_rgb(&inner, iw, ih, cw, ch)
    };
    px.iter().map(|v| *v as f32 / 255.0).collect()
}

/// A picture held in the video: the video frame it is, and its latent ([24, 1, h, w] at the video's size).
#[derive(Clone)]
pub struct Held {
    pub frame: usize,
    pub latent: Tensor,
}

/// A prompt ready for the calls of one sampling: its text refined, and its held frames as rows ([_, 96]).
pub struct Prompt {
    text: Tensor,
    pictures: Vec<(usize, usize)>,
    held: Vec<(usize, Tensor)>,
}

impl Prompt {
    /// Refined text alone.
    pub fn text(text: Tensor) -> Prompt {
        Prompt {
            text,
            pictures: vec![],
            held: vec![],
        }
    }

    /// Its rows: the text's, and the held frames'.
    fn rows(&self) -> [usize; 2] {
        [self.text.shape.0[0], self.held.iter().map(|(_, r)| r.shape.0[0]).sum()]
    }
}

/// How much of a held frame's rows is noise, which is also the sigma they are given while the video's is higher.
const HELD: f32 = 1e-3;

/// Every row's position (time, row, column): the text's at (row, 0, 0); then, all from the text's length on, the held
/// frames' (each where its video frame is), the sound's (a latent frame a unit of time, an ear at each edge of the
/// picture) and the video's (5/3 a video frame, a latent frame holding 1, 4, 4, 4 and 4 of them in turn).
fn positions(text: usize, held: impl Iterator<Item = usize>, s: &VideoShape) -> Vec<f32> {
    let (gh, gw) = (s.h / 2, s.w / 2);
    let area = ((s.h * s.w) as f64).sqrt();
    let (y, x) = (axis(gh, area), axis(gw, area));
    let mut pos = Vec::with_capacity(3 * (text + 2 * s.audio + s.video_rows()));
    for r in 0..text {
        pos.extend([r as f32, 0.0, 0.0]);
    }
    let plane = |pos: &mut Vec<f32>, t: f64| {
        for p in 0..gh * gw {
            pos.extend([t as f32, y(p / gw) as f32, x(p % gw) as f32]);
        }
    };
    for frame in held {
        plane(&mut pos, text as f64 + 5.0 / 3.0 * frame as f64);
    }
    for ear in [x(0), x(gw - 1)] {
        for t in 0..s.audio {
            pos.extend([(text + t) as f32, 0.0, ear as f32]);
        }
    }
    let mut t = text as f64;
    for f in 0..s.frames {
        plane(&mut pos, t);
        t += 5.0 / 3.0 * if f % 5 == 0 { 1.0 } else { 4.0 };
    }
    pos
}

/// The sound's sigma where the video's is `sigma`: the video's shift undone, the sound's applied.
fn audio_sigma(sigma: f32) -> f32 {
    let base = sigma / (SHIFT + sigma * (1.0 - SHIFT));
    AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)
}

fn go(e: &Engine, name: &str, n: usize, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    launch(
        &e.dev,
        &e.dev.function(&H3V, name)?,
        (n.div_ceil(256) as u32, 1, 1),
        256,
        0,
        args,
    )
}

/// The latents `lat` ([24, frames, h, w]) as rows of 96, a 2 x 2 patch of a frame each.
fn patchify(e: &Engine, lat: &Tensor, [frames, h, w]: [usize; 3]) -> Result<Tensor> {
    let n = lat.numel();
    let rows = Tensor::alloc(&e.dev, DType::F32, [n / 96, 96])?;
    let (xp, op, h, w, f, items) = (lat.ptr(), rows.ptr(), h as u32, w as u32, frames as u32, n as u64);
    go(
        e,
        "v_patchify",
        n,
        &mut [arg(&xp), arg(&op), arg(&h), arg(&w), arg(&f), arg(&items)],
    )?;
    Ok(rows)
}

/// A prompt's calls: its rows and the buffers for one size of video.
pub struct Run<'a> {
    model: &'a Sampler,
    prompt: &'a Prompt,
    shape: VideoShape,
    w: Work,
}

impl Sampler {
    /// Whether this is the video model (it has the sound's stream).
    pub fn is_video(&self) -> bool {
        self.audio.is_some()
    }

    /// `cond` ready for calls at `shape`: its text refined, its held frames with their trace of noise (`seed`'s, the
    /// same for each).
    pub fn video_prompt(&self, e: &Engine, cond: &Cond, shape: &VideoShape, seed: u64) -> Result<Prompt> {
        let mut held = Vec::with_capacity(cond.held.len());
        for k in &cond.held {
            ensure!(
                k.latent.shape.0 == [24, 1, shape.h, shape.w],
                "a held frame is {:?} in a video of {} x {} latents",
                k.latent.shape,
                shape.h,
                shape.w
            );
            let rows = patchify(e, &k.latent, [1, shape.h, shape.w])?;
            let n = rows.numel();
            let noise = Tensor::from_f32(&e.dev, rows.shape.clone(), &crate::torch_rng::randn(seed, n))?;
            let mixed = Tensor::alloc(&e.dev, DType::F32, rows.shape.clone())?;
            solvers::lincomb(e, &mixed, &[((1.0 - HELD) as f64, &rows), (HELD as f64, &noise)])?;
            held.push((k.frame, mixed));
        }
        Ok(Prompt {
            text: self.refine(e, &cond.text)?,
            pictures: cond.pictures.clone(),
            held,
        })
    }

    /// Readies the video model for calls with `prompt` at `shape`.
    pub fn video_run<'a>(&'a self, e: &Engine, prompt: &'a Prompt, shape: VideoShape) -> Result<Run<'a>> {
        self.video_run_in(e, prompt, shape, SPLITS[self.split_for(e, prompt, &shape, 0)])
    }

    /// Which of `SPLITS` fits the memory free now, from `first` on (the last when none does).
    fn split_for(&self, e: &Engine, prompt: &Prompt, shape: &VideoShape, first: usize) -> usize {
        let rows = prompt.rows().iter().sum::<usize>() + 2 * shape.audio + shape.video_rows();
        let available = e.dev.available_memory().unwrap_or(u64::MAX);
        // (a streamed model's blocks pass through beside the call's buffers)
        let window = if self.dit_res.streams() { e.weights.window() } else { 0 };
        let need = |k: usize| self.call_bytes(rows, SPLITS[k]) + MARGIN;
        let k = (first..SPLITS.len())
            .find(|k| need(*k).saturating_add(window) <= available)
            .unwrap_or(SPLITS.len() - 1);
        if SPLITS[k].1 > 1 {
            crate::elog!(
                "MiniMax-H3: {rows} rows beside {} MB free: the heads attended in {} parts",
                available >> 20,
                SPLITS[k].1
            );
        }
        // (and those kept on the GPU between passes take no more than what the buffers leave)
        if window > 0 && available < u64::MAX {
            let on = e.weights.parked_on_gpu();
            let room = on + available.saturating_sub(need(k)).max(window);
            e.weights.set_budget(e.weights.budget().min(room));
        }
        k
    }

    /// The GPU memory a call over `rows` rows takes beside the model's weights, split as `SPLITS` says.
    fn call_bytes(&self, rows: usize, (chunk, parts): (usize, usize)) -> u64 {
        let Dims { d, f, heads, .. } = self.dims;
        let wide = d.max(self.dims.ao());
        let cell = if self.fused() { 1 } else { 4 };
        // the rows, the attention's output, the next product's input, and small ones
        let held = rows * (4 * d + 4 * wide + cell * wide + 256);
        // queries, keys and values in F32, then as the attention reads them
        let attended = rows * heads.div_ceil(parts) * 128 * 16;
        let product = chunk.min(rows) * f * (8 + cell);
        (held + attended.max(product)) as u64
    }

    /// `video_run` split as given (rows a product takes, parts the heads are attended in: `SPLITS`).
    #[doc(hidden)]
    pub fn video_run_in<'a>(
        &'a self,
        e: &Engine,
        prompt: &'a Prompt,
        shape: VideoShape,
        (chunk, parts_of_heads): (usize, usize),
    ) -> Result<Run<'a>> {
        let [t, k] = prompt.rows();
        ensure!(
            self.is_video() && self.heads == 1,
            "this is not MiniMax-H3's video model (its image model takes an image's latent)"
        );
        ensure!(
            shape.h.is_multiple_of(2) && shape.w.is_multiple_of(2) && shape.frames > 0 && shape.audio > 0,
            "a video latent of {shape:?}"
        );
        let d = self.dims.d;
        let (a, v) = (2 * shape.audio, shape.video_rows());
        // (a block's modulation: the video's six chunks of D, the text's, the sound's)
        let part = |start, rows, text, set, base| Part {
            start,
            rows,
            text,
            set,
            base,
        };
        // (the text's rows that are pictures are modulated as the video's are)
        let mut parts = Vec::new();
        let mut at = 0;
        for &(start, n) in &prompt.pictures {
            ensure!(
                start >= at && start + n <= t,
                "a picture at rows {start} to {} of {t}",
                start + n
            );
            if start > at {
                parts.push(part(at, start - at, start - at, 0, 0));
            }
            parts.push(part(start, n, 0, 0, 0));
            at = start + n;
        }
        if t > at {
            parts.push(part(at, t - at, t - at, 0, 0));
        }
        if k > 0 {
            parts.push(part(t, k, 0, 2, 0));
        }
        parts.extend([part(t + k, a, 0, 1, 12 * d), part(t + k + a, v, 0, 0, 0)]);
        let rows = Rows {
            parts,
            pos: positions(t, prompt.held.iter().map(|h| h.0), &shape),
            chunk,
            heads: self.dims.heads.div_ceil(parts_of_heads),
        };
        Ok(Run {
            model: self,
            prompt,
            shape,
            w: self.work(e, rows, if k > 0 { 3 } else { 2 })?,
        })
    }
}

impl Run<'_> {
    /// The velocity of the carried latents `x` ([values]) at the video's `sigma`.
    pub fn velocity(&self, e: &Engine, x: &Tensor, sigma: f32) -> Result<Tensor> {
        let (m, s, w) = (self.model, &self.shape, &self.w);
        let audio = m.audio.as_ref().expect("the video model's");
        ensure!(
            x.dt == DType::F32 && x.numel() == s.values(),
            "the video model's latents are {:?}, expected {} values",
            x.shape,
            s.values()
        );
        let d = m.dims.d;
        let sigma = sigma.max(1e-6);
        let sa = audio_sigma(sigma);
        let carry = sa / sigma;
        let (nv, na) = (s.video_values(), s.audio_values());
        let flat = x.reshape([x.numel()])?;
        let (xv, xa) = (flat.slice0(0, nv)?, flat.slice0(nv, na)?);
        let [t, k] = self.prompt.rows();
        let (c, a, v) = (t + k, 2 * s.audio, s.video_rows());
        let (h, wd, fr, at) = (s.h as u32, s.w as u32, s.frames as u32, s.audio as u32);
        let alloc = |n: usize, k: usize| Tensor::alloc(&e.dev, DType::F32, [n, k]);

        // the rows: text, held frames, sound, video
        bk::bias(e, &self.prompt.text, &m.zeros, &w.x, d as u32, 0, t as u32)?;
        let mut to = t;
        for (_, rows) in &self.prompt.held {
            let n = rows.shape.0[0];
            Sampler::project(e, rows, [n, 96, d], (&m.patch_w, &m.patch_b), &w.x, to)?;
            to += n;
        }
        {
            let rv = patchify(e, &xv, [s.frames, s.h, s.w])?;
            let ra = alloc(a, 32)?;
            Sampler::project(e, &rv, [v, 96, d], (&m.patch_w, &m.patch_b), &w.x, c + a)?;
            let (xp, op, n) = (xa.ptr(), ra.ptr(), na as u64);
            go(
                e,
                "v_audio_rows",
                na,
                &mut [arg(&xp), arg(&op), arg(&carry), arg(&at), arg(&n)],
            )?;
            Sampler::project(e, &ra, [a, 32, d], (&audio.patch_w, &audio.patch_b), &w.x, c)?;
        }
        let (tv, ta) = (m.te(e, sigma)?, m.te(e, sa)?);
        if k > 0 {
            m.run_blocks(e, w, &[&tv, &ta, &m.te(e, sigma.min(HELD))?])?;
        } else {
            m.run_blocks(e, w, &[&tv, &ta])?;
        }

        // each stream's rows through the final norm at its own time and its head
        let out = Tensor::alloc(&e.dev, DType::F32, [s.values()])?;
        let (ov, oa) = (out.slice0(0, nv)?, out.slice0(nv, na)?);
        m.final_norm(e, w, &ta, c, a, &w.act)?;
        let ra = alloc(a, 32)?;
        Sampler::project(e, &w.act, [a, d, 32], (&audio.out_w, &audio.out_b), &ra, 0)?;
        let (rp, xp, op, n) = (ra.ptr(), xa.ptr(), oa.ptr(), na as u64);
        go(
            e,
            "v_audio_velocity",
            na,
            &mut [
                arg(&rp),
                arg(&xp),
                arg(&op),
                arg(&carry),
                arg(&SCALE),
                arg(&sa),
                arg(&at),
                arg(&n),
            ],
        )?;
        m.final_norm(e, w, &tv, c + a, v, &w.act)?;
        let rv = alloc(v, 96)?;
        Sampler::project(e, &w.act, [v, d, 96], (&m.head_w, &m.head_b), &rv, 0)?;
        let (rp, op, n) = (rv.ptr(), ov.ptr(), nv as u64);
        go(
            e,
            "v_velocity",
            nv,
            &mut [arg(&rp), arg(&op), arg(&h), arg(&wd), arg(&fr), arg(&n)],
        )?;
        Ok(out)
    }
}

/// The starting noise for a seed: the video's values, then the sound's, drawn on from one generator.
pub fn noise(e: &Engine, s: &VideoShape, seed: u64) -> Result<Tensor> {
    let v = crate::torch_rng::randn_parts(seed, &[s.video_values(), s.audio_values()]).concat();
    Tensor::from_f32(&e.dev, [v.len()], &v)
}

/// The sampled vector as the two latents, the video's [24, frames, h, w] and the sound's [32, 2, audio] at its own scale.
pub fn split(e: &Engine, x: &Tensor, s: &VideoShape) -> Result<(Tensor, Tensor)> {
    let (nv, na) = (s.video_values(), s.audio_values());
    let copy = |start: usize, n: usize, f: f32, shape: &[usize]| -> Result<Tensor> {
        let o = Tensor::alloc(&e.dev, DType::F32, shape.to_vec())?;
        crate::sampling::solvers::lincomb(e, &o, &[(f as f64, &x.slice0(start, n)?.reshape(shape.to_vec())?)])?;
        Ok(o)
    };
    Ok((
        copy(0, nv, 1.0, &[24, s.frames, s.h, s.w])?,
        copy(nv, na, 1.0 / SCALE, &[32, 2, s.audio])?,
    ))
}

/// The two latents as the sampled vector (`split`'s inverse).
pub fn join(e: &Engine, video: &Tensor, audio: &Tensor, s: &VideoShape) -> Result<Tensor> {
    let (nv, na) = (s.video_values(), s.audio_values());
    let x = Tensor::alloc(&e.dev, DType::F32, [s.values()])?;
    crate::sampling::solvers::lincomb(e, &x.slice0(0, nv)?, &[(1.0, &video.reshape([nv])?)])?;
    crate::sampling::solvers::lincomb(e, &x.slice0(nv, na)?, &[(SCALE as f64, &audio.reshape([na])?)])?;
    Ok(x)
}

/// What sampling is guided by: the prompt, and with `cfg` other than 1 a negative prompt.
pub struct Guidance<'a> {
    pub cond: &'a Prompt,
    pub uncond: Option<&'a Prompt>,
    pub cfg: f32,
}

/// Samples from `x` (the carried noise), in place, with `kind` over `sigmas`. `each(step, steps, preview)` is called
/// after every step (from 1), and an error from it ends sampling.
#[allow(clippy::too_many_arguments)]
pub fn sample<'a>(
    e: &Engine,
    dit: &'a Sampler,
    kind: solvers::Sampler,
    g: &Guidance<'a>,
    s: &VideoShape,
    x: &Tensor,
    sigmas: &[f32],
    seed: u64,
    mut each: impl FnMut(usize, usize, Option<Preview>) -> Result<()>,
) -> Result<()> {
    let last: RefCell<Option<Preview>> = RefCell::new(None);
    // (kept between calls; with a negative prompt each call makes its own: two at once would be gigabytes more)
    let kept: RefCell<Option<Run>> = RefCell::new(None);
    let first = std::cell::Cell::new(0);
    let call = |prompt: &'a Prompt, x: &Tensor, sigma: f32| -> Result<Tensor> {
        if let Some(run) = &*kept.borrow() {
            match run.velocity(e, x, sigma) {
                Err(Error::OutOfMemory(_)) if dit.dit_res.streams() => {}
                r => return r,
            }
        }
        // (the GPU found full, by what else uses it or by how its free memory lies: the call again, holding less. A
        // model kept on the GPU goes first: the executor lets it go and runs the node again)
        loop {
            if kept.take().is_some() {
                make_room(e, &first);
            }
            let k = dit.split_for(e, prompt, s, first.get());
            first.set(k);
            let r = dit.video_run_in(e, prompt, *s, SPLITS[k]).and_then(|run| {
                let v = run.velocity(e, x, sigma)?;
                Ok((run, v))
            });
            match r {
                Ok((run, v)) => {
                    if g.uncond.is_none() {
                        kept.replace(Some(run));
                    }
                    return Ok(v);
                }
                Err(Error::OutOfMemory(_)) if dit.dit_res.streams() && k + 1 < SPLITS.len() => make_room(e, &first),
                Err(err) => return Err(err),
            }
        }
    };
    let mut model = |x: &Tensor, sigma: f32| -> Result<Pred> {
        let vc = call(g.cond, x, sigma)?;
        let vu = g.uncond.map(|u| call(u, x, sigma)).transpose()?;
        // the end this call points to: x - sigma v
        let nv = s.video_values();
        let end = Tensor::alloc(&e.dev, DType::F32, [nv])?;
        let (xv, c) = (x.slice0(0, nv)?, vc.slice0(0, nv)?);
        let (sigma, cfg) = (sigma as f64, g.cfg as f64);
        match &vu {
            None => solvers::lincomb(e, &end, &[(1.0, &xv), (-sigma, &c)])?,
            Some(u) => solvers::lincomb(
                e,
                &end,
                &[
                    (1.0, &xv),
                    (-sigma * cfg, &c),
                    (-sigma * (1.0 - cfg), &u.slice0(0, nv)?),
                ],
            )?,
        }
        *last.borrow_mut() = Some(preview(&end.to_f32()?, s));
        Ok(Pred { vc, vu, cfg: g.cfg })
    };
    solvers::sample(
        e,
        kind,
        &SAMPLING,
        x,
        sigmas,
        None,
        &mut model,
        // er_sde's noise: its own draw for each step
        &mut |k| noise(e, s, seed ^ 0x9E37_79B9u64.wrapping_mul(k as u64 + 1)),
        &mut |k, n, _| each(k, n, last.borrow_mut().take()),
    )
}

/// After a call that found the GPU full: the memory it held given back, and the next one split further (`SPLITS`).
fn make_room(e: &Engine, first: &std::cell::Cell<usize>) {
    let _ = e.dev.synchronize();
    crate::device::trim_pool(&e.dev.ctx);
    let k = (first.get() + 1).min(SPLITS.len() - 1);
    crate::elog!(
        "MiniMax-H3: the GPU's memory was full with the heads attended in {} parts: trying {}",
        SPLITS[first.get()].1,
        SPLITS[k].1
    );
    first.set(k);
}

/// What the middle latent frame looks like at sigma `s`, from the sampled vector there and its velocity's estimate of
/// the end: x0 on the host ([24, frames, h, w]), a pixel a latent cell.
pub fn preview(x0: &[f32], s: &VideoShape) -> Preview {
    let plane = s.h * s.w;
    let f = s.frames / 2;
    let rgb = latent_rgb(plane, |c, p| x0[(c * s.frames + f) * plane + p]);
    Preview {
        w: s.w as u32,
        h: s.h as u32,
        rgb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lengths go up to the model's own: 17 k + 5 frames, and the latents of them.
    #[test]
    fn a_length_goes_up_to_the_models_grid() {
        assert_eq!(frames_for(500), 124);
        assert_eq!(frames_for(1), 5);
        assert_eq!(frames_for(1000), 243);
        for h in 1..2000 {
            let n = frames_for(h);
            assert_eq!(n % 17, 5);
            assert!(n * 100 >= h * 24 && (n == 5 || (n - 17) * 100 < h * 24), "{h}: {n}");
            assert_eq!(VideoShape::of(1344, 768, n).video_frames(), n);
        }
        let s = VideoShape::of(1344, 768, 124);
        assert_eq!((s.frames, s.h, s.w, s.audio), (37, 48, 84, 207));
    }

    /// A held picture fills the video's size: stretched, or cut to its shape about the middle.
    #[test]
    fn a_picture_is_stretched_or_cut_to_the_canvas() {
        // four columns, 0 to 3, two rows high
        let rgb: Vec<u8> = (0..8).flat_map(|i| [(i % 4) as u8 * 51; 3]).collect();
        let cut = to_canvas(&rgb, 4, 2, 2, 2, true);
        assert_eq!(cut, [0.2, 0.2, 0.2, 0.4, 0.4, 0.4].repeat(2));
        assert_eq!(to_canvas(&rgb, 4, 2, 4, 2, false).len(), 24);
        let wide = to_canvas(&rgb, 4, 2, 2, 2, false);
        assert!(wide[0] < 0.2 && wide[3] > 0.4, "{wide:?}");
    }

    /// The sound's schedule: the same ends as the video's, less noise between.
    #[test]
    fn the_sounds_sigma_follows_its_own_shift() {
        assert_eq!(audio_sigma(1.0), 1.0);
        // base 0.5: 12 * .5 / 6.5 and 3 * .5 / 2
        assert!((audio_sigma(6.0 / 6.5) - 0.75).abs() < 1e-6);
    }
}
