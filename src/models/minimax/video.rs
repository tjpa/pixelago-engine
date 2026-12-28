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
/// its rows, its opening and closing tokens among them), the frames it holds, and what it refers to, in the prompt's
/// order.
#[derive(Clone)]
pub struct Cond {
    pub text: Tensor,
    pub pictures: Vec<(usize, usize)>,
    pub held: Vec<Held>,
    pub heard: Vec<HeldSound>,
    pub refs: Vec<Ref>,
}

/// The latents of what a prompt refers to: a picture's or a clip's [24, frames, h, w], each at a size of its own, and
/// a sound's [32, 2, frames], each at its own length.
#[derive(Clone)]
pub enum Ref {
    Picture(Tensor),
    Clip { video: Tensor, sound: Option<Tensor> },
    Sound(Tensor),
}

impl Cond {
    pub fn text(text: Tensor) -> Cond {
        Cond {
            text,
            pictures: vec![],
            held: vec![],
            heard: vec![],
            refs: vec![],
        }
    }

    /// `text` with a picture's rows at each of `spans` (first row and rows, without the tokens that open and close
    /// it) and the frames held.
    pub fn with_frames(text: Tensor, spans: &[(usize, usize)], held: Vec<Held>) -> Cond {
        Cond {
            text,
            pictures: spans.iter().map(|&(at, n)| (at - 1, n + 2)).collect(),
            held,
            heard: vec![],
            refs: vec![],
        }
    }

    /// `text` with a picture's rows at each of `spans` (as `with_frames` takes them) and what it refers to.
    pub fn with_references(text: Tensor, spans: &[(usize, usize)], refs: Vec<Ref>) -> Cond {
        Cond {
            refs,
            ..Cond::with_frames(text, spans, vec![])
        }
    }

    /// This with `new` held too, and the first frames of what gave way to it: what is held at any of its frames, and
    /// what is of another size.
    pub fn hold(&self, new: Held) -> (Cond, Vec<usize>) {
        let stays = |k: &Held| {
            let apart = k.frame + k.frames() <= new.frame || new.frame + new.frames() <= k.frame;
            apart && k.latent.shape.0[2..] == new.latent.shape.0[2..]
        };
        let (mut held, gone): (Vec<_>, Vec<_>) = self.held.iter().cloned().partition(stays);
        held.push(new);
        (Cond { held, ..self.clone() }, gone.iter().map(|k| k.frame).collect())
    }

    /// This with the sound `new` held too, and the frames at which the sounds began that gave way to it: those heard
    /// at the same time.
    pub fn hold_sound(&self, new: HeldSound) -> (Cond, Vec<usize>) {
        let stays = |k: &HeldSound| k.thirds().end <= new.thirds().start || new.thirds().end <= k.thirds().start;
        let (mut heard, gone): (Vec<_>, Vec<_>) = self.heard.iter().cloned().partition(stays);
        heard.push(new);
        (Cond { heard, ..self.clone() }, gone.iter().map(|k| k.frame).collect())
    }

    /// Why what this prompt holds does not fit a video of `shape`, when it does not.
    pub fn misfit(&self, shape: &VideoShape) -> Option<String> {
        if let Some(k) = self.heard.iter().find(|k| k.thirds().end > 3 * shape.audio) {
            return Some(format!(
                "the conditioning holds a sound from {:.1} to {:.1} seconds, and the latent's video is {:.1} seconds long. \
                 Put a Frame guide between them, with this latent and the sound, to hold as much of it as fits",
                k.frame as f64 / FPS as f64,
                k.thirds().end as f64 / (3 * AUDIO_RATE) as f64,
                shape.video_frames() as f64 / FPS as f64
            ));
        }
        let off = (self.held.iter())
            .find(|k| k.latent.shape.0[2..] != [shape.h, shape.w] || k.frame + k.frames() > shape.video_frames())?;
        let [_, _, h, w] = off.latent.shape.dims4("a held frame").ok()?;
        Some(format!(
            "the conditioning holds frame {} of a video of {} x {}, and the latent is {} x {} with {} frames. Put a Frame \
             guide between them, with this latent, to hold the frame at its size",
            off.frame + off.frames() - 1,
            w * 16,
            h * 16,
            shape.w * 16,
            shape.h * 16,
            shape.video_frames()
        ))
    }
}

/// What a prompt's text says of one thing it refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Picture,
    Sound,
    /// its frames, of which the text encoder sees a picture a second, each made of two half a second apart (the last of
    /// an odd number twice); and whether its sound goes with it, which is counted with the sounds
    Clip {
        frames: usize,
        sound: bool,
    },
}

/// The frames a second of a clip that the text encoder sees, two to a picture.
const SEEN_FPS: usize = 2;

/// The frames of a clip of `frames` that the text encoder sees.
pub fn seen_frames(frames: usize) -> impl Iterator<Item = usize> {
    (0..frames).step_by(FPS as usize / SEEN_FPS)
}

/// The prompt's tokens after those of what it refers to: a picture's label and one image token between its opening and
/// closing ones (each label a text of its own to the tokenizer); a sound's label alone; and a clip's, after its sound's,
/// with each of its pictures after the time it shows.
pub fn prompt_ids(tok: &tokenizers::Tokenizer, prompt: &str, refs: &[Label]) -> Result<Vec<u32>> {
    use crate::models::qwen3::te::{IMAGE_PAD, VISION_END, VISION_START};
    let ids = |s: &str| -> Result<Vec<u32>> {
        let t = tok
            .encode(s, false)
            .map_err(|e| crate::error::Error::Shape(format!("tokenizer: {e}")))?;
        Ok(t.get_ids().to_vec())
    };
    let mut all = Vec::new();
    let (mut pictures, mut sounds, mut clips) = (0, 0, 0);
    let picture = [VISION_START, IMAGE_PAD, VISION_END];
    for r in refs {
        if matches!(r, Label::Sound | Label::Clip { sound: true, .. }) {
            sounds += 1;
            all.extend(ids(&format!("<Audio {sounds}>: "))?);
        }
        match r {
            Label::Picture => {
                pictures += 1;
                all.extend(ids(&format!("<Picture {pictures}>: "))?);
                all.extend(picture);
            }
            Label::Sound => {}
            Label::Clip { frames, .. } => {
                clips += 1;
                all.extend(ids(&format!("<Video {clips}>: "))?);
                let seen = seen_frames(*frames).count();
                for k in (0..seen).step_by(2) {
                    // (between its two frames' times)
                    let at = (k + (k + 1).min(seen - 1)) as f64 / 2.0 / SEEN_FPS as f64;
                    all.extend(ids(&format!("<{at:.1} seconds>"))?);
                    all.extend(picture);
                }
            }
        }
    }
    all.extend(ids(prompt)?);
    Ok(all)
}

/// A picture or a clip held in the video: the video frame it is or begins at, and its latent ([24, frames, h, w] at the
/// video's size, one frame of it a picture).
#[derive(Clone)]
pub struct Held {
    pub frame: usize,
    pub latent: Tensor,
}

impl Held {
    /// The video frames it holds.
    fn frames(&self) -> usize {
        (0..self.latent.shape.0[1]).map(frames_of).sum()
    }
}

/// A sound held in the video: the video frame it begins at, and its latent ([32, 2, frames]).
#[derive(Clone)]
pub struct HeldSound {
    pub frame: usize,
    pub latent: Tensor,
}

impl HeldSound {
    /// The first `frames` latent frames of `latent` (all, when it has no more), from the video's `frame` on.
    pub fn cut(e: &Engine, frame: usize, latent: &Tensor, frames: usize) -> Result<HeldSound> {
        let [c, ears, of] = latent.shape.dims3("a sound's latent")?;
        if of <= frames {
            return Ok(HeldSound {
                frame,
                latent: latent.clone(),
            });
        }
        let kept: Vec<f32> = (latent.to_f32()?.chunks(of))
            .flat_map(|ear| ear[..frames].to_vec())
            .collect();
        Ok(HeldSound {
            frame,
            latent: Tensor::from_f32(&e.dev, [c, ears, frames], &kept)?,
        })
    }

    /// When it is heard, in thirds of a latent frame (a video frame is five).
    fn thirds(&self) -> std::ops::Range<usize> {
        let start = 5 * self.frame;
        start..start + 3 * self.latent.shape.0[2]
    }
}

/// The latent frames of a sound that end within `frames` video frames.
pub fn sound_within(frames: usize) -> usize {
    5 * frames / 3
}

/// How large a reference picture is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefSize {
    /// At most the video's area
    Video,
    /// At most 2048 pixels on its short side: more of its detail, and many more rows in every call
    Large,
}

/// The size a reference picture of `w` x `h` is taken at for a video of `area` pixels: its own or smaller, its shape
/// kept, but for the sides going to the nearest multiple of 32.
pub fn reference_size(w: usize, h: usize, size: RefSize, area: usize) -> (usize, usize) {
    let scale = match size {
        RefSize::Video => (area as f64 / (w * h) as f64).sqrt(),
        RefSize::Large => 2048.0 / w.min(h) as f64,
    };
    let side = |n: usize| ((n as f64 * scale.min(1.0) / 32.0).round_ties_even() as usize).max(1) * 32;
    (side(w), side(h))
}

/// The size a clip of `w` x `h` is taken at, for a video of `area` pixels where `size` follows the video's: its own, or
/// brought down to 768 on its short side and 768 x 1344 in all, the sides going to the nearest multiple of 32.
pub fn clip_size(w: usize, h: usize, size: RefSize, area: usize) -> (usize, usize) {
    const SHORT: f64 = 768.0;
    let most = SHORT * 1344.0;
    let side = |n: f64| ((n / 32.0).round_ties_even() as usize).max(1) * 32;
    let ratio = w as f64 / h as f64;
    let (nw, nh) = ((SHORT * ratio).max(SHORT), (SHORT / ratio).max(SHORT));
    let down = (most / (nw * nh)).sqrt().min(1.0);
    let (cw, ch) = (side(nw * down), side(nh * down));
    let (cw, ch) = if w * h < cw * ch {
        (side(w as f64), side(h as f64))
    } else {
        (cw, ch)
    };
    if size == RefSize::Video && cw * ch > area {
        return reference_size(w, h, RefSize::Video, area);
    }
    (cw, ch)
}

/// The frames taken of a clip of `len` at `fps`, for a video of `frames`: the one shown at each 24th of a second, no
/// more than the video has, their number one the model makes (17 k + 5). None for a clip of less than 5.
pub fn clip_frames(len: usize, fps: f64, frames: usize) -> Option<Vec<usize>> {
    let shown = |i: usize| (i as f64 * fps / FPS as f64 + 1e-6) as usize;
    let n = (0..frames).take_while(|i| shown(*i) < len).count();
    let n = n.checked_sub(5)? / 17 * 17 + 5;
    Some((0..n).map(shown).collect())
}

/// The first reference of a `kind` ("Picture", "Video" or "Audio") that `prompt` names (`<Picture n>`) and that is not one of
/// its `count`.
pub fn unknown_reference(prompt: &str, kind: &str, count: usize) -> Option<usize> {
    (prompt.split(&format!("<{kind} ")).skip(1))
        .filter_map(|rest| rest.split_once('>')?.0.parse().ok())
        .find(|n| !(1..=count).contains(n))
}

/// A prompt ready for the calls of one sampling: its text refined, and its held frames and its references as rows
/// ([_, 96]; a sound's [_, 32], an ear after the other).
pub struct Prompt {
    text: Tensor,
    pictures: Vec<(usize, usize)>,
    /// the pictures and clips held: the video frame each begins at, its latent frames and its rows
    held: Vec<(usize, usize, Tensor)>,
    /// the sounds held: the video frame each begins at and its latent frames (its rows are the first of `sounds`)
    heard: Vec<(usize, usize)>,
    /// the references' rows, the pictures' and clips' and then the sounds', and what they are in order
    seen: Vec<Tensor>,
    sounds: Vec<Tensor>,
    refs: Vec<Place>,
}

/// What one reference takes up: a picture's or a clip's latent height and width, a clip's latent frames, and its
/// sound's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Place {
    size: Option<[usize; 2]>,
    frames: Option<usize>,
    sound: usize,
}

/// The video frames that latent frame `f` of a video or a clip holds.
fn frames_of(f: usize) -> usize {
    if f.is_multiple_of(5) { 1 } else { 4 }
}

/// How long latent frame `f` of a video or a clip lasts, in units of the positions' time (a sound's latent frame).
fn span(f: usize) -> f64 {
    5.0 / 3.0 * frames_of(f) as f64
}

impl Place {
    /// The time it takes up.
    fn lasts(&self) -> f64 {
        let seen: f64 = match (self.size, self.frames) {
            (Some(_), None) => 1.0,
            (_, frames) => (0..frames.unwrap_or(0)).map(span).sum(),
        };
        seen.max(self.sound as f64)
    }
}

impl Prompt {
    /// Refined text alone.
    pub fn text(text: Tensor) -> Prompt {
        Prompt {
            text,
            pictures: vec![],
            held: vec![],
            heard: vec![],
            seen: vec![],
            sounds: vec![],
            refs: vec![],
        }
    }

    /// The picture rows that are given, not made: the held frames', then the references'.
    fn given(&self) -> impl Iterator<Item = &Tensor> {
        (self.held.iter().map(|k| &k.2)).chain(&self.seen)
    }

    /// Its rows: the text's, the pictures' given and the sounds'.
    fn rows(&self) -> [usize; 3] {
        [
            self.text.shape.0[0],
            self.given().map(|r| r.shape.0[0]).sum(),
            self.sounds.iter().map(|r| r.shape.0[0]).sum(),
        ]
    }
}

/// How much of a held frame's or a reference's rows is noise, which is also the sigma they are given while the video's is higher.
const HELD: f32 = 1e-3;

/// Every row's position (time, row, column): the text's at (row, 0, 0); then what it refers to, one after the other, a
/// picture a unit of time, a sound one for each of its latent frames, and a clip and its sound beginning together and
/// taking the longer's; then, all from there on, the sound's (a latent frame a unit of time, an ear at each edge of the
/// picture) and the video's (5/3 a video frame, a latent frame holding 1, 4, 4, 4 and 4 of them in turn). The rows are
/// in the calls' order: the text, the pictures and clips held (`held`: the video frame each begins at, and its latent
/// frames), the pictures and clips referred to, the sounds held (`heard`, likewise), those referred to, the sound and
/// the video.
fn positions(
    text: usize,
    held: &[(usize, usize)],
    heard: &[(usize, usize)],
    refs: &[Place],
    s: &VideoShape,
) -> Vec<f32> {
    let mut pos = Vec::with_capacity(3 * (text + 2 * s.audio + s.video_rows()));
    for r in 0..text {
        pos.extend([r as f32, 0.0, 0.0]);
    }
    let plane = |pos: &mut Vec<f32>, t: f64, [h, w]: [usize; 2]| {
        let area = ((h * w) as f64).sqrt();
        let (y, x) = (axis(h / 2, area), axis(w / 2, area));
        for p in 0..(h / 2) * (w / 2) {
            pos.extend([t as f32, y(p / (w / 2)) as f32, x(p % (w / 2)) as f32]);
        }
    };
    let clip = |pos: &mut Vec<f32>, mut t: f64, frames: usize, size: [usize; 2]| {
        for f in 0..frames {
            plane(pos, t, size);
            t += span(f);
        }
    };
    // (an ear at each edge of the picture it goes with)
    let ears = |pos: &mut Vec<f32>, t: f64, frames: usize, [h, w]: [usize; 2]| {
        let x = axis(w / 2, ((h * w) as f64).sqrt());
        for ear in [x(0), x(w / 2 - 1)] {
            for f in 0..frames {
                pos.extend([(t + f as f64) as f32, 0.0, ear as f32]);
            }
        }
    };
    let mut start = text as f64;
    let at: Vec<(f64, &Place)> = (refs.iter())
        .map(|r| {
            let t = start;
            start += r.lasts();
            (t, r)
        })
        .collect();
    let own = [s.h, s.w];
    let shown = |frame: usize| start + 5.0 / 3.0 * frame as f64;
    for (frame, frames) in held {
        clip(&mut pos, shown(*frame), *frames, own);
    }
    for (t, r) in &at {
        if let Some(size) = r.size {
            clip(&mut pos, *t, r.frames.unwrap_or(1), size);
        }
    }
    for (frame, frames) in heard {
        ears(&mut pos, shown(*frame), *frames, own);
    }
    for (t, r) in &at {
        ears(&mut pos, *t, r.sound, r.size.unwrap_or(own));
    }
    ears(&mut pos, start, s.audio, own);
    clip(&mut pos, start, s.frames, own);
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

/// The values of a sound's latent ([32, 2, frames]) times `scale` as rows of 32, an ear's frames after the other's.
fn audio_rows(e: &Engine, lat: &Tensor, frames: usize, scale: f32) -> Result<Tensor> {
    let n = lat.numel();
    let rows = Tensor::alloc(&e.dev, DType::F32, [n / 32, 32])?;
    let (xp, op, at, items) = (lat.ptr(), rows.ptr(), frames as u32, n as u64);
    go(
        e,
        "v_audio_rows",
        n,
        &mut [arg(&xp), arg(&op), arg(&scale), arg(&at), arg(&items)],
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

    /// `cond` ready for calls at `shape`: its text refined, its held frames and references with their trace of noise
    /// (`seed`'s, begun again for each).
    pub fn video_prompt(&self, e: &Engine, cond: &Cond, shape: &VideoShape, seed: u64) -> Result<Prompt> {
        let given = |latent: &Tensor, [frames, h, w]: [usize; 3]| -> Result<Tensor> {
            let rows = patchify(e, latent, [frames, h, w])?;
            let n = rows.numel();
            let noise = Tensor::from_f32(&e.dev, rows.shape.clone(), &crate::torch_rng::randn(seed, n))?;
            let mixed = Tensor::alloc(&e.dev, DType::F32, rows.shape.clone())?;
            solvers::lincomb(e, &mixed, &[((1.0 - HELD) as f64, &rows), (HELD as f64, &noise)])?;
            Ok(mixed)
        };
        let mut held = Vec::with_capacity(cond.held.len());
        for k in &cond.held {
            let frames = k.latent.shape.dims4("a held frame")?[1];
            ensure!(
                frames > 0 && k.latent.shape.0 == [24, frames, shape.h, shape.w],
                "a held frame is {:?} in a video of {} x {} latents",
                k.latent.shape,
                shape.h,
                shape.w
            );
            held.push((k.frame, frames, given(&k.latent, [frames, shape.h, shape.w])?));
        }
        let (mut seen, mut sounds, mut refs) = (vec![], vec![], vec![]);
        let mut look = |z: &Tensor, clip: bool| -> Result<Place> {
            let [c, frames, h, w] = z.shape.dims4("a reference")?;
            ensure!(
                c == 24 && frames > 0 && (clip || frames == 1) && h.is_multiple_of(2) && w.is_multiple_of(2),
                "a reference {}'s latent is {:?}",
                if clip { "clip" } else { "picture" },
                z.shape
            );
            seen.push(given(z, [frames, h, w])?);
            Ok(Place {
                size: Some([h, w]),
                frames: clip.then_some(frames),
                sound: 0,
            })
        };
        // (a sound is given as it is, with no noise)
        let mut hear = |z: &Tensor| -> Result<usize> {
            let [c, ears, frames] = z.shape.dims3("a reference sound")?;
            ensure!(c == 32 && ears == 2 && frames > 0, "a sound's latent is {:?}", z.shape);
            sounds.push(audio_rows(e, z, frames, 1.0)?);
            Ok(frames)
        };
        let mut heard = Vec::with_capacity(cond.heard.len());
        for k in &cond.heard {
            heard.push((k.frame, hear(&k.latent)?));
        }
        for r in &cond.refs {
            refs.push(match r {
                Ref::Picture(z) => look(z, false)?,
                Ref::Clip { video, sound } => Place {
                    sound: sound.as_ref().map_or(Ok(0), &mut hear)?,
                    ..look(video, true)?
                },
                Ref::Sound(z) => Place {
                    sound: hear(z)?,
                    ..Place::default()
                },
            });
        }
        Ok(Prompt {
            text: self.refine(e, &cond.text)?,
            pictures: cond.pictures.clone(),
            held,
            heard,
            seen,
            sounds,
            refs,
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
        let [t, k, heard] = prompt.rows();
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
        // (the sets of `velocity`: the video's time, the sound's, the pictures' given, the sounds' given)
        if heard > 0 {
            parts.push(part(t + k, heard, 0, 2 + (k > 0) as usize, 12 * d));
        }
        let c = t + k + heard;
        parts.extend([part(c, a, 0, 1, 12 * d), part(c + a, v, 0, 0, 0)]);
        let rows = Rows {
            parts,
            pos: positions(
                t,
                &prompt.held.iter().map(|h| (h.0, h.1)).collect::<Vec<_>>(),
                &prompt.heard,
                &prompt.refs,
                &shape,
            ),
            chunk,
            heads: self.dims.heads.div_ceil(parts_of_heads),
        };
        Ok(Run {
            model: self,
            prompt,
            shape,
            w: self.work(e, rows, 2 + (k > 0) as usize + (heard > 0) as usize)?,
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
        let [t, k, heard] = self.prompt.rows();
        let (c, a, v) = (t + k + heard, 2 * s.audio, s.video_rows());
        let (h, wd, fr, at) = (s.h as u32, s.w as u32, s.frames as u32, s.audio as u32);
        let alloc = |n: usize, k: usize| Tensor::alloc(&e.dev, DType::F32, [n, k]);

        // the rows: text, held frames, references, their sounds, sound, video
        bk::bias(e, &self.prompt.text, &m.zeros, &w.x, d as u32, 0, t as u32)?;
        let mut to = t;
        for rows in self.prompt.given() {
            let n = rows.shape.0[0];
            Sampler::project(e, rows, [n, 96, d], (&m.patch_w, &m.patch_b), &w.x, to)?;
            to += n;
        }
        for rows in &self.prompt.sounds {
            let n = rows.shape.0[0];
            Sampler::project(e, rows, [n, 32, d], (&audio.patch_w, &audio.patch_b), &w.x, to)?;
            to += n;
        }
        {
            let rv = patchify(e, &xv, [s.frames, s.h, s.w])?;
            Sampler::project(e, &rv, [v, 96, d], (&m.patch_w, &m.patch_b), &w.x, c + a)?;
            let ra = audio_rows(e, &xa, s.audio, carry)?;
            Sampler::project(e, &ra, [a, 32, d], (&audio.patch_w, &audio.patch_b), &w.x, c)?;
        }
        let mut times = vec![m.te(e, sigma)?, m.te(e, sa)?];
        if k > 0 {
            times.push(m.te(e, sigma.min(HELD))?);
        }
        if heard > 0 {
            times.push(m.te(e, 0.0)?);
        }
        m.run_blocks(e, w, &times.iter().collect::<Vec<_>>())?;
        let (tv, ta) = (&times[0], &times[1]);

        // each stream's rows through the final norm at its own time and its head
        let out = Tensor::alloc(&e.dev, DType::F32, [s.values()])?;
        let (ov, oa) = (out.slice0(0, nv)?, out.slice0(nv, na)?);
        m.final_norm(e, w, ta, c, a, &w.act)?;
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
        m.final_norm(e, w, tv, c + a, v, &w.act)?;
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
        let cut = crate::resize::to_canvas(&rgb, 4, 2, 2, 2, true);
        assert_eq!(cut, [0.2, 0.2, 0.2, 0.4, 0.4, 0.4].repeat(2));
        assert_eq!(crate::resize::to_canvas(&rgb, 4, 2, 4, 2, false).len(), 24);
        let wide = crate::resize::to_canvas(&rgb, 4, 2, 2, 2, false);
        assert!(wide[0] < 0.2 && wide[3] > 0.4, "{wide:?}");
    }

    /// A reference picture is never enlarged, and its sides are multiples of 32.
    #[test]
    fn a_reference_is_its_own_size_or_smaller() {
        let area = 1344 * 768;
        assert_eq!(reference_size(4000, 3000, RefSize::Video, area), (1184, 864));
        assert_eq!(reference_size(4000, 3000, RefSize::Large, area), (2720, 2048));
        assert_eq!(reference_size(500, 300, RefSize::Video, area), (512, 288));
        assert_eq!(reference_size(500, 300, RefSize::Large, area), (512, 288));
        assert_eq!(reference_size(10, 9000, RefSize::Large, area), (32, 8992));
    }

    #[test]
    fn a_picture_the_prompt_names_and_has_not_is_found() {
        assert_eq!(
            unknown_reference("the fox of <Picture 1> by <Picture 2>", "Picture", 2),
            None
        );
        assert_eq!(
            unknown_reference("the fox of <Picture 1> by <Picture 3>", "Picture", 2),
            Some(3)
        );
        assert_eq!(unknown_reference("<Picture 0>", "Picture", 2), Some(0));
        assert_eq!(unknown_reference("<Picture one> and <Picture 4", "Picture", 2), None);
        assert_eq!(unknown_reference("<Picture 1> says <Audio 2>", "Audio", 1), Some(2));
    }

    /// Pictures take a unit of time each and sounds one a frame before the video and its sound begin, and a held frame counts from there.
    #[test]
    fn the_video_begins_after_its_references() {
        let s = VideoShape {
            frames: 2,
            h: 4,
            w: 4,
            audio: 3,
        };
        let picture = |size| Place {
            size: Some(size),
            ..Place::default()
        };
        let sound = |sound| Place {
            sound,
            ..Place::default()
        };
        let refs = [picture([2, 4]), picture([4, 2]), sound(2), sound(1)];
        let pos = positions(5, &[(1, 1)], &[], &refs, &s);
        let time: Vec<f32> = pos.chunks(3).map(|p| p[0]).collect();
        let held = 10.0 + 5.0 / 3.0;
        let mut want = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        want.extend([held; 4]);
        want.extend([5.0, 5.0, 6.0, 6.0]);
        want.extend([7.0, 8.0, 7.0, 8.0, 9.0, 9.0]);
        want.extend([10.0, 11.0, 12.0, 10.0, 11.0, 12.0]);
        want.extend([[10.0; 4], [held; 4]].concat());
        assert_eq!(time, want);
    }

    /// A clip and its sound begin together, the sound's ears at the clip's own edges, and what follows begins after the
    /// longer of the two.
    #[test]
    fn a_clip_and_its_sound_begin_together() {
        let s = VideoShape {
            frames: 2,
            h: 4,
            w: 4,
            audio: 1,
        };
        let clip = |sound| Place {
            size: Some([2, 6]),
            frames: Some(2),
            sound,
        };
        // (two latent frames: 1 and 4 video frames, 25/3 in all)
        for (sound, after) in [(3, 5.0 + 25.0 / 3.0), (9, 14.0)] {
            let pos = positions(5, &[], &[], &[clip(sound)], &s);
            let row = |k: usize| &pos[3 * k..3 * k + 3];
            let second = (5.0f64 + 5.0 / 3.0) as f32;
            assert_eq!((row(5)[0], row(7)[0], row(8)[0]), (5.0, 5.0, second));
            // its sound's ears, level with its first and last columns
            let ears = 5 + 6;
            assert_eq!(row(ears), [5.0, 0.0, row(5)[2]]);
            assert_eq!(row(ears + sound), [5.0, 0.0, row(7)[2]]);
            assert_eq!(row(ears + 2 * sound)[0], after as f32);
        }
    }

    /// A clip held and a sound held begin at their video frame, after the references, on the video's own grid.
    #[test]
    fn what_is_held_begins_at_its_frame() {
        let s = VideoShape {
            frames: 7,
            h: 4,
            w: 4,
            audio: 37,
        };
        let picture = Place {
            size: Some([2, 2]),
            ..Place::default()
        };
        let pos = positions(5, &[(3, 2)], &[(3, 2)], &[picture], &s);
        let row = |k: usize| &pos[3 * k..3 * k + 3];
        // (the text, the clip's two latent frames of 4 rows, the picture, the sound's ears)
        let video = 5 + 8 + 1 + 4 + 74;
        assert_eq!(
            (row(5)[0], row(9)[0], row(13)[0]),
            (11.0, (11.0f64 + 5.0 / 3.0) as f32, 5.0)
        );
        assert_eq!([row(5)[1], row(5)[2]], [row(video)[1], row(video)[2]]);
        assert_eq!((row(14)[0], row(15)[0], row(16)[0]), (11.0, 12.0, 11.0));
        assert_eq!([row(14)[2], row(16)[2]], [row(18)[2], row(18 + 37)[2]]);
        assert_eq!(row(18)[0], 6.0);
        assert_eq!(pos.len(), 3 * (video + s.video_rows()));
    }

    #[test]
    fn a_clip_is_taken_at_24_a_second() {
        assert_eq!(clip_frames(30, 24.0, 124), Some((0..22).collect()));
        assert_eq!(clip_frames(500, 24.0, 124).unwrap().len(), 124);
        assert_eq!(clip_frames(4, 24.0, 124), None);
        // 30 a second: every fifth left out; 12: each twice
        assert_eq!(clip_frames(30, 30.0, 124).unwrap()[..6], [0, 1, 2, 3, 5, 6]);
        assert_eq!(clip_frames(30, 12.0, 22).unwrap()[..5], [0, 0, 1, 1, 2]);
        assert_eq!(clip_frames(100, 24000.0 / 1001.0, 56).unwrap().len(), 56);
    }

    #[test]
    fn a_clip_is_768_on_its_short_side_or_smaller() {
        let own = |w, h| clip_size(w, h, RefSize::Large, 0);
        assert_eq!(own(1920, 1080), (1344, 768));
        assert_eq!(own(1080, 1920), (768, 1344));
        assert_eq!(own(1440, 1080), (1024, 768));
        assert_eq!(own(642, 362), (640, 352));
        assert_eq!(own(3000, 1000), (1760, 576));
        let as_video = |w, h| clip_size(w, h, RefSize::Video, 512 * 320);
        assert_eq!(as_video(1920, 1080), (544, 288));
        assert_eq!(as_video(320, 240), (320, 256));
    }

    /// The sound's schedule: the same ends as the video's, less noise between.
    #[test]
    fn the_sounds_sigma_follows_its_own_shift() {
        assert_eq!(audio_sigma(1.0), 1.0);
        // base 0.5: 12 * .5 / 6.5 and 3 * .5 / 2
        assert!((audio_sigma(6.0 / 6.5) - 0.75).abs() < 1e-6);
    }
}
