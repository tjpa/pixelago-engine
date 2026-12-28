//! LTX-2.5's sound VAE, its encoder: two ears' samples at 16 kHz to 25 latent frames of 8 channels by 16 bins a second. A
//! log-mel spectrogram (100 frames a second, 64 bins an ear) goes through a convolutional encoder that looks only back
//! in time and halves the frames and the bins twice, so 4 t - 3 frames of it make t. In F32, as the decoder.

use std::f64::consts::PI;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::arg;
use crate::models::sound::{channels, go};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

use super::sound_vae::{BINS, Block, Conv, norm, product};

/// The samples a second it takes.
pub const RATE: u32 = 16_000;
/// The spectrogram's: samples a frame, and between frames.
const FRAME: usize = 1024;
const HOP: usize = 160;
/// The samples between latent frames: the first is centred on the first sample.
pub const LATENT_HOP: usize = 4 * HOP;

/// The encoder, its weights in host memory: they are small, and go to the GPU for an encode only.
pub struct SoundEncoder {
    mean: Vec<f32>,
    std: Vec<f32>,
    first: Conv,
    /// two for each of the three widths, then the middle's two; the first two widths end in a halving
    blocks: Vec<Block>,
    downs: [Conv; 2],
    last: Conv,
}

/// The mel scale's place of `f` Hz: a line to 1000 Hz, a logarithm above.
fn mel(f: f64) -> f64 {
    if f < 1000.0 {
        f * 3.0 / 200.0
    } else {
        15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln()
    }
}

fn hertz(m: f64) -> f64 {
    if m < 15.0 {
        m * 200.0 / 3.0
    } else {
        1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

/// How much of each frequency of a spectrum each bin takes, [`BINS`, `FRAME` / 2 + 1]: triangles evenly spaced on the
/// mel scale up to half the rate, each of the same area.
fn triangles() -> Vec<f32> {
    let top = RATE as f64 / 2.0;
    let edge = |i: usize| hertz(mel(top) * i as f64 / (BINS + 1) as f64);
    (0..BINS)
        .flat_map(|b| {
            let [low, mid, high] = [edge(b), edge(b + 1), edge(b + 2)];
            (0..=FRAME / 2).map(move |k| {
                let f = top * k as f64 / (FRAME / 2) as f64;
                let up = (f - low) / (mid - low);
                let down = (high - f) / (high - mid);
                (up.min(down).max(0.0) * 2.0 / (high - low)) as f32
            })
        })
        .collect()
}

/// The transform of a frame under a Hann window, [`FRAME` + 2, `FRAME`]: the real parts' rows, then the imaginary ones'.
fn transform() -> Vec<f32> {
    let turn = |n: usize| 2.0 * PI * (n % FRAME) as f64 / FRAME as f64;
    let window: Vec<f64> = (0..FRAME).map(|t| 0.5 - 0.5 * turn(t).cos()).collect();
    let part = |wave: fn(f64) -> f64| {
        let window = &window;
        (0..=FRAME / 2).flat_map(move |k| (0..FRAME).map(move |t| (window[t] * wave(turn(k * t))) as f32))
    };
    part(f64::cos).chain(part(f64::sin)).collect()
}

impl SoundEncoder {
    pub fn load(ck: &Checkpoint) -> Result<SoundEncoder> {
        let pre = "audio_vae.encoder";
        let mut blocks = Vec::new();
        for (level, mut i, o) in [(0, 128, 128), (1, 128, 256), (2, 256, 512)] {
            for b in 0..2 {
                blocks.push(Block::load(ck, &format!("{pre}.down.{level}.block.{b}"), i, o)?);
                i = o;
            }
        }
        for i in 1..=2 {
            blocks.push(Block::load(ck, &format!("{pre}.mid.block_{i}"), 512, 512)?);
        }
        let down = |level: usize, ch| Conv::load(ck, &format!("{pre}.down.{level}.downsample"), ch, ch, 3);
        Ok(SoundEncoder {
            mean: channels(ck, "audio_vae.per_channel_statistics.mean-of-means", 128)?,
            std: channels(ck, "audio_vae.per_channel_statistics.std-of-means", 128)?,
            first: Conv::load(ck, &format!("{pre}.conv_in"), 128, 2, 3)?,
            blocks,
            downs: [down(0, 128)?, down(1, 256)?],
            last: Conv::load(ck, &format!("{pre}.conv_out"), 16, 512, 3)?,
        })
    }

    /// The latent of two ears' samples at `RATE`, [8, frames, 16]: a frame for the first sample, and one for every
    /// `LATENT_HOP` after it.
    pub fn encode(&self, e: &Engine, ears: [&[f32]; 2]) -> Result<Tensor> {
        self.of_spectrogram(e, &self.spectrogram(e, ears)?)
    }

    /// The latent frames of a sound that begins `start` samples into a video, no more than the video's `frames`, and
    /// which of the video's the first of them is. None when none of it is in the video.
    pub fn encode_at(
        &self,
        e: &Engine,
        ears: [&[f32]; 2],
        start: usize,
        frames: usize,
    ) -> Result<Option<(usize, Tensor)>> {
        // (the first that hears the sound: it begins three hops of the spectrogram before its middle)
        let at = (start + 3 * HOP) / LATENT_HOP;
        if at >= frames || ears[0].is_empty() {
            return Ok(None);
        }
        // (from the video's beginning, with silence before the sound: a latent frame knows all that came before it, and
        // the first is unlike the others. What comes after the video is heard by the last of its frames alone)
        let most = (frames - 1) * LATENT_HOP + FRAME;
        let placed = ears.map(|ear| {
            let mut x = vec![0.0; start];
            x.extend_from_slice(&ear[..ear.len().min(most.saturating_sub(start))]);
            x
        });
        let all = self.encode(e, [&placed[0], &placed[1]])?;
        let [ch, of, bins] = all.shape.dims3("a sound's latent")?;
        let to = of.min(frames);
        let v = all.to_f32()?;
        let kept: Vec<f32> = (v.chunks(of * bins))
            .flat_map(|c| c[at * bins..to * bins].iter().copied())
            .collect();
        Ok(Some((at, Tensor::from_f32(&e.dev, [ch, to - at, bins], &kept)?)))
    }

    /// The log-mel spectrogram of two ears' samples at `RATE`: [2, frames, 64], a frame centred on every 160th sample, the
    /// sound mirrored at its ends.
    #[doc(hidden)]
    pub fn spectrogram(&self, e: &Engine, ears: [&[f32]; 2]) -> Result<Tensor> {
        let len = ears[0].len();
        ensure!(
            len > 0 && ears[1].len() == len,
            "a sound of {len} and {} samples",
            ears[1].len()
        );
        let frames = len / HOP + 1;
        let mut x = Vec::with_capacity(2 * frames * FRAME);
        for ear in ears {
            // (one too short to mirror ends in silence)
            let at = |i: i64| {
                let last = len.max(FRAME) as i64 - 1;
                let i = i.abs();
                ear.get((if i > last { 2 * last - i } else { i }) as usize)
                    .copied()
                    .unwrap_or(0.0)
            };
            for f in 0..frames {
                let from = (f * HOP) as i64 - FRAME as i64 / 2;
                x.extend((from..from + FRAME as i64).map(at));
            }
        }
        let (rows, half) = (2 * frames, FRAME / 2 + 1);
        let y = product(e, &transform(), &Tensor::from_f32(&e.dev, [rows, FRAME], &x)?, FRAME)?;
        let size = Tensor::alloc(&e.dev, DType::F32, [rows, half])?;
        let (yp, sp, bins, n) = (y.ptr(), size.ptr(), half as u32, size.numel() as u64);
        go(
            e,
            "a_size",
            size.numel(),
            &mut [arg(&yp), arg(&sp), arg(&bins), arg(&n)],
        )?;
        let o = product(e, &triangles(), &size, half)?;
        let (op, n) = (o.ptr(), o.numel() as u64);
        go(e, "a_log", o.numel(), &mut [arg(&op), arg(&n)])?;
        o.reshape([2, frames, BINS])
    }

    /// The latent of a spectrogram of [2, frames, 64].
    #[doc(hidden)]
    pub fn of_spectrogram(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let mut x = self.first.run(e, x, None)?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.run(e, &x)?;
            if let Some(down) = [1, 3].iter().position(|at| *at == i) {
                // (every other row and bin of what the convolution makes: it looks two rows back, and one bin past the
                // last)
                let y = self.downs[down].run(e, &x, None)?;
                let [ch, h, w] = y.shape.dims3("a spectrogram")?;
                let o = Tensor::alloc(&e.dev, DType::F32, [ch, h.div_ceil(2), w / 2])?;
                let (yp, op, hu, wu, n) = (y.ptr(), o.ptr(), h as u32, w as u32, o.numel() as u64);
                go(
                    e,
                    "s_halve",
                    o.numel(),
                    &mut [arg(&yp), arg(&op), arg(&hu), arg(&wu), arg(&n)],
                )?;
                x = o;
            }
        }
        let x = self.last.run(e, &norm(e, &x)?, None)?;
        // (its first 8 channels are the latent's means, the others how far it spreads)
        let [_, t, bins] = x.shape.dims3("a sound's latent")?;
        let mut z = x.to_f32()?;
        z.truncate(8 * t * bins);
        for (i, v) in z.iter_mut().enumerate() {
            let c = i / (t * bins) * bins + i % bins;
            *v = (*v - self.mean[c]) / self.std[c];
        }
        Tensor::from_f32(&e.dev, [8, t, bins], &z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mel_scale_goes_there_and_back() {
        for f in [0.0, 440.0, 1000.0, 7999.0] {
            assert!((hertz(mel(f)) - f).abs() < 1e-6, "{f}");
        }
        // (each triangle's area is 1, as far as frequencies 15.6 Hz apart tell)
        let t = triangles();
        for (b, row) in t.chunks(FRAME / 2 + 1).enumerate().skip(8) {
            let area: f32 = row.iter().sum::<f32>() * (RATE as f32 / FRAME as f32);
            assert!((area - 1.0).abs() < 0.06, "{b}: {area}");
        }
    }

    /// A cosine's transform is a quarter of the frame's length at its frequency, for a window that averages a half.
    #[test]
    fn a_tone_is_found_at_its_frequency() {
        let m = transform();
        let x: Vec<f64> = (0..FRAME)
            .map(|t| (2.0 * PI * 40.0 * t as f64 / FRAME as f64).cos())
            .collect();
        let at = |k: usize| -> f64 {
            let row = |r: usize| -> f64 { m[r * FRAME..][..FRAME].iter().zip(&x).map(|(a, b)| *a as f64 * b).sum() };
            row(k).hypot(row(FRAME / 2 + 1 + k))
        };
        assert!((at(40) - 256.0).abs() < 1e-2 && (at(41) - 128.0).abs() < 1e-2 && at(60) < 1e-2);
    }
}
