//! LTX-2.5's sound VAE, its decoder: 25 latent frames of 8 channels by 16 bins a second to stereo sound at 48 kHz. A
//! convolutional decoder makes a mel spectrogram (100 frames a second, 64 bins an ear), a vocoder sound at 16 kHz, and a
//! second vocoder, from that sound's own spectrogram, what 48 kHz holds above it. The convolutions over the spectrogram
//! look only back in time, so t latent frames make 4 t - 3 of it. In F32: the vocoders' errors add up in anything less.

use std::f64::consts::PI;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::arg;
use crate::models::sound::{Names, Vocoder, channels, go};
use crate::ops::{conv2d, gemm_f32_strided};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

pub const RATE: u32 = 48_000;
pub(super) const BINS: usize = 64;
/// each stage's (rate, taps)
const LOW: [(usize, usize); 6] = [(5, 11), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)];
const HIGH: [(usize, usize); 5] = [(6, 12), (5, 11), (2, 4), (2, 4), (2, 4)];
/// the second vocoder's spectrogram: samples a frame, and between frames
const FRAME: usize = 512;
const HOP: usize = 80;
const NAMES: Names = Names {
    up: |s| s.to_string(),
    snake: |l, k| format!("acts{}.{l}", k + 1),
    last: "act_post",
};

/// A convolution over [channels, time, bins], of 3 x 3 (time looked at only backwards) or 1 x 1.
pub(super) struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    shape: [usize; 4],
}

pub(super) struct Block {
    one: Conv,
    two: Conv,
    /// where the channels change
    skip: Option<Conv>,
}

/// The decoder, its weights in host memory: they are small, and go to the GPU for a decode only.
pub struct SoundVae {
    /// its file, which has the encoder too
    pub path: std::path::PathBuf,
    mean: Vec<f32>,
    std: Vec<f32>,
    first: Conv,
    /// the middle's two, then three for each of the three widths; the first two widths end in an upsampling
    blocks: Vec<Block>,
    ups: [Conv; 2],
    last: Conv,
    low: Vocoder,
    basis: Vec<f32>,
    mel: Vec<f32>,
    high: Vocoder,
}

/// What a decode makes on the way, for checks.
pub type See<'a> = &'a mut dyn FnMut(&str, &Tensor) -> Result<()>;

impl Conv {
    pub(super) fn load(ck: &Checkpoint, name: &str, o: usize, i: usize, k: usize) -> Result<Conv> {
        let (w, b) = (format!("{name}.conv.weight"), format!("{name}.conv.bias"));
        let (shape, want) = (&ck.get(&w)?.shape, [o, i, k, k]);
        ensure!(shape == &want, "{w} is {shape:?}, expected {want:?}");
        Ok(Conv {
            w: ck.read_f32(&w)?,
            b: channels(ck, &b, o)?,
            shape: want,
        })
    }

    fn plain(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let w = Tensor::from_f32(&e.dev, self.shape, &self.w)?;
        let b = Tensor::from_f32(&e.dev, [self.shape[0]], &self.b)?;
        conv2d(e, x, &w, Some(&b), false)
    }

    /// The convolution of x, plus `add`. (With a row of zeros before x, one padded alike all round reads two rows back.)
    pub(super) fn run(&self, e: &Engine, x: &Tensor, add: Option<&Tensor>) -> Result<Tensor> {
        let [ch, h, w] = x.shape.dims3("a spectrogram")?;
        let o = Tensor::alloc(&e.dev, DType::F32, [ch, h + 1, w])?;
        let (xp, op, hu, wu, n) = (x.ptr(), o.ptr(), h as u32, w as u32, o.numel() as u64);
        go(
            e,
            "s_before",
            o.numel(),
            &mut [arg(&xp), arg(&op), arg(&hu), arg(&wu), arg(&n)],
        )?;
        first_rows(e, &self.plain(e, &o)?, add)
    }
}

/// x without its last row, plus `add`.
fn first_rows(e: &Engine, x: &Tensor, add: Option<&Tensor>) -> Result<Tensor> {
    let [ch, h, w] = x.shape.dims3("a spectrogram")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [ch, h - 1, w])?;
    let ap = add.map_or(0, Tensor::ptr);
    let (xp, op, hu, wu, n) = (x.ptr(), o.ptr(), h as u32 - 1, w as u32, o.numel() as u64);
    go(
        e,
        "s_first",
        o.numel(),
        &mut [arg(&xp), arg(&ap), arg(&op), arg(&hu), arg(&wu), arg(&n)],
    )?;
    Ok(o)
}

pub(super) fn norm(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let [ch, h, w] = x.shape.dims3("a spectrogram")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [ch, h, w])?;
    let (xp, op, cu, n) = (x.ptr(), o.ptr(), ch as u32, (h * w) as u64);
    go(e, "s_norm", h * w, &mut [arg(&xp), arg(&op), arg(&cu), arg(&n)])?;
    Ok(o)
}

/// Each row of x ([rows, k]) through the matrix `w` ([m, k]): [rows, m].
pub(super) fn product(e: &Engine, w: &[f32], x: &Tensor, k: usize) -> Result<Tensor> {
    let (m, rows) = (w.len() / k, x.shape.0[0]);
    let w = Tensor::from_f32(&e.dev, [m, k], w)?;
    let y = Tensor::alloc(&e.dev, DType::F32, [rows, m])?;
    let (a, b, c) = ((&w, k, 0, 0), (x, k, 0, 0), (&y, m, 0, 0));
    gemm_f32_strided(e, true, false, m, rows, k, a, b, c, 1, false)?;
    Ok(y)
}

impl Block {
    pub(super) fn load(ck: &Checkpoint, name: &str, i: usize, o: usize) -> Result<Block> {
        Ok(Block {
            one: Conv::load(ck, &format!("{name}.conv1"), o, i, 3)?,
            two: Conv::load(ck, &format!("{name}.conv2"), o, o, 3)?,
            skip: match i == o {
                true => None,
                false => Some(Conv::load(ck, &format!("{name}.nin_shortcut"), o, i, 1)?),
            },
        })
    }

    pub(super) fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let h = self.one.run(e, &norm(e, x)?, None)?;
        let h = norm(e, &h)?;
        match &self.skip {
            Some(s) => self.two.run(e, &h, Some(&s.plain(e, x)?)),
            None => self.two.run(e, &h, Some(x)),
        }
    }
}

/// The filter that makes three samples of one: a sinc, cut off at 0.99 of what the lower rate holds, under a Hann window
/// six samples wide.
fn tripling() -> Vec<f32> {
    (0..43)
        .map(|k| {
            let t = (k as f64 / 3.0 - 7.0) * 0.99;
            let window = (t.clamp(-6.0, 6.0) * PI / 12.0).cos().powi(2);
            let sinc = if t == 0.0 { 1.0 } else { (PI * t).sin() / (PI * t) };
            (sinc * window * 0.99) as f32
        })
        .collect()
}

impl SoundVae {
    /// (its weights stay in host memory, each layer's on the GPU while it runs: nothing to hold there)
    pub fn make_resident(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn evict(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn load(ck: &Checkpoint) -> Result<SoundVae> {
        let pre = "audio_vae.decoder";
        let mut blocks = Vec::new();
        for i in 1..=2 {
            blocks.push(Block::load(ck, &format!("{pre}.mid.block_{i}"), 512, 512)?);
        }
        for (level, mut i, o) in [(2, 512, 512), (1, 512, 256), (0, 256, 128)] {
            for b in 0..3 {
                blocks.push(Block::load(ck, &format!("{pre}.up.{level}.block.{b}"), i, o)?);
                i = o;
            }
        }
        let up = |level: usize, ch| Conv::load(ck, &format!("{pre}.up.{level}.upsample.conv"), ch, ch, 3);
        Ok(SoundVae {
            path: ck.path.clone(),
            mean: channels(ck, "audio_vae.per_channel_statistics.mean-of-means", 128)?,
            std: channels(ck, "audio_vae.per_channel_statistics.std-of-means", 128)?,
            first: Conv::load(ck, &format!("{pre}.conv_in"), 512, 8, 3)?,
            blocks,
            ups: [up(2, 512)?, up(1, 256)?],
            last: Conv::load(ck, &format!("{pre}.conv_out"), 2, 128, 3)?,
            low: Vocoder::load(ck, "vocoder.vocoder", &NAMES, &LOW, 2)?,
            basis: channels(ck, "vocoder.mel_stft.stft_fn.forward_basis", (FRAME + 2) * FRAME)?,
            mel: channels(ck, "vocoder.mel_stft.mel_basis", BINS * (FRAME / 2 + 1))?,
            high: Vocoder::load(ck, "vocoder.bwe_generator", &NAMES, &HIGH, 2)?,
        })
    }

    /// Decodes an [8, frames, 16] latent: each ear's samples at `RATE`, in -1 .. 1.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<Vec<Vec<f32>>> {
        self.decode_traced(e, lat, &mut |_, _| Ok(()))
    }

    pub fn decode_traced(&self, e: &Engine, lat: &Tensor, see: See) -> Result<Vec<Vec<f32>>> {
        let mel = self.spectrogram(e, lat)?;
        see("mel", &mel)?;
        let len = mel.shape.0[1];
        let x = Tensor::alloc(&e.dev, DType::F32, [len, 2 * BINS])?;
        let (mp, xp, lu, bu, n) = (mel.ptr(), x.ptr(), len as u32, BINS as u32, x.numel() as u64);
        go(
            e,
            "s_signal",
            x.numel(),
            &mut [arg(&mp), arg(&xp), arg(&lu), arg(&bu), arg(&n)],
        )?;
        drop(mel);
        let low: Vec<f32> = self.low.run(e, &x)?.to_f32()?;
        let low: Vec<f32> = low.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        let low = Tensor::from_f32(&e.dev, [low.len() / 2, 2], &low)?;
        see("low", &low)?;
        let mel = self.spectrogram_of(e, &low)?;
        see("mel_low", &mel)?;
        let o = self.high.run(e, &mel)?;
        see("residual", &o)?;
        let f = Tensor::from_f32(&e.dev, [43], &tripling())?;
        let (xp, fp, op, lu, n) = (low.ptr(), f.ptr(), o.ptr(), low.shape.0[0] as u32, o.numel() as u64);
        ensure!(
            o.shape.0[0] == 3 * low.shape.0[0],
            "the second vocoder made {:?}",
            o.shape
        );
        go(
            e,
            "a_triple",
            o.numel(),
            &mut [arg(&xp), arg(&fp), arg(&op), arg(&lu), arg(&n)],
        )?;
        let v = o.to_f32()?;
        Ok((0..2)
            .map(|ear| v.iter().skip(ear).step_by(2).copied().collect())
            .collect())
    }

    /// The latent's mel spectrogram: [2, 4 frames - 3, 64].
    fn spectrogram(&self, e: &Engine, lat: &Tensor) -> Result<Tensor> {
        let [ch, len, bins] = lat.shape.dims3("sound latent")?;
        ensure!(
            ch == 8 && bins == 16 && len > 0,
            "a sound latent of {:?}, expected [8, frames, 16]",
            lat.shape
        );
        let mut z = lat.to_f32()?;
        for (i, v) in z.iter_mut().enumerate() {
            let c = i / (len * bins) * bins + i % bins;
            *v = *v * self.std[c] + self.mean[c];
        }
        let mut x = self
            .first
            .run(e, &Tensor::from_f32(&e.dev, lat.shape.clone(), &z)?, None)?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = b.run(e, &x)?;
            // (a level's upsampling: its convolution would look back too, and the first row then be dropped; that is one
            // padded alike all round, less its last row)
            if let Some(up) = [4, 7].iter().position(|at| *at == i) {
                let [ch, h, w] = x.shape.dims3("a spectrogram")?;
                let o = Tensor::alloc(&e.dev, DType::F32, [ch, 2 * h, 2 * w])?;
                let (xp, op, hu, wu, n) = (x.ptr(), o.ptr(), h as u32, w as u32, o.numel() as u64);
                go(
                    e,
                    "s_double",
                    o.numel(),
                    &mut [arg(&xp), arg(&op), arg(&hu), arg(&wu), arg(&n)],
                )?;
                x = first_rows(e, &self.ups[up].plain(e, &o)?, None)?;
            }
        }
        self.last.run(e, &norm(e, &x)?, None)
    }

    /// The log-mel spectrogram of sound of [samples, 2] at 16 kHz, as the second vocoder takes it: [frames, 128].
    fn spectrogram_of(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        // a row for each frame of each ear, the ears' side by side
        let (rows, half) = (x.shape.0[0] / HOP * 2, FRAME / 2 + 1);
        let frames = Tensor::alloc(&e.dev, DType::F32, [rows, FRAME])?;
        let (xp, fp, taps, hop, n) = (x.ptr(), frames.ptr(), FRAME as u32, HOP as u32, frames.numel() as u64);
        go(
            e,
            "a_frames",
            frames.numel(),
            &mut [arg(&xp), arg(&fp), arg(&taps), arg(&hop), arg(&n)],
        )?;
        let y = product(e, &self.basis, &frames, FRAME)?;
        let size = Tensor::alloc(&e.dev, DType::F32, [rows, half])?;
        let (yp, sp, bins, n) = (y.ptr(), size.ptr(), half as u32, size.numel() as u64);
        go(
            e,
            "a_size",
            size.numel(),
            &mut [arg(&yp), arg(&sp), arg(&bins), arg(&n)],
        )?;
        let o = product(e, &self.mel, &size, half)?;
        let (op, n) = (o.ptr(), o.numel() as u64);
        go(e, "a_log", o.numel(), &mut [arg(&op), arg(&n)])?;
        o.reshape([rows / 2, 2 * BINS])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn three_samples_of_one_keep_a_level() {
        let f = super::tripling();
        for phase in 0..3 {
            let sum: f32 = f.iter().skip(phase).step_by(3).sum();
            assert!((sum - 1.0).abs() < 2e-3, "{phase}: {sum}");
        }
    }
}
