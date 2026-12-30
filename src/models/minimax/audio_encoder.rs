//! The audio VAE's encoder (minimax_h3_audio_vae): 32,000 samples a second to 40 latent frames of 32 channels, an ear at
//! a time. Five stages of convolutions (each three residual units, then 2, 4, 4, 5 and 5 times fewer samples), then one
//! causal attention over the frames. The convolutions see no further than `REACH`, so a long sound goes through them in
//! windows with that much on either side, and comes out as it would whole. In F32.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::arg;
use crate::models::sound::{Conv, add, channels, go};
use crate::ops::gemm_f32_strided;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// Samples a latent frame.
pub const HOP: usize = 800;
const STRIDES: [usize; 5] = [2, 4, 4, 5, 5];
/// The channels of the first stage, of the attention, and of the latent.
const FIRST: usize = 64;
const WIDE: usize = 2048;
const LATENT: usize = 32;
const HEADS: usize = 8;
/// Latent frames the convolutions take at once (5 s), and how many on either side a frame depends on (13, and to spare).
const WINDOW: usize = 200;
const REACH: usize = 16;
/// Rows of the attention's scores made at once.
const ROWS: usize = 1024;

/// A residual unit: activation, dilated convolution, activation, convolution.
type Unit = (Vec<f32>, Conv, Vec<f32>, Conv);

struct Stage {
    units: Vec<Unit>,
    sine: Vec<f32>,
    down: Conv,
}

/// A layer norm's gain and offset.
struct Norm(Vec<f32>, Vec<f32>);

/// The encoder, its weights in host memory: they go to the GPU a layer at a time.
pub struct AudioEncoder {
    first: Conv,
    stages: Vec<Stage>,
    sine: Vec<f32>,
    last: Conv,
    norm_attn: Norm,
    qkv: Conv,
    attn_out: Conv,
    norm_proj: Norm,
    proj: Conv,
    norm_mlp: [Norm; 2],
    mlp: [Conv; 3],
    mean: Conv,
    latent_mean: Vec<f32>,
    latent_std: Vec<f32>,
}

impl AudioEncoder {
    pub fn load(path: impl AsRef<Path>) -> Result<AudioEncoder> {
        let ck = &Checkpoint::open(path)?;
        let sine = |name: String, ch: usize| channels(ck, &format!("{name}.alpha"), ch);
        let mut stages = Vec::new();
        let mut ch = FIRST;
        for (s, stride) in STRIDES.into_iter().enumerate() {
            let pre = format!("encoder.block.{}.block", s + 1);
            let mut units = Vec::new();
            for (u, dil) in [1, 3, 9].into_iter().enumerate() {
                let pre = format!("{pre}.{u}.block");
                units.push((
                    sine(format!("{pre}.0"), ch)?,
                    Conv::load(ck, &format!("{pre}.1"), [ch, ch, 7], dil, false, true)?,
                    sine(format!("{pre}.2"), ch)?,
                    Conv::load(ck, &format!("{pre}.3"), [ch, ch, 1], 1, false, true)?,
                ));
            }
            stages.push(Stage {
                units,
                sine: sine(format!("{pre}.3"), ch)?,
                down: Conv::load_down(ck, &format!("{pre}.4"), [2 * ch, ch], stride)?,
            });
            ch *= 2;
        }
        let norm = |name: &str, n: usize| -> Result<Norm> {
            let name = format!("pre_block.{name}");
            Ok(Norm(
                channels(ck, &format!("{name}.weight"), n)?,
                channels(ck, &format!("{name}.bias"), n)?,
            ))
        };
        let linear = |name: &str, [o, i]: [usize; 2]| {
            let name = format!("pre_block.{name}");
            let w = channels(ck, &format!("{name}.weight"), o * i)?;
            Conv::linear(w, Some(channels(ck, &format!("{name}.bias"), o)?), [o, i])
        };
        // (the keys have no offset)
        let mut qkv_bias = channels(ck, "pre_block.attn.q_bias", WIDE)?;
        qkv_bias.resize(2 * WIDE, 0.0);
        qkv_bias.extend(channels(ck, "pre_block.attn.v_bias", WIDE)?);
        Ok(AudioEncoder {
            first: Conv::load(ck, "encoder.block.0", [FIRST, 1, 7], 1, false, true)?,
            stages,
            sine: sine("encoder.block.6".into(), WIDE)?,
            last: Conv::load(ck, "encoder.block.7", [WIDE, WIDE, 3], 1, false, true)?,
            norm_attn: norm("norm1", WIDE)?,
            qkv: Conv::linear(
                channels(ck, "pre_block.attn.qkv.weight", 3 * WIDE * WIDE)?,
                Some(qkv_bias),
                [3 * WIDE, WIDE],
            )?,
            attn_out: linear("attn.proj", [LATENT, LATENT])?,
            norm_proj: norm("norm3", WIDE)?,
            proj: linear("proj", [LATENT, WIDE])?,
            norm_mlp: [norm("norm2", LATENT)?, norm("mlp.norm", LATENT)?],
            mlp: [
                linear("mlp.w0", [2 * LATENT, LATENT])?,
                linear("mlp.w1", [2 * LATENT, LATENT])?,
                linear("mlp.w2", [LATENT, 2 * LATENT])?,
            ],
            mean: Conv::load(ck, "mean_proj", [LATENT, LATENT, 1], 1, false, true)?,
            latent_mean: channels(ck, "latents_mean", LATENT)?,
            latent_std: channels(ck, "latents_std", LATENT)?,
        })
    }

    /// The latent of two ears' samples at 32,000 a second: [32, 2, frames], a frame for every 800 samples begun.
    pub fn encode(&self, e: &Engine, ears: [&[f32]; 2]) -> Result<Tensor> {
        let len = ears[0].len();
        ensure!(
            len > 0 && ears[1].len() == len,
            "a sound of {len} and {} samples",
            ears[1].len()
        );
        let frames = len.div_ceil(HOP);
        let left = self.ear(e, ears[0], frames)?;
        let right = if ears[0] == ears[1] {
            left.clone()
        } else {
            self.ear(e, ears[1], frames)?
        };
        let mut z = Vec::with_capacity(2 * LATENT * frames);
        for c in 0..LATENT {
            for ear in [&left, &right] {
                z.extend((0..frames).map(|t| (ear[t * LATENT + c] - self.latent_mean[c]) / self.latent_std[c]));
            }
        }
        Tensor::from_f32(&e.dev, [LATENT, 2, frames], &z)
    }

    /// One ear's latent, [frames][32].
    fn ear(&self, e: &Engine, x: &[f32], frames: usize) -> Result<Vec<f32>> {
        let mut wide = Vec::with_capacity(frames * WIDE);
        for at in (0..frames).step_by(WINDOW) {
            let to = (at + WINDOW).min(frames);
            let (from, end) = (at.saturating_sub(REACH), (to + REACH).min(frames));
            // (silence fills the last frame)
            let mut part = x[from * HOP..(end * HOP).min(x.len())].to_vec();
            part.resize((end - from) * HOP, 0.0);
            let rows = self.convolve(e, Tensor::from_f32(&e.dev, [part.len(), 1], &part)?)?;
            ensure!(
                rows.shape.0 == [end - from, WIDE],
                "{} frames gave {:?}",
                end - from,
                rows.shape
            );
            wide.extend(rows.slice0(at - from, to - at)?.to_f32()?);
        }
        let up = |v: &[f32], w: usize| Tensor::from_f32(&e.dev, [v.len() / w, w], v);
        let mut z = (self.proj.run(e, &up(&self.norm_proj.of(&wide), WIDE)?)?).to_f32()?;
        let seen = self.attend(e, &up(&self.norm_attn.of(&wide), WIDE)?)?;
        let sum = |z: &mut [f32], v: Vec<f32>| z.iter_mut().zip(v).for_each(|(z, v)| *z += v);
        sum(&mut z, self.attn_out.run(e, &up(&seen, LATENT)?)?.to_f32()?);
        let x = up(&self.norm_mlp[1].of(&self.norm_mlp[0].of(&z)), LATENT)?;
        let [gate, value] = [&self.mlp[0], &self.mlp[1]].map(|l| l.run(e, &x).and_then(|t| t.to_f32()));
        let v: Vec<f32> = gate?.iter().zip(value?).map(|(g, v)| gelu(*g) * v).collect();
        sum(&mut z, self.mlp[2].run(e, &up(&v, 2 * LATENT)?)?.to_f32()?);
        self.mean.run(e, &up(&z, LATENT)?)?.to_f32()
    }

    /// The convolutions: [samples, 1] to [samples / 800, 2048].
    fn convolve(&self, e: &Engine, x: Tensor) -> Result<Tensor> {
        let mut x = self.first.run(e, &x)?;
        for s in &self.stages {
            for (a1, c1, a2, c2) in &s.units {
                let y = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
                add(e, &y, &x, 1.0, true)?;
                sine(e, &y, a1)?;
                let y = c1.run(e, &y)?;
                sine(e, &y, a2)?;
                let y = c2.run(e, &y)?;
                add(e, &x, &y, 1.0, false)?;
            }
            sine(e, &x, &s.sine)?;
            x = s.down.run(e, &x)?;
        }
        sine(e, &x, &self.sine)?;
        self.last.run(e, &x)
    }

    /// The causal attention of x ([frames, 2048]): the mean of its heads' outputs (256 values), every 8 of them
    /// averaged: [frames][32].
    fn attend(&self, e: &Engine, x: &Tensor) -> Result<Vec<f32>> {
        let n = x.shape.0[0];
        let head = WIDE / HEADS;
        let qkv = self.qkv.run(e, x)?;
        let o = Tensor::alloc(&e.dev, DType::F32, [n, head])?;
        let sum = Tensor::alloc(&e.dev, DType::F32, [n, head])?;
        let rows = ROWS.min(n);
        let s = Tensor::alloc(&e.dev, DType::F32, [rows, n])?;
        let scale = 1.0 / (head as f32).sqrt();
        for h in 0..HEADS {
            let [q, k, v] = [0, 1, 2].map(|part| part * WIDE + h * head);
            for at in (0..n).step_by(rows) {
                let r = rows.min(n - at);
                let q = q + at * 3 * WIDE;
                let (kt, qt) = ((&qkv, 3 * WIDE, 0, k), (&qkv, 3 * WIDE, 0, q));
                gemm_f32_strided(e, true, false, n, r, head, kt, qt, (&s, n, 0, 0), 1, false)?;
                let (sp, len, first, ru) = (s.ptr(), n as u32, at as u64, r as u64);
                go(
                    e,
                    "a_causal",
                    r,
                    &mut [arg(&sp), arg(&scale), arg(&len), arg(&first), arg(&ru)],
                )?;
                let (vt, to) = ((&qkv, 3 * WIDE, 0, v), (&o, head, 0, at * head));
                gemm_f32_strided(e, false, false, head, r, n, vt, (&s, n, 0, 0), to, 1, false)?;
            }
            add(e, &sum, &o, 1.0 / HEADS as f32, h == 0)?;
        }
        let pool = head / LATENT;
        Ok((sum.to_f32()?.chunks(pool))
            .map(|c| c.iter().sum::<f32>() / pool as f32)
            .collect())
    }
}

impl Norm {
    /// Rows normalized, each over its own values.
    fn of(&self, x: &[f32]) -> Vec<f32> {
        let n = self.0.len();
        let mut o = Vec::with_capacity(x.len());
        for row in x.chunks_exact(n) {
            let mean = row.iter().map(|v| *v as f64).sum::<f64>() / n as f64;
            let var = row.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let by = 1.0 / (var + 1e-5).sqrt();
            o.extend(
                (row.iter().zip(&self.0).zip(&self.1)).map(|((v, g), b)| ((*v as f64 - mean) * by) as f32 * g + b),
            );
        }
        o
    }
}

/// GELU by its tanh form.
fn gelu(x: f32) -> f32 {
    const K: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + crate::fma::tanhf32(K * (x + 0.044715 * x * x * x)))
}

/// x's channels through x + sin^2(a x) / a, in place.
fn sine(e: &Engine, x: &Tensor, alpha: &[f32]) -> Result<()> {
    let a = Tensor::from_f32(&e.dev, [alpha.len()], alpha)?;
    let (xp, ap, ch, n) = (x.ptr(), a.ptr(), alpha.len() as u32, x.numel() as u64);
    go(e, "a_sine", x.numel(), &mut [arg(&xp), arg(&ap), arg(&ch), arg(&n)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A latent frame depends on no sample further from it than `REACH` frames, as the layers' sizes say.
    #[test]
    fn the_convolutions_reach_no_further_than_a_windows_edges() {
        let (mut apart, mut reach) = (1, 3);
        for stride in STRIDES {
            // (three units of 7 taps at 1, 3 and 9 apart, then 2 x stride taps)
            reach += apart * (3 * (1 + 3 + 9) + 2 * stride);
            apart *= stride;
        }
        reach += apart;
        assert_eq!(apart, HOP);
        assert!(reach <= REACH * HOP, "{reach}");
    }
}
