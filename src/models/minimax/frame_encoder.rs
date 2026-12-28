//! The video VAE's encoder, on one frame: a picture held in a video (its first or last frame) to its latent.
//!
//! The encoder is a stack of causal 3D convolutions (six levels of two residual blocks, the first four halving the
//! picture). A lone frame has only zeros before it, so each convolution comes to its kernel's last slice in time: a 2D
//! one, which is all that is loaded. Pictures are encoded in tiles of 256 pixels, their latents blended where they
//! overlap, as the decoder's are; the latent is the mean of the encoder's distribution.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops::{self, gemm_f32_strided};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

use super::H3V;
use super::vae::{IMG_STAT, TILE, split_tiles};

const GROUPS: usize = 32;
const EPS: f32 = 1e-6;
const RATIO: usize = 16;
const CH: usize = 24;
/// The most floats of a convolution's columns held at once (256 MB).
const COLS: usize = 64 << 20;

/// A 2D convolution: its weight [out, in, k, k] and bias.
struct Conv {
    w: Tensor,
    b: Tensor,
}

impl Conv {
    /// The last slice in time of the 3D convolution `pre`.
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Conv> {
        let name = format!("{pre}.weight");
        let shape = ck.get(&name)?.shape.clone();
        ensure!(
            shape.len() == 5 && shape[2] == shape[3] && shape[3] == shape[4] && matches!(shape[2], 1 | 3),
            "{name} is {shape:?}, expected a 1 x 1 x 1 or 3 x 3 x 3 convolution"
        );
        let (o, i, k) = (shape[0], shape[1], shape[2]);
        let all = ck.read_f32(&name)?;
        let last: Vec<f32> = all
            .chunks_exact(k * k * k)
            .flat_map(|t| &t[(k - 1) * k * k..])
            .copied()
            .collect();
        let b = ck.read_f32(&format!("{pre}.bias"))?;
        ensure!(b.len() == o, "{pre}.bias: {} values, expected {o}", b.len());
        Ok(Conv {
            w: Tensor::from_f32(&e.dev, [o, i, k, k], &last)?,
            b: Tensor::from_f32(&e.dev, [o], &b)?,
        })
    }

    fn apply(&self, e: &Engine, x: &Tensor, stride: usize) -> Result<Tensor> {
        let [cout, cin, k, _] = self.w.shape.dims4("a convolution")?;
        if k == 1 {
            return ops::conv2d(e, x, &self.w, Some(&self.b), false);
        }
        let [c, h, w] = x.shape.dims3("a convolution's input")?;
        ensure!(
            c == cin && h.is_multiple_of(stride) && w.is_multiple_of(stride) && h > 1 && w > 1,
            "a convolution of {cin} channels over {:?}",
            x.shape
        );
        let (ho, wo) = (h / stride, w / stride);
        let (p, k) = (ho * wo, cin * 9);
        let o = Tensor::alloc(&e.dev, DType::F32, [cout, ho, wo])?;
        let chunk = (COLS / k).clamp(1, p);
        let col = Tensor::alloc(&e.dev, DType::F32, [k * chunk])?;
        let f = e.dev.function(&H3V, "e_cols")?;
        for p0 in (0..p).step_by(chunk) {
            let n = chunk.min(p - p0);
            let (xp, cp, ci, hi, wi, st, at, ni) = (
                x.ptr(),
                col.ptr(),
                cin as i32,
                h as i32,
                w as i32,
                stride as i32,
                p0 as u64,
                n as i32,
            );
            launch(
                &e.dev,
                &f,
                ((k * n).div_ceil(256) as u32, 1, 1),
                256,
                0,
                &mut [
                    arg(&xp),
                    arg(&cp),
                    arg(&ci),
                    arg(&hi),
                    arg(&wi),
                    arg(&st),
                    arg(&at),
                    arg(&ni),
                ],
            )?;
            gemm_f32_strided(
                e,
                false,
                false,
                n,
                cout,
                k,
                (&col, n, 0, 0),
                (&self.w, k, 0, 0),
                (&o, p, 0, p0),
                1,
                false,
            )?;
        }
        ops::add_channels(e, &o, &self.b)?;
        Ok(o)
    }
}

struct Norm(Tensor, Tensor);

impl Norm {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Norm> {
        let get = |s: &str| -> Result<Tensor> {
            let v = ck.read_f32(&format!("{pre}.{s}"))?;
            Tensor::from_f32(&e.dev, [v.len()], &v)
        };
        Ok(Norm(get("weight")?, get("bias")?))
    }

    /// GroupNorm, then SiLU.
    fn apply(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        ops::group_norm(e, x, GROUPS, &self.0, &self.1, EPS, true)
    }
}

struct Block {
    norm1: Norm,
    conv1: Conv,
    norm2: Norm,
    conv2: Conv,
    /// where the block changes the width
    skip: Option<Conv>,
}

struct Level {
    blocks: Vec<Block>,
    down: Option<Conv>,
}

pub struct FrameEncoder {
    conv_in: Conv,
    levels: Vec<Level>,
    norm_out: Norm,
    conv_out: Conv,
    quant: Conv,
    /// the latents' means, then their deviations
    stat: Vec<f32>,
}

impl FrameEncoder {
    /// Reads the encoder of a video VAE's file onto the GPU (0.4 GB), where it stays until it is dropped.
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<FrameEncoder> {
        let ck = Checkpoint::open(path)?;
        let has = |name: &str| ck.tensors.contains_key(name);
        ensure!(
            has("encoder.conv_in.weight"),
            "{} has no encoder: a VAE that only decodes cannot take a video's first or last frame",
            ck.path
                .file_name()
                .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
        );
        let conv = |pre: &str| Conv::load(e, &ck, pre);
        let norm = |pre: &str| Norm::load(e, &ck, pre);
        let mut levels = Vec::new();
        while has(&format!("encoder.down.{}.block.0.conv1.weight", levels.len())) {
            let l = format!("encoder.down.{}", levels.len());
            let mut blocks = Vec::new();
            while has(&format!("{l}.block.{}.conv1.weight", blocks.len())) {
                let b = format!("{l}.block.{}", blocks.len());
                let skip = format!("{b}.nin_shortcut");
                blocks.push(Block {
                    norm1: norm(&format!("{b}.norm1"))?,
                    conv1: conv(&format!("{b}.conv1"))?,
                    norm2: norm(&format!("{b}.norm2"))?,
                    conv2: conv(&format!("{b}.conv2"))?,
                    skip: has(&format!("{skip}.weight")).then(|| conv(&skip)).transpose()?,
                });
            }
            let down = format!("{l}.downsample.conv");
            let down = has(&format!("{down}.weight")).then(|| conv(&down)).transpose()?;
            levels.push(Level { blocks, down });
        }
        ensure!(
            1usize << levels.iter().filter(|l| l.down.is_some()).count() == RATIO,
            "the video VAE's encoder does not halve a picture four times"
        );
        let mut stat = ck.read_f32("latents_mean")?;
        stat.extend(ck.read_f32("latents_std")?);
        ensure!(stat.len() == 2 * CH, "the video VAE's latents have {CH} channels");
        Ok(FrameEncoder {
            conv_in: conv("encoder.conv_in")?,
            levels,
            norm_out: norm("encoder.norm_out")?,
            conv_out: conv("encoder.conv_out")?,
            quant: conv("quant_conv")?,
            stat,
        })
    }

    /// One tile's latent mean before it is normalized, [24, h / 16, w / 16].
    fn tile(&self, e: &Engine, x: &Tensor) -> Result<Vec<f32>> {
        let mut x = self.conv_in.apply(e, x, 1)?;
        for l in &self.levels {
            for b in &l.blocks {
                let h = b.conv1.apply(e, &b.norm1.apply(e, &x)?, 1)?;
                let h = b.conv2.apply(e, &b.norm2.apply(e, &h)?, 1)?;
                x = match &b.skip {
                    Some(s) => ops::add(e, &s.apply(e, &x, 1)?, &h)?,
                    None => ops::add(e, &x, &h)?,
                };
            }
            if let Some(d) = &l.down {
                x = d.apply(e, &x, 2)?;
            }
        }
        let x = self.conv_out.apply(e, &self.norm_out.apply(e, &x)?, 1)?;
        self.quant.apply(e, &x, 1)?.slice0(0, CH)?.to_f32()
    }

    /// The latent of a picture (`rgb`: h x w x 3 in 0..1, the sides multiples of 32), [24, 1, h / 16, w / 16].
    pub fn encode(&self, e: &Engine, rgb: &[f32], w: usize, h: usize) -> Result<Tensor> {
        ensure!(
            w.is_multiple_of(2 * RATIO) && h.is_multiple_of(2 * RATIO) && w > 0 && h > 0 && rgb.len() == 3 * w * h,
            "a frame of {w} x {h}"
        );
        let ((ys, yo), (xs, xo)) = (split_tiles(h), split_tiles(w));
        let (th, tw) = (TILE.min(h), TILE.min(w));
        let (lh, lw) = (th / RATIO, tw / RATIO);
        let mut raw = Vec::with_capacity(ys.len() * xs.len());
        for y in &ys {
            for x in &xs {
                let mut px = Vec::with_capacity(3 * th * tw);
                for c in 0..3 {
                    let (mean, dev) = (IMG_STAT[c], IMG_STAT[3 + c]);
                    for r in 0..th {
                        px.extend((0..tw).map(|k| (rgb[((y + r) * w + x + k) * 3 + c] - mean) / dev));
                    }
                }
                raw.push(self.tile(e, &Tensor::from_f32(&e.dev, [3, th, tw], &px)?)?);
            }
        }
        // each tile faded in over the one above, then over the one to its left, both as they were encoded
        let (hh, ww) = (h / RATIO, w / RATIO);
        let mut out = vec![0f32; CH * hh * ww];
        let fade = |a: f32, b: f32, k: usize, n: usize| {
            let t = k as f32 / n as f32;
            a * (1.0 - t) + b * t
        };
        for (i, y) in ys.iter().enumerate() {
            for (j, x) in xs.iter().enumerate() {
                let own = &raw[i * xs.len() + j];
                for c in 0..CH {
                    for r in 0..lh {
                        for k in 0..lw {
                            let at = |r: usize, k: usize| (c * lh + r) * lw + k;
                            let mut v = own[at(r, k)];
                            if i > 0 && r < yo[i - 1] / RATIO {
                                let n = yo[i - 1] / RATIO;
                                v = fade(raw[(i - 1) * xs.len() + j][at(lh - n + r, k)], v, r, n);
                            }
                            if j > 0 && k < xo[j - 1] / RATIO {
                                let n = xo[j - 1] / RATIO;
                                v = fade(raw[i * xs.len() + j - 1][at(r, lw - n + k)], v, k, n);
                            }
                            // (what the next tile takes over is written again by it)
                            out[(c * hh + y / RATIO + r) * ww + x / RATIO + k] = v;
                        }
                    }
                }
            }
        }
        for (c, plane) in out.chunks_exact_mut(hh * ww).enumerate() {
            for v in plane {
                *v = (*v - self.stat[c]) / self.stat[CH + c];
            }
        }
        Tensor::from_f32(&e.dev, [CH, 1, hh, ww], &out)
    }
}
