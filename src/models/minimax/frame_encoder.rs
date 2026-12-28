//! The video VAE's encoder: a picture held in a video or referred to, or a clip referred to, to its latent.
//!
//! The encoder is a stack of causal 3D convolutions (six levels of two residual blocks, the first four halving the
//! picture, the second and third the frames too). A clip goes through it a frame at a time: a convolution's frame counts
//! towards the output at its own time and at the next two, so each frame is read once, multiplied by the kernel's three
//! slices in time together, and what it adds to the coming outputs is carried until they are due. Nothing but these sums
//! is kept of the frames before. A lone picture has only zeros before it and nothing after, so it needs the kernels' last
//! slices alone.
//!
//! A clip is encoded in runs of 17 frames, each as if nothing came before it, giving 5 latent frames. Pictures and
//! frames are encoded in tiles of 256 pixels, their latents blended where they overlap, as the decoder's are; the
//! latent is the mean of the encoder's distribution.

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
/// The frames encoded together, and the latent frames they give.
const RUN: usize = 17;
const RUN_LATENTS: usize = 5;
/// The levels whose halving is of the frames too.
const HALVES_TIME: [usize; 2] = [1, 2];
/// The most floats of a convolution's columns held at once (256 MB).
const COLS: usize = 64 << 20;

/// A convolution: its kernel's slices in time, one after the other ([slices x out, in, k, k]), and its bias.
struct Conv {
    w: Tensor,
    b: Tensor,
    halves_time: bool,
    /// products on tensor cores, in TF32: a clip has many, and its latent is as near the recording's as in F32
    fast: bool,
}

/// What the frames so far add to a convolution's coming outputs: the next one's, and the one's after it.
#[derive(Default)]
struct Due(Option<Tensor>, Option<Tensor>);

/// A convolution's place in a run: the frames it has taken, and what they left due.
#[derive(Default)]
struct Past {
    taken: usize,
    due: Due,
}

impl Conv {
    /// The 3D convolution `pre`: its kernel's last slice in time, and for `clips` the others, those used together side
    /// by side.
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, clips: bool, halves_time: bool) -> Result<Conv> {
        let name = format!("{pre}.weight");
        let shape = ck.get(&name)?.shape.clone();
        ensure!(
            shape.len() == 5 && shape[2] == shape[3] && shape[3] == shape[4] && matches!(shape[2], 1 | 3),
            "{name} is {shape:?}, expected a 1 x 1 x 1 or 3 x 3 x 3 convolution"
        );
        let (o, i, k) = (shape[0], shape[1], shape[2]);
        let slices: &[usize] = match (k, clips, halves_time) {
            (1, ..) => &[0],
            (_, false, _) => &[2],
            (_, true, false) => &[2, 1, 0],
            (_, true, true) => &[2, 0, 1],
        };
        let all = ck.read_f32(&name)?;
        let mut w = Vec::with_capacity(all.len() / k * slices.len());
        for s in slices {
            w.extend((all.chunks_exact(k * k * k)).flat_map(|t| &t[s * k * k..][..k * k]));
        }
        let b = ck.read_f32(&format!("{pre}.bias"))?;
        ensure!(b.len() == o, "{pre}.bias: {} values, expected {o}", b.len());
        Ok(Conv {
            w: Tensor::from_f32(&e.dev, [slices.len() * o, i, k, k], &w)?,
            b: Tensor::from_f32(&e.dev, [o], &b)?,
            halves_time,
            fast: clips,
        })
    }

    /// The next frame `x` of a run, `left` frames of it to come from this one on: the output due, or none where the
    /// frames are halved and this is an odd one.
    fn next(&self, e: &Engine, x: &Tensor, stride: usize, past: &mut Past, left: usize) -> Result<Option<Tensor>> {
        if self.w.shape.0[2] == 1 {
            return Ok(Some(ops::conv2d(e, x, &self.w, Some(&self.b), false)?));
        }
        let odd = past.taken % 2 == 1;
        past.taken += 1;
        let sum = |due: Option<Tensor>, x: Tensor| match due {
            Some(d) => ops::add(e, &d, &x),
            None => Ok(x),
        };
        if self.halves_time && odd {
            if left > 1 {
                let x = self.slices(e, x, stride, 2, 1)?.remove(0);
                past.due.0 = Some(sum(past.due.0.take(), x)?);
            }
            return Ok(None);
        }
        let n = match self.halves_time {
            true => left.div_ceil(2).min(2),
            false => left.min(3),
        };
        let mut parts = self.slices(e, x, stride, 0, n)?.into_iter();
        let out = sum(past.due.0.take(), parts.next().expect("a slice"))?;
        past.due.0 = match (past.due.1.take(), parts.next()) {
            (due, Some(x)) => Some(sum(due, x)?),
            (due, None) => due,
        };
        past.due.1 = parts.next();
        ops::add_channels(e, &out, &self.b)?;
        Ok(Some(out))
    }

    /// `x` through `n` of the kernel's slices from the `first` on, without the bias.
    fn slices(&self, e: &Engine, x: &Tensor, stride: usize, first: usize, n: usize) -> Result<Vec<Tensor>> {
        let [all, cin, ..] = self.w.shape.dims4("a convolution")?;
        let cout = self.b.numel();
        let [c, h, w] = x.shape.dims3("a convolution's input")?;
        ensure!(
            c == cin && h.is_multiple_of(stride) && w.is_multiple_of(stride) && h > 1 && w > 1,
            "a convolution of {cin} channels over {:?}",
            x.shape
        );
        ensure!(
            (first + n) * cout <= all,
            "this encoder was loaded for pictures, not clips"
        );
        let (ho, wo) = (h / stride, w / stride);
        let (p, k) = (ho * wo, cin * 9);
        let o = Tensor::alloc(&e.dev, DType::F32, [n, cout, ho, wo])?;
        let chunk = (COLS / k).clamp(1, p);
        let col = Tensor::alloc(&e.dev, DType::F32, [k * chunk])?;
        let f = e.dev.function(&H3V, "e_cols")?;
        for p0 in (0..p).step_by(chunk) {
            let m = chunk.min(p - p0);
            let (xp, cp, ci, hi, wi, st, at, mi) = (
                x.ptr(),
                col.ptr(),
                cin as i32,
                h as i32,
                w as i32,
                stride as i32,
                p0 as u64,
                m as i32,
            );
            launch(
                &e.dev,
                &f,
                ((k * m).div_ceil(256) as u32, 1, 1),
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
                    arg(&mi),
                ],
            )?;
            gemm_f32_strided(
                e,
                false,
                false,
                m,
                n * cout,
                k,
                (&col, m, 0, 0),
                (&self.w, k, 0, first * cout * k),
                (&o, p, 0, p0),
                1,
                self.fast,
            )?;
        }
        (0..n).map(|i| o.slice0(i, 1)?.reshape([cout, ho, wo])).collect()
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

/// A run's frames going through the encoder: every convolution's past, in the order they are met.
struct Going<'a> {
    e: &'a Engine,
    pasts: Vec<Past>,
    at: usize,
}

impl Going<'_> {
    fn conv(&mut self, c: &Conv, x: &Tensor, stride: usize, left: usize) -> Result<Option<Tensor>> {
        if self.at == self.pasts.len() {
            self.pasts.push(Past::default());
        }
        self.at += 1;
        c.next(self.e, x, stride, &mut self.pasts[self.at - 1], left)
    }

    /// A convolution that keeps every frame.
    fn every(&mut self, c: &Conv, x: &Tensor, left: usize) -> Result<Tensor> {
        Ok(self.conv(c, x, 1, left)?.expect("an output for every frame"))
    }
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
    /// Reads the encoder of a video VAE's file onto the GPU, where it stays until it is dropped: what pictures need of
    /// it (0.4 GB), and for `clips` all of it (1.2 GB).
    pub fn load(e: &Engine, path: impl AsRef<Path>, clips: bool) -> Result<FrameEncoder> {
        let ck = Checkpoint::open(path)?;
        let has = |name: &str| ck.tensors.contains_key(name);
        ensure!(
            has("encoder.conv_in.weight"),
            "{} has no encoder: a VAE that only decodes cannot take pictures or clips",
            ck.path
                .file_name()
                .map_or_else(String::new, |f| f.to_string_lossy().into_owned())
        );
        let conv = |pre: &str| Conv::load(e, &ck, pre, clips, false);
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
            let down = has(&format!("{down}.weight")).then(|| {
                let halves_time = HALVES_TIME.contains(&levels.len());
                Conv::load(e, &ck, &down, clips, halves_time)
            });
            let down = down.transpose()?;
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

    /// The next frame of a run in one tile, `left` frames of it to come from this one on: the latent mean due with it,
    /// if one is, before it is normalized: [24, h / 16, w / 16].
    fn next(&self, go: &mut Going, x: &Tensor, mut left: usize) -> Result<Option<Tensor>> {
        let e = go.e;
        go.at = 0;
        let mut x = go.every(&self.conv_in, x, left)?;
        for l in &self.levels {
            for b in &l.blocks {
                let h = go.every(&b.conv1, &b.norm1.apply(e, &x)?, left)?;
                let h = go.every(&b.conv2, &b.norm2.apply(e, &h)?, left)?;
                x = match &b.skip {
                    Some(s) => ops::add(e, &go.every(s, &x, left)?, &h)?,
                    None => ops::add(e, &x, &h)?,
                };
            }
            if let Some(d) = &l.down {
                let Some(y) = go.conv(d, &x, 2, left)? else {
                    return Ok(None);
                };
                x = y;
                if d.halves_time {
                    left = left.div_ceil(2);
                }
            }
        }
        let x = go.every(&self.conv_out, &self.norm_out.apply(e, &x)?, left)?;
        Ok(Some(go.every(&self.quant, &x, left)?.slice0(0, CH)?))
    }

    /// The latent of a picture (`rgb`: h x w x 3 in 0..1, the sides multiples of 32), [24, 1, h / 16, w / 16].
    pub fn encode(&self, e: &Engine, rgb: &[f32], w: usize, h: usize) -> Result<Tensor> {
        let mut latents = self.run(e, &[rgb], w, h, &mut || Ok(()))?;
        Tensor::from_f32(&e.dev, [CH, 1, h / RATIO, w / RATIO], &latents.remove(0))
    }

    /// The latent of a clip of `n` frames, 17 k + 5 of them (`frame(i)`: the i-th as `encode` takes a picture),
    /// [24, 5 k + 2, h / 16, w / 16]. `step` is told how much is done, in tiles, and of how many.
    pub fn encode_clip(
        &self,
        e: &Engine,
        n: usize,
        frame: &mut dyn FnMut(usize) -> Result<Vec<f32>>,
        (w, h): (usize, usize),
        step: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        ensure!(n % RUN == RUN_LATENTS, "a clip of {n} frames");
        let of = n.div_ceil(RUN) * split_tiles(h).0.len() * split_tiles(w).0.len();
        let mut done = 0;
        let mut latents = Vec::new();
        for start in (0..n).step_by(RUN) {
            // (the last run is of 5 frames, whose 2 latent frames need nothing after them)
            let frames: Vec<Vec<f32>> = (start..n.min(start + RUN)).map(&mut *frame).collect::<Result<_>>()?;
            let frames: Vec<&[f32]> = frames.iter().map(Vec::as_slice).collect();
            latents.extend(self.run(e, &frames, w, h, &mut || {
                done += 1;
                step(done, of)
            })?);
        }
        let (count, plane) = (latents.len(), h / RATIO * (w / RATIO));
        let mut out = Vec::with_capacity(CH * count * plane);
        for c in 0..CH {
            for z in &latents {
                out.extend_from_slice(&z[c * plane..][..plane]);
            }
        }
        Tensor::from_f32(&e.dev, [CH, count, h / RATIO, w / RATIO], &out)
    }

    /// The latent frames of up to 17 frames, normalized, each [24, h / 16, w / 16]. `step` is called after each tile.
    fn run(
        &self,
        e: &Engine,
        frames: &[&[f32]],
        w: usize,
        h: usize,
        step: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            w.is_multiple_of(2 * RATIO) && h.is_multiple_of(2 * RATIO) && w > 0 && h > 0,
            "a frame of {w} x {h}"
        );
        ensure!(
            frames.iter().all(|f| f.len() == 3 * w * h),
            "a frame that is not {w} x {h}"
        );
        let ((ys, _), (xs, _)) = (split_tiles(h), split_tiles(w));
        let (th, tw) = (TILE.min(h), TILE.min(w));
        // (each latent frame's tiles)
        let mut raw: Vec<Vec<Vec<f32>>> = vec![];
        for y in &ys {
            for x in &xs {
                let mut go = Going {
                    e,
                    pasts: vec![],
                    at: 0,
                };
                let mut due = vec![];
                for (t, rgb) in frames.iter().enumerate() {
                    let mut px = Vec::with_capacity(3 * th * tw);
                    for c in 0..3 {
                        let (mean, dev) = (IMG_STAT[c], IMG_STAT[3 + c]);
                        for r in 0..th {
                            px.extend((0..tw).map(|k| (rgb[((y + r) * w + x + k) * 3 + c] - mean) / dev));
                        }
                    }
                    let px = Tensor::from_f32(&e.dev, [3, th, tw], &px)?;
                    due.extend(self.next(&mut go, &px, frames.len() - t)?);
                }
                raw.resize_with(due.len(), Vec::new);
                for (tiles, z) in raw.iter_mut().zip(&due) {
                    tiles.push(z.to_f32()?);
                }
                step()?;
            }
        }
        Ok(raw.iter().map(|tiles| self.blend(tiles, w, h)).collect())
    }

    /// A latent frame of a picture of `w` x `h` from its tiles', normalized.
    fn blend(&self, raw: &[Vec<f32>], w: usize, h: usize) -> Vec<f32> {
        let ((ys, yo), (xs, xo)) = (split_tiles(h), split_tiles(w));
        let (lh, lw) = (TILE.min(h) / RATIO, TILE.min(w) / RATIO);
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
        out
    }
}
