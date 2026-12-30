//! MiniMax-H3's latent upscaler: a video latent to one of any other width and height. Residual blocks of 3 x 3 x 3
//! convolutions at the latent's own size, a bilinear resize of each frame, then as many blocks at the new size; every
//! other block is followed by a convolution over time, a channel at a time. Each residual block is told how much larger
//! the result is.
//!
//! It takes the diffusion model's normalized latent and gives one, but was trained on latents normalized once more by
//! the same means and deviations. Values are F32; the products read F16 and are summed in F32.

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::models::ltx::latent_upscaler::{Conv, Loader, Norm, Pass};
use crate::ops;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residence, Residency, Weight};

use super::H3V;

const CH: usize = 24;
/// How wide what tells a block the scale is.
const EMB: usize = 64;
/// The latents' means, then their deviations: the video VAE's.
const STAT: [f32; 2 * CH] = [
    0.858_090_34,
    -0.960_659_15,
    1.066_164,
    -0.509_032_55,
    -0.272_758_2,
    -1.367_541_4,
    -0.255_325_5,
    -0.269_075_54,
    -0.537_684_1,
    -0.046_409_73,
    0.665_737_03,
    0.196_901_28,
    -0.546_060_8,
    -0.403_534_2,
    -0.236_830_25,
    0.259_284_53,
    -0.301_339_45,
    0.211_341_99,
    -1.120_684_9,
    0.358_193_34,
    -0.042_251_438,
    0.260_483,
    0.228_640_93,
    0.705_603_2,
    1.222_377_4,
    1.276_726_4,
    1.683_177_5,
    1.754_945_5,
    1.563_621_6,
    2.194_143_5,
    0.965_313_8,
    1.056_988_6,
    0.841_948_9,
    0.772_995_3,
    1.895_593_8,
    0.946_841_84,
    0.799_680_95,
    0.449_889,
    0.719_74,
    0.693_629_3,
    2.961_095,
    2.769_42,
    3.049_618_5,
    2.108_805_4,
    3.276_226_3,
    3.162_735_7,
    2.281_681_3,
    2.612_784_4,
];

/// A linear layer on the host: its weight [out, in] and bias.
struct Small {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Small {
    fn load(ck: &Checkpoint, name: &str, [o, i]: [usize; 2]) -> Result<Small> {
        let (w, b) = (
            ck.read_f32(&format!("{name}.weight"))?,
            ck.read_f32(&format!("{name}.bias"))?,
        );
        ensure!(
            w.len() == o * i && b.len() == o,
            "{name}: {} and {} values, expected {o} x {i}",
            w.len(),
            b.len()
        );
        Ok(Small { w, b })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        (self.w.chunks_exact(x.len()).zip(&self.b))
            .map(|(row, b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b)
            .collect()
    }
}

fn silu(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|v| v / (1.0 + crate::fma::expf32(-v))).collect()
}

struct Block {
    norm: Norm,
    first: Conv,
    /// the scale's embedding to what the second norm's scale and shift are changed by
    told: Small,
    out_norm: [Vec<f32>; 2],
    last: Conv,
    over_time: Option<OverTime>,
}

/// A convolution over time, each channel by itself (its weight [channels, taps]), then one over the channels.
struct OverTime {
    norm: Norm,
    w: Tensor,
    b: Tensor,
    taps: usize,
    mix: Tensor,
    mix_b: Tensor,
}

pub struct LatentUpscaler {
    res: Residence,
    first: Conv,
    embed: [Small; 2],
    before: Vec<Block>,
    after: Vec<Block>,
    norm: Norm,
    last: Conv,
}

fn go(e: &Engine, name: &str, n: usize, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    let grid = (n.div_ceil(256) as u32, 1, 1);
    launch(&e.dev, &e.dev.function(&H3V, name)?, grid, 256, 0, args)
}

impl OverTime {
    fn load(l: &Loader, name: &str, ch: usize) -> Result<OverTime> {
        let shape = &l.ck.get(&format!("{name}.dwconv.weight"))?.shape;
        ensure!(
            shape.len() == 5 && shape[0] == ch && shape[1] == 1 && shape[2] % 2 == 1 && shape[3..] == [1, 1],
            "{name}.dwconv.weight is {shape:?}, expected [{ch}, 1, taps, 1, 1]"
        );
        let taps = shape[2];
        let f32s = |name: String, shape: &[usize]| -> Result<Tensor> {
            let v = l.ck.read_f32(&name)?;
            ensure!(v.len() == shape.iter().product::<usize>(), "{name}: {} values", v.len());
            Tensor::from_f32(&l.e.dev, shape.to_vec(), &v)
        };
        Ok(OverTime {
            norm: l.norm(&format!("{name}.norm"), ch)?,
            w: f32s(format!("{name}.dwconv.weight"), &[ch, taps])?,
            b: f32s(format!("{name}.dwconv.bias"), &[ch])?,
            taps,
            mix: f32s(format!("{name}.pwconv.weight"), &[ch, ch, 1, 1])?,
            mix_b: f32s(format!("{name}.pwconv.bias"), &[ch])?,
        })
    }

    fn run(&self, p: Pass, x: &Tensor) -> Result<Tensor> {
        let (e, [c, f, h, w]) = (p.e, x.shape.dims4("the upscaler's values")?);
        let y = self.norm.run(p, x, true)?;
        let o = Tensor::alloc(&e.dev, DType::F32, [c, f * h, w])?;
        let (yp, wp, bp, op) = (y.ptr(), self.w.ptr(), self.b.ptr(), o.ptr());
        let (taps, fi, plane, n) = (self.taps as i32, f as i32, (h * w) as u64, o.numel() as u64);
        go(
            e,
            "u_over_time",
            o.numel(),
            &mut [
                arg(&yp),
                arg(&wp),
                arg(&bp),
                arg(&op),
                arg(&taps),
                arg(&fi),
                arg(&plane),
                arg(&n),
            ],
        )?;
        drop(y);
        let mixed = ops::conv2d(e, &o, &self.mix, Some(&self.mix_b), false)?;
        drop(o);
        ops::add(e, x, &mixed.reshape([c, f, h, w])?)
    }
}

impl Block {
    fn run(&self, p: Pass, x: &Tensor, emb: &[f32]) -> Result<Tensor> {
        let e = p.e;
        let y = self.first.run(p, &self.norm.run(p, x, true)?)?;
        // (the second norm's own scale and shift, themselves scaled and shifted)
        let told = self.told.run(emb);
        let (scale, shift) = told.split_at(told.len() / 2);
        let [mul, add] = &self.out_norm;
        let mul: Vec<f32> = mul.iter().zip(scale).map(|(m, s)| m * (1.0 + s)).collect();
        let add: Vec<f32> = (add.iter().zip(scale).zip(shift))
            .map(|((a, s), by)| a * (1.0 + s) + by)
            .collect();
        let norm = Norm {
            mul: Tensor::from_f32(&e.dev, [mul.len()], &mul)?,
            add: Tensor::from_f32(&e.dev, [add.len()], &add)?,
        };
        // (what a step has read is let go before the next: at a large size each is a gigabyte)
        let normed = norm.run(p, &y, true)?;
        drop(y);
        let y = self.last.run(p, &normed)?;
        drop(normed);
        let x = ops::add(e, x, &y)?;
        drop(y);
        match &self.over_time {
            Some(t) => t.run(p, &x),
            None => Ok(x),
        }
    }
}

/// Each frame of `x` at `h` x `w`, bilinear between the centres of its places.
fn resize(e: &Engine, x: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let [c, f, hi, wi] = x.shape.dims4("the upscaler's values")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [c, f, h, w])?;
    let (xp, op, n) = (x.ptr(), o.ptr(), o.numel() as u64);
    let is = [hi, wi, h, w].map(|v| v as i32);
    let mut args = vec![arg(&xp), arg(&op)];
    args.extend(is.iter().map(arg));
    args.push(arg(&n));
    go(e, "u_resize", o.numel(), &mut args)?;
    Ok(o)
}

/// Each channel's values as `of` its number and the value.
fn each(e: &Engine, x: &Tensor, of: impl Fn(usize, f32) -> f32) -> Result<Tensor> {
    let mut v = x.to_f32()?;
    let plane = v.len() / CH;
    for (c, p) in v.chunks_exact_mut(plane).enumerate() {
        p.iter_mut().for_each(|v| *v = of(c, *v));
    }
    Tensor::from_f32(&e.dev, x.shape.clone(), &v)
}

impl LatentUpscaler {
    pub fn load(e: &Engine, ck: &Checkpoint, res: Residency) -> Result<LatentUpscaler> {
        let l = Loader { e, ck, res };
        let ch = ck.get("conv_in.bias")?.shape.iter().product::<usize>();
        ensure!(
            ch > 0 && ch.is_multiple_of(32),
            "a latent upscaler {ch} channels wide: not MiniMax-H3's"
        );
        let has = |name: String| ck.tensors.contains_key(&name);
        // (the blocks and the convolutions over time are numbered together)
        let blocks = |root: &str| -> Result<Vec<Block>> {
            let mut all = Vec::new();
            let mut at = 0;
            while has(format!("{root}.{at}.in_layers.2.weight")) {
                let b = format!("{root}.{at}");
                let next = format!("{root}.{}", at + 1);
                let over_time = has(format!("{next}.dwconv.weight"));
                at += 1 + over_time as usize;
                all.push(Block {
                    norm: l.norm(&format!("{b}.in_layers.0"), ch)?,
                    first: l.conv(&format!("{b}.in_layers.2"), [ch, ch, 27])?,
                    told: Small::load(ck, &format!("{b}.emb_layers.1"), [2 * ch, EMB])?,
                    out_norm: [
                        ck.read_f32(&format!("{b}.out_norm.weight"))?,
                        ck.read_f32(&format!("{b}.out_norm.bias"))?,
                    ],
                    last: l.conv(&format!("{b}.out_layers.2"), [ch, ch, 27])?,
                    over_time: over_time.then(|| OverTime::load(&l, &next, ch)).transpose()?,
                });
            }
            ensure!(!all.is_empty(), "the latent upscaler has no {root}");
            Ok(all)
        };
        Ok(LatentUpscaler {
            res: Residence::new(res),
            first: l.conv("conv_in", [ch, CH, 27])?,
            embed: [
                Small::load(ck, "embed.0", [EMB, 1])?,
                Small::load(ck, "embed.2", [EMB, EMB])?,
            ],
            before: blocks("in_blocks")?,
            after: blocks("out_blocks")?,
            norm: l.norm("norm_out", ch)?,
            last: l.conv("conv_out", [CH, ch, 27])?,
        })
    }

    /// The video latent [24, frames, _, _] at `h` x `w`. `step` is called after each block, with how many there are.
    pub fn upscale(
        &self,
        e: &Engine,
        lat: &Tensor,
        [h, w]: [usize; 2],
        step: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        let [ch, _, hi, wi] = lat.shape.dims4("video latent")?;
        ensure!(
            ch == CH && lat.numel() > 0 && h > 0 && w > 0,
            "a video latent of {:?} to {h} x {w}, expected [{CH}, frames, h, w]",
            lat.shape
        );
        let pass = self.res.stream(&e.weights, self.weights())?;
        let p = Pass {
            e,
            streams: pass.is_some(),
            reads: DType::F16,
        };
        let scale = (w as f32 / wi as f32 + h as f32 / hi as f32) / 2.0;
        let emb = self.embed[1].run(&silu(self.embed[0].run(&[scale - 1.0])));
        let emb = silu(emb);
        let (mean, dev) = STAT.split_at(CH);
        let of = self.before.len() + self.after.len();
        let mut x = self.first.run(p, &each(e, lat, |c, v| (v - mean[c]) / dev[c])?)?;
        for (i, b) in self.before.iter().enumerate() {
            x = b.run(p, &x, &emb)?;
            step(i + 1, of)?;
        }
        x = resize(e, &x, h, w)?;
        for (i, b) in self.after.iter().enumerate() {
            x = b.run(p, &x, &emb)?;
            step(self.before.len() + i + 1, of)?;
        }
        let x = self.last.run(p, &self.norm.run(p, &x, true)?)?;
        each(e, &x, |c, v| v * dev[c] + mean[c])
    }

    /// Its weights, in the order a pass uses them.
    fn weights(&self) -> Vec<Weight> {
        let blocks = self.before.iter().chain(&self.after);
        let mut all = vec![self.first.w.clone()];
        all.extend(blocks.flat_map(|b| [b.first.w.clone(), b.last.w.clone()]));
        all.push(self.last.w.clone());
        all
    }

    /// Puts parked weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Takes a resident parked upscaler's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }
}
