//! The audio VAE's decoder (minimax_h3_audio_vae): 40 latent frames of 32 channels a second to 32,000 samples, an ear
//! at a time. A projection, then seven stages that each lengthen the signal (5, 5, 2, 2, 2, 2, 2 times) and halve its
//! channels, a stage's three residual blocks (kernels of 3, 7 and 11) averaged; every activation is x + sin^2(a x) / b,
//! made at twice the rate and filtered back, so it adds nothing above what the rate holds (BigVGAN's design). In F32:
//! the whole decoder is 0.3 GB.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops::gemm_f32_strided;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

use super::{H3V, bk};

pub const RATE: u32 = 32_000;
const STAGES: [(usize, usize); 7] = [(5, 9), (5, 9), (2, 4), (2, 4), (2, 4), (2, 4), (2, 4)];
const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];

/// A 1D convolution as a product: a row of the weight an output channel, over the inputs' channels and taps.
struct Conv {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    i: usize,
    o: usize,
    taps: usize,
    /// the spacing of a convolution's taps, or a transposed one's stride (`up`)
    step: usize,
    up: bool,
}

/// An activation: each channel's alpha and beta (their logarithms), and the filters up and down.
struct Snake {
    alpha: Vec<f32>,
    beta: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Stage {
    up: Conv,
    /// [kernel][layer]: activation, dilated convolution, activation, convolution
    blocks: Vec<Vec<(Snake, Conv, Snake, Conv)>>,
}

/// The decoder, its weights in host memory: they are small, and go to the GPU for a decode only.
pub struct AudioVae {
    mean: Vec<f32>,
    std: Vec<f32>,
    project: Conv,
    first: Conv,
    stages: Vec<Stage>,
    snake: Snake,
    last: Conv,
}

impl Conv {
    fn load(ck: &Checkpoint, name: &str, [o, i, taps]: [usize; 3], step: usize, up: bool, bias: bool) -> Result<Conv> {
        let weight = format!("{name}.weight");
        // (a transposed convolution's weight has its inputs first)
        let want = if up { [i, o, taps] } else { [o, i, taps] };
        let shape = &ck.get(&weight)?.shape;
        ensure!(shape == &want, "{weight} is {shape:?}, expected {want:?}");
        let mut w = ck.read_f32(&weight)?;
        if up {
            let v = w;
            w = Vec::with_capacity(v.len());
            for c in 0..o {
                for k in 0..i {
                    w.extend(&v[(k * o + c) * taps..][..taps]);
                }
            }
        }
        let b = if bias {
            Some(channels(ck, &format!("{name}.bias"), o)?)
        } else {
            None
        };
        Ok(Conv {
            w,
            b,
            i,
            o,
            taps,
            step,
            up,
        })
    }

    /// The convolution of x ([time, i]): [time, o], or a transposed one's [step x time, o].
    fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let (len, k) = (x.shape.0[0], self.i * self.taps);
        let (n, pad, dil, stride) = if self.up {
            (len * self.step, (self.taps - self.step) / 2, 1, self.step)
        } else {
            (len, (self.taps - 1) / 2, self.step, 1)
        };
        let w = Tensor::from_f32(&e.dev, [self.o, k], &self.w)?;
        let y = Tensor::alloc(&e.dev, DType::F32, [n, self.o])?;
        let u = Tensor::alloc(&e.dev, DType::F32, [n, k])?;
        let (xp, up, vals) = (x.ptr(), u.ptr(), (n * k) as u64);
        let (lu, iu, tu) = (len as u32, self.i as u32, self.taps as u32);
        let (pad, dil, stride) = (pad as i32, dil as i32, stride as i32);
        go(
            e,
            "a_unfold",
            n * k,
            &mut [
                arg(&xp),
                arg(&up),
                arg(&lu),
                arg(&iu),
                arg(&tu),
                arg(&pad),
                arg(&dil),
                arg(&stride),
                arg(&vals),
            ],
        )?;
        gemm_f32_strided(
            e,
            true,
            false,
            self.o,
            n,
            k,
            (&w, k, 0, 0),
            (&u, k, 0, 0),
            (&y, self.o, 0, 0),
            1,
            false,
        )?;
        if let Some(b) = &self.b {
            let b = Tensor::from_f32(&e.dev, [self.o], b)?;
            bk::bias(e, &y, &b, &y, self.o as u32, 0, n as u32)?;
        }
        Ok(y)
    }
}

fn channels(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Ok(v)
}

impl Snake {
    fn load(ck: &Checkpoint, name: &str, ch: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: channels(ck, &format!("{name}.act.alpha"), ch)?,
            beta: channels(ck, &format!("{name}.act.beta"), ch)?,
            up: channels(ck, &format!("{name}.upsample.filter"), 12)?,
            down: channels(ck, &format!("{name}.downsample.lowpass.filter"), 12)?,
        })
    }

    fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let [len, ch] = x.shape.dims2("a signal")?;
        let o = Tensor::alloc(&e.dev, DType::F32, [len, ch])?;
        let up = |v: &[f32]| Tensor::from_f32(&e.dev, [v.len()], v);
        let ts = [up(&self.alpha)?, up(&self.beta)?, up(&self.up)?, up(&self.down)?];
        let ptrs = [x, &ts[0], &ts[1], &ts[2], &ts[3], &o].map(Tensor::ptr);
        let (lu, cu, n) = (len as u32, ch as u32, (len * ch) as u64);
        let mut args: Vec<_> = ptrs.iter().map(arg).collect();
        args.extend([arg(&lu), arg(&cu), arg(&n)]);
        go(e, "a_snake", len * ch, &mut args)?;
        Ok(o)
    }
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

/// o = (o, or 0) + x f
fn add(e: &Engine, o: &Tensor, x: &Tensor, f: f32, fresh: bool) -> Result<()> {
    let (op, xp, fr, n) = (o.ptr(), x.ptr(), fresh as u32, o.numel() as u64);
    go(
        e,
        "a_add",
        o.numel(),
        &mut [arg(&op), arg(&xp), arg(&f), arg(&fr), arg(&n)],
    )
}

impl AudioVae {
    /// (its weights stay in host memory, each layer's on the GPU while it runs: nothing to hold there)
    pub fn make_resident(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn evict(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<AudioVae> {
        let ck = Checkpoint::open(path)?;
        let shape = &ck.get("decoder.conv_pre.weight")?.shape;
        ensure!(shape.len() == 3, "decoder.conv_pre.weight is {shape:?}");
        let (wide, mut ch) = (shape[1], shape[0]);
        let first = Conv::load(&ck, "decoder.conv_pre", [ch, wide, 7], 1, false, true)?;
        let mut stages = Vec::new();
        for (s, (rate, taps)) in STAGES.into_iter().enumerate() {
            let up = Conv::load(&ck, &format!("decoder.ups.{s}.0"), [ch / 2, ch, taps], rate, true, true)?;
            ch /= 2;
            let mut blocks = Vec::new();
            for (j, taps) in KERNELS.into_iter().enumerate() {
                let pre = format!("decoder.resblocks.{}", s * KERNELS.len() + j);
                let mut layers = Vec::new();
                for (l, dil) in DILATIONS.into_iter().enumerate() {
                    let conv =
                        |n: &str, dil| Conv::load(&ck, &format!("{pre}.{n}.{l}"), [ch, ch, taps], dil, false, true);
                    let snake = |k: usize| Snake::load(&ck, &format!("{pre}.activations.{k}"), ch);
                    layers.push((
                        snake(2 * l)?,
                        conv("convs1", dil)?,
                        snake(2 * l + 1)?,
                        conv("convs2", 1)?,
                    ));
                }
                blocks.push(layers);
            }
            stages.push(Stage { up, blocks });
        }
        Ok(AudioVae {
            mean: channels(&ck, "latents_mean", 32)?,
            std: channels(&ck, "latents_std", 32)?,
            project: Conv::load(&ck, "dec_in_proj", [wide, 32, 1], 1, false, true)?,
            first,
            stages,
            snake: Snake::load(&ck, "decoder.activation_post", ch)?,
            last: Conv::load(&ck, "decoder.conv_post", [1, ch, 7], 1, false, false)?,
        })
    }

    /// Decodes a [32, ears, frames] latent: each ear's samples, 800 a latent frame, in -1 .. 1.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<Vec<Vec<f32>>> {
        let [ch, ears, len] = lat.shape.dims3("audio latent")?;
        ensure!(
            ch == 32 && len > 0,
            "an audio latent of {:?}, expected [32, ears, frames]",
            lat.shape
        );
        let z = lat.to_f32()?;
        (0..ears).map(|ear| self.ear(e, &z, [ears, len], ear)).collect()
    }

    fn ear(&self, e: &Engine, z: &[f32], [ears, len]: [usize; 2], ear: usize) -> Result<Vec<f32>> {
        let mut rows = Vec::with_capacity(len * 32);
        for t in 0..len {
            rows.extend((0..32).map(|c| z[(c * ears + ear) * len + t] * self.std[c] + self.mean[c]));
        }
        let x = Tensor::from_f32(&e.dev, [len, 32], &rows)?;
        let mut x = self.first.run(e, &self.project.run(e, &x)?)?;
        for s in &self.stages {
            x = s.up.run(e, &x)?;
            let sum = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
            for (j, layers) in s.blocks.iter().enumerate() {
                let mut y = x.clone();
                for (a1, c1, a2, c2) in layers {
                    let r = c2.run(e, &a2.run(e, &c1.run(e, &a1.run(e, &y)?)?)?)?;
                    add(e, &r, &y, 1.0, false)?;
                    y = r;
                }
                add(e, &sum, &y, 1.0 / s.blocks.len() as f32, j == 0)?;
            }
            x = sum;
        }
        let v = self.last.run(e, &self.snake.run(e, &x)?)?.to_f32()?;
        Ok(v.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect())
    }
}
