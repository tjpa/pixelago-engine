//! LTX-2.5's latent upscaler: a video latent to one of twice the width and height, which a second, short sampling then
//! fills in. Residual blocks of 3 x 3 x 3 convolutions, 1024 channels wide, four before the upsampling and four after it.
//!
//! It works on the latent as the video VAE has it, not on the diffusion model's normalized one, so it is given the VAE's
//! means and deviations. Values are F32 throughout: in bf16 the result is 9 % off.
use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

use super::video_decoder::LTX_VAE;

const CH: usize = super::dit::CH;
const GROUPS: usize = 32;
const EPS: f32 = 1e-5;
/// Bytes of a product's scratch, and what its rows of places are a multiple of: a product of a stride that is not runs
/// at half the rate.
const SCRATCH: usize = 256 << 20;
const STRIDE: usize = 64;

pub(in crate::models) struct Conv {
    /// [outputs, inputs, taps]: 27 taps, or 9 in each frame alone
    pub(in crate::models) w: Weight,
    b: Tensor,
    shape: [usize; 3],
}

pub(in crate::models) struct Norm {
    pub(in crate::models) mul: Tensor,
    pub(in crate::models) add: Tensor,
}

struct Block {
    convs: [Conv; 2],
    norms: [Norm; 2],
}

pub struct LatentUpscaler {
    res: Residence,
    first: Conv,
    norm: Norm,
    before: Vec<Block>,
    up: Conv,
    after: Vec<Block>,
    last: Conv,
    /// the type its products read: BF16 or F16 (summed in F32), or F32
    pub reads: DType,
}

pub(in crate::models) struct Loader<'a> {
    pub(in crate::models) e: &'a Engine,
    pub(in crate::models) ck: &'a Checkpoint,
    pub(in crate::models) res: Residency,
}

impl Loader<'_> {
    pub(in crate::models) fn vector(&self, name: &str, n: usize) -> Result<Tensor> {
        let v = self.ck.read_f32(name)?;
        ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
        Tensor::from_f32(&self.e.dev, [n], &v)
    }

    pub(in crate::models) fn conv(&self, name: &str, [o, i, taps]: [usize; 3]) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let shape = &self.ck.get(&weight)?.shape;
        let want = [o, i, 3, 3, 3];
        let want = if taps == 27 { &want[..] } else { &want[..4] };
        ensure!(shape == want, "{weight} is {shape:?}, expected {want:?}");
        Ok(Conv {
            w: self.e.weights.add(self.res, self.ck, &weight, Convert::None)?,
            b: self.vector(&format!("{name}.bias"), o)?,
            shape: [o, i, taps],
        })
    }

    pub(in crate::models) fn norm(&self, name: &str, ch: usize) -> Result<Norm> {
        Ok(Norm {
            mul: self.vector(&format!("{name}.weight"), ch)?,
            add: self.vector(&format!("{name}.bias"), ch)?,
        })
    }

    fn blocks(&self, root: &str, ch: usize) -> Result<Vec<Block>> {
        (0..)
            .take_while(|b| self.ck.tensors.contains_key(&format!("{root}.{b}.conv1.weight")))
            .map(|b| {
                let conv = |k: usize| self.conv(&format!("{root}.{b}.conv{k}"), [ch, ch, 27]);
                let norm = |k: usize| self.norm(&format!("{root}.{b}.norm{k}"), ch);
                Ok(Block {
                    convs: [conv(1)?, conv(2)?],
                    norms: [norm(1)?, norm(2)?],
                })
            })
            .collect()
    }
}

/// What a pass needs beside its values: the engine, whether weights are dropped after their use, and the products' kind.
#[derive(Clone, Copy)]
pub(in crate::models) struct Pass<'a> {
    pub(in crate::models) e: &'a Engine,
    pub(in crate::models) streams: bool,
    pub(in crate::models) reads: DType,
}

impl Conv {
    pub(in crate::models) fn run(&self, p: Pass, x: &Tensor) -> Result<Tensor> {
        let (e, [o, i, taps]) = (p.e, self.shape);
        let [ch, f, h, w] = x.shape.dims4("the upscaler's values")?;
        ensure!(ch == i, "{ch} channels for a convolution of {i}");
        let (places, k) = (f * h * w, i * taps);
        let weight = e.weights.view(&self.w)?;
        let weight = match p.reads {
            DType::BF16 => weight,
            DType::F32 => ops::cast(e, &weight, DType::F32)?,
            to => ops::cast(e, &ops::cast(e, &weight, DType::F32)?, to)?,
        };
        let y = Tensor::alloc(&e.dev, DType::F32, [o, places])?;
        let chunk = (SCRATCH / p.reads.size() / k / STRIDE).max(1) * STRIDE;
        let chunk = chunk.min(places.next_multiple_of(STRIDE));
        let col = Tensor::alloc(&e.dev, p.reads, [k * chunk])?;
        let kind = match p.reads {
            DType::BF16 => 0i32,
            DType::F16 => 1,
            _ => 2,
        };
        let columns = e.dev.function(&LTX_VAE, "lu_columns")?;
        for p0 in (0..places).step_by(chunk) {
            let n = chunk.min(places - p0);
            let ld = n.next_multiple_of(STRIDE);
            let (xp, cp, at, pc, ldi) = (x.ptr(), col.ptr(), p0 as i64, n as i32, ld as i32);
            let is = [i, taps, f, h, w].map(|v| v as i32);
            let mut args = vec![arg(&xp), arg(&cp)];
            args.extend(is.iter().map(arg));
            args.extend([arg(&at), arg(&pc), arg(&ldi), arg(&kind)]);
            launch(
                &e.dev,
                &columns,
                (n.div_ceil(256) as u32, (i.div_ceil(32) * taps) as u32, 1),
                256,
                0,
                &mut args,
            )?;
            if p.reads == DType::F32 {
                let (a, b, c) = ((&col, ld, 0, 0), (&weight, k, 0, 0), (&y, places, 0, p0));
                ops::gemm_f32_strided(e, false, false, n, o, k, a, b, c, 1, false)?;
            } else {
                ops::gemm_half(e, [n, o, k], (&col, ld), &weight, (&y, places, p0))?;
            }
        }
        if p.streams {
            e.weights.drop_gpu(&self.w)?;
        }
        ops::add_channels(e, &y.reshape([o, f * h, w])?, &self.b)?;
        y.reshape([o, f, h, w])
    }
}

impl Norm {
    /// Normalized by groups of channels over the whole video, then SiLU if `silu`.
    pub(in crate::models) fn run(&self, p: Pass, x: &Tensor, silu: bool) -> Result<Tensor> {
        let [c, f, h, w] = x.shape.dims4("the upscaler's values")?;
        let flat = x.reshape([c, f * h, w])?;
        ops::group_norm(p.e, &flat, GROUPS, &self.mul, &self.add, EPS, silu)?.reshape([c, f, h, w])
    }
}

impl Block {
    fn run(&self, p: Pass, x: &Tensor) -> Result<Tensor> {
        let y = self.norms[0].run(p, &self.convs[0].run(p, x)?, true)?;
        let y = self.norms[1].run(p, &self.convs[1].run(p, &y)?, false)?;
        let o = Tensor::alloc(&p.e.dev, DType::F32, x.shape.clone())?;
        let (xp, yp, op, n) = (x.ptr(), y.ptr(), o.ptr(), o.numel() as i64);
        each_value(p.e, "lu_join", &o, &mut [arg(&xp), arg(&yp), arg(&op), arg(&n)])?;
        Ok(o)
    }
}

fn each_value(e: &Engine, name: &str, o: &Tensor, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    let grid = (o.numel().div_ceil(256) as u32, 1, 1);
    launch(&e.dev, &e.dev.function(&LTX_VAE, name)?, grid, 256, 0, args)
}

fn shuffle(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let [c, f, h, w] = x.shape.dims4("the upsampling's values")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [c / 4, f, 2 * h, 2 * w])?;
    let (xp, op, n) = (x.ptr(), o.ptr(), o.numel() as i64);
    let is = [f, h, w].map(|v| v as i32);
    let mut args = vec![arg(&xp), arg(&op)];
    args.extend(is.iter().map(arg));
    args.push(arg(&n));
    each_value(e, "lu_shuffle", &o, &mut args)?;
    Ok(o)
}

/// Each channel's values times its `mul`, plus its `add`.
fn scaled(e: &Engine, x: &Tensor, of: impl Fn(usize, f32) -> f32) -> Result<Tensor> {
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
        let wide = ck.get("initial_conv.bias")?.shape.iter().product::<usize>();
        ensure!(
            wide > 0 && wide.is_multiple_of(GROUPS) && ck.tensors.contains_key("upsampler.0.weight"),
            "a latent upscaler of another kind: only the one to twice the width and height is supported"
        );
        Ok(LatentUpscaler {
            res: Residence::new(res),
            first: l.conv("initial_conv", [wide, CH, 27])?,
            norm: l.norm("initial_norm", wide)?,
            before: l.blocks("res_blocks", wide)?,
            up: l.conv("upsampler.0", [4 * wide, wide, 9])?,
            after: l.blocks("post_upsample_res_blocks", wide)?,
            last: l.conv("final_conv", [CH, wide, 27])?,
            reads: DType::F16,
        })
    }

    /// The latent [128, f, h, w] as [128, f, 2h, 2w], both normalized by the video VAE's `mean` and `std`.
    pub fn upscale(&self, e: &Engine, lat: &Tensor, mean: &[f32], std: &[f32]) -> Result<Tensor> {
        self.upscale_traced(e, lat, mean, std, &mut |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn upscale_traced(
        &self,
        e: &Engine,
        lat: &Tensor,
        mean: &[f32],
        std: &[f32],
        see: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let [ch, ..] = lat.shape.dims4("video latent")?;
        ensure!(
            ch == CH && lat.numel() > 0 && mean.len() == CH && std.len() == CH,
            "a video latent of {:?}, expected [{CH}, frames, h, w]",
            lat.shape
        );
        let pass = self.res.stream(&e.weights, self.weights())?;
        let p = Pass {
            e,
            streams: pass.is_some(),
            reads: self.reads,
        };
        let x = scaled(e, lat, |c, v| v * std[c] + mean[c])?;
        let mut x = self.norm.run(p, &self.first.run(p, &x)?, true)?;
        see("initial", &x)?;
        for (i, b) in self.before.iter().enumerate() {
            x = b.run(p, &x)?;
            see(&format!("res{i}"), &x)?;
        }
        x = shuffle(e, &self.up.run(p, &x)?)?;
        for (i, b) in self.after.iter().enumerate() {
            x = b.run(p, &x)?;
            see(&format!("post{i}"), &x)?;
        }
        scaled(e, &self.last.run(p, &x)?, |c, v| (v - mean[c]) / std[c])
    }

    /// Its weights, in the order a pass uses them.
    fn weights(&self) -> Vec<Weight> {
        let blocks = |b: &[Block]| -> Vec<Weight> {
            let convs = b.iter().flat_map(|b| b.convs.iter());
            convs.map(|c| c.w.clone()).collect()
        };
        let mut all = vec![self.first.w.clone()];
        all.extend(blocks(&self.before));
        all.push(self.up.w.clone());
        all.extend(blocks(&self.after));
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
