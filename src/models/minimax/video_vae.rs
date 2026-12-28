//! The video VAE's decoder (minimax_h3_video_vae): a ViT of 36 layers, 2048 wide, over runs of 7 latent frames in
//! 256-pixel tiles, 4 video frames a latent frame. The latent frames come in fives that each stand for 17 video frames,
//! the first of them for one; a run is a five and the first two of the next, whose 5 video frames are blended into the
//! same frames of the next run. So 5 k + 2 latent frames give 17 k + 5 video frames, and only a run's are ever held.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::models::linear::{ALL, Linear, Product};
use crate::ops::{self, AttnOpts, Fx, OutLayout, Precision, bits, fx, gemm_f32_strided};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

use super::vae::{IMG_STAT, inv_freq, split_tiles};
use super::{H3V, bk};

const EPS: f32 = 1e-5;
const TILE: usize = 256;
const RATIO: usize = 16;
/// Latent frames a run decodes, and those the next starts after.
const RUN: usize = 7;
const STEP: usize = 5;
/// Video frames a latent frame decodes to, of which a five's first keeps the last only (PAD dropped).
const PER: usize = 4;
const PAD: usize = 3;
/// Video frames two runs share.
const SHARED: usize = 5;
/// A tile's tokens in a run, and its rows: 4 registers and a zero row after them.
const GRID: usize = RUN * 256;
const ROWS: usize = GRID + 5;
/// Tiles decoded at once.
const BATCH: usize = 4;

const LIN: [&str; 4] = ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"];

/// A linear: an fp16 file's multiplied in fp16 (summed in F32), any other by the shared linear.
enum Lin {
    F16(Weight),
    Shared(Linear),
}

impl Lin {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Lin> {
        let name = format!("{pre}.weight");
        if ck.get(&name)?.dtype == FileDType::F16 {
            return Ok(Lin::F16(e.weights.add(res, ck, &name, Convert::None)?));
        }
        let who = "MiniMax-H3's video VAE";
        Ok(Lin::Shared(Linear::load(e, ck, pre, res, &ALL, Product::Native, who)?))
    }

    fn dims(&self) -> [usize; 2] {
        match self {
            Lin::F16(w) => [w.shape.0[0], w.shape.0[1]],
            Lin::Shared(l) => l.dims(),
        }
    }

    fn weights(&self) -> Vec<Weight> {
        match self {
            Lin::F16(w) => vec![w.clone()],
            Lin::Shared(l) => l.weights(),
        }
    }

    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        match self {
            Lin::F16(w) => ops::matmul(e, &ops::cast(e, x, DType::F16)?, w, Precision::F32),
            Lin::Shared(l) => l.mm(e, x),
        }
    }
}

pub struct VideoVae {
    /// its file, which the frame encoder is read from
    pub path: std::path::PathBuf,
    res: Residence,
    dim: usize,
    ff: usize,
    layers: Vec<[Lin; 4]>,
    /// every layer's norms, scales and biases
    p: Tensor,
    post: (Tensor, Tensor),
    embed: (Tensor, Tensor),
    registers: Tensor,
    norm: (Tensor, Tensor),
    out: (Tensor, Tensor),
    lat_stat: Tensor,
    img_stat: Tensor,
    invf: Tensor,
}

/// A layer's small tensors in `p`: (tag, values, suffix).
fn small(d: usize, ff: usize) -> [(&'static str, usize, &'static str); 8] {
    [
        ("n1", d, "norm1.weight"),
        ("n2", d, "norm2.weight"),
        ("s1", d, "scale1"),
        ("s2", d, "scale2"),
        ("bqkv", 3 * d, "attn.to_qkv.bias"),
        ("bout", d, "attn.to_out.bias"),
        ("bw1", 2 * ff, "ff.w1.bias"),
        ("bw2", d, "ff.w2.bias"),
    ]
}

fn read(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Ok(v)
}

fn cells(e: &Engine, v: &[usize], at_least: usize) -> Result<Tensor> {
    let mut b: Vec<u8> = v.iter().flat_map(|x| (*x as u32).to_le_bytes()).collect();
    b.resize(at_least.max(v.len()) * 4, 0);
    Tensor::from_bytes(&e.dev, DType::I32, [b.len() / 4], &b)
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

/// The tiles of a frame, as the kernels take them.
struct Tiles {
    /// tiles across, and in all
    nx: usize,
    n: usize,
    /// their starts in latent cells
    ys: Tensor,
    xs: Tensor,
    /// the blend's plan, in pixels
    plan: Tensor,
}

impl VideoVae {
    pub fn load(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<VideoVae> {
        let ck = Checkpoint::open(path)?;
        let pre = |b: usize| format!("decoder.transformer_blocks.{b}");
        let count = (0..)
            .take_while(|b| ck.tensors.contains_key(&format!("{}.scale1", pre(*b))))
            .count();
        ensure!(count > 0, "the video VAE has no decoder layers");
        let d = ck.get("decoder.x_embedder.bias")?.shape.iter().product::<usize>();
        let ff = ck
            .get(&format!("{}.ff.w1.bias", pre(0)))?
            .shape
            .iter()
            .product::<usize>()
            / 2;
        ensure!(
            d % 256 == 0 && d > 0,
            "the video VAE's decoder is {d} wide, not a multiple of 256"
        );
        let mut layers = Vec::with_capacity(count);
        let mut p = Vec::new();
        for b in 0..count {
            let mut ls = Vec::with_capacity(4);
            for (l, want) in LIN.iter().zip([[3 * d, d], [d, d], [2 * ff, d], [d, ff]]) {
                let name = format!("{}.{l}", pre(b));
                let lin = Lin::load(e, &ck, &name, res)?;
                ensure!(
                    lin.dims() == want,
                    "{name}: a {:?} weight, expected {want:?}",
                    lin.dims()
                );
                ls.push(lin);
            }
            layers.push(
                ls.try_into()
                    .map_err(|_| crate::error::Error::Shape("four linears".into()))?,
            );
            for (_, n, suffix) in small(d, ff) {
                p.extend(read(&ck, &format!("{}.{suffix}", pre(b)), n)?);
            }
        }
        let up = |name: &str, n: usize| Tensor::from_f32(&e.dev, [n], &read(&ck, name, n)?);
        let pair = |name: &str, i: usize, o: usize| -> Result<(Tensor, Tensor)> {
            Ok((up(&format!("{name}.weight"), i * o)?, up(&format!("{name}.bias"), o)?))
        };
        let mut stat = read(&ck, "latents_mean", 24)?;
        stat.extend(read(&ck, "latents_std", 24)?);
        Ok(VideoVae {
            path: ck.path.clone(),
            res: Residence::new(res),
            dim: d,
            ff,
            layers,
            p: Tensor::from_f32(&e.dev, [p.len()], &p)?,
            post: pair("post_quant_conv", 24, 24)?,
            embed: pair("decoder.x_embedder", 24, d)?,
            registers: up("decoder.register_tokens", 4 * d)?,
            norm: pair("decoder.norm_out", 1, d)?,
            out: pair("decoder.proj_out", d, 3 * PER * RATIO * RATIO)?,
            lat_stat: Tensor::from_f32(&e.dev, [48], &stat)?,
            img_stat: Tensor::from_f32(&e.dev, [6], &IMG_STAT)?,
            invf: Tensor::from_f32(&e.dev, [8], &inv_freq())?,
        })
    }

    /// Decodes a [24, 5 k + 2, h, w] latent: `each` is given every frame in order, its bytes RGB interleaved, 16 h x
    /// 16 w. An error from it ends the decode.
    pub fn decode(&self, e: &Engine, lat: &Tensor, each: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        let [ch, frames, lh, lw] = lat.shape.dims4("video latent")?;
        ensure!(
            ch == 24 && frames % STEP == RUN - STEP && lh >= TILE / RATIO && lw >= TILE / RATIO,
            "a video latent of {:?}; it takes [24, 5 k + 2, h, w] of at least 256 x 256 pixels",
            lat.shape
        );
        let (h, w) = (lh * RATIO, lw * RATIO);
        let ((ys, yo), (xs, xo)) = (split_tiles(h), split_tiles(w));
        let mut plan = vec![ys.len(), xs.len()];
        for v in [&ys, &xs, &yo, &xo] {
            plan.extend(v);
        }
        let grid = |v: &[usize]| cells(e, &v.iter().map(|x| x / RATIO).collect::<Vec<_>>(), 0);
        let tiles = Tiles {
            nx: xs.len(),
            n: ys.len() * xs.len(),
            ys: grid(&ys)?,
            xs: grid(&xs)?,
            plan: cells(e, &plan, 64)?,
        };
        let px = h * w;
        let plane = || Tensor::alloc(&e.dev, DType::F32, [3 * px]);
        let (dt, now) = (
            Tensor::alloc(&e.dev, DType::F32, [tiles.n * 3 * TILE * TILE])?,
            plane()?,
        );
        let rgb = Tensor::alloc(&e.dev, DType::I8, [3 * px])?;
        // the frames the run before made of this run's first
        let mut before: Vec<Tensor> = Vec::new();
        // (two latent frames alone: a run whose rest repeats the last, of which only their frames are kept)
        let runs = ((frames - (RUN - STEP)) / STEP).max(1);
        let total = (frames - (RUN - STEP)) / STEP * 17 + SHARED;
        let mut done = 0;
        for run in 0..runs {
            let out = self.run(e, lat, &tiles, run * STEP)?;
            // a blended frame of the run (0 ..= 27)
            let frame = |f: usize, o: &Tensor| -> Result<()> {
                let (op, dp, nt, fu, n) = (out.ptr(), dt.ptr(), ROWS as u32, f as u32, dt.numel() as u64);
                go(
                    e,
                    "v_unpatch",
                    dt.numel(),
                    &mut [arg(&op), arg(&dp), arg(&nt), arg(&fu), arg(&n)],
                )?;
                fx(
                    e,
                    Fx::Vblend,
                    [Some(&dt), Some(o), Some(o), Some(&tiles.plan), None, None],
                    (3 * h) as u32,
                    &[w as u32, h as u32],
                )
            };
            let mut emit = |a: &Tensor, b: Option<(&Tensor, f32)>| -> Result<()> {
                if done == total {
                    return Ok(());
                }
                done += 1;
                let (ap, bp, sp, op) = (a.ptr(), b.map_or(0, |b| b.0.ptr()), self.img_stat.ptr(), rgb.ptr());
                let (wa, pxu, n) = (b.map_or(1.0, |b| b.1), px as u64, 3 * px as u64);
                go(
                    e,
                    "v_frame",
                    3 * px,
                    &mut [arg(&ap), arg(&bp), arg(&sp), arg(&op), arg(&wa), arg(&pxu), arg(&n)],
                )?;
                each(&rgb.to_bytes()?)
            };
            for k in 0..STEP * PER - PAD {
                frame(PAD + k, &now)?;
                emit(&now, before.get(k).map(|b| (b, k as f32 / SHARED as f32)))?;
            }
            before.clear();
            for k in 0..SHARED {
                let o = plane()?;
                frame(STEP * PER + PAD + k, &o)?;
                if run + 1 == runs {
                    emit(&o, None)?;
                } else {
                    before.push(o);
                }
            }
        }
        Ok(())
    }

    /// Every tile's rows for the run of latent frames from `f0`: [tiles, ROWS, 3 x 4 x 16 x 16], F16.
    fn run(&self, e: &Engine, lat: &Tensor, tiles: &Tiles, f0: usize) -> Result<Tensor> {
        let cols = 3 * PER * RATIO * RATIO;
        let all = Tensor::alloc(&e.dev, DType::F16, [tiles.n, ROWS * cols])?;
        for first in (0..tiles.n).step_by(BATCH) {
            let n = BATCH.min(tiles.n - first);
            let r = self.tiles(e, lat, tiles, f0, first, n)?;
            ops::cast_into(e, &r, &all.slice0(first, n)?)?;
        }
        Ok(all)
    }

    /// Tiles `first .. first + nt` through the decoder: [nt x ROWS, 3072], F32.
    fn tiles(&self, e: &Engine, lat: &Tensor, tiles: &Tiles, f0: usize, first: usize, nt: usize) -> Result<Tensor> {
        let (d, ff, dev) = (self.dim, self.ff, &e.dev);
        let heads = d / 64;
        let [_, frames, lh, lw] = lat.shape.dims4("video latent")?;
        let (g, r) = (nt * GRID, nt * ROWS);
        let alloc = |n: usize, k: usize| Tensor::alloc(dev, DType::F32, [n, k]);
        // x . w^T + b
        let project = |x: &Tensor, n: usize, k: usize, o: usize, (w, b): &(Tensor, Tensor)| -> Result<Tensor> {
            let c = alloc(n, o)?;
            gemm_f32_strided(
                e,
                true,
                false,
                o,
                n,
                k,
                (w, k, 0, 0),
                (x, k, 0, 0),
                (&c, o, 0, 0),
                1,
                false,
            )?;
            bk::bias(e, &c, b, &c, o as u32, 0, n as u32)?;
            Ok(c)
        };
        let hs = alloc(r, d)?;
        {
            let z = alloc(g, 24)?;
            let ptrs = [lat.ptr(), self.lat_stat.ptr(), tiles.ys.ptr(), tiles.xs.ptr(), z.ptr()];
            let us = [lw, lh, frames, tiles.nx, first, f0, RUN].map(|v| v as u32);
            let n = g as u64;
            let mut args: Vec<_> = ptrs.iter().map(arg).chain(us.iter().map(arg)).collect();
            args.push(arg(&n));
            go(e, "v_gather", g, &mut args)?;
            let z = project(&z, g, 24, 24, &self.post)?;
            let z = project(&z, g, 24, d, &self.embed)?;
            let (zp, rp, hp, du, gu, n) = (z.ptr(), self.registers.ptr(), hs.ptr(), d as u32, GRID as u32, r as u64);
            go(
                e,
                "v_pack",
                r,
                &mut [arg(&zp), arg(&rp), arg(&hp), arg(&du), arg(&gu), arg(&n)],
            )?;
        }
        let act = alloc(r, ff.max(d))?;
        let (a_d, a_ff) = (act.prefix([r, d])?, act.prefix([r, ff])?);
        let head = || Tensor::alloc(dev, DType::F32, [nt * heads, ROWS, 64]);
        let (qh, kh, vh) = (head()?, head()?, head()?);
        let layout = OutLayout {
            row_stride: d,
            col_offset: 0,
            heads_per_group: heads,
            group_stride: ROWS * d,
        };
        let attn = AttnOpts {
            scale: 0.125,
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        let p = &self.p;
        let (eb, du, ru) = (bits(EPS), d as u32, r as u32);
        let size: usize = small(d, ff).iter().map(|s| s.1).sum();
        let _pass = self.res.stream(&e.weights, self.weights())?;
        for (b, l) in self.layers.iter().enumerate() {
            let lo = |tag: &str| {
                let before = small(d, ff).into_iter().take_while(|s| s.0 != tag).map(|s| s.1);
                (b * size + before.sum::<usize>()) as u32
            };
            fx(
                e,
                Fx::Vnorm,
                [Some(&hs), Some(p), Some(&a_d), None, None, None],
                ru,
                &[du, eb, lo("n1")],
            )?;
            let c = l[0].mm(e, &a_d)?;
            fx(
                e,
                Fx::Vqkv,
                [Some(&c), Some(p), Some(&self.invf), Some(&qh), Some(&kh), Some(&vh)],
                ru,
                &[eb, lo("bqkv"), ROWS as u32, heads as u32, RUN as u32],
            )?;
            ops::attention_into(e, &qh, &kh, &vh, &a_d, layout, attn)?;
            let c = l[1].mm(e, &a_d)?;
            fx(
                e,
                Fx::Bresn,
                [Some(&hs), Some(&c), Some(p), Some(&a_d), None, None],
                ru,
                &[du, eb, lo("bout"), lo("s1"), lo("n2"), 1],
            )?;
            let c = l[2].mm(e, &a_d)?;
            fx(
                e,
                Fx::Bsw,
                [Some(&c), Some(p), Some(&act), None, None, None],
                ru,
                &[ff as u32, lo("bw1")],
            )?;
            drop(c);
            let c = l[3].mm(e, &a_ff)?;
            fx(
                e,
                Fx::Bresn,
                [Some(&hs), Some(&c), Some(p), Some(&a_d), None, None],
                ru,
                &[du, eb, lo("bw2"), lo("s2"), 0, 0],
            )?;
            if _pass.is_some() {
                for w in l.iter().flat_map(Lin::weights) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        bk::layernorm(e, &hs, &self.norm.0, &self.norm.1, &a_d, du, EPS, ru)?;
        project(&a_d, r, d, 3 * PER * RATIO * RATIO, &self.out)
    }

    fn weights(&self) -> Vec<Weight> {
        self.layers.iter().flatten().flat_map(Lin::weights).collect()
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        for w in self.weights() {
            e.weights.free(w)?;
        }
        Ok(())
    }
}
