//! LTX-2.5's video decoder: a latent to frames. Its rows are the cells of a grid (frame, line, column), 32 x 32 pixels
//! of 8 frames at first and 4 x 4 pixels of one frame at the end. Four stages of blocks make the grid finer; the fifth
//! starts from noise and makes the picture in one step, given the fourth's rows.
//!
//! A row attends to a window of the grid, 11 frames long at most, so a block needs only a few frames of queries, keys
//! and values at a time: it goes through the video `SLAB` frames after another, in place, with a ring of the frames the
//! windows reach. That is the whole video's result, with no tiles and no seams, in the memory of a few frames beside
//! the rows themselves (`Stage::run`). Where the last stage's rows do not fit on the GPU either, they lie in the host's
//! memory and pass over it in a ring of their own; where they do not fit there, the stage runs on stretches of the
//! video, with as many frames more on either side as its windows can carry a difference over (`Plan`).

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops::{self, Precision, fx::Fx, fx::fx};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Pinned, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

pub(crate) static LTX_VAE: KernelSource = KernelSource {
    name: "ltx_vae",
    src: include_str!("../../../kernels/ltx_vae.cu"),
    no_fma: false,
};

const EPS: f32 = 1e-6;
/// A head's values.
const HEAD: usize = 64;
/// Frames a block attends for at once, and where memory is short.
const SLAB: usize = 8;
const SLAB_SMALL: usize = 4;
/// What a product's output may take at once.
const CHUNK: usize = 256 << 20;
/// What the last stage leaves free on the GPU past its rows and rings: its products, and some room.
const MARGIN: u64 = 1 << 30;
/// How often the latent's last frame is repeated before the first stage (the windows at the end then see what they saw
/// in training).
const TAIL: usize = 2;
/// Frames, and pixels a side, of a latent cell.
const FRAMES: usize = 8;
const PIXELS: usize = 32;
/// Values of a cell of 4 x 4 pixels.
const CELL: usize = 48;
/// The time the only step starts from, as the model takes it.
const TIME: f64 = 1000.0;

/// A stage's window, and how its rows are spread after it: over frames, lines and columns.
const WINDOWS: [[usize; 3]; 5] = [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]];
const SPREAD: [[usize; 3]; 4] = [[1, 2, 2], [2, 1, 1], [2, 2, 2], [2, 2, 2]];

/// vd_norm's arguments (kernels/ltx_vae.cu `NormArgs`).
#[repr(C)]
struct NormArgs {
    x: u64,
    y: u64,
    yb: u64,
    mul: u64,
    add: u64,
    o: u64,
    n: i64,
    d: i32,
    fresh: i32,
    f32: i32,
    fine: i32,
    w0: i32,
    eps: f32,
}

/// The kernels' `Grid`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GridArgs {
    q: u64,
    k: u64,
    v: u64,
    t: i32,
    h: i32,
    w: i32,
    heads: i32,
    ring: i32,
    window: [i32; 3],
    /// the first frame's place in the video
    from: i32,
}

/// What is added to rows: a product's rows and a bias.
#[derive(Clone, Copy)]
struct Add<'a> {
    y: &'a Tensor,
    bias: Option<&'a Tensor>,
    /// y is of a grid half as fine each way, of rows `w0` columns to a line
    fine: Option<usize>,
}

/// The norm before a product: a weight, and an offset (the last stage's, from the time).
struct Norm {
    mul: Tensor,
    add: Option<Tensor>,
}

/// Adds to rows x (F16 [n, d]; `fresh`: they are what is added) and answers them normalized, for the next product.
fn norm(e: &Engine, x: &Tensor, add: Option<Add>, fresh: bool, to: Option<(&Norm, DType)>) -> Result<Option<Tensor>> {
    let [n, d] = x.shape.dims2("the VAE's rows")?;
    let o = to.map(|(_, dt)| Tensor::alloc(&e.dev, dt, [n, d])).transpose()?;
    let ptr = |t: Option<&Tensor>| t.map_or(0, |t| t.ptr());
    let a = NormArgs {
        x: x.ptr(),
        y: ptr(add.map(|a| a.y)),
        yb: ptr(add.and_then(|a| a.bias)),
        mul: ptr(to.map(|t| &t.0.mul)),
        add: ptr(to.and_then(|t| t.0.add.as_ref())),
        o: ptr(o.as_ref()),
        n: n as i64,
        d: d as i32,
        fresh: fresh as i32,
        f32: to.is_some_and(|t| t.1 == DType::F32) as i32,
        fine: add.is_some_and(|a| a.fine.is_some()) as i32,
        w0: add.and_then(|a| a.fine).unwrap_or(0) as i32,
        eps: EPS,
    };
    let f = e.dev.function(&LTX_VAE, "vd_norm")?;
    launch(&e.dev, &f, (n.div_ceil(8) as u32, 1, 1), 256, 0, &mut [arg(&a)])?;
    Ok(o)
}

/// Threads enough for `n` values, over and over when a launch cannot hold them.
fn each_value(e: &Engine, name: &str, n: usize, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    let blocks = n.div_ceil(256).min(1 << 20) as u32;
    launch(&e.dev, &e.dev.function(&LTX_VAE, name)?, (blocks, 1, 1), 256, 0, args)
}

/// FP16 rows as a product takes them.
fn to_bf16(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let o = Tensor::alloc(&e.dev, DType::BF16, x.shape.clone())?;
    let (xp, op, n) = (x.ptr(), o.ptr(), x.numel() as i64);
    each_value(e, "vd_bf16", x.numel(), &mut [arg(&xp), arg(&op), arg(&n)])?;
    Ok(o)
}

/// A product with a bias.
struct Lin {
    w: Weight,
    bias: Tensor,
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Lin,
    proj: Lin,
    q_norm: Tensor,
    k_norm: Tensor,
    gate: Weight,
    up: Weight,
    down: Weight,
    /// the last stage's: the stage before's rows spread and projected in one product, for each of the two frames a row
    /// spreads over: [4 x d, that stage's d] and its bias
    given: Option<[(Tensor, Tensor); 2]>,
}

impl Block {
    fn weights(&self) -> [&Weight; 5] {
        [&self.qkv.w, &self.proj.w, &self.gate, &self.up, &self.down]
    }
}

struct Stage {
    d: usize,
    window: [usize; 3],
    blocks: Vec<Block>,
}

/// A grid's frames, lines and columns.
type Dims = [usize; 3];

/// A grid's rows, F16, a frame at a time: on the GPU, or in the host's memory with a ring of frames on the GPU.
struct Rows {
    gpu: Tensor,
    /// rows of a frame, and frames on the GPU
    frame: usize,
    ring: usize,
    host: Option<Pinned<u16>>,
}

impl Rows {
    fn new(e: &Engine, [t, h, w]: Dims, d: usize, ring: Option<usize>) -> Result<Rows> {
        let frame = h * w;
        let on = ring.unwrap_or(t).min(t);
        Ok(Rows {
            gpu: Tensor::alloc(&e.dev, DType::F16, [on * frame, d])?,
            frame,
            ring: on,
            host: (on < t).then(|| {
                let n = t * frame * d;
                Pinned::zeros_as(n, 2 * n as u64 <= e.weights.host_free())
            }),
        })
    }

    /// Where frame f's rows are on the GPU (once brought there).
    fn at(&self, f: usize) -> Result<Tensor> {
        self.gpu.slice0(f % self.ring * self.frame, self.frame)
    }

    fn bring(&self, f: usize) -> Result<()> {
        match &self.host {
            Some(h) => {
                let t = self.at(f)?;
                h.give(f * t.numel(), &t)
            }
            None => Ok(()),
        }
    }

    fn put(&mut self, f: usize) -> Result<()> {
        let t = self.at(f)?;
        match &mut self.host {
            Some(h) => h.take(f * t.numel(), &t),
            None => Ok(()),
        }
    }
}

impl Drop for Rows {
    fn drop(&mut self) {
        // (the host's memory goes only when no copy of it is under way)
        if self.host.is_some() {
            let _ = self.gpu.device().synchronize();
        }
    }
}

/// How the last stage runs: the result is the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct Plan {
    /// frames a block attends for at once
    pub slab: usize,
    /// its rows lie in the host's memory
    pub host: bool,
    /// the frames it runs on at once
    pub frames: usize,
}

/// The stretches a video of `t` frames is made in, of `at_most` frames with the `halo` on either side: (the frames
/// run, the frames kept).
fn stretches(t: usize, at_most: usize, halo: usize) -> Vec<[usize; 4]> {
    if at_most >= t {
        return vec![[0, t, 0, t]];
    }
    let mut all = Vec::new();
    let mut a = 0;
    while a < t {
        let from = a.saturating_sub(halo);
        let to = (from + at_most.max(2 * halo + 1)).min(t);
        let b = if to == t { t } else { to - halo };
        all.push([from, to, a, b]);
        a = b;
    }
    all
}

/// Where the window of place i of n starts (the kernels' `window`).
fn window(i: usize, n: usize, k: usize) -> usize {
    i.saturating_sub(k / 2).min(n - k)
}

impl Stage {
    /// How many frames away its blocks can carry a difference.
    fn halo(&self) -> usize {
        self.blocks.len() * (self.window[0] / 2)
    }

    /// The stage's blocks on x, in place: frames `from ..` of the video, `slab` at once. `given`: the stage before's
    /// rows of the whole video, BF16.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        e: &Engine,
        x: &mut Rows,
        [t, h, w]: Dims,
        (from, slab): (usize, usize),
        given: Option<&Tensor>,
        drop: bool,
    ) -> Result<()> {
        let (d, frame) = (self.d, h * w);
        let heads = d / HEAD;
        let ks: Vec<usize> = self.window.iter().zip([t, h, w]).map(|(k, n)| *k.min(&n)).collect();
        let slab = slab.min(t);
        let ring = (slab + ks[0]).min(t);
        let part = || Tensor::alloc(&e.dev, DType::F16, [heads, ring, frame * HEAD]);
        let (q, k, v) = (part()?, part()?, part()?);
        let grid = GridArgs {
            q: q.ptr(),
            k: k.ptr(),
            v: v.ptr(),
            t: t as i32,
            h: h as i32,
            w: w as i32,
            heads: heads as i32,
            ring: ring as i32,
            window: [ks[0] as i32, ks[1] as i32, ks[2] as i32],
            from: from as i32,
        };
        let freq = Tensor::from_f32(&e.dev, [HEAD / 2], &frequencies())?;
        // rows a product takes at once: a whole number of pairs of lines
        let rows = |per: usize| (CHUNK / (per * 4) / (2 * w)).clamp(1, h.div_ceil(2)) * 2 * w;
        let out = Tensor::alloc(&e.dev, DType::BF16, [slab * frame, d])?;
        for b in &self.blocks {
            let mut have = 0;
            for a in (0..t).step_by(slab) {
                let end = (a + slab).min(t);
                let need = window(end - 1, t, ks[0]) + ks[0];
                for f in have..need {
                    x.bring(f)?;
                    let (xf, place) = (x.at(f)?, from + f + 1);
                    for r in spans(frame, rows(3 * d)) {
                        let y = match (&b.given, given) {
                            (Some(m), Some(g)) => {
                                let (m, bias) = &m[place & 1];
                                let g = g.slice0(place / 2 * (frame / 4) + r.0 / 4, r.1 / 4)?;
                                Some((ops::matmul(e, &g, m, Precision::F32)?, bias))
                            }
                            _ => None,
                        };
                        let add = y.as_ref().map(|(y, bias)| Add {
                            y,
                            bias: Some(bias),
                            fine: Some(w),
                        });
                        let n = norm(e, &xf.slice0(r.0, r.1)?, add, false, Some((&b.norm1, DType::BF16)))?;
                        let c = ops::matmul(e, &n.unwrap(), &b.qkv.w, Precision::F32)?;
                        self.qkv(e, b, &c, &freq, &grid, f * frame + r.0, r.1)?;
                    }
                }
                have = have.max(need);
                let (first, frames) = (a as i32, (end - a) as i32);
                let op = out.ptr();
                launch(
                    &e.dev,
                    &e.dev.function(&LTX_VAE, "vd_attn")?,
                    (
                        w.div_ceil(8) as u32,
                        h.div_ceil(4) as u32,
                        ((end - a).div_ceil(4) * heads) as u32,
                    ),
                    256,
                    0,
                    &mut [arg(&grid), arg(&op), arg(&first), arg(&frames)],
                )?;
                for f in a..end {
                    let (xf, of) = (x.at(f)?, out.slice0((f - a) * frame, frame)?);
                    for r in spans(frame, rows(8 * d)) {
                        self.after(e, b, &xf.slice0(r.0, r.1)?, &of.slice0(r.0, r.1)?)?;
                    }
                    x.put(f)?;
                }
            }
            if drop {
                for w in b.weights() {
                    e.weights.drop_gpu(w)?;
                }
            }
        }
        Ok(())
    }

    /// Rows x after their attention o: projected and added, then the MLP.
    fn after(&self, e: &Engine, b: &Block, x: &Tensor, o: &Tensor) -> Result<()> {
        let y = ops::matmul(e, o, &b.proj.w, Precision::F32)?;
        let add = Add {
            y: &y,
            bias: Some(&b.proj.bias),
            fine: None,
        };
        let n = norm(e, x, Some(add), false, Some((&b.norm2, DType::BF16)))?.unwrap();
        core::mem::drop(y);
        let add = Add {
            y: &self.feed(e, b, &n)?,
            bias: None,
            fine: None,
        };
        norm(e, x, Some(add), false, None).map(|_| ())
    }

    fn feed(&self, e: &Engine, b: &Block, n: &Tensor) -> Result<Tensor> {
        let g = ops::matmul(e, n, &b.gate, Precision::F32)?;
        let u = ops::matmul(e, n, &b.up, Precision::F32)?;
        let o = Tensor::alloc(&e.dev, DType::BF16, g.shape.clone())?;
        let (gp, up, op, n) = (g.ptr(), u.ptr(), o.ptr(), g.numel() as i64);
        each_value(e, "vd_gate", g.numel(), &mut [arg(&gp), arg(&up), arg(&op), arg(&n)])?;
        ops::matmul(e, &o, &b.down, Precision::F32)
    }

    #[allow(clippy::too_many_arguments)]
    fn qkv(&self, e: &Engine, b: &Block, c: &Tensor, freq: &Tensor, g: &GridArgs, r0: usize, n: usize) -> Result<()> {
        let (cp, bp, qp, kp, fp) = (c.ptr(), b.qkv.bias.ptr(), b.q_norm.ptr(), b.k_norm.ptr(), freq.ptr());
        let (r0, ni) = (r0 as i64, n as i64);
        // (attention's scale, for powers of two)
        let scale = std::f32::consts::LOG2_E / (HEAD as f32).sqrt();
        launch(
            &e.dev,
            &e.dev.function(&LTX_VAE, "vd_qkv")?,
            ((n * g.heads as usize).div_ceil(8) as u32, 1, 1),
            256,
            0,
            &mut [
                arg(&cp),
                arg(&bp),
                arg(&qp),
                arg(&kp),
                arg(&fp),
                arg(g),
                arg(&r0),
                arg(&ni),
                arg(&scale),
                arg(&EPS),
            ],
        )
    }
}

/// A frame's noise, always the same: [cells, 48].
fn noise_frame(e: &Engine, cells: usize, f: usize) -> Result<Tensor> {
    let n = Tensor::alloc(&e.dev, DType::F32, [cells, CELL])?;
    let blocks = n.numel().div_ceil(512) as u32;
    let arrays = [Some(&n), None, None, None, None, None];
    fx(e, Fx::Noise, arrays, blocks, &[n.numel() as u32, f as u32])?;
    Ok(n)
}

/// `n` cut into runs of at most `at_most`: (start, length).
fn spans(n: usize, at_most: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).step_by(at_most).map(move |a| (a, at_most.min(n - a)))
}

/// RoPE's frequency of each pair of a head's values: 8 for the frame, 12 for the line, 12 for the column.
fn frequencies() -> [f32; HEAD / 2] {
    std::array::from_fn(|i| {
        let (at, of) = if i < 8 { (i, 8) } else { ((i - 8) % 12, 12) };
        10000f64.powf(-(at as f64) / of as f64) as f32
    })
}

/// A linear multiplied in F32: its weight and bias.
struct Plain {
    w: Tensor,
    bias: Tensor,
}

pub struct VideoDecoder {
    /// its file, which has the encoder too (`FrameEncoder`)
    pub path: std::path::PathBuf,
    res: Residence,
    /// what a latent's channels are normalized by
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    conv_in: Plain,
    stages: Vec<Stage>,
    /// after each of the first three stages
    spread: Vec<Lin>,
    noise_in: Plain,
    norm_out: Norm,
    conv_out: Plain,
}

struct Loader<'a> {
    e: &'a Engine,
    ck: &'a Checkpoint,
    res: Residency,
}

impl Loader<'_> {
    fn host(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.ck.read_f32(name)?;
        ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
        Ok(v)
    }

    fn vector(&self, name: &str, n: usize) -> Result<Tensor> {
        Tensor::from_f32(&self.e.dev, [n], &self.host(name, n)?)
    }

    fn weight(&self, name: &str, n: usize, k: usize) -> Result<Weight> {
        let shape = &self.ck.get(name)?.shape;
        ensure!(*shape == [n, k], "{name}: {shape:?}, expected [{n}, {k}]");
        self.e.weights.add(self.res, self.ck, name, Convert::None)
    }

    fn lin(&self, name: &str, n: usize, k: usize) -> Result<Lin> {
        Ok(Lin {
            w: self.weight(&format!("{name}.weight"), n, k)?,
            bias: self.vector(&format!("{name}.bias"), n)?,
        })
    }

    fn plain(&self, name: &str, n: usize, k: usize) -> Result<Plain> {
        Ok(Plain {
            w: self.vector(&format!("{name}.weight"), n * k)?.reshape([n, k])?,
            bias: self.vector(&format!("{name}.bias"), n)?,
        })
    }

    /// A block; `time`: what the time gives the last stage's (seven rows of d), whose blocks have a table of their own.
    fn block(&self, name: &str, d: usize, time: Option<&[f32]>) -> Result<Block> {
        let table = time
            .map(|_| self.host(&format!("{name}.scale_shift_table"), 7 * d))
            .transpose()?;
        // (row `scale` of the seven scales the norm's rows, `scale + 1` offsets them; the gates are in the weights)
        let norm = |n: &str, scale: usize| -> Result<Norm> {
            let mut mul = self.host(&format!("{name}.{n}.weight"), d)?;
            let mut add = None;
            if let (Some(t), Some(tab)) = (time, &table) {
                let row = |r: usize| (0..d).map(move |i| t[r * d + i] + tab[r * d + i]);
                for (m, s) in mul.iter_mut().zip(row(scale)) {
                    *m *= 1.0 + s;
                }
                add = Some(Tensor::from_f32(&self.e.dev, [d], &row(scale + 1).collect::<Vec<_>>())?);
            }
            Ok(Norm {
                mul: Tensor::from_f32(&self.e.dev, [d], &mul)?,
                add,
            })
        };
        let at = |n: &str| format!("{name}.{n}");
        Ok(Block {
            norm1: norm("norm1", 0)?,
            norm2: norm("norm2", 3)?,
            qkv: self.lin(&at("attn.qkv"), 3 * d, d)?,
            proj: self.lin(&at("attn.proj"), d, d)?,
            q_norm: self.vector(&at("attn.q_norm.weight"), HEAD)?,
            k_norm: self.vector(&at("attn.k_norm.weight"), HEAD)?,
            gate: self.weight(&at("mlp.w_gate.weight"), 4 * d, d)?,
            up: self.weight(&at("mlp.w_up.weight"), 4 * d, d)?,
            down: self.weight(&at("mlp.w_down.weight"), d, 4 * d)?,
            given: None,
        })
    }

    /// What the time gives the last stage: seven rows of d.
    fn time(&self, d: usize) -> Result<Vec<f32>> {
        const HALF: usize = 128;
        let wide = self.ck.get("decoder.t_embedder.mlp.0.bias")?.shape.iter().product();
        let of = |i: usize| TIME * (-(10000f64.ln()) * i as f64 / HALF as f64).exp();
        let mut x: Vec<f32> = (0..HALF).map(|i| of(i).cos() as f32).collect();
        x.extend((0..HALF).map(|i| of(i).sin() as f32));
        let silu = |v: &mut Vec<f32>| v.iter_mut().for_each(|x| *x /= 1.0 + crate::fma::expf32(-*x));
        for (name, n) in [
            ("t_embedder.mlp.0", wide),
            ("t_embedder.mlp.2", wide),
            ("shared_adaln.proj", 7 * d),
        ] {
            let k = x.len();
            let w = self.host(&format!("decoder.{name}.weight"), n * k)?;
            let b = self.host(&format!("decoder.{name}.bias"), n)?;
            let dot = |r: usize| w[r * k..][..k].iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + b[r];
            x = (0..n).map(dot).collect();
            if name != "shared_adaln.proj" {
                silu(&mut x);
            }
        }
        Ok(x)
    }

    /// `Block::given`: the spreading of the stage before (`up` [8 c, k], `up_bias`; a row's 8 places the last axis of
    /// its columns), then the block's projection [d, c], as one product.
    fn given(&self, name: &str, d: usize, up: &[f32], up_bias: &[f32], k: usize) -> Result<[(Tensor, Tensor); 2]> {
        let c = up_bias.len() / 8;
        let w = self.plain(&format!("{name}.context_proj"), d, c)?;
        let bias = w.bias.to_f32()?;
        // [place][input][c], and the bias as one input more
        let mut rows = vec![0f32; 8 * (k + 1) * c];
        for p in 0..8 {
            for j in 0..c {
                for i in 0..k {
                    rows[(p * (k + 1) + i) * c + j] = up[(j * 8 + p) * k + i];
                }
                rows[(p * (k + 1) + k) * c + j] = up_bias[j * 8 + p];
            }
        }
        let rows = Tensor::from_f32(&self.e.dev, [8 * (k + 1), c], &rows)?;
        let m = ops::matmul(self.e, &rows, &w.w, Precision::F32)?.to_f32()?;
        let half = |f: usize| -> Result<(Tensor, Tensor)> {
            let (mut t, mut b) = (vec![0f32; 4 * d * k], vec![0f32; 4 * d]);
            for p in 0..4 {
                let m = &m[(f * 4 + p) * (k + 1) * d..];
                for o in 0..d {
                    for i in 0..k {
                        t[(p * d + o) * k + i] = m[i * d + o];
                    }
                    b[p * d + o] = m[k * d + o] + bias[o];
                }
            }
            let t = Tensor::from_f32(&self.e.dev, [4 * d, k], &t)?;
            Ok((
                ops::cast(self.e, &t, DType::BF16)?,
                Tensor::from_f32(&self.e.dev, [4 * d], &b)?,
            ))
        };
        Ok([half(0)?, half(1)?])
    }
}

impl VideoDecoder {
    pub fn load(e: &Engine, ck: &Checkpoint, res: Residency) -> Result<VideoDecoder> {
        let l = Loader { e, ck, res };
        let ch = super::dit::CH;
        let mut stages = Vec::new();
        let mut spread = Vec::new();
        let last = WINDOWS.len() - 1;
        for (i, window) in WINDOWS.into_iter().enumerate() {
            let root = if i == last {
                "decoder.diff_blocks".to_string()
            } else {
                format!("decoder.det_stages.{i}")
            };
            let d = ck
                .get(&format!("{root}.0.norm1.weight"))?
                .shape
                .iter()
                .product::<usize>();
            ensure!(
                [256, 512, 1024, 2048].contains(&d),
                "{root}: rows of {d} values, a decoder of another version"
            );
            let count = (0..)
                .take_while(|b| ck.tensors.contains_key(&format!("{root}.{b}.norm1.weight")))
                .count();
            let time = (i == last).then(|| l.time(d)).transpose()?;
            let mut blocks = (0..count)
                .map(|b| l.block(&format!("{root}.{b}"), d, time.as_deref()))
                .collect::<Result<Vec<_>>>()?;
            if i < last {
                let up = format!("decoder.upsamples.{i}.proj");
                let n = ck.get(&format!("{up}.bias"))?.shape.iter().product::<usize>();
                if i + 1 < last {
                    spread.push(l.lin(&up, n, d)?);
                }
            } else {
                let up = format!("decoder.upsamples.{}.proj", i - 1);
                let k = stages.last().map_or(0, |s: &Stage| s.d);
                let bias = ck.read_f32(&format!("{up}.bias"))?;
                ensure!(bias.len() % 8 == 0, "{up}: {} columns", bias.len());
                let w = l.host(&format!("{up}.weight"), bias.len() * k)?;
                for (b, block) in blocks.iter_mut().enumerate() {
                    block.given = Some(l.given(&format!("{root}.{b}"), d, &w, &bias, k)?);
                }
            }
            stages.push(Stage { d, window, blocks });
        }
        let (first, d) = (stages[0].d, stages[last].d);
        Ok(VideoDecoder {
            path: ck.path.clone(),
            res: Residence::new(res),
            mean: l.host("per_channel_statistics.mean-of-means", ch)?,
            std: l.host("per_channel_statistics.std-of-means", ch)?,
            conv_in: l.plain("decoder.conv_in", first, ch)?,
            stages,
            spread,
            noise_in: l.plain("decoder.conv_in_x_t", d, CELL)?,
            norm_out: Norm {
                mul: l.vector("decoder.norm_out.weight", d)?,
                add: None,
            },
            conv_out: l.plain("decoder.conv_out", CELL, d)?,
        })
    }

    /// Decodes a latent [128, f, h, w]: `each` is given the 8 f - 7 frames in order, RGB bytes, 32 h x 32 w. An error
    /// from it ends the decode.
    pub fn decode(&self, e: &Engine, lat: &Tensor, each: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        self.decode_traced(e, lat, None, None, &mut |_, _| Ok(()), &mut |f| {
            let (o, _) = f(false)?;
            each(&o.to_bytes()?)
        })
    }

    /// `decode` from given noise ([frame][line][column][48], F32) as `plan` says (none: what fits), each stage's rows shown to `see`, and each frame
    /// made by `each` as bytes or (true) as F32.
    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    pub fn decode_traced(
        &self,
        e: &Engine,
        lat: &Tensor,
        noise: Option<&[f32]>,
        plan: Option<Plan>,
        see: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
        each: &mut dyn FnMut(&dyn Fn(bool) -> Result<(Tensor, usize)>) -> Result<()>,
    ) -> Result<()> {
        let [ch, frames, lh, lw] = lat.shape.dims4("video latent")?;
        ensure!(
            ch == self.mean.len() && lat.dt == DType::F32 && frames * lh * lw > 0,
            "a video latent of {:?}; it takes [{}, frames, h, w]",
            lat.shape,
            self.mean.len()
        );
        // a grid smaller than the first stage's window gets its edge cells repeated, and is cut back at the end
        let [_, wh, ww] = WINDOWS[0];
        let (h, w) = (lh.max(wh), lw.max(ww));
        let (top, left) = ((h - lh) / 2, (w - lw) / 2);
        let mut dims = [frames + TAIL, h, w];
        let z = lat.to_f32()?;
        let mut rows = Vec::with_capacity(dims.iter().product::<usize>() * ch);
        for f in 0..dims[0] {
            for y in 0..h {
                for x in 0..w {
                    let y = y.saturating_sub(top).min(lh - 1);
                    let x = x.saturating_sub(left).min(lw - 1);
                    let at = (f.min(frames - 1) * lh + y) * lw + x;
                    rows.extend((0..ch).map(|c| z[c * frames * lh * lw + at] * self.std[c] + self.mean[c]));
                }
            }
        }
        core::mem::drop(z);
        let last = self.stages.len() - 1;
        let pass = self.res.stream(&e.weights, self.weights_of(0..last))?;
        let streams = pass.is_some();
        let cells = |d: Dims| d.iter().product::<usize>();
        let rows = Tensor::from_f32(&e.dev, [cells(dims), ch], &rows)?;
        let mut x = Rows::new(e, dims, self.stages[0].d, None)?;
        self.start(e, &x.gpu, &rows, &self.conv_in)?;
        core::mem::drop(rows);
        see("conv_in", &x.gpu)?;
        for (i, s) in self.stages[..last].iter().enumerate() {
            s.run(e, &mut x, dims, (0, SLAB), None, streams)?;
            see(&format!("blocks{i}"), &x.gpu)?;
            if let Some(up) = self.spread.get(i) {
                (x, dims) = self.spread(e, &x.gpu, dims, up, SPREAD[i], self.stages[i + 1].d)?;
                if streams {
                    e.weights.drop_gpu(&up.w)?;
                }
                see(&format!("stage{i}"), &x.gpu)?;
            }
        }
        // the last stage: as many frames as the video has, or as its window is long
        let given = to_bf16(e, &x.gpu)?;
        core::mem::drop(x);
        core::mem::drop(pass);
        let shown = frames * FRAMES - (FRAMES - 1);
        let [st, sh, sw] = SPREAD[last - 1];
        let s = &self.stages[last];
        let [t, h, w] = [shown.max(s.window[0]).min(dims[0] * st - 1), dims[1] * sh, dims[2] * sw];
        let frame = h * w;
        let window = if streams { e.weights.window() } else { 0 };
        let plan = match plan {
            Some(p) => p,
            None => {
                let free = e.dev.available_memory()?.saturating_sub(window);
                let plan = |e: &Engine| self.plan([t, h, w], free, e.weights.host_free());
                if plan(e).host {
                    // (room for all the rows, of what copies of weights take there)
                    e.weights.make_host_room((t * frame * s.d * 2) as u64)?;
                }
                plan(e)
            }
        };
        if plan.host || plan.frames < t {
            crate::elog!("LTX-2.5's video decoder: {t} frames of {frame} rows: {plan:?}");
        }
        for [from, to, a, b] in stretches(t, plan.frames, s.halo()) {
            let ring = plan.host.then_some(plan.slab + s.window[0]);
            let mut x = Rows::new(e, [to - from, h, w], s.d, ring)?;
            for f in from..to {
                let n = match noise.and_then(|n| n.get(f * frame * CELL..(f + 1) * frame * CELL)) {
                    Some(n) => Tensor::from_f32(&e.dev, [frame, CELL], n)?,
                    None => noise_frame(e, frame, f)?,
                };
                self.start(e, &x.at(f - from)?, &n, &self.noise_in)?;
                x.put(f - from)?;
            }
            let _pass = self.res.stream(&e.weights, self.weights_of(last..last + 1))?;
            s.run(e, &mut x, [to - from, h, w], (from, plan.slab), Some(&given), streams)?;
            if x.host.is_none() && from == 0 && to == t {
                see("last", &x.gpu)?;
            }
            for f in a..b.min(shown) {
                x.bring(f - from)?;
                let to = Some((&self.norm_out, DType::F32));
                let n = norm(e, &x.at(f - from)?, None, false, to)?.unwrap();
                let y = ops::matmul(e, &n, &self.conv_out.w, Precision::F32)?;
                let make = |f32: bool| -> Result<(Tensor, usize)> {
                    let (oh, ow) = (lh * PIXELS, lw * PIXELS);
                    let n = oh * ow * 3;
                    let o = Tensor::alloc(&e.dev, if f32 { DType::F32 } else { DType::I8 }, [n])?;
                    let (yp, bp, op) = (y.ptr(), self.conv_out.bias.ptr(), o.ptr());
                    let (ob, of) = if f32 { (0, op) } else { (op, 0) };
                    let is = [w, top * PIXELS, left * PIXELS, oh, ow].map(|v| v as i32);
                    let mut args = vec![arg(&yp), arg(&bp), arg(&ob), arg(&of)];
                    args.extend(is.iter().map(arg));
                    each_value(e, "vd_pixels", n, &mut args)?;
                    Ok((o, n))
                };
                each(&make)?;
            }
        }
        Ok(())
    }

    /// How the last stage runs its grid in `free` bytes of the GPU's memory and `room` of the host's: what is quickest
    /// of what fits, or what holds the least.
    fn plan(&self, [t, h, w]: Dims, free: u64, room: u64) -> Plan {
        let s = &self.stages[self.stages.len() - 1];
        let frame = (h * w * s.d * 2) as u64;
        // the rings of queries, keys and values, and the attention's output
        let rings = |slab: usize| (3 * (slab + s.window[0]).min(t) + slab) as u64 * frame + MARGIN;
        let on_gpu = |slab: usize| (free.saturating_sub(rings(slab)) / frame) as usize;
        let slabs = [SLAB, SLAB_SMALL];
        let whole = |slab: usize, host: bool| Plan { slab, host, frames: t };
        if let Some(slab) = slabs.into_iter().find(|s| on_gpu(*s) >= t) {
            return whole(slab, false);
        }
        let slab = (slabs.into_iter())
            .find(|k| on_gpu(*k) >= k + s.window[0])
            .unwrap_or(SLAB_SMALL);
        let in_host = (room / frame) as usize;
        if in_host >= t {
            return whole(slab, true);
        }
        // a stretch as long as the roomier of the two holds
        let (here, there) = (on_gpu(SLAB_SMALL), in_host);
        let least = 2 * s.halo() + SLAB;
        if here >= there && here >= least {
            Plan {
                slab: SLAB_SMALL,
                host: false,
                frames: here,
            }
        } else {
            Plan {
                slab,
                host: true,
                frames: there.clamp(least.min(t), t),
            }
        }
    }

    /// x (F16 [n, d]) = rows . w^T + bias, in F32.
    fn start(&self, e: &Engine, x: &Tensor, rows: &Tensor, l: &Plain) -> Result<()> {
        let y = ops::matmul(e, rows, &l.w, Precision::F32)?;
        let add = Add {
            y: &y,
            bias: Some(&l.bias),
            fine: None,
        };
        norm(e, x, Some(add), true, None).map(|_| ())
    }

    /// Rows x of a grid spread over a finer one, `to` values a row; spread in time, the first frame is not doubled.
    fn spread(&self, e: &Engine, x: &Tensor, [t, h, w]: Dims, up: &Lin, by: Dims, to: usize) -> Result<(Rows, Dims)> {
        let p: usize = by.iter().product();
        ensure!(up.bias.numel() == to * p, "a spread to {} columns", up.bias.numel());
        let drop = by[0] - 1;
        let dims = [t * by[0] - drop, h * by[1], w * by[2]];
        let o = Rows::new(e, dims, to, None)?;
        for (r0, n) in spans(t * h * w, (CHUNK / (to * p * 4)).max(1)) {
            let y = ops::matmul(e, &to_bf16(e, &x.slice0(r0, n)?)?, &up.w, Precision::F32)?;
            let (yp, bp, op) = (y.ptr(), up.bias.ptr(), o.gpu.ptr());
            let is = [to, by[0], by[1], by[2], h, w, drop].map(|v| v as i32);
            let (r0, ni) = (r0 as i64, n as i64);
            let mut args = vec![arg(&yp), arg(&bp), arg(&op)];
            args.extend(is.iter().map(arg));
            args.extend([arg(&r0), arg(&ni)]);
            each_value(e, "vd_spread", y.numel(), &mut args)?;
        }
        Ok((o, dims))
    }

    /// The weights of some stages, in the order a decode uses them.
    fn weights_of(&self, stages: std::ops::Range<usize>) -> Vec<Weight> {
        let mut all = Vec::new();
        for i in stages {
            let blocks = self.stages[i].blocks.iter();
            all.extend(blocks.flat_map(|b| b.weights().map(Weight::clone)));
            all.extend(self.spread.get(i).map(|l| l.w.clone()));
        }
        all
    }

    fn weights(&self) -> Vec<Weight> {
        self.weights_of(0..self.stages.len())
    }

    /// Puts a parked decoder's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Takes a resident parked decoder's weights off the GPU (a no-op if they are not there).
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every frame of a video is kept once, in order, from a stretch that reaches the halo past it or the video's end.
    #[test]
    fn stretches_cover_a_video() {
        for (t, at_most, halo) in [
            (25, 25, 40),
            (121, 100, 40),
            (201, 120, 40),
            (500, 10, 40),
            (90, 81, 40),
            (7, 3, 1),
        ] {
            let mut next = 0;
            for [from, to, a, b] in stretches(t, at_most, halo) {
                assert_eq!(a, next, "{t} frames, {at_most} at most");
                assert!(b > a && from <= a && to >= b && to <= t);
                assert!(from == 0 || a - from >= halo);
                assert!(to == t || to - b >= halo);
                assert!(to - from <= at_most.max(2 * halo + 1));
                next = b;
            }
            assert_eq!(next, t);
        }
    }

    /// The window attention against its definition, on grids with and without partial blocks and windows as wide as
    /// the grid, for frames whose keys lie in a ring.
    #[test]
    fn a_row_attends_to_its_window() {
        let Some(e) = crate::testing::engine() else { return };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        // (the grid, its window, the ring's frames, the frames attended for)
        for ([t, h, w], [kt, kh, kw], ring, first, frames) in [
            ([12, 13, 21], [11, 11, 11], 12, 0, 12),
            ([14, 11, 11], [11, 11, 11], 13, 2, 3),
            ([5, 9, 18], [3, 7, 7], 4, 1, 2),
            ([6, 8, 8], [3, 5, 5], 6, 0, 6),
            ([3, 7, 7], [3, 7, 7], 3, 0, 3),
        ] {
            const HEADS: usize = 2;
            let cell = |hd: usize, f: usize, y: usize, x: usize| (((hd * t + f) * h + y) * w + x) * HEAD;
            let n = HEADS * t * h * w * HEAD;
            let mut make = || (0..n).map(|_| half::f16::from_f32(rand())).collect::<Vec<_>>();
            let (q, k, v) = (make(), make(), make());
            // only the frames the queries' windows reach are in the ring
            let reach = window(first, t, kt)..window(first + frames - 1, t, kt) + kt;
            assert!(reach.len() <= ring);
            let up = |a: &[half::f16]| -> Tensor {
                let mut b = vec![0u8; HEADS * ring * h * w * HEAD * 2];
                for hd in 0..HEADS {
                    for f in reach.clone() {
                        let to = (hd * ring + f % ring) * h * w * HEAD * 2;
                        let row = &a[cell(hd, f, 0, 0)..][..h * w * HEAD];
                        for (i, x) in row.iter().enumerate() {
                            b[to + 2 * i..][..2].copy_from_slice(&x.to_le_bytes());
                        }
                    }
                }
                Tensor::from_bytes(&e.dev, DType::F16, [b.len() / 2], &b).unwrap()
            };
            let (qg, kg, vg) = (up(&q), up(&k), up(&v));
            let g = GridArgs {
                q: qg.ptr(),
                k: kg.ptr(),
                v: vg.ptr(),
                t: t as i32,
                h: h as i32,
                w: w as i32,
                heads: HEADS as i32,
                ring: ring as i32,
                window: [kt as i32, kh as i32, kw as i32],
                from: 0,
            };
            let o = Tensor::alloc(&e.dev, DType::BF16, [frames * h * w, HEADS * HEAD]).unwrap();
            let (op, a, nf) = (o.ptr(), first as i32, frames as i32);
            let blocks = (
                w.div_ceil(8) as u32,
                h.div_ceil(4) as u32,
                (frames.div_ceil(4) * HEADS) as u32,
            );
            let f = e.dev.function(&LTX_VAE, "vd_attn").unwrap();
            launch(&e.dev, &f, blocks, 256, 0, &mut [arg(&g), arg(&op), arg(&a), arg(&nf)]).unwrap();
            let got = ops::cast(&e, &o, DType::F32).unwrap().to_f32().unwrap();
            let (mut err, mut norm) = (0f64, 0f64);
            for hd in 0..HEADS {
                for i in 0..frames * h * w {
                    let (f, y, x) = (first + i / (h * w), i / w % h, i % w);
                    let query = &q[cell(hd, f, y, x)..][..HEAD];
                    let (mut sum, mut want) = (0f64, [0f64; HEAD]);
                    for kf in (0..kt).map(|j| window(f, t, kt) + j) {
                        for ky in (0..kh).map(|j| window(y, h, kh) + j) {
                            for kx in (0..kw).map(|j| window(x, w, kw) + j) {
                                let at = cell(hd, kf, ky, kx);
                                let s: f64 = query.iter().zip(&k[at..]).map(|(a, b)| a.to_f64() * b.to_f64()).sum();
                                let p = s.exp2();
                                sum += p;
                                want.iter_mut().zip(&v[at..]).for_each(|(o, v)| *o += p * v.to_f64());
                            }
                        }
                    }
                    for (d, want) in want.iter().enumerate() {
                        let want = want / sum;
                        err += (got[(i * HEADS + hd) * HEAD + d] as f64 - want).powi(2);
                        norm += want * want;
                    }
                }
            }
            let rel = (err / norm).sqrt();
            // (BF16's rounding of the output is 1.7e-3)
            assert!(rel < 5e-3, "{t} x {h} x {w}, window {kt} x {kh} x {kw}: {rel:.2e} off");
        }
    }
}
