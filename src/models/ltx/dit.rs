//! LTX-2.5's diffusion model: two streams of rows, the video's (4096 wide, a row a latent cell) and the sound's (2048
//! wide, a row a latent frame), through 48 blocks that each see the prompt and, in between, each other.
//!
//! A block: each stream attends to itself, then to the prompt (its own features of it, `Connector`); then the video
//! attends to the sound and the sound to the video, both as they were before either; then each stream's GELU MLP. Every
//! step's input is RMS-normalized (without a weight), scaled and shifted, and its output is gated, by values the block's
//! own tables and the timestep's embedding add up to. An attention normalizes its queries and keys over all heads at
//! once, turns them by RoPE (not toward the prompt), and multiplies each head's output by a gate read from its input.
//!
//! RoPE's frequencies are not shared by the heads: the pairs of all heads, one after another, take them in turn. The
//! video's rows turn by time, height and width, the sound's by time; toward each other both by time alone, in seconds.
//!
//! A latent frame may have a sigma of its own (one that holds a given picture), and rows of pictures the video passes
//! through may follow the video's own frames (`Video::guides`).

use std::cell::Cell;
use std::f64::consts::PI;
use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{allow_smem, arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, small};
use crate::models::lora::{Beside, Mat, Module, Owned, merge_plain, read_modules};
use crate::ops::{self, AttnMode, AttnOpts, OutLayout, Precision};
use crate::safetensors::Checkpoint;
use crate::sampling::solvers::lincomb;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residence, Residency, Weight};

pub(crate) static LTX: KernelSource = KernelSource {
    name: "ltx",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/ltx.cu")
    ),
    no_fma: false,
};

const WHO: &str = "LTX-2.5's diffusion model";
const EPS: f32 = 1e-6;
/// Channels of the video's latent, and of the sound's (8 channels of 16 bins), a row's values.
pub const CH: usize = 128;
pub const SOUND_CH: usize = 8;
pub const SOUND_BINS: usize = 16;
/// The sound's latent frames a second.
pub const SOUND_RATE: usize = 25;
/// Video pixels a latent cell covers, along the time and along a side.
pub const FRAMES: usize = 8;
pub const PIXELS: usize = 32;
/// Rows of a prompt the model sees at least (registers fill them up).
const PROMPT: usize = 1024;
/// RoPE's reach: seconds, and pixels along a side.
const REACH: [f64; 3] = [20.0, 2048.0, 2048.0];
/// What the timestep's embedding is made of.
const SINES: usize = 256;
/// How a call splits its work, from what is quickest to what holds the least: the rows an MLP takes at once, and the
/// parts the heads are attended in. The result is the same.
const SPLITS: [(usize, usize); 6] = [(8192, 1), (8192, 2), (8192, 4), (4096, 8), (2048, 16), (1024, 32)];
/// What a call leaves free on the GPU past its own buffers.
const MARGIN: u64 = 512 << 20;

fn kernel(e: &Engine, name: &str) -> Result<cudarc::driver::CudaFunction> {
    e.dev.function(&LTX, name)
}

/// A linear and what it adds.
#[derive(Clone)]
struct Lin {
    w: Linear,
    bias: Option<Tensor>,
    /// the LoRAs on it
    loras: Vec<Beside>,
}

/// Rows as the next product takes them: rotated and in int8 with a scale a row, or F32.
struct Rows {
    a: Tensor,
    xs: Option<Tensor>,
}

/// A product's rows: int32, with the scales of its rows and of the weight's, or F32. The bias is still to be added.
struct Prod<'a> {
    c: Tensor,
    scales: Option<(Tensor, &'a Tensor)>,
    bias: Option<&'a Tensor>,
}

impl Rows {
    fn new(e: &Engine, n: usize, d: usize, int8: bool) -> Result<Rows> {
        Ok(Rows {
            a: Tensor::alloc(&e.dev, if int8 { DType::I8 } else { DType::F32 }, [n, d])?,
            xs: int8.then(|| Tensor::alloc(&e.dev, DType::F32, [n])).transpose()?,
        })
    }

    fn slice(&self, at: usize, n: usize) -> Result<Rows> {
        Ok(Rows {
            a: self.a.slice0(at, n)?,
            xs: self.xs.as_ref().map(|x| x.slice0(at, n)).transpose()?,
        })
    }

    fn xs(&self) -> u64 {
        self.xs.as_ref().map_or(0, |t| t.ptr())
    }
}

impl Prod<'_> {
    /// (rows, their scales, the weight's scales, the bias, whether they are F32), as the kernels take them.
    fn parts(&self) -> (u64, u64, u64, u64, i32) {
        let (xs, ws) = self.scales.as_ref().map_or((0, 0), |(x, w)| (x.ptr(), w.ptr()));
        let bias = self.bias.map_or(0, |b| b.ptr());
        (self.c.ptr(), xs, ws, bias, self.scales.is_none() as i32)
    }
}

impl Lin {
    fn times(&self, e: &Engine, x: &Rows) -> Result<Prod<'_>> {
        let (c, scales) = match (&x.xs, self.w.int8()) {
            (Some(xs), Some((w, ws))) => (ops::matmul(e, &x.a, w, Precision::F32)?, Some((xs.clone(), ws))),
            (None, w) => {
                ensure!(
                    w.is_none() || self.loras.is_empty(),
                    "a LoRA on an attention with layers of int8 and of other formats is not supported"
                );
                (self.w.mm(e, &x.a)?, None)
            }
            (Some(_), None) => unreachable!("int8 rows for a linear that is not int8"),
        };
        for l in &self.loras {
            l.add(e, &x.a, &c)?;
        }
        Ok(Prod {
            c,
            scales,
            bias: self.bias.as_ref(),
        })
    }

    /// The weights it multiplies by, its LoRAs' among them.
    fn weights(&self) -> Vec<Weight> {
        let mut v = self.w.weights();
        v.extend(self.loras.iter().flat_map(Beside::weights));
        v
    }
}

/// Whether all of `ls` take int8 rows.
fn int8(ls: &[&Lin]) -> bool {
    ls.iter().all(|l| l.w.int8().is_some())
}

/// What a timestep gives a stream: rows [groups, k * d], a group of `per` rows of the stream (a latent frame) or all.
struct Ada {
    t: Tensor,
    per: i32,
}

/// One modulation value set: a block table's row `row` plus the timestep's `at`.
#[derive(Clone, Copy)]
struct Slot<'a> {
    table: &'a Tensor,
    row: usize,
    ada: &'a Ada,
    at: usize,
}

impl Slot<'_> {
    /// (table, timestep's, its stride, rows a group) of a stream `d` wide.
    fn parts(&self, d: usize) -> (u64, u64, i64, i32) {
        (
            self.table.ptr() + (self.row * d * 4) as u64,
            self.ada.t.ptr() + (self.at * d * 4) as u64,
            self.ada.t.shape.0[1] as i64,
            self.ada.per,
        )
    }
}

/// A shift and a scale.
type Mod<'a> = (Slot<'a>, Slot<'a>);

fn slot<'a>(table: &'a Tensor, row: usize, ada: &'a Ada, at: usize) -> Slot<'a> {
    Slot { table, row, ada, at }
}

/// How rows are normalized: by their mean square, by their variance, or not.
#[derive(Clone, Copy, PartialEq)]
enum Norm {
    Rms,
    Layer,
    None,
}

/// A product still to be added to its stream's rows, and its gate.
type Pending<'a> = (Prod<'a>, Option<Slot<'a>>);

/// One output of `norm`: its modulation, whether as int8, and whether as BF16 too (for an attention's gates).
struct Want<'a> {
    m: Option<Mod<'a>>,
    int8: bool,
    gates: bool,
}

type Normed = (Rows, Option<Tensor>);

/// ltx_norm's arguments (kernels/ltx.cu `NormArgs`).
#[repr(C)]
struct NormArgs {
    x: u64,
    c: [u64; 6],
    outs: [[u64; 7]; 2],
    strides: [i64; 2],
    per: [i32; 2],
    d: i32,
    kind: i32,
    f32: [i32; 3],
    eps: f32,
}

/// `add` added to x's rows, and the rows normalized and modulated as each of `wants` (one or two, modulated by the same
/// groups of rows) asks. Done in one pass: the rows are read once.
fn norm<const N: usize>(
    e: &Engine,
    x: &Tensor,
    add: Option<Pending>,
    kind: Norm,
    wants: [Want; N],
) -> Result<[Normed; N]> {
    let [n, d] = x.shape.dims2("LTX rows")?;
    let mut a = NormArgs {
        x: x.ptr(),
        c: [0; 6],
        outs: [[0; 7]; 2],
        strides: [0; 2],
        per: [i32::MAX; 2],
        d: d as i32,
        kind: kind as i32,
        f32: [1; 3],
        eps: EPS,
    };
    if let Some((y, gate)) = &add {
        ensure!(x.shape == y.c.shape, "residual {:?} + {:?}", x.shape, y.c.shape);
        let (c, xs, ws, bias, f32) = y.parts();
        let (tab, ada, stride, per) = gate.map_or((0, 0, 0, i32::MAX), |g| g.parts(d));
        a.c = [c, xs, ws, bias, tab, ada];
        (a.strides[1], a.per[1], a.f32[0]) = (stride, per, f32);
    }
    let mut outs = Vec::with_capacity(N);
    for (i, w) in wants.iter().enumerate() {
        let o = Rows::new(e, n, d, w.int8)?;
        let bf = (w.gates.then(|| Tensor::alloc(&e.dev, DType::BF16, [n, d]))).transpose()?;
        let mut m = [0; 4];
        if let Some((shift, scale)) = &w.m {
            let ((tsh, ash, stride, per), (tsc, asc, ..)) = (shift.parts(d), scale.parts(d));
            m = [tsh, ash, tsc, asc];
            (a.strides[0], a.per[0]) = (stride, per);
        }
        a.outs[i] = [
            m[0],
            m[1],
            m[2],
            m[3],
            o.a.ptr(),
            o.xs(),
            bf.as_ref().map_or(0, |b| b.ptr()),
        ];
        a.f32[1 + i] = !w.int8 as i32;
        outs.push((o, bf));
    }
    launch(
        &e.dev,
        &kernel(e, "ltx_norm")?,
        (n as u32, 1, 1),
        256,
        (d * 4 * N) as u32,
        &mut [arg(&a)],
    )?;
    Ok(outs
        .try_into()
        .unwrap_or_else(|_| unreachable!("one for each of the N")))
}

/// x += gate * y, x being rows `r0` on of their stream.
fn residual(e: &Engine, x: &Tensor, (y, gate): Pending, r0: usize) -> Result<()> {
    let [n, d] = x.shape.dims2("LTX rows")?;
    ensure!(x.shape == y.c.shape, "residual {:?} + {:?}", x.shape, y.c.shape);
    let (cp, xs, ws, bias, f32) = y.parts();
    let (tab, ada, stride, per) = gate.map_or((0, 0, 0, i32::MAX), |g| g.parts(d));
    let (xp, r0, di) = (x.ptr(), r0 as i32, d as i32);
    launch(
        &e.dev,
        &kernel(e, "ltx_res")?,
        (n as u32, 1, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&cp),
            arg(&xs),
            arg(&ws),
            arg(&bias),
            arg(&tab),
            arg(&ada),
            arg(&stride),
            arg(&per),
            arg(&r0),
            arg(&di),
            arg(&f32),
        ],
    )
}

/// x += b in every row.
fn add_row(e: &Engine, x: &Tensor, b: &Tensor) -> Result<()> {
    let (xp, bp, d, n) = (x.ptr(), b.ptr(), b.numel() as i32, x.numel() as i64);
    launch(
        &e.dev,
        &kernel(e, "ltx_bias")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&bp), arg(&d), arg(&n)],
    )
}

/// RoPE for a stream's rows: each place on an axis has its row of `cs` ([places, freqs, 2]), and each of the stream's
/// rows names its places in `idx` ([rows, axes]).
struct Rope {
    cs: Tensor,
    idx: Tensor,
    axes: usize,
    freqs: usize,
    /// the pairs before the first frequency, which do not turn
    pad: usize,
}

impl Rope {
    /// For heads `d` wide together: `places` are the axes' places one after another, as fractions of their reach.
    fn new(e: &Engine, d: usize, axes: usize, places: &[f32], idx: &[i32]) -> Result<Rope> {
        let freqs = d / (2 * axes);
        let f: Vec<f32> = (0..freqs)
            .map(|i| (1e4f64.powf(i as f64 / (freqs - 1) as f64) * PI / 2.0) as f32)
            .collect();
        let cs: Vec<f32> = places
            .iter()
            .flat_map(|p| f.iter().map(move |f| (f * (p * 2.0 - 1.0)) as f64))
            .flat_map(|a| [a.cos() as f32, a.sin() as f32])
            .collect();
        Ok(Rope {
            cs: Tensor::from_f32(&e.dev, [places.len(), freqs, 2], &cs)?,
            idx: Tensor::from_bytes(
                &e.dev,
                DType::I32,
                [idx.len() / axes, axes],
                &idx.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>(),
            )?,
            axes,
            freqs,
            pad: d / 2 - freqs * axes,
        })
    }

    /// For one axis, a place a row.
    fn line(e: &Engine, d: usize, places: &[f32]) -> Result<Rope> {
        let idx: Vec<i32> = (0..places.len() as i32).collect();
        Rope::new(e, d, 1, places, &idx)
    }
}

#[derive(Clone)]
struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: Tensor,
    k_norm: Tensor,
    /// [heads, d] BF16, and its bias
    gate: Tensor,
    gate_bias: Tensor,
    heads: usize,
    hd: usize,
}

impl Attn {
    fn linears(&self) -> [&Lin; 4] {
        [&self.q, &self.k, &self.v, &self.o]
    }

    fn patched<'a>(&'a mut self, at: &str, all: &mut Vec<(String, Patched<'a>)>) {
        for (l, name) in [
            (&mut self.q, "to_q"),
            (&mut self.k, "to_k"),
            (&mut self.v, "to_v"),
            (&mut self.o, "to_out.0"),
        ] {
            all.push((format!("{at}.{name}"), Patched::Rows(l)));
        }
        all.push((format!("{at}.to_gate_logits"), Patched::Plain(&mut self.gate)));
    }

    /// Heads `h0 .. h0 + nh` of a product.
    fn heads(
        &self,
        e: &Engine,
        c: &Prod,
        norm: Option<&Tensor>,
        rope: Option<&Rope>,
        h0: usize,
        nh: usize,
    ) -> Result<Tensor> {
        let n = c.c.shape.0[0];
        if let Some(r) = rope {
            ensure!(r.idx.shape.0[0] == n, "RoPE for {} rows, not {n}", r.idx.shape.0[0]);
        }
        let o = Tensor::alloc(&e.dev, DType::F32, [nh, n, self.hd])?;
        let (cp, xs, ws, bias, f32) = c.parts();
        let (np, op) = (norm.map_or(0, |t| t.ptr()), o.ptr());
        let (cs, idx, axes, freqs, pad) = rope.map_or((0, 0, 1, 1, 0), |r| {
            (r.cs.ptr(), r.idx.ptr(), r.axes as i32, r.freqs as i32, r.pad as i32)
        });
        let (ni, heads, hd, h0, nh) = (n as i32, self.heads as i32, self.hd as i32, h0 as i32, nh as i32);
        launch(
            &e.dev,
            &kernel(e, "ltx_heads")?,
            (n as u32, 1, 1),
            256,
            0,
            &mut [
                arg(&cp),
                arg(&xs),
                arg(&ws),
                arg(&bias),
                arg(&np),
                arg(&EPS),
                arg(&cs),
                arg(&idx),
                arg(&axes),
                arg(&freqs),
                arg(&pad),
                arg(&op),
                arg(&ni),
                arg(&heads),
                arg(&hd),
                arg(&h0),
                arg(&nh),
                arg(&f32),
            ],
        )?;
        Ok(o)
    }

    /// Rows (and as BF16, for the gates) attending to rows `ctx` (None: themselves); the output's product.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        e: &Engine,
        (x, gates): Normed,
        ctx: Option<Rows>,
        ropes: Option<(&Rope, &Rope)>,
        mode: AttnMode,
        parts: usize,
    ) -> Result<Prod<'_>> {
        let (n, d) = (x.a.shape.0[0], self.heads * self.hd);
        let q = self.q.times(e, &x)?;
        let kv = ctx.unwrap_or(x);
        let (k, v) = (self.k.times(e, &kv)?, self.v.times(e, &kv)?);
        drop(kv);
        let o = Tensor::alloc(&e.dev, DType::F32, [n, d])?;
        let opts = mode.apply(AttnOpts {
            scale: 1.0 / (self.hd as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        });
        let (qr, kr) = ropes.unzip();
        let step = self.heads.div_ceil(parts);
        let mut held = Some((q, k, v));
        for h0 in (0..self.heads).step_by(step) {
            let nh = step.min(self.heads - h0);
            let (q, k, v) = held.as_ref().expect("until the last part");
            let (qh, kh, vh) = (
                self.heads(e, q, Some(&self.q_norm), qr, h0, nh)?,
                self.heads(e, k, Some(&self.k_norm), kr, h0, nh)?,
                self.heads(e, v, None, None, h0, nh)?,
            );
            if h0 + nh == self.heads {
                held = None;
            }
            let layout = OutLayout {
                row_stride: d,
                col_offset: h0 * self.hd,
                heads_per_group: nh,
                group_stride: 0,
            };
            ops::attention_into(e, &qh, &kh, &vh, &o, layout, opts)?;
        }
        let gates = gates.expect("asked for by `query`");
        let g = ops::matmul(e, &gates, &self.gate, Precision::F32)?;
        drop(gates);
        let y = Rows::new(e, n, d, int8(&[&self.o]))?;
        let (op, gp, bp, yp, xs) = (o.ptr(), g.ptr(), self.gate_bias.ptr(), y.a.ptr(), y.xs());
        let (heads, hd, f32) = (self.heads as i32, self.hd as i32, y.xs.is_none() as i32);
        launch(
            &e.dev,
            &kernel(e, "ltx_gate")?,
            (n as u32, 1, 1),
            256,
            (d * 4) as u32,
            &mut [
                arg(&op),
                arg(&gp),
                arg(&bp),
                arg(&yp),
                arg(&xs),
                arg(&heads),
                arg(&hd),
                arg(&f32),
            ],
        )?;
        drop((o, g));
        self.o.times(e, &y)
    }

    /// What its queries' rows are normalized for (and its keys' and values', when they are the same rows).
    fn query<'a>(&self, m: Option<Mod<'a>>, own: bool) -> Want<'a> {
        Want {
            m,
            int8: int8(&[&self.q]) && (!own || int8(&[&self.k, &self.v])),
            gates: true,
        }
    }

    /// What its keys' and values' rows are.
    fn context<'a>(&self, m: Mod<'a>) -> Want<'a> {
        Want {
            m: Some(m),
            int8: int8(&[&self.k, &self.v]),
            gates: false,
        }
    }

    /// The attention of x's rows, normalized, to themselves.
    fn to_self(
        &self,
        e: &Engine,
        x: &Tensor,
        m: Option<Mod>,
        rope: &Rope,
        mode: AttnMode,
        parts: usize,
    ) -> Result<Prod<'_>> {
        let [h] = norm(e, x, None, Norm::Rms, [self.query(m, true)])?;
        self.run(e, h, None, Some((rope, rope)), mode, parts)
    }
}

#[derive(Clone)]
struct Mlp {
    up: Lin,
    down: Lin,
}

/// A weight a LoRA may change.
enum Patched<'a> {
    /// one that takes the rows `Rows` holds, or (a timestep's embedding) F32 ones
    Rows(&'a mut Lin),
    F32(&'a mut Lin),
    Plain(&'a mut Tensor),
}

impl Patched<'_> {
    fn dims(&self) -> [usize; 2] {
        match self {
            Patched::Rows(l) | Patched::F32(l) => l.w.dims(),
            Patched::Plain(t) => [t.shape.0[0], t.shape.0[1]],
        }
    }
}

impl Mlp {
    fn patched<'a>(&'a mut self, at: &str, all: &mut Vec<(String, Patched<'a>)>) {
        all.push((format!("{at}.net.0.proj"), Patched::Rows(&mut self.up)));
        all.push((format!("{at}.net.2"), Patched::Rows(&mut self.down)));
    }

    /// x += `add`, then x += gate * down(gelu(up(norm(x)))), `chunk` rows at a time.
    fn run(
        &self,
        e: &Engine,
        x: &Tensor,
        add: Pending,
        m: Option<Mod>,
        gate: Option<Slot>,
        chunk: usize,
    ) -> Result<()> {
        let n = x.shape.0[0];
        let k = self.up.w.dims()[0];
        let want = Want {
            m,
            int8: int8(&[&self.up]),
            gates: false,
        };
        let [(h, _)] = norm(e, x, Some(add), Norm::Rms, [want])?;
        let f = kernel(e, "ltx_gelu")?;
        allow_smem(&f, (k * 4) as u32)?;
        for at in (0..n).step_by(chunk) {
            let rows = chunk.min(n - at);
            let c = self.up.times(e, &h.slice(at, rows)?)?;
            let y = Rows::new(e, rows, k, int8(&[&self.down]))?;
            let ((cp, xs, ws, bias, f32in), yp, xs2) = (c.parts(), y.a.ptr(), y.xs());
            let (ki, f32) = (k as i32, y.xs.is_none() as i32);
            launch(
                &e.dev,
                &f,
                (rows as u32, 1, 1),
                1024,
                (k * 4) as u32,
                &mut [
                    arg(&cp),
                    arg(&xs),
                    arg(&ws),
                    arg(&bias),
                    arg(&yp),
                    arg(&xs2),
                    arg(&ki),
                    arg(&f32in),
                    arg(&f32),
                ],
            )?;
            drop(c);
            residual(e, &x.slice0(at, rows)?, (self.down.times(e, &y)?, gate), at)?;
        }
        Ok(())
    }
}

/// One stream's part of a block.
#[derive(Clone)]
struct Side {
    own: Attn,
    text: Attn,
    mlp: Mlp,
    /// [9, d]: shift, scale and gate of the stream's attention to itself, of its MLP, and to the prompt
    table: Tensor,
    /// [2, d]: shift and scale of the prompt's rows
    prompt: Tensor,
}

/// What a call gives one stream.
struct Given<'a> {
    ada: Ada,
    prompt: Ada,
    /// toward the other stream: [4, d] scale and shift as the video attends, then as the sound does
    cross: Ada,
    /// the gate of what it takes from the other
    gate: Ada,
    /// the timestep's embedding [groups, d], for the end
    end: Ada,
    text: &'a Tensor,
    rope: &'a Rope,
    cross_rope: &'a Rope,
}

impl Side {
    /// The stream's rows attending to themselves, then to the prompt, which is still to be added.
    fn attend<'a>(&'a self, e: &Engine, x: &Tensor, g: &'a Given, mode: AttnMode, parts: usize) -> Result<Pending<'a>> {
        let at = |i: usize| slot(&self.table, i, &g.ada, i);
        let t = &self.text;
        let y = self.own.to_self(e, x, Some((at(0), at(1))), g.rope, mode, parts)?;
        let add = Some((y, Some(at(2))));
        let [h] = norm(e, x, add, Norm::Rms, [t.query(Some((at(6), at(7))), false)])?;
        let ctx = (slot(&self.prompt, 0, &g.prompt, 0), slot(&self.prompt, 1, &g.prompt, 1));
        let [(kv, _)] = norm(e, g.text, None, Norm::None, [t.context(ctx)])?;
        Ok((t.run(e, h, Some(kv), None, mode, parts)?, Some(at(8))))
    }

    fn feed(&self, e: &Engine, x: &Tensor, add: Pending, g: &Given, chunk: usize) -> Result<()> {
        let at = |i: usize| slot(&self.table, i, &g.ada, i);
        self.mlp.run(e, x, add, Some((at(3), at(4))), Some(at(5)), chunk)
    }
}

#[derive(Clone)]
struct Block {
    video: Side,
    sound: Side,
    /// the video attending to the sound, and the sound to the video
    to_sound: Attn,
    to_video: Attn,
    /// [5, d] of each stream: scale and shift as the video attends to the sound, as the sound attends to the video, and
    /// the gate of what the stream takes
    cross_video: Tensor,
    cross_sound: Tensor,
}

impl Block {
    fn run(
        &self,
        e: &Engine,
        [xv, xa]: [&Tensor; 2],
        [v, a]: [&Given; 2],
        mode: AttnMode,
        (chunk, parts): (usize, usize),
    ) -> Result<()> {
        let (yv, ya) = (
            self.video.attend(e, xv, v, mode, parts)?,
            self.sound.attend(e, xa, a, mode, 1)?,
        );
        // each toward the other (both streams' inputs before either is written: neither direction sees what the other
        // gave)
        let as_video = |t, g| (slot(t, 1, g, 1), slot(t, 0, g, 0));
        let as_sound = |t, g| (slot(t, 3, g, 3), slot(t, 2, g, 2));
        let (av, va) = (&self.to_sound, &self.to_video);
        let (tv, ta) = (&self.cross_video, &self.cross_sound);
        let wants = [
            av.query(Some(as_video(tv, &v.cross)), false),
            va.context(as_sound(tv, &v.cross)),
        ];
        let [vq, (vk, _)] = norm(e, xv, Some(yv), Norm::Rms, wants)?;
        let wants = [
            va.query(Some(as_sound(ta, &a.cross)), false),
            av.context(as_video(ta, &a.cross)),
        ];
        let [aq, (ak, _)] = norm(e, xa, Some(ya), Norm::Rms, wants)?;
        let (rv, ra) = (v.cross_rope, a.cross_rope);
        let yv = av.run(e, vq, Some(ak), Some((rv, ra)), mode, parts)?;
        let ya = va.run(e, aq, Some(vk), Some((ra, rv)), mode, 1)?;
        self.video.feed(e, xv, (yv, Some(slot(tv, 4, &v.gate, 0))), v, chunk)?;
        self.sound.feed(e, xa, (ya, Some(slot(ta, 4, &a.gate, 0))), a, chunk)
    }

    fn linears(&self) -> impl Iterator<Item = &Lin> {
        fn side(s: &Side) -> [&Lin; 8] {
            let ([a, b, c, d], [f, g, h, i]) = (s.own.linears(), s.text.linears());
            [a, b, c, d, f, g, h, i]
        }
        side(&self.video)
            .into_iter()
            .chain(side(&self.sound))
            .chain(self.to_sound.linears())
            .chain(self.to_video.linears())
            .chain([&self.video.mlp.up, &self.video.mlp.down])
            .chain([&self.sound.mlp.up, &self.sound.mlp.down])
    }
}

/// What turns the text encoder's features into the rows a stream attends to: registers fill the prompt up to 1024
/// rows, and blocks of its own (without modulation or gates on their outputs) mix them.
#[derive(Clone)]
struct Connector {
    blocks: Vec<(Attn, Mlp)>,
    registers: Vec<f32>,
    d: usize,
}

impl Connector {
    fn linears(&self) -> impl Iterator<Item = &Lin> {
        self.blocks
            .iter()
            .flat_map(|(a, m)| a.linears().into_iter().chain([&m.up, &m.down]))
    }
}

/// A timestep's embedding, and `k` values of modulation for each of a stream's.
#[derive(Clone)]
struct Adaln {
    first: (Tensor, Tensor),
    second: Lin,
    out: Lin,
}

impl Adaln {
    fn linears(&self) -> [&Lin; 2] {
        [&self.second, &self.out]
    }

    /// The embeddings of `sigmas` [groups, d], and the modulation they give [groups, k * d].
    fn run(&self, e: &Engine, sigmas: &[f32]) -> Result<[Tensor; 2]> {
        let g = sigmas.len();
        let sines = Tensor::alloc(&e.dev, DType::F32, [g, SINES])?;
        for (i, s) in sigmas.iter().enumerate() {
            let one = ops::timestep_embedding(e, s * 1000.0, SINES)?;
            ops::copy_cols(e, &one, &sines.slice0(i, 1)?, 0)?;
        }
        let x = ops::matmul(e, &sines, &self.first.0, Precision::F32)?;
        add_row(e, &x, &self.first.1)?;
        // (the input's rounding to bf16 is what a product would mostly lose: what it leaves is multiplied as well. Rows
        // of a held picture turned out 22 % off without it)
        let through = |l: &Lin, x: &Tensor| -> Result<Tensor> {
            let x = ops::silu(e, x)?;
            let y = l.w.mm(e, &x)?;
            if let [w] = &l.w.weights()[..]
                && w.dt == DType::BF16
            {
                let near = ops::cast(e, &ops::cast(e, &x, DType::BF16)?, DType::F32)?;
                let rest = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
                lincomb(e, &rest, &[(1.0, &x), (-1.0, &near)])?;
                ops::matmul_acc_bf16(e, &ops::cast(e, &rest, DType::BF16)?, w, &y)?;
            }
            for lora in &l.loras {
                lora.add(e, &x, &y)?;
            }
            if let Some(b) = &l.bias {
                add_row(e, &y, b)?;
            }
            Ok(y)
        };
        let emb = through(&self.second, &x)?;
        let m = through(&self.out, &emb)?;
        Ok([emb, m])
    }
}

/// A stream's ends: its latent's values in, its rows out, and its timestep embeddings.
#[derive(Clone)]
struct Stream {
    d: usize,
    first: (Tensor, Tensor),
    last: (Tensor, Tensor),
    /// [2, d]: shift and scale before `last`
    table: Tensor,
    ada: Adaln,
    prompt: Adaln,
    cross: Adaln,
    gate: Adaln,
    connector: Connector,
}

#[derive(Clone)]
pub struct Dit {
    video: Stream,
    sound: Stream,
    /// added to the rows of the video's first latent frame, which is one picture
    first_frame: Tensor,
    blocks: Vec<Block>,
    pub attention: AttnMode,
    res: Residence,
    /// what holds the LoRAs' weights
    owned: Owned,
}

/// The sizes of what is sampled, and its rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Video {
    /// the video's latent frames, those of `guides` not counted
    pub frames: usize,
    pub h: usize,
    pub w: usize,
    /// the sound's latent frames
    pub sound: usize,
    pub fps: f32,
    /// the video frame of each latent frame that follows the video's own: a picture it passes through
    pub guides: Vec<usize>,
}

impl Video {
    /// `frames` (8 k + 1) frames of `width` x `height` pixels (multiples of 32), `fps` a second.
    pub fn of(width: usize, height: usize, frames: usize, fps: f32) -> Video {
        Video {
            frames: (frames - 1) / FRAMES + 1,
            h: height / PIXELS,
            w: width / PIXELS,
            sound: (frames as f64 / fps as f64 * SOUND_RATE as f64).round_ties_even() as usize,
            fps,
            guides: vec![],
        }
    }

    fn all_frames(&self) -> usize {
        self.frames + self.guides.len()
    }

    fn rows(&self) -> usize {
        self.all_frames() * self.h * self.w
    }

    pub fn video_values(&self) -> usize {
        CH * self.rows()
    }

    pub fn sound_values(&self) -> usize {
        SOUND_CH * SOUND_BINS * self.sound
    }

    /// The carried vector's length: the video's latent [128, frames, h, w], then the sound's [8, sound, 16].
    pub fn values(&self) -> usize {
        self.video_values() + self.sound_values()
    }

    /// The middle of each latent frame, in seconds: the first is one picture, the others 8.
    fn times(&self) -> Vec<f32> {
        let per = 1.0 / self.fps;
        let mid = |start: usize, end: usize| (start as f32 * per + end as f32 * per) / 2.0;
        let own = (0..self.frames).map(|f| mid((f * FRAMES + 1).saturating_sub(FRAMES), f * FRAMES + 1));
        own.chain(self.guides.iter().map(|g| mid(*g, g + 1))).collect()
    }

    /// The middle of each of the sound's latent frames, in seconds: the first is a quarter as long.
    fn sound_times(&self) -> Vec<f32> {
        let edge = |i: usize| (4 * i + 1).saturating_sub(4) as f32 * 0.01;
        (0..self.sound).map(|i| (edge(i) + edge(i + 1)) / 2.0).collect()
    }
}

/// How much of each latent frame is made anew, 1 all of it: the video's (its guides' among them) and the sound's. The rest
/// is given, and the model is told so by the frame's own sigma.
#[derive(Clone, Debug, PartialEq)]
pub struct Anew {
    pub video: Vec<f32>,
    pub sound: Vec<f32>,
}

impl Anew {
    /// Each frame's sigma, the frames of one's rows (`rows` a frame), and the highest; a single one when they are alike.
    fn sigmas(anew: &[f32], sigma: f32, rows: usize) -> (Vec<f32>, i32, f32) {
        let same = anew.iter().all(|k| *k == anew[0]);
        let sigmas: Vec<f32> = anew[..if same { 1 } else { anew.len() }]
            .iter()
            .map(|k| k * sigma)
            .collect();
        let top = sigmas.iter().copied().fold(0.0, f32::max);
        (sigmas, if same { i32::MAX } else { rows as i32 }, top)
    }
}

/// A prompt as the blocks see it: the video's rows [n, 4096] and the sound's [n, 2048].
#[derive(Clone)]
pub struct Prompt {
    pub video: Tensor,
    pub sound: Tensor,
}

/// The rows an encoded prompt of `t` tokens is filled up to: 1024, or more in whole sets of `registers`.
fn prompt_rows(t: usize, registers: usize) -> usize {
    PROMPT.max(t).div_ceil(registers) * registers
}

impl Dit {
    /// Opens the checkpoint and queues its weights.
    pub fn load(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let has = |n: &str| ck.tensors.contains_key(n);
        let root = if has("model.diffusion_model.patchify_proj.weight") {
            "model.diffusion_model."
        } else {
            ""
        };
        let l = Loader {
            e,
            ck: &ck,
            res,
            root: root.to_string(),
        };
        ensure!(
            has(&format!("{root}patchify_proj.weight")) && has(&format!("{root}audio_patchify_proj.weight")),
            "this is not {WHO} (no patchify_proj and audio_patchify_proj)"
        );
        let count = |pre: &str| {
            (0..)
                .take_while(|i| has(&format!("{root}{pre}.{i}.attn1.to_q.weight")))
                .count()
        };
        ensure!(
            has(&format!("{root}keyframes_abs_pos_embedding"))
                && has(&format!("{root}transformer_blocks.0.prompt_scale_shift_table"))
                && has(&format!("{root}transformer_blocks.0.attn1.to_gate_logits.weight")),
            "this is an LTX model of another version than 2.5"
        );
        let stream = |a: &str, ca: &str, gate: &str| -> Result<Stream> {
            let first = l.plain(&format!("{a}patchify_proj"), None, CH)?;
            let d = first.1.numel();
            let connector = format!("{}_embeddings_connector", if a.is_empty() { "video" } else { "audio" });
            let blocks = format!("{connector}.transformer_1d_blocks");
            let registers = ck.read_f32(&format!("{root}{connector}.learnable_registers"))?;
            ensure!(
                !registers.is_empty() && registers.len().is_multiple_of(d),
                "{connector}: {} register values for rows of {d}",
                registers.len()
            );
            Ok(Stream {
                d,
                first,
                last: l.plain(&format!("{a}proj_out"), Some(CH), d)?,
                table: l.table(&format!("{a}scale_shift_table"), 2, d)?,
                ada: l.adaln(&format!("{a}adaln_single"), 9, d)?,
                prompt: l.adaln(&format!("{a}prompt_adaln_single"), 2, d)?,
                cross: l.adaln(ca, 4, d)?,
                gate: l.adaln(gate, 1, d)?,
                connector: Connector {
                    blocks: (0..count(&blocks))
                        .map(|i| {
                            Ok((
                                l.attn(&format!("{blocks}.{i}.attn1"), d, d, d)?,
                                l.mlp(&format!("{blocks}.{i}.ff"), d)?,
                            ))
                        })
                        .collect::<Result<_>>()?,
                    registers,
                    d,
                },
            })
        };
        let video = stream(
            "",
            "av_ca_video_scale_shift_adaln_single",
            "av_ca_a2v_gate_adaln_single",
        )?;
        let sound = stream(
            "audio_",
            "av_ca_audio_scale_shift_adaln_single",
            "av_ca_v2a_gate_adaln_single",
        )?;
        let (d, da) = (video.d, sound.d);
        let blocks = (0..count("transformer_blocks"))
            .map(|i| {
                let at = |n: &str| format!("transformer_blocks.{i}.{n}");
                let side = |a: &str, d: usize| -> Result<Side> {
                    Ok(Side {
                        own: l.attn(&at(&format!("{a}attn1")), d, d, d)?,
                        text: l.attn(&at(&format!("{a}attn2")), d, d, d)?,
                        mlp: l.mlp(&at(&format!("{a}ff")), d)?,
                        table: l.table(&at(&format!("{a}scale_shift_table")), 9, d)?,
                        prompt: l.table(&at(&format!("{a}prompt_scale_shift_table")), 2, d)?,
                    })
                };
                Ok(Block {
                    video: side("", d)?,
                    sound: side("audio_", da)?,
                    to_sound: l.attn(&at("audio_to_video_attn"), d, da, da)?,
                    to_video: l.attn(&at("video_to_audio_attn"), da, d, da)?,
                    cross_video: l.table(&at("scale_shift_table_a2v_ca_video"), 5, d)?,
                    cross_sound: l.table(&at("scale_shift_table_a2v_ca_audio"), 5, da)?,
                })
            })
            .collect::<Result<_>>()?;
        let first_frame = l.vector("keyframes_abs_pos_embedding", d)?;
        Ok(Dit {
            video,
            sound,
            first_frame,
            blocks,
            attention: AttnMode::Int8,
            res: Residence::new(res),
            owned: vec![],
        })
    }

    /// This model running attention `mode`, its weights shared.
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attention: mode,
            ..self.clone()
        }
    }

    /// The weights a LoRA may name, by the checkpoint's names.
    fn patched(&mut self) -> Vec<(String, Patched<'_>)> {
        let mut v = vec![];
        let sides = [
            (
                &mut self.video,
                "",
                "video_embeddings_connector",
                ["av_ca_video_scale_shift", "av_ca_a2v_gate"],
            ),
            (
                &mut self.sound,
                "audio_",
                "audio_embeddings_connector",
                ["av_ca_audio_scale_shift", "av_ca_v2a_gate"],
            ),
        ];
        for (s, a, connector, [cross, gate]) in sides {
            v.push((format!("{a}patchify_proj"), Patched::Plain(&mut s.first.0)));
            v.push((format!("{a}proj_out"), Patched::Plain(&mut s.last.0)));
            for (ada, name) in [
                (&mut s.ada, format!("{a}adaln_single")),
                (&mut s.prompt, format!("{a}prompt_adaln_single")),
                (&mut s.cross, format!("{cross}_adaln_single")),
                (&mut s.gate, format!("{gate}_adaln_single")),
            ] {
                let emb = format!("{name}.emb.timestep_embedder");
                v.push((format!("{emb}.linear_1"), Patched::Plain(&mut ada.first.0)));
                v.push((format!("{emb}.linear_2"), Patched::F32(&mut ada.second)));
                v.push((format!("{name}.linear"), Patched::F32(&mut ada.out)));
            }
            for (i, (attn, mlp)) in s.connector.blocks.iter_mut().enumerate() {
                let at = format!("{connector}.transformer_1d_blocks.{i}");
                attn.patched(&format!("{at}.attn1"), &mut v);
                mlp.patched(&format!("{at}.ff"), &mut v);
            }
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let at = format!("transformer_blocks.{i}");
            for (s, a) in [(&mut b.video, ""), (&mut b.sound, "audio_")] {
                s.own.patched(&format!("{at}.{a}attn1"), &mut v);
                s.text.patched(&format!("{at}.{a}attn2"), &mut v);
                s.mlp.patched(&format!("{at}.{a}ff"), &mut v);
            }
            b.to_sound.patched(&format!("{at}.audio_to_video_attn"), &mut v);
            b.to_video.patched(&format!("{at}.video_to_audio_attn"), &mut v);
        }
        v
    }

    /// This model with a LoRA file at `strength`, run beside the products of the layers it names (`Beside`); merged only
    /// into the small tensors kept on the GPU. The weights are shared.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32) -> Result<Dit> {
        ensure!(self.res.parked(), "LTX-2.5: a LoRA goes on a parked model");
        let mut d = self.clone();
        let mut owned = std::mem::take(&mut d.owned);
        let mut all = d.patched();
        let modules: Vec<Module> = all
            .iter()
            .map(|(name, w)| {
                let [n, k] = w.dims();
                (name.clone(), name.clone(), 0, n, n, k)
            })
            .collect();
        let f = read_modules(path.as_ref(), strength, &modules, &[], "LTX-2.5's layers")?;
        for (name, w) in &mut all {
            let Some(p) = f.patches.get(name) else { continue };
            match w {
                Patched::Rows(l) => {
                    let scales = l.w.int8().map(|(_, ws)| ws.to_f32()).transpose()?;
                    l.loras.push(Beside::new(e, p, scales.as_deref(), &mut owned)?);
                }
                Patched::F32(l) => l.loras.push(Beside::new(e, p, None, &mut owned)?),
                Patched::Plain(t) => **t = merge_plain(e, &Mat::T(t.clone()), p)?,
            }
        }
        drop(all);
        d.owned = owned;
        Ok(d)
    }

    /// The text encoder's features as the blocks see them (once a prompt).
    pub fn prompt(&self, e: &Engine, f: &super::te::Features) -> Result<Prompt> {
        let all = [&self.video.connector, &self.sound.connector];
        let ws = all.iter().flat_map(|c| c.linears()).flat_map(Lin::weights);
        let _pass = self.res.stream(&e.weights, ws.collect())?;
        let stream = _pass.is_some();
        let run = |c: &Connector, x: &Tensor| -> Result<Tensor> {
            let [t, d] = x.shape.dims2("prompt features")?;
            ensure!(
                d == c.d && t > 0,
                "prompt features {:?}, expected {} wide",
                x.shape,
                c.d
            );
            let set = c.registers.len() / d;
            let n = prompt_rows(t, set);
            let h = Tensor::alloc(&e.dev, DType::F32, [n, d])?;
            ops::copy_cols(e, x, &h.slice0(0, t)?, 0)?;
            if n > t {
                let fill: Vec<f32> = (t..n)
                    .flat_map(|r| &c.registers[r % set * d..(r % set + 1) * d])
                    .copied()
                    .collect();
                let fill = Tensor::from_f32(&e.dev, [n - t, d], &fill)?;
                ops::copy_cols(e, &fill, &h.slice0(t, n - t)?, 0)?;
            }
            let places: Vec<f32> = (0..n).map(|r| r as f32 / 4096.0).collect();
            let rope = Rope::line(e, d, &places)?;
            for (a, m) in &c.blocks {
                let y = a.to_self(e, &h, None, &rope, AttnMode::Fp16, 1)?;
                m.run(e, &h, (y, None), None, None, n)?;
                if stream {
                    done(e, a.linears().into_iter().chain([&m.up, &m.down]))?;
                }
            }
            ops::rms_norm(e, &h, None, EPS)
        };
        Ok(Prompt {
            video: run(all[0], &f.video)?,
            sound: run(all[1], &f.audio)?,
        })
    }

    /// Readies calls for videos of shape `v`.
    pub fn run<'a>(&'a self, e: &Engine, prompt: &'a Prompt, v: &Video) -> Result<Run<'a>> {
        self.run_in(e, prompt, v, SPLITS[self.split_for(e, v)])
    }

    /// The GPU memory a call takes beside the model's weights, split as `SPLITS` says.
    fn call_bytes(&self, v: &Video, (chunk, parts): (usize, usize)) -> u64 {
        let (n, d) = (v.rows() + v.sound, self.video.d);
        let wide = self.blocks[0].video.mlp.up.w.dims()[0];
        // the rows, what an attention's gates read and its input, its output; q, k and v as products and as heads
        // (F32, then as the attention reads them)
        let heads = if parts == 1 { 16 } else { 12 + 16usize.div_ceil(parts) };
        let attended = n * d * (4 + 2 + 1 + 4 + heads);
        let product = n * d * 5 + chunk.min(n) * (wide * 9 + d * 4);
        attended.max(product) as u64
    }

    /// Which of `SPLITS` fits the memory free now (the last when none does).
    fn split_for(&self, e: &Engine, v: &Video) -> usize {
        let free = e.dev.available_memory().unwrap_or(u64::MAX);
        let window = if self.res.streams() { e.weights.window() } else { 0 };
        let need = |k: usize| self.call_bytes(v, SPLITS[k]) + MARGIN;
        let k = (0..SPLITS.len())
            .find(|k| need(*k).saturating_add(window) <= free)
            .unwrap_or(SPLITS.len() - 1);
        if SPLITS[k].1 > 1 {
            crate::elog!(
                "LTX-2.5: {} rows beside {} MB free: the heads attended in {} parts",
                v.rows(),
                free >> 20,
                SPLITS[k].1
            );
        }
        // (weights kept on the GPU between passes take no more than what the buffers leave)
        if window > 0 && free < u64::MAX {
            let on = e.weights.parked_on_gpu();
            let room = on + free.saturating_sub(need(k)).max(window);
            e.weights.set_budget(e.weights.budget().min(room));
        }
        k
    }

    /// `run` split as given (rows an MLP takes, parts the heads are attended in: `SPLITS`).
    #[doc(hidden)]
    pub fn run_in<'a>(&'a self, e: &Engine, prompt: &'a Prompt, v: &Video, split: (usize, usize)) -> Result<Run<'a>> {
        ensure!(v.frames > 0 && v.h > 0 && v.w > 0 && v.sound > 0, "a video of {v:?}");
        ensure!(v.fps > 0.0 && v.fps.is_finite(), "a video of {} frames a second", v.fps);
        let (d, da) = (self.video.d, self.sound.d);
        let (frames, h, w) = (v.all_frames(), v.h, v.w);
        let reach = REACH.map(|r| r as f32);
        let times: Vec<f32> = v.times().iter().map(|t| t / reach[0]).collect();
        let side = |n: usize, reach: f32| (0..n).map(move |i| (i * PIXELS + PIXELS / 2) as f32 / reach);
        let places: Vec<f32> = times
            .iter()
            .copied()
            .chain(side(h, reach[1]))
            .chain(side(w, reach[2]))
            .collect();
        let cells = |r: usize| (r / (h * w), r / w % h, r % w);
        let idx: Vec<i32> = (0..v.rows())
            .flat_map(|r| {
                let (f, y, x) = cells(r);
                [f as i32, (frames + y) as i32, (frames + h + x) as i32]
            })
            .collect();
        let frame: Vec<i32> = (0..v.rows()).map(|r| cells(r).0 as i32).collect();
        let sound: Vec<f32> = v.sound_times().iter().map(|t| t / reach[0]).collect();
        Ok(Run {
            m: self,
            prompt,
            v: v.clone(),
            split: Cell::new(split),
            video: Rope::new(e, d, 3, &places, &idx)?,
            video_cross: Rope::new(e, da, 1, &times, &frame)?,
            sound: Rope::line(e, da, &sound)?,
        })
    }

    fn stream_linears(&self) -> impl Iterator<Item = &Lin> {
        [&self.video, &self.sound]
            .into_iter()
            .flat_map(|s| [&s.ada, &s.prompt, &s.cross, &s.gate])
            .flat_map(Adaln::linears)
    }

    fn weights(&self) -> Vec<Weight> {
        self.stream_linears()
            .chain(self.blocks.iter().flat_map(Block::linears))
            .chain(self.video.connector.linears())
            .chain(self.sound.connector.linears())
            .flat_map(Lin::weights)
            .collect()
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// Releases the weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        self.weights().into_iter().try_for_each(|w| e.weights.free(w))
    }
}

/// Lets streamed linears' weights go.
fn done<'a>(e: &Engine, ls: impl Iterator<Item = &'a Lin>) -> Result<()> {
    for w in ls.flat_map(Lin::weights) {
        e.weights.drop_gpu(&w)?;
    }
    Ok(())
}

/// The rows a call with this prompt and shape works on.
pub struct Run<'a> {
    m: &'a Dit,
    prompt: &'a Prompt,
    v: Video,
    split: Cell<(usize, usize)>,
    video: Rope,
    /// the video's and the sound's time alone, in heads as wide as the sound's
    video_cross: Rope,
    sound: Rope,
}

/// The rows after some blocks: which, and (block, video's, sound's) as they come.
pub type Trace<'a, 'b> = Option<(&'a [usize], &'b mut Vec<(usize, Tensor, Tensor)>)>;

impl Run<'_> {
    /// After a call that found the GPU full: gives back what it held and splits the next ones further. False when they
    /// cannot be, or when the model's weights could make room instead.
    pub fn split_more(&self, e: &Engine) -> bool {
        let now = SPLITS.iter().position(|s| *s == self.split.get());
        let Some(next) = now.and_then(|k| SPLITS.get(k + 1)).filter(|_| self.m.res.streams()) else {
            return false;
        };
        let _ = e.dev.synchronize();
        crate::device::trim_pool(&e.dev.ctx);
        crate::elog!(
            "LTX-2.5: the GPU's memory was full: the heads attended in {} parts",
            next.1
        );
        self.split.set(*next);
        true
    }

    /// The velocity of the carried latents `x` ([values]) at `sigma`, of which each latent frame has as much as
    /// is made `anew` (all of it without).
    pub fn velocity(&self, e: &Engine, x: &Tensor, sigma: f32, anew: Option<&Anew>) -> Result<Tensor> {
        self.velocity_traced(e, x, sigma, anew, None)
    }

    #[doc(hidden)]
    pub fn velocity_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        anew: Option<&Anew>,
        mut trace: Trace,
    ) -> Result<Tensor> {
        let (m, v) = (self.m, &self.v);
        ensure!(
            x.dt == DType::F32 && x.numel() == v.values(),
            "LTX-2.5's latents are {:?}, expected {} values",
            x.shape,
            v.values()
        );
        if let Some(a) = anew {
            ensure!(
                a.video.len() == v.all_frames() && a.sound.len() == v.sound,
                "{} and {} parts made anew for {} and {} latent frames",
                a.video.len(),
                a.sound.len(),
                v.all_frames(),
                v.sound
            );
        }
        let (sigmas, per, top) = Anew::sigmas(anew.map_or(&[1.0], |a| &a.video), sigma, v.h * v.w);
        let (heard, heard_per, heard_top) = Anew::sigmas(anew.map_or(&[1.0], |a| &a.sound), sigma, 1);

        let ws = (m.stream_linears().chain(m.blocks.iter().flat_map(Block::linears))).flat_map(Lin::weights);
        let _pass = m.res.stream(&e.weights, ws.collect())?;
        let stream = _pass.is_some();
        let given = |s: &'_ Stream, sigmas: &[f32], per: i32, top: f32, other: f32| -> Result<[Ada; 5]> {
            let ada = |t: Tensor, per: i32| Ada { t, per };
            let [end, own] = s.ada.run(e, sigmas)?;
            let [_, prompt] = s.prompt.run(e, &[top])?;
            let [_, cross] = s.cross.run(e, sigmas)?;
            let [_, gate] = s.gate.run(e, &[other])?;
            Ok([
                ada(own, per),
                ada(prompt, i32::MAX),
                ada(cross, per),
                ada(gate, i32::MAX),
                ada(end, per),
            ])
        };
        let [ada, prompt, cross, gate, end] = given(&m.video, &sigmas, per, top, heard_top)?;
        let gv = Given {
            ada,
            prompt,
            cross,
            gate,
            end,
            text: &self.prompt.video,
            rope: &self.video,
            cross_rope: &self.video_cross,
        };
        let [ada, prompt, cross, gate, end] = given(&m.sound, &heard, heard_per, heard_top, top)?;
        let ga = Given {
            ada,
            prompt,
            cross,
            gate,
            end,
            text: &self.prompt.sound,
            rope: &self.sound,
            cross_rope: &self.sound,
        };
        if stream {
            done(e, m.stream_linears())?;
        }

        // the rows: the video's cells' channels, the sound's channels' bins
        let flat = x.reshape([x.numel()])?;
        let (nv, na) = (v.video_values(), v.sound_values());
        let project = |rows: &Tensor, (w, b): &(Tensor, Tensor)| -> Result<Tensor> {
            let y = ops::matmul(e, rows, w, Precision::F32)?;
            add_row(e, &y, b)?;
            Ok(y)
        };
        let xv = project(&transpose(e, &flat.slice0(0, nv)?, CH, v.rows())?, &m.video.first)?;
        let xa = project(&sound_rows(e, &flat.slice0(nv, na)?, v.sound, false)?, &m.sound.first)?;
        add_row(e, &xv.slice0(0, v.h * v.w)?, &m.first_frame)?;

        for (i, b) in m.blocks.iter().enumerate() {
            b.run(e, [&xv, &xa], [&gv, &ga], m.attention, self.split.get())?;
            if stream {
                done(e, b.linears())?;
            }
            if let Some((at, got)) = trace.as_mut()
                && at.contains(&i)
            {
                // (the rows are written in place: copies)
                let copy = |x: &Tensor| -> Result<Tensor> {
                    let c = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
                    ops::copy_cols(e, x, &c, 0)?;
                    Ok(c)
                };
                got.push((i, copy(&xv)?, copy(&xa)?));
            }
        }

        let out = Tensor::alloc(&e.dev, DType::F32, [v.values()])?;
        let last = |s: &Stream, g: &Given, x: &Tensor| -> Result<Tensor> {
            let m = (slot(&s.table, 0, &g.end, 0), slot(&s.table, 1, &g.end, 0));
            let want = Want {
                m: Some(m),
                int8: false,
                gates: false,
            };
            let [(h, _)] = norm(e, x, None, Norm::Layer, [want])?;
            project(&h.a, &s.last)
        };
        transpose_into(e, &last(&m.video, &gv, &xv)?, v.rows(), CH, &out.slice0(0, nv)?)?;
        sound_rows_into(e, &last(&m.sound, &ga, &xa)?, v.sound, true, &out.slice0(nv, na)?)?;
        Ok(out)
    }
}

/// x ([rows, cols], in any shape) as [cols, rows].
fn transpose(e: &Engine, x: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    let o = Tensor::alloc(&e.dev, DType::F32, [cols, rows])?;
    transpose_into(e, x, rows, cols, &o)?;
    Ok(o)
}

fn transpose_into(e: &Engine, x: &Tensor, rows: usize, cols: usize, o: &Tensor) -> Result<()> {
    ensure!(
        x.numel() == rows * cols && o.numel() == rows * cols,
        "{:?} is not {rows} x {cols}",
        x.shape
    );
    let (xp, op, r, c, n) = (x.ptr(), o.ptr(), rows as i64, cols as i64, x.numel() as i64);
    launch(
        &e.dev,
        &kernel(e, "ltx_transpose")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&r), arg(&c), arg(&n)],
    )
}

/// The sound's latent [8, t, 16] as rows [t, 128].
fn sound_rows(e: &Engine, x: &Tensor, t: usize, back: bool) -> Result<Tensor> {
    let o = Tensor::alloc(&e.dev, DType::F32, [t, SOUND_CH * SOUND_BINS])?;
    sound_rows_into(e, x, t, back, &o)?;
    Ok(o)
}

fn sound_rows_into(e: &Engine, x: &Tensor, t: usize, back: bool, o: &Tensor) -> Result<()> {
    let d = SOUND_CH * SOUND_BINS;
    ensure!(
        x.numel() == t * d && o.numel() == t * d,
        "{:?} is not {t} x {d}",
        x.shape
    );
    let (xp, op, ti, bins) = (x.ptr(), o.ptr(), t as i64, SOUND_BINS as i32);
    let (di, back, n) = (d as i32, back as i32, x.numel() as i64);
    launch(
        &e.dev,
        &kernel(e, "ltx_sound")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&ti), arg(&bins), arg(&di), arg(&back), arg(&n)],
    )
}

/// Reads a checkpoint's layers under a common prefix.
struct Loader<'a> {
    e: &'a Engine,
    ck: &'a Checkpoint,
    res: Residency,
    root: String,
}

impl Loader<'_> {
    fn vector(&self, name: &str, len: usize) -> Result<Tensor> {
        let t = small(self.e, self.ck, &format!("{}{name}", self.root))?;
        ensure!(t.numel() == len, "{name}: {} values, expected {len}", t.numel());
        Ok(t)
    }

    fn table(&self, name: &str, rows: usize, d: usize) -> Result<Tensor> {
        self.vector(name, rows * d)
    }

    fn linear(&self, name: &str, n: Option<usize>, k: usize, product: Product) -> Result<Lin> {
        let pre = format!("{}{name}", self.root);
        let w = Linear::load(self.e, self.ck, &pre, self.res, &ALL, product, WHO)?;
        let n = n.unwrap_or(w.dims()[0]);
        w.expect(n, k, name)?;
        let bias = (self.ck.tensors.contains_key(&format!("{pre}.bias")))
            .then(|| self.vector(&format!("{name}.bias"), n))
            .transpose()?;
        Ok(Lin { w, bias, loras: vec![] })
    }

    /// A small linear, multiplied in F32: its weight [n, k] and bias.
    fn plain(&self, name: &str, n: Option<usize>, k: usize) -> Result<(Tensor, Tensor)> {
        let w = small(self.e, self.ck, &format!("{}{name}.weight", self.root))?;
        let n = n.unwrap_or(w.numel() / k);
        ensure!(w.numel() == n * k, "{name}: {} weights, expected {n} x {k}", w.numel());
        Ok((w.reshape([n, k])?, self.vector(&format!("{name}.bias"), n)?))
    }

    fn adaln(&self, name: &str, k: usize, d: usize) -> Result<Adaln> {
        let emb = format!("{name}.emb.timestep_embedder");
        Ok(Adaln {
            first: self.plain(&format!("{emb}.linear_1"), Some(d), SINES)?,
            second: self.linear(&format!("{emb}.linear_2"), Some(d), d, Product::Bf16)?,
            out: self.linear(&format!("{name}.linear"), Some(k * d), d, Product::Bf16)?,
        })
    }

    /// An attention of rows `d` wide to rows `ctx` wide, its heads `inner` wide together.
    fn attn(&self, name: &str, d: usize, ctx: usize, inner: usize) -> Result<Attn> {
        let at = |n: &str| format!("{name}.{n}");
        let lin = |n: &str, o: usize, k: usize| self.linear(&at(n), Some(o), k, Product::Native);
        let (gate, gate_bias) = self.plain(&at("to_gate_logits"), None, d)?;
        let heads = gate_bias.numel();
        let hd = inner / heads.max(1);
        ensure!(
            heads * hd == inner && (hd == 64 || hd == 128),
            "{name}: {heads} heads over {inner} values"
        );
        let a = Attn {
            q: lin("to_q", inner, d)?,
            k: lin("to_k", inner, ctx)?,
            v: lin("to_v", inner, ctx)?,
            o: lin("to_out.0", d, inner)?,
            q_norm: self.vector(&at("q_norm.weight"), inner)?,
            k_norm: self.vector(&at("k_norm.weight"), inner)?,
            gate: ops::cast(self.e, &gate, DType::BF16)?,
            gate_bias,
            heads,
            hd,
        };
        ensure!(
            [&a.q, &a.k, &a.v].iter().all(|l| l.bias.is_some()),
            "{name}: no biases on its queries, keys and values"
        );
        Ok(a)
    }

    fn mlp(&self, name: &str, d: usize) -> Result<Mlp> {
        let up = self.linear(&format!("{name}.net.0.proj"), None, d, Product::Native)?;
        let k = up.w.dims()[0];
        let down = self.linear(&format!("{name}.net.2"), Some(d), k, Product::Native)?;
        Ok(Mlp { up, down })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The latents of a video and where they lie in time: the first frame is one picture and the others 8, a guide is
    /// one at its own frame, and the sound's first latent frame is a quarter as long as the others.
    #[test]
    fn latents_lie_where_their_frames_are() {
        let mut v = Video::of(1280, 704, 121, 24.0);
        assert_eq!((v.frames, v.h, v.w, v.sound), (16, 22, 40, 126));
        assert_eq!(v.values(), 128 * (16 * 22 * 40 + 126));
        v.guides = vec![120];
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        let t = v.times();
        assert_eq!(t.len(), 17);
        assert!(near(t[0], 0.5 / 24.0) && near(t[1], 5.0 / 24.0) && near(t[15], 117.0 / 24.0));
        assert!(near(t[16], 120.5 / 24.0));
        let s = v.sound_times();
        assert!(near(s[0], 0.005) && near(s[1], 0.03) && near(s[2], 0.07));
    }

    /// Registers fill a prompt up to 1024 rows, and a longer one to a whole set of them.
    #[test]
    fn registers_fill_a_prompt_up() {
        assert_eq!(prompt_rows(1, 128), 1024);
        assert_eq!(prompt_rows(1024, 128), 1024);
        assert_eq!(prompt_rows(1025, 128), 1152);
    }
}
