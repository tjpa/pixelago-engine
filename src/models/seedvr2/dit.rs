//! SeedVR2's diffusion model (NaDiT, 3B and 7B): a picture's latent restored with the latent itself as the condition.
//!
//! Its input is the noisy latent ([16, h, w]) beside the condition ([17, h, w]: the picture's latent and a channel of
//! ones), as 2x2 patch tokens of 132 values (element (py * 2 + px) * 33 + channel) embedded by `vid_in`. Its text is
//! fixed: the checkpoint's `positive_conditioning` (58 tokens of 5120) through `txt_in`. The timestep (sigma * 1000, as
//! [sin, cos] of 256) goes through `emb_in` (three linears, SiLU between) to one modulation for every block: per
//! channel, for attention and for the MLP, a shift, a scale and a gate, to which each block adds its own.
//!
//! A block runs the image (vid) and the text (txt) side by side, each with its own weights in the first blocks
//! (`.vid.`, `.txt.`) and shared ones after (`.all.`): `x += gate * attn(norm(x) * scale + shift)`, then the same for
//! the MLP (the 3B's SwiGLU, the 7B's tanh GELU with biases); the norm is an RMSNorm without a weight (eps 1e-5).
//! Attention is windowed: the image's tokens are cut into windows about a ninth of 45 x 80 tokens (the 720p frame)
//! across, scaled to the picture's aspect, the odd blocks' windows shifted by half a window; each window attends over
//! its own tokens followed by the text's, and the text's output is the mean of its windows'. q and k are RMSNormed per
//! head (128), then rotated on adjacent pairs: the 3B by positions within the window (time, row, column: 21 frequencies
//! each, theta 10000), the image's time position after the text (58), the text's tokens at (p, p, p); the 7B the image
//! only, by positions spread over -1..1 across the window (10 frequencies each, from pi to 128 pi). The 3B's last block
//! leaves the text unmodulated (it is not used after it). The 3B ends in an RMSNorm (with a weight) modulated by the
//! attention's shift and scale plus its own; then `vid_out` to 2x2 patches of 16. The output is the velocity: the
//! denoised latent is x - sigma * out.
//!
//! Every linear goes through the shared linear (models::linear), in any format it reads (fp16 files rounded to bf16);
//! the blocks' weights may be parked and streamed a block at a time.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::fma::{cosf32, expf32, powf32, sinf32};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, Step, small};
use crate::ops::{self, AttnMode, AttnOpts, OutLayout};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residence, Residency, Weight};

pub(crate) static SEEDVR2: KernelSource = KernelSource {
    name: "seedvr2",
    src: include_str!("../../../kernels/seedvr2.cu"),
    no_fma: false,
};

const HD: usize = 128;
/// latent channels
pub const CH: usize = 16;
const EPS: f32 = 1e-5;
const T_DIM: usize = 256;
/// the text's width at the input
const TXT_IN: usize = 5120;
/// the frame the windows are sized for (45 x 80 tokens: 720p) and the windows across it (rows, columns)
const REF_AREA: f64 = 45.0 * 80.0;
const WINDOWS: usize = 3;
/// the 7B's width
const WIDE_7B: usize = 3072;

fn kfn(e: &Engine, name: &str) -> Result<cudarc::driver::CudaFunction> {
    e.dev.function(&SEEDVR2, name)
}

fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Linear> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, "SeedVR2")
}

/// A file's vector of `len` values, F32 on the GPU.
fn values(e: &Engine, ck: &Checkpoint, name: &str, len: usize) -> Result<Tensor> {
    let t = small(e, ck, name)?;
    ensure!(
        t.numel() == len,
        "SeedVR2: {name} has {} values, expected {len}",
        t.numel()
    );
    Ok(t)
}

/// A linear with a bias.
#[derive(Clone)]
struct Biased {
    w: Linear,
    b: Tensor,
}

impl Biased {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency, n: usize, k: usize) -> Result<Biased> {
        let w = load_lin(e, ck, pre, res)?;
        w.expect(n, k, &format!("SeedVR2: {pre}"))?;
        Ok(Biased {
            w,
            b: values(e, ck, &format!("{pre}.bias"), n)?,
        })
    }

    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let y = self.w.mm(e, x)?;
        add_bias(e, &y, &self.b)?;
        Ok(y)
    }
}

/// The MLP: the 3B's SwiGLU (`down(silu(gate x) * up x)`, no biases) or the 7B's tanh GELU (with biases).
#[derive(Clone)]
enum Mlp {
    SwiGlu { gate: Linear, up: Linear, down: Linear },
    Gelu { inp: Biased, out: Biased },
}

impl Mlp {
    fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        match self {
            Mlp::SwiGlu { gate, up, down } => {
                let u = up.mm(e, x)?;
                down.mm_step(e, &gate.mm(e, x)?, Step::SwiGlu { up: &u })
            }
            Mlp::Gelu { inp, out } => {
                let h = inp.mm(e, x)?;
                unary(e, "sv_gelu_tanh", &h)?;
                out.mm(e, &h)
            }
        }
    }

    fn lins(&self) -> Vec<&Linear> {
        match self {
            Mlp::SwiGlu { gate, up, down } => vec![gate, up, down],
            Mlp::Gelu { inp, out } => vec![&inp.w, &out.w],
        }
    }
}

/// One branch's weights in a block (the image's, the text's, or both's when shared).
#[derive(Clone)]
struct Branch {
    qkv: Linear,
    out: Biased,
    qn: Tensor,
    kn: Tensor,
    mlp: Mlp,
    /// the block's own modulation: attention's shift, scale, gate, then the MLP's
    ada: [Tensor; 6],
}

impl Branch {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, b: &str, res: Residency, d: usize) -> Result<Branch> {
        let lin = |n: &str| load_lin(e, ck, &format!("{pre}.{n}.{b}"), res);
        let qkv = lin("attn.proj_qkv")?;
        qkv.expect(3 * d, d, &format!("SeedVR2: {pre}.attn.proj_qkv.{b}"))?;
        let gate = format!("{pre}.mlp.{b}.proj_in_gate");
        let mlp = if ck.tensors.contains_key(&format!("{gate}.weight")) {
            let gate = load_lin(e, ck, &gate, res)?;
            let f = gate.dims()[0];
            let (up, down) = (
                load_lin(e, ck, &format!("{pre}.mlp.{b}.proj_in"), res)?,
                load_lin(e, ck, &format!("{pre}.mlp.{b}.proj_out"), res)?,
            );
            gate.expect(f, d, &format!("SeedVR2: {pre}.mlp.{b}.proj_in_gate"))?;
            up.expect(f, d, &format!("SeedVR2: {pre}.mlp.{b}.proj_in"))?;
            down.expect(d, f, &format!("SeedVR2: {pre}.mlp.{b}.proj_out"))?;
            Mlp::SwiGlu { gate, up, down }
        } else {
            let f = crate::models::linear::dims_of(ck, &format!("{pre}.mlp.{b}.proj_in"))?[0];
            Mlp::Gelu {
                inp: Biased::load(e, ck, &format!("{pre}.mlp.{b}.proj_in"), res, f, d)?,
                out: Biased::load(e, ck, &format!("{pre}.mlp.{b}.proj_out"), res, d, f)?,
            }
        };
        let ada = |n: &str| values(e, ck, &format!("{pre}.ada.{b}.{n}"), d);
        Ok(Branch {
            qkv,
            out: Biased::load(e, ck, &format!("{pre}.attn.proj_out.{b}"), res, d, d)?,
            qn: values(e, ck, &format!("{pre}.attn.norm_q.{b}.weight"), HD)?,
            kn: values(e, ck, &format!("{pre}.attn.norm_k.{b}.weight"), HD)?,
            mlp,
            ada: [
                ada("attn_shift")?,
                ada("attn_scale")?,
                ada("attn_gate")?,
                ada("mlp_shift")?,
                ada("mlp_scale")?,
                ada("mlp_gate")?,
            ],
        })
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![&self.qkv, &self.out.w];
        v.extend(self.mlp.lins());
        v
    }
}

#[derive(Clone)]
struct Block {
    vid: Branch,
    /// the text's own weights (None: shared with the image's)
    txt: Option<Branch>,
    /// the 3B's last block: the text normed but not modulated, and no MLP for it
    last: bool,
}

impl Block {
    fn txt(&self) -> &Branch {
        self.txt.as_ref().unwrap_or(&self.vid)
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = self.vid.lins();
        if let Some(t) = &self.txt {
            v.extend(t.lins());
        }
        v
    }
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    heads: usize,
    /// the 7B (its RoPE on the image only, spread over each window)
    wide: bool,
    blocks: Vec<Block>,
    vid_in: Biased,
    txt_in: Biased,
    emb_in: [Biased; 3],
    vid_out: Biased,
    /// the 3B's last norm: its weight, and its own shift and scale
    out_norm: Option<(Tensor, Tensor, Tensor)>,
    /// the fixed texts the checkpoint carries, positive and negative ([58, 5120] and [64, 5120] F32)
    texts: [Tensor; 2],
    res: Residence,
    attn: Option<AttnMode>,
}

/// The windows of an h x w grid of tokens (one frame), each (row from, row to, column from, column to), in the order
/// they are cut: column by column, row by row within. The windows are sized on the frame scaled to 45 x 80 tokens'
/// area and cut WINDOWS x WINDOWS there; `shifted` moves them by half a window (where a side has more than one).
pub fn windows(h: usize, w: usize, shifted: bool) -> Vec<(usize, usize, usize, usize)> {
    let scale = (REF_AREA / (h * w) as f64).sqrt();
    let (rh, rw) = (round_even(h as f64 * scale), round_even(w as f64 * scale));
    let (wh, ww) = (rh.div_ceil(WINDOWS).max(1), rw.div_ceil(WINDOWS).max(1));
    let axis = |len: usize, win: usize| -> Vec<(usize, usize)> {
        if !shifted {
            return (0..len.div_ceil(win))
                .map(|i| (i * win, ((i + 1) * win).min(len)))
                .filter(|(a, b)| b > a)
                .collect();
        }
        let s = if win < len { 0.5 } else { 0.0 };
        let n = if s > 0.0 {
            ((len as f64 - s) / win as f64).ceil() as usize + 1
        } else {
            1
        };
        (0..n)
            .map(|i| {
                let a = (((i as f64 - s) * win as f64) as i64).max(0) as usize;
                let b = ((((i as f64 - s + 1.0) * win as f64) as i64).max(0) as usize).min(len);
                (a, b)
            })
            .filter(|(a, b)| b > a)
            .collect()
    };
    let (rows, cols) = (axis(h, wh), axis(w, ww));
    let mut v = vec![];
    for &(c0, c1) in &cols {
        for &(r0, r1) in &rows {
            v.push((r0, r1, c0, c1));
        }
    }
    v
}

/// Python's round(): to the nearest, ties to even.
fn round_even(x: f64) -> usize {
    let r = x.round();
    let r = if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    };
    r.max(0.0) as usize
}

/// torch.linspace(a, b, n) in f32: the first half counted up from a, the rest down from b.
fn linspace(a: f32, b: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f32;
    (0..n)
        .map(|i| {
            if i < n / 2 {
                a + step * i as f32
            } else {
                b - step * (n - 1 - i) as f32
            }
        })
        .collect()
}

/// A run of windows of the same length: their rows' tokens (image token, or -1 - l for text token l) and RoPE.
struct Run {
    g: usize,
    rows: usize,
    nv: usize,
    idx: Tensor,
    rope: Tensor,
}

/// The attention layout of a pass for one way of cutting windows: its runs, and how many windows in all.
struct Layout {
    runs: Vec<Run>,
    windows: usize,
}

impl Dit {
    /// Opens the checkpoint: the blocks' weights with residency `res` (`Park`: streamed a block at a time unless made
    /// resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let vw = ck.get("vid_in.proj.weight")?.shape.clone();
        ensure!(
            vw.len() == 2 && vw[1] == 4 * (2 * CH + 1),
            "SeedVR2: vid_in takes {:?}, expected {}",
            vw,
            4 * (2 * CH + 1)
        );
        let d = vw[0];
        ensure!(d > 0 && d % HD == 0, "SeedVR2: width {d} is not whole heads of {HD}");
        let n = (0..)
            .take_while(|i| {
                ["vid", "all"]
                    .iter()
                    .any(|b| ck.tensors.contains_key(&format!("blocks.{i}.attn.norm_q.{b}.weight")))
            })
            .count();
        ensure!(n > 0, "SeedVR2: no blocks");
        let wide = d == WIDE_7B;
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let pre = format!("blocks.{i}");
            let shared = ck.tensors.contains_key(&format!("{pre}.attn.norm_q.all.weight"));
            let (vid, txt) = if shared {
                (Branch::load(e, &ck, &pre, "all", res, d)?, None)
            } else {
                (
                    Branch::load(e, &ck, &pre, "vid", res, d)?,
                    Some(Branch::load(e, &ck, &pre, "txt", res, d)?),
                )
            };
            blocks.push(Block {
                vid,
                txt,
                last: !wide && i + 1 == n,
            });
        }
        let text = |name: &str| -> Result<Tensor> {
            let v = ck.read_f32(name)?;
            ensure!(v.len() % TXT_IN == 0, "SeedVR2: {name} is not rows of {TXT_IN}");
            Tensor::from_f32(&e.dev, [v.len() / TXT_IN, TXT_IN], &v)
        };
        let out_norm = if ck.tensors.contains_key("vid_out_norm.weight") {
            Some((
                values(e, &ck, "vid_out_norm.weight", d)?,
                values(e, &ck, "vid_out_ada.out_shift", d)?,
                values(e, &ck, "vid_out_ada.out_scale", d)?,
            ))
        } else {
            None
        };
        let load = Residency::Load;
        Ok(Dit {
            d,
            heads: d / HD,
            wide,
            blocks,
            vid_in: Biased::load(e, &ck, "vid_in.proj", load, d, 4 * (2 * CH + 1))?,
            txt_in: Biased::load(e, &ck, "txt_in", load, d, TXT_IN)?,
            emb_in: [
                Biased::load(e, &ck, "emb_in.proj_in", load, d, T_DIM)?,
                Biased::load(e, &ck, "emb_in.proj_hid", load, d, d)?,
                Biased::load(e, &ck, "emb_in.proj_out", load, 6 * d, d)?,
            ],
            vid_out: Biased::load(e, &ck, "vid_out.proj", load, 4 * CH, d)?,
            out_norm,
            texts: [text("positive_conditioning")?, text("negative_conditioning")?],
            res: Residence::new(res),
            attn: None,
        })
    }

    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    /// The fixed text the checkpoint carries for the prompt (`negative`: for the negative prompt).
    pub fn text(&self, negative: bool) -> Tensor {
        self.texts[negative as usize].clone()
    }

    /// Whether this is the 7B.
    pub fn is_7b(&self) -> bool {
        self.wide
    }

    /// The blocks' weights in the order a forward uses them (a stream fetches them in this order).
    fn block_weights(&self) -> Vec<Weight> {
        self.blocks
            .iter()
            .flat_map(|b| b.lins().into_iter().flat_map(|l| l.weights()))
            .collect()
    }

    /// Whether the blocks pass through the GPU a forward at a time (parked and not resident).
    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    /// Puts a parked model's block weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.block_weights()).map(|_| ())
    }

    /// Takes a resident parked model's block weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// The RoPE pairs of a window's image token at (row, column) of an (h x w) window, and of text token p: 64 (cos,
    /// sin) pairs each, the pairs past the rotated ones (1, 0).
    fn rope_rows(&self, wh: usize, ww: usize, nt: usize) -> (Vec<f32>, Vec<f32>) {
        let mut vid = Vec::with_capacity(wh * ww * 128);
        let mut txt = Vec::with_capacity(nt * 128);
        let push = |out: &mut Vec<f32>, angles: &[f32]| {
            for &a in angles {
                out.push(cosf32(a));
                out.push(sinf32(a));
            }
            for _ in angles.len()..64 {
                out.push(1.0);
                out.push(0.0);
            }
        };
        if self.wide {
            // the 7B: 10 frequencies from pi to 128 pi, positions spread over -1..1 across the window's axis
            let f: Vec<f32> = linspace(1.0, 128.0, 10)
                .into_iter()
                .map(|v| v * std::f32::consts::PI)
                .collect();
            let (pt, py, px) = (linspace(-1.0, 1.0, 1), linspace(-1.0, 1.0, wh), linspace(-1.0, 1.0, ww));
            for &y in &py {
                for &x in &px {
                    let a: Vec<f32> = [pt[0], y, x]
                        .iter()
                        .flat_map(|p| f.iter().map(move |fk| p * fk))
                        .collect();
                    push(&mut vid, &a);
                }
            }
            for _ in 0..nt {
                push(&mut txt, &[]);
            }
        } else {
            // the 3B: 21 frequencies theta^(-2k / 42), positions counted; the image's time after the text
            let f: Vec<f32> = (0..21).map(|k| 1.0 / powf32(10000.0, (2 * k) as f32 / 42.0)).collect();
            for y in 0..wh {
                for x in 0..ww {
                    let a: Vec<f32> = [nt as f32, y as f32, x as f32]
                        .iter()
                        .flat_map(|p| f.iter().map(move |fk| p * fk))
                        .collect();
                    push(&mut vid, &a);
                }
            }
            for p in 0..nt {
                let a: Vec<f32> = (0..3).flat_map(|_| f.iter().map(move |fk| p as f32 * fk)).collect();
                push(&mut txt, &a);
            }
        }
        (vid, txt)
    }

    /// A pass's attention layout for an h x w grid of tokens and nt text tokens: the windows sorted (stably) by length
    /// and taken in runs of one length, each run's rows and RoPE on the GPU.
    fn layout(&self, e: &Engine, h: usize, w: usize, nt: usize, shifted: bool) -> Result<Layout> {
        let mut wins = windows(h, w, shifted);
        let count = wins.len();
        wins.sort_by_key(|&(r0, r1, c0, c1)| (r1 - r0) * (c1 - c0));
        let mut runs = vec![];
        let mut i = 0;
        while i < wins.len() {
            let len = |k: usize| (wins[k].1 - wins[k].0) * (wins[k].3 - wins[k].2);
            let mut j = i;
            while j < wins.len() && len(j) == len(i) {
                j += 1;
            }
            let nv = len(i);
            let rows = nv + nt;
            let (mut idx, mut rope) = (
                Vec::with_capacity((j - i) * rows),
                Vec::with_capacity((j - i) * rows * 128),
            );
            for &(r0, r1, c0, c1) in &wins[i..j] {
                let (vr, tr) = self.rope_rows(r1 - r0, c1 - c0, nt);
                for r in r0..r1 {
                    for c in c0..c1 {
                        idx.push((r * w + c) as i32);
                    }
                }
                idx.extend((0..nt as i32).map(|l| -1 - l));
                rope.extend(vr);
                rope.extend(tr);
            }
            let idx_bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
            runs.push(Run {
                g: j - i,
                rows,
                nv,
                idx: Tensor::from_bytes(&e.dev, DType::I32, [idx.len()], &idx_bytes)?,
                rope: Tensor::from_f32(&e.dev, [rows * (j - i), 64, 2], &rope)?,
            });
            i = j;
        }
        Ok(Layout { runs, windows: count })
    }

    /// The model's output for latent `x` ([16, h, w] F32, h and w even) at `sigma`, conditioned on `c` (its
    /// condition, [17, h, w]: the picture's latent and a channel of ones; and its text): the velocity (denoised =
    /// x - sigma * out).
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, c: &super::Cond) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, c, &mut |_, _| Ok(()))
    }

    /// `forward`, `trace` seeing each stage's output by the checkpoint's module name (vid_in, blocks.i: the image's
    /// tokens).
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        c: &super::Cond,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let (dev, cond) = (&e.dev, &c.cond);
        let [ch, h, w] = x.shape.dims3("latent")?;
        ensure!(
            ch == CH && x.dt == DType::F32,
            "SeedVR2: latent {:?} {:?}, expected F32 [{CH}, h, w]",
            x.dt,
            x.shape
        );
        ensure!(
            cond.shape.0 == [CH + 1, h, w] && cond.dt == DType::F32,
            "SeedVR2: condition {:?} {:?}, expected F32 [{}, {h}, {w}]",
            cond.dt,
            cond.shape,
            CH + 1
        );
        ensure!(
            h % 2 == 0 && w % 2 == 0,
            "SeedVR2: a latent of {w} x {h}: its sides must be even (the image's multiples of 16)"
        );
        let d = self.d;
        let (hp, wp) = (h / 2, w / 2);
        let n = hp * wp;
        let _pass = self.res.stream(&e.weights, self.block_weights())?;
        let stream = _pass.is_some();
        let opts = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        let opts = self.attn.map_or(opts, |m| m.apply(opts));

        // the timestep's modulation: [sin, cos] of sigma * 1000
        let t = sigma * 1000.0;
        let half = T_DIM / 2;
        let mut te = vec![0f32; T_DIM];
        for i in 0..half {
            let f = expf32(-((10000f64).ln() as f32) * i as f32 / half as f32);
            te[i] = sinf32(t * f);
            te[half + i] = cosf32(t * f);
        }
        let te = Tensor::from_f32(dev, [1, T_DIM], &te)?;
        let h1 = self.emb_in[0].mm(e, &te)?;
        unary(e, "sv_silu", &h1)?;
        let h2 = self.emb_in[1].mm(e, &h1)?;
        unary(e, "sv_silu", &h2)?;
        let emb = self.emb_in[2].mm(e, &h2)?;

        // the text, and the image's tokens
        let txt = self.txt_in.mm(e, &c.text)?;
        let nt = txt.shape.0[0];
        let tokens = Tensor::alloc(dev, DType::F32, [n, 4 * (2 * CH + 1)])?;
        {
            let (xp, cp, op, hi, wi) = (x.ptr(), cond.ptr(), tokens.ptr(), h as i32, w as i32);
            launch(
                dev,
                &kfn(e, "sv_patchify")?,
                (blocks_for(tokens.numel()), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&cp), arg(&op), arg(&hi), arg(&wi)],
            )?;
        }
        let mut vid = self.vid_in.mm(e, &tokens)?;
        trace("vid_in", &vid)?;

        let layouts = [self.layout(e, hp, wp, nt, false)?, self.layout(e, hp, wp, nt, true)?];
        let mods = Tensor::alloc(dev, DType::F32, [3, d])?;
        let tmods = Tensor::alloc(dev, DType::F32, [3, d])?;
        for (i, b) in self.blocks.iter().enumerate() {
            let lay = &layouts[i % 2];
            // attention
            set_mods(e, &emb, &b.vid.ada[0..3], 0, &mods)?;
            set_mods(e, &emb, &b.txt().ada[0..3], 0, &tmods)?;
            let vin = norm_mod(e, &vid, None, Some(&mods))?;
            let tin = norm_mod(e, &txt, None, if b.last { None } else { Some(&tmods) })?;
            let (vo, to) = self.attention(e, b, vin, tin, lay, opts)?;
            gated_add(e, &vid, &b.vid.out.mm(e, &vo)?, &mods)?;
            if !b.last {
                gated_add(e, &txt, &b.txt().out.mm(e, &to)?, &tmods)?;
            }
            drop((vo, to));
            // the MLP
            set_mods(e, &emb, &b.vid.ada[3..6], 1, &mods)?;
            let vin = norm_mod(e, &vid, None, Some(&mods))?;
            gated_add(e, &vid, &b.vid.mlp.run(e, &vin)?, &mods)?;
            drop(vin);
            if !b.last && i + 1 < self.blocks.len() {
                set_mods(e, &emb, &b.txt().ada[3..6], 1, &tmods)?;
                let tin = norm_mod(e, &txt, None, Some(&tmods))?;
                let y = b.txt().mlp.run(e, &tin)?;
                gated_add(e, &txt, &y, &tmods)?;
            }
            if stream {
                for w in b.lins().into_iter().flat_map(|l| l.weights()) {
                    e.weights.drop_gpu(&w)?;
                }
            }
            trace(&format!("blocks.{i}"), &vid)?;
        }
        drop(txt);

        // the 3B's last norm, modulated by the attention's shift and scale plus its own
        if let Some((wt, shift, scale)) = &self.out_norm {
            set_mods(e, &emb, &[shift.clone(), scale.clone(), shift.clone()], 0, &mods)?;
            vid = norm_mod(e, &vid, Some(wt), Some(&mods))?;
        }
        let out = self.vid_out.mm(e, &vid)?;
        let o = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
        let (tp, op, hi, wi) = (out.ptr(), o.ptr(), h as i32, w as i32);
        launch(
            dev,
            &kfn(e, "sv_unpatchify")?,
            (blocks_for(o.numel()), 1, 1),
            256,
            0,
            &mut [arg(&tp), arg(&op), arg(&hi), arg(&wi)],
        )?;
        Ok(o)
    }

    /// A block's windowed attention: the image's ([n, d]) and the text's ([nt, d]) normed and modulated inputs to their
    /// outputs before `proj_out`.
    fn attention(
        &self,
        e: &Engine,
        b: &Block,
        vin: Tensor,
        tin: Tensor,
        lay: &Layout,
        opts: AttnOpts,
    ) -> Result<(Tensor, Tensor)> {
        let dev = &e.dev;
        let (heads, d) = (self.heads, self.d);
        let [n, _] = vin.shape.dims2("SeedVR2 image")?;
        let [nt, _] = tin.shape.dims2("SeedVR2 text")?;
        // (each of these gone as soon as nothing reads it more: for a picture of 4096 x 4096 they are gigabytes)
        let mut vq = Some(b.vid.qkv.mm(e, &vin)?);
        let tq = b.txt().qkv.mm(e, &tin)?;
        drop((vin, tin));
        let vo = Tensor::alloc(dev, DType::F32, [n, d])?;
        let to = Tensor::zeros(dev, DType::F32, [nt, d])?;
        let inv = 1.0 / lay.windows as f32;
        for (i, r) in lay.runs.iter().enumerate() {
            let qkv = Tensor::alloc(dev, DType::F32, [3, r.g * heads, r.rows, HD])?;
            if let Some(vq) = &vq {
                let (vp, tp, ip, rp, op) = (vq.ptr(), tq.ptr(), r.idx.ptr(), r.rope.ptr(), qkv.ptr());
                let (wqv, wkv, wqt, wkt) = (b.vid.qn.ptr(), b.vid.kn.ptr(), b.txt().qn.ptr(), b.txt().kn.ptr());
                let (gi, hi, ti) = (r.g as i32, heads as i32, r.rows as i32);
                launch(
                    dev,
                    &kfn(e, "sv_gather")?,
                    ((r.g * r.rows) as u32, heads as u32, 3),
                    HD as u32,
                    0,
                    &mut [
                        arg(&vp),
                        arg(&tp),
                        arg(&ip),
                        arg(&rp),
                        arg(&wqv),
                        arg(&wkv),
                        arg(&wqt),
                        arg(&wkt),
                        arg(&op),
                        arg(&gi),
                        arg(&hi),
                        arg(&ti),
                        arg(&EPS),
                    ],
                )?;
            }
            if i + 1 == lay.runs.len() {
                vq = None;
            }
            let part = |p: usize| qkv.slice0(p, 1)?.reshape([r.g * heads, r.rows, HD]);
            let o = Tensor::alloc(dev, DType::F32, [r.g * r.rows, d])?;
            let layout = OutLayout {
                row_stride: d,
                col_offset: 0,
                heads_per_group: heads,
                group_stride: if r.g == 1 { 0 } else { r.rows * d },
            };
            ops::attention_into(e, &part(0)?, &part(1)?, &part(2)?, &o, layout, opts)?;
            drop(qkv);
            let (op, ip, vp, di, total) = (o.ptr(), r.idx.ptr(), vo.ptr(), d as i32, o.numel() as u64);
            launch(
                dev,
                &kfn(e, "sv_scatter")?,
                (blocks_for(o.numel()), 1, 1),
                256,
                0,
                &mut [arg(&op), arg(&ip), arg(&vp), arg(&di), arg(&total)],
            )?;
            let (tp, gi, ti, nvi, li) = (to.ptr(), r.g as i32, r.rows as i32, r.nv as i32, nt as i32);
            launch(
                dev,
                &kfn(e, "sv_text_mean")?,
                (blocks_for(nt * d), 1, 1),
                256,
                0,
                &mut [
                    arg(&op),
                    arg(&tp),
                    arg(&gi),
                    arg(&ti),
                    arg(&nvi),
                    arg(&li),
                    arg(&di),
                    arg(&inv),
                ],
            )?;
        }
        Ok((vo, to))
    }
}

/// y[r][c] += b[c]
fn add_bias(e: &Engine, y: &Tensor, b: &Tensor) -> Result<()> {
    let [_, d] = y.shape.dims2("SeedVR2 bias")?;
    ensure!(d == b.numel(), "SeedVR2: a bias of {} for rows of {d}", b.numel());
    let (yp, bp, di, n) = (y.ptr(), b.ptr(), d as i32, y.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "sv_bias")?,
        (blocks_for(y.numel()), 1, 1),
        256,
        0,
        &mut [arg(&yp), arg(&bp), arg(&di), arg(&n)],
    )
}

/// An elementwise kernel `name` on x, in place.
fn unary(e: &Engine, name: &str, x: &Tensor) -> Result<()> {
    let (xp, n) = (x.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, name)?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&n)],
    )
}

/// mods ([3, d]) = the timestep's shift, scale and gate for `layer` (0 attention, 1 the MLP) plus `own`'s three.
fn set_mods(e: &Engine, emb: &Tensor, own: &[Tensor], layer: i32, mods: &Tensor) -> Result<()> {
    let d = mods.shape.0[1];
    let (ep, sp, cp, gp, op, di) = (
        emb.ptr(),
        own[0].ptr(),
        own[1].ptr(),
        own[2].ptr(),
        mods.ptr(),
        d as i32,
    );
    launch(
        &e.dev,
        &kfn(e, "sv_mods")?,
        (blocks_for(d), 1, 1),
        256,
        0,
        &mut [arg(&ep), arg(&sp), arg(&cp), arg(&gp), arg(&op), arg(&layer), arg(&di)],
    )
}

/// RMSNorm(x) (times `w`), then * scale + shift from `mods`, into a new tensor.
fn norm_mod(e: &Engine, x: &Tensor, w: Option<&Tensor>, mods: Option<&Tensor>) -> Result<Tensor> {
    let [rows, d] = x.shape.dims2("SeedVR2 norm")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
    let null = 0u64;
    let (xp, op, di) = (x.ptr(), o.ptr(), d as i32);
    let wp = w.map_or(null, |w| w.ptr());
    let mp = mods.map_or(null, |m| m.ptr());
    launch(
        &e.dev,
        &kfn(e, "sv_norm_mod")?,
        (rows as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&wp), arg(&mp), arg(&op), arg(&di), arg(&EPS)],
    )?;
    Ok(o)
}

/// x += y * gate (`mods`' third row)
fn gated_add(e: &Engine, x: &Tensor, y: &Tensor, mods: &Tensor) -> Result<()> {
    let [_, d] = x.shape.dims2("SeedVR2 residual")?;
    let (xp, yp, mp, di, n) = (x.ptr(), y.ptr(), mods.ptr(), d as i32, x.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "sv_gated_add")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&yp), arg(&mp), arg(&di), arg(&n)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The windows cover the grid once, in the order they are cut, for both ways of cutting.
    #[test]
    fn windows_tile_the_grid() {
        for (h, w) in [(28, 38), (128, 128), (5, 90), (1, 1), (45, 80)] {
            for shifted in [false, true] {
                let mut seen = vec![0; h * w];
                for (r0, r1, c0, c1) in windows(h, w, shifted) {
                    for r in r0..r1 {
                        for c in c0..c1 {
                            seen[r * w + c] += 1;
                        }
                    }
                }
                assert!(seen.iter().all(|&s| s == 1), "{h} x {w} shifted {shifted}");
            }
        }
    }

    /// A 720p frame's tokens (45 x 80) cut 3 x 3, and shifted into 4 x 4 (halves at the edges).
    #[test]
    fn windows_of_a_720p_frame() {
        let w = windows(45, 80, false);
        assert_eq!(w.len(), 9);
        assert_eq!(w[0], (0, 15, 0, 27));
        assert_eq!(w[1], (15, 30, 0, 27));
        let s = windows(45, 80, true);
        assert_eq!(s.len(), 16);
        assert_eq!(s[0], (0, 7, 0, 13));
        assert_eq!(s[1], (7, 22, 0, 13));
    }

    #[test]
    fn rounds_as_python() {
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(3.5), 4);
        assert_eq!(round_even(52.3), 52);
    }
}
