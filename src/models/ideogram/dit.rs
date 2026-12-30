//! Ideogram 4.6's diffusion model (a single-stream DiT on FLUX.2's latents, 34 blocks of 4608, 18 heads of 256).
//!
//! One sequence of [text, references, image] tokens:
//! - the text: the text encoder's 13 tapped layers ([tokens, 13 x 4096], interleaved so that each hidden unit's 13
//!   layers sit together), RMSNorm (eps 1e-6), `llm_cond_proj`;
//! - each reference picture: its latent as 4 x 4 patches of the unpacked latent (512 values a token, one token per
//!   32 x 32 pixels), `ref_latent_proj`;
//! - the image: each cell of the packed latent ([128, h / 16, w / 16]) a token of its 2 x 2 patch, element
//!   (patch row * 2 + patch column) * 32 + channel, `input_proj`.
//!
//! Every token adds row 1 of `embed_image_indicator` if it is the image's (row 0 otherwise) and row 1 of
//! `reference_latent_indicator` if it is a reference's (row 0 otherwise).
//!
//! A block (AdaLN without shifts: each block's `adaln_modulation` of the timestep's vector gives scale and gate for
//! attention and for the MLP, the gates through tanh):
//! `x += tanh(g_attn) * attention_norm2(attn(attention_norm1(x) * (1 + s_attn)))`, the same for the SwiGLU MLP
//! (`w2(silu(w1 h) * w3 h)`) with the ffn norms. Every norm is an RMSNorm with a weight, eps 1e-5. Attention: q, k and
//! v (one linear `qkv`, or `to_q`, `to_k`, `to_v` apart), q and k RMSNormed per head, rotate-half RoPE with theta 5e6
//! over 128 frequencies, each frequency on one of three position axes (H for j < 60 with j % 3 == 1, W for j < 60
//! with j % 3 == 2, T otherwise); no mask. Positions: text token i at (i, i, i); the references as grids one after
//! another past the text; image cell (r, c) at (65536, 65536 + r, 65536 + c).
//!
//! The timestep: t = 1 - sigma (the model's time runs from noise, 0, to the image, 1), 1e4 t in a sinusoidal
//! embedding of 4608 ([sin, cos]), `t_embedding`'s MLP, then silu(`adaln_proj`) (512 values) for every modulation.
//! The last layer: `linear(LayerNorm(x) * (1 + adaln_modulation(silu(a))))` on the image's tokens. The model predicts
//! the velocity from noise to the image; the engine's velocity is its negation (denoised = x - sigma * out).
//!
//! The latent is normalized by Ideogram's own statistics, not the VAE's: `to_model` and `from_model` change a FLUX.2
//! latent's normalization to the model's and back.
//!
//! Following the authors' description and code (ideogram-oss/ideogram4.6, Apache-2.0; see CREDITS).

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, Step, bf16_mm};
use crate::ops::{self, AttnMode, AttnOpts, OutLayout};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

use super::stats::{FLUX2_MEAN, FLUX2_VAR, IDEOGRAM_MEAN, IDEOGRAM_VAR};

pub(crate) static IDEOGRAM: KernelSource = KernelSource {
    name: "ideogram",
    src: include_str!("../../../kernels/ideogram.cu"),
    no_fma: false,
};

/// the packed latent's channels (FLUX.2's 32 x 2 x 2)
pub const CH: usize = 128;
/// a reference token's values (32 channels x 4 x 4)
const REF_CH: usize = 512;
const HD: usize = 256;
const EPS: f32 = 1e-5;
const TEXT_EPS: f32 = 1e-6;
const FINAL_EPS: f32 = 1e-6;
const THETA: f32 = 5e6;
/// frequencies below this are spread over the H and W axes (3 x 20)
const SPATIAL: usize = 60;
const IMAGE_OFFSET: f32 = 65536.0;
const ADA: usize = 512;
/// The text encoder's tapped layers and their width.
pub const TAPS: usize = 13;
pub const TXT_DIM: usize = 4096;
/// The most text tokens and reference tokens the model takes.
pub const MAX_TEXT: usize = 2048;
pub const MAX_REF_TOKENS: usize = 20480;
/// The latent statistics' epsilon (sqrt(variance + eps)).
const BN_EPS: f32 = 1e-4;

fn kfn(e: &Engine, name: &str) -> Result<cudarc::driver::CudaFunction> {
    e.dev.function(&IDEOGRAM, name)
}

fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Linear> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, "Ideogram 4.6")
}

/// A file's small tensor of `len` values, F32 on the GPU.
fn values(e: &Engine, ck: &Checkpoint, name: &str, len: usize) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    ensure!(
        v.len() == len,
        "Ideogram 4.6: {name} has {} values, expected {len}",
        v.len()
    );
    Tensor::from_f32(&e.dev, [len], &v)
}

/// y[r][c] += b[c]
fn add_bias(e: &Engine, y: &Tensor, b: &Tensor) -> Result<()> {
    let [_, d] = y.shape.dims2("Ideogram 4.6 bias")?;
    ensure!(
        d == b.numel(),
        "Ideogram 4.6: a bias of {} for {:?}",
        b.numel(),
        y.shape
    );
    let (yp, bp, di, n) = (y.ptr(), b.ptr(), d as i32, y.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "ig_bias")?,
        (blocks_for(y.numel()), 1, 1),
        256,
        0,
        &mut [arg(&yp), arg(&bp), arg(&di), arg(&n)],
    )
}

/// A LoRA's side product on a linear (`Dit::with_lora`): A [r, k] and B [n, r], the LoRA's scale folded into B, bf16,
/// on the GPU while the model is. (Not parked and streamed with the blocks: a block's dozen small fetches cost far
/// more than their bytes, 0.7 s a step on an RTX 4070, where the LoRA's whole size is a few hundred MB.)
#[derive(Clone)]
struct Side {
    a: Tensor,
    b: Tensor,
}

/// The rows a side product takes at a time: its input's bf16 copy (and the SwiGLU it multiplies) stays small.
const SIDE_ROWS: usize = 2048;

/// What a side product multiplies: the linear's input, or (the MLP's down projection, whose input its fused product
/// never writes out) the SwiGLU of the gate and up projections, made a chunk of rows at a time.
enum SideIn<'a> {
    X(&'a Tensor),
    SwiGlu { gate: &'a Tensor, up: &'a Tensor },
}

/// y += (x A^T) B^T for each of a linear's `sides`, for each (sides, y) of `outs` (linears that share the input `x`),
/// `SIDE_ROWS` rows at a time: x rounded to bf16 once a chunk for them all, each product summed in F32, the second
/// added into y as it is computed.
fn add_sides(e: &Engine, outs: &[(&[Side], &Tensor)], x: SideIn) -> Result<()> {
    if outs.iter().all(|(s, _)| s.is_empty()) {
        return Ok(());
    }
    let n = outs[0].1.shape.dims2("Ideogram 4.6 side product")?[0];
    for r0 in (0..n).step_by(SIDE_ROWS) {
        let m = SIDE_ROWS.min(n - r0);
        let xb = match &x {
            SideIn::X(x) => ops::cast(e, &x.slice0(r0, m)?, DType::BF16)?,
            SideIn::SwiGlu { gate, up } => {
                let [_, k] = gate.shape.dims2("Ideogram 4.6 SwiGLU")?;
                let o = Tensor::alloc(&e.dev, DType::BF16, [m, k])?;
                let (g, u) = (gate.slice0(r0, m)?, up.slice0(r0, m)?);
                let (gp, up_, op, nn) = (g.ptr(), u.ptr(), o.ptr(), (m * k) as u64);
                launch(
                    &e.dev,
                    &kfn(e, "ig_swiglu_bf16")?,
                    (blocks_for(m * k), 1, 1),
                    256,
                    0,
                    &mut [arg(&gp), arg(&up_), arg(&op), arg(&nn)],
                )?;
                o
            }
        };
        for (sides, y) in outs {
            let yr = y.slice0(r0, m)?;
            for s in *sides {
                let t = ops::matmul(e, &xb, &s.a, ops::Precision::F32)?;
                ops::matmul_acc_bf16(e, &ops::cast(e, &t, DType::BF16)?, &s.b, &yr)?;
            }
        }
    }
    Ok(())
}

/// A small linear with a bias, kept on the GPU as the file stores it (bf16 or F32), and the side products of the
/// LoRAs applied to it.
#[derive(Clone)]
struct Biased {
    w: Weight,
    b: Tensor,
    sides: Vec<Side>,
}

impl Biased {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, n: usize, k: usize) -> Result<Biased> {
        let w = e.weights.load(ck, &format!("{pre}.weight"), Convert::None)?;
        ensure!(
            w.shape.0 == [n, k],
            "Ideogram 4.6: {pre}.weight is {:?}, where the model has {n} outputs of {k} inputs",
            w.shape
        );
        Ok(Biased {
            w,
            b: values(e, ck, &format!("{pre}.bias"), n)?,
            sides: vec![],
        })
    }

    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let y = bf16_mm(e, x, &self.w)?;
        add_sides(e, &[(&self.sides, &y)], SideIn::X(x))?;
        add_bias(e, &y, &self.b)?;
        Ok(y)
    }
}

/// Attention's q, k and v: one linear ([q; k; v] by rows), or three.
#[derive(Clone)]
enum Qkv {
    Fused(Linear),
    Split(Box<[Linear; 3]>),
}

/// A block's linears, as a LoRA names them (`Dit::with_lora`), for their side products.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Part {
    /// q, k and v (a fused qkv's, or each of three apart: `Q`, `K`, `V`)
    Qkv,
    Q,
    K,
    V,
    O,
    W1,
    W2,
    W3,
    Ada,
}

#[derive(Clone)]
struct Block {
    qkv: Qkv,
    o: Linear,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    /// [4 d] of the timestep's 512: scale and gate for attention, scale and gate for the MLP
    ada: Linear,
    ada_b: Tensor,
    norm_q: Tensor,
    norm_k: Tensor,
    attn_norm1: Tensor,
    attn_norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    /// the LoRAs' side products, by linear
    sides: std::collections::BTreeMap<Part, Vec<Side>>,
}

impl Block {
    fn sides(&self, p: Part) -> &[Side] {
        self.sides.get(&p).map_or(&[], Vec::as_slice)
    }

    /// Its linears' weights, in the order the forward uses them.
    fn weights(&self) -> Vec<Weight> {
        self.lins().into_iter().flat_map(|l| l.weights()).collect()
    }

    fn load(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency, d: usize) -> Result<Block> {
        let lin = |n: &str| load_lin(e, ck, &format!("{pre}.{n}"), res);
        let has = |n: &str| ck.tensors.contains_key(&format!("{pre}.{n}.weight"));
        let qkv = if has("attention.qkv") {
            Qkv::Fused(lin("attention.qkv")?)
        } else {
            Qkv::Split(Box::new([
                lin("attention.to_q")?,
                lin("attention.to_k")?,
                lin("attention.to_v")?,
            ]))
        };
        let o = if has("attention.o") {
            lin("attention.o")?
        } else {
            lin("attention.to_out.0")?
        };
        let norm = |n: &str, len: usize| values(e, ck, &format!("{pre}.{n}.weight"), len);
        let b = Block {
            qkv,
            o,
            w1: lin("feed_forward.w1")?,
            w2: lin("feed_forward.w2")?,
            w3: lin("feed_forward.w3")?,
            ada: lin("adaln_modulation")?,
            ada_b: values(e, ck, &format!("{pre}.adaln_modulation.bias"), 4 * d)?,
            norm_q: norm("attention.norm_q", HD)?,
            norm_k: norm("attention.norm_k", HD)?,
            attn_norm1: norm("attention_norm1", d)?,
            attn_norm2: norm("attention_norm2", d)?,
            ffn_norm1: norm("ffn_norm1", d)?,
            ffn_norm2: norm("ffn_norm2", d)?,
            sides: Default::default(),
        };
        let what = |n: &str| format!("Ideogram 4.6: {pre}.{n}");
        match &b.qkv {
            Qkv::Fused(l) => l.expect(3 * d, d, &what("attention.qkv"))?,
            Qkv::Split(ls) => {
                for (l, n) in ls.iter().zip(["to_q", "to_k", "to_v"]) {
                    l.expect(d, d, &what(&format!("attention.{n}")))?;
                }
            }
        }
        let f = b.w1.dims()[0];
        b.o.expect(d, d, &what("attention.o"))?;
        b.w1.expect(f, d, &what("feed_forward.w1"))?;
        b.w3.expect(f, d, &what("feed_forward.w3"))?;
        b.w2.expect(d, f, &what("feed_forward.w2"))?;
        b.ada.expect(4 * d, ADA, &what("adaln_modulation"))?;
        Ok(b)
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v: Vec<&Linear> = vec![&self.ada];
        match &self.qkv {
            Qkv::Fused(l) => v.push(l),
            Qkv::Split(ls) => v.extend(ls.iter()),
        }
        v.extend([&self.o, &self.w1, &self.w3, &self.w2]);
        v
    }
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    blocks: Vec<Block>,
    llm_norm: Tensor,
    llm_proj: Linear,
    llm_proj_b: Tensor,
    llm_sides: Vec<Side>,
    input_proj: Biased,
    ref_proj: Biased,
    t_in: Biased,
    t_out: Biased,
    adaln_proj: Biased,
    final_linear: Biased,
    final_ada: Biased,
    /// the indicator rows each kind of token adds: [text, reference, image], d each
    indicators: [Tensor; 3],
    res: Residence,
    attn: Option<AttnMode>,
}

/// The model's conditioning for a sampling run, worked out once: the text's and the references' tokens (projected,
/// indicators added) and the references' grids (in 4 x 4 latent patches).
pub struct Cond {
    txt: Tensor,
    refs: Option<Tensor>,
    grids: Vec<(usize, usize)>,
}

impl Cond {
    pub fn text_tokens(&self) -> usize {
        self.txt.shape.0[0]
    }

    pub fn ref_tokens(&self) -> usize {
        self.grids.iter().map(|(h, w)| h * w).sum()
    }
}

/// Each token's position (t, h, w): text token i at (i, i, i); each reference (its grid gh x gw) one past where the
/// last one ended (the first right after the text): cell (r, c) at (s, s + r, s + c) for its start s, the next start
/// s + max(gh, gw); image cell (r, c) at (65536, 65536 + r, 65536 + c).
pub fn positions(txt: usize, grids: &[(usize, usize)], h: usize, w: usize) -> Vec<[f32; 3]> {
    let mut p: Vec<[f32; 3]> = (0..txt).map(|i| [i as f32; 3]).collect();
    // (the authors' layout: each grid from (offset, offset, offset), all moved so that the first starts at the text's
    // end)
    let mut refs = vec![];
    let mut next = 0usize;
    for &(gh, gw) in grids {
        let off = next + 1;
        for r in 0..gh {
            for c in 0..gw {
                refs.push([off, off + r, off + c]);
            }
        }
        next = off + gh.max(gw);
    }
    if let Some(min) = refs.iter().flat_map(|q| q.iter().copied()).min() {
        p.extend(refs.iter().map(|q| q.map(|v| (v - min + txt) as f32)));
    }
    for r in 0..h {
        for c in 0..w {
            p.push([IMAGE_OFFSET, IMAGE_OFFSET + r as f32, IMAGE_OFFSET + c as f32]);
        }
    }
    p
}

/// The RoPE table for `pos`: per token 128 (cos, sin) pairs, frequency j = theta^(-2j / 256) (in f32) times the
/// position on its axis (in f32), cos and sin in f64 rounded to f32.
pub fn rope_table(pos: &[[f32; 3]]) -> Vec<f32> {
    let inv: Vec<f32> = (0..HD / 2)
        .map(|j| 1.0 / crate::fma::powf32(THETA, (2 * j) as f32 / HD as f32))
        .collect();
    let mut t = Vec::with_capacity(pos.len() * HD);
    for p in pos {
        for (j, f) in inv.iter().enumerate() {
            let axis = if j < SPATIAL && j % 3 != 0 { j % 3 } else { 0 };
            let a = (p[axis] * f) as f64;
            t.push(a.cos() as f32);
            t.push(a.sin() as f32);
        }
    }
    t
}

/// The timestep's sinusoidal embedding: 1e4 t in [sin, cos] of `dim` values, frequency i exp(-ln(1e4) i / (dim/2 - 1)).
fn time_embedding(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let step = -((1e4f64).ln() / (half - 1) as f64) as f32;
    let ts = 1e4f32 * t;
    let args: Vec<f32> = (0..half).map(|i| ts * crate::fma::expf32(i as f32 * step)).collect();
    let mut v: Vec<f32> = args.iter().map(|a| (*a as f64).sin() as f32).collect();
    v.extend(args.iter().map(|a| (*a as f64).cos() as f32));
    v
}

/// x = x * a[c] + b[c] for each channel c of a [128, h, w] latent.
fn affine(e: &Engine, x: &Tensor, a: &[f32], b: &[f32]) -> Result<Tensor> {
    let [c, h, w] = x.shape.dims3("latent")?;
    ensure!(
        c == CH && x.dt == DType::F32,
        "Ideogram 4.6: latent {:?} {:?}, expected F32 [{CH}, h, w]",
        x.dt,
        x.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
    ops::copy_cols(e, &x.reshape([c, h * w])?, &o.reshape([c, h * w])?, 0)?;
    let (at, bt) = (Tensor::from_f32(&e.dev, [CH], a)?, Tensor::from_f32(&e.dev, [CH], b)?);
    let (op, ap, bp, plane, n) = (o.ptr(), at.ptr(), bt.ptr(), (h * w) as u64, o.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "ig_affine")?,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [arg(&op), arg(&ap), arg(&bp), arg(&plane), arg(&n)],
    )?;
    Ok(o)
}

/// The per-channel map from a FLUX.2 latent (normalized by FLUX.2's statistics) to the model's: x * a + b.
fn to_model_map() -> (Vec<f32>, Vec<f32>) {
    (0..CH)
        .map(|c| {
            let (sf, si) = ((FLUX2_VAR[c] + BN_EPS).sqrt(), (IDEOGRAM_VAR[c] + BN_EPS).sqrt());
            (sf / si, (FLUX2_MEAN[c] - IDEOGRAM_MEAN[c]) / si)
        })
        .unzip()
}

/// A FLUX.2 latent ([128, h, w], as the FLUX.2 VAE encodes) normalized as the model takes it.
pub fn to_model(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let (a, b) = to_model_map();
    affine(e, x, &a, &b)
}

/// A latent of the model's back to FLUX.2's normalization (as the FLUX.2 VAE decodes).
pub fn from_model(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let (a, b) = to_model_map();
    let inv: Vec<f32> = a.iter().map(|a| 1.0 / a).collect();
    let shift: Vec<f32> = a.iter().zip(&b).map(|(a, b)| -b / a).collect();
    affine(e, x, &inv, &shift)
}

/// A velocity of the model's latent in FLUX.2's normalization (each channel scaled; a velocity has no offset).
pub fn velocity_from_model(e: &Engine, v: &Tensor) -> Result<Tensor> {
    let (a, _) = to_model_map();
    let inv: Vec<f32> = a.iter().map(|a| 1.0 / a).collect();
    affine(e, v, &inv, &[0.0; CH])
}

impl Dit {
    /// Opens the checkpoint: the blocks' weights (and the text projection's) with residency `res` (`Park`: streamed a
    /// block at a time unless made resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let iw = ck.get("input_proj.weight")?.shape.clone();
        ensure!(
            iw.len() == 2 && iw[1] == CH,
            "Ideogram 4.6: input_proj takes {:?}, expected {CH}",
            iw
        );
        let d = iw[0];
        ensure!(
            d > 0 && d % HD == 0,
            "Ideogram 4.6: width {d} is not whole heads of {HD}"
        );
        let count = (0..)
            .take_while(|i| ck.tensors.contains_key(&format!("layers.{i}.attention_norm1.weight")))
            .count();
        ensure!(count > 0, "Ideogram 4.6: no blocks");
        let blocks = (0..count)
            .map(|i| Block::load(e, &ck, &format!("layers.{i}"), res, d))
            .collect::<Result<Vec<_>>>()?;
        let llm_proj = load_lin(e, &ck, "llm_cond_proj", res)?;
        llm_proj.expect(d, TAPS * TXT_DIM, "Ideogram 4.6: llm_cond_proj")?;
        let rows = |name: &str| -> Result<Vec<f32>> {
            let v = ck.read_f32(name)?;
            ensure!(
                v.len() == 2 * d,
                "Ideogram 4.6: {name} has {} values, expected 2 x {d}",
                v.len()
            );
            Ok(v)
        };
        let (img, refi) = (
            rows("embed_image_indicator.weight")?,
            rows("reference_latent_indicator.weight")?,
        );
        let ind = |i: usize, r: usize| -> Result<Tensor> {
            let v: Vec<f32> = (0..d).map(|c| img[i * d + c] + refi[r * d + c]).collect();
            Tensor::from_f32(&e.dev, [d], &v)
        };
        Ok(Dit {
            d,
            blocks,
            llm_norm: values(e, &ck, "llm_cond_norm.weight", TAPS * TXT_DIM)?,
            llm_proj,
            llm_proj_b: values(e, &ck, "llm_cond_proj.bias", d)?,
            llm_sides: vec![],
            input_proj: Biased::load(e, &ck, "input_proj", d, CH)?,
            ref_proj: Biased::load(e, &ck, "ref_latent_proj", d, REF_CH)?,
            t_in: Biased::load(e, &ck, "t_embedding.mlp_in", d, d)?,
            t_out: Biased::load(e, &ck, "t_embedding.mlp_out", d, d)?,
            adaln_proj: Biased::load(e, &ck, "adaln_proj", ADA, d)?,
            final_linear: Biased::load(e, &ck, "final_layer.linear", CH, d)?,
            final_ada: Biased::load(e, &ck, "final_layer.adaln_modulation", d, ADA)?,
            indicators: [ind(0, 0)?, ind(0, 1)?, ind(1, 0)?],
            res: Residence::new(res),
            attn: None,
        })
    }

    /// The modules a LoRA may name, by the checkpoint's names (each block's `attention.qkv`, `attention.o`,
    /// `feed_forward.w1`, `.w2`, `.w3` and `adaln_modulation`, and the small linears) and diffusers' for attention
    /// (`attention.to_q`, `.to_k`, `.to_v`: rows of the block's qkv; `attention.to_out.0`).
    fn lora_modules(&self) -> Vec<crate::models::lora::Module> {
        let d = self.d;
        let mut v = vec![];
        let mut one = |name: String, target: String, n: usize, k: usize| v.push((name, target, 0, n, n, k));
        for (i, b) in self.blocks.iter().enumerate() {
            let at = |n: &str| format!("layers.{i}.{n}");
            let f = b.w1.dims()[0];
            one(at("attention.qkv"), at("attention.qkv"), 3 * d, d);
            one(at("attention.o"), at("attention.o"), d, d);
            one(at("attention.to_out.0"), at("attention.o"), d, d);
            one(at("feed_forward.w1"), at("feed_forward.w1"), f, d);
            one(at("feed_forward.w3"), at("feed_forward.w3"), f, d);
            one(at("feed_forward.w2"), at("feed_forward.w2"), d, f);
            one(at("adaln_modulation"), at("adaln_modulation"), 4 * d, ADA);
        }
        for (name, n, k) in [
            ("llm_cond_proj", d, TAPS * TXT_DIM),
            ("input_proj", d, CH),
            ("ref_latent_proj", d, REF_CH),
            ("t_embedding.mlp_in", d, d),
            ("t_embedding.mlp_out", d, d),
            ("adaln_proj", ADA, d),
            ("final_layer.linear", CH, d),
            ("final_layer.adaln_modulation", d, ADA),
        ] {
            one(name.into(), name.into(), n, k);
        }
        for (i, _) in self.blocks.iter().enumerate() {
            for (j, n) in ["to_q", "to_k", "to_v"].iter().enumerate() {
                let t = format!("layers.{i}.attention.qkv");
                v.push((format!("layers.{i}.attention.{n}"), t, j * d, d, 3 * d, d));
            }
        }
        v
    }

    /// This model with a LoRA file at `strength` (a new model; this one is unchanged, and the two share its weights):
    /// each patched linear gains a side product, its output plus x A^T B^T times the LoRA's scale (A and B in bf16,
    /// the products summed in F32), rather than a merge, so the file's weights (an int8 file's calibrated rounding
    /// with them) stay as they are and the LoRA costs its own size, on the GPU. LoRAs stack. The model must have been loaded
    /// parked (`Residency::Park`), as the engine loads it.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32) -> Result<Dit> {
        use crate::models::moss::lora::Patch;
        ensure!(self.res.parked(), "Ideogram 4.6: a LoRA applies to a parked model");
        let f = crate::models::lora::read_modules(
            path.as_ref(),
            strength,
            &self.lora_modules(),
            &[],
            "Ideogram 4.6's layers",
        )?;
        let d = self.d;
        let mut m = Dit {
            res: Residence::new(Residency::Park),
            ..self.clone()
        };
        // (A [r, k] and B [n, r] as bf16, on the GPU)
        let side = |a: &[f32], b: &[f32], r: usize, n: usize, k: usize| -> Result<Side> {
            let bf = |v: &[f32], shape: [usize; 2]| ops::cast(e, &Tensor::from_f32(&e.dev, shape, v)?, DType::BF16);
            Ok(Side {
                a: bf(a, [r, k])?,
                b: bf(b, [n, r])?,
            })
        };
        // rows `row0..row0 + rows` of a patch's B, with the ranks that touch them
        let rows_of = |p: &Patch, row0: usize, rows: usize| -> (Vec<f32>, Vec<f32>, usize) {
            let keep: Vec<usize> = (0..p.r)
                .filter(|&c| (row0..row0 + rows).any(|q| p.b[q * p.r + c] != 0.0))
                .collect();
            let a = keep
                .iter()
                .flat_map(|&c| p.a[c * p.k..(c + 1) * p.k].iter().copied())
                .collect();
            let b = (row0..row0 + rows)
                .flat_map(|q| keep.iter().map(move |&c| (q, c)))
                .map(|(q, c)| p.b[q * p.r + c])
                .collect();
            (a, b, keep.len())
        };
        for (target, p) in &f.patches {
            let small = match target.as_str() {
                "llm_cond_proj" => Some(&mut m.llm_sides),
                "input_proj" => Some(&mut m.input_proj.sides),
                "ref_latent_proj" => Some(&mut m.ref_proj.sides),
                "t_embedding.mlp_in" => Some(&mut m.t_in.sides),
                "t_embedding.mlp_out" => Some(&mut m.t_out.sides),
                "adaln_proj" => Some(&mut m.adaln_proj.sides),
                "final_layer.linear" => Some(&mut m.final_linear.sides),
                "final_layer.adaln_modulation" => Some(&mut m.final_ada.sides),
                _ => None,
            };
            if let Some(s) = small {
                s.push(side(&p.a, &p.b, p.r, p.n, p.k)?);
                continue;
            }
            let bad = || crate::Error::Checkpoint(format!("LoRA target {target}: not a layer of Ideogram 4.6"));
            let (i, lin) = target
                .strip_prefix("layers.")
                .and_then(|r| r.split_once('.'))
                .ok_or_else(bad)?;
            let b = i
                .parse::<usize>()
                .ok()
                .and_then(|i| m.blocks.get_mut(i))
                .ok_or_else(bad)?;
            let part = match lin {
                "attention.qkv" => Part::Qkv,
                "attention.o" => Part::O,
                "feed_forward.w1" => Part::W1,
                "feed_forward.w2" => Part::W2,
                "feed_forward.w3" => Part::W3,
                "adaln_modulation" => Part::Ada,
                _ => return Err(bad()),
            };
            if part == Part::Qkv && matches!(b.qkv, Qkv::Split(_)) {
                // (a model with q, k and v apart: each takes its rows of the patch)
                for (j, part) in [Part::Q, Part::K, Part::V].into_iter().enumerate() {
                    let (a, bb, r) = rows_of(p, j * d, d);
                    if r > 0 {
                        b.sides.entry(part).or_default().push(side(&a, &bb, r, d, p.k)?);
                    }
                }
                continue;
            }
            b.sides.entry(part).or_default().push(side(&p.a, &p.b, p.r, p.n, p.k)?);
        }
        Ok(m)
    }

    /// This model with attention `mode` (at heads of 256 P V always runs in FP16, so both int8 modes take only S = Q K^T
    /// in int8).
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    fn block_weights(&self) -> Vec<Weight> {
        self.blocks.iter().flat_map(|b| b.weights()).collect()
    }

    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        let mut ws = self.llm_proj.weights();
        ws.extend(self.block_weights());
        self.res.make_resident(&e.weights, ws).map(|_| ())
    }

    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// The conditioning for a run: `ctx` the text encoder's output ([tokens, 13 x 4096] F32, its taps side by side),
    /// `refs` the reference pictures' latents ([128, h, w] F32 each, sides even, normalized as the model takes them).
    pub fn condition(&self, e: &Engine, ctx: &Tensor, refs: &[Tensor]) -> Result<Cond> {
        let dev = &e.dev;
        let [nt, cw] = ctx.shape.dims2("text states")?;
        ensure!(
            nt > 0 && cw == TAPS * TXT_DIM && ctx.dt == DType::F32,
            "Ideogram 4.6: text states {:?} {:?}, expected F32 [tokens, {}] (the text encoder's {TAPS} layers)",
            ctx.dt,
            ctx.shape,
            TAPS * TXT_DIM
        );
        ensure!(
            nt <= MAX_TEXT,
            "Ideogram 4.6: the prompt is {nt} tokens, at most {MAX_TEXT} are taken"
        );
        // the text: interleaved, normed, projected
        let inter = Tensor::alloc(dev, DType::F32, [nt, cw])?;
        {
            let (xp, op, taps, width, n) = (
                ctx.ptr(),
                inter.ptr(),
                TAPS as i32,
                TXT_DIM as i32,
                inter.numel() as u64,
            );
            launch(
                dev,
                &kfn(e, "ig_interleave")?,
                (blocks_for(inter.numel()), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&op), arg(&taps), arg(&width), arg(&n)],
            )?;
        }
        let normed = norm_scale(e, &inter, &self.llm_norm, None, TEXT_EPS)?;
        drop(inter);
        let txt = {
            let ws = self.llm_proj.weights();
            let _pass = self.res.stream(&e.weights, ws.clone())?;
            let t = self.llm_proj.mm(e, &normed)?;
            add_sides(e, &[(&self.llm_sides, &t)], SideIn::X(&normed))?;
            if _pass.is_some() {
                for w in ws {
                    e.weights.drop_gpu(&w)?;
                }
            }
            t
        };
        add_bias(e, &txt, &self.llm_proj_b)?;
        add_bias(e, &txt, &self.indicators[0])?;
        // the references: 4 x 4 patches, projected
        let mut grids = vec![];
        let mut toks = vec![];
        for r in refs {
            let [c, h, w] = r.shape.dims3("reference latent")?;
            ensure!(
                c == CH && r.dt == DType::F32 && h % 2 == 0 && w % 2 == 0 && h > 0 && w > 0,
                "Ideogram 4.6: a reference latent of {:?} {:?}, expected F32 [{CH}, h, w] with h and w even",
                r.dt,
                r.shape
            );
            let (gh, gw) = (h / 2, w / 2);
            let t = Tensor::alloc(dev, DType::F32, [gh * gw, REF_CH])?;
            let (xp, op, hi, wi) = (r.ptr(), t.ptr(), h as i32, w as i32);
            launch(
                dev,
                &kfn(e, "ig_ref_tokens")?,
                (blocks_for(t.numel()), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&op), arg(&hi), arg(&wi)],
            )?;
            grids.push((gh, gw));
            toks.push(t);
        }
        let nr: usize = grids.iter().map(|(h, w)| h * w).sum();
        ensure!(
            nr <= MAX_REF_TOKENS,
            "Ideogram 4.6: the references make {nr} tokens (one per 32 x 32 pixels), at most {MAX_REF_TOKENS} are taken"
        );
        let refs = if toks.is_empty() {
            None
        } else {
            let all = Tensor::alloc(dev, DType::F32, [nr, REF_CH])?;
            let mut at = 0;
            for t in &toks {
                let n = t.shape.0[0];
                ops::copy_cols(e, t, &all.slice0(at, n)?, 0)?;
                at += n;
            }
            let p = self.ref_proj.mm(e, &all)?;
            add_bias(e, &p, &self.indicators[1])?;
            Some(p)
        };
        Ok(Cond { txt, refs, grids })
    }

    /// The model's output for latent `x` ([128, h, w] F32, normalized as the model takes it) at `sigma`: the
    /// velocity as the engine takes it (denoised = x - sigma * out).
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, c: &Cond) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, c, &mut |_, _| Ok(()))
    }

    /// `forward`, `trace` seeing stages by the checkpoint's module names (t_embedding, adaln_proj, layers.i for the
    /// first and last, final_layer: the model's own velocity on the image's tokens).
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        c: &Cond,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [ch, h, w] = x.shape.dims3("latent")?;
        ensure!(
            ch == CH && x.dt == DType::F32,
            "Ideogram 4.6: latent {:?} {:?}, expected F32 [{CH}, h, w]",
            x.dt,
            x.shape
        );
        let d = self.d;
        let (nt, nr, ni) = (c.text_tokens(), c.ref_tokens(), h * w);
        let n = nt + nr + ni;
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

        // the timestep
        let t = 1.0 - sigma;
        let temb = Tensor::from_f32(dev, [1, d], &time_embedding(t, d))?;
        let tc = self.t_out.mm(e, &ops::silu(e, &self.t_in.mm(e, &temb)?)?)?;
        trace("t_embedding", &tc)?;
        let ada = ops::silu(e, &self.adaln_proj.mm(e, &tc)?)?;
        trace("adaln_proj", &ada)?;

        // [text, references, image]
        let toks = Tensor::alloc(dev, DType::F32, [ni, CH])?;
        {
            let (xp, op, hi, wi) = (x.ptr(), toks.ptr(), h as i32, w as i32);
            launch(
                dev,
                &kfn(e, "ig_tokens")?,
                (blocks_for(toks.numel()), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&op), arg(&hi), arg(&wi)],
            )?;
        }
        let img = self.input_proj.mm(e, &toks)?;
        add_bias(e, &img, &self.indicators[2])?;
        let mut x = Tensor::alloc(dev, DType::F32, [n, d])?;
        ops::copy_cols(e, &c.txt, &x.slice0(0, nt)?, 0)?;
        if let Some(r) = &c.refs {
            ops::copy_cols(e, r, &x.slice0(nt, nr)?, 0)?;
        }
        ops::copy_cols(e, &img, &x.slice0(nt + nr, ni)?, 0)?;
        drop((toks, img));
        let pe = Tensor::from_f32(dev, [n, HD / 2, 2], &rope_table(&positions(nt, &c.grids, h, w)))?;

        let prof = std::env::var_os("PIXELAGO_DIT_PROFILE").is_some();
        let mut walls = (0.0, 0.0);
        for (i, b) in self.blocks.iter().enumerate() {
            x = if prof {
                // (a development measure: the block as it runs, its weights fetched as the pass fetches them; then
                // again on a copy of its input, the weights on the GPU now, timed op by op; the first's answer kept)
                let xin = Tensor::alloc(dev, DType::F32, x.shape.clone())?;
                ops::copy_cols(e, &x, &xin, 0)?;
                dev.synchronize()?;
                let t0 = std::time::Instant::now();
                let y = self.block(e, b, x, &ada, &pe, opts, false)?;
                dev.synchronize()?;
                walls.0 += t0.elapsed().as_secs_f64() * 1e3;
                let t1 = std::time::Instant::now();
                dit_prof::on(true);
                drop(self.block(e, b, xin, &ada, &pe, opts, false)?);
                dit_prof::on(false);
                dev.synchronize()?;
                walls.1 += t1.elapsed().as_secs_f64() * 1e3;
                if stream {
                    for w in b.weights() {
                        e.weights.drop_gpu(&w)?;
                    }
                }
                y
            } else {
                self.block(e, b, x, &ada, &pe, opts, stream)?
            };
            if i == 0 || i + 1 == self.blocks.len() {
                trace(&format!("layers.{i}"), &x)?;
            }
        }

        if prof {
            crate::elog!(
                "dit profile: {n} tokens ({nt} text, {ni} image), {} blocks: as run {:.0} ms, again with the weights on the GPU {:.0} ms ({}), {}",
                self.blocks.len(),
                walls.0,
                walls.1,
                dit_prof::take(),
                crate::weights::fetch_times()
            );
        }
        // the last layer, on the image's rows
        let sc = self.final_ada.mm(e, &ops::silu(e, &ada)?)?;
        let hn = Tensor::alloc(dev, DType::F32, [ni, d])?;
        {
            let xi = x.slice0(nt + nr, ni)?;
            let (xp, sp, op, di) = (xi.ptr(), sc.ptr(), hn.ptr(), d as i32);
            launch(
                dev,
                &kfn(e, "ig_layer_norm_scale")?,
                (ni as u32, 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&sp), arg(&op), arg(&di), arg(&FINAL_EPS)],
            )?;
        }
        let out = self.final_linear.mm(e, &hn)?;
        trace("final_layer", &out)?;
        let o = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
        let (tp, op, hi, wi, off) = (out.ptr(), o.ptr(), h as i32, w as i32, 0i32);
        launch(
            dev,
            &kfn(e, "ig_untokens")?,
            (blocks_for(o.numel()), 1, 1),
            256,
            0,
            &mut [arg(&tp), arg(&op), arg(&hi), arg(&wi), arg(&off)],
        )?;
        Ok(o)
    }

    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        e: &Engine,
        b: &Block,
        x: Tensor,
        ada: &Tensor,
        pe: &Tensor,
        opts: AttnOpts,
        stream: bool,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let d = self.d;
        let [n, _] = x.shape.dims2("Ideogram 4.6 block")?;
        let heads = d / HD;
        dit_prof::lap(e, 99);
        let m = b.ada.mm(e, ada)?;
        add_sides(e, &[(b.sides(Part::Ada), &m)], SideIn::X(ada))?;
        add_bias(e, &m, &b.ada_b)?;
        let m = m.reshape([4 * d])?;
        dit_prof::lap(e, 0);
        let part = |i: usize| m.slice0(i * d, d);

        // attention
        let hn = norm_scale(e, &x, &b.attn_norm1, Some(&part(0)?), EPS)?;
        dit_prof::lap(e, 1);
        let (q, k, v) = match &b.qkv {
            Qkv::Fused(l) => {
                let y = l.mm(e, &hn)?;
                add_sides(e, &[(b.sides(Part::Qkv), &y)], SideIn::X(&hn))?;
                let ld = 3 * d;
                (
                    to_heads(e, &y, ld, 0, Some(&b.norm_q), Some(pe), heads, n)?,
                    to_heads(e, &y, ld, d, Some(&b.norm_k), Some(pe), heads, n)?,
                    to_heads(e, &y, ld, 2 * d, None, None, heads, n)?,
                )
            }
            Qkv::Split(ls) => {
                let [lq, lk, lv] = &**ls;
                let (yq, yk, yv) = (lq.mm(e, &hn)?, lk.mm(e, &hn)?, lv.mm(e, &hn)?);
                add_sides(
                    e,
                    &[
                        (b.sides(Part::Q), &yq),
                        (b.sides(Part::K), &yk),
                        (b.sides(Part::V), &yv),
                    ],
                    SideIn::X(&hn),
                )?;
                (
                    to_heads(e, &yq, d, 0, Some(&b.norm_q), Some(pe), heads, n)?,
                    to_heads(e, &yk, d, 0, Some(&b.norm_k), Some(pe), heads, n)?,
                    to_heads(e, &yv, d, 0, None, None, heads, n)?,
                )
            }
        };
        drop(hn);
        dit_prof::lap(e, 2);
        let o = Tensor::alloc(dev, DType::F32, [n, d])?;
        ops::attention_into(e, &q, &k, &v, &o, OutLayout::rows(heads, HD), opts)?;
        drop((q, k, v));
        dit_prof::lap(e, 3);
        let y = b.o.mm(e, &o)?;
        add_sides(e, &[(b.sides(Part::O), &y)], SideIn::X(&o))?;
        drop(o);
        dit_prof::lap(e, 4);
        gated_norm_add(e, &x, &y, &b.attn_norm2, &part(1)?)?;
        // MLP
        let hn = norm_scale(e, &x, &b.ffn_norm1, Some(&part(2)?), EPS)?;
        dit_prof::lap(e, 1);
        let up = b.w3.mm(e, &hn)?;
        let g = b.w1.mm(e, &hn)?;
        add_sides(e, &[(b.sides(Part::W3), &up), (b.sides(Part::W1), &g)], SideIn::X(&hn))?;
        dit_prof::lap(e, 5);
        let y = b.w2.mm_step(e, &g, Step::SwiGlu { up: &up })?;
        add_sides(e, &[(b.sides(Part::W2), &y)], SideIn::SwiGlu { gate: &g, up: &up })?;
        drop((hn, up, g));
        dit_prof::lap(e, 6);
        gated_norm_add(e, &x, &y, &b.ffn_norm2, &part(3)?)?;
        dit_prof::lap(e, 1);
        if stream {
            for w in b.weights() {
                e.weights.drop_gpu(&w)?;
            }
        }
        Ok(x)
    }
}

/// RMSNorm(x) * w, then * (1 + scale) when given, into a new tensor.
fn norm_scale(e: &Engine, x: &Tensor, w: &Tensor, scale: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    let [rows, d] = x.shape.dims2("Ideogram 4.6 norm")?;
    ensure!(w.numel() == d, "Ideogram 4.6: a norm of {} for rows of {d}", w.numel());
    let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
    let null = 0u64;
    let (xp, wp, sp, op, di) = (x.ptr(), w.ptr(), scale.map_or(null, |s| s.ptr()), o.ptr(), d as i32);
    launch(
        &e.dev,
        &kfn(e, "ig_norm_scale")?,
        (rows as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&wp), arg(&sp), arg(&op), arg(&di), arg(&eps)],
    )?;
    Ok(o)
}

/// x += tanh(gate) * RMSNorm(y) * w
fn gated_norm_add(e: &Engine, x: &Tensor, y: &Tensor, w: &Tensor, gate: &Tensor) -> Result<()> {
    let [rows, d] = x.shape.dims2("Ideogram 4.6 residual")?;
    ensure!(
        y.shape == x.shape,
        "Ideogram 4.6: a residual of {:?} for {:?}",
        y.shape,
        x.shape
    );
    let (xp, yp, wp, gp, di) = (x.ptr(), y.ptr(), w.ptr(), gate.ptr(), d as i32);
    launch(
        &e.dev,
        &kfn(e, "ig_gated_norm_add")?,
        (rows as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&yp), arg(&wp), arg(&gp), arg(&di), arg(&EPS)],
    )
}

/// Heads ([heads, rows, 256]) from a projection's rows (`ld` values a row, the heads from column `col`), each normed
/// by `w` and rotated by `pe` ([rows, 128, 2]) when given.
#[allow(clippy::too_many_arguments)]
fn to_heads(
    e: &Engine,
    src: &Tensor,
    ld: usize,
    col: usize,
    w: Option<&Tensor>,
    pe: Option<&Tensor>,
    heads: usize,
    rows: usize,
) -> Result<Tensor> {
    ensure!(
        src.shape.0 == [rows, ld] && col + heads * HD <= ld,
        "Ideogram 4.6: {:?} as {rows} rows of {heads} heads from column {col}",
        src.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [heads, rows, HD])?;
    let null = 0u64;
    let (sp, ldi, ci, op, ti) = (src.ptr(), ld as i64, col as i32, o.ptr(), rows as i32);
    let wp = w.map_or(null, |w| w.ptr());
    let pp = pe.map_or(null, |p| p.ptr());
    launch(
        &e.dev,
        &kfn(e, "ig_heads")?,
        (rows as u32, heads as u32, 1),
        HD as u32,
        0,
        &mut [
            arg(&sp),
            arg(&ldi),
            arg(&ci),
            arg(&wp),
            arg(&pp),
            arg(&op),
            arg(&ti),
            arg(&EPS),
        ],
    )?;
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The positions of a prompt, two references and the image follow the layout: text on the diagonal, each
    /// reference's grid one past the previous one's longer side, the first right after the text, the image far off.
    #[test]
    fn positions_follow_the_layout() {
        let p = positions(3, &[(2, 3), (1, 1)], 2, 2);
        assert_eq!(p.len(), 3 + 6 + 1 + 4);
        assert_eq!(&p[..3], &[[0.0; 3], [1.0; 3], [2.0; 3]]);
        // the first reference from (3, 3, 3); its grid is 2 x 3, so the next starts 1 + 3 past it
        assert_eq!(p[3], [3.0, 3.0, 3.0]);
        assert_eq!(p[8], [3.0, 4.0, 5.0]);
        assert_eq!(p[9], [7.0, 7.0, 7.0]);
        assert_eq!(p[10], [65536.0, 65536.0, 65536.0]);
        assert_eq!(p[13], [65536.0, 65537.0, 65537.0]);
    }

    /// The latent statistics' maps are each other's inverse.
    #[test]
    fn the_latent_maps_invert() {
        let (a, b) = to_model_map();
        for c in 0..CH {
            let x = 0.37f32;
            let y = x * a[c] + b[c];
            assert!(((y - b[c]) / a[c] - x).abs() < 1e-5, "channel {c}");
        }
    }

    /// The statistics are the files' (when the files are there): FLUX.2's VAE and Ideogram's release VAE reordered.
    #[test]
    #[ignore]
    fn the_statistics_are_the_files() {
        let models = crate::testing::models();
        let ck = Checkpoint::open(models.join("vae/flux2-vae.safetensors")).unwrap();
        assert_eq!(ck.read_f32("bn.running_mean").unwrap(), FLUX2_MEAN.to_vec());
        assert_eq!(ck.read_f32("bn.running_var").unwrap(), FLUX2_VAR.to_vec());
    }
}

/// The DiT profile's op timings (`PIXELAGO_DIT_PROFILE`, a development measure): each lap waits for the GPU and adds
/// the time since the last to its op, while on.
mod dit_prof {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    const NAMES: [&str; 7] = [
        "adaLN",
        "norms and adds",
        "qkv and its heads",
        "attention",
        "out projection",
        "MLP gate and up",
        "MLP down (SwiGLU)",
    ];
    static ON: AtomicBool = AtomicBool::new(false);
    static US: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    thread_local! {
        static T: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    }

    pub fn on(v: bool) {
        ON.store(v, Relaxed);
    }

    /// Op `i`'s time since the last lap (99: none, a start).
    pub fn lap(e: &crate::Engine, i: usize) {
        if !ON.load(Relaxed) {
            return;
        }
        let _ = e.dev.synchronize();
        let now = std::time::Instant::now();
        if let Some(t) = T.with(|c| c.replace(Some(now)))
            && i < 7
        {
            US[i].fetch_add((now - t).as_micros() as u64, Relaxed);
        }
    }

    pub fn take() -> String {
        NAMES
            .iter()
            .zip(&US)
            .map(|(n, u)| format!("{n} {:.0}", u.swap(0, Relaxed) as f64 / 1e3))
            .collect::<Vec<_>>()
            .join(", ")
    }
}
