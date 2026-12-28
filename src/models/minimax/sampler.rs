//! The DiT, and the image model's sampler (the video model's calls: video.rs): condition_proj and the two-block token refiner (bf16 weights widened to F32), then six Euler steps of
//! the diffusion transformer (50 blocks) on the PDD sigma grid, each step ending with the final norm, adaLN and the
//! step's PDD head. A file whose blocks are all int8 convrot runs its products in int8 inside the fused kernels; one in
//! any other format the shared linear reads (bf16, fp8, NVFP4, or a mix) runs the same kernels in their F32 mode, its
//! products made by the shared linear (docs/linear-formats.md, step 3). The kernels and their parameters are chosen so
//! the latents match the model's own sampler bit for bit.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::models::linear::{ALL, Linear, Product};
use crate::models::lora::{Mat, Module, Owned, merge_plain, park, read_modules};
use crate::ops::{self, AttnMode, AttnOpts, Fx, OutLayout, Precision, bits, fx, gemm_f32_strided};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

use super::bk;

/// The real model's sizes (a file's own are read from its tensors' shapes: `Dims`).
pub const D: usize = 5376;
pub const HEADS: usize = 56;
pub const HD: usize = 128;
pub const F: usize = 14336;
/// the blocks run (at most; the file's, counted from block 0)
pub const BLOCKS: usize = 50;
pub const TXT: usize = 5120;
const EPS: f32 = 1e-5;
const NSEG: u32 = 7;
/// The PDD sigma grid, as decimal literals.
pub const SIGMAS: [&str; 7] = [
    "1.0",
    "0.9675236940383911",
    "0.8875485062599182",
    "0.75",
    "0.5327739119529724",
    "0.23200887441635132",
    "0.0",
];

const PBASE: usize = 16;

/// A checkpoint's sizes, from its tensors' shapes (the real model's are the consts above; a small one, a test's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// hidden size
    pub d: usize,
    /// attention heads, of HD
    pub heads: usize,
    /// the MLP's hidden size
    pub f: usize,
    /// the DiT blocks run: the file's (counted from block 0), at most BLOCKS
    pub blocks: usize,
    /// the text states' width (the text encoder's hidden size)
    pub txt: usize,
}

impl Dims {
    /// The sizes of the checkpoint's model, read from its shapes and its block count.
    pub fn of(ck: &Checkpoint) -> Result<Dims> {
        let shape = |name: &str| -> Result<[usize; 2]> {
            let t = ck.get(name)?;
            let s = &t.shape;
            ensure!(s.len() == 2, "{name} is {s:?}, expected 2 dimensions");
            // (an NVFP4 weight holds two values a byte)
            let packed = if t.dtype == crate::safetensors::FileDType::U8 {
                2
            } else {
                1
            };
            Ok([s[0], s[1] * packed])
        };
        let [nq, d] = shape("blocks.0.attn.qkv_proj.weight")?;
        let [_, f] = shape("blocks.0.mlp.fc2.weight")?;
        let [_, txt] = shape("condition_proj.weight")?;
        let blocks = (0..BLOCKS)
            .take_while(|b| ck.tensors.contains_key(&format!("blocks.{b}.attn.qkv_proj.weight")))
            .count();
        // the fused kernels rotate rows in chunks of 256 and sum the residual in NSEG segments; heads are of 128
        ensure!(
            d % 256 == 0 && d % NSEG as usize == 0 && f % 256 == 0 && nq % (3 * HD) == 0 && (nq / 3) % 256 == 0,
            "DiT sizes: hidden {d} (a multiple of 256 and {NSEG}), MLP {f} (of 256), qkv {nq} (3 x heads of {HD})"
        );
        Ok(Dims {
            d,
            heads: nq / (3 * HD),
            f,
            blocks,
            txt,
        })
    }

    /// q, k and v's columns
    fn nq(&self) -> usize {
        3 * self.heads * HD
    }

    /// the attention's output columns
    pub(super) fn ao(&self) -> usize {
        self.heads * HD
    }

    /// adaLN values a block: 3 rows (tags) x 6 chunks x D
    fn mb(&self) -> usize {
        18 * self.d
    }

    /// Per-block fields of P after the 16 RoPE frequencies: (tag, cells, tensor suffix).
    fn pfields(&self) -> [(&'static str, usize, &'static str); 8] {
        let (d, f) = (self.d, self.f);
        [
            ("n1", d, "norm1.weight"),
            ("n2", d, "norm2.weight"),
            ("qn", HD, "attn.q_norm.weight"),
            ("kn", HD, "attn.k_norm.weight"),
            ("sqkv", self.nq(), "attn.qkv_proj.weight_scale"),
            ("sout", d, "attn.out_proj.weight_scale"),
            ("sfc1", 2 * f, "mlp.fc1.weight_scale"),
            ("sfc2", d, "mlp.fc2.weight_scale"),
        ]
    }

    fn pfield(&self, tag: &str) -> usize {
        let mut o = 0;
        for (t, n, _) in self.pfields() {
            if t == tag {
                return o;
            }
            o += n;
        }
        unreachable!()
    }

    fn pblock(&self) -> usize {
        self.pfields().iter().map(|(_, n, _)| n).sum()
    }
}

const LIN: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

/// The DiT blocks' linears: all int8 convrot (multiplied inside the fused kernels), or read by the shared linear.
#[derive(Clone)]
enum Blocks {
    Fused(Vec<[Weight; 4]>),
    Shared(Vec<[Linear; 4]>),
}

impl Blocks {
    fn len(&self) -> usize {
        match self {
            Blocks::Fused(b) => b.len(),
            Blocks::Shared(b) => b.len(),
        }
    }

    /// Block b's parked weights.
    fn weights(&self, b: usize) -> Vec<Weight> {
        match self {
            Blocks::Fused(bs) => bs[b].to_vec(),
            Blocks::Shared(bs) => bs[b].iter().flat_map(Linear::weights).collect(),
        }
    }

    fn all(&self) -> Vec<Weight> {
        (0..self.len()).flat_map(|b| self.weights(b)).collect()
    }
}

/// A LoRA on one linear, run beside its product: `down` ([r, k]) takes the rows to its rank, `up` ([n, r]) to the
/// product's columns, both bf16. The turbo LoRAs change a weight by a hundredth of an int8 step or so, which merging
/// into int8 would round away.
#[derive(Clone)]
struct Side {
    down: Weight,
    up: Weight,
}

impl Side {
    /// Rows a side product takes at once (its widest output, 28,672 F32 values a row: 117 MB).
    const ROWS: usize = 1024;

    /// Adds the LoRA's product of the rows `x` (int8 or F32) to `c`, the linear's (int8 sums or F32).
    fn add(&self, e: &Engine, x: &Tensor, c: &Tensor) -> Result<()> {
        let [n, k] = x.shape.dims2("a LoRA's rows")?;
        let [_, m] = c.shape.dims2("a LoRA's product")?;
        let run = |name: &str, items: usize, a: &Tensor, b: &Tensor| {
            let (ap, bp, i) = (a.ptr(), b.ptr(), items as u64);
            launch(
                &e.dev,
                &e.dev.function(&super::H3V, name)?,
                (items.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &mut [arg(&ap), arg(&bp), arg(&i)],
            )
        };
        for a in (0..n).step_by(Self::ROWS) {
            let rows = Self::ROWS.min(n - a);
            let part = x.slice0(a, rows)?;
            let wide = if x.dt == DType::I8 {
                let t = Tensor::alloc(&e.dev, DType::BF16, [rows, k])?;
                run("l_wide", rows * k, &part, &t)?;
                t
            } else {
                ops::cast(e, &part, DType::BF16)?
            };
            let low = ops::matmul(e, &wide, &self.down, Precision::F32)?;
            let y = ops::matmul(e, &ops::cast(e, &low, DType::BF16)?, &self.up, Precision::F32)?;
            let add = if c.dt == DType::I32 { "l_add_i32" } else { "l_add_f32" };
            run(add, rows * m, &c.slice0(a, rows)?, &y)?;
        }
        Ok(())
    }
}

/// Whether every block's linears (those run) are int8, which the fused kernels multiply.
fn all_int8(ck: &Checkpoint, blocks: usize) -> bool {
    (0..blocks).all(|b| {
        LIN.iter().all(|l| {
            ck.tensors
                .get(&format!("blocks.{b}.{l}.weight"))
                .is_some_and(|t| t.dtype == crate::safetensors::FileDType::I8)
        })
    })
}

/// One refiner block's small tensors.
#[derive(Clone)]
struct RefinerBlock {
    n1: Tensor,
    n2: Tensor,
    qn: Tensor,
    kn: Tensor,
    w: [Weight; 4],
}

/// The audio stream's projections in and out (32 channels a row).
#[derive(Clone)]
pub(super) struct Audio {
    pub patch_w: Tensor,
    pub patch_b: Tensor,
    pub out_w: Tensor,
    pub out_b: Tensor,
}

/// Cloning shares the weights, not their residency (a clone is not resident).
#[derive(Clone)]
pub struct Sampler {
    pub(super) dims: Dims,
    /// the refiner's residency: parked ones are streamed every time (never made resident)
    refiner_res: Residence,
    /// the DiT blocks': streamed or resident
    pub(super) dit_res: Residence,
    /// the attention the DiT runs (the Attention node's choice); None: S = Q K^T in int8
    attn: Option<AttnMode>,
    cond: Weight,
    refiner: Vec<RefinerBlock>,
    blocks: Blocks,
    p: Tensor,
    adw: Tensor,
    adb: Tensor,
    pub(super) table: Vec<f32>,
    cond_b: Tensor,
    pub(super) patch_w: Tensor,
    pub(super) patch_b: Tensor,
    pub(super) fnorm: Tensor,
    pub(super) fadw: Tensor,
    pub(super) fadb: Tensor,
    pub(super) head_w: Tensor,
    pub(super) head_b: Tensor,
    /// the output heads the file stacks (the image model's six, a step's each; the video model's one)
    pub(super) heads: usize,
    /// the audio stream's projections (the video model's)
    pub(super) audio: Option<Audio>,
    rfn: Tensor,
    pub(super) zeros: Tensor,
    zeros2: Tensor,
    ones: Tensor,
    zinvf: Tensor,
    /// the LoRAs on each block's linears (none in a model as loaded)
    sides: Vec<[Vec<Side>; 4]>,
    /// what holds the LoRAs' weights
    owned: Owned,
}

fn upload(e: &Engine, ck: &Checkpoint, name: &str, n: usize) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Tensor::from_f32(&e.dev, [n], &v)
}

/// Rows of a call that share their modulation: `rows` from `start`, the first `text` of them text rows (their
/// modulation is the block's second of three), with `set`'s modulation (one a timestep) from its value `base` on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Part {
    pub start: usize,
    pub rows: usize,
    pub text: usize,
    pub set: usize,
    pub base: usize,
}

/// How a call's rows lie: their parts in order, every row's position (time, row, column), and how many rows a linear
/// takes at once (its product, 4 bytes a value, is the largest buffer: 113 KB a row).
pub(super) struct Rows {
    pub parts: Vec<Part>,
    pub pos: Vec<f32>,
    /// rows a product takes at once
    pub chunk: usize,
    /// heads attended at once: fewer hold less memory, and the product of their queries, keys and values is made
    /// again for each group
    pub heads: usize,
}

impl Rows {
    fn len(&self) -> usize {
        self.pos.len() / 3
    }

    /// The parts of rows `from .. from + n`, each cut to them.
    fn within(&self, from: usize, n: usize) -> Vec<Part> {
        self.parts
            .iter()
            .filter_map(|p| {
                let (a, b) = (p.start.max(from), (p.start + p.rows).min(from + n));
                (a < b).then(|| Part {
                    start: a,
                    rows: b - a,
                    text: (p.start + p.text).saturating_sub(a).min(b - a),
                    ..*p
                })
            })
            .collect()
    }
}

/// One call's buffers (Sampler::work).
pub(super) struct Work {
    pub rows: Rows,
    /// the rows [s, D]
    pub x: Tensor,
    /// every block's modulation, a tensor a timestep
    malls: Vec<Tensor>,
    /// the rows the next product takes: int8 (fused), or F32 (a shared linear's)
    h: Tensor,
    /// the MLP's, a chunk of rows
    m: Tensor,
    /// the row scales, then the rows' positions
    xs: Tensor,
    ps: Tensor,
    qh: Tensor,
    kh: Tensor,
    vh: Tensor,
    /// the attention's output (and the final norm's), F32
    pub act: Tensor,
}

/// The latent-preview map for MiniMax-H3's 24-channel latent: RGB = latent · factors + bias, in -1 .. 1.
const PREVIEW_FACTORS: [[f32; 3]; 24] = [
    [-0.018555, 0.024344, -0.017536],
    [0.150164, 0.137244, 0.129221],
    [0.027367, -0.050369, -0.208606],
    [-0.000793, -0.164622, -0.323161],
    [-0.048556, 0.013970, -0.074286],
    [0.011740, 0.014172, -0.006906],
    [0.061517, 0.061212, 0.110025],
    [0.035321, 0.086879, 0.110059],
    [-0.017426, 0.002997, 0.035356],
    [0.531539, 0.548819, 0.624404],
    [-0.024968, -0.040234, -0.034302],
    [-0.032549, -0.029096, -0.017221],
    [0.022609, 0.020286, 0.050661],
    [-0.084001, -0.038131, -0.020805],
    [-0.018830, 0.010412, 0.061120],
    [0.020777, 0.011196, -0.030994],
    [-0.008390, -0.012201, -0.025687],
    [-0.013281, -0.002924, 0.006331],
    [0.000260, 0.001833, -0.011038],
    [0.105471, 0.100482, 0.132106],
    [0.016529, 0.015213, 0.009999],
    [-0.014015, -0.017438, -0.019134],
    [-0.033787, -0.009984, -0.019725],
    [0.004224, 0.017284, 0.027196],
];
const PREVIEW_BIAS: [f32; 3] = [0.057426, -0.022078, -0.071449];

/// A denoised latent's `n` cells as 8-bit RGB: `at(c, p)` its channel c at cell p.
pub(super) fn latent_rgb(n: usize, at: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(n * 3);
    for p in 0..n {
        let mut c = PREVIEW_BIAS;
        for (ch, f) in PREVIEW_FACTORS.iter().enumerate() {
            let x0 = at(ch, p);
            for (o, w) in c.iter_mut().zip(f) {
                *o += x0 * w;
            }
        }
        rgb.extend(c.map(|v| crate::fma::to_byte((v + 1.0) / 2.0)));
    }
    rgb
}

/// What step `k` makes the image look like, from the latents before and after it (`[24, l, l]` each, on the host):
/// the step's denoised estimate (an Euler step moves along the velocity v, x0 = x - sigma v), mapped to l x l 8-bit
/// RGB (a pixel a latent cell, 1/16 of the image's sides).
pub fn preview(before: &[f32], after: &[f32], l: usize, k: usize) -> crate::models::moss::sampler::Preview {
    let (sig, nxt) = (f32_lit(SIGMAS[k]), f32_lit(SIGMAS[k + 1]));
    let n = l * l;
    let rgb = latent_rgb(n, |ch, p| {
        let (x, y) = (before[ch * n + p], after[ch * n + p]);
        x - sig * (y - x) / (nxt - sig)
    });
    crate::models::moss::sampler::Preview {
        w: l as u32,
        h: l as u32,
        rgb,
    }
}

/// A decimal literal as F32, rounded once.
pub fn f32_lit(s: &str) -> f32 {
    s.parse().expect("a decimal literal")
}

/// t_emb's 8 values for sigma: torch.lerp of adaln_t_table rows i0 and i0 + 1, pos = clamp(1 - sigma, 0, 1) * 1024,
/// in F32 with no fused multiply-adds (as the model's own sampler computes it on the CPU).
pub fn t_emb(table: &[f32], sigma: f32) -> [f32; 8] {
    let pos = (1.0f32 - sigma).clamp(0.0, 1.0) * 1024.0f32;
    let i0 = (pos.floor() as u32).min(1023) as usize;
    let wt = pos - i0 as f32;
    let mut out = [0f32; 8];
    for (k, o) in out.iter_mut().enumerate() {
        let (a, b) = (table[i0 * 8 + k], table[(i0 + 1) * 8 + k]);
        *o = if wt < 0.5 {
            a + wt * (b - a)
        } else {
            b - (b - a) * (1.0 - wt)
        };
    }
    out
}

impl Sampler {
    /// Opens the checkpoint, queues the refiner's (bf16, widened) and the DiT's (int8) weights, reads the small
    /// tensors.
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<Sampler> {
        Sampler::load_as(e, path, Residency::Load, Residency::Load)
    }

    /// `load`, with the refiner's weights (condition_proj and the two blocks) kept as `refiner_res` says (parked,
    /// `refine` fetches them and drops each after its use) and the DiT's as `dit_res` says (parked, `sample`
    /// streams them, a step's blocks fetched under the store's budget and each dropped after its block, unless
    /// `make_resident` put them on the GPU).
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, refiner_res: Residency, dit_res: Residency) -> Result<Sampler> {
        let ck = Checkpoint::open(path)?;
        let dims = Dims::of(&ck)?;
        let Dims { d, blocks: nb, .. } = dims;
        let mb = dims.mb();
        let w = &e.weights;
        // the token refiner's weights against the model's sizes (its kernels read each product by those: `Dims::of`
        // read them from the DiT's first block)
        let (nq, ao, f, txt) = (dims.nq(), dims.ao(), dims.f, dims.txt);
        let is = |name: &str, want: [usize; 2]| -> Result<()> {
            let shape = &ck.get(name)?.shape;
            ensure!(
                shape == &want,
                "MiniMax-H3: {name} is {shape:?}, where the model has {want:?}"
            );
            Ok(())
        };
        is("condition_proj.weight", [d, txt])?;
        for r in 0..2 {
            for (l, want) in LIN.iter().zip([[nq, d], [d, ao], [2 * f, d], [d, f]]) {
                is(&format!("token_refiner.blocks.{r}.{l}.weight"), want)?;
            }
        }
        let cond = w.add(refiner_res, &ck, "condition_proj.weight", Convert::Bf16ToF32)?;
        let mut refiner = Vec::new();
        for r in 0..2 {
            let ws: Vec<Weight> = LIN
                .iter()
                .map(|l| {
                    w.add(
                        refiner_res,
                        &ck,
                        &format!("token_refiner.blocks.{r}.{l}.weight"),
                        Convert::Bf16ToF32,
                    )
                })
                .collect::<Result<_>>()?;
            let pre = format!("token_refiner.blocks.{r}.");
            refiner.push(RefinerBlock {
                n1: upload(e, &ck, &(pre.clone() + "norm1.weight"), d)?,
                n2: upload(e, &ck, &(pre.clone() + "norm2.weight"), d)?,
                qn: upload(e, &ck, &(pre.clone() + "attn.q_norm.weight"), HD)?,
                kn: upload(e, &ck, &(pre + "attn.k_norm.weight"), HD)?,
                w: ws.try_into().unwrap(),
            });
        }
        let fused = all_int8(&ck, nb);
        let blocks = if fused {
            let mut blocks = Vec::new();
            for b in 0..nb {
                let ws: Vec<Weight> = LIN
                    .iter()
                    .map(|l| w.add(dit_res, &ck, &format!("blocks.{b}.{l}.weight"), Convert::None))
                    .collect::<Result<_>>()?;
                blocks.push(ws.try_into().unwrap());
            }
            Blocks::Fused(blocks)
        } else {
            let mut blocks = Vec::new();
            for b in 0..nb {
                let mut ls = Vec::with_capacity(4);
                for (l, want) in LIN.iter().zip([[nq, d], [d, ao], [2 * f, d], [d, f]]) {
                    let pre = format!("blocks.{b}.{l}");
                    let lin = Linear::load(e, &ck, &pre, dit_res, &ALL, Product::Native, "MiniMax-H3")?;
                    lin.expect(want[0], want[1], &format!("MiniMax-H3: {pre}"))?;
                    ls.push(lin);
                }
                blocks.push(
                    ls.try_into()
                        .map_err(|_| crate::error::Error::Shape("four linears".into()))?,
                );
            }
            Blocks::Shared(blocks)
        };
        // P: the RoPE frequencies, then every block's norms and weight scales; and every block's adaLN weights
        let pb = dims.pblock();
        let mut p = vec![0f32; PBASE + nb * pb];
        let invf = ck.read_f32("rope.inv_freq")?;
        ensure!(invf.len() == 16, "rope.inv_freq has {} values", invf.len());
        p[..16].copy_from_slice(&invf);
        let mut adw = vec![0f32; nb * mb * 8];
        let mut adb = vec![0f32; nb * mb];
        for b in 0..nb {
            for (tag, n, suffix) in dims.pfields() {
                // (a shared linear's scales are its own: the fused kernels' are ones, and unread)
                if !fused && suffix.ends_with("weight_scale") {
                    let o = PBASE + b * pb + dims.pfield(tag);
                    p[o..o + n].fill(1.0);
                    continue;
                }
                let v = ck.read_f32(&format!("blocks.{b}.{suffix}"))?;
                ensure!(v.len() == n, "blocks.{b}.{suffix}: {} values, expected {n}", v.len());
                let o = PBASE + b * pb + dims.pfield(tag);
                p[o..o + n].copy_from_slice(&v);
            }
            let v = ck.read_f32(&format!("blocks.{b}.adaln_proj.linear.weight"))?;
            ensure!(v.len() == mb * 8, "adaln weight size");
            adw[b * mb * 8..(b + 1) * mb * 8].copy_from_slice(&v);
            let v = ck.read_f32(&format!("blocks.{b}.adaln_proj.linear.bias"))?;
            ensure!(v.len() == mb, "adaln bias size");
            adb[b * mb..(b + 1) * mb].copy_from_slice(&v);
        }
        let table = ck.read_f32("adaln_t_table")?;
        ensure!(table.len() == 1025 * 8, "adaln_t_table has {} values", table.len());
        let heads = ck.get("final_layer.video_out.weight")?.shape[0] / 96;
        ensure!(
            heads == 6 || heads == 1,
            "MiniMax-H3: {heads} output heads, where the image model has 6 and the video model 1"
        );
        let audio = if ck.tensors.contains_key("audio_patch_proj.weight") {
            Some(Audio {
                patch_w: upload(e, &ck, "audio_patch_proj.weight", d * 32)?,
                patch_b: upload(e, &ck, "audio_patch_proj.bias", d)?,
                out_w: upload(e, &ck, "final_layer.audio_out.weight", 32 * d)?,
                out_b: upload(e, &ck, "final_layer.audio_out.bias", 32)?,
            })
        } else {
            None
        };
        let dev = &e.dev;
        let ones = Tensor::from_f32(dev, [3 * d], &vec![1.0f32; 3 * d])?;
        Ok(Sampler {
            dims,
            cond,
            refiner,
            blocks,
            p: Tensor::from_f32(dev, [p.len()], &p)?,
            adw: Tensor::from_f32(dev, [adw.len()], &adw)?,
            adb: Tensor::from_f32(dev, [adb.len()], &adb)?,
            table,
            cond_b: upload(e, &ck, "condition_proj.bias", d)?,
            patch_w: upload(e, &ck, "video_patch_proj.weight", d * 96)?,
            patch_b: upload(e, &ck, "video_patch_proj.bias", d)?,
            fnorm: upload(e, &ck, "final_layer.norm.weight", d)?,
            fadw: upload(e, &ck, "final_layer.adaln_proj.linear.weight", 2 * d * 8)?,
            fadb: upload(e, &ck, "final_layer.adaln_proj.linear.bias", 2 * d)?,
            head_w: upload(e, &ck, "final_layer.video_out.weight", heads * 96 * d)?,
            head_b: upload(e, &ck, "final_layer.video_out.bias", heads * 96)?,
            heads,
            audio,
            rfn: upload(e, &ck, "token_refiner.final_norm.weight", d)?,
            zeros: Tensor::zeros(dev, DType::F32, [3 * d])?,
            zeros2: Tensor::zeros(dev, DType::F32, [3 * d])?,
            ones,
            zinvf: Tensor::zeros(dev, DType::F32, [16])?,
            refiner_res: Residence::new(refiner_res),
            dit_res: Residence::new(dit_res),
            attn: None,
            sides: vec![],
            owned: vec![],
        })
    }

    /// The model's sizes (the real model's: hidden 5376, 50 blocks).
    pub fn dims(&self) -> Dims {
        self.dims
    }

    /// The modules a LoRA may name: the blocks' linears and the token refiner's.
    fn lora_modules(&self) -> Vec<Module> {
        let Dims { d, f, .. } = self.dims;
        let sizes = [[self.dims.nq(), d], [d, self.dims.ao()], [2 * f, d], [d, f]];
        let blocks = (0..self.blocks.len()).map(|b| format!("blocks.{b}"));
        let refiner = (0..self.refiner.len()).map(|b| format!("token_refiner.blocks.{b}"));
        let mut v = vec![];
        for pre in blocks.chain(refiner) {
            for (l, [n, k]) in LIN.iter().zip(sizes) {
                let name = format!("{pre}.{l}");
                v.push((name.clone(), name, 0, n, n, k));
            }
        }
        v
    }

    /// This model with a LoRA file at `strength` (a new model; this one is unchanged and shares its weights). The
    /// blocks' part runs beside their products (`Side`), not merged into them; the token refiner's, whose weights are
    /// widened, is merged. The model must have been loaded parked, as the engine loads it: the LoRA's weights are
    /// parked too.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32) -> Result<Sampler> {
        ensure!(self.dit_res.parked(), "MiniMax-H3: a LoRA goes on a parked model");
        let file = read_modules(
            path.as_ref(),
            strength,
            &self.lora_modules(),
            &[],
            "MiniMax-H3's blocks and token refiner",
        )?;
        let mut s = self.clone();
        s.sides.resize_with(self.blocks.len(), Default::default);
        // (an int8 product's row scales, in P)
        let p = self.p.to_f32()?;
        for (target, patch) in &file.patches {
            let (pre, k) = LIN
                .iter()
                .enumerate()
                .find_map(|(k, l)| Some((target.strip_suffix(l)?.strip_suffix('.')?, k)))
                .expect("a module's name ends in a linear's");
            let (group, b) = pre.rsplit_once('.').expect("a block's number");
            let b: usize = b.parse().expect("a block's number");
            if group != "blocks" {
                let w = &mut s.refiner[b].w[k];
                *w = park(e, &merge_plain(e, &Mat::W(w.clone()), patch)?, &mut s.owned)?;
                continue;
            }
            let (mut down, mut up) = (patch.a.clone(), patch.b.clone());
            if self.fused() {
                // the product's rows are rotated and its sums unscaled: so are the LoRA's
                down.chunks_exact_mut(patch.k).for_each(crate::models::moss::hadamard);
                let o = PBASE + b * self.dims.pblock() + self.dims.pfield(["sqkv", "sout", "sfc1", "sfc2"][k]);
                for (row, ws) in up.chunks_exact_mut(patch.r).zip(&p[o..o + patch.n]) {
                    row.iter_mut().for_each(|v| *v /= ws);
                }
            }
            let mut store = |v: &[f32], shape: [usize; 2]| -> Result<Weight> {
                let t = ops::cast(e, &Tensor::from_f32(&e.dev, shape, v)?, DType::BF16)?;
                park(e, &t, &mut s.owned)
            };
            s.sides[b][k].push(Side {
                down: store(&down, [patch.r, patch.k])?,
                up: store(&up, [patch.n, patch.r])?,
            });
        }
        Ok(s)
    }

    /// Block b's parked weights, its LoRAs' among them.
    fn block_weights(&self, b: usize) -> Vec<Weight> {
        let sides = self.sides.get(b).into_iter().flatten().flatten();
        let mut v = self.blocks.weights(b);
        v.extend(sides.flat_map(|s| [s.down.clone(), s.up.clone()]));
        v
    }

    fn all_weights(&self) -> Vec<Weight> {
        (0..self.blocks.len()).flat_map(|b| self.block_weights(b)).collect()
    }

    /// Block b's product `l` of the rows `x`: int8 sums, or F32 from a shared linear.
    fn product(&self, e: &Engine, b: usize, l: usize, x: &Tensor) -> Result<Tensor> {
        let c = match &self.blocks {
            Blocks::Fused(bs) => ops::matmul(e, x, &bs[b][l], Precision::F32)?,
            Blocks::Shared(bs) => bs[b][l].mm(e, x)?,
        };
        for side in self.sides.get(b).map_or(&[][..], |s| &s[l]) {
            side.add(e, x, &c)?;
        }
        Ok(c)
    }

    /// This model with attention `mode` in its DiT (the Attention node): a copy sharing its weights, its residency its
    /// own.
    pub fn with_attention(&self, mode: AttnMode) -> Sampler {
        let mut s = self.clone();
        s.attn = Some(mode);
        s
    }

    /// condition_proj and the token refiner: the text states [T, 5120] to the refined text rows [T, D].
    pub fn refine(&self, e: &Engine, text: &Tensor) -> Result<Tensor> {
        let dims = self.dims;
        let Dims { d, heads, f, .. } = dims;
        let (nq, ao) = (dims.nq(), dims.ao());
        let [t, k] = text.shape.dims2("text states")?;
        ensure!(k == dims.txt, "text states have {k} columns, expected {}", dims.txt);
        let dev = &e.dev;
        let tt = t as u32;
        let gw = 64u32; // only the image rows use it; the refiner's rows are all text
        let pstep = 32.0f32 / gw as f32;
        let _pass = self.refiner_res.stream(
            &e.weights,
            std::iter::once(&self.cond)
                .chain(self.refiner.iter().flat_map(|rb| rb.w.iter()))
                .cloned()
                .collect(),
        )?;
        let refiner_streams = _pass.is_some();
        let c = ops::matmul(e, text, &self.cond, Precision::F32)?;
        if refiner_streams {
            e.weights.drop_gpu(&self.cond)?;
        }
        let xr = Tensor::alloc(dev, DType::F32, [t, d])?;
        bk::bias(e, &c, &self.cond_b, &xr, d as u32, 0, tt)?;
        // the widest rows: the MLP's (the real model's 14336)
        let act = Tensor::alloc(dev, DType::F32, [t, f.max(d).max(ao)])?;
        let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
        let kh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
        let vh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: true,
            int8_pv: false,
            keys: None,
        };
        for rb in &self.refiner {
            let a_d = act.prefix([t, d])?;
            bk::norm(e, &xr, &rb.n1, &self.zeros, &self.zeros2, &a_d, d as u32, tt, EPS, tt)?;
            let c = ops::matmul(e, &a_d, &rb.w[0], Precision::F32)?;
            bk::qk(
                e,
                &c,
                &rb.qn,
                &self.zinvf,
                &qh,
                nq as u32,
                0,
                tt,
                tt,
                gw,
                EPS,
                pstep,
                heads as u32,
                tt,
            )?;
            bk::qk(
                e,
                &c,
                &rb.kn,
                &self.zinvf,
                &kh,
                nq as u32,
                ao as u32,
                tt,
                tt,
                gw,
                EPS,
                pstep,
                heads as u32,
                tt,
            )?;
            bk::v(e, &c, &vh, nq as u32, 2 * ao as u32, tt, heads as u32, tt)?;
            ops::attention_into(e, &qh, &kh, &vh, &act, OutLayout::rows(heads, HD), attn)?;
            let c = ops::matmul(e, &act.prefix([t, ao])?, &rb.w[1], Precision::F32)?;
            bk::res(e, &xr, &c, &self.ones, d as u32, tt, tt)?;
            bk::norm(e, &xr, &rb.n2, &self.zeros, &self.zeros2, &a_d, d as u32, tt, EPS, tt)?;
            let c = ops::matmul(e, &a_d, &rb.w[2], Precision::F32)?;
            bk::swiglu(e, &c, &act, f as u32, tt)?;
            let c = ops::matmul(e, &act.prefix([t, f])?, &rb.w[3], Precision::F32)?;
            bk::res(e, &xr, &c, &self.ones, d as u32, tt, tt)?;
            if refiner_streams {
                for w in &rb.w {
                    e.weights.drop_gpu(w)?;
                }
            }
        }
        let txt = Tensor::alloc(dev, DType::F32, [t, d])?;
        bk::norm(
            e,
            &xr,
            &self.rfn,
            &self.zeros,
            &self.zeros2,
            &txt,
            d as u32,
            tt,
            EPS,
            tt,
        )?;
        Ok(txt)
    }

    /// Six Euler steps from `lat` ([24, L, L], updated in place) with the refined text rows `txt`. `each` sees the
    /// latent after every step.
    pub fn sample(
        &self,
        e: &Engine,
        txt: &Tensor,
        lat: &Tensor,
        mut each: impl FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<()> {
        let (w, [t, l]) = self.image_work(e, txt, lat)?;
        for k in 0..6 {
            let (sig, nxt) = (f32_lit(SIGMAS[k]), f32_lit(SIGMAS[k + 1]));
            let out = self.call(e, &w, txt, lat, k)?;
            bk::euler(e, lat, &out, l as u32, l as u32 / 2, t as u32, nxt - sig)?;
            each(k, lat)?;
        }
        Ok(())
    }

    /// Step k's transformer call alone on `lat` (left unchanged): every row's output, [T + (L/2)^2, 96] (the text
    /// rows first; the image rows are the velocity the Euler step takes).
    pub fn velocity(&self, e: &Engine, txt: &Tensor, lat: &Tensor, k: usize) -> Result<Tensor> {
        ensure!(k < 6, "step {k}: the PDD grid has 6");
        let (w, _) = self.image_work(e, txt, lat)?;
        self.call(e, &w, txt, lat, k)
    }

    /// The image model's rows for `txt` and `lat`'s sizes, and the text's rows and the latent's side: the text's rows
    /// at (row, 0, 0), then the image's, one a 2 x 2 patch of the latent, at (T, row, column) scaled to 32 a side.
    fn image_work(&self, e: &Engine, txt: &Tensor, lat: &Tensor) -> Result<(Work, [usize; 2])> {
        ensure!(
            self.heads == 6 && self.audio.is_none(),
            "this is MiniMax-H3's video model, not its image model"
        );
        let [t, _] = txt.shape.dims2("refined text")?;
        let [ch, l, l2] = lat.shape.dims3("latent")?;
        ensure!(
            ch == 24 && l == l2 && l % 2 == 0,
            "latent is {:?}, expected [24, L, L] with L even",
            lat.shape
        );
        let gw = l / 2;
        let s = t + gw * gw;
        let pstep = 32.0f32 / gw as f32;
        let mut pos = Vec::with_capacity(3 * s);
        for r in 0..t {
            pos.extend([r as f32, 0.0, 0.0]);
        }
        for p in 0..gw * gw {
            pos.extend([t as f32, (p / gw) as f32 * pstep, (p % gw) as f32 * pstep]);
        }
        let parts = vec![Part {
            start: 0,
            rows: s,
            text: t,
            set: 0,
            base: 0,
        }];
        let w = self.work(
            e,
            Rows {
                parts,
                pos,
                chunk: s,
                heads: self.dims.heads,
            },
            1,
        )?;
        Ok((w, [t, l]))
    }

    /// Whether its products are the fused int8 kernels'.
    pub(super) fn fused(&self) -> bool {
        matches!(self.blocks, Blocks::Fused(_))
    }

    /// The buffers a call uses for `rows` at `sets` timesteps.
    pub(super) fn work(&self, e: &Engine, rows: Rows, sets: usize) -> Result<Work> {
        let dims = self.dims;
        let Dims {
            d,
            heads,
            f,
            blocks: nb,
            ..
        } = dims;
        let (s, ao) = (rows.len(), dims.ao());
        let dt = match self.blocks {
            Blocks::Fused(_) => DType::I8,
            Blocks::Shared(_) => DType::F32,
        };
        let dev = &e.dev;
        let alloc = |shape: [usize; 2]| Tensor::alloc(dev, DType::F32, shape);
        let head = || Tensor::alloc(dev, DType::F32, [rows.heads.min(heads), s, HD]);
        let mut xs = vec![0f32; s];
        xs.extend(&rows.pos);
        Ok(Work {
            x: alloc([s, d])?,
            malls: (0..sets)
                .map(|_| Tensor::alloc(dev, DType::F32, [nb * dims.mb()]))
                .collect::<Result<_>>()?,
            h: Tensor::alloc(dev, dt, [s, d.max(ao)])?,
            m: Tensor::alloc(dev, dt, [rows.chunk.min(s), f])?,
            xs: Tensor::from_f32(dev, [4 * s], &xs)?,
            ps: alloc([s, NSEG as usize])?,
            qh: head()?,
            kh: head()?,
            vh: head()?,
            act: alloc([s, d.max(ao)])?,
            rows,
        })
    }

    /// The DiT's blocks over `w.x`, its rows' timesteps' adaLN coordinates in `te`, one a modulation set.
    pub(super) fn run_blocks(&self, e: &Engine, w: &Work, te: &[&Tensor]) -> Result<()> {
        let dims = self.dims;
        let Dims {
            d,
            heads,
            f,
            blocks: nb,
            ..
        } = dims;
        let (nq, ao, mb, pb) = (dims.nq(), dims.ao(), dims.mb(), dims.pblock());
        let (x, xs, p) = (&w.x, &w.xs, &self.p);
        let s = w.rows.len();
        let eb = bits(EPS);
        // (how far the text rows' modulation lies past the others': none in a part without text)
        let ts = |q: &Part| if q.text > 0 { 6 * d as u32 } else { 0 };
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: true,
            int8_pv: false,
            keys: None,
        };
        let attn = self.attn.map_or(attn, |m| m.apply(attn));
        for (mall, te) in w.malls.iter().zip(te) {
            bk::lin8(e, &self.adw, &self.adb, te, mall, (nb * mb) as u32)?;
        }
        // whether the products are the shared linear's: rows go to them and come back in F32 (the kernels' last
        // parameter), and not int8 convrot multiplied here
        let shared = matches!(self.blocks, Blocks::Shared(_));
        let f32s = shared as u32;
        let all = w.rows.within(0, s);
        let chunk = w.rows.chunk.min(s);
        let chunks: Vec<(usize, usize)> = (0..s).step_by(chunk).map(|a| (a, chunk.min(s - a))).collect();
        // rows a .. a + n of k values each in a buffer
        let at = |t: &Tensor, k: usize, a: usize, n: usize| t.prefix([s, k])?.slice0(a, n);
        let at_once = w.rows.heads.min(heads);
        let _pass = self.dit_res.stream(&e.weights, self.all_weights())?;
        let stream = _pass.is_some();
        for b in 0..nb {
            let po = |tag: &str| (b * pb + PBASE + dims.pfield(tag)) as u32;
            let mo = |part: &Part, c: usize| (b * mb + part.base + c * d) as u32;
            let product = |l: usize, x: &Tensor| self.product(e, b, l, x);
            for q in &all {
                fx(
                    e,
                    Fx::Nq,
                    [
                        Some(&at(x, d, q.start, q.rows)?),
                        Some(p),
                        Some(&w.malls[q.set]),
                        Some(&at(&w.h, d, q.start, q.rows)?),
                        Some(&xs.slice0(q.start, q.rows)?),
                        None,
                    ],
                    q.rows as u32,
                    &[
                        d as u32,
                        q.text as u32,
                        eb,
                        po("n1"),
                        mo(q, 1),
                        mo(q, 0),
                        ts(q),
                        0,
                        f32s,
                    ],
                )?;
            }
            for h0 in (0..heads).step_by(at_once) {
                let hn = at_once.min(heads - h0);
                let of = |t: &Tensor| t.prefix([hn, s, HD]);
                let (qh, kh, vh) = (of(&w.qh)?, of(&w.kh)?, of(&w.vh)?);
                for &(a, n) in &chunks {
                    let c = product(0, &at(&w.h, d, a, n)?)?;
                    fx(
                        e,
                        Fx::Qkv,
                        [Some(&c), Some(p), Some(xs), Some(&qh), Some(&kh), Some(&vh)],
                        n as u32,
                        &[
                            nq as u32,
                            ao as u32,
                            s as u32,
                            a as u32,
                            s as u32,
                            eb,
                            h0 as u32,
                            po("sqkv"),
                            po("qn"),
                            po("kn"),
                            hn as u32,
                            f32s,
                        ],
                    )?;
                }
                let layout = OutLayout {
                    row_stride: ao,
                    col_offset: h0 * HD,
                    heads_per_group: hn,
                    group_stride: 0,
                };
                ops::attention_into(e, &qh, &kh, &vh, &w.act, layout, attn)?;
            }
            if !shared {
                fx(
                    e,
                    Fx::Rq,
                    [Some(&w.act), Some(&w.h), Some(xs), None, None, None],
                    s as u32,
                    &[ao as u32],
                )?;
            }
            // (a chunk's new rows, D wide, go where the rows of the attention's width it read were: in the order that
            // leaves the rows still to be read alone)
            let mut order = chunks.clone();
            if d > ao {
                order.reverse();
            }
            for (a, n) in order {
                let c = product(1, &at(if shared { &w.act } else { &w.h }, ao, a, n)?)?;
                for q in w.rows.within(a, n) {
                    fx(
                        e,
                        Fx::Rnq,
                        [
                            Some(&at(x, d, q.start, q.rows)?),
                            Some(&c.slice0(q.start - a, q.rows)?),
                            Some(p),
                            Some(&xs.slice0(q.start, q.rows)?),
                            Some(&w.malls[q.set]),
                            Some(&at(&w.h, d, q.start, q.rows)?),
                        ],
                        q.rows as u32,
                        &[
                            d as u32,
                            q.text as u32,
                            eb,
                            po("sout"),
                            mo(&q, 2),
                            po("n2"),
                            mo(&q, 4),
                            mo(&q, 3),
                            ts(&q),
                            0,
                            f32s,
                        ],
                    )?;
                }
            }
            for &(a, n) in &chunks {
                let m = w.m.prefix([n, f])?;
                let scales = xs.slice0(a, n)?;
                let c = product(2, &at(&w.h, d, a, n)?)?;
                fx(
                    e,
                    Fx::Sq,
                    [Some(&c), Some(p), Some(&scales), Some(&m), None, None],
                    n as u32,
                    &[f as u32, po("sfc1"), f32s],
                )?;
                drop(c);
                let c = product(3, &m)?;
                for q in w.rows.within(a, n) {
                    fx(
                        e,
                        Fx::Res,
                        [
                            Some(&at(x, d, q.start, q.rows)?),
                            Some(&c.slice0(q.start - a, q.rows)?),
                            Some(p),
                            Some(&xs.slice0(q.start, q.rows)?),
                            Some(&w.malls[q.set]),
                            Some(&w.ps),
                        ],
                        q.rows as u32,
                        &[d as u32, q.text as u32, po("sfc2"), mo(&q, 5), ts(&q), NSEG, 0, f32s],
                    )?;
                }
            }
            if stream {
                for wt in self.block_weights(b) {
                    e.weights.drop_gpu(&wt)?;
                }
            }
        }
        Ok(())
    }

    /// The adaLN coordinates of `sigma` on the GPU.
    pub(super) fn te(&self, e: &Engine, sigma: f32) -> Result<Tensor> {
        Tensor::from_f32(&e.dev, [8], &t_emb(&self.table, sigma))
    }

    /// `n` rows of `k` values times the projection `w` ([o, k]) plus `b`, F32, into rows `at ..` of `out` ([_, o]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        e: &Engine,
        rows: &Tensor,
        [n, k, o]: [usize; 3],
        (w, b): (&Tensor, &Tensor),
        out: &Tensor,
        at: usize,
    ) -> Result<()> {
        let c = Tensor::alloc(&e.dev, DType::F32, [n, o])?;
        gemm_f32_strided(
            e,
            true,
            false,
            o,
            n,
            k,
            (w, k, 0, 0),
            (rows, k, 0, 0),
            (&c, o, 0, 0),
            1,
            false,
        )?;
        bk::bias(e, &c, b, out, o as u32, at as u32, n as u32)
    }

    /// The final norm of rows `start .. start + n` of `x`, modulated at `te`, into the start of `out`.
    pub(super) fn final_norm(
        &self,
        e: &Engine,
        w: &Work,
        te: &Tensor,
        start: usize,
        n: usize,
        out: &Tensor,
    ) -> Result<()> {
        let d = self.dims.d;
        let fsh = Tensor::alloc(&e.dev, DType::F32, [d])?;
        let fsc = Tensor::alloc(&e.dev, DType::F32, [d])?;
        bk::adaln(e, &self.fadw, &self.fadb, te, &fsh, 0, d as u32, 2)?;
        bk::adaln(e, &self.fadw, &self.fadb, te, &fsc, 1, d as u32, 2)?;
        let x = w.x.slice0(start, n)?;
        bk::norm(e, &x, &self.fnorm, &fsc, &fsh, out, d as u32, 0, EPS, n as u32)
    }

    /// Step k's transformer call on `lat` with `txt`: every row's output [s, 96].
    fn call(&self, e: &Engine, w: &Work, txt: &Tensor, lat: &Tensor, k: usize) -> Result<Tensor> {
        let d = self.dims.d;
        let dev = &e.dev;
        let (t, s) = (txt.shape.0[0], w.rows.len());
        let img = s - t;
        let l = lat.shape.0[1];
        let te = self.te(e, f32_lit(SIGMAS[k]))?;
        // the step's input rows: [refined text | patch projection of the latent]
        let pat = Tensor::alloc(dev, DType::F32, [img, 96])?;
        bk::patchify(e, lat, &pat, l as u32, l as u32 / 2)?;
        Self::project(e, &pat, [img, 96, d], (&self.patch_w, &self.patch_b), &w.x, t)?;
        bk::bias(e, txt, &self.zeros, &w.x, d as u32, 0, t as u32)?;
        self.run_blocks(e, w, &[&te])?;
        // final norm with adaLN, the step's PDD head
        self.final_norm(e, w, &te, 0, s, &w.act)?;
        let hw = Tensor::alloc(dev, DType::F32, [96, d])?;
        let hb = Tensor::alloc(dev, DType::F32, [96])?;
        bk::head(e, &self.head_w, &hw, (k * 96 * d) as u32, k > 0, (96 * d) as u32)?;
        bk::head(e, &self.head_b, &hb, (k * 96) as u32, k > 0, 96)?;
        let out = Tensor::alloc(dev, DType::F32, [s, 96])?;
        Self::project(e, &w.act, [s, d, 96], (&hw, &hb), &out, 0)?;
        Ok(out)
    }

    /// The starting latent [24, l, l] from a seed: the standard noise for it (torch.randn on the CPU after
    /// torch.manual_seed, over its latent [1, 24, 1, l, l], whose values are in this order: torch_rng).
    pub fn noise(e: &Engine, l: usize, seed: u32) -> Result<Tensor> {
        Tensor::from_f32(&e.dev, [24, l, l], &crate::torch_rng::randn(seed as u64, 24 * l * l))
    }

    /// Puts parked DiT weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.dit_res.make_resident(&e.weights, self.all_weights()).map(|_| ())
    }

    /// Takes resident parked DiT weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.dit_res.evict(&e.weights).map(|_| ())
    }

    pub fn free(self, e: &Engine) -> Result<()> {
        self.dit_res.evict(&e.weights)?;
        e.weights.free(self.cond)?;
        for rb in self.refiner {
            for w in rb.w {
                e.weights.free(w)?;
            }
        }
        for w in self.blocks.all() {
            e.weights.free(w)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The last step ends at sigma 0, so its preview is the final latent itself: a zero latent is the bias's colour.
    /// An earlier step's estimate goes the rest of the way along the step's velocity: from 2 to 1 between sigmas s
    /// and t, x0 = 2 - s (1 - 2) / (t - s).
    #[test]
    fn a_preview_is_the_steps_denoised_estimate_in_rgb() {
        let l = 2;
        let n = 24 * l * l;
        let p = preview(&vec![3.0; n], &vec![0.0; n], l, 5);
        assert_eq!((p.w, p.h), (2, 2));
        assert_eq!(p.rgb, [135u8, 125, 118].repeat(4));

        let (s, t) = (f32_lit(SIGMAS[2]), f32_lit(SIGMAS[3]));
        let x0 = 2.0 - s * (1.0 - 2.0) / (t - s);
        let p = preview(&vec![2.0; n], &vec![1.0; n], l, 2);
        for (c, b) in PREVIEW_BIAS.iter().enumerate() {
            let v = b + x0 * PREVIEW_FACTORS.iter().map(|f| f[c]).sum::<f32>();
            assert_eq!(p.rgb[c], (((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
}
