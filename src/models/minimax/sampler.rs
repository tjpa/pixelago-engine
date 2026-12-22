//! The sampler: condition_proj and the two-block token refiner (bf16 weights widened to F32), then six Euler steps of
//! the diffusion transformer (50 blocks) on the PDD sigma grid, each step ending with the final norm, adaLN and the
//! step's PDD head. A file whose blocks are all int8 convrot runs its products in int8 inside the fused kernels; one in
//! any other format the shared linear reads (bf16, fp8, NVFP4, or a mix) runs the same kernels in their F32 mode, its
//! products made by the shared linear (docs/linear-formats.md, step 3). The kernels and their parameters are chosen so
//! the latents match the model's own sampler bit for bit.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::models::linear::{ALL, Linear, Product};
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
    fn ao(&self) -> usize {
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

/// Cloning shares the weights, not their residency (a clone is not resident).
#[derive(Clone)]
pub struct Sampler {
    dims: Dims,
    /// the refiner's residency: parked ones are streamed every time (never made resident)
    refiner_res: Residence,
    /// the DiT blocks': streamed or resident
    dit_res: Residence,
    /// the attention the DiT runs (the Attention node's choice); None: S = Q K^T in int8
    attn: Option<AttnMode>,
    cond: Weight,
    refiner: Vec<RefinerBlock>,
    blocks: Blocks,
    p: Tensor,
    adw: Tensor,
    adb: Tensor,
    table: Vec<f32>,
    cond_b: Tensor,
    patch_w: Tensor,
    patch_b: Tensor,
    fnorm: Tensor,
    fadw: Tensor,
    fadb: Tensor,
    head_w: Tensor,
    head_b: Tensor,
    rfn: Tensor,
    zeros: Tensor,
    zeros2: Tensor,
    ones: Tensor,
    zinvf: Tensor,
}

fn upload(e: &Engine, ck: &Checkpoint, name: &str, n: usize) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Tensor::from_f32(&e.dev, [n], &v)
}

/// One call's buffers (Sampler::work).
struct Work {
    t: usize,
    l: usize,
    gw: usize,
    x: Tensor,
    mall: Tensor,
    q8: Tensor,
    xs: Tensor,
    ps: Tensor,
    qh: Tensor,
    kh: Tensor,
    vh: Tensor,
    act: Tensor,
    pat: Tensor,
    c_img: Tensor,
    fsh: Tensor,
    fsc: Tensor,
    hw: Tensor,
    hb: Tensor,
    ch: Tensor,
    hout: Tensor,
    /// (shared linears) the rows a product takes, F32: the q8 rows' place
    xin: Tensor,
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

/// What step `k` makes the image look like, from the latents before and after it (`[24, l, l]` each, on the host):
/// the step's denoised estimate (an Euler step moves along the velocity v, x0 = x - sigma v), mapped to l x l 8-bit
/// RGB (a pixel a latent cell, 1/16 of the image's sides).
pub fn preview(before: &[f32], after: &[f32], l: usize, k: usize) -> crate::models::moss::sampler::Preview {
    let (sig, nxt) = (f32_lit(SIGMAS[k]), f32_lit(SIGMAS[k + 1]));
    let n = l * l;
    let mut rgb = vec![0u8; n * 3];
    for p in 0..n {
        let mut c = PREVIEW_BIAS;
        for (ch, f) in PREVIEW_FACTORS.iter().enumerate() {
            let (x, y) = (before[ch * n + p], after[ch * n + p]);
            let x0 = x - sig * (y - x) / (nxt - sig);
            for (o, w) in c.iter_mut().zip(f) {
                *o += x0 * w;
            }
        }
        for (o, v) in rgb[p * 3..p * 3 + 3].iter_mut().zip(c) {
            *o = (((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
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
            head_w: upload(e, &ck, "final_layer.video_out.weight", 576 * d)?,
            head_b: upload(e, &ck, "final_layer.video_out.bias", 576)?,
            rfn: upload(e, &ck, "token_refiner.final_norm.weight", d)?,
            zeros: Tensor::zeros(dev, DType::F32, [3 * d])?,
            zeros2: Tensor::zeros(dev, DType::F32, [3 * d])?,
            ones,
            zinvf: Tensor::zeros(dev, DType::F32, [16])?,
            refiner_res: Residence::new(refiner_res),
            dit_res: Residence::new(dit_res),
            attn: None,
        })
    }

    /// The model's sizes (the real model's: hidden 5376, 50 blocks).
    pub fn dims(&self) -> Dims {
        self.dims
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
        let w = self.work(e, txt, lat)?;
        for k in 0..6 {
            let (sig, nxt) = (f32_lit(SIGMAS[k]), f32_lit(SIGMAS[k + 1]));
            self.call(e, &w, txt, lat, k)?;
            bk::euler(e, lat, &w.hout, w.l as u32, w.gw as u32, w.t as u32, nxt - sig)?;
            each(k, lat)?;
        }
        Ok(())
    }

    /// Step k's transformer call alone on `lat` (left unchanged): every row's output, [T + (L/2)^2, 96] (the text
    /// rows first; the image rows are the velocity the Euler step takes).
    pub fn velocity(&self, e: &Engine, txt: &Tensor, lat: &Tensor, k: usize) -> Result<Tensor> {
        ensure!(k < 6, "step {k}: the PDD grid has 6");
        let w = self.work(e, txt, lat)?;
        self.call(e, &w, txt, lat, k)?;
        Ok(w.hout)
    }

    /// The buffers a call uses, for `txt` and `lat`'s sizes.
    fn work(&self, e: &Engine, txt: &Tensor, lat: &Tensor) -> Result<Work> {
        let dims = self.dims;
        let Dims {
            d,
            heads,
            f,
            blocks: nb,
            ..
        } = dims;
        let mb = dims.mb();
        // the widest rows quantized and held: the MLP's (the real model's 14336)
        let wide = f.max(d).max(dims.ao());
        let [t, _] = txt.shape.dims2("refined text")?;
        let [ch, l, l2] = lat.shape.dims3("latent")?;
        ensure!(
            ch == 24 && l == l2 && l % 2 == 0,
            "latent is {:?}, expected [24, L, L] with L even",
            lat.shape
        );
        let dev = &e.dev;
        let gw = l / 2;
        let img = gw * gw;
        let s = t + img;
        let x = Tensor::alloc(dev, DType::F32, [s, d])?;
        let mall = Tensor::alloc(dev, DType::F32, [nb * mb])?;
        let q8 = Tensor::alloc(dev, DType::I8, [s, wide])?;
        let xs = Tensor::alloc(dev, DType::F32, [s])?;
        let ps = Tensor::alloc(dev, DType::F32, [s * NSEG as usize])?;
        let qh = Tensor::alloc(dev, DType::F32, [heads, s, HD])?;
        let kh = Tensor::alloc(dev, DType::F32, [heads, s, HD])?;
        let vh = Tensor::alloc(dev, DType::F32, [heads, s, HD])?;
        let act = Tensor::alloc(dev, DType::F32, [s, wide])?;
        let pat = Tensor::alloc(dev, DType::F32, [img, 96])?;
        let c_img = Tensor::alloc(dev, DType::F32, [img, d])?;
        let fsh = Tensor::alloc(dev, DType::F32, [d])?;
        let fsc = Tensor::alloc(dev, DType::F32, [d])?;
        let hw = Tensor::alloc(dev, DType::F32, [96, d])?;
        let hb = Tensor::alloc(dev, DType::F32, [96])?;
        let ch = Tensor::alloc(dev, DType::F32, [s, 96])?;
        let hout = Tensor::alloc(dev, DType::F32, [s, 96])?;
        let xin = match self.blocks {
            Blocks::Shared(_) => Tensor::alloc(dev, DType::F32, [s, wide])?,
            Blocks::Fused(_) => Tensor::alloc(dev, DType::F32, [1])?,
        };
        Ok(Work {
            t,
            l,
            gw,
            x,
            mall,
            q8,
            xs,
            ps,
            qh,
            kh,
            vh,
            act,
            pat,
            c_img,
            fsh,
            fsc,
            hw,
            hb,
            ch,
            hout,
            xin,
        })
    }

    /// Step k's transformer call on `lat` with `txt`: every row's output into `w.hout`.
    fn call(&self, e: &Engine, w: &Work, txt: &Tensor, lat: &Tensor, k: usize) -> Result<()> {
        let dims = self.dims;
        let Dims {
            d,
            heads,
            f,
            blocks: nb,
            ..
        } = dims;
        let (nq, ao, mb) = (dims.nq(), dims.ao(), dims.mb());
        let Work {
            t,
            l,
            gw,
            x,
            mall,
            q8,
            xs,
            ps,
            qh,
            kh,
            vh,
            act,
            pat,
            c_img,
            fsh,
            fsc,
            hw,
            hb,
            ch,
            hout,
            xin,
        } = w;
        let (t, l, gw) = (*t, *l, *gw);
        let dev = &e.dev;
        let img = gw * gw;
        let s = t + img;
        let (tt, su, gwu) = (t as u32, s as u32, gw as u32);
        let pstep = 32.0f32 / gw as f32;
        let eb = bits(EPS);
        let pb = dims.pblock();
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: true,
            int8_pv: false,
            keys: None,
        };
        let attn = self.attn.map_or(attn, |m| m.apply(attn));
        let p = &self.p;
        let sig = f32_lit(SIGMAS[k]);
        let tv = t_emb(&self.table, sig);
        let tb: Vec<u8> = tv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let te = Tensor::from_bytes(dev, DType::F32, [8], &tb)?;
        // the step's input rows: [refined text | patch projection of the latent]
        bk::patchify(e, lat, pat, l as u32, gwu)?;
        gemm_f32_strided(
            e,
            true,
            false,
            d,
            img,
            96,
            (&self.patch_w, 96, 0, 0),
            (pat, 96, 0, 0),
            (c_img, d, 0, 0),
            1,
            false,
        )?;
        bk::bias(e, c_img, &self.patch_b, x, d as u32, tt, img as u32)?;
        bk::bias(e, txt, &self.zeros, x, d as u32, 0, tt)?;
        bk::lin8(e, &self.adw, &self.adb, &te, mall, (nb * mb) as u32)?;
        let _pass = self.dit_res.stream(&e.weights, self.blocks.all())?;
        let stream = _pass.is_some();
        if let Blocks::Shared(lins) = &self.blocks {
            for (b, lin) in lins.iter().enumerate() {
                let po = |tag: &str| (b * pb + PBASE + dims.pfield(tag)) as u32;
                let mo = |c: usize| (b * mb + c * d) as u32;
                let rows = |k: usize| xin.prefix([s, k]);
                // the same kernels in their F32 mode (the last parameter): rows in F32 for the shared products
                fx(
                    e,
                    Fx::Nq,
                    [Some(x), Some(p), Some(mall), Some(xin), Some(xs), None],
                    su,
                    &[d as u32, tt, eb, po("n1"), mo(1), mo(0), 6 * d as u32, 0, 1],
                )?;
                let c = lin[0].mm(e, &rows(d)?)?;
                fx(
                    e,
                    Fx::Qkv,
                    [Some(&c), Some(p), Some(xs), Some(qh), Some(kh), Some(vh)],
                    su,
                    &[
                        nq as u32,
                        ao as u32,
                        su,
                        tt,
                        gwu,
                        eb,
                        bits(pstep),
                        po("sqkv"),
                        po("qn"),
                        po("kn"),
                        heads as u32,
                        1,
                    ],
                )?;
                ops::attention_into(e, qh, kh, vh, act, OutLayout::rows(heads, HD), attn)?;
                let c = lin[1].mm(e, &act.prefix([s, ao])?)?;
                fx(
                    e,
                    Fx::Rnq,
                    [Some(x), Some(&c), Some(p), Some(xs), Some(mall), Some(xin)],
                    su,
                    &[
                        d as u32,
                        tt,
                        eb,
                        po("sout"),
                        mo(2),
                        po("n2"),
                        mo(4),
                        mo(3),
                        6 * d as u32,
                        0,
                        1,
                    ],
                )?;
                let c = lin[2].mm(e, &rows(d)?)?;
                fx(
                    e,
                    Fx::Sq,
                    [Some(&c), Some(p), Some(xs), Some(xin), None, None],
                    su,
                    &[f as u32, po("sfc1"), 1],
                )?;
                let c = lin[3].mm(e, &rows(f)?)?;
                fx(
                    e,
                    Fx::Res,
                    [Some(x), Some(&c), Some(p), Some(xs), Some(mall), Some(ps)],
                    su,
                    &[d as u32, tt, po("sfc2"), mo(5), 6 * d as u32, NSEG, 0, 1],
                )?;
                if stream {
                    for wt in self.blocks.weights(b) {
                        e.weights.drop_gpu(&wt)?;
                    }
                }
            }
        }
        let fused: &[[Weight; 4]] = match &self.blocks {
            Blocks::Fused(b) => b,
            Blocks::Shared(_) => &[],
        };
        for (b, w) in fused.iter().enumerate() {
            let po = |tag: &str| (b * pb + PBASE + dims.pfield(tag)) as u32;
            let mo = |c: usize| (b * mb + c * d) as u32;
            let q8v = |k: usize| q8.prefix([s, k]);
            fx(
                e,
                Fx::Nq,
                [Some(x), Some(p), Some(mall), Some(q8), Some(xs), None],
                su,
                &[d as u32, tt, eb, po("n1"), mo(1), mo(0), 6 * d as u32],
            )?;
            let c = ops::matmul(e, &q8v(d)?, &w[0], Precision::F32)?;
            fx(
                e,
                Fx::Qkv,
                [Some(&c), Some(p), Some(xs), Some(qh), Some(kh), Some(vh)],
                su,
                &[
                    nq as u32,
                    ao as u32,
                    su,
                    tt,
                    gwu,
                    eb,
                    bits(pstep),
                    po("sqkv"),
                    po("qn"),
                    po("kn"),
                    heads as u32,
                ],
            )?;
            ops::attention_into(e, qh, kh, vh, act, OutLayout::rows(heads, HD), attn)?;
            fx(
                e,
                Fx::Rq,
                [Some(act), Some(q8), Some(xs), None, None, None],
                su,
                &[ao as u32],
            )?;
            let c = ops::matmul(e, &q8v(ao)?, &w[1], Precision::F32)?;
            fx(
                e,
                Fx::Rnq,
                [Some(x), Some(&c), Some(p), Some(xs), Some(mall), Some(q8)],
                su,
                &[
                    d as u32,
                    tt,
                    eb,
                    po("sout"),
                    mo(2),
                    po("n2"),
                    mo(4),
                    mo(3),
                    6 * d as u32,
                ],
            )?;
            let c = ops::matmul(e, &q8v(d)?, &w[2], Precision::F32)?;
            fx(
                e,
                Fx::Sq,
                [Some(&c), Some(p), Some(xs), Some(q8), None, None],
                su,
                &[f as u32, po("sfc1")],
            )?;
            let c = ops::matmul(e, &q8v(f)?, &w[3], Precision::F32)?;
            fx(
                e,
                Fx::Res,
                [Some(x), Some(&c), Some(p), Some(xs), Some(mall), Some(ps)],
                su,
                &[d as u32, tt, po("sfc2"), mo(5), 6 * d as u32, NSEG],
            )?;
            if stream {
                for wt in w {
                    e.weights.drop_gpu(wt)?;
                }
            }
        }
        // final norm with adaLN, the step's PDD head, the Euler update
        bk::adaln(e, &self.fadw, &self.fadb, &te, fsh, 0, d as u32, 2)?;
        bk::adaln(e, &self.fadw, &self.fadb, &te, fsc, 1, d as u32, 2)?;
        let a_d = act.prefix([s, d])?;
        bk::norm(e, x, &self.fnorm, fsc, fsh, &a_d, d as u32, 0, EPS, su)?;
        bk::head(e, &self.head_w, hw, (k * 96 * d) as u32, k > 0, (96 * d) as u32)?;
        bk::head(e, &self.head_b, hb, (k * 96) as u32, k > 0, 96)?;
        gemm_f32_strided(
            e,
            true,
            false,
            96,
            s,
            d,
            (hw, d, 0, 0),
            (act, d, 0, 0),
            (ch, 96, 0, 0),
            1,
            false,
        )?;
        bk::bias(e, ch, hb, hout, 96, 0, su)?;
        Ok(())
    }

    /// The starting latent [24, l, l] from a seed: the standard noise for it (torch.randn on the CPU after
    /// torch.manual_seed, over its latent [1, 24, 1, l, l], whose values are in this order: torch_rng).
    pub fn noise(e: &Engine, l: usize, seed: u32) -> Result<Tensor> {
        Tensor::from_f32(&e.dev, [24, l, l], &crate::torch_rng::randn(seed as u64, 24 * l * l))
    }

    /// Puts parked DiT weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.dit_res.make_resident(&e.weights, self.blocks.all()).map(|_| ())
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
