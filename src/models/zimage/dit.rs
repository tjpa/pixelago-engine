//! Z-Image's DiT (NextDiT with Z-Image's modulation): the latent ([16, h, w], FLUX.1 latents) as 2x2 patch tokens (64
//! values each, element (py * 2 + px) * 16 + channel) embedded by `x_embedder`; the text states (Qwen3 4B's hidden
//! state, 2560 wide) through `cap_embedder` (RMSNorm, linear). Each is padded at the end to a multiple of 32 tokens
//! with its learned pad token. Two `context_refiner` blocks (no modulation) run on the caption alone, two
//! `noise_refiner` blocks (modulated) on the image alone, then the layers on [caption, image]. No attention mask: pads
//! attend and are attended.
//!
//! A block: `x += tanh(gate_msa) * norm2(attn(norm1(x) * (1 + scale_msa)))`, the same for the SwiGLU FFN
//! (`w2(silu(w1 x) * w3 x)`), the four from `adaLN_modulation` (a linear of the timestep's 256-wide embedding, no SiLU);
//! an unmodulated block has no scale and no gate. Attention: one qkv linear, q/k RMSNorm per head (eps: float32's), RoPE
//! on adjacent pairs, axes (32, 48, 48), theta 256; caption token i at (i + 1, 0, 0), image token (r, c) at (Lc + 1, r,
//! c) where Lc is the padded caption's length, image pads at (0, 0, 0). The final layer: LayerNorm (no affine) times (1 +
//! a linear of SiLU(t)), then a linear to the patch. The timestep is (1 - sigma) * 1000. The output is the negated
//! patches, so the denoised latent is x - sigma * out, as FLUX's.
//!
//! Weights: the blocks' linears are bf16 (multiplied with F32 accumulation), int8 convrot (the z_image*_int8_convrot
//! files: the rest F32), or NVFP4 (z_image_turbo_nvfp4: the 30 layers', multiplied in fp4 on Blackwell, else expanded
//! to bf16 for each use; the refiners and the rest bf16). Activations are F32. The blocks' weights may be parked and
//! streamed a block at a time, as the other DiTs do.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, check, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::flux2::dit::FLUX2;
use crate::models::linear::{ALL, Linear, Product, bf16_mm, small};
use crate::models::moss::dit::MOSS;
use crate::ops::{self, AttnMode, AttnOpts, OutLayout, Precision, fp8};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

/// The int8 blocks' fused kernels, after the int8 helpers they use (kernels/fx_kernels.cu).
pub(crate) static ZIMAGE_I8: KernelSource = KernelSource {
    name: "zimage_i8",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/zimage_i8.cu")
    ),
    no_fma: false,
};

/// The NVFP4 blocks' fused kernels, after the fp8 and Z-Image helpers they use (kernels/fp8.cu, kernels/zimage.cu).
pub(crate) static ZIMAGE_FP4: KernelSource = KernelSource {
    name: "zimage_fp4",
    src: concat!(
        include_str!("../../../kernels/fp8.cu"),
        "\n",
        include_str!("../../../kernels/zimage.cu"),
        "\n",
        include_str!("../../../kernels/zimage_fp4.cu")
    ),
    no_fma: false,
};

/// Fills one sequence's q, k and v ([heads, rows, HD]) from its first row and row count: `(src row, rows, q, k, v)`.
type FillHeads<'a> = dyn Fn(usize, usize, &Tensor, &Tensor, &Tensor) -> Result<()> + 'a;

pub(crate) static ZIMAGE: KernelSource = KernelSource {
    name: "zimage",
    src: include_str!("../../../kernels/zimage.cu"),
    no_fma: false,
};

const HD: usize = 128;
/// latent channels (FLUX.1's)
pub const CH: usize = 16;
const PATCH: usize = 2;
const PAD_MULTIPLE: usize = 32;
const NORM_EPS: f32 = 1e-5;
/// q/k RMSNorm's eps: none given, so torch.finfo(float32).eps (JointAttention's rms_rope)
const QK_EPS: f32 = f32::EPSILON;
const FINAL_EPS: f32 = 1e-6;
const THETA: f64 = 256.0;
const AXES: [usize; 3] = [32, 48, 48];
const T_DIM: usize = 256;

/// A block linear's weight: bf16, fp8, int8 convrot or NVFP4, multiplied natively (models::linear).
type Lin = Linear;

/// The block linear `pre`.
fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Lin> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, "Z-Image")
}

/// `mm` plus a bias.
fn mm_bias(l: &Lin, e: &Engine, x: &Tensor, b: &Tensor) -> Result<Tensor> {
    let y = l.mm(e, x)?;
    add_bias(e, &y, b)?;
    Ok(y)
}

/// y[r][c] += b[c]
fn add_bias(e: &Engine, y: &Tensor, b: &Tensor) -> Result<()> {
    ensure!(
        b.dt == DType::F32 && y.shape.dims2("Z-Image bias")?[1] == b.numel(),
        "Z-Image: a bias of {} for {:?}",
        b.numel(),
        y.shape
    );
    let (yp, bp, d, n) = (y.ptr(), b.ptr(), b.numel() as i32, y.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&ZIMAGE, "zi_bias")?,
        (blocks_for(y.numel()), 1, 1),
        256,
        0,
        &mut [arg(&yp), arg(&bp), arg(&d), arg(&n)],
    )
}

/// A loaded linear with a bias (the embedders, the time MLP, the final layer): bf16, or F32 in the int8 files.
#[derive(Clone)]
struct Biased {
    w: Weight,
    b: Tensor,
}

impl Biased {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Biased> {
        Ok(Biased {
            w: e.weights.load(ck, &format!("{pre}.weight"), Convert::None)?,
            b: small(e, ck, &format!("{pre}.bias"))?,
        })
    }

    /// Its sizes are what the model reads it at: `n` outputs (and as many biases) of `k` inputs.
    fn expect(&self, n: usize, k: usize, what: &str) -> Result<()> {
        ensure!(
            self.w.shape.0 == [n, k] && self.b.numel() == n,
            "Z-Image: {what} is {:?} with {} biases, where the model has {n} outputs of {k} inputs",
            self.w.shape,
            self.b.numel()
        );
        Ok(())
    }

    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let y = bf16_mm(e, x, &self.w)?;
        add_bias(e, &y, &self.b)?;
        Ok(y)
    }
}

#[derive(Clone)]
struct Block {
    qkv: Lin,
    out: Lin,
    w1: Lin,
    w2: Lin,
    w3: Lin,
    qn: Tensor,
    kn: Tensor,
    attn_norm1: Tensor,
    attn_norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    /// the modulation (256 -> 4 d: scale_msa, gate_msa, scale_mlp, gate_mlp) and its bias; none for the context refiner
    ada: Option<(Lin, Tensor)>,
}

impl Block {
    /// A block of a model `d` wide. Every weight's sizes are checked here against the model's: the kernels read a
    /// product, a norm and a modulation by the model's width and the block's FFN width, not by the tensor's own.
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency, d: usize) -> Result<Block> {
        let lin = |n: &str| load_lin(e, ck, &format!("{pre}.{n}"), res);
        // (a norm's weight, `len` values)
        let norm = |n: &str, len: usize| -> Result<Tensor> {
            let name = format!("{pre}.{n}.weight");
            let t = small(e, ck, &name)?;
            ensure!(
                t.numel() == len,
                "Z-Image: {name} has {} values, expected {len}",
                t.numel()
            );
            Ok(t)
        };
        let b = Block {
            qkv: lin("attention.qkv")?,
            out: lin("attention.out")?,
            w1: lin("feed_forward.w1")?,
            w2: lin("feed_forward.w2")?,
            w3: lin("feed_forward.w3")?,
            qn: norm("attention.q_norm", HD)?,
            kn: norm("attention.k_norm", HD)?,
            attn_norm1: norm("attention_norm1", d)?,
            attn_norm2: norm("attention_norm2", d)?,
            ffn_norm1: norm("ffn_norm1", d)?,
            ffn_norm2: norm("ffn_norm2", d)?,
            ada: if ck.tensors.contains_key(&format!("{pre}.adaLN_modulation.0.weight")) {
                Some((
                    lin("adaLN_modulation.0")?,
                    small(e, ck, &format!("{pre}.adaLN_modulation.0.bias"))?,
                ))
            } else {
                None
            },
        };
        let what = |n: &str| format!("Z-Image: {pre}.{n}");
        let f = b.w1.dims()[0];
        b.qkv.expect(3 * d, d, &what("attention.qkv"))?;
        b.out.expect(d, d, &what("attention.out"))?;
        b.w1.expect(f, d, &what("feed_forward.w1"))?;
        b.w3.expect(f, d, &what("feed_forward.w3"))?;
        b.w2.expect(d, f, &what("feed_forward.w2"))?;
        if let Some((ada, bias)) = &b.ada {
            ada.expect(4 * d, T_DIM, &what("adaLN_modulation.0"))?;
            ensure!(
                bias.numel() == 4 * d,
                "{}: {} biases, expected {}",
                what("adaLN_modulation.0"),
                bias.numel(),
                4 * d
            );
        }
        Ok(b)
    }

    fn lins(&self) -> Vec<&Lin> {
        let mut v = vec![&self.qkv, &self.out, &self.w1, &self.w2, &self.w3];
        v.extend(self.ada.as_ref().map(|a| &a.0));
        v
    }
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    heads: usize,
    context_refiner: Vec<Block>,
    noise_refiner: Vec<Block>,
    layers: Vec<Block>,
    x_embedder: Biased,
    cap_norm: Tensor,
    cap_embedder: Biased,
    cap_pad: Tensor,
    x_pad: Tensor,
    t_mlp: (Biased, Biased),
    final_mod: Biased,
    final_linear: Biased,
    /// parked or loaded; streamed or resident (a clone is not resident)
    res: Residence,
    /// LoRA-merged weights this model uses (parked in the weight store)
    owned: crate::models::lora::Owned,
    /// the attention it runs (the Attention node's choice); None: FP16
    attn: Option<AttnMode>,
}

/// The RoPE table for a pass: the caption's `cap` tokens at (i + 1, 0, 0), then the image's h x w tokens at (cap + 1,
/// r, c), then `pads` image pads at (0, 0, 0). Per token 64 (cos, sin) pairs, axis by axis (16, 24, 24 frequencies:
/// theta^(-2k / axis)); computed in f64 and rounded to f32 (its positions are f32, exact here).
pub fn rope_table(cap: usize, h: usize, w: usize, pads: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity((cap + h * w + pads) * 128);
    let mut push = |pos: [f64; 3]| {
        for (p, &dim) in pos.iter().zip(&AXES) {
            for k in 0..dim / 2 {
                // torch.linspace(0, (dim - 2) / dim, dim / 2) in f64: k * step, the step ((dim - 2) / dim) / (dim / 2 - 1)
                let step = ((dim - 2) as f64 / dim as f64) / ((dim / 2 - 1) as f64);
                let omega = 1.0 / THETA.powf(k as f64 * step);
                let a = p * omega;
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    };
    for i in 0..cap {
        push([(i + 1) as f64, 0.0, 0.0]);
    }
    for r in 0..h {
        for c in 0..w {
            push([(cap + 1) as f64, r as f64, c as f64]);
        }
    }
    for _ in 0..pads {
        push([0.0; 3]);
    }
    t
}

fn pad_to(n: usize) -> usize {
    n.div_ceil(PAD_MULTIPLE) * PAD_MULTIPLE
}

impl Dit {
    /// Opens the checkpoint: the blocks' weights with residency `res` (`Park`: streamed a block at a time unless made
    /// resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let xe = ck.get("x_embedder.weight")?.shape.clone();
        let d = xe[0];
        ensure!(
            xe[1] == CH * PATCH * PATCH,
            "Z-Image: x_embedder takes {}, expected {}",
            xe[1],
            CH * PATCH * PATCH
        );
        ensure!(d > 0 && d % HD == 0, "Z-Image: width {d} is not whole heads of {HD}");
        let count = |pre: &str| {
            (0..)
                .take_while(|i| ck.tensors.contains_key(&format!("{pre}.{i}.attention.qkv.weight")))
                .count()
        };
        let blocks = |pre: &str| {
            (0..count(pre))
                .map(|i| Block::load(e, &ck, &format!("{pre}.{i}"), res, d))
                .collect::<Result<Vec<_>>>()
        };
        let (context_refiner, noise_refiner, layers) =
            (blocks("context_refiner")?, blocks("noise_refiner")?, blocks("layers")?);
        ensure!(!layers.is_empty(), "Z-Image: no layers");
        ensure!(
            context_refiner.iter().all(|b| b.ada.is_none())
                && noise_refiner.iter().chain(&layers).all(|b| b.ada.is_some()),
            "Z-Image: unexpected modulation"
        );
        let dit = Dit {
            d,
            heads: d / HD,
            context_refiner,
            noise_refiner,
            layers,
            x_embedder: Biased::load(e, &ck, "x_embedder")?,
            cap_norm: small(e, &ck, "cap_embedder.0.weight")?,
            cap_embedder: Biased::load(e, &ck, "cap_embedder.1")?,
            cap_pad: small(e, &ck, "cap_pad_token")?,
            x_pad: small(e, &ck, "x_pad_token")?,
            t_mlp: (
                Biased::load(e, &ck, "t_embedder.mlp.0")?,
                Biased::load(e, &ck, "t_embedder.mlp.2")?,
            ),
            final_mod: Biased::load(e, &ck, "final_layer.adaLN_modulation.1")?,
            final_linear: Biased::load(e, &ck, "final_layer.linear")?,
            res: Residence::new(res),
            owned: vec![],
            attn: None,
        };
        // the rest against the model's width too: rows are copied and read `d` wide, the timestep's embedding
        // `T_DIM` wide, the final layer's tokens as a patch's values
        dit.x_embedder.expect(d, CH * PATCH * PATCH, "x_embedder")?;
        dit.cap_embedder.expect(d, dit.cap_norm.numel(), "cap_embedder.1")?;
        for (pad, name) in [(&dit.cap_pad, "cap_pad_token"), (&dit.x_pad, "x_pad_token")] {
            ensure!(
                pad.numel() == d,
                "Z-Image: {name} has {} values, expected {d}",
                pad.numel()
            );
        }
        let hidden = dit.t_mlp.0.w.shape.dims2("t_embedder.mlp.0")?[0];
        dit.t_mlp.0.expect(hidden, T_DIM, "t_embedder.mlp.0")?;
        dit.t_mlp.1.expect(T_DIM, hidden, "t_embedder.mlp.2")?;
        dit.final_mod.expect(d, T_DIM, "final_layer.adaLN_modulation.1")?;
        dit.final_linear.expect(CH * PATCH * PATCH, d, "final_layer.linear")?;
        Ok(dit)
    }

    /// The modules a LoRA may name: every block's attention (its fused qkv, or q, k and v as diffusers names them:
    /// rows of qkv), output projection (`out` or diffusers' `to_out.0`), the FFN's w1, w2, w3 and a modulated block's
    /// adaLN_modulation.0.
    fn lora_modules(&self) -> Vec<crate::models::lora::Module> {
        let d = self.d;
        let mut v = vec![];
        for (pre, blocks) in [
            ("context_refiner", &self.context_refiner),
            ("noise_refiner", &self.noise_refiner),
            ("layers", &self.layers),
        ] {
            for (i, b) in blocks.iter().enumerate() {
                let p = format!("{pre}.{i}");
                let ffn = b.w1.weights()[0].shape.0[0];
                let qkv = format!("{p}.attention.qkv");
                for (j, n) in ["to_q", "to_k", "to_v"].iter().enumerate() {
                    v.push((format!("{p}.attention.{n}"), qkv.clone(), j * d, d, 3 * d, d));
                }
                v.push((qkv.clone(), qkv, 0, 3 * d, 3 * d, d));
                let out = format!("{p}.attention.out");
                v.push((format!("{p}.attention.to_out.0"), out.clone(), 0, d, d, d));
                v.push((out.clone(), out, 0, d, d, d));
                for (n, rows, k) in [("w1", ffn, d), ("w2", d, ffn), ("w3", ffn, d)] {
                    let m = format!("{p}.feed_forward.{n}");
                    v.push((m.clone(), m, 0, rows, rows, k));
                }
                if b.ada.is_some() {
                    let m = format!("{p}.adaLN_modulation.0");
                    v.push((m.clone(), m, 0, 4 * d, 4 * d, T_DIM));
                }
            }
        }
        v
    }

    /// This model with a LoRA file merged at `strength` (a new model; this one is unchanged and shares its unpatched
    /// weights): a patched bf16 or int8 linear becomes bf16 (dequantized, the patch added), an NVFP4 one is requantized
    /// (models::linear); with `keep`, an int8 one stays int8 (requantized: int8's speed). The model must have been
    /// loaded parked (`Residency::Park`), as the engine loads it: the merged weights are parked too.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32, keep: bool) -> Result<Dit> {
        ensure!(self.res.parked(), "Z-Image: a LoRA merges into a parked model");
        let f =
            crate::models::lora::read_modules(path.as_ref(), strength, &self.lora_modules(), &[], "Z-Image's blocks")?;
        let mut owned = self.owned.clone();
        let (mut cr, mut nr, mut ly) = (
            self.context_refiner.clone(),
            self.noise_refiner.clone(),
            self.layers.clone(),
        );
        for (target, p) in &f.patches {
            // target: <group>.<i>.<linear path>
            let mut parts = target.splitn(3, '.');
            let (group, i, rest) = (
                parts.next().unwrap_or(""),
                parts.next().and_then(|i| i.parse::<usize>().ok()).unwrap_or(usize::MAX),
                parts.next().unwrap_or(""),
            );
            let blocks = match group {
                "context_refiner" => &mut cr,
                "noise_refiner" => &mut nr,
                _ => &mut ly,
            };
            let b = blocks
                .get_mut(i)
                .ok_or_else(|| Error::Checkpoint(format!("LoRA target {target}: no such block")))?;
            let lin = match rest {
                "attention.qkv" => &mut b.qkv,
                "attention.out" => &mut b.out,
                "feed_forward.w1" => &mut b.w1,
                "feed_forward.w2" => &mut b.w2,
                "feed_forward.w3" => &mut b.w3,
                "adaLN_modulation.0" => {
                    &mut b
                        .ada
                        .as_mut()
                        .ok_or_else(|| Error::Checkpoint(format!("LoRA target {target}: no modulation")))?
                        .0
                }
                _ => return Err(Error::Checkpoint(format!("LoRA target {target}: not a linear"))),
            };
            *lin = lin.merge(e, p, keep, &mut owned)?;
        }
        Ok(Dit {
            context_refiner: cr,
            noise_refiner: nr,
            layers: ly,
            res: Residence::new(Residency::Park),
            owned,
            ..self.clone()
        })
    }

    /// This model with attention `mode` (the Attention node): its weights shared, its residency its own.
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    fn all_blocks(&self) -> impl Iterator<Item = &Block> {
        self.context_refiner
            .iter()
            .chain(&self.noise_refiner)
            .chain(&self.layers)
    }

    fn block_weights(&self) -> Vec<Weight> {
        self.all_blocks()
            .flat_map(|b| b.lins().into_iter().flat_map(|l| l.weights()))
            .collect()
    }

    /// Whether the blocks pass through the GPU a forward at a time (parked and not resident).
    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    /// The model's output for latent `x` ([16, h, w] F32; an odd side padded to whole patches) at `sigma`,
    /// conditioned on `ctx` ([tokens, 2560] F32, the text encoder's output): denoised = x - sigma * out.
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, ctx: &Tensor) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, ctx, &mut |_, _| Ok(()))
    }

    /// `forward` with tracing (below), for one conditioning.
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        ctx: &Tensor,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        Ok(self.forward_batch(e, x, sigma, &[ctx], trace)?.remove(0))
    }

    /// The model's outputs for one latent at one sigma under several conditionings (the prompt and the negative
    /// prompt, whose lengths may differ), in one pass: each conditioning's rows are stacked under the last's, so every
    /// linear, norm and gate runs on all of them at once, and each conditioning's attention runs on its own rows with its
    /// own positions. Each output is what `forward` gives for that conditioning alone (within the GEMMs' rounding, which
    /// may differ with the row count, and V's FP16 scale, taken over all of them). `trace` sees each stage's output by
    /// the checkpoint's module name (x_embedder, cap_embedder (both before padding), t_embedder, context_refiner.i,
    /// noise_refiner.i, layers.i, final_layer), stacked.
    pub fn forward_batch(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        ctxs: &[&Tensor],
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Vec<Tensor>> {
        let dev = &e.dev;
        let [c, h, w] = x.shape.dims3("latent")?;
        ensure!(
            c == CH && x.dt == DType::F32,
            "Z-Image DiT: latent {:?} {:?}, expected F32 [{CH}, h, w]",
            x.dt,
            x.shape
        );
        if h % PATCH != 0 || w % PATCH != 0 {
            // (an odd side: run padded to whole patches circularly, each output cut back to the latent's size)
            let padded = crate::models::tiles::pad_to_patches(e, x, PATCH)?;
            return self
                .forward_batch(e, &padded, sigma, ctxs, trace)?
                .iter()
                .map(|o| crate::models::tiles::cut_to(e, o, h, w))
                .collect();
        }
        ensure!(!ctxs.is_empty(), "Z-Image DiT: no conditioning");
        let mut ncs = Vec::with_capacity(ctxs.len());
        for ctx in ctxs {
            let [nc, cw] = ctx.shape.dims2("text states")?;
            ensure!(
                nc > 0 && cw == self.cap_norm.numel() && ctx.dt == DType::F32,
                "Z-Image DiT: text states {:?} {:?}, expected F32 [tokens, {}]",
                ctx.dt,
                ctx.shape,
                self.cap_norm.numel()
            );
            ncs.push(nc);
        }
        let (d, heads) = (self.d, self.heads);
        let (hp, wp) = (h / PATCH, w / PATCH);
        let ni = hp * wp;
        let nip = pad_to(ni);
        // each conditioning's padded caption length, and where its rows start in each stacked stage: the captions
        // (context refiner), the images (noise refiner), and [caption, image] (the layers)
        let ncps: Vec<usize> = ncs.iter().map(|&nc| pad_to(nc)).collect();
        let starts = |len: &dyn Fn(usize) -> usize| -> Vec<(usize, usize)> {
            let mut at = 0;
            (0..ncps.len())
                .map(|b| {
                    let r = (at, len(b));
                    at += len(b);
                    r
                })
                .collect()
        };
        let cap_segs = starts(&|b| ncps[b]);
        let img_segs = starts(&|_| nip);
        let joint_segs = starts(&|b| ncps[b] + nip);
        let (ncap, nimg, n) = (
            ncps.iter().sum::<usize>(),
            nip * ncps.len(),
            ncps.iter().map(|c| c + nip).sum::<usize>(),
        );
        let _pass = self.res.stream(&e.weights, self.block_weights())?;
        let stream = _pass.is_some();
        let zk = |name: &str| dev.function(&ZIMAGE, name);
        // rows [from, to) of `o` ([_, d]) filled with `pad`
        let fill = |o: &Tensor, from: usize, to: usize, pad: &Tensor| -> Result<()> {
            if to > from {
                let (op, pp, di, nn) = (
                    o.ptr() + (from * d * 4) as u64,
                    pad.ptr(),
                    d as i32,
                    ((to - from) * d) as u64,
                );
                launch(
                    dev,
                    &zk("zi_rows")?,
                    (blocks_for((to - from) * d), 1, 1),
                    256,
                    0,
                    &mut [arg(&op), arg(&pp), arg(&di), arg(&nn)],
                )?;
            }
            Ok(())
        };
        // rows of `src` ([count, d]) into `o` at row `at`
        let put = |o: &Tensor, at: usize, src: &Tensor| -> Result<()> {
            check(
                unsafe {
                    cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                        o.ptr() + (at * d * 4) as u64,
                        src.ptr(),
                        src.numel() * 4,
                        dev.cu_stream(),
                    )
                },
                "zimage rows",
            )
        };
        // the image: 2x2 patches as tokens, embedded, padded
        let tok = Tensor::alloc(dev, DType::F32, [ni, CH * PATCH * PATCH])?;
        {
            let (xp, tp, ci, hi, wi) = (x.ptr(), tok.ptr(), CH as i32, h as i32, w as i32);
            launch(
                dev,
                &zk("zi_patchify")?,
                (blocks_for(tok.numel()), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&tp), arg(&ci), arg(&hi), arg(&wi)],
            )?;
        }
        let xe = self.x_embedder.mm(e, &tok)?;
        drop(tok);
        trace("x_embedder", &xe)?;
        // (the same for every conditioning: embedded once, a copy each)
        let img = Tensor::alloc(dev, DType::F32, [nimg, d])?;
        for &(at, _) in &img_segs {
            put(&img, at, &xe)?;
            fill(&img, at + ni, at + nip, &self.x_pad)?;
        }
        drop(xe);
        // the caption: RMSNorm, linear, padded
        let cap = Tensor::alloc(dev, DType::F32, [ncap, d])?;
        for (b, ctx) in ctxs.iter().enumerate() {
            let ce = self
                .cap_embedder
                .mm(e, &ops::rms_norm(e, ctx, Some(&self.cap_norm), NORM_EPS)?)?;
            if b == 0 {
                trace("cap_embedder", &ce)?;
            }
            let at = cap_segs[b].0;
            put(&cap, at, &ce)?;
            fill(&cap, at + ncs[b], at + ncps[b], &self.cap_pad)?;
        }
        // the timestep's embedding (adaLN's input) and the final layer's scale
        let temb = ops::timestep_embedding(e, (1.0 - sigma) * 1000.0, T_DIM)?;
        let t = self.t_mlp.1.mm(e, &ops::silu(e, &self.t_mlp.0.mm(e, &temb)?)?)?;
        trace("t_embedder", &t)?;
        let final_scale = self.final_mod.mm(e, &ops::silu(e, &t)?)?;
        // positions: each conditioning's table (its caption's rows, then its image's), laid out as each stage stacks
        // its rows: the captions', the images', and the joint rows
        let tables: Vec<Vec<f32>> = ncps.iter().map(|&ncp| rope_table(ncp, hp, wp, nip - ni)).collect();
        let (mut pe_cap, mut pe_img, mut pe_joint) = (vec![], vec![], vec![]);
        for (t, &ncp) in tables.iter().zip(&ncps) {
            pe_cap.extend_from_slice(&t[..ncp * 128]);
            pe_img.extend_from_slice(&t[ncp * 128..]);
            pe_joint.extend_from_slice(t);
        }
        let (pe_cap, pe_img, pe_joint) = (
            Tensor::from_f32(dev, [ncap * 128], &pe_cap)?,
            Tensor::from_f32(dev, [nimg * 128], &pe_img)?,
            Tensor::from_f32(dev, [n * 128], &pe_joint)?,
        );
        let qk = zk_fn(dev, "qk_rope")?;
        let rms_mod = zk("zi_rms_mod")?;
        let gate_add = zk("zi_gate_add")?;
        let silu_mul = zk("zi_silu_mul")?;
        let i8k = |name: &str| dev.function(&ZIMAGE_I8, name);
        let (i8_nq, i8_qk, i8_gate, i8_swiq) = (i8k("zi8_nq")?, i8k("zi8_qk")?, i8k("zi8_gate_add")?, i8k("zi8_swiq")?);
        let rq = dev.function(&MOSS, "moss_rq")?;
        let f4k = |name: &str| dev.function(&ZIMAGE_FP4, name);
        let (f4_nq, f4_swiq, f4_swiq_b, f4_gate_add, f4_qk) = (
            f4k("zf4_nq")?,
            f4k("zf4_swiq")?,
            f4k("zf4_swiq_b")?,
            f4k("zf4_gate_add")?,
            f4k("zf4_qk")?,
        );
        // NVFP4 products written as bf16 (nearer the benchmark's picture than F32: 22.1 dB from its nvfp4 picture,
        // against 20.4)
        let f4_out = DType::BF16;
        let (k_zero, k_absmax, k_vscale) = (zk("zi_zero")?, zk("zi_absmax")?, zk("zi_vscale")?);
        let vmax = Tensor::alloc(dev, DType::F32, [1])?;
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        let attn = self.attn.map_or(attn, |m| m.apply(attn));
        let wb = |l: &Lin| -> Result<()> {
            if stream {
                for w in l.weights() {
                    e.weights.drop_gpu(&w)?;
                }
            }
            Ok(())
        };
        // one block on `x` ([rows, d]): `segs` its sequences ((first row, rows) each, attended each on its own), `pe`
        // a table row a row of x
        let block = |b: &Block, x: &Tensor, segs: &[(usize, usize)], pe: &Tensor| -> Result<()> {
            let rows = x.shape.0[0];
            // each sequence's q, k, v ([heads, its rows, HD]), filled by `fill_heads(src row, rows, q, k, v)`, attended
            // into its rows of `a`
            let attend_segs = |a: &Tensor, fill_heads: &FillHeads| -> Result<()> {
                let mut qkvs = Vec::with_capacity(segs.len());
                for &(r0, rs) in segs {
                    let (q, k, v) = (
                        Tensor::alloc(dev, DType::F32, [heads, rs, HD])?,
                        Tensor::alloc(dev, DType::F32, [heads, rs, HD])?,
                        Tensor::alloc(dev, DType::F32, [heads, rs, HD])?,
                    );
                    fill_heads(r0, rs, &q, &k, &v)?;
                    qkvs.push((q, k, v));
                }
                // V into FP16's range for the attention (Z-Image base's grows past it): scaled down by max(max |v| /
                // 16384, 1), over every sequence, and back up in the residual (linear in V), on the GPU
                let mp = vmax.ptr();
                launch(dev, &k_zero, (1, 1, 1), 1, 0, &mut [arg(&mp)])?;
                // (int8 attention scales V a channel itself: none needed)
                if !attn.int8_pv {
                    for (_, _, v) in &qkvs {
                        let (vp, nn) = (v.ptr(), v.numel() as u64);
                        launch(
                            dev,
                            &k_absmax,
                            (blocks_for(v.numel()).min(1024), 1, 1),
                            256,
                            0,
                            &mut [arg(&vp), arg(&mp), arg(&nn)],
                        )?;
                    }
                    for (_, _, v) in &qkvs {
                        let (vp, nn) = (v.ptr(), v.numel() as u64);
                        launch(
                            dev,
                            &k_vscale,
                            (blocks_for(v.numel()), 1, 1),
                            256,
                            0,
                            &mut [arg(&vp), arg(&mp), arg(&nn)],
                        )?;
                    }
                }
                for (&(r0, rs), (q, k, v)) in segs.iter().zip(&qkvs) {
                    ops::attention_into(e, q, k, v, &a.slice0(r0, rs)?, OutLayout::rows(heads, HD), attn)?;
                }
                Ok(())
            };
            let m = b.ada.as_ref().map(|(l, bias)| mm_bias(l, e, &t, bias)).transpose()?;
            let chunk = |k: usize| m.as_ref().map_or(0u64, |m| m.ptr() + (k * d * 4) as u64);
            let norm_mod = |w: &Tensor, scale: u64| -> Result<Tensor> {
                let o = Tensor::alloc(dev, DType::F32, [rows, d])?;
                let (xp, wp, op, di) = (x.ptr(), w.ptr(), o.ptr(), d as i32);
                launch(
                    dev,
                    &rms_mod,
                    (rows as u32, 1, 1),
                    256,
                    0,
                    &mut [arg(&xp), arg(&wp), arg(&scale), arg(&op), arg(&di), arg(&NORM_EPS)],
                )?;
                Ok(o)
            };
            let add_gated = |y: &Tensor, w: &Tensor, gate: u64, scaled: u64| -> Result<()> {
                let (xp, yp, wp, di) = (x.ptr(), y.ptr(), w.ptr(), d as i32);
                launch(
                    dev,
                    if y.dt == DType::BF16 { &f4_gate_add } else { &gate_add },
                    (rows as u32, 1, 1),
                    256,
                    0,
                    &mut [
                        arg(&xp),
                        arg(&yp),
                        arg(&wp),
                        arg(&gate),
                        arg(&di),
                        arg(&NORM_EPS),
                        arg(&scaled),
                    ],
                )
            };
            // a block whose linears are all int8 convrot: fused (kernels/zimage_i8.cu), the same arithmetic
            if let (Some(wq), Some(wo), Some(w1), Some(w2), Some(w3)) =
                (b.qkv.int8(), b.out.int8(), b.w1.int8(), b.w2.int8(), b.w3.int8())
            {
                let ri = rows as u32;
                // norm (and modulation), rotation, quantization: the int8 rows and their scales
                let nq = |w: &Tensor, scale: u64| -> Result<(Tensor, Tensor)> {
                    let (q8, xs) = (
                        Tensor::alloc(dev, DType::I8, [rows, d])?,
                        Tensor::alloc(dev, DType::F32, [rows])?,
                    );
                    let (xp, wp, qp, sp, di) = (x.ptr(), w.ptr(), q8.ptr(), xs.ptr(), d as i32);
                    launch(
                        dev,
                        &i8_nq,
                        (ri, 1, 1),
                        256,
                        (d * 4) as u32,
                        &mut [
                            arg(&xp),
                            arg(&wp),
                            arg(&scale),
                            arg(&qp),
                            arg(&sp),
                            arg(&di),
                            arg(&NORM_EPS),
                        ],
                    )?;
                    Ok((q8, xs))
                };
                let gated = |c: &Tensor, xs: &Tensor, ws: &Tensor, w: &Tensor, gate: u64, scaled: u64| -> Result<()> {
                    let (xp, cp, sp, wsp, wp, di) = (x.ptr(), c.ptr(), xs.ptr(), ws.ptr(), w.ptr(), d as i32);
                    launch(
                        dev,
                        &i8_gate,
                        (ri, 1, 1),
                        256,
                        (d * 4) as u32,
                        &mut [
                            arg(&xp),
                            arg(&cp),
                            arg(&sp),
                            arg(&wsp),
                            arg(&wp),
                            arg(&gate),
                            arg(&di),
                            arg(&NORM_EPS),
                            arg(&scaled),
                        ],
                    )
                };
                // attention: q, k, v straight from the int32 product
                let (q8, xs) = nq(&b.attn_norm1, chunk(0))?;
                let c = ops::matmul(e, &q8, wq.0, Precision::F32)?;
                drop(q8);
                let a = Tensor::alloc(dev, DType::F32, [rows, d])?;
                attend_segs(&a, &|r0, rs, q, k, v| {
                    let (cp, sp, wsp, ld, nall, pep, none) = (
                        c.ptr() + (r0 * 3 * d * 4) as u64,
                        xs.ptr() + (r0 * 4) as u64,
                        wq.1.ptr(),
                        (3 * d) as i64,
                        rs as i32,
                        pe.ptr() + (r0 * 128 * 4) as u64,
                        0u64,
                    );
                    for (i, (dst, norm, rope)) in [(q, b.qn.ptr(), pep), (k, b.kn.ptr(), pep), (v, none, none)]
                        .into_iter()
                        .enumerate()
                    {
                        let (ci, dp) = ((i * d) as i32, dst.ptr());
                        launch(
                            dev,
                            &i8_qk,
                            (rs as u32, heads as u32, 1),
                            64,
                            0,
                            &mut [
                                arg(&cp),
                                arg(&sp),
                                arg(&wsp),
                                arg(&ld),
                                arg(&ci),
                                arg(&norm),
                                arg(&QK_EPS),
                                arg(&rope),
                                arg(&dp),
                                arg(&nall),
                            ],
                        )?;
                    }
                    Ok(())
                })?;
                drop((c, xs));
                let (q8, xs) = (
                    Tensor::alloc(dev, DType::I8, [rows, d])?,
                    Tensor::alloc(dev, DType::F32, [rows])?,
                );
                {
                    let (ap, qp, sp, di) = (a.ptr(), q8.ptr(), xs.ptr(), d as i32);
                    launch(
                        dev,
                        &rq,
                        (ri, 1, 1),
                        256,
                        (d * 4) as u32,
                        &mut [arg(&ap), arg(&qp), arg(&sp), arg(&di)],
                    )?;
                }
                drop(a);
                gated(
                    &ops::matmul(e, &q8, wo.0, Precision::F32)?,
                    &xs,
                    wo.1,
                    &b.attn_norm2,
                    chunk(1),
                    vmax.ptr(),
                )?;
                drop((q8, xs));
                // feed-forward: silu(w1 h) * w3 h rotated and quantized for w2 in one pass
                let (q8, xs) = nq(&b.ffn_norm1, chunk(2))?;
                let (c1, c3) = (
                    ops::matmul(e, &q8, w1.0, Precision::F32)?,
                    ops::matmul(e, &q8, w3.0, Precision::F32)?,
                );
                drop(q8);
                let f = c1.shape.0[1];
                let (q8f, xsf) = (
                    Tensor::alloc(dev, DType::I8, [rows, f])?,
                    Tensor::alloc(dev, DType::F32, [rows])?,
                );
                {
                    let (c1p, c3p, sp, w1p, w3p, qp, s2p, fi) = (
                        c1.ptr(),
                        c3.ptr(),
                        xs.ptr(),
                        w1.1.ptr(),
                        w3.1.ptr(),
                        q8f.ptr(),
                        xsf.ptr(),
                        f as i32,
                    );
                    launch(
                        dev,
                        &i8_swiq,
                        (ri, 1, 1),
                        256,
                        (f * 4) as u32,
                        &mut [
                            arg(&c1p),
                            arg(&c3p),
                            arg(&sp),
                            arg(&w1p),
                            arg(&w3p),
                            arg(&qp),
                            arg(&s2p),
                            arg(&fi),
                        ],
                    )?;
                }
                drop((c1, c3, xs));
                gated(
                    &ops::matmul(e, &q8f, w2.0, Precision::F32)?,
                    &xsf,
                    w2.1,
                    &b.ffn_norm2,
                    chunk(3),
                    0,
                )?;
                for l in b.lins() {
                    wb(l)?;
                }
                return Ok(());
            }
            // x normed (and modulated) for an NVFP4 linear on an fp4 GPU: quantized in the same pass (the same
            // arithmetic as norm_mod, then fp8::quantize_nvfp4)
            let nq4 = |w: &Tensor, scale: u64, g: f32| -> Result<(Tensor, Tensor)> {
                let q = Tensor::alloc(dev, DType::U8, [rows, d / 2])?;
                let sc = Tensor::zeros(dev, DType::F8E4M3, [rows.div_ceil(128) * 128, (d / 16).div_ceil(4) * 4])?;
                let (xp, wp, qp, sp, di) = (x.ptr(), w.ptr(), q.ptr(), sc.ptr(), d as i32);
                launch(
                    dev,
                    &f4_nq,
                    (rows as u32, 1, 1),
                    256,
                    0,
                    &mut [
                        arg(&xp),
                        arg(&wp),
                        arg(&scale),
                        arg(&qp),
                        arg(&sp),
                        arg(&g),
                        arg(&di),
                        arg(&NORM_EPS),
                    ],
                )?;
                Ok((q, sc))
            };
            // a linear of x normed (and modulated)
            let normed_mm = |l: &Lin, w: &Tensor, scale: u64| -> Result<Tensor> {
                match l.fp4(e) {
                    Some((wt, sc, global, input)) => fp8::matmul_nvfp4_to(
                        e,
                        &nq4(w, scale, input)?,
                        wt,
                        sc,
                        fp8::Alpha::Host(input * global),
                        f4_out,
                    ),
                    None => l.mm(e, &norm_mod(w, scale)?),
                }
            };
            // attention
            let qkv = normed_mm(&b.qkv, &b.attn_norm1, chunk(0))?;
            let a = Tensor::alloc(dev, DType::F32, [rows, d])?;
            attend_segs(&a, &|r0, rs, q, k, v| {
                let (sp, ld, nall, zero, pep, none) = (
                    qkv.ptr() + (r0 * 3 * d * qkv.dt.size()) as u64,
                    (3 * d) as i64,
                    rs as i32,
                    0i32,
                    pe.ptr() + (r0 * 128 * 4) as u64,
                    0u64,
                );
                for (i, (dst, norm, rope)) in [(q, b.qn.ptr(), pep), (k, b.kn.ptr(), pep), (v, none, none)]
                    .into_iter()
                    .enumerate()
                {
                    let (ci, dp) = ((i * d) as i32, dst.ptr());
                    launch(
                        dev,
                        if qkv.dt == DType::BF16 { &f4_qk } else { &qk },
                        (rs as u32, heads as u32, 1),
                        64,
                        0,
                        &mut [
                            arg(&sp),
                            arg(&ld),
                            arg(&ci),
                            arg(&norm),
                            arg(&QK_EPS),
                            arg(&rope),
                            arg(&dp),
                            arg(&nall),
                            arg(&zero),
                        ],
                    )?;
                }
                Ok(())
            })?;
            drop(qkv);
            let y = match b.out.fp4(e) {
                Some((wt, sc, global, input)) => fp8::matmul_nvfp4_to(
                    e,
                    &fp8::quantize_nvfp4(e, &a, input)?,
                    wt,
                    sc,
                    fp8::Alpha::Host(input * global),
                    f4_out,
                )?,
                None => b.out.mm(e, &a)?,
            };
            add_gated(&y, &b.attn_norm2, chunk(1), vmax.ptr())?;
            drop(a);
            // feed-forward: w1 and w3 of the normed input (NVFP4 ones sharing an input scale: one quantized input)
            let (u1, u3) = match (b.w1.fp4(e), b.w3.fp4(e)) {
                (Some((w1, s1, g1, i1)), Some((w3, s3, g3, i3))) if i1 == i3 => {
                    let xq = nq4(&b.ffn_norm1, chunk(2), i1)?;
                    (
                        fp8::matmul_nvfp4_to(e, &xq, w1, s1, fp8::Alpha::Host(i1 * g1), f4_out)?,
                        fp8::matmul_nvfp4_to(e, &xq, w3, s3, fp8::Alpha::Host(i3 * g3), f4_out)?,
                    )
                }
                _ => (
                    normed_mm(&b.w1, &b.ffn_norm1, chunk(2))?,
                    normed_mm(&b.w3, &b.ffn_norm1, chunk(2))?,
                ),
            };
            // silu(u1) * u3 into w2 (an NVFP4 w2 on an fp4 GPU: quantized in the same pass)
            // (bf16 products only into an fp4 w2, both of one type: otherwise F32)
            let (u1, u3) = if u1.dt != u3.dt || (u1.dt == DType::BF16 && b.w2.fp4(e).is_none()) {
                (ops::cast(e, &u1, DType::F32)?, ops::cast(e, &u3, DType::F32)?)
            } else {
                (u1, u3)
            };
            let y = match b.w2.fp4(e) {
                Some((w2, s2, g2, i2)) => {
                    let [r, f] = u1.shape.dims2("w1 output")?;
                    let q = Tensor::alloc(dev, DType::U8, [r, f / 2])?;
                    let sc = Tensor::zeros(dev, DType::F8E4M3, [r.div_ceil(128) * 128, (f / 16).div_ceil(4) * 4])?;
                    let (ap, bp, qp, sp, ru, fu) = (u1.ptr(), u3.ptr(), q.ptr(), sc.ptr(), r as u64, f as u64);
                    launch(
                        dev,
                        if u1.dt == DType::BF16 { &f4_swiq_b } else { &f4_swiq },
                        (blocks_for(r * f / 16), 1, 1),
                        256,
                        0,
                        &mut [arg(&ap), arg(&bp), arg(&qp), arg(&sp), arg(&i2), arg(&ru), arg(&fu)],
                    )?;
                    drop((u1, u3));
                    fp8::matmul_nvfp4_to(e, &(q, sc), w2, s2, fp8::Alpha::Host(i2 * g2), f4_out)?
                }
                None => {
                    let (ap, bp, nn) = (u1.ptr(), u3.ptr(), u1.numel() as u64);
                    launch(
                        dev,
                        &silu_mul,
                        (blocks_for(u1.numel()), 1, 1),
                        256,
                        0,
                        &mut [arg(&ap), arg(&bp), arg(&nn)],
                    )?;
                    drop(u3);
                    b.w2.mm(e, &u1)?
                }
            };
            add_gated(&y, &b.ffn_norm2, chunk(3), 0)?;
            for l in b.lins() {
                wb(l)?;
            }
            Ok(())
        };
        for (i, b) in self.context_refiner.iter().enumerate() {
            block(b, &cap, &cap_segs, &pe_cap)?;
            trace(&format!("context_refiner.{i}"), &cap)?;
        }
        for (i, b) in self.noise_refiner.iter().enumerate() {
            block(b, &img, &img_segs, &pe_img)?;
            trace(&format!("noise_refiner.{i}"), &img)?;
        }
        let joint = Tensor::alloc(dev, DType::F32, [n, d])?;
        for b in 0..ncps.len() {
            put(&joint, joint_segs[b].0, &cap.slice0(cap_segs[b].0, ncps[b])?)?;
            put(&joint, joint_segs[b].0 + ncps[b], &img.slice0(img_segs[b].0, nip)?)?;
        }
        drop((cap, img));
        for (i, b) in self.layers.iter().enumerate() {
            block(b, &joint, &joint_segs, &pe_joint)?;
            trace(&format!("layers.{i}"), &joint)?;
        }
        // the final layer: LayerNorm * (1 + scale), linear; the image's patches back to [16, h, w], negated
        let zero = Tensor::zeros(dev, DType::F32, [d])?;
        let nrm = Tensor::alloc(dev, DType::F32, [n, d])?;
        {
            let (xp, sp, cp, op, di) = (joint.ptr(), zero.ptr(), final_scale.ptr(), nrm.ptr(), d as i32);
            launch(
                dev,
                &zk_fn(dev, "ln_mod")?,
                (n as u32, 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&sp), arg(&cp), arg(&op), arg(&di), arg(&FINAL_EPS)],
            )?;
        }
        drop(joint);
        let out = self.final_linear.mm(e, &nrm)?;
        trace("final_layer", &out)?;
        (0..ncps.len())
            .map(|b| {
                let o = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
                let (tp, op, ci, hi, wi, off) = (
                    out.ptr(),
                    o.ptr(),
                    CH as i32,
                    h as i32,
                    w as i32,
                    (joint_segs[b].0 + ncps[b]) as i32,
                );
                launch(
                    dev,
                    &zk("zi_unpatchify_neg")?,
                    (blocks_for(o.numel()), 1, 1),
                    256,
                    0,
                    &mut [arg(&tp), arg(&op), arg(&ci), arg(&hi), arg(&wi), arg(&off)],
                )?;
                Ok(o)
            })
            .collect()
    }

    /// Puts a parked model's block weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.block_weights()).map(|_| ())
    }

    /// Takes a resident parked model's block weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }
}

/// A kernel of FLUX.2's that Z-Image shares (qk_rope, ln_mod).
fn zk_fn(dev: &std::sync::Arc<crate::device::Device>, name: &str) -> Result<cudarc::driver::CudaFunction> {
    dev.function(&FLUX2, name)
}

#[cfg(test)]
mod tests {
    use super::rope_table;

    #[test]
    fn caption_then_image_then_pads() {
        // 2 caption tokens, a 1 x 2 image, one pad
        let t = rope_table(2, 1, 2, 1);
        assert_eq!(t.len(), 5 * 128);
        let pair = |token: usize, k: usize| (t[token * 128 + 2 * k], t[token * 128 + 2 * k + 1]);
        let at = |p: f64| (p.cos() as f32, p.sin() as f32);
        // caption token 1 at (2, 0, 0): axis 0's first frequency is 1
        assert_eq!(pair(1, 0), at(2.0));
        assert_eq!(pair(1, 16), at(0.0));
        // image token (0, 1) at (3, 0, 1): axis 2 starts at pair 16 + 24
        assert_eq!(pair(3, 0), at(3.0));
        assert_eq!(pair(3, 40), at(1.0));
        // the pad at (0, 0, 0)
        assert_eq!(pair(4, 0), at(0.0));
        // axis 1's second frequency: 256^(-2/48)
        let t2 = rope_table(0, 2, 1, 0);
        assert_eq!(t2[128 + 2 * 17], ((256f64).powf(-(2.0 / 48.0))).cos() as f32);
    }
}
