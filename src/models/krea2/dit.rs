//! Krea 2's diffusion model (a single-stream DiT): the latent ([16, h, w], Wan 2.1's latents) as 2x2 patch tokens (64
//! values each, element channel * 4 + py * 2 + px) embedded by `first`; the text encoder's 12 tapped layers ([tokens,
//! 12 x 2560]) through the text adapter (`txtfusion`: two blocks across each token's 12 layers, a learned mix of the
//! 12, two blocks across the tokens; no RoPE, no mask) and `txtmlp` (RMSNorm, linear, tanh GELU, linear); then the
//! blocks on [text, image].
//!
//! A block (AdaLN-single: one modulation for the model, `tproj` of the timestep, plus each block's own `mod.lin`):
//! `x += pregate * attn((1 + prescale) * prenorm(x) + preshift)`, the same for the SwiGLU MLP (`down(silu(gate x) * up
//! x)`) with the post- six. Attention: q, k, v and a gate, each a linear of the block's input; q/k RMSNorm per head;
//! RoPE on adjacent pairs, axes (32, 48, 48), theta 1000, text tokens at (0, 0, 0) and image token (r, c) at (0, r,
//! c); grouped-query (48 query heads, 12 key/value heads of 128); the output times sigmoid(gate), then `wo`. The text
//! adapter's blocks are the same without modulation. Every RMSNorm's weight is stored zero-centred (1 + w), eps 1e-5.
//! The last layer: `(1 + scale) * norm(x) + shift`, scale and shift the timestep's `tmlp` output plus `last.modulation`,
//! then a linear to the patch. The timestep is sigma * 1000 in the embedding (FLUX's convention); the output is the
//! velocity, so the denoised latent is x - sigma * out.
//!
//! Every linear goes through the shared linear (models::linear): the blocks' and the text adapter's in any format it
//! reads; the small ones (`first`, the time and text MLPs, the last layer) as the file stores them, bf16 or F32. The
//! blocks' weights may be parked and streamed a block at a time, as the other models' are.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, Step, bf16_mm};
use crate::models::lora::Mat;
use crate::ops::{self, AttnMode, AttnOpts, OutLayout};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

pub(crate) static KREA2: KernelSource = KernelSource {
    name: "krea2",
    src: include_str!("../../../kernels/krea2.cu"),
    no_fma: false,
};

/// The int8 convrot blocks' fused kernels, after the int8 helpers and Z-Image's kernels they use (kernels/fx_kernels.cu,
/// kernels/zimage_i8.cu).
pub(crate) static KREA2_I8: KernelSource = KernelSource {
    name: "krea2_i8",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/zimage_i8.cu"),
        "\n",
        include_str!("../../../kernels/krea2_i8.cu")
    ),
    no_fma: false,
};

const HD: usize = 128;
/// latent channels (Wan 2.1's)
pub const CH: usize = 16;
const PATCH: usize = 2;
const EPS: f32 = 1e-5;
const THETA: f64 = 1000.0;
const AXES: [usize; 3] = [32, 48, 48];
const T_DIM: usize = 256;
/// The text encoder's layers the adapter mixes, and its width.
pub const TXT_LAYERS: usize = 12;
pub const TXT_DIM: usize = 2560;

type Lin = Linear;

fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Lin> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, "Krea 2")
}

/// An RMSNorm's weight as it multiplies: 1 + the stored value, `len` of them.
fn norm(e: &Engine, ck: &Checkpoint, name: &str, len: usize) -> Result<Tensor> {
    let v: Vec<f32> = ck.read_f32(name)?.into_iter().map(|w| 1.0 + w).collect();
    ensure!(v.len() == len, "Krea 2: {name} has {} values, expected {len}", v.len());
    Tensor::from_f32(&e.dev, [len], &v)
}

/// A file's small tensor of `len` values, F32 on the GPU.
fn values(e: &Engine, ck: &Checkpoint, name: &str, len: usize) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == len, "Krea 2: {name} has {} values, expected {len}", v.len());
    Tensor::from_f32(&e.dev, [len], &v)
}

fn kfn(e: &Engine, name: &str) -> Result<cudarc::driver::CudaFunction> {
    e.dev.function(&KREA2, name)
}

/// y[r][c] += b[c]
fn add_bias(e: &Engine, y: &Tensor, b: &Tensor) -> Result<()> {
    ensure!(
        y.shape.dims2("Krea 2 bias")?[1] == b.numel(),
        "Krea 2: a bias of {} for {:?}",
        b.numel(),
        y.shape
    );
    let (yp, bp, d, n) = (y.ptr(), b.ptr(), b.numel() as i32, y.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "k2_bias")?,
        (blocks_for(y.numel()), 1, 1),
        256,
        0,
        &mut [arg(&yp), arg(&bp), arg(&d), arg(&n)],
    )
}

/// x = gelu(x) (tanh), in place
fn gelu(e: &Engine, x: &Tensor) -> Result<()> {
    let (xp, n) = (x.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, "k2_gelu_tanh")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&n)],
    )
}

/// A loaded linear with a bias (`first`, the time and text MLPs, the last layer): bf16 or F32, as the file has it.
#[derive(Clone)]
struct Biased {
    /// the file's weight, or a LoRA merge's copy
    w: Mat,
    b: Tensor,
}

impl Biased {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, n: usize, k: usize) -> Result<Biased> {
        let w = e.weights.load(ck, &format!("{pre}.weight"), Convert::None)?;
        let b = values(e, ck, &format!("{pre}.bias"), n)?;
        ensure!(
            w.shape.0 == [n, k],
            "Krea 2: {pre}.weight is {:?}, where the model has {n} outputs of {k} inputs",
            w.shape
        );
        Ok(Biased { w: Mat::W(w), b })
    }

    /// x . W^T + b: an F32 weight multiplied in F32, a bf16 one with x rounded to bf16 (F32 accumulation).
    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let y = match &self.w {
            Mat::W(w) => bf16_mm(e, x, w)?,
            Mat::T(t) if t.dt == DType::F32 => ops::matmul(e, x, t, ops::Precision::F32)?,
            Mat::T(t) => ops::matmul(e, &ops::cast(e, x, DType::BF16)?, t, ops::Precision::F32)?,
        };
        add_bias(e, &y, &self.b)?;
        Ok(y)
    }

    /// This layer with a LoRA patch merged (in the weight's own dtype).
    fn merged(&self, e: &Engine, p: &crate::models::moss::lora::Patch) -> Result<Biased> {
        Ok(Biased {
            w: Mat::T(crate::models::lora::merge_plain(e, &self.w, p)?),
            b: self.b.clone(),
        })
    }
}

/// Attention's linears and its per-head norms.
#[derive(Clone)]
struct Attn {
    wq: Lin,
    wk: Lin,
    wv: Lin,
    gate: Lin,
    wo: Lin,
    qn: Tensor,
    kn: Tensor,
    heads: usize,
    kv_heads: usize,
}

/// The SwiGLU MLP's linears.
#[derive(Clone)]
struct Mlp {
    gate: Lin,
    up: Lin,
    down: Lin,
}

/// A block: its norms, attention and MLP, and (the main blocks) its own modulation, added to the model's.
#[derive(Clone)]
struct Block {
    pre: Tensor,
    post: Tensor,
    attn: Attn,
    mlp: Mlp,
    /// [6 d]: prescale, preshift, pregate, postscale, postshift, postgate
    modulation: Option<Tensor>,
}

impl Block {
    fn load(
        e: &Engine,
        ck: &Checkpoint,
        pre: &str,
        res: Residency,
        d: usize,
        heads: usize,
        modulated: bool,
    ) -> Result<Block> {
        let lin = |n: &str| load_lin(e, ck, &format!("{pre}.{n}"), res);
        let wk = lin("attn.wk")?;
        let kv_heads = wk.dims()[0] / HD;
        ensure!(
            kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "Krea 2: {pre} has {heads} query heads and {kv_heads} key/value heads"
        );
        let b = Block {
            pre: norm(e, ck, &format!("{pre}.prenorm.scale"), d)?,
            post: norm(e, ck, &format!("{pre}.postnorm.scale"), d)?,
            attn: Attn {
                wq: lin("attn.wq")?,
                wk,
                wv: lin("attn.wv")?,
                gate: lin("attn.gate")?,
                wo: lin("attn.wo")?,
                qn: norm(e, ck, &format!("{pre}.attn.qknorm.qnorm.scale"), HD)?,
                kn: norm(e, ck, &format!("{pre}.attn.qknorm.knorm.scale"), HD)?,
                heads,
                kv_heads,
            },
            mlp: Mlp {
                gate: lin("mlp.gate")?,
                up: lin("mlp.up")?,
                down: lin("mlp.down")?,
            },
            modulation: if modulated {
                Some(values(e, ck, &format!("{pre}.mod.lin"), 6 * d)?)
            } else {
                None
            },
        };
        let what = |n: &str| format!("Krea 2: {pre}.{n}");
        let f = b.mlp.gate.dims()[0];
        b.attn.wq.expect(heads * HD, d, &what("attn.wq"))?;
        b.attn.wk.expect(kv_heads * HD, d, &what("attn.wk"))?;
        b.attn.wv.expect(kv_heads * HD, d, &what("attn.wv"))?;
        b.attn.gate.expect(d, d, &what("attn.gate"))?;
        b.attn.wo.expect(d, heads * HD, &what("attn.wo"))?;
        b.mlp.gate.expect(f, d, &what("mlp.gate"))?;
        b.mlp.up.expect(f, d, &what("mlp.up"))?;
        b.mlp.down.expect(d, f, &what("mlp.down"))?;
        Ok(b)
    }

    /// Its linears' int8 convrot weights and row scales, when all are int8 convrot (the fused path): wq, wk, wv,
    /// gate, wo, the MLP's gate, up, down.
    fn int8(&self) -> Option<[(&Weight, &Tensor); 8]> {
        let l = self.lins();
        let v: Vec<(&Weight, &Tensor)> = l.iter().filter_map(|l| l.int8()).collect();
        v.try_into().ok()
    }

    fn lins(&self) -> [&Lin; 8] {
        let (a, m) = (&self.attn, &self.mlp);
        [&a.wq, &a.wk, &a.wv, &a.gate, &a.wo, &m.gate, &m.up, &m.down]
    }
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    blocks: Vec<Block>,
    layerwise: Vec<Block>,
    refiner: Vec<Block>,
    /// the mix of the text encoder's layers ([TXT_LAYERS])
    projector: Tensor,
    first: Biased,
    tmlp: (Biased, Biased),
    tproj: Biased,
    txt_norm: Tensor,
    txtmlp: (Biased, Biased),
    last_norm: Tensor,
    last_linear: Biased,
    /// [2 d]: the last layer's scale and shift, added to the timestep's
    last_mod: Tensor,
    res: Residence,
    /// LoRA-merged weights this model uses (parked in the weight store)
    owned: crate::models::lora::Owned,
    attn: Option<AttnMode>,
}

/// The RoPE table for a pass: `txt` text tokens at (0, 0, 0), then the image's h x w tokens at (0, r, c), then each
/// reference's (`refs`: their sides in patches) at (its index from 1, r, c). Per token 64 (cos, sin) pairs, axis by axis
/// (16, 24, 24 frequencies: theta^(-2k / axis)), in f64 rounded to f32 (FLUX's EmbedND).
pub fn rope_table(txt: usize, h: usize, w: usize, refs: &[(usize, usize)]) -> Vec<f32> {
    let mut t = Vec::with_capacity((txt + h * w) * 128);
    let mut push = |pos: [f64; 3]| {
        for (p, &dim) in pos.iter().zip(&AXES) {
            for k in 0..dim / 2 {
                let omega = 1.0 / THETA.powf((2 * k) as f64 / dim as f64);
                let a = p * omega;
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    };
    for _ in 0..txt {
        push([0.0; 3]);
    }
    for r in 0..h {
        for c in 0..w {
            push([0.0, r as f64, c as f64]);
        }
    }
    for (k, &(rh, rw)) in refs.iter().enumerate() {
        for r in 0..rh {
            for c in 0..rw {
                push([(k + 1) as f64, r as f64, c as f64]);
            }
        }
    }
    t
}

impl Dit {
    /// Opens the checkpoint: the blocks' (and the text adapter's) weights with residency `res` (`Park`: streamed a
    /// block at a time unless made resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let fw = ck.get("first.weight")?.shape.clone();
        ensure!(
            fw.len() == 2 && fw[1] == CH * PATCH * PATCH,
            "Krea 2: first takes {:?}, expected {}",
            fw,
            CH * PATCH * PATCH
        );
        let d = fw[0];
        ensure!(d > 0 && d % HD == 0, "Krea 2: width {d} is not whole heads of {HD}");
        let count = |pre: &str| {
            (0..)
                .take_while(|i| ck.tensors.contains_key(&format!("{pre}.{i}.prenorm.scale")))
                .count()
        };
        let blocks = |pre: &str, width: usize, modulated: bool| {
            (0..count(pre))
                .map(|i| Block::load(e, &ck, &format!("{pre}.{i}"), res, width, width / HD, modulated))
                .collect::<Result<Vec<_>>>()
        };
        let (blocks_, layerwise, refiner) = (
            blocks("blocks", d, true)?,
            blocks("txtfusion.layerwise_blocks", TXT_DIM, false)?,
            blocks("txtfusion.refiner_blocks", TXT_DIM, false)?,
        );
        ensure!(
            !blocks_.is_empty() && !layerwise.is_empty() && !refiner.is_empty(),
            "Krea 2: {} blocks, {} layer-wise and {} refiner blocks in the text adapter",
            blocks_.len(),
            layerwise.len(),
            refiner.len()
        );
        Ok(Dit {
            d,
            blocks: blocks_,
            layerwise,
            refiner,
            projector: values(e, &ck, "txtfusion.projector.weight", TXT_LAYERS)?,
            first: Biased::load(e, &ck, "first", d, CH * PATCH * PATCH)?,
            tmlp: (
                Biased::load(e, &ck, "tmlp.0", d, T_DIM)?,
                Biased::load(e, &ck, "tmlp.2", d, d)?,
            ),
            tproj: Biased::load(e, &ck, "tproj.1", 6 * d, d)?,
            txt_norm: norm(e, &ck, "txtmlp.0.scale", TXT_DIM)?,
            txtmlp: (
                Biased::load(e, &ck, "txtmlp.1", d, TXT_DIM)?,
                Biased::load(e, &ck, "txtmlp.3", d, d)?,
            ),
            last_norm: norm(e, &ck, "last.norm.scale", d)?,
            last_linear: Biased::load(e, &ck, "last.linear", CH * PATCH * PATCH, d)?,
            last_mod: values(e, &ck, "last.modulation.lin", 2 * d)?,
            res: Residence::new(res),
            owned: vec![],
            attn: None,
        })
    }

    /// The modules a LoRA may name, by the checkpoint's names and diffusers' (each mapped to the other): every block's
    /// and the text adapter's attention (wq, wk, wv, gate, wo; to_q, to_k, to_v, to_gate, to_out[.0]) and MLP (gate,
    /// up, down; ff.*), and the small layers (first, the time and text MLPs, the projector, the last linear).
    fn lora_modules(&self) -> Vec<crate::models::lora::Module> {
        let mut v = vec![];
        for (ours, theirs, blocks) in [
            ("blocks", "transformer_blocks", &self.blocks),
            (
                "txtfusion.layerwise_blocks",
                "text_fusion.layerwise_blocks",
                &self.layerwise,
            ),
            ("txtfusion.refiner_blocks", "text_fusion.refiner_blocks", &self.refiner),
        ] {
            for (i, b) in blocks.iter().enumerate() {
                let names: [(&str, &[&str], &Lin); 8] = [
                    ("attn.wq", &["attn.to_q"], &b.attn.wq),
                    ("attn.wk", &["attn.to_k"], &b.attn.wk),
                    ("attn.wv", &["attn.to_v"], &b.attn.wv),
                    ("attn.gate", &["attn.to_gate"], &b.attn.gate),
                    ("attn.wo", &["attn.to_out.0", "attn.to_out"], &b.attn.wo),
                    ("mlp.gate", &["ff.gate"], &b.mlp.gate),
                    ("mlp.up", &["ff.up"], &b.mlp.up),
                    ("mlp.down", &["ff.down"], &b.mlp.down),
                ];
                for (n, aliases, lin) in names {
                    let [rows, k] = lin.dims();
                    let target = format!("{ours}.{i}.{n}");
                    v.push((target.clone(), target.clone(), 0, rows, rows, k));
                    for a in aliases {
                        v.push((format!("{theirs}.{i}.{a}"), target.clone(), 0, rows, rows, k));
                    }
                }
            }
        }
        for (ours, theirs, l) in [
            ("first", "img_in", &self.first),
            ("tmlp.0", "time_embed.linear_1", &self.tmlp.0),
            ("tmlp.2", "time_embed.linear_2", &self.tmlp.1),
            ("tproj.1", "time_mod_proj", &self.tproj),
            ("txtmlp.1", "txt_in.linear_1", &self.txtmlp.0),
            ("txtmlp.3", "txt_in.linear_2", &self.txtmlp.1),
            ("last.linear", "final_layer.linear", &self.last_linear),
        ] {
            let [rows, k] = match &l.w {
                Mat::W(w) => [w.shape.0[0], w.shape.0[1]],
                Mat::T(t) => [t.shape.0[0], t.shape.0[1]],
            };
            v.push((ours.to_string(), ours.to_string(), 0, rows, rows, k));
            v.push((theirs.to_string(), ours.to_string(), 0, rows, rows, k));
        }
        for n in ["txtfusion.projector", "text_fusion.projector"] {
            v.push((n.to_string(), "txtfusion.projector".to_string(), 0, 1, 1, TXT_LAYERS));
        }
        v
    }

    /// This model with a LoRA file merged at `strength` (a new model; this one is unchanged and shares its unpatched
    /// weights): a patched linear as models::linear merges it (bf16, fp8 and int8 become bf16, NVFP4 is requantized;
    /// with `keep`, an int8 one stays int8 and its block keeps the fused path), the small layers in their own dtype.
    /// The model must have been loaded parked (`Residency::Park`), as the engine loads it.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32, keep: bool) -> Result<Dit> {
        ensure!(self.res.parked(), "Krea 2: a LoRA merges into a parked model");
        let f =
            crate::models::lora::read_modules(path.as_ref(), strength, &self.lora_modules(), &[], "Krea 2's layers")?;
        let mut d = Dit {
            res: Residence::new(Residency::Park),
            ..self.clone()
        };
        for (target, p) in &f.patches {
            let small = match target.as_str() {
                "first" => Some(&mut d.first),
                "tmlp.0" => Some(&mut d.tmlp.0),
                "tmlp.2" => Some(&mut d.tmlp.1),
                "tproj.1" => Some(&mut d.tproj),
                "txtmlp.1" => Some(&mut d.txtmlp.0),
                "txtmlp.3" => Some(&mut d.txtmlp.1),
                "last.linear" => Some(&mut d.last_linear),
                _ => None,
            };
            if let Some(l) = small {
                *l = l.merged(e, p)?;
                continue;
            }
            if target == "txtfusion.projector" {
                let w = d.projector.reshape([1, TXT_LAYERS])?;
                d.projector = ops::add(e, &w, &p.product(e, false)?)?.reshape([TXT_LAYERS])?;
                continue;
            }
            // <group>.<i>.<linear path>, the group itself dotted for the text adapter's
            let (group, rest) = match target.strip_prefix("blocks.") {
                Some(r) => ("blocks", r),
                None => match target.strip_prefix("txtfusion.layerwise_blocks.") {
                    Some(r) => ("layerwise", r),
                    None => match target.strip_prefix("txtfusion.refiner_blocks.") {
                        Some(r) => ("refiner", r),
                        None => return Err(crate::Error::Checkpoint(format!("LoRA target {target}: not a layer"))),
                    },
                },
            };
            let (i, lin) = rest
                .split_once('.')
                .ok_or_else(|| crate::Error::Checkpoint(format!("LoRA target {target}: not a layer")))?;
            let blocks = match group {
                "blocks" => &mut d.blocks,
                "layerwise" => &mut d.layerwise,
                _ => &mut d.refiner,
            };
            let b = i
                .parse::<usize>()
                .ok()
                .and_then(|i| blocks.get_mut(i))
                .ok_or_else(|| crate::Error::Checkpoint(format!("LoRA target {target}: no such block")))?;
            let l = match lin {
                "attn.wq" => &mut b.attn.wq,
                "attn.wk" => &mut b.attn.wk,
                "attn.wv" => &mut b.attn.wv,
                "attn.gate" => &mut b.attn.gate,
                "attn.wo" => &mut b.attn.wo,
                "mlp.gate" => &mut b.mlp.gate,
                "mlp.up" => &mut b.mlp.up,
                "mlp.down" => &mut b.mlp.down,
                _ => return Err(crate::Error::Checkpoint(format!("LoRA target {target}: not a linear"))),
            };
            *l = l.merge(e, p, keep, &mut d.owned)?;
        }
        Ok(d)
    }

    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    /// The blocks' weights in the order a forward uses them (a stream fetches them in this order).
    fn block_weights(&self) -> Vec<Weight> {
        self.layerwise
            .iter()
            .chain(&self.refiner)
            .chain(&self.blocks)
            .flat_map(|b| b.lins().into_iter().flat_map(|l| l.weights()))
            .collect()
    }

    /// Whether the blocks pass through the GPU a forward at a time (parked and not resident).
    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    /// The model's output for latent `x` ([16, h, w] F32; an odd side padded to whole patches circularly) at `sigma`,
    /// conditioned on `ctx` ([tokens, 12 x 2560] F32, the text encoder's output): the velocity (denoised = x - sigma *
    /// out).
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, ctx: &Tensor) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, ctx, &[], &mut |_, _| Ok(()))
    }

    /// `forward` with reference latents (the model's own, [16, h', w'] each, sides even): appended after the image's
    /// tokens at RoPE index 1, 2, ..., and modulated as at timestep 0.
    pub fn forward_refs(&self, e: &Engine, x: &Tensor, sigma: f32, ctx: &Tensor, refs: &[Tensor]) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, ctx, refs, &mut |_, _| Ok(()))
    }

    /// `forward_refs`, `trace` seeing each stage's output by the checkpoint's module name (first, tmlp, tproj,
    /// txtfusion, txtmlp, blocks.i, last).
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        ctx: &Tensor,
        refs: &[Tensor],
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [c, h, w] = x.shape.dims3("latent")?;
        ensure!(
            c == CH && x.dt == DType::F32,
            "Krea 2: latent {:?} {:?}, expected F32 [{CH}, h, w]",
            x.dt,
            x.shape
        );
        if h % PATCH != 0 || w % PATCH != 0 {
            // (an odd side: run padded to whole patches circularly, the output cut back to the latent's size)
            let padded = crate::models::tiles::pad_to_patches(e, x, PATCH)?;
            let out = self.forward_traced(e, &padded, sigma, ctx, refs, trace)?;
            return crate::models::tiles::cut_to(e, &out, h, w);
        }
        let [nt, cw] = ctx.shape.dims2("text states")?;
        ensure!(
            nt > 0 && cw == TXT_LAYERS * TXT_DIM && ctx.dt == DType::F32,
            "Krea 2: text states {:?} {:?}, expected F32 [tokens, {}] (the text encoder's {TXT_LAYERS} layers)",
            ctx.dt,
            ctx.shape,
            TXT_LAYERS * TXT_DIM
        );
        let d = self.d;
        let (hp, wp) = (h / PATCH, w / PATCH);
        let ni = hp * wp;
        // (each padded to whole patches circularly: the first row or column repeated)
        let refs: Vec<Tensor> = refs
            .iter()
            .map(|r| crate::models::tiles::pad_to_patches(e, r, PATCH))
            .collect::<Result<_>>()?;
        let refs = &refs[..];
        let mut ref_sides = Vec::with_capacity(refs.len());
        for r in refs {
            let [rc, rh, rw] = r.shape.dims3("reference latent")?;
            ensure!(
                rc == CH && r.dt == DType::F32,
                "Krea 2: a reference latent of {:?} {:?}, expected F32 [{CH}, h, w]",
                r.dt,
                r.shape
            );
            ref_sides.push((rh / PATCH, rw / PATCH));
        }
        let nr: usize = ref_sides.iter().map(|(a, b)| a * b).sum();
        let n = nt + ni + nr;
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

        // the timestep: t (the last layer's) and the blocks' shared modulation
        let temb = ops::timestep_embedding(e, sigma * 1000.0, T_DIM)?;
        let t0 = self.tmlp.0.mm(e, &temb)?;
        gelu(e, &t0)?;
        let t = self.tmlp.1.mm(e, &t0)?;
        trace("tmlp", &t)?;
        let tg = Tensor::alloc(dev, DType::F32, [1, d])?;
        ops::copy_cols(e, &t, &tg, 0)?;
        gelu(e, &tg)?;
        let tvec = self.tproj.mm(e, &tg)?;
        trace("tproj", &tvec)?;
        // the references' modulation: the same at timestep 0
        let tvec0 = if refs.is_empty() {
            None
        } else {
            let t0 = self.tmlp.0.mm(e, &ops::timestep_embedding(e, 0.0, T_DIM)?)?;
            gelu(e, &t0)?;
            let t0 = self.tmlp.1.mm(e, &t0)?;
            gelu(e, &t0)?;
            Some(self.tproj.mm(e, &t0)?)
        };

        // the text: across each token's layers, mixed, across the tokens, then to the model's width
        // (a copy: the blocks add into their input, and the conditioning is the caller's)
        let mut txt = Tensor::alloc(dev, DType::F32, [nt * TXT_LAYERS, TXT_DIM])?;
        ops::copy_cols(e, &ctx.reshape([nt * TXT_LAYERS, TXT_DIM])?, &txt, 0)?;
        for b in &self.layerwise {
            txt = self.block(e, b, &txt, None, None, nt, TXT_LAYERS, None, opts, stream)?;
        }
        let mixed = Tensor::alloc(dev, DType::F32, [nt, TXT_DIM])?;
        {
            let (xp, pp, op, l, dd, total) = (
                txt.ptr(),
                self.projector.ptr(),
                mixed.ptr(),
                TXT_LAYERS as i32,
                TXT_DIM as i32,
                (nt * TXT_DIM) as u64,
            );
            launch(
                dev,
                &kfn(e, "k2_mix_layers")?,
                (blocks_for(nt * TXT_DIM), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&pp), arg(&op), arg(&l), arg(&dd), arg(&total)],
            )?;
        }
        let mut txt = mixed;
        for b in &self.refiner {
            txt = self.block(e, b, &txt, None, None, 1, nt, None, opts, stream)?;
        }
        trace("txtfusion", &txt)?;
        let tn = norm_mod(e, &txt, &self.txt_norm, None)?;
        let t1 = self.txtmlp.0.mm(e, &tn)?;
        gelu(e, &t1)?;
        let txt = self.txtmlp.1.mm(e, &t1)?;
        trace("txtmlp", &txt)?;

        // the image's tokens, then the references'
        let tokens = Tensor::alloc(dev, DType::F32, [ni + nr, CH * PATCH * PATCH])?;
        {
            let mut at = 0;
            for (lat, (lh, lw)) in std::iter::once((x, (hp, wp))).chain(refs.iter().zip(ref_sides.iter().copied())) {
                let dst = tokens.slice0(at, lh * lw)?;
                let (xp, op, ci, hi, wi) = (
                    lat.ptr(),
                    dst.ptr(),
                    CH as i32,
                    (lh * PATCH) as i32,
                    (lw * PATCH) as i32,
                );
                launch(
                    dev,
                    &kfn(e, "k2_patchify")?,
                    (blocks_for(dst.numel()), 1, 1),
                    256,
                    0,
                    &mut [arg(&xp), arg(&op), arg(&ci), arg(&hi), arg(&wi)],
                )?;
                at += lh * lw;
            }
        }
        let img = self.first.mm(e, &tokens)?;
        trace("first", &img)?;

        // [text, image, references]
        let x = Tensor::alloc(dev, DType::F32, [n, d])?;
        ops::copy_cols(e, &txt, &x.slice0(0, nt)?, 0)?;
        ops::copy_cols(e, &img, &x.slice0(nt, ni + nr)?, 0)?;
        let pe = Tensor::from_f32(dev, [n, 64, 2], &rope_table(nt, hp, wp, &ref_sides))?;
        let m = Tensor::alloc(dev, DType::F32, [6 * d])?;
        let m0 = Tensor::alloc(dev, DType::F32, [6 * d])?;
        let mut x = x;
        for (i, b) in self.blocks.iter().enumerate() {
            let own = b.modulation.as_ref().expect("a main block's modulation");
            for (tv, dst) in std::iter::once((&tvec, &m)).chain(tvec0.as_ref().map(|t| (t, &m0))) {
                let (ap, bp, op, total) = (tv.ptr(), own.ptr(), dst.ptr(), (6 * d) as u64);
                launch(
                    dev,
                    &kfn(e, "k2_add")?,
                    (blocks_for(6 * d), 1, 1),
                    256,
                    0,
                    &mut [arg(&ap), arg(&bp), arg(&op), arg(&total)],
                )?;
            }
            let split = tvec0.as_ref().map(|_| (&m0, nt + ni));
            x = self.block(e, b, &x, Some(&m), split, 1, n, Some(&pe), opts, stream)?;
            if i == 0 || i + 1 == self.blocks.len() {
                trace(&format!("blocks.{i}"), &x)?;
            }
        }

        // the last layer, on the image's rows
        let sc = Tensor::alloc(dev, DType::F32, [2 * d])?;
        for half in 0..2 {
            let (ap, bp, op, total) = (
                t.ptr(),
                self.last_mod.slice0(half * d, d)?.ptr(),
                sc.slice0(half * d, d)?.ptr(),
                d as u64,
            );
            launch(
                dev,
                &kfn(e, "k2_add")?,
                (blocks_for(d), 1, 1),
                256,
                0,
                &mut [arg(&ap), arg(&bp), arg(&op), arg(&total)],
            )?;
        }
        let hn = norm_mod(
            e,
            &x.slice0(nt, ni)?,
            &self.last_norm,
            Some((&sc.slice0(0, d)?, &sc.slice0(d, d)?)),
        )?;
        let out = self.last_linear.mm(e, &hn)?;
        trace("last", &out)?;
        let o = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
        let (tp, op, ci, hi, wi, off) = (out.ptr(), o.ptr(), CH as i32, h as i32, w as i32, 0i32);
        launch(
            dev,
            &kfn(e, "k2_unpatchify")?,
            (blocks_for(o.numel()), 1, 1),
            256,
            0,
            &mut [arg(&tp), arg(&op), arg(&ci), arg(&hi), arg(&wi), arg(&off)],
        )?;
        Ok(o)
    }

    /// One block on `x` ([groups * rows, width], updated in place and returned): attention within each group of `rows`
    /// rows, `m` its modulation (the six, none for the text adapter's), and from row `split.1` on `split.0`'s instead
    /// (the references', at timestep 0), `pe` a RoPE table row a row of a group.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        e: &Engine,
        b: &Block,
        x: &Tensor,
        m: Option<&Tensor>,
        split: Option<(&Tensor, usize)>,
        groups: usize,
        rows: usize,
        pe: Option<&Tensor>,
        opts: AttnOpts,
        stream: bool,
    ) -> Result<Tensor> {
        if let (Some(m), Some(pe), Some(w8), 1) = (m, pe, b.int8(), groups) {
            return self.block_i8(e, b, x, m, split, pe, w8, opts, stream);
        }
        let dev = &e.dev;
        let [nall, width] = x.shape.dims2("Krea 2 block")?;
        // the row ranges and the modulation each takes
        let ranges: Vec<(usize, usize, &Tensor)> = match (m, split) {
            (Some(m), Some((m0, at))) => vec![(0, at, m), (at, nall - at, m0)],
            (Some(m), None) => vec![(0, nall, m)],
            _ => vec![],
        };
        let modded = |x: &Tensor, w: &Tensor, scale: usize, shift: usize| -> Result<Tensor> {
            if ranges.is_empty() {
                return norm_mod(e, x, w, None);
            }
            let o = Tensor::alloc(dev, DType::F32, [nall, width])?;
            for &(r0, rs, mm) in &ranges {
                norm_mod_into(
                    e,
                    &x.slice0(r0, rs)?,
                    w,
                    Some((&mm.slice0(scale * width, width)?, &mm.slice0(shift * width, width)?)),
                    &o.slice0(r0, rs)?,
                )?;
            }
            Ok(o)
        };
        let gated = |x: &Tensor, y: &Tensor, gate: usize| -> Result<()> {
            if ranges.is_empty() {
                return gated_add(e, x, y, None);
            }
            for &(r0, rs, mm) in &ranges {
                gated_add(
                    e,
                    &x.slice0(r0, rs)?,
                    &y.slice0(r0, rs)?,
                    Some(&mm.slice0(gate * width, width)?),
                )?;
            }
            Ok(())
        };
        let a = &b.attn;
        let (heads, kvh) = (a.heads, a.kv_heads);
        // attention

        let hn = modded(x, &b.pre, 0, 1)?;
        let (q, k, v, g) = (a.wq.mm(e, &hn)?, a.wk.mm(e, &hn)?, a.wv.mm(e, &hn)?, a.gate.mm(e, &hn)?);
        let qh = to_heads(e, &q, Some(&a.qn), pe, groups, heads, rows)?;
        let kh = to_heads(e, &k, Some(&a.kn), pe, groups, kvh, rows)?;
        let vh = to_heads(e, &v, None, None, groups, kvh, rows)?;
        let o = Tensor::alloc(dev, DType::F32, [groups * rows, heads * HD])?;
        let layout = OutLayout {
            row_stride: heads * HD,
            col_offset: 0,
            heads_per_group: heads,
            // (one group: none, which the attention's fast path wants)
            group_stride: if groups == 1 { 0 } else { rows * heads * HD },
        };
        ops::attention_into(
            e,
            &qh,
            &kh,
            &vh,
            &o,
            layout,
            AttnOpts {
                kv_group: heads / kvh,
                ..opts
            },
        )?;
        {
            let (ap, gp, total) = (o.ptr(), g.ptr(), o.numel() as u64);
            launch(
                dev,
                &kfn(e, "k2_sigmoid_gate")?,
                (blocks_for(o.numel()), 1, 1),
                256,
                0,
                &mut [arg(&ap), arg(&gp), arg(&total)],
            )?;
        }
        let y = a.wo.mm(e, &o)?;
        let x = x.clone();
        gated(&x, &y, 2)?;
        // MLP
        let hn = modded(&x, &b.post, 3, 4)?;
        let up = b.mlp.up.mm(e, &hn)?;
        let y = b
            .mlp
            .down
            .mm_step(e, &b.mlp.gate.mm(e, &hn)?, Step::SwiGlu { up: &up })?;
        gated(&x, &y, 5)?;
        if stream {
            for w in b.lins().into_iter().flat_map(|l| l.weights()) {
                e.weights.drop_gpu(&w)?;
            }
        }
        Ok(x)
    }

    /// `block` for a main block whose linears are all int8 convrot, fused: each product's input is normed, modulated,
    /// rotated and quantized in one pass (q, k, v and the gate share one), the heads come straight from the int32
    /// products, and the residuals take the int32 products as they are.
    #[allow(clippy::too_many_arguments)]
    fn block_i8(
        &self,
        e: &Engine,
        b: &Block,
        x: &Tensor,
        m: &Tensor,
        split: Option<(&Tensor, usize)>,
        pe: &Tensor,
        w8: [(&Weight, &Tensor); 8],
        opts: AttnOpts,
        stream: bool,
    ) -> Result<Tensor> {
        use crate::ops::Precision;
        let dev = &e.dev;
        let [n, d] = x.shape.dims2("Krea 2 block")?;
        let a = &b.attn;
        let (heads, kvh) = (a.heads, a.kv_heads);
        let k = |name: &str| dev.function(&KREA2_I8, name);
        let (rows, smem) = (n as u32, (d * 4) as u32);
        // the row ranges and each one's modulation (the references' from `split.1` on): (first row, rows, its six)
        let ranges: Vec<(u64, u32, u64)> = match split {
            Some((m0, at)) => vec![(0, at as u32, m.ptr()), (at as u64, (n - at) as u32, m0.ptr())],
            None => vec![(0, rows, m.ptr())],
        };
        let at = |base: u64, i: usize| base + (i * d * 4) as u64;
        let row = |r0: u64, bytes: usize| r0 * (d * bytes) as u64;
        let gemm = |q8: &Tensor, i: usize| ops::matmul(e, q8, w8[i].0, Precision::F32);
        // q, k, v and the gate's input
        let (q8, xs) = (
            Tensor::alloc(dev, DType::I8, [n, d])?,
            Tensor::alloc(dev, DType::F32, [n])?,
        );
        for &(r0, rs, base) in &ranges {
            let (xp, wp, sc, sh, qp, sp, di) = (
                x.ptr() + row(r0, 4),
                b.pre.ptr(),
                at(base, 0),
                at(base, 1),
                q8.ptr() + row(r0, 1),
                xs.ptr() + r0 * 4,
                d as i32,
            );
            launch(
                dev,
                &k("k2i_nq")?,
                (rs, 1, 1),
                256,
                smem,
                &mut [
                    arg(&xp),
                    arg(&wp),
                    arg(&sc),
                    arg(&sh),
                    arg(&qp),
                    arg(&sp),
                    arg(&di),
                    arg(&EPS),
                ],
            )?;
        }
        let (cq, ck, cv, cg) = (gemm(&q8, 0)?, gemm(&q8, 1)?, gemm(&q8, 2)?, gemm(&q8, 3)?);
        drop(q8);
        // the heads, dequantized, normed and rotated from the int32 products
        let (qh, kh, vh) = (
            Tensor::alloc(dev, DType::F32, [heads, n, HD])?,
            Tensor::alloc(dev, DType::F32, [kvh, n, HD])?,
            Tensor::alloc(dev, DType::F32, [kvh, n, HD])?,
        );
        let qk = dev.function(&KREA2_I8, "zi8_qk")?;
        let null = 0u64;
        for (c, ws, h, norm, rope, out) in [
            (&cq, w8[0].1, heads, a.qn.ptr(), pe.ptr(), &qh),
            (&ck, w8[1].1, kvh, a.kn.ptr(), pe.ptr(), &kh),
            (&cv, w8[2].1, kvh, null, null, &vh),
        ] {
            let (cp, sp, wsp, ld, col, op, nall) =
                (c.ptr(), xs.ptr(), ws.ptr(), (h * HD) as i64, 0i32, out.ptr(), n as i32);
            launch(
                dev,
                &qk,
                (rows, h as u32, 1),
                64,
                0,
                &mut [
                    arg(&cp),
                    arg(&sp),
                    arg(&wsp),
                    arg(&ld),
                    arg(&col),
                    arg(&norm),
                    arg(&EPS),
                    arg(&rope),
                    arg(&op),
                    arg(&nall),
                ],
            )?;
        }
        drop((cq, ck, cv));
        let o = Tensor::alloc(dev, DType::F32, [n, heads * HD])?;
        ops::attention_into(
            e,
            &qh,
            &kh,
            &vh,
            &o,
            OutLayout::rows(heads, HD),
            AttnOpts {
                kv_group: heads / kvh,
                ..opts
            },
        )?;
        drop((qh, kh, vh));
        // wo's input: the output times sigmoid(gate)
        let (q8, xs2) = (
            Tensor::alloc(dev, DType::I8, [n, d])?,
            Tensor::alloc(dev, DType::F32, [n])?,
        );
        {
            let (op, cp, sp, wsp, qp, s2p, di) = (
                o.ptr(),
                cg.ptr(),
                xs.ptr(),
                w8[3].1.ptr(),
                q8.ptr(),
                xs2.ptr(),
                d as i32,
            );
            launch(
                dev,
                &k("k2i_gateq")?,
                (rows, 1, 1),
                256,
                smem,
                &mut [arg(&op), arg(&cp), arg(&sp), arg(&wsp), arg(&qp), arg(&s2p), arg(&di)],
            )?;
        }
        drop((o, cg, xs));
        let co = gemm(&q8, 4)?;
        drop(q8);
        // the attention's residual, then the MLP's input
        let (q8, xs3) = (
            Tensor::alloc(dev, DType::I8, [n, d])?,
            Tensor::alloc(dev, DType::F32, [n])?,
        );
        for &(r0, rs, base) in &ranges {
            let (xp, cp, sp, wsp, gp, wp, sc, sh, qp, s3p, di) = (
                x.ptr() + row(r0, 4),
                co.ptr() + row(r0, 4),
                xs2.ptr() + r0 * 4,
                w8[4].1.ptr(),
                at(base, 2),
                b.post.ptr(),
                at(base, 3),
                at(base, 4),
                q8.ptr() + row(r0, 1),
                xs3.ptr() + r0 * 4,
                d as i32,
            );
            launch(
                dev,
                &k("k2i_res_nq")?,
                (rs, 1, 1),
                256,
                smem,
                &mut [
                    arg(&xp),
                    arg(&cp),
                    arg(&sp),
                    arg(&wsp),
                    arg(&gp),
                    arg(&wp),
                    arg(&sc),
                    arg(&sh),
                    arg(&qp),
                    arg(&s3p),
                    arg(&di),
                    arg(&EPS),
                ],
            )?;
        }
        drop((co, xs2));
        // the MLP: silu(gate) * up, rotated and quantized for down in one pass
        let (c1, c3) = (gemm(&q8, 5)?, gemm(&q8, 6)?);
        drop(q8);
        let f = c1.shape.0[1];
        let (q8f, xsf) = (
            Tensor::alloc(dev, DType::I8, [n, f])?,
            Tensor::alloc(dev, DType::F32, [n])?,
        );
        {
            let swiq = dev.function(&KREA2_I8, "zi8_swiq")?;
            crate::launch::allow_smem(&swiq, (f * 4) as u32)?;
            let (c1p, c3p, sp, w1p, w3p, qp, s2p, fi) = (
                c1.ptr(),
                c3.ptr(),
                xs3.ptr(),
                w8[5].1.ptr(),
                w8[6].1.ptr(),
                q8f.ptr(),
                xsf.ptr(),
                f as i32,
            );
            launch(
                dev,
                &swiq,
                (rows, 1, 1),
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
        drop((c1, c3, xs3));
        let cd = gemm(&q8f, 7)?;
        drop(q8f);
        for &(r0, rs, base) in &ranges {
            let (xp, cp, sp, wsp, gp, di, total) = (
                x.ptr() + row(r0, 4),
                cd.ptr() + row(r0, 4),
                xsf.ptr() + r0 * 4,
                w8[7].1.ptr(),
                at(base, 5),
                d as i32,
                (rs as usize * d) as u64,
            );
            launch(
                dev,
                &k("k2i_res")?,
                (blocks_for(rs as usize * d), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&cp), arg(&sp), arg(&wsp), arg(&gp), arg(&di), arg(&total)],
            )?;
        }
        if stream {
            for w in b.lins().into_iter().flat_map(|l| l.weights()) {
                e.weights.drop_gpu(&w)?;
            }
        }
        Ok(x.clone())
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

/// RMSNorm(x) * w, then * (1 + scale) + shift when given, into a new tensor.
fn norm_mod(e: &Engine, x: &Tensor, w: &Tensor, ss: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    let [rows, d] = x.shape.dims2("Krea 2 norm")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
    norm_mod_into(e, x, w, ss, &o)?;
    Ok(o)
}

/// `norm_mod` into `o` (x's shape).
fn norm_mod_into(e: &Engine, x: &Tensor, w: &Tensor, ss: Option<(&Tensor, &Tensor)>, o: &Tensor) -> Result<()> {
    let [rows, d] = x.shape.dims2("Krea 2 norm")?;
    ensure!(
        w.numel() == d && o.shape == x.shape,
        "Krea 2: a norm of {} for rows of {d}",
        w.numel()
    );
    let null = 0u64;
    let (xp, wp, op, di, eps) = (x.ptr(), w.ptr(), o.ptr(), d as i32, EPS);
    let (sp, hp) = ss.map_or((null, null), |(s, h)| (s.ptr(), h.ptr()));
    launch(
        &e.dev,
        &kfn(e, "k2_norm_mod")?,
        (rows as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&wp), arg(&sp), arg(&hp), arg(&op), arg(&di), arg(&eps)],
    )
}

/// A projection's rows ([groups * rows, heads * 128]) as heads ([groups * heads, rows, 128]), each normed by `w` and
/// rotated by `pe` ([rows, 64, 2]) when given.
fn to_heads(
    e: &Engine,
    src: &Tensor,
    w: Option<&Tensor>,
    pe: Option<&Tensor>,
    groups: usize,
    heads: usize,
    rows: usize,
) -> Result<Tensor> {
    ensure!(
        src.shape.0 == [groups * rows, heads * HD],
        "Krea 2: {:?} as {groups} x {rows} rows of {heads} heads",
        src.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [groups * heads, rows, HD])?;
    let null = 0u64;
    let (sp, op) = (src.ptr(), o.ptr());
    let wp = w.map_or(null, |w| w.ptr());
    let pp = pe.map_or(null, |p| p.ptr());
    let (gi, hi, ti, eps) = (groups as i32, heads as i32, rows as i32, EPS);
    launch(
        &e.dev,
        &kfn(e, "k2_heads")?,
        ((groups * rows) as u32, heads as u32, 1),
        HD as u32,
        0,
        &mut [
            arg(&sp),
            arg(&wp),
            arg(&pp),
            arg(&op),
            arg(&gi),
            arg(&hi),
            arg(&ti),
            arg(&eps),
        ],
    )?;
    Ok(o)
}

/// x[r][c] += gate[c] * y[r][c] (no gate: 1)
fn gated_add(e: &Engine, x: &Tensor, y: &Tensor, gate: Option<&Tensor>) -> Result<()> {
    let [_, d] = x.shape.dims2("Krea 2 residual")?;
    let null = 0u64;
    let (xp, yp, di, n) = (x.ptr(), y.ptr(), d as i32, x.numel() as u64);
    let gp = gate.map_or(null, |g| g.ptr());
    launch(
        &e.dev,
        &kfn(e, "k2_gated_add")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&yp), arg(&gp), arg(&di), arg(&n)],
    )
}
