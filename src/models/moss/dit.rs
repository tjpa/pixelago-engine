//! The MOSS-Image denoiser (Comfy-Org's moss_image_*_int8_convrot): a 42-block single-stream DiT of width 3072 (24
//! heads of 128) over [image tokens | text tokens].
//!
//! The blocks' four linears are int8 "convrot" (weights rotated by 256-wide Hadamard blocks, quantized per output
//! row); their inputs are rotated and quantized per row on the fly, and the int32 products dequantized in the next
//! kernel. Everything else (the text embedder, the time embedding, the shared modulation, the head) is bf16 in the
//! file and runs here in F32.

use super::lora::MergedOperand;
use std::path::Path;
use std::sync::Arc;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product};
use crate::ops::{self, AttnMode, AttnOpts, Precision};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Pass, Residence, Residency, Weight};

pub(crate) static MOSS: KernelSource = KernelSource {
    name: "moss",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/moss.cu")
    ),
    no_fma: false,
};

/// The released model's width and depth (LoRA files are read against them); a model's own are read from its file.
pub const D: usize = 3072;
const HD: usize = 128;
pub const LAYERS: usize = 42;
pub const CH: usize = 128;
const EPS: f32 = 1e-6;
const LIN: [&str; 4] = ["qkv", "o", "ffn_up_gate", "ffn_down"];

/// A block linear's weight: the file's int8 one (shared, parked or loaded by the weight store), or a LoRA merge's int8
/// copy, multiplied inside the fused kernels; or, in a file whose blocks are not all int8 convrot, one the shared
/// linear reads (any format: the kernels run in their F32 mode, docs/linear-formats.md).
#[derive(Clone)]
enum Lin {
    Base(Weight),
    Merged(Arc<super::lora::Merged>),
    Shared(Linear),
}

/// Whether every block's linears are int8, which the fused kernels multiply.
fn all_int8(ck: &Checkpoint, n_layers: usize) -> bool {
    (0..n_layers).all(|l| {
        LIN.iter().all(|n| {
            ck.tensors
                .get(&format!("layers.{l}.proj.{n}.weight"))
                .is_some_and(|t| t.dtype == crate::safetensors::FileDType::I8)
        })
    })
}

#[derive(Clone)]
struct Layer {
    /// qkv, o, ffn_up_gate, ffn_down
    w: [Lin; 4],
    /// their per-output-row scales
    ws: [Tensor; 4],
    n1: Tensor,
    n2: Tensor,
    qn: Tensor,
    kn: Tensor,
}

#[derive(Clone)]
struct TextBlock {
    n1: Tensor,
    n2: Tensor,
    qn: Tensor,
    kn: Tensor,
    qkv_w: Tensor,
    qkv_b: Tensor,
    proj_w: Tensor,
    proj_b: Tensor,
    up_w: Tensor,
    up_b: Tensor,
    gate_w: Tensor,
    gate_b: Tensor,
    down_w: Tensor,
    down_b: Tensor,
}

/// Reference images' keys and values for every block (Dit::reference_kv): FP16 [heads, tokens, 128] each.
pub struct RefKv {
    pub(crate) kv: Vec<(Tensor, Tensor)>,
    pub(crate) tokens: usize,
}

impl RefKv {
    /// MB the keys and values take on the GPU.
    pub fn mb(&self) -> u32 {
        let n: usize = self.kv.iter().map(|(k, v)| k.numel() + v.numel()).sum();
        ((n * 2) >> 20) as u32
    }
}

/// Cloning shares the weights (and their residency).
#[derive(Clone)]
pub struct Dit {
    layers: Vec<Layer>,
    text_proj_w: Tensor,
    text_proj_b: Tensor,
    text: Vec<TextBlock>,
    video_w: Tensor,
    video_b: Tensor,
    time1_w: Tensor,
    time1_b: Tensor,
    time2_w: Tensor,
    time2_b: Tensor,
    mod_w: Tensor,
    mod_b: Tensor,
    head_mod_w: Tensor,
    head_mod_b: Tensor,
    final_norm: Tensor,
    final_w: Tensor,
    /// parked or loaded; streamed or resident (a clone, a LoRA'd or Attention copy, is not resident). The base
    /// weights a LoRA'd copy shares stay on the GPU while any resident model holds them.
    res: Residence,
    /// the LoRA-merged copies it holds on the GPU while resident (a clone holds none, as its residency is its own)
    held: super::lora::Held,
    /// the attention its layers run (the Attention node's choice); None: int8 (both products)
    attn: Option<AttnMode>,
    /// the LoRA-merged weights of a model on shared linears (parked in the weight store)
    owned: crate::models::lora::Owned,
    /// width, heads (of 128), the blocks' FFN width and the text states' width, from the file (3072, 24, 8192 and
    /// 4096 for the released model)
    d: usize,
    heads: usize,
    ffn: usize,
    text_dim: usize,
}

fn up(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let info = ck.get(name)?;
    let shape = info.shape.clone();
    let v = ck.read_f32(name)?;
    Tensor::from_f32(&e.dev, shape, &v)
}

/// A tensor's values from `off`, `n` of them, as a new tensor (small vectors: through the host).
fn slice(e: &Engine, v: &[f32], off: usize, n: usize) -> Result<Tensor> {
    Tensor::from_f32(&e.dev, [n], &v[off..off + n])
}

/// The split-half RoPE table for `rows` positions (r, f, y, x): per row hd/2 cosines then hd/2 sines, pair j on axis
/// j / 16 with frequency 10000^(-2 (j % 16) / 32), in f64 then rounded.
fn rope_table(pos: &[[f32; 4]]) -> Vec<f32> {
    let mut t = vec![0f32; pos.len() * HD];
    for (r, p) in pos.iter().enumerate() {
        for j in 0..HD / 2 {
            let (axis, i) = (j / 16, j % 16);
            let scale = (2 * i) as f64 / 32.0;
            let omega = 1.0 / 10000f64.powf(scale);
            let a = p[axis] as f64 * omega;
            t[r * HD + j] = a.cos() as f32;
            t[r * HD + HD / 2 + j] = a.sin() as f32;
        }
    }
    t
}

/// A file's width, block FFN width, text states' width, blocks and text embedder blocks (3072, 8192, 4096, 42 and 2
/// for the released model), from its tensors' shapes and names.
fn dims(ck: &Checkpoint) -> Result<(usize, usize, usize, usize, usize)> {
    // the dimensions, from the tensors' shapes, and the blocks there are
    // (an NVFP4 weight holds two values a byte)
    let cols = |name: &str| -> Result<(Vec<usize>, usize)> {
        let t = ck.get(name)?;
        let packed = if t.dtype == crate::safetensors::FileDType::U8 {
            2
        } else {
            1
        };
        Ok((t.shape.clone(), t.shape.get(1).copied().unwrap_or(0) * packed))
    };
    let (qkv, d) = cols("layers.0.proj.qkv.weight")?;
    ensure!(qkv.len() == 2 && qkv[0] == 3 * d, "layers.0.proj.qkv.weight is {qkv:?}");
    let (_, ffn) = cols("layers.0.proj.ffn_down.weight")?;
    let text_dim = ck.get("text_embedder.proj.weight")?.shape.get(1).copied().unwrap_or(0);
    // (the row kernels rotate 256-wide chunks; heads are 128 wide)
    ensure!(
        d % 256 == 0 && ffn % 256 == 0 && ffn >= d,
        "width {d} and FFN width {ffn}: multiples of 256 expected, the FFN's no narrower"
    );
    let n_layers = (0..)
        .take_while(|l| ck.tensors.contains_key(&format!("layers.{l}.proj.qkv.weight")))
        .count();
    let n_text = (0..)
        .take_while(|b| ck.tensors.contains_key(&format!("text_embedder.blocks.{b}.qkv.weight")))
        .count();
    Ok((d, ffn, text_dim, n_layers, n_text))
}

/// Every tensor's shape against the model's sizes (`dims` read them from a few): the kernels read each product, scale,
/// norm, bias and modulation by the model's width, its FFN's and a head's, not by the tensor's own, and rows are
/// copied into the sequence `d` wide.
fn check_shapes(ck: &Checkpoint, d: usize, ffn: usize, text_dim: usize, n_layers: usize, n_text: usize) -> Result<()> {
    let is = |name: &str, want: &[usize]| -> Result<()> {
        let shape = &ck.get(name)?.shape;
        ensure!(
            shape == want,
            "MOSS-Image: {name} is {shape:?}, where the model has {want:?}"
        );
        Ok(())
    };
    for l in 0..n_layers {
        for (lin, n, k) in [
            ("qkv", 3 * d, d),
            ("o", d, d),
            ("ffn_up_gate", 2 * ffn, d),
            ("ffn_down", d, ffn),
        ] {
            // (a linear in another format than int8 is checked by the shared linear as it loads)
            if ck.get(&format!("layers.{l}.proj.{lin}.weight"))?.dtype != crate::safetensors::FileDType::I8 {
                continue;
            }
            is(&format!("layers.{l}.proj.{lin}.weight"), &[n, k])?;
            // (a scale a row; some files keep them as a column)
            let name = format!("layers.{l}.proj.{lin}.weight_scale");
            let scales: usize = ck.get(&name)?.shape.iter().product();
            ensure!(
                scales == n,
                "MOSS-Image: {name} has {scales} values for the weight's {n} rows"
            );
        }
        for (norm, len) in [("norm1", d), ("norm2", d), ("q_norm", HD), ("k_norm", HD)] {
            is(&format!("layers.{l}.{norm}.weight"), &[len])?;
        }
    }
    let text_ffn = match n_text {
        0 => 0,
        _ => ck
            .get("text_embedder.blocks.0.ffn_up.weight")?
            .shape
            .first()
            .copied()
            .unwrap_or(0),
    };
    for b in 0..n_text {
        let p = |s: &str| format!("text_embedder.blocks.{b}.{s}");
        for (norm, len) in [("norm1", d), ("norm2", d), ("q_norm", HD), ("k_norm", HD)] {
            is(&p(&format!("{norm}.weight")), &[len])?;
        }
        for (lin, n, k) in [
            ("qkv", 3 * d, d),
            ("proj", d, d),
            ("ffn_up", text_ffn, d),
            ("ffn_gate", text_ffn, d),
            ("ffn_down", d, text_ffn),
        ] {
            is(&p(&format!("{lin}.weight")), &[n, k])?;
            is(&p(&format!("{lin}.bias")), &[n])?;
        }
    }
    is("text_embedder.proj.weight", &[d, text_dim])?;
    is("text_embedder.proj.bias", &[d])?;
    // (the latent's channels, and a control adapter's after them)
    let video = &ck.get("video_embedder.weight")?.shape;
    ensure!(
        video.len() == 2 && video[0] == d && video[1] >= CH,
        "MOSS-Image: video_embedder.weight is {video:?}, where the model has {d} outputs of {CH} channels or more"
    );
    is("video_embedder.bias", &[d])?;
    // the time embedding (256 wide) through two linears to the vector the modulations take
    let hidden = ck.get("time_embedding.0.weight")?.shape.first().copied().unwrap_or(0);
    let vector = ck.get("time_embedding.2.weight")?.shape.first().copied().unwrap_or(0);
    is("time_embedding.0.weight", &[hidden, 256])?;
    is("time_embedding.0.bias", &[hidden])?;
    is("time_embedding.2.weight", &[vector, hidden])?;
    is("time_embedding.2.bias", &[vector])?;
    is("shared_block_modulation.weight", &[6 * d, vector])?;
    is("shared_block_modulation.bias", &[6 * d])?;
    is("video_head_modulation.weight", &[2 * d, vector])?;
    is("video_head_modulation.bias", &[2 * d])?;
    is("final_norm_video.weight", &[d])?;
    is("final_linear_video.weight", &[CH, d])
}

impl Dit {
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let (d, ffn, text_dim, n_layers, n_text) = dims(&ck)?;
        check_shapes(&ck, d, ffn, text_dim, n_layers, n_text)?;
        let mut layers = Vec::with_capacity(n_layers);
        let fused = all_int8(&ck, n_layers);
        for l in 0..n_layers {
            let (w, ws): (Vec<Lin>, Vec<Tensor>) = if fused {
                let w: Vec<Weight> = LIN
                    .iter()
                    .map(|n| {
                        e.weights
                            .add(res, &ck, &format!("layers.{l}.proj.{n}.weight"), Convert::None)
                    })
                    .collect::<Result<_>>()?;
                let ws: Vec<Tensor> = LIN
                    .iter()
                    .map(|n| {
                        let name = format!("layers.{l}.proj.{n}.weight_scale");
                        let v = ck.read_f32(&name)?;
                        Tensor::from_f32(&e.dev, [v.len()], &v)
                    })
                    .collect::<Result<_>>()?;
                (w.into_iter().map(Lin::Base).collect(), ws)
            } else {
                // the shared linear's (natively where the file gives the activations' scale: fp8, NVFP4; else expanded
                // to bf16), each against the model's sizes; the kernels' weight scales are ones, unread in F32 mode
                let mut w = Vec::with_capacity(4);
                let mut ws = Vec::with_capacity(4);
                for (n, want) in LIN.iter().zip([[3 * d, d], [d, d], [2 * ffn, d], [d, ffn]]) {
                    let pre = format!("layers.{l}.proj.{n}");
                    let lin = Linear::load(e, &ck, &pre, res, &ALL, Product::Native, "MOSS-Image")?;
                    lin.expect(want[0], want[1], &format!("MOSS-Image: {pre}"))?;
                    w.push(Lin::Shared(lin));
                    ws.push(Tensor::from_f32(&e.dev, [want[0]], &vec![1.0; want[0]])?);
                }
                (w, ws)
            };
            layers.push(Layer {
                w: w.try_into().map_err(|_| Error::Checkpoint("layer weights".into()))?,
                ws: ws.try_into().map_err(|_| Error::Checkpoint("layer scales".into()))?,
                n1: up(e, &ck, &format!("layers.{l}.norm1.weight"))?,
                n2: up(e, &ck, &format!("layers.{l}.norm2.weight"))?,
                qn: up(e, &ck, &format!("layers.{l}.q_norm.weight"))?,
                kn: up(e, &ck, &format!("layers.{l}.k_norm.weight"))?,
            });
        }
        let mut text = Vec::new();
        for b in 0..n_text {
            let p = |s: &str| format!("text_embedder.blocks.{b}.{s}");
            text.push(TextBlock {
                n1: up(e, &ck, &p("norm1.weight"))?,
                n2: up(e, &ck, &p("norm2.weight"))?,
                qn: up(e, &ck, &p("q_norm.weight"))?,
                kn: up(e, &ck, &p("k_norm.weight"))?,
                qkv_w: up(e, &ck, &p("qkv.weight"))?,
                qkv_b: up(e, &ck, &p("qkv.bias"))?,
                proj_w: up(e, &ck, &p("proj.weight"))?,
                proj_b: up(e, &ck, &p("proj.bias"))?,
                up_w: up(e, &ck, &p("ffn_up.weight"))?,
                up_b: up(e, &ck, &p("ffn_up.bias"))?,
                gate_w: up(e, &ck, &p("ffn_gate.weight"))?,
                gate_b: up(e, &ck, &p("ffn_gate.bias"))?,
                down_w: up(e, &ck, &p("ffn_down.weight"))?,
                down_b: up(e, &ck, &p("ffn_down.bias"))?,
            });
        }
        Ok(Dit {
            layers,
            text_proj_w: up(e, &ck, "text_embedder.proj.weight")?,
            text_proj_b: up(e, &ck, "text_embedder.proj.bias")?,
            text,
            video_w: up(e, &ck, "video_embedder.weight")?,
            video_b: up(e, &ck, "video_embedder.bias")?,
            time1_w: up(e, &ck, "time_embedding.0.weight")?,
            time1_b: up(e, &ck, "time_embedding.0.bias")?,
            time2_w: up(e, &ck, "time_embedding.2.weight")?,
            time2_b: up(e, &ck, "time_embedding.2.bias")?,
            mod_w: up(e, &ck, "shared_block_modulation.weight")?,
            mod_b: up(e, &ck, "shared_block_modulation.bias")?,
            head_mod_w: up(e, &ck, "video_head_modulation.weight")?,
            head_mod_b: up(e, &ck, "video_head_modulation.bias")?,
            final_norm: up(e, &ck, "final_norm_video.weight")?,
            final_w: up(e, &ck, "final_linear_video.weight")?,
            res: Residence::new(res),
            held: Default::default(),
            attn: None,
            owned: Vec::new(),
            d,
            heads: d / HD,
            ffn,
            text_dim,
        })
    }

    /// This model with attention `mode` in its layers (the Attention node): a copy sharing its weights, its residency
    /// its own.
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        let mut d = self.clone();
        d.attn = Some(mode);
        d
    }

    /// This model with the LoRA at `path` merged in at `strength` (on top of any merged before). Merged layers are new
    /// copies; the rest, and this model, are unchanged and shared.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32) -> Result<Dit> {
        let file = super::lora::read(path.as_ref(), strength)?;
        let patches = file.patches;
        let mut d = self.clone();
        for (name, (shape, v)) in &file.replace {
            let t = Tensor::from_f32(&e.dev, shape.clone(), v)?;
            if name == "video_embedder.weight" {
                ensure!(
                    shape.len() == 2 && shape[0] == d.d && shape[1] >= CH,
                    "{name} is {shape:?}, expected [{}, >= {CH}]",
                    d.d
                );
                d.video_w = t;
            } else {
                ensure!(shape == &[d.d], "{name} is {shape:?}, expected [{}]", d.d);
                d.video_b = t;
            }
        }
        // (its residency its own, as a clone's is: evicting it moves its merged copies and lets go of its holds on the
        // shared base weights). The base weights are on the GPU when this model is resident or another resident model
        // holds them (the model loaded from the file, or another LoRA'd copy).
        let base_on_gpu = !self.res.streams()
            || self.layers.iter().flat_map(|l| l.w.iter()).any(|w| match w {
                Lin::Base(w) => e.weights.is_held(w),
                Lin::Merged(_) | Lin::Shared(_) => false,
            });
        // the merged layers stay on the GPU beside the base only when all of them fit in what the budget has spare (on
        // a large card): otherwise they would take the room the plan gives other models (or the card's last memory
        // before the merge ends), so they go to the weight store and come back when the merged model is made resident
        let merged: u64 = patches
            .iter()
            .filter(|(t, _)| t.starts_with("layers."))
            .map(|(_, p)| (p.n * p.k) as u64)
            .sum();
        let keep = base_on_gpu && merged <= e.weights.spare();
        // (the base's queued fetches finish first: the merge reads them anyway, and its temporaries allocated between
        // their copies would leave the memory pool fragmented)
        e.weights.ready()?;
        for (target, p) in &patches {
            if let Some(rest) = target.strip_prefix("layers.") {
                let (l, name) = rest
                    .split_once(".proj.")
                    .ok_or_else(|| Error::Checkpoint(format!("LoRA target {target}")))?;
                let l: usize = l
                    .parse()
                    .map_err(|_| Error::Checkpoint(format!("LoRA target {target}")))?;
                let j = super::lora::BLOCK.iter().position(|(n, _, _)| *n == name).unwrap();
                // a shared linear merges in its own format (as Z-Image's and FLUX.2's do), its copy parked
                if let Lin::Shared(lin) = &d.layers[l].w[j] {
                    let merged = lin.merge(e, p, true, &mut d.owned)?;
                    d.layers[l].w[j] = Lin::Shared(merged);
                    d.res = Residence::new(Residency::Park);
                    continue;
                }
                let w = self.lin_tensor(e, &d.layers[l].w[j])?;
                let (w2, ws2) = super::lora::merge_int8(e, &w, &d.layers[l].ws[j], p)?;
                drop(w);
                let merged = Arc::new(super::lora::Merged::new(w2)?);
                // a base model that does not stay on the GPU is streamed, and so is this one (it is as large): what
                // the merge put on the GPU goes again, and the merged copy waits in host memory for its layer
                if !base_on_gpu {
                    match &d.layers[l].w[j] {
                        Lin::Merged(m) => m.evict(e)?,
                        base => self.release(e, base)?,
                    }
                    merged.evict(e)?;
                } else if !keep {
                    merged.evict(e)?;
                }
                d.layers[l].w[j] = Lin::Merged(merged);
                d.layers[l].ws[j] = ws2;
                // (a small card: the merge's temporaries go back to the driver at once; each layer leaves small row
                // scales between them, which would otherwise pin the pool's pages, and the card lose gigabytes)
                if !keep {
                    crate::device::trim_pool(&e.dev.ctx);
                }
            } else if let Some(rest) = target.strip_prefix("text_embedder.blocks.") {
                let (bi, name) = rest
                    .split_once('.')
                    .ok_or_else(|| Error::Checkpoint(format!("LoRA target {target}")))?;
                let bi: usize = bi
                    .parse()
                    .map_err(|_| Error::Checkpoint(format!("LoRA target {target}")))?;
                let b = &mut d.text[bi];
                let w = match name {
                    "qkv" => &mut b.qkv_w,
                    "proj" => &mut b.proj_w,
                    "ffn_up" => &mut b.up_w,
                    "ffn_gate" => &mut b.gate_w,
                    _ => &mut b.down_w,
                };
                *w = super::lora::merge_f32(e, w, p)?;
            }
        }
        Ok(d)
    }

    /// MB of the merged copies this model holds (none for a model straight from its file).
    pub fn merged_mb(&self) -> u32 {
        let bytes: usize = self
            .layers
            .iter()
            .flat_map(|l| l.w.iter())
            .map(|w| match w {
                Lin::Merged(m) => m.bytes(),
                Lin::Base(_) => 0,
                // (a shared linear's merged copy is parked in the weight store, which counts it)
                Lin::Shared(_) => 0,
            })
            .sum();
        (bytes >> 20) as u32
    }

    /// A block linear's int8 weight as a tensor on the GPU (a base weight is fetched first if parked).
    fn lin_tensor(&self, e: &Engine, w: &Lin) -> Result<Tensor> {
        match w {
            Lin::Base(w) => {
                e.weights.ensure_fetched_once(w)?;
                e.weights.to_tensor(w)
            }
            Lin::Merged(m) => m.tensor(e),
            Lin::Shared(_) => Err(Error::Shape("MOSS-Image: a shared linear has no int8 weight".into())),
        }
    }

    /// x times a block linear's weight^T: int8 x int8 -> int32, or (a shared linear) F32 rows -> F32.
    fn lin_mm(&self, e: &Engine, x: &Tensor, w: &Lin) -> Result<Tensor> {
        match w {
            Lin::Shared(l) => l.mm(e, x),
            Lin::Base(w) => ops::matmul(e, x, w, Precision::F32),
            Lin::Merged(m) => match m.operand()? {
                MergedOperand::Gpu(t) => ops::matmul(e, x, &t, Precision::F32),
                MergedOperand::Parked(w) => ops::matmul(e, x, &w, Precision::F32),
            },
        }
    }

    /// x . w^T + b, F32.
    fn linear(&self, e: &Engine, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
        let y = ops::matmul(e, x, w, Precision::F32)?;
        if let Some(b) = b {
            let [n, d] = y.shape.dims2("linear out")?;
            ensure!(
                b.dt == DType::F32 && b.numel() == d,
                "MOSS-Image: a bias of {:?} for {d} outputs",
                b.shape
            );
            let f = e.dev.function(&MOSS, "moss_bias")?;
            let (yp, bp, di, nn) = (y.ptr(), b.ptr(), d as i32, (n * d) as i64);
            launch(
                &e.dev,
                &f,
                (blocks_for(n * d), 1, 1),
                256,
                0,
                &mut [arg(&yp), arg(&bp), arg(&di), arg(&nn)],
            )?;
        }
        Ok(y)
    }

    /// The time embedding of `sigma`, then the shared block modulation (6 x D: shift1, scale1, gate1, shift2, scale2,
    /// gate2) and the head's (shift, scale), on the host.
    fn modulation(&self, e: &Engine, sigma: f32) -> Result<(Vec<f32>, Vec<f32>)> {
        // flux timestep_embedding(t, 256), t = 1000 * sigma: [cos | sin] of t * 10000^(-i / 128)
        let te = ops::timestep_embedding(e, 1000.0f32 * sigma, 256)?;
        let h = ops::silu(e, &self.linear(e, &te, &self.time1_w, Some(&self.time1_b))?)?;
        let vec = self.linear(e, &h, &self.time2_w, Some(&self.time2_b))?;
        let m = self.linear(e, &vec, &self.mod_w, Some(&self.mod_b))?.to_f32()?;
        let hm = self
            .linear(e, &vec, &self.head_mod_w, Some(&self.head_mod_b))?
            .to_f32()?;
        Ok((m, hm))
    }

    fn norm(&self, e: &Engine, x: &Tensor, w: &Tensor, mods: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
        let [n, d] = x.shape.dims2("norm input")?;
        ensure!(
            w.dt == DType::F32 && w.numel() == d,
            "MOSS-Image: a norm of {:?} for rows {d} wide",
            w.shape
        );
        let o = Tensor::alloc(&e.dev, DType::F32, [n, d])?;
        let f = e.dev.function(&MOSS, "moss_norm")?;
        let (sh, sc) = mods.map_or((0, 0), |(a, b)| (a.ptr(), b.ptr()));
        let (xp, wp, op, di) = (x.ptr(), w.ptr(), o.ptr(), d as i32);
        launch(
            &e.dev,
            &f,
            (n as u32, 1, 1),
            256,
            (d * 4) as u32,
            &mut [arg(&xp), arg(&wp), arg(&sh), arg(&sc), arg(&op), arg(&di), arg(&EPS)],
        )?;
        Ok(o)
    }

    /// The text embedder: the encoder's [T, 4096] states to [T, D] rows.
    pub fn embed_text(&self, e: &Engine, ctx: &Tensor, rope: &Tensor) -> Result<Tensor> {
        let [t, td] = ctx.shape.dims2("text states")?;
        ensure!(
            td == self.text_dim,
            "text states are {td} wide, expected {}",
            self.text_dim
        );
        let (heads, ffn) = (self.heads, self.text_ffn());
        let mut x = self.linear(e, ctx, &self.text_proj_w, Some(&self.text_proj_b))?;
        for b in &self.text {
            let y = self.norm(e, &x, &b.n1, None)?;
            let f = ops::matmul(e, &y, &b.qkv_w, Precision::F32)?;
            let (qh, kh, vh) = (
                Tensor::alloc(&e.dev, DType::F32, [heads, t, HD])?,
                Tensor::alloc(&e.dev, DType::F32, [heads, t, HD])?,
                Tensor::alloc(&e.dev, DType::F32, [heads, t, HD])?,
            );
            let k = e.dev.function(&MOSS, "moss_fqkv")?;
            let (fp, bp, qnp, knp, rp, qp, kp, vp) = (
                f.ptr(),
                b.qkv_b.ptr(),
                b.qn.ptr(),
                b.kn.ptr(),
                rope.ptr(),
                qh.ptr(),
                kh.ptr(),
                vh.ptr(),
            );
            let (ri, hi, hdi) = (t as i32, heads as i32, HD as i32);
            launch(
                &e.dev,
                &k,
                (t as u32, heads as u32, 1),
                256,
                0,
                &mut [
                    arg(&fp),
                    arg(&bp),
                    arg(&qnp),
                    arg(&knp),
                    arg(&rp),
                    arg(&qp),
                    arg(&kp),
                    arg(&vp),
                    arg(&ri),
                    arg(&hi),
                    arg(&hdi),
                    arg(&EPS),
                ],
            )?;
            let a = ops::attention(
                e,
                &qh,
                &kh,
                &vh,
                AttnOpts {
                    scale: 1.0 / (HD as f32).sqrt(),
                    kv_group: 1,
                    causal: false,
                    int8: false,
                    int8_pv: false,
                    keys: None,
                },
            )?;
            x = ops::add(e, &x, &self.linear(e, &a, &b.proj_w, Some(&b.proj_b))?)?;
            let y = self.norm(e, &x, &b.n2, None)?;
            let (u, g) = (
                ops::matmul(e, &y, &b.up_w, Precision::F32)?,
                ops::matmul(e, &y, &b.gate_w, Precision::F32)?,
            );
            let act = Tensor::alloc(&e.dev, DType::F32, [t, ffn])?;
            let k = e.dev.function(&MOSS, "moss_situ")?;
            let (up_, bu, gp, bg, ap, fi, n) = (
                u.ptr(),
                b.up_b.ptr(),
                g.ptr(),
                b.gate_b.ptr(),
                act.ptr(),
                ffn as i32,
                (t * ffn) as i64,
            );
            launch(
                &e.dev,
                &k,
                (blocks_for(t * ffn), 1, 1),
                256,
                0,
                &mut [arg(&up_), arg(&bu), arg(&gp), arg(&bg), arg(&ap), arg(&fi), arg(&n)],
            )?;
            x = ops::add(e, &x, &self.linear(e, &act, &b.down_w, Some(&b.down_b))?)?;
        }
        Ok(x)
    }

    /// A latent's tokens [h w, D]: its rows, with the control latents' channels after them (zeros without control) for
    /// a model with a control adapter, through the video embedder.
    fn embed_latent(&self, e: &Engine, lat: &Tensor, control: Option<&Tensor>) -> Result<Tensor> {
        let dev = &e.dev;
        let [_, h, w] = lat.shape.dims3("latent")?;
        let hw = h * w;
        let extra = self.control_channels();
        let total = CH + extra;
        let rows_in = if extra > 0 {
            Tensor::zeros(dev, DType::F32, [hw, total])?
        } else {
            Tensor::alloc(dev, DType::F32, [hw, total])?
        };
        let f = dev.function(&MOSS, "moss_patch")?;
        let (lp, rp, ci, hwl, ti, zero) = (lat.ptr(), rows_in.ptr(), CH as i32, hw as i64, total as i32, 0i32);
        if let Some(c) = control {
            ensure!(
                extra > 0,
                "control latents given to a model without a control adapter (load the control LoRA)"
            );
            ensure!(
                c.shape.0 == [extra, h, w],
                "control latents are {:?}, expected [{extra}, {h}, {w}]",
                c.shape
            );
            let (cp, cc, off) = (c.ptr(), extra as i32, CH as i32);
            launch(
                dev,
                &f,
                (blocks_for(hw * extra), 1, 1),
                256,
                0,
                &mut [arg(&cp), arg(&rp), arg(&cc), arg(&hwl), arg(&ti), arg(&off)],
            )?;
        }
        launch(
            dev,
            &f,
            (blocks_for(hw * CH), 1, 1),
            256,
            0,
            &mut [arg(&lp), arg(&rp), arg(&ci), arg(&hwl), arg(&ti), arg(&zero)],
        )?;
        self.linear(e, &rows_in, &self.video_w, Some(&self.video_b))
    }

    /// Reference images' keys and values for every block (Moss-Image-Edit): the references' latents [128, h, w] (each
    /// its own size) as one sequence at t = 0, attending only to each other; reference i at RoPE position (i + 1, 0,
    /// row, column), rows and columns centred.
    pub fn reference_kv(&self, e: &Engine, refs: &[Tensor]) -> Result<RefKv> {
        let dev = &e.dev;
        ensure!(!refs.is_empty(), "no reference latents");
        let mut pos = Vec::new();
        let mut rows = Vec::new();
        for (i, r) in refs.iter().enumerate() {
            let [c, h, w] = r.shape.dims3("reference latent")?;
            ensure!(c == CH, "reference latent has {c} channels, expected {CH}");
            for y in 0..h {
                for x in 0..w {
                    pos.push([
                        (i + 1) as f32,
                        0.0,
                        y as f32 - (h as f32 - 1.0) / 2.0,
                        x as f32 - (w as f32 - 1.0) / 2.0,
                    ]);
                }
            }
            rows.push(self.embed_latent(e, r, None)?);
        }
        let n = pos.len();
        let x = Tensor::alloc(dev, DType::F32, [n, self.d])?;
        let cp = dev.function(&MOSS, "moss_copy")?;
        let mut off = 0usize;
        for r in &rows {
            let (sp, xp, o, m) = (r.ptr(), x.ptr(), off as i64, r.numel() as i64);
            launch(
                dev,
                &cp,
                (blocks_for(r.numel()), 1, 1),
                256,
                0,
                &mut [arg(&sp), arg(&xp), arg(&o), arg(&m)],
            )?;
            off += r.numel();
        }
        let rope = Tensor::from_f32(dev, [n, HD], &rope_table(&pos))?;
        let (m, _) = self.modulation(e, 0.0)?;
        let d = self.d;
        let mods: Vec<Tensor> = (0..6).map(|i| slice(e, &m, i * d, d)).collect::<Result<_>>()?;
        let _pass = self.fetch_layers(e)?;
        let mut kv = Vec::with_capacity(self.layers.len());
        self.blocks(e, &x, &mods, &rope, None, None, Some(&mut kv), &mut None)?;
        Ok(RefKv { kv, tokens: n })
    }

    /// The positions (r, f, y, x) of the image tokens (row-major, centered) then the text tokens.
    fn positions(h: usize, w: usize, t: usize) -> Vec<[f32; 4]> {
        let mut pos = Vec::with_capacity(h * w + t);
        for y in 0..h {
            for x in 0..w {
                pos.push([
                    0.0,
                    t as f32,
                    y as f32 - (h as f32 - 1.0) / 2.0,
                    x as f32 - (w as f32 - 1.0) / 2.0,
                ]);
            }
        }
        for i in 0..t {
            pos.push([0.0, i as f32, 0.0, 0.0]);
        }
        pos
    }

    /// Whether the block weights pass through the GPU a forward at a time (parked and not resident).
    fn streams(&self) -> bool {
        self.res.streams()
    }

    /// Takes a block weight off the GPU after use by a streamed model: a merged copy goes back to host memory; a base
    /// weight is dropped unless a resident model holds it (then it stays, that model's).
    fn release(&self, e: &Engine, w: &Lin) -> Result<()> {
        match w {
            Lin::Merged(m) => m.release(e),
            Lin::Base(w) => e.weights.drop_gpu(w),
            Lin::Shared(l) => l.weights().iter().try_for_each(|w| e.weights.drop_gpu(w)),
        }
    }

    /// For a streamed model, queues the block weights' copies to the GPU in block order (the base weights and the
    /// merged copies, parked in the store, alike: they arrive under the store's budget as blocks drop theirs) and
    /// answers the streamed pass to keep until the blocks have run (see `Pass`). None for a model on the GPU.
    fn fetch_layers<'e>(&self, e: &'e Engine) -> Result<Option<Pass<'e>>> {
        if !self.streams() {
            return Ok(None);
        }
        let mut ws = Vec::new();
        for l in &self.layers {
            for w in &l.w {
                match w {
                    Lin::Base(w) => {
                        e.weights.ensure_fetched(w)?;
                        ws.push(w.clone());
                    }
                    // (none to fetch when a resident model that shares it holds it on the GPU)
                    Lin::Merged(m) => ws.extend(m.fetch(e)?),
                    Lin::Shared(l) => {
                        for w in l.weights() {
                            e.weights.ensure_fetched(&w)?;
                            ws.push(w);
                        }
                    }
                }
            }
        }
        Ok(Some(e.weights.pass(ws)))
    }

    /// The base (file) weights of its blocks, which a resident model holds.
    fn base_weights(&self) -> Vec<Weight> {
        self.layers
            .iter()
            .flat_map(|l| l.w.iter())
            .flat_map(|w| match w {
                Lin::Base(w) => vec![w.clone()],
                Lin::Merged(_) => vec![],
                Lin::Shared(l) => l.weights(),
            })
            .collect()
    }

    /// One evaluation: the velocity for latent `lat` [128, H, W] at `sigma` given the text states `ctx` [T, 4096].
    /// `skip` names a block to leave out (skip-layer guidance). `control`: the colour/depth control latents [256, H, W]
    /// for a model with a control adapter (its video embedder takes 384 channels); none is no control (zeros). `refs`:
    /// reference images' keys and values (`reference_kv`), attended to by every block (Moss-Image-Edit).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        e: &Engine,
        lat: &Tensor,
        sigma: f32,
        ctx: &Tensor,
        skip: Option<usize>,
        control: Option<&Tensor>,
        refs: Option<&RefKv>,
    ) -> Result<Tensor> {
        self.forward_traced(e, lat, sigma, ctx, skip, control, refs, &mut None)
    }

    /// The text embedder's FFN width (its up weight's rows).
    fn text_ffn(&self) -> usize {
        self.text.first().map_or(0, |b| b.up_w.shape.0[0])
    }

    /// The latent channels the video embedder takes beyond the latent's (256 with a control adapter, else 0).
    pub fn control_channels(&self) -> usize {
        self.video_w.shape.0[1] - CH
    }

    /// `forward`, also handing back intermediate values named as the checkpoint's modules are (for checking the
    /// port).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_traced(
        &self,
        e: &Engine,
        lat: &Tensor,
        sigma: f32,
        ctx: &Tensor,
        skip: Option<usize>,
        control: Option<&Tensor>,
        refs: Option<&RefKv>,
        trace: &mut Option<Vec<(String, Vec<f32>)>>,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [ch, h, w] = lat.shape.dims3("latent")?;
        ensure!(ch == CH, "latent has {ch} channels, expected {CH}");
        let [t, _] = ctx.shape.dims2("text states")?;
        let (hw, s) = (h * w, h * w + t);
        let rope = Tensor::from_f32(dev, [s, HD], &rope_table(&Self::positions(h, w, t)))?;
        let rope_text = Tensor::from_f32(dev, [t, HD], &rope_table(&Self::positions(h, w, t)[hw..]))?;
        let (m, hm) = self.modulation(e, sigma)?;
        if let Some(t) = trace.as_mut() {
            t.push(("shared_block_modulation".into(), m.clone()));
            t.push(("video_head_modulation".into(), hm.clone()));
        }
        let d = self.d;
        let mods: Vec<Tensor> = (0..6).map(|i| slice(e, &m, i * d, d)).collect::<Result<_>>()?;
        let (head_shift, head_scale) = (slice(e, &hm, 0, d)?, slice(e, &hm, d, d)?);
        let _pass = self.fetch_layers(e)?;

        // the rows: [image tokens | text tokens]
        let txt = self.embed_text(e, ctx, &rope_text)?;
        let img = self.embed_latent(e, lat, control)?;
        let (ci, hwl) = (CH as i32, hw as i64);
        if let Some(tr) = trace.as_mut() {
            tr.push(("text_embedder".into(), txt.to_f32()?));
            tr.push(("video_embedder".into(), img.to_f32()?));
        }
        let x = Tensor::alloc(dev, DType::F32, [s, d])?;
        let cp = dev.function(&MOSS, "moss_copy")?;
        for (src, off) in [(&img, 0usize), (&txt, hw * d)] {
            let (sp, xp, o, n) = (src.ptr(), x.ptr(), off as i64, src.numel() as i64);
            launch(
                dev,
                &cp,
                (blocks_for(src.numel()), 1, 1),
                256,
                0,
                &mut [arg(&sp), arg(&xp), arg(&o), arg(&n)],
            )?;
        }

        self.blocks(e, &x, &mods, &rope, skip, refs, None, trace)?;

        // the head over the image rows: modulated norm, linear to 128, back to [128, H, W]
        let xi = x.prefix([hw, d])?;
        let y = self.norm(e, &xi, &self.final_norm, Some((&head_shift, &head_scale)))?;
        let out_rows = ops::matmul(e, &y, &self.final_w, Precision::F32)?;
        if let Some(tr) = trace.as_mut() {
            tr.push(("final_linear_video".into(), out_rows.to_f32()?));
        }
        let out = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
        let f = dev.function(&MOSS, "moss_unpatch")?;
        let (rp, op) = (out_rows.ptr(), out.ptr());
        launch(
            dev,
            &f,
            (blocks_for(hw * CH), 1, 1),
            256,
            0,
            &mut [arg(&rp), arg(&op), arg(&ci), arg(&hwl)],
        )?;
        Ok(out)
    }

    /// The blocks over rows x [s, D] in place, with the step's modulation and the rows' RoPE table. `refs`: reference
    /// keys and values each block's attention also attends to; `kv_out`: where the reference pass keeps each block's
    /// keys and values.
    #[allow(clippy::too_many_arguments)]
    fn blocks(
        &self,
        e: &Engine,
        x: &Tensor,
        mods: &[Tensor],
        rope: &Tensor,
        skip: Option<usize>,
        refs: Option<&RefKv>,
        mut kv_out: Option<&mut Vec<(Tensor, Tensor)>>,
        trace: &mut Option<Vec<(String, Vec<f32>)>>,
    ) -> Result<()> {
        let dev = &e.dev;
        let [s, _] = x.shape.dims2("rows")?;
        let (d, heads, ffn, n_layers) = (self.d, self.heads, self.ffn, self.layers.len());
        // the kernels' mode: int8 products in the fused kernels, or (shared linears) F32 rows and products, the rows
        // for the next product written where the int8 ones were
        let shared = self.layers.iter().any(|l| matches!(l.w[0], Lin::Shared(_)));
        let f32m = shared as i32;
        let q8 = Tensor::alloc(dev, if shared { DType::F32 } else { DType::I8 }, [s, ffn])?;
        let xs = Tensor::alloc(dev, DType::F32, [s])?;
        let (qh, kh, vh) = (
            Tensor::alloc(dev, DType::F32, [heads, s, HD])?,
            Tensor::alloc(dev, DType::F32, [heads, s, HD])?,
            Tensor::alloc(dev, DType::F32, [heads, s, HD])?,
        );
        let k_cat = dev.function(&MOSS, "moss_kv_cat")?;
        let (k_rnq, k_mnq, k_qkv, k_rq, k_res, k_situq) = (
            dev.function(&MOSS, "moss_rnq")?,
            dev.function(&MOSS, "moss_mnq")?,
            dev.function(&MOSS, "moss_qkv2")?,
            dev.function(&MOSS, "moss_rq")?,
            dev.function(&MOSS, "moss_res")?,
            dev.function(&MOSS, "moss_situq")?,
        );
        let (xp, q8p, xsp, di, si) = (x.ptr(), q8.ptr(), xs.ptr(), d as i32, s as u32);
        let live: Vec<usize> = (0..n_layers).filter(|&i| skip != Some(i)).collect();
        // a streamed model drops each block's copies once it has run (and a skipped block's when the run passes it), in
        // the order they were fetched
        let stream = self.streams();
        let drop_block = |li: usize| -> Result<()> {
            for w in &self.layers[li].w {
                self.release(e, w)?;
            }
            Ok(())
        };
        // a residual is fused with the norm and quantization that follow it (moss_rnq); `normed` says the current
        // layer's first norm was done that way by the layer before
        let mut normed = false;
        for (pos, &li) in live.iter().enumerate() {
            if stream && li > 0 && skip == Some(li - 1) {
                drop_block(li - 1)?;
            }
            let l = &self.layers[li];
            let q8d = q8.prefix([s, d])?;
            // attention half: modulated norm -> int8 qkv -> heads -> attention -> int8 o -> gated residual
            if !normed {
                let (wp, shp, scp) = (l.n1.ptr(), mods[0].ptr(), mods[1].ptr());
                launch(
                    dev,
                    &k_mnq,
                    (si, 1, 1),
                    256,
                    (d * 4) as u32,
                    &mut [
                        arg(&xp),
                        arg(&wp),
                        arg(&shp),
                        arg(&scp),
                        arg(&q8p),
                        arg(&xsp),
                        arg(&di),
                        arg(&EPS),
                        arg(&f32m),
                    ],
                )?;
            }
            let c = self.lin_mm(e, &q8d, &l.w[0])?;
            let (cp_, wsp, qnp, knp, rp, qp, kp, vp) = (
                c.ptr(),
                l.ws[0].ptr(),
                l.qn.ptr(),
                l.kn.ptr(),
                rope.ptr(),
                qh.ptr(),
                kh.ptr(),
                vh.ptr(),
            );
            let (ri, hi) = (s as i32, heads as i32);
            launch(
                dev,
                &k_qkv,
                (si, 1, 1),
                256,
                0,
                &mut [
                    arg(&cp_),
                    arg(&xsp),
                    arg(&wsp),
                    arg(&qnp),
                    arg(&knp),
                    arg(&rp),
                    arg(&qp),
                    arg(&kp),
                    arg(&vp),
                    arg(&ri),
                    arg(&hi),
                    arg(&EPS),
                    arg(&f32m),
                ],
            )?;
            if let Some(out) = kv_out.as_mut() {
                // the reference pass: this block's keys and values, kept as FP16
                out.push((ops::cast(e, &kh, DType::F16)?, ops::cast(e, &vh, DType::F16)?));
            }
            let opts = AttnOpts {
                scale: 1.0 / (HD as f32).sqrt(),
                kv_group: 1,
                causal: false,
                int8: false,
                int8_pv: true,
                keys: None,
            };
            // (an edit's attention to its references, more keys than queries, is int8's alone: it keeps int8)
            let (ref_opts, opts) = (opts, self.attn.map_or(opts, |m| m.apply(opts)));
            let a = match refs {
                // the references' keys and values after the image and text tokens'
                Some(rk) => {
                    let (rkt, rvt) = &rk.kv[li];
                    let r = rk.tokens;
                    let (ka, va) = (
                        Tensor::alloc(dev, DType::F32, [heads, s + r, HD])?,
                        Tensor::alloc(dev, DType::F32, [heads, s + r, HD])?,
                    );
                    for (dst, a, b) in [(&ka, &kh, rkt), (&va, &vh, rvt)] {
                        let (dp, ap, bp, hi2, sl, rl) = (dst.ptr(), a.ptr(), b.ptr(), heads as i32, s as i64, r as i64);
                        launch(
                            dev,
                            &k_cat,
                            (blocks_for(dst.numel()), 1, 1),
                            256,
                            0,
                            &mut [arg(&dp), arg(&ap), arg(&bp), arg(&hi2), arg(&sl), arg(&rl)],
                        )?;
                    }
                    ops::attention(e, &qh, &ka, &va, ref_opts)?
                }
                None => ops::attention(e, &qh, &kh, &vh, opts)?,
            };
            // (a shared linear takes the attention's F32 rows as they are)
            let c = if shared {
                self.lin_mm(e, &a, &l.w[1])?
            } else {
                let ap = a.ptr();
                launch(
                    dev,
                    &k_rq,
                    (si, 1, 1),
                    256,
                    (d * 4) as u32,
                    &mut [arg(&ap), arg(&q8p), arg(&xsp), arg(&di)],
                )?;
                self.lin_mm(e, &q8d, &l.w[1])?
            };
            // gated residual, then the FFN half's modulated norm and quantization, in one kernel
            let (cp_, wsp, gp, wp, shp, scp) = (
                c.ptr(),
                l.ws[1].ptr(),
                mods[2].ptr(),
                l.n2.ptr(),
                mods[3].ptr(),
                mods[4].ptr(),
            );
            launch(
                dev,
                &k_rnq,
                (si, 1, 1),
                256,
                (d * 4) as u32,
                &mut [
                    arg(&xp),
                    arg(&cp_),
                    arg(&xsp),
                    arg(&wsp),
                    arg(&gp),
                    arg(&wp),
                    arg(&shp),
                    arg(&scp),
                    arg(&q8p),
                    arg(&xsp),
                    arg(&di),
                    arg(&EPS),
                    arg(&f32m),
                ],
            )?;
            // FFN half: int8 up|gate -> situ -> int8 down -> gated residual (with the next layer's first norm)
            let c = self.lin_mm(e, &q8d, &l.w[2])?;
            let (cp_, wsp, fi) = (c.ptr(), l.ws[2].ptr(), ffn as i32);
            launch(
                dev,
                &k_situq,
                (si, 1, 1),
                256,
                (ffn * 4) as u32,
                &mut [
                    arg(&cp_),
                    arg(&xsp),
                    arg(&wsp),
                    arg(&q8p),
                    arg(&xsp),
                    arg(&fi),
                    arg(&f32m),
                ],
            )?;
            let c = self.lin_mm(e, &q8, &l.w[3])?;
            let (cp_, wsp, gp) = (c.ptr(), l.ws[3].ptr(), mods[5].ptr());
            match live.get(pos + 1) {
                Some(&next) => {
                    let (wp, shp, scp) = (self.layers[next].n1.ptr(), mods[0].ptr(), mods[1].ptr());
                    launch(
                        dev,
                        &k_rnq,
                        (si, 1, 1),
                        256,
                        (d * 4) as u32,
                        &mut [
                            arg(&xp),
                            arg(&cp_),
                            arg(&xsp),
                            arg(&wsp),
                            arg(&gp),
                            arg(&wp),
                            arg(&shp),
                            arg(&scp),
                            arg(&q8p),
                            arg(&xsp),
                            arg(&di),
                            arg(&EPS),
                            arg(&f32m),
                        ],
                    )?;
                    normed = true;
                }
                None => launch(
                    dev,
                    &k_res,
                    (si, 1, 1),
                    256,
                    0,
                    &mut [
                        arg(&xp),
                        arg(&cp_),
                        arg(&xsp),
                        arg(&wsp),
                        arg(&gp),
                        arg(&di),
                        arg(&f32m),
                    ],
                )?,
            }
            if stream {
                drop_block(li)?;
            }
            if let Some(tr) = trace.as_mut()
                && [0, 21, 41].contains(&li)
            {
                tr.push((format!("layers.{li}"), x.to_f32()?));
            }
        }
        if stream && skip == Some(n_layers - 1) {
            drop_block(n_layers - 1)?;
        }

        Ok(())
    }

    /// Puts parked block weights on the GPU until `evict`: holds the base weights and the merged copies there (each
    /// stays while any resident model that shares it holds it).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        let newly = self.res.make_resident(&e.weights, self.base_weights())?;
        let mut got: Vec<Arc<super::lora::Merged>> = Vec::new();
        for w in self.layers.iter().flat_map(|l| l.w.iter()) {
            let Lin::Merged(m) = w else { continue };
            // (resident already, or loaded for good: its copies are only made sure of)
            let r = if newly { m.hold(e) } else { m.tensor(e).map(drop) };
            if let Err(err) = r {
                // not resident after all (the GPU full part-way): what it held so far is let go, so the next try
                // starts from nothing held
                for g in &got {
                    let _ = g.unhold(e);
                }
                if newly {
                    let _ = self.res.evict(&e.weights);
                }
                return Err(err);
            }
            if newly {
                got.push(m.clone());
            }
        }
        if newly {
            *self.held.0.lock().unwrap() = got;
        }
        Ok(())
    }

    /// Takes resident parked block weights off the GPU: lets go of its holds on the base weights and on the merged
    /// copies (each stays while another resident model holds it; a merged copy no model holds moves to host memory).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        let was = self.res.evict(&e.weights);
        let held = std::mem::take(&mut *self.held.0.lock().unwrap());
        let mut first = was.map(|_| ());
        for m in held {
            if let Err(err) = m.unhold(e)
                && first.is_ok()
            {
                first = Err(err);
            }
        }
        first
    }
}

#[cfg(test)]
mod tests {
    /// The released files' sizes, read as the loader reads them (those of the files that are in PIXELAGO_MODELS, and
    /// one at least).
    #[test]
    #[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
    fn released_files_read_as_the_released_sizes() {
        let models = crate::testing::models();
        let mut checked = 0;
        for f in ["moss_image_base_int8_convrot", "moss_image_sft_int8_convrot"] {
            let path = models.join(format!("diffusion_models/{f}.safetensors"));
            let Ok(ck) = crate::safetensors::Checkpoint::open(&path) else {
                continue;
            };
            checked += 1;
            assert_eq!(
                super::dims(&ck).unwrap(),
                (super::D, 8192, 4096, super::LAYERS, 2),
                "{f}"
            );
        }
        assert!(checked > 0, "neither released file is in {}", models.display());
    }
}
