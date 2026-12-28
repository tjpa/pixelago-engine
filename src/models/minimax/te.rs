//! The text encoder: Qwen3-VL-32B's language model, its first 50 layers. Its output is the hidden state after layer 50,
//! not normalized.
//!
//! A file whose linears are all int8 convrot runs on this file's fused kernels (`Fused`); one in any other format the
//! shared linear reads (NVFP4, fp8, bf16, or a mix) runs on the Qwen3 text encoder's shared path, with MiniMax-H3's
//! settings (`qwen3::te::TextEncoder::load_minimax`). docs/linear-formats.md, step 2.
//!
//! An int8 convrot linear layer: the input row is rotated by a 256-point Hadamard matrix in chunks of 256, quantized
//! to int8 with one scale a row (max |v| / 127), multiplied by the int8 weight (int32 out), and dequantized with the
//! row's scale times the weight's per-output scale. The fused kernels do the rotation, quantization and dequantization
//! next to the norms, RoPE and SwiGLU around each product.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::models::qwen3::te::{Pictures, embed, picture_rows};
use crate::models::qwen3::vision::{Seen, Vision};
use crate::ops::{self, AttnOpts, Fx, OutLayout, Precision, bits, fx};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

/// The real model's sizes (a file's own are read from its tensors' shapes: `Dims`).
pub const D: usize = 5120;
pub const HEADS: usize = 64;
pub const KV_HEADS: usize = 8;
pub const HD: usize = 128;
pub const FF: usize = 25600;
/// the layers run (the file may have more: Qwen3-VL-32B has 64)
pub const LAYERS: usize = 50;
const EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;

const PROJ: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// A checkpoint's sizes, from its tensors' shapes (the real model's are the consts above; a small one, a test's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// hidden size
    pub d: usize,
    /// query heads and key-value heads, of HD
    pub heads: usize,
    pub kv_heads: usize,
    /// the MLP's hidden size
    pub ff: usize,
    /// the layers run: the file's (counted from layer 0), at most LAYERS
    pub layers: usize,
}

impl Dims {
    /// The sizes of the checkpoint's model, read from its layer-0 shapes and its layer count.
    pub fn of(ck: &Checkpoint) -> Result<Dims> {
        let shape = |p: &str| -> Result<[usize; 2]> {
            let t = ck.get(&format!("model.layers.0.{p}.weight"))?;
            let s = &t.shape;
            ensure!(
                s.len() == 2,
                "model.layers.0.{p}.weight is {s:?}, expected 2 dimensions"
            );
            // (an NVFP4 weight holds two values a byte)
            let packed = if t.dtype == crate::safetensors::FileDType::U8 {
                2
            } else {
                1
            };
            Ok([s[0], s[1] * packed])
        };
        let [qd, d] = shape("self_attn.q_proj")?;
        let [kd, _] = shape("self_attn.k_proj")?;
        let [ff, _] = shape("mlp.gate_proj")?;
        let layers = (0..LAYERS)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("model.layers.{l}.self_attn.q_proj.weight"))
            })
            .count();
        // the fused kernels rotate rows in chunks of 256 and take heads of 128
        ensure!(
            d % 256 == 0
                && ff % 256 == 0
                && qd % HD == 0
                && kd % HD == 0
                && kd > 0
                && (qd / HD).is_multiple_of(kd / HD),
            "text encoder sizes: hidden {d}, MLP {ff} (multiples of 256), q {qd}, k {kd} (heads of {HD})"
        );
        Ok(Dims {
            d,
            heads: qd / HD,
            kv_heads: kd / HD,
            ff,
            layers,
        })
    }

    fn qd(&self) -> usize {
        self.heads * HD
    }

    fn kd(&self) -> usize {
        self.kv_heads * HD
    }

    /// The small per-layer tensors, all layers in one F32 buffer P: layer b's tensor at b * PL + its offset here.
    fn small(&self) -> [(&'static str, usize, &'static str); 11] {
        let (d, qd, kd, ff) = (self.d, self.qd(), self.kd(), self.ff);
        [
            ("inn", d, "input_layernorm.weight"),
            ("pon", d, "post_attention_layernorm.weight"),
            ("qn", HD, "self_attn.q_norm.weight"),
            ("kn", HD, "self_attn.k_norm.weight"),
            ("sq", qd, "self_attn.q_proj.weight_scale"),
            ("sk", kd, "self_attn.k_proj.weight_scale"),
            ("sv", kd, "self_attn.v_proj.weight_scale"),
            ("so", d, "self_attn.o_proj.weight_scale"),
            ("sg", ff, "mlp.gate_proj.weight_scale"),
            ("su", ff, "mlp.up_proj.weight_scale"),
            ("sd", d, "mlp.down_proj.weight_scale"),
        ]
    }

    fn small_offset(&self, tag: &str) -> usize {
        let mut o = 0;
        for (t, n, _) in self.small() {
            if t == tag {
                return o;
            }
            o += n;
        }
        unreachable!("no small tensor {tag}")
    }

    fn layer_size(&self) -> usize {
        self.small().iter().map(|(_, n, _)| n).sum()
    }
}

/// RoPE's inverse frequencies, computed in float32: 1 / theta^(2i / 128).
pub fn inv_freq() -> Vec<f32> {
    (0..HD / 2)
        .map(|i| 1.0f32 / crate::fma::powf32(THETA, (2 * i) as f32 / HD as f32))
        .collect()
}

/// MiniMax-H3's text encoder, on the path its file's formats take.
pub enum TextEncoder {
    /// int8 convrot throughout: the fused kernels
    Fused(Box<Fused>),
    /// any other format: the shared linear, through the Qwen3 text encoder
    Shared {
        te: Box<crate::models::qwen3::te::TextEncoder>,
        dims: Dims,
    },
}

/// Whether every layer's linears (those run) are int8 convrot, which the fused kernels take.
fn all_int8(ck: &Checkpoint, layers: usize) -> bool {
    (0..layers).all(|l| {
        PROJ.iter().all(|p| {
            ck.tensors
                .get(&format!("model.layers.{l}.{p}.weight"))
                .is_some_and(|t| t.dtype == crate::safetensors::FileDType::I8)
        })
    }) && ck
        .tensors
        .get("model.embed_tokens.weight")
        .is_some_and(|t| t.dtype == crate::safetensors::FileDType::BF16)
}

impl TextEncoder {
    /// Opens the checkpoint and queues every layer's weights to the GPU.
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<TextEncoder> {
        TextEncoder::load_as(e, path, Residency::Load)
    }

    /// `load`, or with `Residency::Park` the weights parked in pinned host memory (streamed by `encode` unless
    /// `make_resident` put them on the GPU). An all-int8-convrot file runs fused; any other, shared.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<TextEncoder> {
        let path = path.as_ref();
        let ck = Checkpoint::open(path)?;
        let dims = Dims::of(&ck)?;
        if all_int8(&ck, dims.layers) {
            return Ok(TextEncoder::Fused(Box::new(Fused::load_as(e, path, res)?)));
        }
        let te = crate::models::qwen3::te::TextEncoder::load_minimax(e, path, res)?;
        Ok(TextEncoder::Shared { te: Box::new(te), dims })
    }

    /// The model's sizes (the real model's: hidden 5120, 50 layers).
    pub fn dims(&self) -> Dims {
        match self {
            TextEncoder::Fused(f) => f.dims,
            TextEncoder::Shared { dims, .. } => *dims,
        }
    }

    /// Whether it runs on the fused int8 kernels.
    pub fn fused(&self) -> bool {
        matches!(self, TextEncoder::Fused(_))
    }

    /// The hidden state after layer 50 for a prompt's token ids, [T, 5120].
    pub fn encode(&self, e: &Engine, ids: &[u32]) -> Result<Tensor> {
        match self {
            TextEncoder::Fused(f) => f.encode(e, ids),
            TextEncoder::Shared { te, .. } => te.encode_ids_for(e, ids, crate::models::qwen3::te::Use::MiniMax, None),
        }
    }

    /// `encode` for ids holding an image token for each picture in `seen` (its vision tower's rows, which take the
    /// token's place): the hidden states, and each picture's span (its first row and its rows).
    pub fn encode_pictures(&self, e: &Engine, ids: &[u32], seen: &[Seen]) -> Result<(Tensor, Vec<(usize, usize)>)> {
        match self {
            TextEncoder::Fused(f) => {
                let (pics, spans, _) = picture_rows(e, &f.ck, "model.", f.dims.d, ids, seen)?;
                Ok((f.run(e, &pics.x, Some(&pics))?, spans))
            }
            TextEncoder::Shared { te, .. } => {
                te.encode_pictures(e, ids, seen, crate::models::qwen3::te::Use::MiniMax, None)
            }
        }
    }

    /// The file's vision tower, on the GPU until it is dropped.
    pub fn vision(&self, e: &Engine) -> Result<Vision> {
        match self {
            TextEncoder::Fused(f) => Vision::load(e, &f.ck.path),
            TextEncoder::Shared { te, .. } => te.vision_apart(e),
        }
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        match self {
            TextEncoder::Fused(f) => f.make_resident(e),
            TextEncoder::Shared { te, .. } => te.make_resident(e),
        }
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        match self {
            TextEncoder::Fused(f) => f.evict(e),
            TextEncoder::Shared { te, .. } => te.evict(e),
        }
    }

    /// Releases the weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        match self {
            TextEncoder::Fused(f) => f.free(e),
            TextEncoder::Shared { te, .. } => te.free(e),
        }
    }
}

/// The text encoder on the fused int8 convrot kernels.
pub struct Fused {
    ck: Checkpoint,
    dims: Dims,
    weights: Vec<[Weight; 7]>,
    p: Tensor,
    invf: Tensor,
    zeros: Tensor,
    /// parked or loaded; streamed or resident
    res: Residence,
}

impl Fused {
    /// Opens the checkpoint and queues every layer's weights (`Residency::Park`: parked in pinned host memory, then
    /// `encode` streams them, fetching them all under the store's budget and dropping each layer's after the layer,
    /// unless `make_resident` put them on the GPU); the small tensors are read now.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Fused> {
        let ck = Checkpoint::open(path)?;
        let dims = Dims::of(&ck)?;
        let mut weights = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            let w: Vec<Weight> = PROJ
                .iter()
                .map(|p| {
                    e.weights
                        .add(res, &ck, &format!("model.layers.{l}.{p}.weight"), Convert::None)
                })
                .collect::<Result<_>>()?;
            weights.push(w.try_into().unwrap());
        }
        let pl = dims.layer_size();
        let mut p = vec![0f32; dims.layers * pl];
        for l in 0..dims.layers {
            for (tag, n, suffix) in dims.small() {
                let v = ck.read_f32(&format!("model.layers.{l}.{suffix}"))?;
                ensure!(
                    v.len() == n,
                    "model.layers.{l}.{suffix}: {} values, expected {n}",
                    v.len()
                );
                let o = l * pl + dims.small_offset(tag);
                p[o..o + n].copy_from_slice(&v);
            }
        }
        let p = Tensor::from_f32(&e.dev, [p.len()], &p)?;
        let invf = Tensor::from_f32(&e.dev, [HD / 2], &inv_freq())?;
        let zeros = Tensor::zeros(&e.dev, DType::F32, [3 * dims.d])?;
        Ok(Fused {
            ck,
            dims,
            weights,
            p,
            invf,
            zeros,
            res: Residence::new(res),
        })
    }

    /// The hidden state after layer 50 for a prompt's token ids, [T, 5120].
    pub fn encode(&self, e: &Engine, ids: &[u32]) -> Result<Tensor> {
        ensure!(!ids.is_empty(), "text encoder: no tokens");
        self.run(e, &embed(e, &self.ck, "model.", ids, self.dims.d)?, None)
    }

    /// The layers over the embedded rows `x` (updated in place), at their places, or with pictures at `pics`' angles,
    /// their deepstack rows added after the first layers.
    fn run(&self, e: &Engine, x: &Tensor, pics: Option<&Pictures>) -> Result<Tensor> {
        let Dims {
            d, heads, kv_heads, ff, ..
        } = self.dims;
        let (qd, kd) = (self.dims.qd(), self.dims.kd());
        let t = x.shape.dims2("embedded rows")?[0];
        let _pass = self
            .res
            .stream(&e.weights, self.weights.iter().flatten().cloned().collect())?;
        let stream = _pass.is_some();
        let dev = &e.dev;
        let (ang, own) = pics.map_or((&self.invf, 0), |p| (&p.ang, 1));

        let pl = self.dims.layer_size();
        let tt = t as u32;
        let eb = bits(EPS);
        // the widest row quantized: the MLP's (the real model's 25600)
        let q8 = Tensor::alloc(dev, DType::I8, [t, ff.max(d).max(qd)])?;
        let xs = Tensor::alloc(dev, DType::F32, [t])?;
        let ps = Tensor::alloc(dev, DType::F32, [t])?;
        let rot = Tensor::alloc(dev, DType::F32, [t, ff])?;
        let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
        let kh = Tensor::alloc(dev, DType::F32, [kv_heads, t, HD])?;
        let vh = Tensor::alloc(dev, DType::F32, [kv_heads, t, HD])?;
        let act = Tensor::alloc(dev, DType::F32, [t, qd])?;
        let (p, z) = (&self.p, &self.zeros);
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: heads / kv_heads,
            causal: true,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        for (l, w) in self.weights.iter().enumerate() {
            let lo = |tag: &str| (l * pl + self.dims.small_offset(tag)) as u32;
            let q8v = |k: usize| q8.prefix([t, k]);
            // input norm, rotation, quantization
            fx(
                e,
                Fx::Nq,
                [Some(x), Some(p), Some(z), Some(&q8), Some(&xs), None],
                tt,
                &[d as u32, 0, eb, lo("inn"), 0, 0, 0, 1],
            )?;
            let cq = ops::matmul(e, &q8v(d)?, &w[0], Precision::F32)?;
            let ck = ops::matmul(e, &q8v(d)?, &w[1], Precision::F32)?;
            let cv = ops::matmul(e, &q8v(d)?, &w[2], Precision::F32)?;
            fx(
                e,
                Fx::Tq,
                [Some(&cq), Some(p), Some(&xs), Some(ang), Some(&qh), None],
                tt,
                &[qd as u32, heads as u32, tt, eb, 1, lo("sq"), lo("qn"), own],
            )?;
            fx(
                e,
                Fx::Tq,
                [Some(&ck), Some(p), Some(&xs), Some(ang), Some(&kh), None],
                tt,
                &[kd as u32, kv_heads as u32, tt, eb, 1, lo("sk"), lo("kn"), own],
            )?;
            fx(
                e,
                Fx::Tq,
                [Some(&cv), Some(p), Some(&xs), Some(ang), Some(&vh), None],
                tt,
                &[kd as u32, kv_heads as u32, tt, eb, 0, lo("sv"), 0],
            )?;
            ops::attention_into(e, &qh, &kh, &vh, &act, OutLayout::rows(heads, HD), attn)?;
            fx(
                e,
                Fx::Rq,
                [Some(&act), Some(&q8), Some(&xs), None, None, None],
                tt,
                &[qd as u32],
            )?;
            let co = ops::matmul(e, &q8v(qd)?, &w[3], Precision::F32)?;
            // residual, post-attention norm, rotation, quantization
            fx(
                e,
                Fx::Rnq,
                [Some(x), Some(&co), Some(p), Some(&xs), Some(z), Some(&q8)],
                tt,
                &[d as u32, 0, eb, lo("so"), 0, lo("pon"), 0, 0, 0, 1],
            )?;
            let cg = ops::matmul(e, &q8v(d)?, &w[4], Precision::F32)?;
            let cu = ops::matmul(e, &q8v(d)?, &w[5], Precision::F32)?;
            fx(
                e,
                Fx::S2q,
                [Some(&cg), Some(&cu), Some(p), Some(&xs), Some(&q8), Some(&rot)],
                tt,
                &[ff as u32, lo("sg"), lo("su")],
            )?;
            let cd = ops::matmul(e, &q8v(ff)?, &w[6], Precision::F32)?;
            fx(
                e,
                Fx::Res,
                [Some(x), Some(&cd), Some(p), Some(&xs), Some(z), Some(&ps)],
                tt,
                &[d as u32, 0, lo("sd"), 0, 0, 1, 1],
            )?;
            for (start, ds) in pics.iter().flat_map(|p| &p.spans) {
                if let Some(rows) = ds.get(l) {
                    let v = x.slice0(*start, rows.shape.dims2("deepstack rows")?[0])?;
                    ops::copy_cols(e, &ops::add(e, &v, rows)?, &v, 0)?;
                }
            }
            if stream {
                for wt in w {
                    e.weights.drop_gpu(wt)?;
                }
            }
        }
        Ok(x.clone())
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res
            .make_resident(&e.weights, self.weights.iter().flatten().cloned())
            .map(|_| ())
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// Releases the weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        for ws in &self.weights {
            for w in ws {
                e.weights.free(w.clone())?;
            }
        }
        Ok(())
    }
}
