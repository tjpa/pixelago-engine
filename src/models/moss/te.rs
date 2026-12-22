//! MOSS-Image's text encoder: Qwen3.5 9B (Comfy-Org's qwen3.5_9b_int8_convrot), language model only. 32 layers, every
//! fourth a gated full-attention layer (16 query heads, 4 key/value heads, head size 256, RoPE on the first 64 dims),
//! the others Gated DeltaNet linear attention (16 key heads and 32 value heads of 128, causal conv, gated delta rule);
//! SwiGLU MLPs; RMSNorms with (1 + w) weights. The prompt goes through MOSS-Image's chat template and the final
//! normed states are the conditioning.
//!
//! All linears but the DeltaNet gates (a, b) are int8 convrot, run as in the DiT. The embedding table (int8, rotated)
//! stays in the file: a prompt's rows are read, dequantized and un-rotated on the host.

use crate::fileio::ReadAt;
use crate::tokenizer::Source;
use std::fs::File;
use std::path::{Path, PathBuf};

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{allow_smem, arg, blocks_for, launch};
use crate::ops::{self, Precision};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

/// moss_res's last parameter: the text encoder's products are int8's (not F32: kernels/moss.cu `dqx`).
const INT8: i32 = 0;
use crate::weights::{Convert, Residence, Residency, Weight};

pub(crate) static QWEN35: KernelSource = KernelSource {
    name: "qwen35",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/moss.cu"),
        "\n",
        include_str!("../../../kernels/qwen35.cu")
    ),
    no_fma: false,
};

// (the width, depth, FFN width and head counts are read from the file: 4096, 32, 12288; 16 query and 4 key/value
// heads; 16 key and 32 value heads for the 9B. The head sizes are the kernels': 256 for attention, 128 for DeltaNet.)
const EPS: f32 = 1e-6;
// gated attention
const HD: usize = 256;
const ROT: usize = 64;
const THETA: f64 = 10_000_000.0;

const PRE: &str = "model.language_model.";
const TEMPLATE: (&str, &str) = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n");

struct W8 {
    w: Weight,
    ws: Tensor,
}

enum Mix {
    Delta {
        qkv: W8,
        z: W8,
        a: Tensor,
        b: Tensor,
        conv: Tensor,
        a_log: Tensor,
        dt_bias: Tensor,
        norm: Tensor,
        out: W8,
    },
    Attn {
        q: W8,
        k: W8,
        v: W8,
        o: W8,
        qn: Tensor,
        kn: Tensor,
    },
}

struct Layer {
    ln1: Tensor,
    ln2: Tensor,
    mix: Mix,
    gate: W8,
    up: W8,
    down: W8,
}

pub struct TextEncoder {
    tok: tokenizers::Tokenizer,
    path: PathBuf,
    /// embed_tokens.weight's byte offset in the file, and its rows' scales' offset
    embed_at: u64,
    scale_at: u64,
    vocab: usize,
    layers: Vec<Layer>,
    final_norm: Tensor,
    invf: Tensor,
    /// parked or loaded; streamed or resident
    res: Residence,
    dims: Dims,
}

/// The encoder's sizes, from its file.
#[derive(Clone, Copy, Debug)]
struct Dims {
    /// width; MLP width
    d: usize,
    ffn: usize,
    /// attention query and key/value heads (of 256); 0 without attention layers
    heads: usize,
    kv_heads: usize,
    /// DeltaNet key and value heads (of 128)
    k_heads: usize,
    v_heads: usize,
}

impl Dims {
    fn read(ck: &Checkpoint, layers: usize) -> Result<Dims> {
        let rows =
            |name: &str| -> Result<usize> { Ok(ck.get(&format!("{PRE}{name}"))?.shape.first().copied().unwrap_or(0)) };
        let d = ck
            .get(&format!("{PRE}embed_tokens.weight"))?
            .shape
            .get(1)
            .copied()
            .unwrap_or(0);
        let ffn = rows("layers.0.mlp.gate_proj.weight")?;
        let (mut heads, mut kv_heads) = (0, 0);
        if let Some(a) = (0..layers).find(|l| (l + 1) % 4 == 0) {
            // the query projection interleaves each head's gate
            heads = rows(&format!("layers.{a}.self_attn.q_proj.weight"))? / (2 * HD);
            kv_heads = rows(&format!("layers.{a}.self_attn.k_proj.weight"))? / HD;
        }
        let v_heads = rows("layers.0.linear_attn.in_proj_a.weight")?;
        let k_heads = rows("layers.0.linear_attn.in_proj_qkv.weight")?.saturating_sub(v_heads * 128) / 256;
        let dims = Dims {
            d,
            ffn,
            heads,
            kv_heads,
            k_heads,
            v_heads,
        };
        // the row kernels rotate 256-wide chunks; both mixers' outputs go through the D-wide output projection
        ensure!(
            d % 256 == 0
                && ffn % 256 == 0
                && ffn >= d
                && v_heads * 128 == d
                && k_heads > 0
                && v_heads % k_heads == 0
                && (heads == 0 || (heads * HD == d && kv_heads > 0 && heads % kv_heads == 0)),
            "text encoder sizes {dims:?} are not ones it runs"
        );
        Ok(dims)
    }

    /// the DeltaNet's key width, value width and conv channels (q | k | v)
    fn kd(&self) -> usize {
        self.k_heads * 128
    }
    fn vd(&self) -> usize {
        self.v_heads * 128
    }
    fn conv(&self) -> usize {
        2 * self.kd() + self.vd()
    }
}

/// Every tensor's shape against the model's sizes (`Dims::read` took them from the first layers): the kernels read
/// each product, each row's scale, each norm and each head's small tensors by the model's sizes, not by the tensor's
/// own. The token table is read from the file a row at a time, as int8 with a scale a row.
fn check_shapes(ck: &Checkpoint, dims: &Dims, layers: usize) -> Result<()> {
    let is = |name: &str, want: &[usize]| -> Result<()> {
        let shape = &ck.get(&format!("{PRE}{name}"))?.shape;
        ensure!(
            shape == want,
            "text encoder: {name} is {shape:?}, where the model has {want:?}"
        );
        Ok(())
    };
    // an int8 linear: its weight, and a scale a row (kept as a vector or as a column)
    let linear = |name: &str, n: usize, k: usize| -> Result<()> {
        is(&format!("{name}.weight"), &[n, k])?;
        let scales: usize = ck.get(&format!("{PRE}{name}.weight_scale"))?.shape.iter().product();
        ensure!(
            scales == n,
            "text encoder: {name}.weight_scale has {scales} values for the weight's {n} rows"
        );
        Ok(())
    };
    let (d, ffn) = (dims.d, dims.ffn);
    ensure!(d > 0, "text encoder: no width");
    for l in 0..layers {
        let p = |s: &str| format!("layers.{l}.{s}");
        is(&p("input_layernorm.weight"), &[d])?;
        is(&p("post_attention_layernorm.weight"), &[d])?;
        if (l + 1) % 4 == 0 {
            ensure!(dims.heads > 0, "text encoder: an attention layer with no heads");
            // (the query projection interleaves each head's gate)
            linear(&p("self_attn.q_proj"), 2 * dims.heads * HD, d)?;
            linear(&p("self_attn.k_proj"), dims.kv_heads * HD, d)?;
            linear(&p("self_attn.v_proj"), dims.kv_heads * HD, d)?;
            linear(&p("self_attn.o_proj"), d, dims.heads * HD)?;
            is(&p("self_attn.q_norm.weight"), &[HD])?;
            is(&p("self_attn.k_norm.weight"), &[HD])?;
        } else {
            linear(&p("linear_attn.in_proj_qkv"), dims.conv(), d)?;
            linear(&p("linear_attn.in_proj_z"), dims.vd(), d)?;
            linear(&p("linear_attn.out_proj"), d, dims.vd())?;
            is(&p("linear_attn.in_proj_a.weight"), &[dims.v_heads, d])?;
            is(&p("linear_attn.in_proj_b.weight"), &[dims.v_heads, d])?;
            is(&p("linear_attn.A_log"), &[dims.v_heads])?;
            is(&p("linear_attn.dt_bias"), &[dims.v_heads])?;
            is(&p("linear_attn.norm.weight"), &[128])?;
        }
        linear(&p("mlp.gate_proj"), ffn, d)?;
        linear(&p("mlp.up_proj"), ffn, d)?;
        linear(&p("mlp.down_proj"), d, ffn)?;
    }
    is("norm.weight", &[d])?;
    let emb = ck.get(&format!("{PRE}embed_tokens.weight"))?;
    let sc = ck.get(&format!("{PRE}embed_tokens.weight_scale"))?;
    ensure!(
        emb.dtype == crate::safetensors::FileDType::I8
            && sc.dtype == crate::safetensors::FileDType::F32
            && sc.shape.iter().product::<usize>() == emb.shape[0],
        "text encoder: embed_tokens is {:?} {:?} with {:?} {:?} scales, not an int8 table with an F32 scale a row",
        emb.dtype,
        emb.shape,
        sc.dtype,
        sc.shape
    );
    Ok(())
}

/// 1 + w, for Qwen3.5's RMSNorms.
fn plus_one(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let v: Vec<f32> = ck.read_f32(name)?.iter().map(|x| 1.0 + x).collect();
    Tensor::from_f32(&e.dev, [v.len()], &v)
}

fn f32t(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let info = ck.get(name)?;
    let shape = info.shape.clone();
    Tensor::from_f32(&e.dev, shape, &ck.read_f32(name)?)
}

fn w8(e: &Engine, ck: &Checkpoint, res: Residency, name: &str) -> Result<W8> {
    let w = e.weights.add(res, ck, &format!("{PRE}{name}.weight"), Convert::None)?;
    let s = ck.read_f32(&format!("{PRE}{name}.weight_scale"))?;
    Ok(W8 {
        w,
        ws: Tensor::from_f32(&e.dev, [s.len()], &s)?,
    })
}

impl TextEncoder {
    pub fn load_as(
        e: &Engine,
        path: impl AsRef<Path>,
        tokenizer: impl Into<Source>,
        res: Residency,
    ) -> Result<TextEncoder> {
        let path = path.as_ref().to_path_buf();
        let ck = Checkpoint::open(&path)?;
        let tok = tokenizer.into().load()?;
        let emb = ck.get(&format!("{PRE}embed_tokens.weight"))?.clone();
        ensure!(emb.shape.len() == 2, "embed_tokens is {:?}", emb.shape);
        let sc = ck.get(&format!("{PRE}embed_tokens.weight_scale"))?.clone();
        let n_layers = (0..)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("{PRE}layers.{l}.input_layernorm.weight"))
            })
            .count();
        let dims = Dims::read(&ck, n_layers)?;
        check_shapes(&ck, &dims, n_layers)?;
        let conv_n = dims.conv();
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            let mix = if (l + 1) % 4 == 0 {
                Mix::Attn {
                    q: w8(e, &ck, res, &p("self_attn.q_proj"))?,
                    k: w8(e, &ck, res, &p("self_attn.k_proj"))?,
                    v: w8(e, &ck, res, &p("self_attn.v_proj"))?,
                    o: w8(e, &ck, res, &p("self_attn.o_proj"))?,
                    qn: plus_one(e, &ck, &format!("{PRE}{}", p("self_attn.q_norm.weight")))?,
                    kn: plus_one(e, &ck, &format!("{PRE}{}", p("self_attn.k_norm.weight")))?,
                }
            } else {
                let la = |s: &str| format!("{PRE}layers.{l}.linear_attn.{s}");
                let conv = ck.read_f32(&la("conv1d.weight"))?;
                ensure!(conv.len() == conv_n * 4, "conv1d has {} values", conv.len());
                Mix::Delta {
                    qkv: w8(e, &ck, res, &p("linear_attn.in_proj_qkv"))?,
                    z: w8(e, &ck, res, &p("linear_attn.in_proj_z"))?,
                    a: f32t(e, &ck, &la("in_proj_a.weight"))?,
                    b: f32t(e, &ck, &la("in_proj_b.weight"))?,
                    conv: Tensor::from_f32(&e.dev, [conv_n * 4], &conv)?,
                    a_log: f32t(e, &ck, &la("A_log"))?,
                    dt_bias: f32t(e, &ck, &la("dt_bias"))?,
                    norm: f32t(e, &ck, &la("norm.weight"))?,
                    out: w8(e, &ck, res, &p("linear_attn.out_proj"))?,
                }
            };
            layers.push(Layer {
                ln1: plus_one(e, &ck, &format!("{PRE}{}", p("input_layernorm.weight")))?,
                ln2: plus_one(e, &ck, &format!("{PRE}{}", p("post_attention_layernorm.weight")))?,
                mix,
                gate: w8(e, &ck, res, &p("mlp.gate_proj"))?,
                up: w8(e, &ck, res, &p("mlp.up_proj"))?,
                down: w8(e, &ck, res, &p("mlp.down_proj"))?,
            });
        }
        let invf: Vec<f32> = (0..ROT / 2)
            .map(|j| (1.0 / THETA.powf(2.0 * j as f64 / ROT as f64)) as f32)
            .collect();
        Ok(TextEncoder {
            tok,
            path,
            embed_at: emb.offset,
            scale_at: sc.offset,
            vocab: emb.shape[0],
            layers,
            final_norm: plus_one(e, &ck, &format!("{PRE}norm.weight"))?,
            invf: Tensor::from_f32(&e.dev, [ROT / 2], &invf)?,
            res: Residence::new(res),
            dims,
        })
    }

    /// The token ids of a prompt in MOSS-Image's chat template (trimmed, an open think block after the turn).
    pub fn tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        let text = format!("{}{}{}", TEMPLATE.0, prompt.trim(), TEMPLATE.1);
        let enc = self
            .tok
            .encode(text.as_str(), false)
            .map_err(|err| Error::Shape(format!("tokenizer: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// The embeddings of `ids` [T, D]: int8 rows times their scales, un-rotated.
    fn embed(&self, e: &Engine, ids: &[u32]) -> Result<Tensor> {
        let d = self.dims.d;
        let f = File::open(&self.path)?;
        let mut out = vec![0f32; ids.len() * d];
        let mut row = vec![0u8; d];
        let mut sb = [0u8; 4];
        for (t, &id) in ids.iter().enumerate() {
            ensure!((id as usize) < self.vocab, "token {id} is outside the vocabulary");
            f.read_exact_at(&mut row, self.embed_at + id as u64 * d as u64)?;
            f.read_exact_at(&mut sb, self.scale_at + id as u64 * 4)?;
            let s = f32::from_le_bytes(sb);
            let o = &mut out[t * d..(t + 1) * d];
            for (v, b) in o.iter_mut().zip(&row) {
                *v = (*b as i8) as f32 * s;
            }
            super::hadamard(o);
        }
        Tensor::from_f32(&e.dev, [ids.len(), d], &out)
    }

    fn weights(&self) -> Vec<&Weight> {
        self.layers.iter().flat_map(layer_weights).collect()
    }

    /// The conditioning of a prompt: [T, 4096] F32.
    pub fn encode(&self, e: &Engine, prompt: &str) -> Result<Tensor> {
        let ids = self.tokens(prompt)?;
        self.encode_ids(e, &ids, &mut None)
    }

    /// The conditioning of token ids, with the hidden states after the listed layers when `trace` is given.
    pub fn encode_ids(&self, e: &Engine, ids: &[u32], trace: &mut Option<Vec<(usize, Vec<f32>)>>) -> Result<Tensor> {
        let dev = &e.dev;
        let t = ids.len();
        let Dims {
            d,
            ffn,
            heads,
            kv_heads,
            k_heads,
            v_heads,
        } = self.dims;
        let (conv_n, vd) = (self.dims.conv(), self.dims.vd());
        ensure!(t > 0, "empty prompt");
        // (streamed: each layer's copies dropped once it has run, so they pass through the store's window)
        let _pass = self
            .res
            .stream(&e.weights, self.weights().into_iter().cloned().collect())?;
        let stream = _pass.is_some();
        let x = self.embed(e, ids)?;
        let k = |n: &str| dev.function(&QWEN35, n);
        let (k_norm, k_rq, k_res, k_dq, k_conv, k_delta, k_gnorm, k_prep, k_attn, k_gate, k_swq) = (
            k("moss_norm")?,
            k("moss_rq")?,
            k("moss_res")?,
            k("q35_dq")?,
            k("q35_conv")?,
            k("q35_delta")?,
            k("q35_gnorm")?,
            k("q35_attn_prep")?,
            k("q35_attn")?,
            k("q35_gate")?,
            k("q35_swiglu_q")?,
        );
        allow_smem(&k_swq, (ffn * 4) as u32)?;
        let q8 = Tensor::alloc(dev, DType::I8, [t, ffn])?;
        let (xs, xs2) = (
            Tensor::alloc(dev, DType::F32, [t])?,
            Tensor::alloc(dev, DType::F32, [t])?,
        );
        let y = Tensor::alloc(dev, DType::F32, [t, d])?;
        let (ti, di, xp, yp, q8p, xsp, xs2p) = (t as u32, d as i32, x.ptr(), y.ptr(), q8.ptr(), xs.ptr(), xs2.ptr());
        let null = 0u64;
        // y = norm(x) * w; then y rotated and quantized into q8 (D cells a row)
        let norm_q = |w: &Tensor| -> Result<()> {
            let wp = w.ptr();
            launch(
                dev,
                &k_norm,
                (ti, 1, 1),
                256,
                (d * 4) as u32,
                &mut [
                    arg(&xp),
                    arg(&wp),
                    arg(&null),
                    arg(&null),
                    arg(&yp),
                    arg(&di),
                    arg(&EPS),
                ],
            )?;
            launch(
                dev,
                &k_rq,
                (ti, 1, 1),
                256,
                (d * 4) as u32,
                &mut [arg(&yp), arg(&q8p), arg(&xsp), arg(&di)],
            )
        };
        let q8d = q8.prefix([t, d])?;
        // rows a [t, d] F32 rotated and quantized, through w, added to x
        let out_res = |a: &Tensor, w: &W8| -> Result<()> {
            let ap = a.ptr();
            launch(
                dev,
                &k_rq,
                (ti, 1, 1),
                256,
                (d * 4) as u32,
                &mut [arg(&ap), arg(&q8p), arg(&xs2p), arg(&di)],
            )?;
            let c = ops::matmul(e, &q8d, &w.w, Precision::F32)?;
            let (cp, wsp) = (c.ptr(), w.ws.ptr());
            launch(
                dev,
                &k_res,
                (ti, 1, 1),
                256,
                0,
                &mut [
                    arg(&xp),
                    arg(&cp),
                    arg(&xs2p),
                    arg(&wsp),
                    arg(&null),
                    arg(&di),
                    arg(&INT8),
                ],
            )
        };
        let dq = |c: &Tensor, w: &W8| -> Result<Tensor> {
            let [n, d] = c.shape.dims2("int32 rows")?;
            let o = Tensor::alloc(dev, DType::F32, [n, d])?;
            let (cp, wsp, op, dd, nn) = (c.ptr(), w.ws.ptr(), o.ptr(), d as i32, (n * d) as i64);
            launch(
                dev,
                &k_dq,
                (blocks_for(n * d), 1, 1),
                256,
                0,
                &mut [arg(&cp), arg(&xsp), arg(&wsp), arg(&op), arg(&dd), arg(&nn)],
            )?;
            Ok(o)
        };
        for (li, l) in self.layers.iter().enumerate() {
            norm_q(&l.ln1)?;
            match &l.mix {
                Mix::Delta {
                    qkv,
                    z,
                    a,
                    b,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                    out,
                } => {
                    let mixed_raw = dq(&ops::matmul(e, &q8d, &qkv.w, Precision::F32)?, qkv)?;
                    let zz = dq(&ops::matmul(e, &q8d, &z.w, Precision::F32)?, z)?;
                    let (av, bv) = (
                        ops::matmul(e, &y, a, Precision::F32)?,
                        ops::matmul(e, &y, b, Precision::F32)?,
                    );
                    let mixed = Tensor::alloc(dev, DType::F32, [t, conv_n])?;
                    let (mp, wp, op, ci, tl) = (mixed_raw.ptr(), conv.ptr(), mixed.ptr(), conv_n as i32, t as i32);
                    launch(
                        dev,
                        &k_conv,
                        (blocks_for(t * conv_n), 1, 1),
                        256,
                        0,
                        &mut [arg(&mp), arg(&wp), arg(&op), arg(&ci), arg(&tl)],
                    )?;
                    let o = Tensor::alloc(dev, DType::F32, [t, vd])?;
                    let (ap, bp, alp, dtp, opp, khi, vhi) = (
                        av.ptr(),
                        bv.ptr(),
                        a_log.ptr(),
                        dt_bias.ptr(),
                        o.ptr(),
                        k_heads as i32,
                        v_heads as i32,
                    );
                    launch(
                        dev,
                        &k_delta,
                        (v_heads as u32, 1, 1),
                        128,
                        0,
                        &mut [
                            arg(&op),
                            arg(&ap),
                            arg(&bp),
                            arg(&alp),
                            arg(&dtp),
                            arg(&opp),
                            arg(&tl),
                            arg(&khi),
                            arg(&vhi),
                        ],
                    )?;
                    let (zp, np) = (zz.ptr(), norm.ptr());
                    launch(
                        dev,
                        &k_gnorm,
                        (ti, v_heads as u32, 1),
                        128,
                        0,
                        &mut [arg(&opp), arg(&zp), arg(&np), arg(&vhi), arg(&EPS)],
                    )?;
                    out_res(&o, out)?;
                }
                Mix::Attn {
                    q,
                    k: kw,
                    v,
                    o: ow,
                    qn,
                    kn,
                } => {
                    let cq = ops::matmul(e, &q8d, &q.w, Precision::F32)?;
                    let ck = ops::matmul(e, &q8d, &kw.w, Precision::F32)?;
                    let cv = ops::matmul(e, &q8d, &v.w, Precision::F32)?;
                    let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
                    let kh = Tensor::alloc(dev, DType::F32, [kv_heads, t, HD])?;
                    let vh = Tensor::alloc(dev, DType::F32, [kv_heads, t, HD])?;
                    let invp = self.invf.ptr();
                    let (ri, hdi, roti) = (t as i32, HD as i32, ROT as i32);
                    for (c, w8_, wn, dst, heads, stride, hstride) in [
                        (&cq, q, qn.ptr(), &qh, heads, 2 * heads * HD, 2 * HD),
                        (&ck, kw, kn.ptr(), &kh, kv_heads, kv_heads * HD, HD),
                        (&cv, v, 0u64, &vh, kv_heads, kv_heads * HD, HD),
                    ] {
                        let (cp, wsp, dp, si, hsi) = (c.ptr(), w8_.ws.ptr(), dst.ptr(), stride as i32, hstride as i32);
                        launch(
                            dev,
                            &k_prep,
                            (ti, heads as u32, 1),
                            256,
                            0,
                            &mut [
                                arg(&cp),
                                arg(&xsp),
                                arg(&wsp),
                                arg(&wn),
                                arg(&invp),
                                arg(&dp),
                                arg(&ri),
                                arg(&si),
                                arg(&hsi),
                                arg(&hdi),
                                arg(&roti),
                                arg(&EPS),
                            ],
                        )?;
                    }
                    let att = Tensor::alloc(dev, DType::F32, [t, heads * HD])?;
                    let scratch = Tensor::alloc(dev, DType::F32, [heads * t * t])?;
                    let (qp, kp, vp, ap, sp, hi, gi, scale) = (
                        qh.ptr(),
                        kh.ptr(),
                        vh.ptr(),
                        att.ptr(),
                        scratch.ptr(),
                        heads as i32,
                        (heads / kv_heads) as i32,
                        1.0 / (HD as f32).sqrt(),
                    );
                    launch(
                        dev,
                        &k_attn,
                        (ti, heads as u32, 1),
                        256,
                        0,
                        &mut [
                            arg(&qp),
                            arg(&kp),
                            arg(&vp),
                            arg(&ap),
                            arg(&sp),
                            arg(&ri),
                            arg(&hi),
                            arg(&gi),
                            arg(&scale),
                        ],
                    )?;
                    let (cqp, wsp, si, hsi, n) = (
                        cq.ptr(),
                        q.ws.ptr(),
                        (2 * heads * HD) as i32,
                        (2 * HD) as i32,
                        (t * heads * HD) as i64,
                    );
                    launch(
                        dev,
                        &k_gate,
                        (blocks_for(t * heads * HD), 1, 1),
                        256,
                        0,
                        &mut [
                            arg(&ap),
                            arg(&cqp),
                            arg(&xsp),
                            arg(&wsp),
                            arg(&hi),
                            arg(&hdi),
                            arg(&si),
                            arg(&hsi),
                            arg(&n),
                        ],
                    )?;
                    out_res(&att, ow)?;
                }
            }
            // MLP
            norm_q(&l.ln2)?;
            let g = ops::matmul(e, &q8d, &l.gate.w, Precision::F32)?;
            let u = ops::matmul(e, &q8d, &l.up.w, Precision::F32)?;
            let (gp, up, wg, wu, fi) = (g.ptr(), u.ptr(), l.gate.ws.ptr(), l.up.ws.ptr(), ffn as i32);
            launch(
                dev,
                &k_swq,
                (ti, 1, 1),
                256,
                (ffn * 4) as u32,
                &mut [
                    arg(&gp),
                    arg(&up),
                    arg(&xsp),
                    arg(&wg),
                    arg(&wu),
                    arg(&q8p),
                    arg(&xs2p),
                    arg(&fi),
                ],
            )?;
            let c = ops::matmul(e, &q8, &l.down.w, Precision::F32)?;
            let (cp, wsp) = (c.ptr(), l.down.ws.ptr());
            launch(
                dev,
                &k_res,
                (ti, 1, 1),
                256,
                0,
                &mut [
                    arg(&xp),
                    arg(&cp),
                    arg(&xs2p),
                    arg(&wsp),
                    arg(&null),
                    arg(&di),
                    arg(&INT8),
                ],
            )?;
            if stream {
                for w in layer_weights(l) {
                    e.weights.drop_gpu(w)?;
                }
            }
            if let Some(tr) = trace.as_mut() {
                tr.push((li, x.to_f32()?));
            }
        }
        let fp = self.final_norm.ptr();
        launch(
            dev,
            &k_norm,
            (ti, 1, 1),
            256,
            (d * 4) as u32,
            &mut [
                arg(&xp),
                arg(&fp),
                arg(&null),
                arg(&null),
                arg(&yp),
                arg(&di),
                arg(&EPS),
            ],
        )?;
        Ok(y)
    }

    /// Puts parked weights on the GPU until `evict`.
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res
            .make_resident(&e.weights, self.weights().into_iter().cloned())
            .map(|_| ())
    }

    /// Takes resident parked weights off the GPU.
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }
}

/// A layer's parked weights, in the order they are fetched.
fn layer_weights(l: &Layer) -> Vec<&Weight> {
    let mut v = match &l.mix {
        Mix::Delta { qkv, z, out, .. } => vec![&qkv.w, &z.w, &out.w],
        Mix::Attn { q, k, v, o, .. } => vec![&q.w, &k.w, &v.w, &o.w],
    };
    v.extend([&l.gate.w, &l.up.w, &l.down.w]);
    v
}

#[cfg(test)]
mod tests {
    use super::{Checkpoint, PRE};

    /// The 9B file's sizes, read as the loader reads them (the file from PIXELAGO_MODELS).
    #[test]
    #[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
    fn released_file_reads_as_the_9b() {
        let path = crate::testing::models().join("text_encoders/qwen3.5_9b_int8_convrot.safetensors");
        let ck = Checkpoint::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let n = (0..)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("{PRE}layers.{l}.input_layernorm.weight"))
            })
            .count();
        assert_eq!(n, 32);
        let d = super::Dims::read(&ck, n).unwrap();
        assert_eq!(
            (d.d, d.ffn, d.heads, d.kv_heads, d.k_heads, d.v_heads, d.conv()),
            (4096, 12288, 16, 4, 16, 32, 8192)
        );
    }
}
