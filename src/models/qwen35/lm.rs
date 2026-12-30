//! A Qwen3.5-family language model that generates text (MiniMax-H3-Image-PE, a Qwen3.8 27B; Comfy-Org's Qwen3.5 9B
//! and Qwen-Image 2.1's prompt expanders): its sizes from the checkpoint's `config` metadata (the text model's config,
//! as our own conversions carry it), or, for a file without one (Comfy-Org's), from its tensors' shapes. Every
//! fourth layer is gated full attention (head size 256, RoPE on the first quarter, the output gated per head), the
//! others Gated DeltaNet linear attention (causal conv, gated delta rule); SwiGLU MLPs; RMSNorms with (1 + w) weights.
//! Spec: transformers' qwen3_5 (the arithmetic as models::moss::te, checked against recorded values there).
//!
//! The linears are NVFP4 (the files' layout) and multiply exactly as the released model is defined: each weight
//! value e2m1 * e4m3 * the tensor's scale, activations in F32 (not quantized), sums in F32. A few rows (decoding) go
//! through a GEMV that reads the 4-bit weight once; more rows (a prompt) expand each weight to F32 for a matmul. Or
//! int8 with a scale a row (int8 convrot: the input rotated into the weight's basis first), W4A8, or bf16 (the MTP
//! fc); an int8 convrot embedding table's rows are rotated back on the host.
//!
//! A prompt may carry pictures (Qwen3.5's vision tower, models::qwen3::vision): their tokens in place of their rows'
//! embeddings (`forward_pictures`), and every row at its MRoPE positions (`State::mpos`, `State::delta`): the
//! attention layers' rotary frequencies interleaved over a row's time, height and width positions.
//!
//! A `State` carries each layer's memory between calls: the DeltaNet layers' conv window and recurrent state, the
//! attention layers' key and value cache. `forward` runs any number of tokens from the state's position.

use std::path::Path;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{allow_smem, arg, blocks_for, launch};
use crate::ops::{self, MatB, Precision};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

pub(crate) static LM: crate::device::KernelSource = crate::device::KernelSource {
    name: "qwen35_lm",
    src: concat!(
        include_str!("../../../kernels/fp8.cu"),
        "\n",
        include_str!("../../../kernels/lm.cu")
    ),
    no_fma: false,
};

const PRE: &str = "model.language_model.";
/// A diagnostic (LM_PROF set): GPU time by phase, each phase synchronized on its own (so slower overall): matrix
/// products, attention, the delta rule. `prof_take` answers the seconds and resets them.
static PROF: std::sync::Mutex<[f64; 3]> = std::sync::Mutex::new([0.0; 3]);

fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LM_PROF").is_some())
}

/// Runs `f`, adding its GPU time to phase `i` when profiling.
fn timed<T>(e: &Engine, i: usize, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !prof_on() {
        return f();
    }
    e.dev.synchronize()?;
    let t0 = std::time::Instant::now();
    let r = f()?;
    e.dev.synchronize()?;
    PROF.lock().unwrap()[i] += t0.elapsed().as_secs_f64();
    Ok(r)
}

/// The profile so far (matrix products, attention, delta rule, in seconds), reset.
pub fn prof_take() -> [f64; 3] {
    std::mem::take(&mut *PROF.lock().unwrap())
}

/// The tiled prompt attention's shared memory: Q [32][257], K [16][257], V [16][256] floats.
const ATTN_SMEM: u32 = ((32 * 257 + 16 * 257 + 16 * 256) * 4) as u32;

/// Shared memory the staged GEMV may use for its input rows.
const GEMV_SMEM: u32 = 96 * 1024;
/// lm_fp4_gemv_v's block (LMV_T threads) and the rows it covers (a warp LMV_R rows).
const GEMV_V_THREADS: u32 = 512;
const GEMV_V_ROWS: usize = 16;

/// The text model's sizes (its config).
#[derive(Clone, Debug)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub rot: usize,
    pub theta: f64,
    pub k_heads: usize,
    pub v_heads: usize,
    pub eps: f32,
    pub full: Vec<bool>,
}

impl Cfg {
    fn from(v: &serde_json::Value) -> Result<Cfg> {
        let n = |k: &str| -> Result<usize> {
            v[k].as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| Error::Checkpoint(format!("config: no {k}")))
        };
        let layers = n("num_hidden_layers")?;
        let full: Vec<bool> = match v["layer_types"].as_array() {
            Some(a) => a.iter().map(|t| t.as_str() == Some("full_attention")).collect(),
            None => {
                let every = n("full_attention_interval")?;
                (0..layers).map(|l| (l + 1) % every == 0).collect()
            }
        };
        ensure!(
            full.len() == layers,
            "config: {} layer types for {layers} layers",
            full.len()
        );
        let hd = n("head_dim")?;
        let rp = &v["rope_parameters"];
        let factor = rp["partial_rotary_factor"]
            .as_f64()
            .or(v["partial_rotary_factor"].as_f64())
            .unwrap_or(1.0);
        let theta = rp["rope_theta"]
            .as_f64()
            .or(v["rope_theta"].as_f64())
            .unwrap_or(10_000.0);
        // (the attention kernels are written for heads 256 wide, the DeltaNet's for 128)
        ensure!(
            n("linear_key_head_dim")? == 128 && n("linear_value_head_dim")? == 128 && hd == 256,
            "config: head sizes this engine does not run"
        );
        ensure!(
            v["attn_output_gate"].as_bool().unwrap_or(true),
            "config: attention without its output gate"
        );
        let cfg = Cfg {
            d: n("hidden_size")?,
            layers,
            ffn: n("intermediate_size")?,
            vocab: n("vocab_size")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            hd,
            rot: (hd as f64 * factor) as usize,
            theta,
            k_heads: n("linear_num_key_heads")?,
            v_heads: n("linear_num_value_heads")?,
            eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            full,
        };
        // the counts the kernels divide by and lay heads out with: each query head has its key/value head, each
        // DeltaNet value head its key head, and RoPE turns whole pairs inside a head
        ensure!(
            cfg.d > 0
                && cfg.layers > 0
                && cfg.ffn > 0
                && cfg.vocab > 0
                && cfg.heads > 0
                && cfg.kv_heads > 0
                && cfg.heads.is_multiple_of(cfg.kv_heads)
                && cfg.k_heads > 0
                && cfg.v_heads > 0
                && cfg.v_heads.is_multiple_of(cfg.k_heads)
                && cfg.rot >= 2
                && cfg.rot <= cfg.hd
                && cfg.rot.is_multiple_of(2),
            "config: sizes this engine does not run ({} wide, {} layers, {} and {} attention heads, {} and {} \
             DeltaNet heads, RoPE over {} of a head's {})",
            cfg.d,
            cfg.layers,
            cfg.heads,
            cfg.kv_heads,
            cfg.k_heads,
            cfg.v_heads,
            cfg.rot,
            cfg.hd
        );
        Ok(cfg)
    }

    fn conv(&self) -> usize {
        2 * self.k_heads * 128 + self.v_heads * 128
    }
}

/// A linear: NVFP4 (packed weight [n, k / 2], blocked e4m3 scales `s`, the tensor scale `g`); `i8`: int8 with a scale
/// per row (weight I8 [n, k], scales F32 [n, 1]; the int8_tensorwise format without rotation); or `w4`: W4A8
/// (the asym_w4a8_int8 format: codes [n, k / 2] even column low, e4m3 scales per group of 16 `s` [n, k / 16], the row
/// scales and the 16-value codebook; stored in the convrot basis, so its inputs are rotated first). `rot`: an int8
/// weight stored in the convrot basis (int8 convrot, rows rotated by 256-wide Hadamard blocks), its inputs
/// rotated the same way first. `bf`: a bf16 weight (no scales), multiplied with its input rounded to bf16.
struct Fp4 {
    w: Weight,
    s: Option<Weight>,
    g: f32,
    n: usize,
    k: usize,
    i8: bool,
    rot: bool,
    bf: bool,
    w4: Option<W4>,
}

impl Fp4 {
    /// Its weight and scales, as the store holds them.
    fn parts(&self) -> Vec<Weight> {
        let mut v = vec![self.w.clone()];
        v.extend(self.s.clone());
        if let Some(w4) = &self.w4 {
            v.push(w4.rows.clone());
        }
        v
    }
}

/// A W4A8 linear's row scales and codebook.
struct W4 {
    rows: Weight,
    cb: Tensor,
}

enum Mix {
    Delta {
        qkv: Fp4,
        z: Fp4,
        a: Tensor,
        b: Tensor,
        conv: Tensor,
        a_log: Tensor,
        dt_bias: Tensor,
        norm: Tensor,
        out: Fp4,
    },
    Attn {
        q: Fp4,
        k: Fp4,
        v: Fp4,
        o: Fp4,
        qn: Tensor,
        kn: Tensor,
    },
}

struct Layer {
    ln1: Tensor,
    ln2: Tensor,
    mix: Mix,
    gate: Fp4,
    up: Fp4,
    down: Fp4,
}

/// A multi-token-prediction layer (the file's `mtp.*`: MiniMax-H3-Image-PE's converted file carries Qwen3.8-27B's):
/// row i takes the main model's final-normed hidden state at i and the embedding of token i + 1, each RMS-normed,
/// concatenated (the embedding first), through `fc`, one full-attention decoder layer (its own cache) and `norm`;
/// the main model's head then gives a draft of token i + 2 (SGLang's qwen3_5_mtp).
struct Mtp {
    fc: Fp4,
    pre_emb: Tensor,
    pre_hidden: Tensor,
    layer: Layer,
    norm: Tensor,
}

/// The model.
pub struct Lm {
    pub cfg: Cfg,
    /// The file's `chat` metadata (models::qwen35::generate::Chat reads it).
    pub chat: Option<String>,
    /// The file's `chat_template` metadata: its release's template, which says how a conversation is written
    /// (models::qwen35::chat::Dialect).
    pub chat_template: Option<String>,
    layers: Vec<Layer>,
    /// the file, and where its bf16 embedding table is in it: a call's rows are read on the host (the table never goes
    /// to the GPU, where a call would use a few of its quarter-million rows)
    path: std::path::PathBuf,
    embed_at: u64,
    /// an int8 convrot table's row scales (where they are in the file); none for a bf16 table
    embed_i8: Option<u64>,
    final_norm: Tensor,
    head: Fp4,
    invf: Tensor,
    mtp: Option<Mtp>,
    res: Residence,
    /// the state after the start of the last long prompt (models::qwen35::generate keeps it: a prompt that starts the
    /// same way, as a template's does, skips that part)
    pub prefix: std::sync::Mutex<Option<Snapshot>>,
}

/// A state as it was after some tokens, kept on the host: the tokens, each attention cache's rows for them, and
/// the DeltaNet layers' conv windows and recurrent states; with an MTP layer, its cache's rows and the hidden states
/// it has not taken yet (`pending`, rows mtp_pos .. pos, F32).
pub struct Snapshot {
    pub ids: Vec<u32>,
    mem: Vec<Vec<u8>>,
    pub mtp_pos: usize,
    pub pending: Vec<f32>,
    /// The pictures among the tokens: where each starts and its content's key (a picture's tokens are all the same
    /// placeholder, so the keys tell whether a prompt has the same pictures there).
    pub pictures: Vec<(usize, u64)>,
}

enum Mem {
    Delta { win: Tensor, s: Tensor },
    Attn { k: Tensor, v: Tensor },
}

/// The weights `Lm::hold_fitting` holds, let go of when dropped.
pub struct Holding<'e> {
    e: &'e Engine,
    held: Vec<Weight>,
    /// the store's budget before the hold raised it
    budget: Option<u64>,
}

impl Holding<'_> {
    /// How many of the model's weights it holds.
    pub fn count(&self) -> usize {
        self.held.len()
    }
}

impl Drop for Holding<'_> {
    fn drop(&mut self) {
        for w in &self.held {
            if let Err(err) = self.e.weights.unhold(w) {
                crate::elog_error!("language model: letting go of a held weight: {err}");
            }
        }
        if let Some(b) = self.budget {
            self.e.weights.set_budget(b);
        }
    }
}

/// The model's memory of the tokens it has run: their count, and each layer's state. With an MTP layer, its cache
/// and how many rows it has run (`mtp_pos`). After a call with `keep`, the DeltaNet layers' state as it was after its
/// first `keep` tokens (`side`), which `rewind` puts back.
pub struct State {
    pub pos: usize,
    pub cap: usize,
    /// A prompt with pictures: its rows' RoPE positions (t, h, w; Qwen3.5's MRoPE), and the rows after it at their
    /// row + `delta` (the positions past a picture run behind the rows). None: each row at its own index.
    pub mpos: Option<Vec<[i32; 3]>>,
    pub delta: i32,
    mem: Vec<Mem>,
    mtp: Option<Mem>,
    pub mtp_pos: usize,
    side: Vec<Option<(Tensor, Tensor)>>,
    kept: Option<usize>,
}

fn plus_one(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let v: Vec<f32> = ck.read_f32(name)?.iter().map(|x| 1.0 + x).collect();
    Tensor::from_f32(&e.dev, [v.len()], &v)
}

fn f32t(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let shape = ck.get(name)?.shape.clone();
    Tensor::from_f32(&e.dev, shape, &ck.read_f32(name)?)
}

fn fp4(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Fp4> {
    let name = format!("{pre}.weight");
    let info = ck.get(&name)?;
    ensure!(
        matches!(info.dtype, FileDType::U8 | FileDType::I8 | FileDType::BF16) && info.shape.len() == 2,
        "{name}: {:?} {:?}, expected NVFP4 (U8 [n, k / 2]), int8 (I8 [n, k]) or bf16",
        info.dtype,
        info.shape
    );
    if info.dtype == FileDType::BF16 {
        return Ok(Fp4 {
            w: e.weights.add(res, ck, &name, Convert::None)?,
            s: None,
            g: 1.0,
            n: info.shape[0],
            k: info.shape[1],
            i8: false,
            rot: false,
            bf: true,
            w4: None,
        });
    }
    if info.dtype == FileDType::I8 && ck.get(&format!("{pre}.weight_s_rel")).is_ok() {
        let cb = ck.read_f32(&format!("{pre}.weight_codebook"))?;
        ensure!(cb.len() == 16, "{pre}.weight_codebook: {} values", cb.len());
        // (two values a byte; a scale for each 16 values of a row, and one for the row)
        let (n, k) = (info.shape[0], info.shape[1] * 2);
        let (rel, rows) = (
            ck.get(&format!("{pre}.weight_s_rel"))?,
            ck.get(&format!("{pre}.weight_s_channel"))?,
        );
        ensure!(
            k.is_multiple_of(16)
                && rel.bytes as usize == n * (k / 16)
                && rows.dtype == FileDType::F32
                && rows.shape.iter().product::<usize>() == n,
            "{pre}: W4A8 scales {:?} and {:?} {:?} are not those of a {n} x {k} weight",
            rel.shape,
            rows.dtype,
            rows.shape
        );
        return Ok(Fp4 {
            w: e.weights.add(res, ck, &name, Convert::None)?,
            s: Some(e.weights.add(res, ck, &format!("{pre}.weight_s_rel"), Convert::None)?),
            g: 1.0,
            n,
            k,
            i8: false,
            rot: false,
            bf: false,
            w4: Some(W4 {
                rows: e
                    .weights
                    .add(res, ck, &format!("{pre}.weight_s_channel"), Convert::None)?,
                cb: Tensor::from_f32(&e.dev, [16], &cb)?,
            }),
        });
    }
    if info.dtype == FileDType::I8 {
        // (a scale a row, read as F32)
        let sc = ck.get(&format!("{pre}.weight_scale"))?;
        ensure!(
            sc.dtype == FileDType::F32 && sc.shape.iter().product::<usize>() == info.shape[0],
            "{pre}.weight_scale: {:?} {:?}, not an F32 scale for each of the weight's {} rows",
            sc.dtype,
            sc.shape,
            info.shape[0]
        );
        // (int8 convrot: the rows in the rotated basis, in blocks of 256)
        let rot = match crate::models::linear::layer_conf(ck, pre).map_err(Error::Checkpoint)? {
            Some(c) if c["convrot"] == true => {
                let g = c["convrot_groupsize"].as_u64().unwrap_or(256);
                ensure!(
                    g == 256 && info.shape[1] % 256 == 0,
                    "{name}: int8 convrot in groups of {g} over {} inputs (groups of 256 run here)",
                    info.shape[1]
                );
                true
            }
            _ => false,
        };
        return Ok(Fp4 {
            w: e.weights.add(res, ck, &name, Convert::None)?,
            s: Some(e.weights.add(res, ck, &format!("{pre}.weight_scale"), Convert::None)?),
            g: 1.0,
            n: info.shape[0],
            k: info.shape[1],
            i8: true,
            rot,
            bf: false,
            w4: None,
        });
    }
    let (n, k) = (info.shape[0], info.shape[1] * 2);
    let g = ck.read_f32(&format!("{pre}.weight_scale_2"))?;
    ensure!(g.len() == 1, "{pre}.weight_scale_2: {} values", g.len());
    // (a block scale a byte for each 16 values, in cuBLAS's blocked layout)
    let sc = ck.get(&format!("{pre}.weight_scale"))?;
    ensure!(
        k.is_multiple_of(16) && crate::ops::fp8::nvfp4_scales(n, k).is_some_and(|need| sc.bytes as usize >= need),
        "{pre}.weight_scale: {:?} {:?}, not the block scales of a {n} x {k} weight",
        sc.dtype,
        sc.shape
    );
    Ok(Fp4 {
        w: e.weights.add(res, ck, &name, Convert::None)?,
        s: Some(e.weights.add(res, ck, &format!("{pre}.weight_scale"), Convert::None)?),
        g: g[0],
        n,
        k,
        i8: false,
        rot: false,
        bf: false,
        w4: None,
    })
}

/// A decoder layer's weights (`pre`: its names' prefix, ending in a dot).
fn load_layer(e: &Engine, ck: &Checkpoint, cfg: &Cfg, pre: &str, full: bool, res: Residency) -> Result<Layer> {
    let p = |s: &str| format!("{pre}{s}");
    let mix = if full {
        Mix::Attn {
            q: fp4(e, ck, &p("self_attn.q_proj"), res)?,
            k: fp4(e, ck, &p("self_attn.k_proj"), res)?,
            v: fp4(e, ck, &p("self_attn.v_proj"), res)?,
            o: fp4(e, ck, &p("self_attn.o_proj"), res)?,
            qn: plus_one(e, ck, &p("self_attn.q_norm.weight"))?,
            kn: plus_one(e, ck, &p("self_attn.k_norm.weight"))?,
        }
    } else {
        let conv = ck.read_f32(&p("linear_attn.conv1d.weight"))?;
        ensure!(conv.len() == cfg.conv() * 4, "conv1d has {} values", conv.len());
        Mix::Delta {
            qkv: fp4(e, ck, &p("linear_attn.in_proj_qkv"), res)?,
            z: fp4(e, ck, &p("linear_attn.in_proj_z"), res)?,
            a: f32t(e, ck, &p("linear_attn.in_proj_a.weight"))?,
            b: f32t(e, ck, &p("linear_attn.in_proj_b.weight"))?,
            conv: Tensor::from_f32(&e.dev, [conv.len()], &conv)?,
            a_log: f32t(e, ck, &p("linear_attn.A_log"))?,
            dt_bias: f32t(e, ck, &p("linear_attn.dt_bias"))?,
            norm: f32t(e, ck, &p("linear_attn.norm.weight"))?,
            out: fp4(e, ck, &p("linear_attn.out_proj"), res)?,
        }
    };
    let layer = Layer {
        ln1: plus_one(e, ck, &p("input_layernorm.weight"))?,
        ln2: plus_one(e, ck, &p("post_attention_layernorm.weight"))?,
        mix,
        gate: fp4(e, ck, &p("mlp.gate_proj"), res)?,
        up: fp4(e, ck, &p("mlp.up_proj"), res)?,
        down: fp4(e, ck, &p("mlp.down_proj"), res)?,
    };
    // every weight against the config's sizes: the kernels read each product, norm and head's small tensors by
    // those, not by the tensor's own
    let lin = |w: &Fp4, n: usize, k: usize, name: &str| -> Result<()> {
        ensure!(
            w.n == n && w.k == k,
            "{pre}{name}: a {} x {} weight where the config has {n} outputs of {k} inputs",
            w.n,
            w.k
        );
        Ok(())
    };
    let len = |t: &Tensor, n: usize, name: &str| -> Result<()> {
        ensure!(
            t.numel() == n,
            "{pre}{name}: {} values, where the config has {n}",
            t.numel()
        );
        Ok(())
    };
    let (d, vd) = (cfg.d, cfg.v_heads * 128);
    len(&layer.ln1, d, "input_layernorm")?;
    len(&layer.ln2, d, "post_attention_layernorm")?;
    lin(&layer.gate, cfg.ffn, d, "mlp.gate_proj")?;
    lin(&layer.up, cfg.ffn, d, "mlp.up_proj")?;
    lin(&layer.down, d, cfg.ffn, "mlp.down_proj")?;
    match &layer.mix {
        Mix::Attn { q, k, v, o, qn, kn } => {
            // (the query projection interleaves each head's gate)
            lin(q, 2 * cfg.heads * cfg.hd, d, "self_attn.q_proj")?;
            lin(k, cfg.kv_heads * cfg.hd, d, "self_attn.k_proj")?;
            lin(v, cfg.kv_heads * cfg.hd, d, "self_attn.v_proj")?;
            lin(o, d, cfg.heads * cfg.hd, "self_attn.o_proj")?;
            len(qn, cfg.hd, "self_attn.q_norm")?;
            len(kn, cfg.hd, "self_attn.k_norm")?;
        }
        Mix::Delta {
            qkv,
            z,
            a,
            b,
            a_log,
            dt_bias,
            norm,
            out,
            ..
        } => {
            lin(qkv, cfg.conv(), d, "linear_attn.in_proj_qkv")?;
            lin(z, vd, d, "linear_attn.in_proj_z")?;
            lin(out, d, vd, "linear_attn.out_proj")?;
            for (t, name) in [(a, "linear_attn.in_proj_a"), (b, "linear_attn.in_proj_b")] {
                ensure!(
                    t.shape.0 == [cfg.v_heads, d],
                    "{pre}{name}: {:?}, where the config has {:?}",
                    t.shape,
                    [cfg.v_heads, d]
                );
            }
            len(a_log, cfg.v_heads, "linear_attn.A_log")?;
            len(dt_bias, cfg.v_heads, "linear_attn.dt_bias")?;
            len(norm, 128, "linear_attn.norm")?;
        }
    }
    Ok(layer)
}

/// The bytes a linear's weight and scales read.
fn lin_bytes(w: &Fp4) -> u64 {
    if w.bf {
        (w.n * w.k * 2) as u64
    } else if w.w4.is_some() {
        (w.n * w.k / 2 + w.n * w.k / 16 + w.n * 4) as u64
    } else if w.i8 {
        (w.n * w.k + w.n * 4) as u64
    } else {
        (w.n * w.k / 2 + w.n * w.k / 16) as u64
    }
}

/// A layer's NVFP4 weights, in the order a call uses them.
fn layer_weights_of(l: &Layer) -> Vec<Weight> {
    let mut v = Vec::new();
    let mut f = |l: &Fp4| v.extend(l.parts());
    match &l.mix {
        Mix::Delta { qkv, z, out, .. } => {
            f(qkv);
            f(z);
            f(out);
        }
        Mix::Attn { q, k, v: vv, o, .. } => {
            f(q);
            f(k);
            f(vv);
            f(o);
        }
    }
    f(&l.gate);
    f(&l.up);
    f(&l.down);
    v
}

/// The config of a file without one in its metadata (Comfy-Org's Qwen3.5 files), from its tensors' shapes, the rest
/// as Qwen3.5 9B's config has it: heads of 256 (RoPE on a quarter, theta 10,000,000), DeltaNet heads of 128, every
/// fourth layer full attention.
fn config_of(ck: &Checkpoint) -> Result<serde_json::Value> {
    let shape = |n: &str| -> Result<Vec<usize>> { Ok(ck.get(&format!("{PRE}{n}"))?.shape.clone()) };
    let emb = shape("embed_tokens.weight")?;
    let layers = (0..)
        .take_while(|l| {
            ck.tensors
                .contains_key(&format!("{PRE}layers.{l}.input_layernorm.weight"))
        })
        .count();
    let full = (0..layers)
        .find(|l| {
            ck.tensors
                .contains_key(&format!("{PRE}layers.{l}.self_attn.q_proj.weight"))
        })
        .ok_or_else(|| Error::Checkpoint("no full-attention layer (self_attn.q_proj) in the file".into()))?;
    let delta = (0..layers)
        .find(|l| ck.tensors.contains_key(&format!("{PRE}layers.{l}.linear_attn.A_log")))
        .ok_or_else(|| Error::Checkpoint("no DeltaNet layer (linear_attn) in the file".into()))?;
    let q = shape(&format!("layers.{full}.self_attn.q_proj.weight"))?;
    let k = shape(&format!("layers.{full}.self_attn.k_proj.weight"))?;
    let qkv = shape(&format!("layers.{delta}.linear_attn.in_proj_qkv.weight"))?;
    let v_heads = shape(&format!("layers.{delta}.linear_attn.A_log"))?
        .iter()
        .product::<usize>();
    let ffn = shape("layers.0.mlp.gate_proj.weight")?;
    let layer_types: Vec<&str> = (0..layers)
        .map(|l| {
            if ck
                .tensors
                .contains_key(&format!("{PRE}layers.{l}.self_attn.q_proj.weight"))
            {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    Ok(serde_json::json!({
        "hidden_size": emb[1],
        "vocab_size": emb[0],
        "num_hidden_layers": layers,
        "intermediate_size": ffn[0],
        "head_dim": 256,
        // (the query projection interleaves each head's gate)
        "num_attention_heads": q[0] / 512,
        "num_key_value_heads": k[0] / 256,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_value_heads": v_heads,
        "linear_num_key_heads": (qkv[0].saturating_sub(v_heads * 128)) / 256,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000.0,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
    }))
}

impl Lm {
    /// Loaded to the GPU for good.
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<Lm> {
        Lm::load_as(e, path, Residency::Load)
    }

    /// Its weights loaded (`Load`) or parked in host memory (`Park`: the executor makes the model resident for a
    /// node, and evicts it for another model; while not resident each call streams them).
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Lm> {
        let path = path.as_ref().to_path_buf();
        let ck = Checkpoint::open(&path)?;
        let v: serde_json::Value = match ck.metadata.get("config") {
            Some(conf) => serde_json::from_str(conf).map_err(|err| Error::Checkpoint(format!("config: {err}")))?,
            None => config_of(&ck)?,
        };
        let cfg = Cfg::from(&v)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            layers.push(load_layer(
                e,
                &ck,
                &cfg,
                &format!("{PRE}layers.{l}."),
                cfg.full[l],
                res,
            )?);
        }
        // (an MTP layer if the file has one: the converter adds it, MiniMax's release has none)
        let mtp = if ck.get("mtp.fc.weight").is_ok() {
            Some(Mtp {
                fc: fp4(e, &ck, "mtp.fc", res)?,
                pre_emb: plus_one(e, &ck, "mtp.pre_fc_norm_embedding.weight")?,
                pre_hidden: plus_one(e, &ck, "mtp.pre_fc_norm_hidden.weight")?,
                layer: load_layer(e, &ck, &cfg, "mtp.layers.0.", true, res)?,
                norm: plus_one(e, &ck, "mtp.norm.weight")?,
            })
        } else {
            None
        };
        let emb = ck.get(&format!("{PRE}embed_tokens.weight"))?;
        ensure!(
            matches!(emb.dtype, FileDType::BF16 | FileDType::I8) && emb.shape == [cfg.vocab, cfg.d],
            "embed_tokens is {:?} {:?}, expected BF16 or int8 [{}, {}]",
            emb.dtype,
            emb.shape,
            cfg.vocab,
            cfg.d
        );
        let embed_at = emb.offset;
        // (an int8 table: int8 convrot, a scale a row, the rows rotated in blocks of 256)
        let embed_i8 = if emb.dtype == FileDType::I8 {
            let sc = ck.get(&format!("{PRE}embed_tokens.weight_scale"))?;
            let conf =
                crate::models::linear::layer_conf(&ck, &format!("{PRE}embed_tokens")).map_err(Error::Checkpoint)?;
            ensure!(
                sc.dtype == FileDType::F32
                    && sc.shape.iter().product::<usize>() == cfg.vocab
                    && conf
                        .as_ref()
                        .is_some_and(|c| c["convrot"] == true && c["convrot_groupsize"].as_u64().unwrap_or(256) == 256)
                    && cfg.d % 256 == 0,
                "embed_tokens: int8 that is not convrot in groups of 256 with a scale a row"
            );
            Some(sc.offset)
        } else {
            None
        };
        let invf: Vec<f32> = (0..cfg.rot / 2)
            .map(|j| (1.0 / cfg.theta.powf(2.0 * j as f64 / cfg.rot as f64)) as f32)
            .collect();
        let (final_norm, head) = (
            plus_one(e, &ck, &format!("{PRE}norm.weight"))?,
            fp4(e, &ck, "lm_head", res)?,
        );
        // (the logits are read a vocabulary a row; the norms `d` wide)
        ensure!(
            head.n == cfg.vocab && head.k == cfg.d && final_norm.numel() == cfg.d,
            "lm_head is {} x {} and the final norm {} wide, where the config has a vocabulary of {} and a width of {}",
            head.n,
            head.k,
            final_norm.numel(),
            cfg.vocab,
            cfg.d
        );
        if let Some(m) = &mtp {
            ensure!(
                m.fc.n == cfg.d
                    && m.norm.numel() == cfg.d
                    && m.pre_emb.numel() == cfg.d
                    && m.pre_hidden.numel() == cfg.d,
                "the MTP layer's fc ({} outputs) and norms are not {} wide",
                m.fc.n,
                cfg.d
            );
        }
        Ok(Lm {
            res: Residence::new(res),
            prefix: std::sync::Mutex::new(None),
            chat: ck.metadata.get("chat").cloned(),
            chat_template: ck.metadata.get("chat_template").cloned(),
            final_norm,
            head,
            invf: Tensor::from_f32(&e.dev, [invf.len()], &invf)?,
            mtp,
            path,
            embed_at,
            embed_i8,
            layers,
            cfg,
        })
    }

    /// Its parked weights (the GPU's copies fetched for a pass, or held while resident).
    fn weights(&self) -> Vec<Weight> {
        let mut v = self.layer_weights();
        v.extend(self.head.parts());
        v.extend(self.mtp_weights());
        v
    }

    /// The layers' weights, in the order a call uses them.
    fn layer_weights(&self) -> Vec<Weight> {
        (0..self.layers.len()).flat_map(|l| self.weights_of(l)).collect()
    }

    /// Layer `l`'s weights.
    fn weights_of(&self, l: usize) -> Vec<Weight> {
        layer_weights_of(&self.layers[l])
    }

    /// The MTP layer's weights (none without one).
    fn mtp_weights(&self) -> Vec<Weight> {
        match &self.mtp {
            Some(m) => {
                let mut v = m.fc.parts();
                v.extend(layer_weights_of(&m.layer));
                v
            }
            None => Vec::new(),
        }
    }

    /// It has a multi-token-prediction layer (generation then drafts with it).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Holds on the GPU what fits of the model while it is not resident (the head first, used by every token, then
    /// the MTP layer, then the layers in order), until the answer is dropped: a generation on a card too small for the
    /// whole model then streams only the rest each token. What fits is what is free on the GPU now less `reserve` (the
    /// generation's state and a prompt's temporaries), past the store's budget if need be: that budget keeps room for
    /// a diffusion model's or a VAE's temporaries, far larger than a language model's, so for the generation it is
    /// raised to what is free, and put back when the hold ends.
    pub fn hold_fitting<'e>(&self, e: &'e Engine, reserve: u64) -> Result<Holding<'e>> {
        let mut groups = vec![self.head.parts()];
        if self.mtp.is_some() {
            groups.push(self.mtp_weights());
        }
        groups.extend((0..self.layers.len()).map(|l| self.weights_of(l)));
        hold_groups(e, self.res.streams(), groups, reserve)
    }

    /// Puts parked weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Lets go of what `make_resident` held.
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// A diagnostic: one call's linear products alone (every layer's and the head's, `rows` rows each), `reps` times;
    /// answers the seconds a call and the weight bytes a call reads.
    pub fn time_linears(&self, e: &Engine, reps: usize, rows: usize) -> Result<(f64, u64)> {
        let mut lins: Vec<&Fp4> = Vec::new();
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { qkv, z, out, .. } => lins.extend([qkv, z, out]),
                Mix::Attn { q, k, v, o, .. } => lins.extend([q, k, v, o]),
            }
            lins.extend([&l.gate, &l.up, &l.down]);
        }
        lins.push(&self.head);
        let xs: Vec<Tensor> = lins
            .iter()
            .map(|w| Tensor::from_f32(&e.dev, [rows, w.k], &vec![0.01f32; rows * w.k]))
            .collect::<Result<_>>()?;
        let bytes: u64 = lins.iter().map(|w| lin_bytes(w)).sum();
        let _ = self.mm(e, lins[0], &xs[0])?;
        e.dev.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            for (w, x) in lins.iter().zip(&xs) {
                let _ = self.mm(e, w, x)?;
            }
        }
        e.dev.synchronize()?;
        let total = t0.elapsed().as_secs_f64() / reps as f64;
        if std::env::var_os("LM_LIN_DETAIL").is_some() {
            // (each shape's linears timed alone)
            let mut shapes: Vec<(usize, usize)> = lins.iter().map(|w| (w.n, w.k)).collect();
            shapes.sort();
            shapes.dedup();
            for (n, k) in shapes {
                let t0 = std::time::Instant::now();
                let mut count = 0;
                for _ in 0..reps {
                    for (w, x) in lins.iter().zip(&xs) {
                        if (w.n, w.k) == (n, k) {
                            let _ = self.mm(e, w, x)?;
                            count += 1;
                        }
                    }
                }
                e.dev.synchronize()?;
                let s = t0.elapsed().as_secs_f64() / reps as f64;
                let b = (n * k / 2 + n * k / 16) as f64 * (count / reps) as f64 * if lins[0].i8 { 2.0 } else { 1.0 }; // (a diagnostic: NVFP4 and W4A8 counted alike)
                eprintln!(
                    "  [{n} x {k}] x{}: {:.2} ms, {:.0} GB/s",
                    count / reps,
                    s * 1e3,
                    b / s / 1e9
                );
            }
        }
        Ok((total, bytes))
    }

    /// The state after `ids` (it ran them), kept on the host, with the hidden states its MTP layer has not taken
    /// (`pending`: rows st.mtp_pos .. st.pos, F32; empty without one).
    pub fn snapshot(&self, st: &State, ids: &[u32], pending: &[f32]) -> Result<Snapshot> {
        ensure!(
            st.pos == ids.len(),
            "a snapshot of {} tokens for a state of {}",
            ids.len(),
            st.pos
        );
        ensure!(
            pending.is_empty() || pending.len() == (st.pos - st.mtp_pos.min(st.pos)) * self.cfg.d,
            "a snapshot with {} pending values for {} rows",
            pending.len(),
            st.pos - st.mtp_pos
        );
        let c = &self.cfg;
        let mut mem = Vec::new();
        let rows = st
            .mem
            .iter()
            .map(|m| (m, st.pos))
            .chain(st.mtp.iter().map(|m| (m, st.mtp_pos)));
        for (m, n) in rows {
            match m {
                Mem::Attn { k, v } => {
                    // (each kv head's first `n` rows)
                    for t in [k, v] {
                        let all = t.to_bytes()?;
                        let (row, per) = (c.hd * 4, st.cap * c.hd * 4);
                        let mut b = Vec::with_capacity(c.kv_heads * n * row);
                        for h in 0..c.kv_heads {
                            b.extend_from_slice(&all[h * per..h * per + n * row]);
                        }
                        mem.push(b);
                    }
                }
                Mem::Delta { win, s } => {
                    mem.push(win.to_bytes()?);
                    mem.push(s.to_bytes()?);
                }
            }
        }
        Ok(Snapshot {
            ids: ids.to_vec(),
            mem,
            mtp_pos: st.mtp_pos,
            pending: pending.to_vec(),
            pictures: Vec::new(),
        })
    }

    /// A state for up to `cap` tokens, as it was at `snap`.
    pub fn restore(&self, e: &Engine, snap: &Snapshot, cap: usize) -> Result<State> {
        let c = &self.cfg;
        let pos = snap.ids.len();
        ensure!(pos <= cap, "a snapshot of {pos} tokens for a state of {cap}");
        let mut st = self.state(e, cap)?;
        let mut it = snap.mem.iter();
        let (mem, mtp) = (&mut st.mem, &mut st.mtp);
        let rows = mem
            .iter_mut()
            .map(|m| (m, pos))
            .chain(mtp.iter_mut().map(|m| (m, snap.mtp_pos)));
        for (m, n) in rows {
            match m {
                Mem::Attn { k, v } => {
                    for t in [k, v] {
                        let b = it
                            .next()
                            .ok_or_else(|| Error::Shape("snapshot: too few tensors".into()))?;
                        let (row, per) = (c.hd * 4, cap * c.hd * 4);
                        let mut all = vec![0u8; c.kv_heads * per];
                        for h in 0..c.kv_heads {
                            all[h * per..h * per + n * row].copy_from_slice(&b[h * n * row..(h + 1) * n * row]);
                        }
                        *t = Tensor::from_bytes(&e.dev, DType::F32, [c.kv_heads, cap, c.hd], &all)?;
                    }
                }
                Mem::Delta { win, s } => {
                    for t in [win, s] {
                        let b = it
                            .next()
                            .ok_or_else(|| Error::Shape("snapshot: too few tensors".into()))?;
                        *t = Tensor::from_bytes(&e.dev, DType::F32, t.shape.clone(), b)?;
                    }
                }
            }
        }
        ensure!(
            it.next().is_none(),
            "snapshot: tensors left over (a model with another MTP layer?)"
        );
        st.pos = pos;
        st.mtp_pos = if st.mtp.is_some() { snap.mtp_pos } else { 0 };
        Ok(st)
    }

    /// The GPU bytes a state for up to `cap` tokens takes (the attention caches, the MTP layer's, the DeltaNet states
    /// and their kept copies).
    pub fn state_bytes(&self, cap: usize) -> u64 {
        let c = &self.cfg;
        let full = c.full.iter().filter(|f| **f).count() + self.mtp.is_some() as usize;
        let delta = c.layers - c.full.iter().filter(|f| **f).count();
        (full * 2 * c.kv_heads * cap * c.hd * 4 + delta * 2 * (3 * c.conv() + c.v_heads * 128 * 128) * 4) as u64
    }

    /// An empty state for up to `cap` tokens.
    pub fn state(&self, e: &Engine, cap: usize) -> Result<State> {
        let c = &self.cfg;
        let attn = || -> Result<Mem> {
            Ok(Mem::Attn {
                k: Tensor::zeros(&e.dev, DType::F32, [c.kv_heads, cap, c.hd])?,
                v: Tensor::zeros(&e.dev, DType::F32, [c.kv_heads, cap, c.hd])?,
            })
        };
        let mut mem = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            mem.push(if c.full[l] {
                attn()?
            } else {
                Mem::Delta {
                    win: Tensor::zeros(&e.dev, DType::F32, [3, c.conv()])?,
                    s: Tensor::zeros(&e.dev, DType::F32, [c.v_heads * 128 * 128])?,
                }
            });
        }
        let mtp = if self.mtp.is_some() { Some(attn()?) } else { None };
        Ok(State {
            pos: 0,
            cap,
            mpos: None,
            delta: 0,
            mem,
            mtp,
            mtp_pos: 0,
            side: (0..c.layers).map(|_| None).collect(),
            kept: None,
        })
    }

    /// Puts the state back to where it was after the last call's first `keep` tokens (`forward_keep`): the
    /// attention caches by their count alone (the later rows are written over), the DeltaNet layers' conv windows
    /// and recurrent states from what that call kept.
    pub fn rewind(&self, st: &mut State) -> Result<()> {
        let pos = st
            .kept
            .take()
            .ok_or_else(|| Error::Shape("rewind: the last call kept no state".into()))?;
        for (m, side) in st.mem.iter_mut().zip(st.side.iter_mut()) {
            if let Mem::Delta { win, s } = m {
                let (w2, s2) = side
                    .as_mut()
                    .ok_or_else(|| Error::Shape("rewind: a DeltaNet layer kept nothing".into()))?;
                std::mem::swap(win, w2);
                std::mem::swap(s, s2);
            }
        }
        st.pos = pos;
        Ok(())
    }

    /// The embedding rows of `ids` (bf16 in the file, F32 on the GPU), read on the host. An int8 convrot table's
    /// rows are dequantized, rotated back and rounded to bf16 (as a bf16 run of the model reads them).
    fn embed(&self, e: &Engine, ids: &[u32]) -> Result<Tensor> {
        use crate::fileio::ReadAt;
        let d = self.cfg.d;
        let f = std::fs::File::open(&self.path)?;
        if let Some(scale_at) = self.embed_i8 {
            let mut row = vec![0u8; d];
            let mut sb = [0u8; 4];
            let mut out = vec![0f32; ids.len() * d];
            for (t, &id) in ids.iter().enumerate() {
                ensure!((id as usize) < self.cfg.vocab, "token {id} is outside the vocabulary");
                f.read_exact_at(&mut row, self.embed_at + id as u64 * d as u64)?;
                f.read_exact_at(&mut sb, scale_at + id as u64 * 4)?;
                let s = f32::from_le_bytes(sb);
                let o = &mut out[t * d..(t + 1) * d];
                for (v, b) in o.iter_mut().zip(&row) {
                    *v = (*b as i8) as f32 * s;
                }
                crate::models::moss::hadamard(o);
                for v in o.iter_mut() {
                    *v = crate::models::linear::bf16_round(*v);
                }
            }
            return Tensor::from_f32(&e.dev, [ids.len(), d], &out);
        }
        let mut row = vec![0u8; d * 2];
        let mut out = vec![0f32; ids.len() * d];
        for (t, &id) in ids.iter().enumerate() {
            ensure!((id as usize) < self.cfg.vocab, "token {id} is outside the vocabulary");
            f.read_exact_at(&mut row, self.embed_at + id as u64 * (d * 2) as u64)?;
            for (o, b) in out[t * d..(t + 1) * d].iter_mut().zip(row.chunks_exact(2)) {
                *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
            }
        }
        Tensor::from_f32(&e.dev, [ids.len(), d], &out)
    }

    /// x [rows, k] (F32) . W^T, F32 out: a GEMV for up to 4 rows, else the weight expanded to F32 and a matmul.
    fn mm(&self, e: &Engine, w: &Fp4, x: &Tensor) -> Result<Tensor> {
        timed(e, 0, || self.mm_inner(e, w, x))
    }

    fn mm_inner(&self, e: &Engine, w: &Fp4, x: &Tensor) -> Result<Tensor> {
        let [rows, k] = x.shape.dims2("linear input")?;
        ensure!(k == w.k, "linear input has {k} columns, the weight {}", w.k);
        let dev = &e.dev;
        if w.bf {
            return crate::models::linear::bf16_mm(e, x, &w.w);
        }
        let (wp, _, _) = w.w.operand(e)?;
        let (sp, _, _) =
            w.s.as_ref()
                .ok_or_else(|| Error::Shape("a quantized linear without scales".into()))?
                .operand(e)?;
        if w.i8 && w.rot {
            let xr = Tensor::alloc(dev, DType::F32, [rows, k])?;
            let (xp, xrp, ki) = (x.ptr(), xr.ptr(), k as i32);
            launch(
                dev,
                &dev.function(&LM, "lm_rot256")?,
                ((k / 256) as u32, rows as u32, 1),
                64,
                0,
                &mut [arg(&xp), arg(&xrp), arg(&ki)],
            )?;
            return self.mm_i8(e, w, &xr, wp, sp);
        }
        if w.i8 {
            return self.mm_i8(e, w, x, wp, sp);
        }
        if let Some(w4) = &w.w4 {
            return self.mm_w4(e, w, w4, x, wp, sp);
        }
        if rows <= 4 && k % 1024 == 0 {
            // (x staged in shared memory: a block of 16 warps reads it once. Rows too long to stage whole, as a
            // draft's check of the MLP's down projection, go in column windows that fit, their partial sums added.
            // With more input rows a warp takes two weight rows, the staged x serving both.)
            let kmax = (GEMV_SMEM as usize / (rows * 4)) / 1024 * 1024;
            let (name, rr) = if rows > 1 {
                ("lm_fp4_gemv_v2", 2)
            } else {
                ("lm_fp4_gemv_v", 1)
            };
            let f = dev.function(&LM, name)?;
            allow_smem(&f, GEMV_SMEM)?;
            let y = Tensor::alloc(dev, DType::F32, [rows, w.n])?;
            let part = if k > kmax {
                Some(Tensor::alloc(dev, DType::F32, [rows, w.n])?)
            } else {
                None
            };
            let mut k0 = 0;
            while k0 < k {
                let kl = kmax.min(k - k0);
                let out = if k0 == 0 { &y } else { part.as_ref().unwrap() };
                let (xp, yp, ni, ki, mi, k0i, kfi) = (
                    x.ptr(),
                    out.ptr(),
                    w.n as i32,
                    kl as i32,
                    rows as i32,
                    k0 as i32,
                    k as i32,
                );
                launch(
                    dev,
                    &f,
                    (w.n.div_ceil(GEMV_V_ROWS * rr) as u32, 1, 1),
                    GEMV_V_THREADS,
                    (rows * kl * 4) as u32,
                    &mut [
                        arg(&wp),
                        arg(&sp),
                        arg(&w.g),
                        arg(&xp),
                        arg(&yp),
                        arg(&ni),
                        arg(&ki),
                        arg(&mi),
                        arg(&k0i),
                        arg(&kfi),
                    ],
                )?;
                if k0 > 0 {
                    let (yp, tp, nn) = (y.ptr(), out.ptr(), (rows * w.n) as u64);
                    launch(
                        dev,
                        &dev.function(&LM, "lm_add")?,
                        (blocks_for(rows * w.n), 1, 1),
                        256,
                        0,
                        &mut [arg(&yp), arg(&tp), arg(&nn)],
                    )?;
                }
                k0 += kl;
            }
            return Ok(y);
        }
        if rows <= 4 && rows * k * 4 <= GEMV_SMEM as usize {
            // (k not a multiple of 1024: the 4-byte-step GEMV, x staged)
            let y = Tensor::alloc(dev, DType::F32, [rows, w.n])?;
            let (xp, yp, ni, ki, mi) = (x.ptr(), y.ptr(), w.n as i32, w.k as i32, rows as i32);
            let f = dev.function(&LM, "lm_fp4_gemv_s")?;
            allow_smem(&f, GEMV_SMEM)?;
            launch(
                dev,
                &f,
                (w.n.div_ceil(64) as u32, 1, 1),
                512,
                (rows * k * 4) as u32,
                &mut [
                    arg(&wp),
                    arg(&sp),
                    arg(&w.g),
                    arg(&xp),
                    arg(&yp),
                    arg(&ni),
                    arg(&ki),
                    arg(&mi),
                ],
            )?;
            return Ok(y);
        }
        if rows <= 4 {
            let y = Tensor::alloc(dev, DType::F32, [rows, w.n])?;
            let (xp, yp, ni, ki, mi) = (x.ptr(), y.ptr(), w.n as i32, w.k as i32, rows as i32);
            launch(
                dev,
                &dev.function(&LM, "lm_fp4_gemv")?,
                ((w.n * 32).div_ceil(256) as u32, 1, 1),
                256,
                0,
                &mut [
                    arg(&wp),
                    arg(&sp),
                    arg(&w.g),
                    arg(&xp),
                    arg(&yp),
                    arg(&ni),
                    arg(&ki),
                    arg(&mi),
                ],
            )?;
            return Ok(y);
        }
        let wf = Tensor::alloc(dev, DType::F32, [w.n, w.k])?;
        let (op, nr, nc) = (wf.ptr(), w.n as u64, w.k as u64);
        launch(
            dev,
            &dev.function(&LM, "lm_fp4_to_f32")?,
            (blocks_for(w.n * w.k), 1, 1),
            256,
            0,
            &mut [arg(&wp), arg(&sp), arg(&w.g), arg(&op), arg(&nr), arg(&nc)],
        )?;
        ops::matmul(e, x, &wf, Precision::F32)
    }

    /// Runs `ids` from the state's position (which it advances): the final-normed hidden states [T, d].
    pub fn forward(&self, e: &Engine, st: &mut State, ids: &[u32]) -> Result<Tensor> {
        self.forward_keep(e, st, ids, 0)
    }

    /// `forward`, keeping (`keep` > 0) the DeltaNet layers' state after the first `keep` tokens, for `rewind`.
    pub fn forward_keep(&self, e: &Engine, st: &mut State, ids: &[u32], keep: usize) -> Result<Tensor> {
        self.run(e, st, ids, keep, &[])
    }

    /// `forward` with pictures' rows in place of some of the ids' embeddings: each (its first row in `ids`, its
    /// tokens [rows, d] F32, rounded to bf16 as the token embeddings are).
    pub fn forward_pictures(
        &self,
        e: &Engine,
        st: &mut State,
        ids: &[u32],
        pics: &[(usize, &Tensor)],
    ) -> Result<Tensor> {
        self.run(e, st, ids, 0, pics)
    }

    /// The RoPE positions of rows `from` .. `from + n` ([n][3] I32) for a state with pictures; none for one without.
    fn rope_rows(&self, e: &Engine, st: &State, from: usize, n: usize) -> Result<Option<Tensor>> {
        if st.mpos.is_none() && st.delta == 0 {
            return Ok(None);
        }
        ensure!(
            self.cfg.rot == 64,
            "MRoPE over {} rotated cells (64 run here)",
            self.cfg.rot
        );
        let mut b = Vec::with_capacity(n * 12);
        for p in from..from + n {
            let at = match st.mpos.as_ref().and_then(|m| m.get(p)) {
                Some(&v) => v,
                None => [p as i32 + st.delta; 3],
            };
            for v in at {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(Some(Tensor::from_bytes(&e.dev, DType::I32, [n, 3], &b)?))
    }

    fn run(&self, e: &Engine, st: &mut State, ids: &[u32], keep: usize, pics: &[(usize, &Tensor)]) -> Result<Tensor> {
        let c = &self.cfg;
        let t = ids.len();
        ensure!(t > 0, "no tokens");
        ensure!(keep < t, "keeping the state after {keep} of {t} tokens");
        ensure!(
            st.pos + t <= st.cap,
            "{} tokens past the state's {}",
            st.pos + t,
            st.cap
        );
        // (not resident: the layers through the GPU for this call, each dropped after its use)
        let _pass = self.res.stream(&e.weights, self.layer_weights())?;
        let stream = _pass.is_some();
        let mut x = self.embed(e, ids)?;
        if !pics.is_empty() {
            let d = c.d;
            let mut v = x.to_f32()?;
            for (at, p) in pics {
                let [n, pd] = p.shape.dims2("image tokens")?;
                ensure!(pd == d && at + n <= t, "image tokens {:?} at row {at} of {t}", p.shape);
                for (o, w) in v[at * d..(at + n) * d].iter_mut().zip(p.to_f32()?) {
                    *o = crate::models::linear::bf16_round(w);
                }
            }
            x = Tensor::from_f32(&e.dev, [t, d], &v)?;
        }
        let mp = self.rope_rows(e, st, st.pos, t)?;
        let mpp = mp.as_ref().map_or(0, |m| m.ptr());
        // (each residual add and the norm after it in one kernel: the first layer's input norm alone)
        let mut h = ops::rms_norm(e, &x, Some(&self.layers[0].ln1), c.eps)?;
        for (l, layer) in self.layers.iter().enumerate() {
            // (into the next layer's input norm, or the final norm)
            let next = self.layers.get(l + 1).map_or(&self.final_norm, |n| &n.ln1);
            let side = if keep > 0 { Some(&mut st.side[l]) } else { None };
            h = self.block(
                e,
                layer,
                &mut st.mem[l],
                side,
                &mut x,
                &h,
                st.pos,
                st.cap,
                keep,
                next,
                mpp,
            )?;
            if stream {
                for w in self.weights_of(l) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        st.kept = (keep > 0).then_some(st.pos + keep);
        st.pos += t;
        Ok(h)
    }

    /// One decoder layer over rows `h` (its input norm applied) at positions pos .., the residual stream `x`
    /// updated: answers the next norm (`next`) of the new residual. `side` (with `keep`): where a DeltaNet layer
    /// keeps its state after the first `keep` rows.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        e: &Engine,
        layer: &Layer,
        mem: &mut Mem,
        side: Option<&mut Option<(Tensor, Tensor)>>,
        x: &mut Tensor,
        h: &Tensor,
        pos: usize,
        cap: usize,
        keep: usize,
        next: &Tensor,
        mp: u64,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let dev = &e.dev;
        let [t, _] = h.shape.dims2("block input")?;
        let k = |n: &str| dev.function(&LM, n);
        let ti = t as i32;
        let p0 = pos as i32;
        let mixed_out = match (&layer.mix, mem) {
            (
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
                },
                Mem::Delta { win, s },
            ) => {
                let cd = c.conv();
                let raw = self.mm(e, qkv, h)?;
                let zz = self.mm(e, z, h)?;
                let small = |w: &Tensor| -> Result<Tensor> {
                    // (a few rows: a kernel of its own, cuBLAS's choice for them being slow; one row as before)
                    if t == 1 || t > 4 {
                        return ops::matmul(e, h, w, Precision::F32);
                    }
                    let [n, kk] = w.shape.dims2("projection")?;
                    let y = Tensor::alloc(dev, DType::F32, [t, n])?;
                    let (xp, wp, yp, ni, ki) = (h.ptr(), w.ptr(), y.ptr(), n as i32, kk as i32);
                    launch(
                        dev,
                        &k("lm_small_mm")?,
                        (n as u32, t as u32, 1),
                        256,
                        0,
                        &mut [arg(&xp), arg(&wp), arg(&yp), arg(&ni), arg(&ki)],
                    )?;
                    Ok(y)
                };
                let (av, bv) = (small(a)?, small(b)?);
                let mixed = Tensor::alloc(dev, DType::F32, [t, cd])?;
                let (rp, wp, cp, mp, ci) = (raw.ptr(), win.ptr(), conv.ptr(), mixed.ptr(), cd as i32);
                launch(
                    dev,
                    &k("lm_conv")?,
                    (blocks_for(t * cd), 1, 1),
                    256,
                    0,
                    &mut [arg(&rp), arg(&wp), arg(&cp), arg(&mp), arg(&ci), arg(&ti)],
                )?;
                // (kept for `rewind`: the window and the state after the first `keep` rows, before the window moves)
                let mut keep_s = 0u64;
                if let Some(side) = side {
                    if side.is_none() {
                        *side = Some((
                            Tensor::alloc(dev, DType::F32, win.shape.clone())?,
                            Tensor::alloc(dev, DType::F32, s.shape.clone())?,
                        ));
                    }
                    let (w2, s2) = side.as_ref().unwrap();
                    let (w2p, ki) = (w2.ptr(), keep as i32);
                    launch(
                        dev,
                        &k("lm_conv_keep_to")?,
                        (cd.div_ceil(256) as u32, 1, 1),
                        256,
                        0,
                        &mut [arg(&rp), arg(&wp), arg(&w2p), arg(&ci), arg(&ki)],
                    )?;
                    keep_s = s2.ptr();
                }
                launch(
                    dev,
                    &k("lm_conv_keep")?,
                    (cd.div_ceil(256) as u32, 1, 1),
                    256,
                    0,
                    &mut [arg(&rp), arg(&wp), arg(&ci), arg(&ti)],
                )?;
                let o = Tensor::alloc(dev, DType::F32, [t, c.v_heads * 128])?;
                let (ap, bp, alp, dtp, op, sp, khi, vhi, kai) = (
                    av.ptr(),
                    bv.ptr(),
                    a_log.ptr(),
                    dt_bias.ptr(),
                    o.ptr(),
                    s.ptr(),
                    c.k_heads as i32,
                    c.v_heads as i32,
                    keep as i32,
                );
                timed(e, 2, || {
                    launch(
                        dev,
                        &k("lm_delta")?,
                        (c.v_heads as u32, 1, 1),
                        128,
                        0,
                        &mut [
                            arg(&mp),
                            arg(&ap),
                            arg(&bp),
                            arg(&alp),
                            arg(&dtp),
                            arg(&op),
                            arg(&sp),
                            arg(&ti),
                            arg(&khi),
                            arg(&vhi),
                            arg(&keep_s),
                            arg(&kai),
                        ],
                    )
                })?;
                let (zp, np) = (zz.ptr(), norm.ptr());
                launch(
                    dev,
                    &dev.function(&crate::models::moss::te::QWEN35, "q35_gnorm")?,
                    (t as u32, c.v_heads as u32, 1),
                    128,
                    0,
                    &mut [arg(&op), arg(&zp), arg(&np), arg(&vhi), arg(&c.eps)],
                )?;
                self.mm(e, out, &o)?
            }
            (
                Mix::Attn {
                    q,
                    k: kw,
                    v,
                    o: ow,
                    qn,
                    kn,
                },
                Mem::Attn { k: kc, v: vc },
            ) => {
                let (hd, heads, kvh) = (c.hd, c.heads, c.kv_heads);
                let cq = self.mm(e, q, h)?;
                let ck = self.mm(e, kw, h)?;
                let cv = self.mm(e, v, h)?;
                let qh = Tensor::alloc(dev, DType::F32, [heads, t, hd])?;
                let invp = self.invf.ptr();
                let (hdi, roti, capi) = (hd as i32, c.rot as i32, cap as i32);
                let prep = k("lm_attn_prep")?;
                for (src, wn, dst, nh, stride, hstride, qbuf) in [
                    (&cq, qn.ptr(), &qh, heads, 2 * heads * hd, 2 * hd, 1i32),
                    (&ck, kn.ptr(), &*kc, kvh, kvh * hd, hd, 0),
                    (&cv, 0u64, &*vc, kvh, kvh * hd, hd, 0),
                ] {
                    let (sp, dp, si, hsi) = (src.ptr(), dst.ptr(), stride as i32, hstride as i32);
                    launch(
                        dev,
                        &prep,
                        (t as u32, nh as u32, 1),
                        256,
                        0,
                        &mut [
                            arg(&sp),
                            arg(&wn),
                            arg(&invp),
                            arg(&dp),
                            arg(&ti),
                            arg(&si),
                            arg(&hsi),
                            arg(&hdi),
                            arg(&roti),
                            arg(&c.eps),
                            arg(&p0),
                            arg(&capi),
                            arg(&qbuf),
                            arg(&mp),
                        ],
                    )?;
                }
                let att = Tensor::alloc(dev, DType::F32, [t, heads * hd])?;
                if t <= 4 && hd == 256 {
                    // a few rows (decoding, or a draft's check): each over its chunks of the cache, then combined
                    let (qp, kp, vp, hi, gi, scale, qri) = (
                        qh.ptr(),
                        kc.ptr(),
                        vc.ptr(),
                        heads as i32,
                        (heads / kvh) as i32,
                        1.0f32 / (hd as f32).sqrt(),
                        t as i32,
                    );
                    for r in 0..t {
                        let (len, chunks) = (pos + r + 1, (pos + r + 1).div_ceil(64));
                        let part = Tensor::alloc(dev, DType::F32, [heads * chunks * 258])?;
                        let (pp, atp, li, ci, ri) = (
                            part.ptr(),
                            att.ptr() + (r * heads * hd * 4) as u64,
                            len as i32,
                            chunks as i32,
                            r as i32,
                        );
                        timed(e, 1, || {
                            launch(
                                dev,
                                &k("lm_attn_dec")?,
                                (heads as u32, chunks as u32, 1),
                                256,
                                0,
                                &mut [
                                    arg(&qp),
                                    arg(&kp),
                                    arg(&vp),
                                    arg(&pp),
                                    arg(&hi),
                                    arg(&gi),
                                    arg(&scale),
                                    arg(&li),
                                    arg(&capi),
                                    arg(&qri),
                                    arg(&ri),
                                ],
                            )
                        })?;
                        launch(
                            dev,
                            &k("lm_attn_comb")?,
                            (heads as u32, 1, 1),
                            256,
                            0,
                            &mut [arg(&pp), arg(&atp), arg(&ci)],
                        )?;
                    }
                    let (atp, cqp, hdi2, hsi, si, nn) = (
                        att.ptr(),
                        cq.ptr(),
                        hd as i32,
                        (2 * hd) as i32,
                        (2 * heads * hd) as i32,
                        (t * heads * hd) as u64,
                    );
                    launch(
                        dev,
                        &k("lm_gate")?,
                        (blocks_for(t * heads * hd), 1, 1),
                        256,
                        0,
                        &mut [
                            arg(&atp),
                            arg(&cqp),
                            arg(&hi),
                            arg(&hdi2),
                            arg(&si),
                            arg(&hsi),
                            arg(&nn),
                        ],
                    )?;
                    self.mm(e, ow, &att)?
                } else {
                    let (qp, kp, vp, atp, hi, gi, scale) = (
                        qh.ptr(),
                        kc.ptr(),
                        vc.ptr(),
                        att.ptr(),
                        heads as i32,
                        (heads / kvh) as i32,
                        1.0f32 / (hd as f32).sqrt(),
                    );
                    if hd == 256 {
                        // (tiled: 32 query rows a block, the keys through shared memory 16 at a time)
                        let f = k("lm_attn_tile")?;
                        allow_smem(&f, ATTN_SMEM)?;
                        timed(e, 1, || {
                            launch(
                                dev,
                                &f,
                                (t.div_ceil(32) as u32, heads as u32, 1),
                                256,
                                ATTN_SMEM,
                                &mut [
                                    arg(&qp),
                                    arg(&kp),
                                    arg(&vp),
                                    arg(&atp),
                                    arg(&ti),
                                    arg(&hi),
                                    arg(&gi),
                                    arg(&scale),
                                    arg(&p0),
                                    arg(&capi),
                                ],
                            )
                        })?;
                    } else {
                        let scratch = Tensor::alloc(dev, DType::F32, [heads * t * (pos + t)])?;
                        let scp = scratch.ptr();
                        timed(e, 1, || {
                            launch(
                                dev,
                                &k("lm_attn")?,
                                (t as u32, heads as u32, 1),
                                256,
                                0,
                                &mut [
                                    arg(&qp),
                                    arg(&kp),
                                    arg(&vp),
                                    arg(&atp),
                                    arg(&scp),
                                    arg(&ti),
                                    arg(&hi),
                                    arg(&gi),
                                    arg(&scale),
                                    arg(&p0),
                                    arg(&capi),
                                ],
                            )
                        })?;
                    }
                    let (cqp, hsi, si, nn) = (
                        cq.ptr(),
                        (2 * hd) as i32,
                        (2 * heads * hd) as i32,
                        (t * heads * hd) as u64,
                    );
                    launch(
                        dev,
                        &k("lm_gate")?,
                        (blocks_for(t * heads * hd), 1, 1),
                        256,
                        0,
                        &mut [arg(&atp), arg(&cqp), arg(&hi), arg(&hdi), arg(&si), arg(&hsi), arg(&nn)],
                    )?;
                    self.mm(e, ow, &att)?
                }
            }
            _ => unreachable!("a layer's memory matches its kind"),
        };
        let h = self.add_norm(e, x, &mixed_out, &layer.ln2)?;
        let g = self.mm(e, &layer.gate, &h)?;
        let u = self.mm(e, &layer.up, &h)?;
        let act = Tensor::alloc(dev, DType::F32, g.shape.clone())?;
        let (gp, upp, ap, nn) = (g.ptr(), u.ptr(), act.ptr(), g.numel() as u64);
        launch(
            dev,
            &k("lm_silu_mul")?,
            (blocks_for(g.numel()), 1, 1),
            256,
            0,
            &mut [arg(&gp), arg(&upp), arg(&ap), arg(&nn)],
        )?;
        let down = self.mm(e, &layer.down, &act)?;
        self.add_norm(e, x, &down, next)
    }

    /// The MTP layer over `h` (the main model's final-normed hidden states, rows st.mtp_pos ..) and `next` (the token
    /// after each row): its final-normed hidden states, whose logits (`logits`) draft the token after `next`.
    pub fn mtp(&self, e: &Engine, st: &mut State, h: &Tensor, next: &[u32]) -> Result<Tensor> {
        let m = self
            .mtp
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("the model has no MTP layer".into()))?;
        let c = &self.cfg;
        let dev = &e.dev;
        let [r, d] = h.shape.dims2("MTP input")?;
        ensure!(
            r == next.len() && r > 0,
            "MTP: {r} hidden rows for {} tokens",
            next.len()
        );
        let (pos, cap) = (st.mtp_pos, st.cap);
        ensure!(pos + r <= cap, "MTP: {} rows past the state's {cap}", pos + r);
        let mp = self.rope_rows(e, st, pos, r)?;
        let mpp = mp.as_ref().map_or(0, |m| m.ptr());
        let _pass = self.res.stream(&e.weights, self.mtp_weights())?;
        let stream = _pass.is_some();
        let emb = ops::rms_norm(e, &self.embed(e, next)?, Some(&m.pre_emb), c.eps)?;
        let hid = ops::rms_norm(e, h, Some(&m.pre_hidden), c.eps)?;
        let cat = Tensor::alloc(dev, DType::F32, [r, 2 * d])?;
        let (ep, hp, cp, di, nn) = (emb.ptr(), hid.ptr(), cat.ptr(), d as i32, (r * 2 * d) as u64);
        launch(
            dev,
            &dev.function(&LM, "lm_cat2")?,
            (blocks_for(r * 2 * d), 1, 1),
            256,
            0,
            &mut [arg(&ep), arg(&hp), arg(&cp), arg(&di), arg(&nn)],
        )?;
        let mut x = self.mm(e, &m.fc, &cat)?;
        let hh = ops::rms_norm(e, &x, Some(&m.layer.ln1), c.eps)?;
        let mem = st
            .mtp
            .as_mut()
            .ok_or_else(|| Error::Shape("a state without the MTP cache".into()))?;
        let out = self.block(e, &m.layer, mem, None, &mut x, &hh, pos, cap, 0, &m.norm, mpp)?;
        st.mtp_pos += r;
        if stream {
            for w in self.mtp_weights() {
                e.weights.drop_gpu(&w)?;
            }
        }
        Ok(out)
    }

    /// x [rows, k] . W^T for a W4A8 linear: x rotated into the weight's basis, then a GEMV for up to 4 rows (x staged
    /// in shared memory, in column windows that fit), else the weight expanded to F32 and a matmul.
    fn mm_w4(
        &self,
        e: &Engine,
        w: &Fp4,
        w4: &W4,
        x: &Tensor,
        wp: cudarc::driver::sys::CUdeviceptr,
        sp: cudarc::driver::sys::CUdeviceptr,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [rows, k] = x.shape.dims2("linear input")?;
        ensure!(
            k % 1024 == 0,
            "a W4A8 linear of {k} columns (a multiple of 1024 runs here)"
        );
        let (rp, _, _) = w4.rows.operand(e)?;
        let cbp = w4.cb.ptr();
        let xr = Tensor::alloc(dev, DType::F32, [rows, k])?;
        let (xp, xrp, ki) = (x.ptr(), xr.ptr(), k as i32);
        launch(
            dev,
            &dev.function(&LM, "lm_rot256")?,
            ((k / 256) as u32, rows as u32, 1),
            64,
            0,
            &mut [arg(&xp), arg(&xrp), arg(&ki)],
        )?;
        if rows <= 4 {
            let kmax = (GEMV_SMEM as usize / (rows * 4)) / 1024 * 1024;
            let f = dev.function(&LM, "lm_w4_gemv")?;
            allow_smem(&f, GEMV_SMEM)?;
            let y = Tensor::alloc(dev, DType::F32, [rows, w.n])?;
            let part = if k > kmax {
                Some(Tensor::alloc(dev, DType::F32, [rows, w.n])?)
            } else {
                None
            };
            let mut k0 = 0;
            while k0 < k {
                let kl = kmax.min(k - k0);
                let out = if k0 == 0 { &y } else { part.as_ref().unwrap() };
                let (yp, ni, kli, mi, k0i, kfi) = (out.ptr(), w.n as i32, kl as i32, rows as i32, k0 as i32, k as i32);
                launch(
                    dev,
                    &f,
                    (w.n.div_ceil(16) as u32, 1, 1),
                    512,
                    (rows * kl * 4) as u32,
                    &mut [
                        arg(&wp),
                        arg(&sp),
                        arg(&rp),
                        arg(&cbp),
                        arg(&xrp),
                        arg(&yp),
                        arg(&ni),
                        arg(&kli),
                        arg(&mi),
                        arg(&k0i),
                        arg(&kfi),
                    ],
                )?;
                if k0 > 0 {
                    let (yp, tp, nn) = (y.ptr(), out.ptr(), (rows * w.n) as u64);
                    launch(
                        dev,
                        &dev.function(&LM, "lm_add")?,
                        (blocks_for(rows * w.n), 1, 1),
                        256,
                        0,
                        &mut [arg(&yp), arg(&tp), arg(&nn)],
                    )?;
                }
                k0 += kl;
            }
            return Ok(y);
        }
        let wf = Tensor::alloc(dev, DType::F32, [w.n, w.k])?;
        let (op, kk, total) = (wf.ptr(), w.k as u64, (w.n * w.k) as u64);
        launch(
            dev,
            &dev.function(&LM, "lm_w4_to_f32")?,
            (blocks_for(w.n * w.k), 1, 1),
            256,
            0,
            &mut [arg(&wp), arg(&sp), arg(&rp), arg(&cbp), arg(&op), arg(&kk), arg(&total)],
        )?;
        ops::matmul(e, &xr, &wf, Precision::F32)
    }

    /// x [rows, k] . W^T for an int8 linear (`int8_rows`).
    fn mm_i8(
        &self,
        e: &Engine,
        w: &Fp4,
        x: &Tensor,
        wp: cudarc::driver::sys::CUdeviceptr,
        sp: cudarc::driver::sys::CUdeviceptr,
    ) -> Result<Tensor> {
        int8_rows(e, x, wp, sp, w.n, w.k)
    }

    /// x += y in place, and answers rmsnorm(x) * w.
    fn add_norm(&self, e: &Engine, x: &mut Tensor, y: &Tensor, w: &Tensor) -> Result<Tensor> {
        let [rows, d] = x.shape.dims2("residual")?;
        let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
        let (xp, yp, wp, op, di) = (x.ptr(), y.ptr(), w.ptr(), o.ptr(), d as i32);
        launch(
            &e.dev,
            &e.dev.function(&LM, "lm_add_norm")?,
            (rows as u32, 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&yp), arg(&wp), arg(&op), arg(&di), arg(&self.cfg.eps)],
        )?;
        Ok(o)
    }

    /// The logits [rows, vocab] of hidden states (`forward`'s rows), 4 rows a GEMV.
    pub fn logits(&self, e: &Engine, h: &Tensor) -> Result<Vec<Vec<f32>>> {
        let [rows, d] = h.shape.dims2("hidden states")?;
        let _pass = self.res.stream(&e.weights, self.head.parts())?;
        let stream = _pass.is_some();
        let hv = h.to_f32()?;
        let mut out = Vec::with_capacity(rows);
        for r in (0..rows).step_by(4) {
            let n = (rows - r).min(4);
            let x = Tensor::from_f32(&e.dev, [n, d], &hv[r * d..(r + n) * d])?;
            let y = self.mm(e, &self.head, &x)?.to_f32()?;
            for i in 0..n {
                out.push(y[i * self.cfg.vocab..(i + 1) * self.cfg.vocab].to_vec());
            }
        }
        if stream {
            for w in self.head.parts() {
                e.weights.drop_gpu(&w)?;
            }
        }
        Ok(out)
    }
}

/// x [rows, k] . W^T for an int8 weight with a scale a row (weight `wp` I8 [n, wk], scales `sp` F32 [n]): a GEMV for up to 4 rows (x staged in shared memory, in column windows that
/// fit), else the weight expanded to F32 and a matmul.
pub(crate) fn int8_rows(
    e: &Engine,
    x: &Tensor,
    wp: cudarc::driver::sys::CUdeviceptr,
    sp: cudarc::driver::sys::CUdeviceptr,
    n: usize,
    wk: usize,
) -> Result<Tensor> {
    let dev = &e.dev;
    let [rows, k] = x.shape.dims2("linear input")?;
    if rows <= 4 && k % 512 == 0 {
        let kmax = (GEMV_SMEM as usize / (rows * 4)) / 512 * 512;
        let f = dev.function(&LM, "lm_i8_gemv")?;
        allow_smem(&f, GEMV_SMEM)?;
        let y = Tensor::alloc(dev, DType::F32, [rows, n])?;
        let part = if k > kmax {
            Some(Tensor::alloc(dev, DType::F32, [rows, n])?)
        } else {
            None
        };
        let mut k0 = 0;
        while k0 < k {
            let kl = kmax.min(k - k0);
            let out = if k0 == 0 { &y } else { part.as_ref().unwrap() };
            let (xp, yp, ni, ki, mi, k0i, kfi) = (
                x.ptr(),
                out.ptr(),
                n as i32,
                kl as i32,
                rows as i32,
                k0 as i32,
                k as i32,
            );
            launch(
                dev,
                &f,
                (n.div_ceil(16) as u32, 1, 1),
                512,
                (rows * kl * 4) as u32,
                &mut [
                    arg(&wp),
                    arg(&sp),
                    arg(&xp),
                    arg(&yp),
                    arg(&ni),
                    arg(&ki),
                    arg(&mi),
                    arg(&k0i),
                    arg(&kfi),
                ],
            )?;
            if k0 > 0 {
                let (yp, tp, nn) = (y.ptr(), out.ptr(), (rows * n) as u64);
                launch(
                    dev,
                    &dev.function(&LM, "lm_add")?,
                    (blocks_for(rows * n), 1, 1),
                    256,
                    0,
                    &mut [arg(&yp), arg(&tp), arg(&nn)],
                )?;
            }
            k0 += kl;
        }
        return Ok(y);
    }
    let wf = Tensor::alloc(dev, DType::F32, [n, wk])?;
    let (op, kk, total) = (wf.ptr(), wk as u64, (n * wk) as u64);
    launch(
        dev,
        &dev.function(&LM, "lm_i8_to_f32")?,
        (blocks_for(n * wk), 1, 1),
        256,
        0,
        &mut [arg(&wp), arg(&sp), arg(&op), arg(&kk), arg(&total)],
    )?;
    ops::matmul(e, x, &wf, Precision::F32)
}

/// x [rows, k] rotated by Hadamard blocks of 256 into an int8 convrot weight's basis (k a multiple of 256).
pub(crate) fn rot256(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let dev = &e.dev;
    let [rows, k] = x.shape.dims2("rotated input")?;
    ensure!(
        k.is_multiple_of(256),
        "a rotation over {k} columns, not whole blocks of 256"
    );
    let xr = Tensor::alloc(dev, DType::F32, [rows, k])?;
    let (xp, xrp, ki) = (x.ptr(), xr.ptr(), k as i32);
    launch(
        dev,
        &dev.function(&LM, "lm_rot256")?,
        ((k / 256) as u32, rows as u32, 1),
        64,
        0,
        &mut [arg(&xp), arg(&xrp), arg(&ki)],
    )?;
    Ok(xr)
}

/// Holds on the GPU what fits of a streamed model's weights, group by group in order until one does not fit (the rest
/// then streams each pass), until the answer is dropped: what fits is what is free on the GPU now less `reserve` and
/// the window the rest streams through, whatever the store's budget is (set to that for the hold, put back when it ends;
/// `Lm::hold_fitting` says why).
/// Nothing held when `streams` is false (the weights are on the GPU).
pub(crate) fn hold_groups<'e>(
    e: &'e Engine,
    streams: bool,
    groups: Vec<Vec<Weight>>,
    reserve: u64,
) -> Result<Holding<'e>> {
    let mut h = Holding {
        e,
        held: Vec::new(),
        budget: None,
    };
    if !streams {
        return Ok(h);
    }
    // (what the pool keeps unused is free too, once it is given back)
    crate::device::trim_pool(&e.dev.ctx);
    let free = e.dev.free_memory()?.saturating_sub(reserve + e.weights.window());
    let b = e.weights.budget();
    e.weights.set_budget((b + free).saturating_sub(e.weights.spare()));
    h.budget = Some(b);
    let mut room = e.weights.spare();
    let bytes = |w: &Weight| (w.shape.numel() * w.dt.size()) as u64;
    for g in groups {
        let need: u64 = g.iter().map(bytes).sum();
        if need > room {
            break;
        }
        for w in g {
            e.weights.hold(&w)?;
            h.held.push(w);
        }
        room -= need;
    }
    Ok(h)
}
