//! LTX-2.5's text encoder: Gemma 4 12B, read at every layer. The embeddings, the hidden state after each layer but the
//! last, and the last one after the final norm (49 states of 3840), each row of each normalized to a mean square of 1,
//! go through two linears, one for the picture's stream (4096) and one for the sound's (2048); in their input a value's 49
//! states are next to each other. The diffusion model's own connectors take it from there.
//!
//! The prompt goes in as it is, after <bos> (no chat template). The model is trained with the prompt padded on the left
//! to 1024 tokens and the padding masked: no row sees it, and RoPE only knows distances, so it is not run here.
//!
//! A layer: RMSNorm, attention, RMSNorm, added; RMSNorm, a gated GELU MLP, RMSNorm, added; the sum times the layer's own
//! scalar. Five layers of six see the last 1024 tokens (16 heads of 256, RoPE base 10,000); the sixth sees them all (16
//! heads of 512, one key head, whose keys before their norm are also its values, RoPE base 1,000,000 on the first
//! quarter of each head). q and k are normalized with a weight, v without, and the scores are not scaled.
//!
//! The linears are multiplied in F32 from weights expanded to bf16, in any format the shared linear reads. The file
//! carries its tokenizer.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, dims_of, small};
use crate::models::qwen3::te::{QWEN3, Trace, embed};
use crate::ops;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residence, Residency, Weight};

pub(crate) static GEMMA4: KernelSource = KernelSource {
    name: "gemma4",
    src: include_str!("../../../kernels/gemma4.cu"),
    no_fma: false,
};

const EPS: f32 = 1e-6;
/// What a layer of the first kind sees: its own token and the 1023 before it.
const WINDOW: usize = 1024;
/// A head's width in the layers that see a window, and in those that see every token.
const HD_NEAR: usize = 256;
const HD_ALL: usize = 512;
const BOS: u32 = 2;
const VIDEO: &str = "text_embedding_projection.video_aggregate_embed";
const AUDIO: &str = "text_embedding_projection.audio_aggregate_embed";

/// A prompt's features, a row a token.
#[derive(Clone)]
pub struct Features {
    /// for the picture's stream: [tokens, 4096]
    pub video: Tensor,
    /// for the sound's: [tokens, 2048]
    pub audio: Tensor,
}

struct Layer {
    /// a head's width: HD_NEAR (a window) or HD_ALL (every token)
    hd: usize,
    heads: usize,
    kv_heads: usize,
    q: Linear,
    k: Linear,
    /// none: the keys before their norm are the values
    v: Option<Linear>,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    /// before and after the attention, before and after the MLP
    norms: [Tensor; 4],
    scalar: f32,
}

impl Layer {
    fn linears(&self) -> impl Iterator<Item = &Linear> {
        [&self.q, &self.k]
            .into_iter()
            .chain(&self.v)
            .chain([&self.o, &self.gate, &self.up, &self.down])
    }

    fn weights(&self) -> impl Iterator<Item = Weight> + '_ {
        self.linears().flat_map(Linear::weights)
    }
}

/// One of the two linears that end the encoder.
struct Projection {
    w: Linear,
    bias: Tensor,
}

pub struct TextEncoder {
    ck: Checkpoint,
    tok: tokenizers::Tokenizer,
    layers: Vec<Layer>,
    norm: Tensor,
    video: Projection,
    audio: Projection,
    d: usize,
    /// RoPE's inverse frequencies, for the layers with a window and for the others
    invf_near: Tensor,
    invf_all: Tensor,
    res: Residence,
}

impl TextEncoder {
    /// Opens the checkpoint and queues its weights (`Residency::Park`: parked in host memory, streamed by `encode`
    /// unless `make_resident` put them on the GPU).
    pub fn load(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<TextEncoder> {
        let who = "LTX-2.5's text encoder";
        let ck = Checkpoint::open(path)?;
        let tok = tokenizers::Tokenizer::from_bytes(ck.read_bytes("tokenizer_json")?)
            .map_err(|err| Error::Checkpoint(format!("{who}: its tokenizer: {err}")))?;
        let emb = ck.get("model.embed_tokens.weight")?;
        ensure!(
            emb.shape.len() == 2 && emb.shape[1] > 0,
            "{who}: embed_tokens is {:?}, not a table",
            emb.shape
        );
        let d = emb.shape[1];
        let n = (0..)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("model.layers.{l}.input_layernorm.weight"))
            })
            .count();
        ensure!(n > 0, "{who}: no layers");
        let linear = |name: &str, product: Product| Linear::load(e, &ck, name, res, &ALL, product, who);
        let vector = |name: &str, len: usize| -> Result<Tensor> {
            let t = small(e, &ck, name)?;
            ensure!(t.numel() == len, "{name}: {} values, expected {len}", t.numel());
            Ok(t)
        };
        let mut layers = Vec::with_capacity(n);
        for l in 0..n {
            let pre = format!("model.layers.{l}");
            let at = |p: &str| format!("{pre}.{p}");
            // (its kind shows in the width of its q norm)
            let hd = ck.get(&at("self_attn.q_norm.weight"))?.shape.iter().product::<usize>();
            ensure!(
                hd == HD_NEAR || hd == HD_ALL,
                "{pre}: heads of {hd}, expected {HD_NEAR} or {HD_ALL}"
            );
            let [qd, _] = dims_of(&ck, &at("self_attn.q_proj"))?;
            let [kd, _] = dims_of(&ck, &at("self_attn.k_proj"))?;
            let [ff, _] = dims_of(&ck, &at("mlp.gate_proj"))?;
            let (heads, kv_heads) = (qd / hd, kd / hd);
            ensure!(
                qd.is_multiple_of(hd) && kd.is_multiple_of(hd) && kv_heads > 0 && heads.is_multiple_of(kv_heads),
                "{pre}: {qd} wide queries and {kd} wide keys do not make heads of {hd}"
            );
            let lin = |p: &str, rows: usize, cols: usize| -> Result<Linear> {
                let w = linear(&at(p), Product::F32)?;
                w.expect(rows, cols, &at(p))?;
                Ok(w)
            };
            let q = lin("self_attn.q_proj", qd, d)?;
            let k = lin("self_attn.k_proj", kd, d)?;
            let v = if ck.tensors.contains_key(&at("self_attn.v_proj.weight")) {
                Some(lin("self_attn.v_proj", kd, d)?)
            } else {
                None
            };
            let scalar = ck.read_f32(&at("layer_scalar"))?;
            ensure!(scalar.len() == 1, "{pre}.layer_scalar: {} values", scalar.len());
            layers.push(Layer {
                hd,
                heads,
                kv_heads,
                q,
                k,
                v,
                o: lin("self_attn.o_proj", d, qd)?,
                gate: lin("mlp.gate_proj", ff, d)?,
                up: lin("mlp.up_proj", ff, d)?,
                down: lin("mlp.down_proj", d, ff)?,
                q_norm: vector(&at("self_attn.q_norm.weight"), hd)?,
                k_norm: vector(&at("self_attn.k_norm.weight"), hd)?,
                norms: [
                    vector(&at("input_layernorm.weight"), d)?,
                    vector(&at("post_attention_layernorm.weight"), d)?,
                    vector(&at("pre_feedforward_layernorm.weight"), d)?,
                    vector(&at("post_feedforward_layernorm.weight"), d)?,
                ],
                scalar: scalar[0],
            });
        }
        let projection = |name: &str| -> Result<Projection> {
            // (188,160 inputs a row: the weight is not widened, the input rounded to bf16 instead)
            let w = linear(name, Product::Bf16)?;
            let [out, _] = w.dims();
            w.expect(out, d * (n + 1), name)?;
            let bias = vector(&format!("{name}.bias"), out)?;
            Ok(Projection { w, bias })
        };
        let (video, audio) = (projection(VIDEO)?, projection(AUDIO)?);
        let (near, all) = inv_freqs();
        Ok(TextEncoder {
            norm: vector("model.norm.weight", d)?,
            video,
            audio,
            invf_near: Tensor::from_f32(&e.dev, [HD_NEAR / 2], &near)?,
            invf_all: Tensor::from_f32(&e.dev, [HD_ALL / 2], &all)?,
            ck,
            tok,
            layers,
            d,
            res: Residence::new(res),
        })
    }

    /// A prompt's token ids: <bos>, then the prompt without the space around it.
    pub fn tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(prompt.trim(), false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?;
        Ok([BOS].iter().chain(enc.get_ids()).copied().collect())
    }

    /// The features of a prompt.
    pub fn encode(&self, e: &Engine, prompt: &str) -> Result<Features> {
        self.encode_ids(e, &self.tokens(prompt)?, None)
    }

    /// The features of token ids; `trace` receives the hidden state after each layer it lists (before the final norm).
    pub fn encode_ids(&self, e: &Engine, ids: &[u32], mut trace: Trace) -> Result<Features> {
        let (t, d, dev) = (ids.len(), self.d, &e.dev);
        ensure!(t > 0, "text encoder: no tokens");
        let _pass = self.res.stream(&e.weights, self.weights())?;
        let stream = _pass.is_some();
        let done = |w: &Linear| -> Result<()> {
            if stream {
                for w in w.weights() {
                    e.weights.drop_gpu(&w)?;
                }
            }
            Ok(())
        };
        let x = embed(e, &self.ck, "model.", ids, d)?;
        scale_bias(e, &x, None, (d as f32).sqrt())?;
        let states = Tensor::alloc(dev, DType::F32, [t, d * (self.layers.len() + 1)])?;
        for (l, layer) in self.layers.iter().enumerate() {
            interleave(e, &ops::rms_norm(e, &x, None, EPS)?, &states, l)?;
            let a = self.attend(e, layer, &ops::rms_norm(e, &x, Some(&layer.norms[0]), EPS)?)?;
            residual(e, &x, &ops::rms_norm(e, &a, Some(&layer.norms[1]), EPS)?, 1.0)?;
            let h = ops::rms_norm(e, &x, Some(&layer.norms[2]), EPS)?;
            let m = {
                let (gate, up) = (layer.gate.mm(e, &h)?, layer.up.mm(e, &h)?);
                layer.down.mm(e, &gated(e, &gate, &up)?)?
            };
            residual(e, &x, &ops::rms_norm(e, &m, Some(&layer.norms[3]), EPS)?, layer.scalar)?;
            if let Some((at, got)) = trace.as_mut()
                && at.contains(&l)
            {
                // (x is written in place: a copy)
                let c = Tensor::alloc(dev, DType::F32, [t, d])?;
                ops::copy_cols(e, &x, &c, 0)?;
                got.push((l, c));
            }
            layer.linears().try_for_each(done)?;
        }
        let last = ops::rms_norm(e, &x, Some(&self.norm), EPS)?;
        interleave(e, &ops::rms_norm(e, &last, None, EPS)?, &states, self.layers.len())?;
        let project = |p: &Projection| -> Result<Tensor> {
            let y = p.w.mm(e, &states)?;
            scale_bias(e, &y, Some(&p.bias), (p.w.dims()[0] as f32 / d as f32).sqrt())?;
            done(&p.w)?;
            Ok(y)
        };
        Ok(Features {
            video: project(&self.video)?,
            audio: project(&self.audio)?,
        })
    }

    /// A layer's attention over normalized rows [t, d], its output's product included.
    fn attend(&self, e: &Engine, layer: &Layer, h: &Tensor) -> Result<Tensor> {
        let t = h.shape.dims2("text encoder rows")?[0];
        let (hd, heads, kvh) = (layer.hd, layer.heads, layer.kv_heads);
        let (invf, window) = if hd == HD_NEAR {
            (&self.invf_near, WINDOW)
        } else {
            (&self.invf_all, 0)
        };
        // a projection's rows normalized a head at a time, rotated (or not), a head after another
        let split = |x: &Tensor, n: usize, w: Option<&Tensor>, rotate: bool| -> Result<Tensor> {
            let x = ops::rms_norm(e, &x.reshape([t * n, hd])?, w, EPS)?;
            let o = Tensor::alloc(&e.dev, DType::F32, [n, t, hd])?;
            let (xp, ip, op) = (x.ptr(), invf.ptr(), o.ptr());
            let (ti, ni, hi, ri) = (t as i32, n as i32, hd as i32, rotate as i32);
            launch(
                &e.dev,
                &e.dev.function(&QWEN3, "rope_heads")?,
                (t as u32, n as u32, 1),
                (hd / 2) as u32,
                0,
                &mut [arg(&xp), arg(&ip), arg(&op), arg(&ti), arg(&ni), arg(&hi), arg(&ri)],
            )?;
            Ok(o)
        };
        let q = split(&layer.q.mm(e, h)?, heads, Some(&layer.q_norm), true)?;
        let keys = layer.k.mm(e, h)?;
        let v = match &layer.v {
            Some(v) => split(&v.mm(e, h)?, kvh, None, false)?,
            None => split(&keys, kvh, None, false)?,
        };
        let k = split(&keys, kvh, Some(&layer.k_norm), true)?;
        layer.o.mm(e, &causal(e, &q, &k, &v, window)?)
    }

    fn weights(&self) -> Vec<Weight> {
        self.layers
            .iter()
            .flat_map(Layer::weights)
            .chain(self.video.w.weights())
            .chain(self.audio.w.weights())
            .collect()
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.weights()).map(|_| ())
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// Releases the weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        self.weights().into_iter().try_for_each(|w| e.weights.free(w))
    }
}

/// RoPE's inverse frequencies for the layers with a window, and for the others: those turn only the first quarter of a
/// head's pairs, at frequencies spread as if over the whole head.
fn inv_freqs() -> (Vec<f32>, Vec<f32>) {
    let f = |theta: f64, i: usize, hd: usize| (1.0 / theta.powf((2 * i) as f64 / hd as f64)) as f32;
    let near = (0..HD_NEAR / 2).map(|i| f(1e4, i, HD_NEAR)).collect();
    let all = (0..HD_ALL / 2)
        .map(|i| if i < HD_ALL / 8 { f(1e6, i, HD_ALL) } else { 0.0 })
        .collect();
    (near, all)
}

/// Causal attention in F32 with unscaled scores, each row seeing the last `window` rows up to its own (0: all of
/// them). q [heads, n, hd], k and v [heads / g, n, hd], hd 256 or 512; [n, heads * hd] out.
fn causal(e: &Engine, q: &Tensor, k: &Tensor, v: &Tensor, window: usize) -> Result<Tensor> {
    let [heads, n, hd] = q.shape.dims3("attention q")?;
    let [kvh, _, _] = k.shape.dims3("attention k")?;
    ensure!(
        (hd == 256 || hd == 512)
            && k.shape.0 == [kvh, n, hd]
            && v.shape == k.shape
            && kvh > 0
            && heads.is_multiple_of(kvh),
        "causal attention: q {:?}, k {:?}, v {:?}",
        q.shape,
        k.shape,
        v.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [n, heads * hd])?;
    let (qp, kp, vp, op) = (q.ptr(), k.ptr(), v.ptr(), o.ptr());
    let (ni, hi, gi, di, wi) = (n as i32, heads as i32, (heads / kvh) as i32, hd as i32, window as i32);
    launch(
        &e.dev,
        &e.dev.function(&GEMMA4, "g4_attn")?,
        (n as u32, heads as u32, 1),
        256,
        0,
        &mut [
            arg(&qp),
            arg(&kp),
            arg(&vp),
            arg(&op),
            arg(&ni),
            arg(&hi),
            arg(&gi),
            arg(&di),
            arg(&wi),
        ],
    )?;
    Ok(o)
}

/// gelu(gate) * up.
fn gated(e: &Engine, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    ensure!(gate.shape == up.shape, "gate {:?}, up {:?}", gate.shape, up.shape);
    let o = Tensor::alloc(&e.dev, DType::F32, gate.shape.clone())?;
    let (gp, up, op, n) = (gate.ptr(), up.ptr(), o.ptr(), o.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&GEMMA4, "g4_gate")?,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&gp), arg(&up), arg(&op), arg(&n)],
    )?;
    Ok(o)
}

/// x = (x + y) * s, in place.
fn residual(e: &Engine, x: &Tensor, y: &Tensor, s: f32) -> Result<()> {
    ensure!(x.shape == y.shape, "residual {:?} + {:?}", x.shape, y.shape);
    let (xp, yp, n) = (x.ptr(), y.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&GEMMA4, "g4_res")?,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&yp), arg(&s), arg(&n)],
    )
}

/// State `l`'s rows [t, d] into its places in `o` [t, d * states]: a row's value c at c * states + l.
fn interleave(e: &Engine, x: &Tensor, o: &Tensor, l: usize) -> Result<()> {
    let ([t, d], [ot, od]) = (x.shape.dims2("a state")?, o.shape.dims2("the states")?);
    ensure!(
        t == ot && od.is_multiple_of(d) && l < od / d,
        "state {l} {:?} into {:?}",
        x.shape,
        o.shape
    );
    let (xp, op, di, ni, li) = (x.ptr(), o.ptr(), d as i32, (od / d) as i32, l as i32);
    launch(
        &e.dev,
        &e.dev.function(&GEMMA4, "g4_interleave")?,
        (t as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&di), arg(&ni), arg(&li)],
    )
}

/// x = x * s + b (one value a column), in place.
fn scale_bias(e: &Engine, x: &Tensor, b: Option<&Tensor>, s: f32) -> Result<()> {
    let [_, d] = x.shape.dims2("rows")?;
    ensure!(b.is_none_or(|b| b.numel() == d), "a bias for rows of {d}");
    let (xp, bp, di, n) = (x.ptr(), b.map_or(0, |b| b.ptr()), d as i32, x.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&GEMMA4, "g4_scale_bias")?,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&bp), arg(&s), arg(&di), arg(&n)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both widths of head, grouped heads, rows past a block's 64 keys and past the window, against exact attention.
    #[test]
    fn causal_attention_is_exact_and_keeps_to_its_window() {
        let Some(e) = crate::testing::engine() else { return };
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move |n: usize, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
                })
                .collect()
        };
        for (heads, kvh, n, hd, window) in [
            (1, 1, 1, 256, 0),
            (4, 2, 150, 256, 0),
            (4, 2, 150, 256, 70),
            (2, 2, 65, 256, 64),
            (4, 1, 130, 512, 0),
        ] {
            let (q, k, v) = (
                rand(heads * n * hd, 0.5),
                rand(kvh * n * hd, 0.5),
                rand(kvh * n * hd, 1.0),
            );
            let t = |h: usize, x: &[f32]| Tensor::from_f32(&e.dev, [h, n, hd], x).unwrap();
            let got = causal(&e, &t(heads, &q), &t(kvh, &k), &t(kvh, &v), window)
                .unwrap()
                .to_f32()
                .unwrap();
            let (mut err, mut norm) = (0f64, 0f64);
            for h in 0..heads {
                let kh = h / (heads / kvh);
                for r in 0..n {
                    let from = if window > 0 { (r + 1).saturating_sub(window) } else { 0 };
                    let s: Vec<f64> = (from..=r)
                        .map(|c| {
                            (0..hd)
                                .map(|d| q[(h * n + r) * hd + d] as f64 * k[(kh * n + c) * hd + d] as f64)
                                .sum()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
                    for d in 0..hd {
                        let want = (from..=r)
                            .map(|c| (s[c - from] - m).exp() * v[(kh * n + c) * hd + d] as f64)
                            .sum::<f64>()
                            / z;
                        err += (got[(r * heads + h) * hd + d] as f64 - want).powi(2);
                        norm += want.powi(2);
                    }
                }
            }
            let rel = (err / norm).sqrt();
            assert!(
                rel < 2e-6,
                "{heads} heads of {hd}, {n} rows, window {window}: rel L2 {rel:.2e}"
            );
        }
    }

    #[test]
    fn the_layers_that_see_every_token_turn_a_quarter_of_a_head() {
        let (near, all) = inv_freqs();
        assert_eq!((near.len(), all.len()), (128, 256));
        assert_eq!((near[0], all[0]), (1.0, 1.0));
        assert!(near.iter().all(|f| *f > 0.0));
        assert_eq!(all.iter().filter(|f| **f > 0.0).count(), 64);
        // pair 32 of 256 at base 1e6: 1e6^(-1/8)
        assert!((all[32] - 0.177_827_94).abs() < 1e-7);
    }
}
