//! The FLUX.2 DiT, as FLUX.2 Klein uses it (FLUX.2's settings): the latent's pixels as tokens (patch size 1, 128
//! channels) and the text states (txt_in) go through double-stream blocks (each stream its own modulated LayerNorm, qkv
//! with q/k RMSNorm, attention over both streams together [text, image], projection and SwiGLU MLP) and single-stream
//! blocks (one linear to qkv and the MLP, one back from both), then the final modulated norm and linear to the
//! predicted velocity. One modulation (from the timestep, `time_in`) serves every block: shift, scale, gate for each
//! half of a double block, one set for the single blocks. RoPE: 4 axes of 32 (theta 2000) on adjacent pairs; image
//! token (row, col) at [0, row, col, 0], text token i at [0, 0, 0, i]. No biases. Sizes come from the file (Klein 9B:
//! 4096 wide, 32 heads of 128, 8 double and 24 single blocks).
//!
//! Weights: the blocks' linears are fp8 (e4m3, a scale) with a fixed input scale (torch's `_scaled_mm` path: the
//! input divided by it, rounded to e4m3, the product scaled back), or bf16 (the base model's first block's attention);
//! the rest is bf16, multiplied in bf16 with F32 accumulation. Activations are F32. The blocks' weights may be parked
//! and streamed a block at a time, as MOSS-Image's DiT does.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, check, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, small};
use crate::models::lora::Mat;
use crate::ops::{self, AttnMode, AttnOpts, OutLayout, Precision};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

pub(crate) static FLUX2: KernelSource = KernelSource {
    name: "flux2",
    src: include_str!("../../../kernels/flux2.cu"),
    no_fma: false,
};

const HD: usize = 128;
const CH: usize = 128;
const EPS: f32 = 1e-6;
/// q/k RMSNorm's eps: torch's finfo(bfloat16).eps (RMSNorm with none given, on bf16 activations)
const QK_EPS: f32 = 0.0078125;
const THETA: f64 = 2000.0;
const AXES: usize = 4;
const AXIS_DIM: usize = 32;

/// A linear layer's weight in any format the shared linear reads (models::linear), multiplied natively.
type Lin = Linear;

/// The linear `pre`.
fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Lin> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, "FLUX.2")
}

/// One stream of a double block: its attention's qkv, q/k norms and projection, and its MLP.
#[derive(Clone)]
struct Stream {
    qkv: Lin,
    qn: Tensor,
    kn: Tensor,
    proj: Lin,
    up: Lin,
    down: Lin,
}

#[derive(Clone)]
struct Single {
    linear1: Lin,
    linear2: Lin,
    qn: Tensor,
    kn: Tensor,
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    heads: usize,
    mlp: usize,
    double: Vec<(Stream, Stream)>,
    single: Vec<Single>,
    img_in: Mat,
    txt_in: Mat,
    time_in: (Mat, Mat),
    mod_img: Mat,
    mod_txt: Mat,
    mod_single: Mat,
    final_mod: Mat,
    final_linear: Mat,
    /// parked or loaded; streamed or resident (a clone is not resident)
    res: Residence,
    /// LoRA-merged weights this model uses (parked in the weight store)
    owned: crate::models::lora::Owned,
    /// the attention it runs (the Attention node's choice); None: FP16
    attn: Option<AttnMode>,
}

/// x (F32 [n, k]) . W^T for a bf16 weight, F32 out.
fn bf16_mm(e: &Engine, x: &Tensor, w: &impl ops::MatB) -> Result<Tensor> {
    ops::matmul(e, &ops::cast(e, x, DType::BF16)?, w, Precision::F32)
}

/// The row ranges `parts` ((start, count) each) of a [n, d] F32 tensor, one after another in a tensor of their own.
fn gather(e: &Engine, x: &Tensor, parts: &[(usize, usize)]) -> Result<Tensor> {
    let [_, d] = x.shape.dims2("gather")?;
    let total: usize = parts.iter().map(|p| p.1).sum();
    let o = Tensor::alloc(&e.dev, DType::F32, [total, d])?;
    let mut at = 0;
    for &(start, count) in parts {
        check(
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    o.ptr() + (at * d * 4) as u64,
                    x.ptr() + (start * d * 4) as u64,
                    count * d * 4,
                    e.dev.cu_stream(),
                )
            },
            "gather",
        )?;
        at += count;
    }
    Ok(o)
}

/// Rows from several tensors ((tensor, start, count) each), one after another in a tensor of their own.
fn interleave(e: &Engine, parts: &[(&Tensor, usize, usize)]) -> Result<Tensor> {
    let d = parts[0].0.shape.dims2("interleave")?[1];
    let total: usize = parts.iter().map(|p| p.2).sum();
    let o = Tensor::alloc(&e.dev, DType::F32, [total, d])?;
    let mut at = 0;
    for &(x, start, count) in parts {
        check(
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    o.ptr() + (at * d * 4) as u64,
                    x.ptr() + (start * d * 4) as u64,
                    count * d * 4,
                    e.dev.cu_stream(),
                )
            },
            "interleave",
        )?;
        at += count;
    }
    Ok(o)
}

/// a's rows then b's ([na + nb, d]).
fn cat_rows(e: &Engine, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let ([na, d], [nb, _]) = (a.shape.dims2("cat_rows")?, b.shape.dims2("cat_rows")?);
    let o = Tensor::alloc(&e.dev, DType::F32, [na + nb, d])?;
    let s = e.dev.cu_stream();
    check(
        unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(o.ptr(), a.ptr(), na * d * 4, s) },
        "cat_rows",
    )?;
    check(
        unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(o.ptr() + (na * d * 4) as u64, b.ptr(), nb * d * 4, s) },
        "cat_rows",
    )?;
    Ok(o)
}

/// A reference image's place in time: reference i (from 1) is at 10 i (FLUX.2's "index" method, an index scale of 10).
const REF_INDEX: f64 = 10.0;

/// The RoPE table for `rows` token positions ([0, row, col, 0] for the image's h x w tokens after `txt` text tokens at
/// [0, 0, 0, i], then each reference's rh x rw tokens at [10 i, row, col, 0]): per token 64 (cos, sin) pairs, axis by
/// axis, each axis's 16 frequencies theta^(-2k / 32); computed in f64 and rounded to f32.
pub fn rope_table(txt: usize, h: usize, w: usize, refs: &[(usize, usize)]) -> Vec<f32> {
    let mut t = Vec::with_capacity((txt + h * w + refs.iter().map(|r| r.0 * r.1).sum::<usize>()) * 128);
    let mut push = |pos: [f64; AXES]| {
        for p in pos {
            for k in 0..AXIS_DIM / 2 {
                let omega = 1.0 / THETA.powf((2 * k) as f64 / AXIS_DIM as f64);
                let a = p * omega;
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    };
    for i in 0..txt {
        push([0.0, 0.0, 0.0, i as f64]);
    }
    for r in 0..h {
        for c in 0..w {
            push([0.0, r as f64, c as f64, 0.0]);
        }
    }
    for (i, &(rh, rw)) in refs.iter().enumerate() {
        for r in 0..rh {
            for c in 0..rw {
                push([REF_INDEX * (i + 1) as f64, r as f64, c as f64, 0.0]);
            }
        }
    }
    t
}

/// One conditioning of a DiT pass: the text states, and the reference images' latents ([128, rh, rw] F32 each, for
/// an edit; none for text to image).
#[derive(Clone, Copy)]
pub struct Cond<'a> {
    pub ctx: &'a Tensor,
    pub refs: &'a [Tensor],
}

impl Dit {
    /// Opens the checkpoint: the blocks' weights with residency `res` (`Park`: streamed a block at a time unless made
    /// resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let img_in = ck.get("img_in.weight")?.shape.clone();
        let d = img_in[0];
        ensure!(img_in[1] == CH, "img_in takes {} channels, expected {CH}", img_in[1]);
        ensure!(d > 0 && d % HD == 0, "FLUX.2: width {d} is not whole heads of {HD}");
        let heads = d / HD;
        let mlp = crate::models::linear::dims_of(&ck, "double_blocks.0.img_mlp.2")?[1];
        // every weight's sizes against the model's (its width `d` and its MLP's `mlp`): the kernels read a product, a
        // norm and a modulation by those, not by the tensor's own
        let norm = |name: String| -> Result<Tensor> {
            let t = small(e, &ck, &name)?;
            ensure!(
                t.numel() == HD,
                "FLUX.2: {name} has {} values, expected {HD}",
                t.numel()
            );
            Ok(t)
        };
        let rows = |name: &str, n: usize| -> Result<()> {
            let shape = &ck.get(name)?.shape;
            ensure!(
                shape.len() == 2 && shape[0] == n,
                "FLUX.2: {name} is {shape:?}, where the model has {n} outputs"
            );
            Ok(())
        };
        let count = |pre: &str| {
            (0..)
                .take_while(|i| {
                    ck.tensors.contains_key(&format!("{pre}.{i}.norm.query_norm.scale"))
                        || ck
                            .tensors
                            .contains_key(&format!("{pre}.{i}.img_attn.norm.query_norm.scale"))
                })
                .count()
        };
        let (nd, ns) = (count("double_blocks"), count("single_blocks"));
        ensure!(nd > 0 && ns > 0, "FLUX.2: {nd} double and {ns} single blocks");
        let stream = |b: usize, s: &str| -> Result<Stream> {
            let pre = format!("double_blocks.{b}.{s}");
            let st = Stream {
                qkv: load_lin(e, &ck, &format!("{pre}_attn.qkv"), res)?,
                qn: norm(format!("{pre}_attn.norm.query_norm.scale"))?,
                kn: norm(format!("{pre}_attn.norm.key_norm.scale"))?,
                proj: load_lin(e, &ck, &format!("{pre}_attn.proj"), res)?,
                up: load_lin(e, &ck, &format!("{pre}_mlp.0"), res)?,
                down: load_lin(e, &ck, &format!("{pre}_mlp.2"), res)?,
            };
            st.qkv.expect(3 * d, d, &format!("FLUX.2: {pre}_attn.qkv"))?;
            st.proj.expect(d, d, &format!("FLUX.2: {pre}_attn.proj"))?;
            st.up.expect(2 * mlp, d, &format!("FLUX.2: {pre}_mlp.0"))?;
            st.down.expect(d, mlp, &format!("FLUX.2: {pre}_mlp.2"))?;
            Ok(st)
        };
        let double = (0..nd)
            .map(|b| Ok((stream(b, "img")?, stream(b, "txt")?)))
            .collect::<Result<Vec<_>>>()?;
        let single = (0..ns)
            .map(|b| {
                let pre = format!("single_blocks.{b}");
                let b = Single {
                    linear1: load_lin(e, &ck, &format!("{pre}.linear1"), res)?,
                    linear2: load_lin(e, &ck, &format!("{pre}.linear2"), res)?,
                    qn: norm(format!("{pre}.norm.query_norm.scale"))?,
                    kn: norm(format!("{pre}.norm.key_norm.scale"))?,
                };
                // (q, k, v and the MLP's two halves in one product; then the attention's output beside the MLP's)
                b.linear1
                    .expect(3 * d + 2 * mlp, d, &format!("FLUX.2: {pre}.linear1"))?;
                b.linear2.expect(d, d + mlp, &format!("FLUX.2: {pre}.linear2"))?;
                Ok(b)
            })
            .collect::<Result<Vec<_>>>()?;
        let load = |name: &str| e.weights.load(&ck, name, Convert::None).map(Mat::W);
        for (name, n) in [
            ("txt_in.weight", d),
            ("time_in.out_layer.weight", d),
            ("double_stream_modulation_img.lin.weight", 6 * d),
            ("double_stream_modulation_txt.lin.weight", 6 * d),
            ("single_stream_modulation.lin.weight", 3 * d),
            ("final_layer.adaLN_modulation.1.weight", 2 * d),
            ("final_layer.linear.weight", CH),
        ] {
            rows(name, n)?;
        }
        Ok(Dit {
            d,
            heads,
            mlp,
            double,
            single,
            img_in: load("img_in.weight")?,
            txt_in: load("txt_in.weight")?,
            time_in: (load("time_in.in_layer.weight")?, load("time_in.out_layer.weight")?),
            mod_img: load("double_stream_modulation_img.lin.weight")?,
            mod_txt: load("double_stream_modulation_txt.lin.weight")?,
            mod_single: load("single_stream_modulation.lin.weight")?,
            final_mod: load("final_layer.adaLN_modulation.1.weight")?,
            final_linear: load("final_layer.linear.weight")?,
            res: Residence::new(res),
            owned: vec![],
            attn: None,
        })
    }

    /// This model with attention `mode` (the Attention node): its weights shared (a parked copy holds them on the GPU
    /// on its own, as a LoRA'd one does).
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    /// This model with a LoRA file merged at `strength` (a new model; this one is unchanged and shares its unpatched
    /// weights). Targets, by the checkpoint's names: each double block's img/txt attention qkv and proj and MLP 0 and
    /// 2, each single block's linear1 and linear2, and img_in, txt_in, time_in, the three modulations and the final
    /// layer's linear and modulation; a patched fp8 linear becomes bf16 (dequantized, the patch added; models::lora);
    /// with `keep`, an fp8 one stays fp8 (requantized: fp8's speed). The model must have been loaded parked.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32, keep: bool) -> Result<Dit> {
        use crate::models::lora::merge_plain;
        ensure!(self.res.parked(), "FLUX.2: a LoRA merges into a parked model");
        let mut new = Dit {
            res: Residence::new(Residency::Park),
            ..self.clone()
        };
        // every linear by its target name, with its shape
        let shape = |l: &Lin| l.dims().to_vec();
        let mshape = |m: &Mat| match m {
            Mat::W(w) => w.shape.0.clone(),
            Mat::T(t) => t.shape.0.clone(),
        };
        let mut mods: Vec<crate::models::lora::Module> = vec![];
        let mut push = |name: String, sh: Vec<usize>| mods.push((name.clone(), name, 0, sh[0], sh[0], sh[1]));
        for (i, (a, b)) in self.double.iter().enumerate() {
            for (s, st) in [("img", a), ("txt", b)] {
                push(format!("double_blocks.{i}.{s}_attn.qkv"), shape(&st.qkv));
                push(format!("double_blocks.{i}.{s}_attn.proj"), shape(&st.proj));
                push(format!("double_blocks.{i}.{s}_mlp.0"), shape(&st.up));
                push(format!("double_blocks.{i}.{s}_mlp.2"), shape(&st.down));
            }
        }
        for (i, b) in self.single.iter().enumerate() {
            push(format!("single_blocks.{i}.linear1"), shape(&b.linear1));
            push(format!("single_blocks.{i}.linear2"), shape(&b.linear2));
        }
        for (n, m) in [
            ("img_in", &self.img_in),
            ("txt_in", &self.txt_in),
            ("time_in.in_layer", &self.time_in.0),
            ("time_in.out_layer", &self.time_in.1),
            ("double_stream_modulation_img.lin", &self.mod_img),
            ("double_stream_modulation_txt.lin", &self.mod_txt),
            ("single_stream_modulation.lin", &self.mod_single),
            ("final_layer.adaLN_modulation.1", &self.final_mod),
            ("final_layer.linear", &self.final_linear),
        ] {
            push(n.to_string(), mshape(m));
        }
        let f = crate::models::lora::read_modules(path.as_ref(), strength, &mods, &[], "FLUX.2's linears")?;
        let mut owned = std::mem::take(&mut new.owned);
        let mut merge_lin = |l: &Lin, p| l.merge(e, p, keep, &mut owned);
        for (target, p) in &f.patches {
            let parts: Vec<&str> = target.split('.').collect();
            let idx = parts.get(1).and_then(|i| i.parse::<usize>().ok()).unwrap_or(usize::MAX);
            let bad = || Error::Checkpoint(format!("LoRA target {target}: not a linear here"));
            match parts[0] {
                "double_blocks" => {
                    let (a, b) = new.double.get_mut(idx).ok_or_else(bad)?;
                    let rest = parts[2..].join(".");
                    let (st, which) = rest.split_once('_').ok_or_else(bad)?;
                    let st = if st == "img" { a } else { b };
                    let l = match which {
                        "attn.qkv" => &mut st.qkv,
                        "attn.proj" => &mut st.proj,
                        "mlp.0" => &mut st.up,
                        "mlp.2" => &mut st.down,
                        _ => return Err(bad()),
                    };
                    *l = merge_lin(l, p)?;
                }
                "single_blocks" => {
                    let b = new.single.get_mut(idx).ok_or_else(bad)?;
                    let l = match parts.get(2).copied() {
                        Some("linear1") => &mut b.linear1,
                        Some("linear2") => &mut b.linear2,
                        _ => return Err(bad()),
                    };
                    *l = merge_lin(l, p)?;
                }
                _ => {
                    let m = match target.as_str() {
                        "img_in" => &mut new.img_in,
                        "txt_in" => &mut new.txt_in,
                        "time_in.in_layer" => &mut new.time_in.0,
                        "time_in.out_layer" => &mut new.time_in.1,
                        "double_stream_modulation_img.lin" => &mut new.mod_img,
                        "double_stream_modulation_txt.lin" => &mut new.mod_txt,
                        "single_stream_modulation.lin" => &mut new.mod_single,
                        "final_layer.adaLN_modulation.1" => &mut new.final_mod,
                        "final_layer.linear" => &mut new.final_linear,
                        _ => return Err(bad()),
                    };
                    // (these stay on the GPU, as the file's are loaded)
                    *m = Mat::T(merge_plain(e, m, p)?);
                }
            }
        }
        new.owned = owned;
        Ok(new)
    }

    fn block_weights(&self) -> Vec<Weight> {
        let mut v = vec![];
        for (a, b) in &self.double {
            for s in [a, b] {
                for l in [&s.qkv, &s.proj, &s.up, &s.down] {
                    v.extend(l.weights());
                }
            }
        }
        for s in &self.single {
            v.extend(s.linear1.weights());
            v.extend(s.linear2.weights());
        }
        v
    }

    /// Whether the blocks pass through the GPU a forward at a time (parked and not resident).
    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    /// The predicted velocity for latent `x` ([128, h, w] F32) at `sigma`, conditioned on `ctx` ([tokens, ctx width]
    /// F32, the text encoder's output).
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, ctx: &Tensor) -> Result<Tensor> {
        Ok(self
            .forward_batch(e, x, sigma, &[Cond { ctx, refs: &[] }], &mut |_, _| Ok(()))?
            .remove(0))
    }

    /// `forward` with reference images' latents (`refs`, for an edit), telling `trace` each stage's output by the
    /// checkpoint's module name (img_in, txt_in, time_in, double_blocks.i (the image stream), single_blocks.i,
    /// final_layer).
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        ctx: &Tensor,
        refs: &[Tensor],
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        Ok(self.forward_batch(e, x, sigma, &[Cond { ctx, refs }], trace)?.remove(0))
    }

    /// The predicted velocities for one latent at one sigma under several conditionings (the prompt and the negative
    /// prompt), in one pass: every linear, norm and gate runs on all of them at once (their rows stacked), the
    /// attention for each on its own. The conditionings must have the same shapes (text states and references). Each
    /// result is what `forward` gives for that conditioning alone (within the GEMMs' rounding, which may differ with
    /// the row count). `trace` sees the stacked stages.
    ///
    /// A conditioning's references (an edit) join the image's tokens: each reference's latent as tokens, embedded as
    /// the image's are, after the image's, at its own place in time (`rope_table`), with the same timestep; the output
    /// is the image's tokens only (FLUX.2's reference latents, "index" method).
    pub fn forward_batch(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        conds: &[Cond],
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Vec<Tensor>> {
        let dev = &e.dev;
        let [c, h, w] = x.shape.dims3("latent")?;
        ensure!(
            c == CH && x.dt == DType::F32,
            "FLUX.2 DiT: latent {:?} {:?}, expected F32 [128, h, w]",
            x.dt,
            x.shape
        );
        ensure!(!conds.is_empty(), "FLUX.2 DiT: no conditioning");
        let [nt, _] = conds[0].ctx.shape.dims2("text states")?;
        let ref_sizes = conds[0]
            .refs
            .iter()
            .map(|r| r.shape.dims3("reference latent").map(|[rc, rh, rw]| (rc, rh, rw)))
            .collect::<Result<Vec<_>>>()?;
        for c in conds {
            ensure!(
                c.ctx.shape == conds[0].ctx.shape,
                "FLUX.2 DiT: a batch's conditionings differ in shape ({:?}, {:?})",
                c.ctx.shape,
                conds[0].ctx.shape
            );
            ensure!(
                c.refs.len() == ref_sizes.len()
                    && c.refs
                        .iter()
                        .zip(&ref_sizes)
                        .all(|(r, s)| r.shape.0 == [s.0, s.1, s.2] && r.dt == DType::F32),
                "FLUX.2 DiT: a batch's reference images differ"
            );
        }
        ensure!(
            ref_sizes.iter().all(|s| s.0 == CH),
            "FLUX.2 DiT: a reference latent has {:?} channels, expected {CH}",
            ref_sizes.iter().map(|s| s.0).collect::<Vec<_>>()
        );
        let bn = conds.len();
        let (d, heads, f) = (self.d, self.heads, self.mlp);
        // the image's own tokens, and with the references' after them (the image stream)
        let ni = h * w;
        let nim = ni + ref_sizes.iter().map(|s| s.1 * s.2).sum::<usize>();
        let n = nt + nim;
        let _pass = self.res.stream(&e.weights, self.block_weights())?;
        let stream = _pass.is_some();
        let fk = |name: &str| dev.function(&FLUX2, name);
        // tokens: a latent's pixels ([128, h, w] to [h w, 128]), embedded
        let c2t = fk("chw_to_tokens")?;
        let embed = |lat: &Tensor| -> Result<Tensor> {
            let p = lat.numel() / CH;
            let tok = Tensor::alloc(dev, DType::F32, [p, CH])?;
            let (xp, tp, cu, pu) = (lat.ptr(), tok.ptr(), CH as u64, p as u64);
            launch(
                dev,
                &c2t,
                (blocks_for(CH * p), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&tp), arg(&cu), arg(&pu)],
            )?;
            bf16_mm(e, &tok, &self.img_in)
        };
        // the image's tokens are the same for every conditioning: embedded once, then one copy each, each followed by
        // its conditioning's references'
        let img1 = embed(x)?;
        let refs = conds
            .iter()
            .map(|c| c.refs.iter().map(&embed).collect::<Result<Vec<_>>>())
            .collect::<Result<Vec<_>>>()?;
        let img = if bn == 1 && refs[0].is_empty() {
            img1
        } else {
            let mut parts = vec![];
            for r in &refs {
                parts.push((&img1, 0, ni));
                parts.extend(r.iter().map(|t| (t, 0, t.shape.0[0])));
            }
            interleave(e, &parts)?
        };
        drop(refs);
        trace("img_in", &img)?;
        let ctx = if bn == 1 {
            conds[0].ctx.clone()
        } else {
            interleave(e, &conds.iter().map(|c| (c.ctx, 0, nt)).collect::<Vec<_>>())?
        };
        let txt = bf16_mm(e, &ctx, &self.txt_in)?;
        trace("txt_in", &txt)?;
        // the timestep's vector, and every block's modulation from it
        let temb = ops::timestep_embedding(e, sigma * 1000.0, 256)?;
        let vec = bf16_mm(e, &ops::silu(e, &bf16_mm(e, &temb, &self.time_in.0)?)?, &self.time_in.1)?;
        trace("time_in", &vec)?;
        let sv = ops::silu(e, &vec)?;
        let (mi, mt, ms, mf) = (
            bf16_mm(e, &sv, &self.mod_img)?,
            bf16_mm(e, &sv, &self.mod_txt)?,
            bf16_mm(e, &sv, &self.mod_single)?,
            bf16_mm(e, &sv, &self.final_mod)?,
        );
        let chunk = |m: &Tensor, k: usize| m.ptr() + (k * d * 4) as u64;
        let pe = Tensor::from_f32(
            dev,
            [n * 128],
            &rope_table(nt, h, w, &ref_sizes.iter().map(|s| (s.1, s.2)).collect::<Vec<_>>()),
        )?;
        let ln = fk("ln_mod")?;
        let modnorm = |x: &Tensor, shift: u64, scale: u64| -> Result<Tensor> {
            let [rws, dd] = x.shape.dims2("modnorm")?;
            let o = Tensor::alloc(dev, DType::F32, [rws, dd])?;
            let (xp, op, di) = (x.ptr(), o.ptr(), dd as i32);
            launch(
                dev,
                &ln,
                (rws as u32, 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&shift), arg(&scale), arg(&op), arg(&di), arg(&EPS)],
            )?;
            Ok(o)
        };
        let qk = fk("qk_rope")?;
        // a projection's q, k and v (at columns col, col + d, col + 2d of rows of width ld) into head-major q, k, v:
        // conditioning b's heads are b * heads.. of each
        let (q, k, v) = (
            Tensor::alloc(dev, DType::F32, [bn * heads, n, HD])?,
            Tensor::alloc(dev, DType::F32, [bn * heads, n, HD])?,
            Tensor::alloc(dev, DType::F32, [bn * heads, n, HD])?,
        );
        let to_heads =
            |src: &Tensor, ld: usize, col: usize, qn: &Tensor, kn: &Tensor, row_off: usize, b: usize| -> Result<()> {
                let rws = src.shape.0[0];
                let (sp, ldl, nall, ro, pep, none) = (src.ptr(), ld as i64, n as i32, row_off as i32, pe.ptr(), 0u64);
                for (i, (dst, norm, rope)) in [(&q, qn.ptr(), pep), (&k, kn.ptr(), pep), (&v, none, none)]
                    .into_iter()
                    .enumerate()
                {
                    let (ci, dp) = ((col + i * d) as i32, dst.slice0(b * heads, heads)?.ptr());
                    launch(
                        dev,
                        &qk,
                        (rws as u32, heads as u32, 1),
                        64,
                        0,
                        &mut [
                            arg(&sp),
                            arg(&ldl),
                            arg(&ci),
                            arg(&norm),
                            arg(&QK_EPS),
                            arg(&rope),
                            arg(&dp),
                            arg(&nall),
                            arg(&ro),
                        ],
                    )?;
                }
                Ok(())
            };
        let gate_add = fk("gate_add")?;
        let gated = |x: &Tensor, y: &Tensor, gate: u64| -> Result<()> {
            let [rws, dd] = x.shape.dims2("gated")?;
            let (xp, yp, r, du) = (x.ptr(), y.ptr(), rws as u64, dd as u64);
            launch(
                dev,
                &gate_add,
                (blocks_for(rws * dd), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&yp), arg(&gate), arg(&r), arg(&du)],
            )
        };
        let sw = fk("swiglu")?;
        let swiglu = |src: &Tensor, ld: usize, col: usize, out: &Tensor, out_ld: usize, out_off: usize| -> Result<()> {
            let rws = src.shape.0[0];
            let (sp, ldl, ci, op, ol, oo, r, fu) = (
                src.ptr(),
                ld as i64,
                col as i32,
                out.ptr(),
                out_ld as i64,
                out_off as i32,
                rws as u64,
                f as u64,
            );
            launch(
                dev,
                &sw,
                (blocks_for(rws * f), 1, 1),
                256,
                0,
                &mut [
                    arg(&sp),
                    arg(&ldl),
                    arg(&ci),
                    arg(&op),
                    arg(&ol),
                    arg(&oo),
                    arg(&r),
                    arg(&fu),
                ],
            )
        };
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        let attn = self.attn.map_or(attn, |m| m.apply(attn));
        // each conditioning's attention, into its n rows of `o` (rows b * n..) at `layout`
        let attend = |o: &Tensor, layout: OutLayout| -> Result<()> {
            for b in 0..bn {
                let hs = |t: &Tensor| t.slice0(b * heads, heads);
                ops::attention_into(e, &hs(&q)?, &hs(&k)?, &hs(&v)?, &o.slice0(b * n, n)?, layout, attn)?;
            }
            Ok(())
        };
        let wb = |l: &Lin| -> Result<()> {
            if stream {
                for w in l.weights() {
                    e.weights.drop_gpu(&w)?;
                }
            }
            Ok(())
        };
        // double-stream blocks: (img, txt) with the modulations' chunks (shift1, scale1, gate1, shift2, scale2, gate2)
        for (bi, (si, st)) in self.double.iter().enumerate() {
            let a = Tensor::alloc(dev, DType::F32, [bn * n, d])?;
            for (s, x, m, off, count) in [(si, &img, &mi, nt, nim), (st, &txt, &mt, 0, nt)] {
                let qkv = s.qkv.mm(e, &modnorm(x, chunk(m, 0), chunk(m, 1))?)?;
                for b in 0..bn {
                    to_heads(&qkv.slice0(b * count, count)?, 3 * d, 0, &s.qn, &s.kn, off, b)?;
                }
            }
            attend(&a, OutLayout::rows(heads, HD))?;
            for (s, x, m, start, count) in [(si, &img, &mi, nt, nim), (st, &txt, &mt, 0, nt)] {
                let parts: Vec<(usize, usize)> = (0..bn).map(|b| (b * n + start, count)).collect();
                gated(x, &s.proj.mm(e, &gather(e, &a, &parts)?)?, chunk(m, 2))?;
                let u = s.up.mm(e, &modnorm(x, chunk(m, 3), chunk(m, 4))?)?;
                let act = Tensor::alloc(dev, DType::F32, [bn * count, f])?;
                swiglu(&u, 2 * f, 0, &act, f, 0)?;
                gated(x, &s.down.mm(e, &act)?, chunk(m, 5))?;
                for l in [&s.qkv, &s.proj, &s.up, &s.down] {
                    wb(l)?;
                }
            }
            trace(&format!("double_blocks.{bi}"), &img)?;
        }
        // single-stream blocks over [txt, img], each conditioning's rows after the last's
        let x = if bn == 1 {
            cat_rows(e, &txt, &img)?
        } else {
            interleave(
                e,
                &(0..bn)
                    .flat_map(|b| [(&txt, b * nt, nt), (&img, b * nim, nim)])
                    .collect::<Vec<_>>(),
            )?
        };
        drop((txt, img));
        let w1 = 3 * d + 2 * f;
        for (bi, s) in self.single.iter().enumerate() {
            let hcat = s.linear1.mm(e, &modnorm(&x, chunk(&ms, 0), chunk(&ms, 1))?)?;
            for b in 0..bn {
                to_heads(&hcat.slice0(b * n, n)?, w1, 0, &s.qn, &s.kn, 0, b)?;
            }
            let cat = Tensor::alloc(dev, DType::F32, [bn * n, d + f])?;
            attend(
                &cat,
                OutLayout {
                    row_stride: d + f,
                    ..OutLayout::rows(heads, HD)
                },
            )?;
            swiglu(&hcat, w1, 3 * d, &cat, d + f, d)?;
            gated(&x, &s.linear2.mm(e, &cat)?, chunk(&ms, 2))?;
            wb(&s.linear1)?;
            wb(&s.linear2)?;
            trace(&format!("single_blocks.{bi}"), &x)?;
        }
        // the final layer on the image's tokens: shift, scale; then back to [128, h, w]
        let imgo = gather(e, &x, &(0..bn).map(|b| (b * n + nt, ni)).collect::<Vec<_>>())?;
        let out = bf16_mm(e, &modnorm(&imgo, chunk(&mf, 0), chunk(&mf, 1))?, &self.final_linear)?;
        trace("final_layer", &out)?;
        let t2c = fk("tokens_to_chw")?;
        (0..bn)
            .map(|b| {
                let vel = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
                let (op, vp, cu, pu) = (out.slice0(b * ni, ni)?.ptr(), vel.ptr(), CH as u64, ni as u64);
                launch(
                    dev,
                    &t2c,
                    (blocks_for(CH * ni), 1, 1),
                    256,
                    0,
                    &mut [arg(&op), arg(&vp), arg(&cu), arg(&pu)],
                )?;
                Ok(vel)
            })
            .collect()
    }

    /// x - sigma * v: the denoised estimate from a predicted velocity.
    pub fn denoised(e: &Engine, x: &Tensor, v: &Tensor, sigma: f32) -> Result<Tensor> {
        let o = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
        let (xp, vp, op, nn) = (x.ptr(), v.ptr(), o.ptr(), x.numel() as u64);
        launch(
            &e.dev,
            &e.dev.function(&FLUX2, "denoised")?,
            (blocks_for(x.numel()), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&vp), arg(&op), arg(&sigma), arg(&nn)],
        )?;
        Ok(o)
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

#[cfg(test)]
mod tests {
    use super::rope_table;

    /// A token's (cos, sin) pairs for position `pos`: axis by axis, 16 frequencies each.
    fn pairs(t: &[f32], token: usize) -> &[f32] {
        &t[token * 128..(token + 1) * 128]
    }

    #[test]
    fn references_sit_at_ten_per_reference_in_time() {
        // 2 text tokens, a 1 x 2 image, references of 1 x 1 and 2 x 1
        let t = rope_table(2, 1, 2, &[(1, 1), (2, 1)]);
        assert_eq!(t.len(), (2 + 2 + 1 + 2) * 128);
        let first_freq = |token: usize, axis: usize| (pairs(&t, token)[axis * 32], pairs(&t, token)[axis * 32 + 1]);
        let at = |p: f64| ((p).cos() as f32, (p).sin() as f32);
        // text token 1: [0, 0, 0, 1]; image token (0, 1): [0, 0, 1, 0]
        assert_eq!(first_freq(1, 3), at(1.0));
        assert_eq!(first_freq(3, 2), at(1.0));
        assert_eq!(first_freq(3, 0), at(0.0));
        // reference 1 at time 10, reference 2 at 20 (its second token at row 1)
        assert_eq!(first_freq(4, 0), at(10.0));
        assert_eq!(first_freq(5, 0), at(20.0));
        assert_eq!(first_freq(6, 0), at(20.0));
        assert_eq!(first_freq(6, 1), at(1.0));
        assert_eq!(first_freq(6, 2), at(0.0));
    }
}
