//! Generating text with a Qwen3 dense language model held as a text encoder (models::qwen3::te; Qwen3-VL 8B for
//! Ideogram 4.6's magic prompt): the encoder's own layers, then its final norm and language-model head (`Head`, read
//! from the same file the first time it generates), the tokens after the prompt sampled one at a time
//! (models::qwen35::generate's sampler) until the end of the turn or a length.
//!
//! A prompt runs through the layers at once (its keys and values kept in a cache a layer); each step after it runs a
//! token against the cache, with up to three tokens drafted from the text so far (`draft`) checked in the same pass.
//! Each row's next token is sampled in order with the draws a token at a time would take, and the drafted tokens
//! stand while each is the one sampled before it, so the text is what a token at a time samples, up to float
//! rounding. A step's linears go through a GEMV that reads an int8 convrot weight once for all its rows (the input
//! rotated into its basis); a prompt's as the encoder multiplies them.
//!
//! A LoRA (`Lora`, a PEFT LoRA of the language model's linears, as ComfyUI's loras folder holds them) is applied as a
//! side product while it generates, never merged: each patched linear's output gains (x A^T) B^T times alpha / rank.
//! The encoder's own weights are unchanged, so it keeps encoding prompts without it, and the LoRA costs its own size
//! (a merged copy would cost the encoder's).
//!
//! A card too small for the encoder, the head and the LoRA together holds what fits (the head first, then the LoRA,
//! then the layers in order) and streams the rest each token.

use std::path::Path;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{Format, Linear, Product, Step, small};
use crate::models::qwen3::te::{EPS, HD, PROJ, QWEN3, TextEncoder, embed};
use crate::models::qwen35::generate::{Rng, Sampling, sample};
use crate::ops::{self, AttnOpts, OutLayout};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residency, Weight};

/// The end of an assistant's turn, and the end of text: either ends a generation.
pub const STOPS: [u32; 2] = [151_645, 151_643];

/// The final norm and the language-model head.
pub struct Head {
    norm: Tensor,
    lin: Linear,
}

impl Head {
    pub(super) fn weights(&self) -> Vec<Weight> {
        self.lin.weights()
    }
}

/// A LoRA of the language model's linears: for each layer, each of its seven projections' A [rank, in] and B [out,
/// rank], and alpha / rank.
pub struct Lora {
    layers: Vec<[(Linear, Linear, f32); 7]>,
    /// the vision tower's linears it patches, by their names in the tower (`blocks.0.attn.qkv`)
    vision: std::collections::HashMap<String, (Linear, Linear, f32)>,
    /// its layers merged into the encoder's int8 linears (`merge`): each one's int8 weight [n, k] and row scales, on
    /// the GPU alone
    merged: Option<Vec<[(Tensor, Tensor); 7]>>,
}

impl Lora {
    /// The LoRA file at `path` for `te`'s layers (its keys `<prefix>model.layers.<l>.<projection>.lora_A.weight`,
    /// `.lora_B.weight` and `.alpha`, under any prefix; every layer and projection patched). Parked in host memory and
    /// put on the GPU while it generates.
    pub fn load(e: &Engine, path: impl AsRef<Path>, te: &TextEncoder) -> Result<Lora> {
        let ck = Checkpoint::open(path)?;
        let pre = ck
            .tensors
            .keys()
            .find_map(|k| k.find("model.layers.0.").map(|i| k[..i].to_string()))
            .ok_or_else(|| Error::Checkpoint("LoRA: no model.layers.0. keys (not a Qwen3 language model's)".into()))?;
        let mut layers = Vec::with_capacity(te.layers.len());
        for (l, layer) in te.layers.iter().enumerate() {
            let mut mods = Vec::with_capacity(7);
            for (i, p) in PROJ.iter().enumerate() {
                let at = format!("{pre}model.layers.{l}.{p}");
                let load = |part: &str| {
                    Linear::load(
                        e,
                        &ck,
                        &format!("{at}.{part}"),
                        Residency::Park,
                        &[Format::Bf16],
                        Product::Bf16,
                        "the text encoder's LoRA",
                    )
                };
                let (a, b) = (load("lora_A")?, load("lora_B")?);
                let [rank, k] = a.dims();
                let [n, rb] = b.dims();
                let [wn, wk] = layer.lin[i].dims();
                ensure!(
                    rb == rank && n == wn && k == wk && rank > 0,
                    "LoRA {at}: A {rank} x {k} and B {n} x {rb} for a {wn} x {wk} weight"
                );
                let alpha = ck.read_f32(&format!("{at}.alpha"))?;
                ensure!(alpha.len() == 1, "LoRA {at}.alpha: {} values", alpha.len());
                mods.push((a, b, alpha[0] / rank as f32));
            }
            layers.push(
                mods.try_into()
                    .map_err(|_| Error::Checkpoint("LoRA: seven projections a layer".into()))?,
            );
        }
        // the vision tower's (keys `<prefix>visual.<name>.lora_A.weight`), if it has any
        let mut vision = std::collections::HashMap::new();
        let vis = format!("{pre}visual.");
        for k in ck.tensors.keys() {
            let Some(name) = k.strip_prefix(&vis).and_then(|r| r.strip_suffix(".lora_A.weight")) else {
                continue;
            };
            let at = format!("{vis}{name}");
            let load = |part: &str| {
                Linear::load(
                    e,
                    &ck,
                    &format!("{at}.{part}"),
                    Residency::Park,
                    &[Format::Bf16],
                    Product::Bf16,
                    "the text encoder's LoRA",
                )
            };
            let (a, b) = (load("lora_A")?, load("lora_B")?);
            let rank = a.dims()[0];
            ensure!(b.dims()[1] == rank && rank > 0, "LoRA {at}: A and B of different ranks");
            let alpha = ck.read_f32(&format!("{at}.alpha"))?;
            ensure!(alpha.len() == 1, "LoRA {at}.alpha: {} values", alpha.len());
            vision.insert(name.to_string(), (a, b, alpha[0] / rank as f32));
        }
        Ok(Lora {
            layers,
            vision,
            merged: None,
        })
    }

    /// Merges its layers into a copy of `te`'s int8 convrot linears on the GPU, which a generation then reads in place
    /// of the encoder's and the side products: a decoding step reads only the int8 weights. Each weight dequantized in
    /// its rotated basis, sc B A rotated the same way added (in f32), then quantized again a row at a time with new
    /// scales (round to nearest). The copy has no host memory; it goes with the LoRA. Merged only when the copy fits
    /// on the GPU beside what is there (a resident encoder stays: taking it off would cost its host memory back, or a
    /// read from disk, to make it resident again), the encoder's layers are all int8, and PIXELAGO_LORA_MERGE is set
    /// (a trial: a decoding step 2.3 ms faster on an RTX 4070, but its copy fits only on larger cards); else the side
    /// products stay. Answers whether it merged.
    pub fn merge(&mut self, e: &Engine, te: &TextEncoder) -> Result<bool> {
        let lins = || te.layers.iter().flat_map(|l| l.lin.iter());
        if std::env::var_os("PIXELAGO_LORA_MERGE").is_none() || !lins().all(|l| l.int8().is_some()) {
            return Ok(false);
        }
        // (the store's queued fetches done first: a resident encoder's weights on their way take their room)
        e.weights.ready()?;
        let bytes: usize = lins().map(|l| l.dims()[0] * (l.dims()[1] + 4)).sum();
        // (room for the copy, the widest weight's temporaries and the generation's own memory after it: what is free,
        // and what the pool keeps unused)
        let room = e.dev.free_memory()? + e.dev.reserved_memory()?.saturating_sub(e.dev.used_memory()?);
        if room < bytes as u64 + (3 << 30) {
            return Ok(false);
        }
        let mut merged = Vec::with_capacity(te.layers.len());
        for (l, layer) in te.layers.iter().enumerate() {
            let mut one = Vec::with_capacity(7);
            for (i, lin) in layer.lin.iter().enumerate() {
                let (a, b, sc) = &self.layers[l][i];
                one.push(merge_int8(e, lin, a, b, *sc)?);
            }
            merged.push(
                one.try_into()
                    .map_err(|_| Error::Checkpoint("LoRA: seven projections a layer".into()))?,
            );
        }
        self.merged = Some(merged);
        Ok(true)
    }

    /// Holds `te`'s head and this LoRA's layers on the GPU until the answer is dropped, so the generations in between
    /// (text to image's two) fetch them once, not each (a fetch reads them from the file: from the page cache, or
    /// from disk when memory is short). None when they do not all fit (each generation then holds them itself).
    pub fn hold<'e>(&self, e: &'e Engine, te: &TextEncoder) -> Result<Option<crate::models::qwen35::lm::Holding<'e>>> {
        if self.merged.is_some() {
            return Ok(None);
        }
        let head = te.head(e)?;
        let mut own = vec![head.lin.weights()];
        own.extend((0..self.layers.len()).map(|l| self.weights_of(l)));
        let need: usize = own.iter().map(Vec::len).sum();
        let h = crate::models::qwen35::lm::hold_groups(e, true, own, 1 << 30)?;
        Ok((h.count() == need).then_some(h))
    }

    /// Whether its layers' side products can be added a group at a time (`add_group`) for `rows` rows: ranks a
    /// multiple of 32, the inputs' widths even; several rows (up to `GROUP_ROWS`) only through the wide kernels.
    fn groups_fit(&self, rows: usize) -> bool {
        self.layers.iter().flatten().all(|(a, _, _)| {
            let [rank, k] = a.dims();
            rank.is_multiple_of(32) && k.is_multiple_of(2) && (rows == 1 || (rows <= GROUP_ROWS && wide(rank, k)))
        })
    }

    /// Layer `l`'s side products sc B (A x) for projections `members` (up to three, sharing the rows `x`: one, or up
    /// to `GROUP_ROWS` through the wide kernels), added to their products `ys`: two launches for the group (all A's,
    /// then all B's), bf16 weights with f32 sums, as the projection-at-a-time path computes them.
    fn add_group(&self, e: &Engine, l: usize, members: &[usize], x: &Tensor, ys: &[&Tensor]) -> Result<()> {
        ensure!(
            (1..=3).contains(&members.len()) && members.len() == ys.len(),
            "LoRA group of {} for {} outputs",
            members.len(),
            ys.len()
        );
        let m: Vec<&(Linear, Linear, f32)> = members.iter().map(|&i| &self.layers[l][i]).collect();
        let [rank, k] = m[0].0.dims();
        let rows = x.numel() / k;
        ensure!(
            m.iter().all(|(a, _, _)| a.dims() == [rank, k]) && x.numel() == rows * k,
            "LoRA group: the members' A's differ, or the rows are not {k} wide"
        );
        ensure!(
            rows == 1 || (rows <= GROUP_ROWS && wide(rank, k)),
            "LoRA group: {rows} rows"
        );
        let ptr = |lin: &Linear| -> Result<u64> { Ok(e.weights.view(&lin.weights()[0])?.ptr()) };
        let mut a = [0u64; 3];
        let mut b = [0u64; 3];
        for (i, (la, lb, _)) in m.iter().enumerate() {
            a[i] = ptr(la)?;
            b[i] = ptr(lb)?;
        }
        let n: Vec<i32> = (0..3).map(|i| m.get(i).map_or(0, |x| x.1.dims()[0] as i32)).collect();
        let sc: Vec<f32> = (0..3).map(|i| m.get(i).map_or(0.0, |x| x.2)).collect();
        let y: Vec<u64> = (0..3).map(|i| ys.get(i).map_or(0, |y| y.ptr())).collect();
        for (i, yv) in ys.iter().enumerate() {
            ensure!(
                yv.numel() == rows * n[i] as usize,
                "LoRA group: an output of {} for {rows} rows of {}",
                yv.numel(),
                n[i]
            );
        }
        group_launch(e, wide(rank, k), x, &a, &b, &y, &n, &sc, members.len(), rank, k, rows)
    }

    /// Its vision-tower weights.
    fn vision_weights(&self) -> Vec<Weight> {
        self.vision
            .values()
            .flat_map(|(a, b, _)| a.weights().into_iter().chain(b.weights()))
            .collect()
    }

    /// A picture (h x w x 3 in 0..1, its sides multiples of 32) through the encoder's vision tower `tower` with this
    /// LoRA's side products added.
    pub fn see(
        &self,
        e: &Engine,
        tower: &crate::models::qwen3::vision::Vision,
        rgb: &[f32],
        w: usize,
        h: usize,
    ) -> Result<crate::models::qwen3::vision::Seen> {
        let ws = self.vision_weights();
        let n = ws.len();
        let held = crate::models::qwen35::lm::hold_groups(e, true, vec![ws], 0)?;
        ensure!(held.count() == n, "LoRA: its vision part does not fit on the GPU");
        let patch = |name: &str, x: &Tensor, y: &Tensor| self.patch_vision(e, name, x, y);
        tower.see_patched(e, rgb, w, h, &mut |_, _| Ok(()), Some(&patch))
    }

    /// Adds its side product for the tower's linear `name` (if it patches it) to `y`, the linear's output for `x`.
    pub(crate) fn patch_vision(&self, e: &Engine, name: &str, x: &Tensor, y: &Tensor) -> Result<()> {
        let Some((a, b, sc)) = self.vision.get(name) else {
            return Ok(());
        };
        ensure!(
            a.dims()[1] == x.shape.dims2("LoRA input")?[1] && b.dims()[0] == y.shape.dims2("LoRA output")?[1],
            "LoRA visual.{name}: its sizes do not match the tower's"
        );
        axpy(e, y, &b.mm(e, &a.mm(e, x)?)?, *sc)
    }

    fn weights_of(&self, l: usize) -> Vec<Weight> {
        self.layers[l]
            .iter()
            .flat_map(|(a, b, _)| a.weights().into_iter().chain(b.weights()))
            .collect()
    }

    /// Releases its weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        for l in 0..self.layers.len() {
            for w in self.weights_of(l) {
                e.weights.free(w)?;
            }
        }
        for w in self.vision_weights() {
            e.weights.free(w)?;
        }
        Ok(())
    }
}

/// The wide kernels' ranks a block (`lora_down_w2`) and rows a half-warp (`lora_up_w1`): on an RTX 4070 the sizes
/// tried (1, 2, 4 each) time the same; these were the fastest on an RTX 5090.
const RBD: usize = 2;
const RU: usize = 1;

/// The most rows the wide kernels take at once (`LORA_ROWS` in the kernels): a token and the draft checked with it.
const GROUP_ROWS: usize = 4;

/// Whether a group's side products take the wide-load kernels (`lora_down_w2`, `lora_up_w1`): rows of A a multiple
/// of 2,048 wide, ranks a multiple of 128; PIXELAGO_LORA_NARROW keeps the narrow ones (to compare).
fn wide(rank: usize, k: usize) -> bool {
    k.is_multiple_of(2048) && rank.is_multiple_of(128) && std::env::var_os("PIXELAGO_LORA_NARROW").is_none()
}

/// A group's two launches (`Lora::add_group`): its members' (up to three) A's and B's, outputs, rows and scales, the
/// rows `x` [rows, k] they share (one unless `wide`); `wide` picks the wide-load kernels.
#[allow(clippy::too_many_arguments)]
fn group_launch(
    e: &Engine,
    wide: bool,
    x: &Tensor,
    a: &[u64; 3],
    b: &[u64; 3],
    y: &[u64],
    n: &[i32],
    sc: &[f32],
    members: usize,
    rank: usize,
    k: usize,
    rows: usize,
) -> Result<()> {
    ensure!(
        rows == 1 || wide,
        "LoRA group: several rows only through the wide kernels"
    );
    let dev = &e.dev;
    let g = members as u32;
    let tt = Tensor::alloc(dev, DType::F32, [rows * 3 * rank])?;
    let (xp, tp, ki, ri, rw) = (x.ptr(), tt.ptr(), k as i32, rank as i32, rows as i32);
    launch(
        dev,
        &dev.function(
            &QWEN3,
            &if wide {
                format!("lora_down_w{RBD}")
            } else {
                "lora_down".into()
            },
        )?,
        (if wide { (rank / RBD) as u32 } else { rank as u32 }, g, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&a[0]),
            arg(&a[1]),
            arg(&a[2]),
            arg(&tp),
            arg(&ki),
            arg(&ri),
            arg(&rw),
        ],
    )?;
    let widest = *n.iter().max().unwrap_or(&0) as u32;
    launch(
        dev,
        &dev.function(
            &QWEN3,
            &if wide {
                format!("lora_up_w{RU}")
            } else {
                "lora_up".into()
            },
        )?,
        (widest.div_ceil(if wide { 16 * RU as u32 } else { 8 }), g, 1),
        256,
        0,
        &mut [
            arg(&tp),
            arg(&b[0]),
            arg(&b[1]),
            arg(&b[2]),
            arg(&y[0]),
            arg(&y[1]),
            arg(&y[2]),
            arg(&n[0]),
            arg(&n[1]),
            arg(&n[2]),
            arg(&sc[0]),
            arg(&sc[1]),
            arg(&sc[2]),
            arg(&ri),
            arg(&rw),
        ],
    )
}

/// An int8 convrot linear with sc B A merged (`Lora::merge`): its int8 weight and row scales.
fn merge_int8(e: &Engine, lin: &Linear, a: &Linear, b: &Linear, sc: f32) -> Result<(Tensor, Tensor)> {
    use crate::models::moss::dit::MOSS;
    let dev = &e.dev;
    let (w, ws) = lin
        .int8()
        .ok_or_else(|| Error::Checkpoint("LoRA merge: not an int8 linear".into()))?;
    let [n, k] = lin.dims();
    let [r, ak] = a.dims();
    ensure!(
        ak == k && b.dims() == [n, r],
        "LoRA merge: A {r} x {ak} and B {:?} for a {n} x {k} weight",
        b.dims()
    );
    let f = Tensor::alloc(dev, DType::F32, [n, k])?;
    {
        let q = e.weights.copy_to_tensor(w)?;
        let (qp, wsp, fp, ki, nn) = (q.ptr(), ws.ptr(), f.ptr(), k as i32, (n * k) as i64);
        launch(
            dev,
            &dev.function(&MOSS, "moss_deq8")?,
            (blocks_for(n * k), 1, 1),
            256,
            0,
            &mut [arg(&qp), arg(&wsp), arg(&fp), arg(&ki), arg(&nn)],
        )?;
    }
    // B A [n, k] (matmul takes A transposed: [k, r]), each row rotated as the weight's are
    let d = {
        let at = Tensor::alloc(dev, DType::F32, [k, r])?;
        let a16 = e.weights.copy_to_tensor(&a.weights()[0])?;
        let (ap, tp, ri, ki) = (a16.ptr(), at.ptr(), r as i32, k as i32);
        launch(
            dev,
            &dev.function(&QWEN3, "q3_t_bf16")?,
            (blocks_for(r * k), 1, 1),
            256,
            0,
            &mut [arg(&ap), arg(&tp), arg(&ri), arg(&ki)],
        )?;
        let b32 = ops::cast(e, &e.weights.copy_to_tensor(&b.weights()[0])?, DType::F32)?;
        crate::models::qwen35::lm::rot256(e, &ops::matmul(e, &b32, &at, ops::Precision::F32)?)?
    };
    axpy(e, &f, &d, sc)?;
    drop(d);
    let (w2, ws2) = (
        Tensor::alloc(dev, DType::I8, [n, k])?,
        Tensor::alloc(dev, DType::F32, [n])?,
    );
    let (fp, wp, sp, ki) = (f.ptr(), w2.ptr(), ws2.ptr(), k as i32);
    launch(
        dev,
        &dev.function(&MOSS, "moss_req8")?,
        (n as u32, 1, 1),
        256,
        0,
        &mut [arg(&fp), arg(&wp), arg(&sp), arg(&ki)],
    )?;
    Ok((w2, ws2))
}

/// x [rows, k] times a merged int8 linear (`merge_int8`), as the encoder's own int8 linears multiply: a few rows by
/// the int8 product of the rotated row, more by the weight expanded to f32.
fn merged_mm(e: &Engine, (w, ws): &(Tensor, Tensor), x: &Tensor) -> Result<Tensor> {
    let [rows, k] = x.shape.dims2("linear input")?;
    let n = w.shape.dims2("int8 weight")?[0];
    if rows <= 4 && k.is_multiple_of(512) {
        let xr = crate::models::qwen35::lm::rot256(e, x)?;
        return crate::models::qwen35::lm::int8_rows(e, &xr, w.ptr(), ws.ptr(), n, k);
    }
    ops::matmul(
        e,
        x,
        &crate::models::linear::int8_tensor_f32(e, w, ws)?,
        ops::Precision::F32,
    )
}

/// y += a x.
fn axpy(e: &Engine, y: &Tensor, x: &Tensor, a: f32) -> Result<()> {
    ensure!(y.numel() == x.numel(), "axpy: {} and {} values", y.numel(), x.numel());
    let dev = &e.dev;
    let (yp, xp, nn) = (y.ptr(), x.ptr(), y.numel() as u64);
    launch(
        dev,
        &dev.function(&QWEN3, "q3_axpy")?,
        (blocks_for(y.numel()), 1, 1),
        256,
        0,
        &mut [arg(&yp), arg(&xp), arg(&a), arg(&nn)],
    )
}

/// A generation's memory: each layer's keys and values [kv heads, cap, 128] (bf16: a decoding step reads every row of
/// them, so half the bytes; `PIXELAGO_F32_CACHE` keeps them f32, to measure what that costs), and how many rows it has
/// run.
struct Cache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    pos: usize,
    cap: usize,
    /// how far a row's RoPE position runs from the row after a prompt's pictures (a row j at j + delta)
    delta: f32,
}

impl Cache {
    fn new(e: &Engine, layers: usize, kvh: usize, cap: usize, delta: f32) -> Result<Cache> {
        let dt = if std::env::var_os("PIXELAGO_F32_CACHE").is_some() {
            DType::F32
        } else {
            DType::BF16
        };
        let one = || Tensor::alloc(&e.dev, dt, [kvh, cap, HD]);
        Ok(Cache {
            k: (0..layers).map(|_| one()).collect::<Result<_>>()?,
            v: (0..layers).map(|_| one()).collect::<Result<_>>()?,
            pos: 0,
            cap,
            delta,
        })
    }

    fn bf16(&self) -> bool {
        self.k[0].dt == DType::BF16
    }
}

/// The most tokens a decoding step checks after its own (`draft`): with it, as many rows as the GEMVs read each
/// weight once for (`GROUP_ROWS`).
const DRAFT: usize = GROUP_ROWS - 1;

/// Up to `k` tokens that may follow `text`, read from itself (prompt lookup): what followed the latest earlier place
/// its last 4 tokens (or failing that 3, 2, or the last one) appeared; none where they never did. Generated text
/// repeats its prompt's and its own phrases (a caption the brief's), so a step checking these with its own token
/// often keeps several.
fn draft(text: &[u32], k: usize) -> Vec<u32> {
    let len = text.len();
    if k == 0 {
        return Vec::new();
    }
    for n in (1..=4).rev() {
        if len < n + 1 {
            continue;
        }
        let tail = &text[len - n..];
        if let Some(s) = (0..len - n).rev().find(|&s| &text[s..s + n] == tail) {
            return text[s + n..(s + n + k).min(len)].to_vec();
        }
    }
    Vec::new()
}

/// What came of a generation: its tokens (the end of the turn left out), and whether it ended there (not at the
/// length).
pub struct Generated {
    pub ids: Vec<u32>,
    pub finished: bool,
}

/// A decoding step (a token, and the draft checked with it: `x`'s rows, through the layers, the final norm and the
/// head, into `logits`, a row each) captured once as a CUDA graph for its number of rows and launched for each step
/// after with as many: the rows go into `x` and the cache's rows so far into `pos` (which the position's kernels
/// read), so the graph is the same for every step. Its temporaries are allocated and freed within it; the weights it
/// reads stay held for the whole generation.
struct Decode {
    graph: cudarc::driver::sys::CUgraph,
    exec: cudarc::driver::sys::CUgraphExec,
    x: Tensor,
    pos: Tensor,
    logits: Tensor,
}

impl Decode {
    fn capture(
        te: &TextEncoder,
        e: &Engine,
        c: &mut Cache,
        lora: Option<&Lora>,
        head: &Head,
        rows: usize,
    ) -> Result<Decode> {
        use crate::error::check;
        use cudarc::driver::sys;
        let dev = &e.dev;
        let x = Tensor::alloc(dev, DType::F32, [rows, te.d])?;
        let pos = Tensor::alloc(dev, DType::I32, [1])?;
        let logits = Tensor::alloc(dev, DType::F32, [rows, head.lin.dims()[0]])?;
        // (every weight it reads on the GPU and waited for: no waits queued in the capture)
        dev.synchronize()?;
        e.weights.capturing(true);
        let st = dev.cu_stream();
        let begun = check(
            unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        );
        let at = c.pos;
        let work = begun.and_then(|()| {
            let h = te.step(e, c, &x, lora, None, Some(&pos))?;
            let h = ops::rms_norm(e, &h, Some(&head.norm), EPS)?;
            let l = head.lin.mm_few(e, &h)?;
            check(
                unsafe { sys::cuMemcpyDtoDAsync_v2(logits.ptr(), l.ptr(), logits.bytes(), st) },
                "cuMemcpyDtoDAsync",
            )
        });
        c.pos = at;
        let mut graph = std::ptr::null_mut();
        let ended = check(unsafe { sys::cuStreamEndCapture(st, &mut graph) }, "cuStreamEndCapture");
        e.weights.capturing(false);
        let made = work.and(ended).and_then(|()| {
            let mut exec = std::ptr::null_mut();
            check(
                unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) },
                "cuGraphInstantiate",
            )?;
            Ok(exec)
        });
        match made {
            Ok(exec) => Ok(Decode {
                graph,
                exec,
                x,
                pos,
                logits,
            }),
            Err(err) => {
                if !graph.is_null() {
                    unsafe { sys::cuGraphDestroy(graph) };
                }
                crate::elog!(
                    "generate: the decoding step could not be captured as a graph ({err}); each token runs as it is"
                );
                Err(err)
            }
        }
    }

    /// The rows `rows` (as many as it was captured for) at cache position `at`, through the graph (`logits` then
    /// holds each one's next token's).
    fn launch(&self, e: &Engine, rows: &Tensor, at: usize) -> Result<()> {
        use crate::error::check;
        use cudarc::driver::sys;
        let st = e.dev.cu_stream();
        let p = at as i32;
        ensure!(
            rows.bytes() == self.x.bytes(),
            "generate: rows for another step's graph"
        );
        check(
            unsafe { sys::cuMemcpyDtoDAsync_v2(self.x.ptr(), rows.ptr(), self.x.bytes(), st) },
            "cuMemcpyDtoDAsync",
        )?;
        check(
            unsafe { sys::cuMemcpyHtoDAsync_v2(self.pos.ptr(), &p as *const i32 as *const _, 4, st) },
            "cuMemcpyHtoDAsync",
        )?;
        check(unsafe { sys::cuGraphLaunch(self.exec, st) }, "cuGraphLaunch")
    }
}

impl Drop for Decode {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        unsafe {
            sys::cuGraphExecDestroy(self.exec);
            sys::cuGraphDestroy(self.graph);
        }
    }
}

/// What a generation does before its prompt runs, timed by part when `PIXELAGO_GEN_PROFILE` is set (each part waits
/// for the GPU; a hold also for the weights it fetches).
struct Setup {
    on: bool,
    t: std::time::Instant,
    parts: Vec<(&'static str, f64)>,
}

impl Setup {
    fn new(e: &Engine) -> Setup {
        let on = std::env::var_os("PIXELAGO_GEN_PROFILE").is_some();
        if on {
            let _ = e.dev.synchronize();
        }
        Setup {
            on,
            t: std::time::Instant::now(),
            parts: Vec::new(),
        }
    }

    fn mark(&mut self, e: &Engine, part: &'static str) {
        if self.on {
            let _ = e.dev.synchronize();
            self.parts.push((part, self.t.elapsed().as_secs_f64() * 1e3));
            self.t = std::time::Instant::now();
        }
    }

    /// `mark`, after the weight store's queued fetches are done (and what they took, logged)
    fn fetched(&mut self, e: &Engine, part: &'static str) {
        if self.on {
            let _ = e.weights.ready();
            crate::elog!("generate profile: {part}: {}", crate::weights::fetch_times());
        }
        self.mark(e, part);
    }

    fn report(&self) -> String {
        let p: Vec<String> = self.parts.iter().map(|(n, ms)| format!("{n} {ms:.0} ms")).collect();
        p.join(", ")
    }
}

/// A generation's time by part, logged when `PIXELAGO_GEN_PROFILE` is set (a development measure: each part waits for
/// the GPU, which a run without it does not): the layers, the head with its logits' copy to the host, the sampling,
/// the next token's embedding; the first lap (the prompt) apart.
struct Profile {
    on: bool,
    t: std::time::Instant,
    ms: [f64; 4],
    /// the layers' time to queue their work, before waiting for the GPU
    queue: f64,
    /// (PIXELAGO_GEN_PROFILE=nolora: the generated tokens without the LoRA, to time what it costs; not the answer)
    no_lora: bool,
    first: f64,
    /// what came before the prompt (`Setup`)
    setup: String,
    laps: usize,
    /// the steps after the prompt, the draft tokens they checked, and those that stood
    steps: usize,
    drafted: usize,
    kept: usize,
    streams: bool,
    held: usize,
    all: usize,
}

impl Profile {
    fn new(streams: bool, held: usize, all: usize) -> Self {
        Profile {
            on: std::env::var_os("PIXELAGO_GEN_PROFILE").is_some(),
            t: std::time::Instant::now(),
            ms: [0.0; 4],
            queue: 0.0,
            no_lora: std::env::var("PIXELAGO_GEN_PROFILE").is_ok_and(|v| v == "nolora"),
            first: 0.0,
            setup: String::new(),
            laps: 0,
            steps: 0,
            drafted: 0,
            kept: 0,
            streams,
            held,
            all,
        }
    }

    fn lap(&mut self, e: &Engine, part: usize) {
        if !self.on {
            return;
        }
        let queued = self.t.elapsed().as_secs_f64() * 1e3;
        let _ = e.dev.synchronize();
        let ms = self.t.elapsed().as_secs_f64() * 1e3;
        if part == 0 && self.laps > 0 {
            self.queue += queued;
        }
        self.t = std::time::Instant::now();
        if self.laps == 0 {
            self.first += ms;
            if part == 2 {
                self.laps = 1;
            }
        } else {
            self.ms[part] += ms;
            if part == 2 {
                self.laps += 1;
            }
        }
    }

    fn drafted(&mut self, drafted: usize, kept: usize) {
        if self.laps > 0 {
            self.steps += 1;
            self.drafted += drafted;
            self.kept += kept;
        }
    }

    fn report(&self, tokens: usize) {
        if !self.on {
            return;
        }
        let n = self.laps.saturating_sub(1).max(1) as f64;
        let [l, h, s, x] = self.ms.map(|m| m / n);
        crate::elog!(
            "generate profile: {tokens} tokens in {} steps after the prompt ({:.2} a step; {} of {} draft tokens kept); before the prompt {}; prompt {:.0} ms; a step {:.1} ms: layers {l:.1} (queued in {:.1}), head {h:.1}, sampling {s:.1}, embedding and draft {x:.1}; the encoder {} ({} of its {} layer weights held)",
            self.steps,
            tokens.saturating_sub(1) as f64 / self.steps.max(1) as f64,
            self.kept,
            self.drafted,
            self.setup,
            self.first,
            l + h + s + x,
            self.queue / n,
            if self.streams { "streams" } else { "is resident" },
            self.held,
            self.all
        );
    }
}

impl TextEncoder {
    fn head(&self, e: &Engine) -> Result<&Head> {
        if let Some(h) = self.head.get() {
            return Ok(h);
        }
        let norm = small(e, &self.ck, &format!("{}norm.weight", self.pre))?;
        let lin = Linear::load(
            e,
            &self.ck,
            "lm_head",
            if self.res.parked() {
                Residency::Park
            } else {
                Residency::Load
            },
            &crate::models::linear::ALL,
            Product::F32,
            "the Qwen3 language model's head",
        )?;
        lin.expect(lin.dims()[0], self.d, "lm_head")?;
        let _ = self.head.set(Head { norm, lin });
        Ok(self.head.get().expect("set above"))
    }

    /// The text of generated tokens (special tokens left out).
    pub fn text_of(&self, ids: &[u32]) -> Result<String> {
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("text encoder: loaded without a tokenizer".into()))?;
        tok.decode(ids, true)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))
    }

    /// A conversation's tokens in the model's chat template (ChatML): the system turn, the user's, and the assistant's
    /// opened.
    pub fn chat_tokens(&self, system: &str, user: &str) -> Result<Vec<u32>> {
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("text encoder: loaded without a tokenizer".into()))?;
        let text = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        );
        let enc = tok
            .encode(text.as_str(), false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// The tokens after `ids` (a prompt in the chat template, with an image pad for each of the pictures `seen`, in
    /// order), sampled as `s` says until the end of the turn or `max` tokens, `lora` applied (if any); `each` sees each
    /// token as it comes (its count so far and the token) and stops the generation by answering false.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        e: &Engine,
        ids: &[u32],
        seen: &[crate::models::qwen3::vision::Seen],
        lora: Option<&Lora>,
        s: &Sampling,
        max: usize,
        each: impl FnMut(usize, u32) -> bool,
    ) -> Result<Generated> {
        self.run(e, ids, seen, lora, s, max, None, |_| {}, each)
    }

    /// The model's next-token logits at each token of `answer` after the prompt `ids` (`look` sees each position's,
    /// the first after the prompt, the last after the answer's last token), run exactly as `generate` runs: a check of
    /// how far a way of running it moves the distribution.
    pub fn score(
        &self,
        e: &Engine,
        ids: &[u32],
        answer: &[u32],
        lora: Option<&Lora>,
        look: impl FnMut(&[f32]),
    ) -> Result<()> {
        let s = Sampling {
            greedy: true,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence: 0.0,
            seed: 0,
        };
        self.run(e, ids, &[], lora, &s, answer.len() + 1, Some(answer), look, |_, _| true)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        e: &Engine,
        ids: &[u32],
        seen: &[crate::models::qwen3::vision::Seen],
        lora: Option<&Lora>,
        s: &Sampling,
        max: usize,
        force: Option<&[u32]>,
        mut look: impl FnMut(&[f32]),
        mut each: impl FnMut(usize, u32) -> bool,
    ) -> Result<Generated> {
        ensure!(!ids.is_empty(), "generate: no prompt");
        ensure!(max > 0, "generate: no tokens to generate");
        let n = self.layers.len();
        let mut setup = Setup::new(e);
        if setup.on {
            let _ = crate::weights::fetch_times();
        }
        let head = self.head(e)?;
        setup.mark(e, "head opened");
        // the prompt's rows: its embeddings, or with pictures their tokens in place of their pads (and their angles)
        let (mut x, pics, delta) = if seen.is_empty() {
            (embed(e, &self.ck, &self.pre, ids, self.d)?, None, 0.0)
        } else {
            let (p, _, delta) = self.picture_rows(e, ids, seen)?;
            (p.x.clone(), Some(p), delta)
        };
        let rows = x.shape.dims2("prompt rows")?[0];
        let cap = rows + max;
        let mut c = Cache::new(e, n, self.kv_heads, cap, delta)?;
        setup.mark(e, "prompt rows and cache");
        // what fits held on the GPU for the whole generation: the head and the LoRA (its own weights, parked: always
        // held), then the layers in order while the encoder streams (the prompt's temporaries kept room for: its rows
        // through the widest linear, a few times over)
        // (a merged LoRA reads its own copy of the layers: neither theirs nor its side products' are held)
        let merged = lora.is_some_and(|lo| lo.merged.is_some());
        let mut own = vec![head.lin.weights()];
        if let Some(lo) = lora.filter(|_| !merged) {
            own.extend((0..n).map(|l| lo.weights_of(l)));
        }
        let layers = if merged {
            Vec::new()
        } else {
            self.layers
                .iter()
                .map(|l| l.lin.iter().flat_map(Linear::weights).collect())
                .collect()
        };
        let widest = self.layers[0].lin[4].dims()[0].max(self.d);
        let reserve = (rows * widest * 4 * 8) as u64 + (256 << 20);
        let hold = crate::models::qwen35::lm::hold_groups;
        let need = head.lin.weights().len() + lora.filter(|_| !merged).map_or(0, |lo| 14 * lo.layers.len());
        let mut own_held = hold(e, true, own.clone(), reserve)?;
        if own_held.count() < need && self.res.parked() && !self.res.streams() && !merged {
            drop(own_held);
            // (the head and the LoRA find no room beside the resident encoder, as on a small card: it streams from
            // here on, and its caller may make it resident again once what the generation used is freed)
            self.evict(e)?;
            own_held = hold(e, true, own, reserve)?;
        }
        ensure!(
            own_held.count() == need,
            "generate: the language model's head and LoRA do not fit on the GPU"
        );
        setup.fetched(e, "head and LoRA held");
        let all_layers: usize = self
            .layers
            .iter()
            .map(|l| l.lin.iter().flat_map(Linear::weights).count())
            .sum();
        let _held = (own_held, hold(e, self.res.streams(), layers, reserve)?);
        setup.fetched(e, "layers held");
        let mut prof = Profile::new(self.res.streams(), _held.1.count(), all_layers);
        prof.setup = setup.report();
        let mut rng = Rng(s.seed);
        let mut out = Vec::new();
        let mut pics = pics;
        let lo = if prof.no_lora { None } else { lora };
        // (each step after the prompt through a captured graph, when the encoder is resident or the LoRA merged: one
        // launch for its ~1,200 kernels; one graph for each number of rows, None until the first such step, and for
        // good if the capture fails)
        let graphs = (merged || !self.res.streams()) && std::env::var_os("PIXELAGO_NO_GRAPH").is_none();
        let mut decode: Vec<Option<Option<Decode>>> = (0..=DRAFT).map(|_| None).collect();
        // (each step checks a draft of the tokens after its own, read from the text so far: up to DRAFT more rows,
        // which cost little more than the one, the GEMVs reading each weight once for all; PIXELAGO_NO_DRAFT runs a
        // token a step, to compare)
        let drafting =
            std::env::var_os("PIXELAGO_NO_DRAFT").is_none() && (merged || lo.is_none_or(|l| l.groups_fit(1 + DRAFT)));
        let mut text: Vec<u32> = ids.to_vec();
        let mut next: Vec<u32> = Vec::new();
        let vocab = head.lin.dims()[0];
        loop {
            let first = pics.is_some() || c.pos == 0;
            // the step's rows: the token sampled last, then its draft
            if !first {
                let room = (c.cap - c.pos - 1).min(max - out.len());
                if drafting {
                    next.extend(draft(&text, DRAFT.min(room)));
                }
                x = embed(e, &self.ck, &self.pre, &next, self.d)?;
            }
            let rows = if first { 1 } else { next.len() };
            prof.lap(e, 3);
            let at = c.pos;
            if !first && graphs && decode[rows - 1].is_none() {
                decode[rows - 1] = Some(Decode::capture(self, e, &mut c, lo, head, rows).ok());
            }
            let logits = match decode[rows - 1].as_ref().and_then(Option::as_ref).filter(|_| !first) {
                Some(d) => {
                    d.launch(e, &x, c.pos)?;
                    prof.lap(e, 0);
                    let l = d.logits.to_f32()?;
                    prof.lap(e, 1);
                    l
                }
                None => {
                    let mut h = self.step(e, &mut c, &x, lo, pics.take().as_ref(), None)?;
                    if first {
                        h = h.slice0(h.shape.dims2("hidden states")?[0] - 1, 1)?;
                    }
                    prof.lap(e, 0);
                    let h = ops::rms_norm(e, &h, Some(&head.norm), EPS)?;
                    let l = head.lin.mm_few(e, &h)?.to_f32()?;
                    prof.lap(e, 1);
                    l
                }
            };
            // each row's next token, sampled in order (the draws a token at a time would take): the draft's tokens
            // stand while each is the one sampled before it; the cache keeps the rows up to the first that does not
            let mut used = 0;
            let mut last = 0;
            for r in 0..rows {
                let l = &logits[r * vocab..(r + 1) * vocab];
                look(l);
                let t = match force {
                    Some(f) => f.get(out.len()).copied().unwrap_or(STOPS[0]),
                    None => sample(l, s, &mut rng),
                };
                used = r + 1;
                if STOPS.contains(&t) {
                    prof.lap(e, 2);
                    prof.report(out.len());
                    return Ok(Generated {
                        ids: out,
                        finished: true,
                    });
                }
                out.push(t);
                text.push(t);
                if !each(out.len(), t) || out.len() >= max {
                    prof.lap(e, 2);
                    prof.report(out.len());
                    return Ok(Generated {
                        ids: out,
                        finished: false,
                    });
                }
                last = t;
                if next.get(r + 1) != Some(&t) {
                    break;
                }
            }
            if !first {
                c.pos = at + used;
            }
            prof.drafted(rows - 1, used - 1);
            prof.lap(e, 2);
            next.clear();
            next.push(last);
        }
    }

    /// The logits [vocab] of the token after `ids` (all run at once), `lora` applied (if any): a check's view of the
    /// model's next-token distribution.
    pub fn next_logits(&self, e: &Engine, ids: &[u32], lora: Option<&Lora>) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "next_logits: no tokens");
        let n = self.layers.len();
        let head = self.head(e)?;
        let mut own = vec![head.lin.weights()];
        if let Some(lo) = lora {
            own.extend((0..n).map(|l| lo.weights_of(l)));
        }
        let _held = crate::models::qwen35::lm::hold_groups(e, true, own, 0)?;
        let mut c = Cache::new(e, n, self.kv_heads, ids.len(), 0.0)?;
        let x = embed(e, &self.ck, &self.pre, ids, self.d)?;
        let h = self.step(e, &mut c, &x, lora, None, None)?.slice0(ids.len() - 1, 1)?;
        head.lin
            .mm_few(e, &ops::rms_norm(e, &h, Some(&head.norm), EPS)?)?
            .to_f32()
    }

    /// The rows `x` [t, d] through the layers from the cache's position (a prompt from 0, or a decoding step's rows
    /// after it: a token and the draft checked with it, each row seeing those before it), their keys and values added
    /// to the cache; answers their hidden states [t, d] (before the final norm). A prompt with pictures (`pics`: its
    /// rows' angles and the pictures' deepstack rows) runs from 0.
    fn step(
        &self,
        e: &Engine,
        c: &mut Cache,
        x: &Tensor,
        lora: Option<&Lora>,
        pics: Option<&crate::models::qwen3::te::Pictures>,
        dpos: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [t, _] = x.shape.dims2("generate rows")?;
        ensure!(
            c.pos + t <= c.cap,
            "generate: {} rows past a cache of {}",
            c.pos + t,
            c.cap
        );
        ensure!(pics.is_none() || c.pos == 0, "generate: images only in the prompt");
        let (heads, kvh) = (self.heads, self.kv_heads);
        let all: Vec<Weight> = self
            .layers
            .iter()
            .flat_map(|l| l.lin.iter().flat_map(Linear::weights))
            .collect();
        let merged = lora.and_then(|lo| lo.merged.as_ref());
        let _pass = match merged {
            Some(_) => None,
            None => self.res.stream(&e.weights, all)?,
        };
        let stream = _pass.is_some();
        let bf = c.bf16();
        let (rope, rope_bf) = (dev.function(&QWEN3, "rope_at")?, dev.function(&QWEN3, "rope_at_bf")?);
        // rows [t, h * HD] into [h][orows][HD] at row o0 (rotated at positions pos0.. when `rot`)
        let place = |src: &Tensor, h: usize, rot: bool, o: &Tensor, orows: usize, o0: usize| -> Result<()> {
            let (xp, ip, op) = (src.ptr(), self.invf.ptr(), o.ptr());
            let (ti, hi, di, ri, p0, ori, o0i) = (
                t as i32,
                h as i32,
                HD as i32,
                rot as i32,
                (c.pos as f32 + c.delta) as i32,
                orows as i32,
                o0 as i32,
            );
            launch(
                dev,
                if o.dt == DType::BF16 { &rope_bf } else { &rope },
                (t as u32, h as u32, 1),
                (HD / 2) as u32,
                0,
                &mut [
                    arg(&xp),
                    arg(&ip),
                    arg(&op),
                    arg(&ti),
                    arg(&hi),
                    arg(&di),
                    arg(&ri),
                    arg(&p0),
                    arg(&ori),
                    arg(&o0i),
                ],
            )
        };
        // `place` for rows whose position is on the GPU (`d`: row r at d + r), there in the cache (`at_pos`) or at
        // row r
        let (rope_d, rope_d_bf) = (
            dev.function(&QWEN3, "rope_at_d")?,
            dev.function(&QWEN3, "rope_at_d_bf")?,
        );
        let place_d = |src: &Tensor, h: usize, rot: bool, o: &Tensor, orows: usize, at_pos: bool, d: &Tensor| {
            let (xp, ip, op, dp) = (src.ptr(), self.invf.ptr(), o.ptr(), d.ptr());
            let (hi, di, ri, oi, ai) = (h as i32, HD as i32, rot as i32, orows as i32, at_pos as i32);
            launch(
                dev,
                if o.dt == DType::BF16 { &rope_d_bf } else { &rope_d },
                (t as u32, h as u32, 1),
                (HD / 2) as u32,
                0,
                &mut [
                    arg(&xp),
                    arg(&ip),
                    arg(&op),
                    arg(&hi),
                    arg(&di),
                    arg(&ri),
                    arg(&dp),
                    arg(&c.delta),
                    arg(&oi),
                    arg(&ai),
                ],
            )
        };
        // a decoding step's rows with a LoRA: its side products added a group at a time (`Lora::add_group`), after
        // the projections
        let decoding = t == 1 || c.pos > 0;
        let grouped = decoding && merged.is_none() && lora.is_some_and(|lo| lo.groups_fit(t));
        let group = |l: usize, members: &[usize], x: &Tensor, ys: &[&Tensor]| -> Result<()> {
            match lora {
                Some(lo) if grouped => lo.add_group(e, l, members, x, ys),
                _ => Ok(()),
            }
        };
        // a projection's product: the merged copy's, or the layer's with the LoRA's added (unless grouped)
        let lin = |l: usize, i: usize, x: &Tensor| -> Result<Tensor> {
            if let Some(m) = merged {
                return merged_mm(e, &m[l][i], x);
            }
            let y = self.layers[l].lin[i].mm_few(e, x)?;
            if let Some(lo) = lora.filter(|_| !grouped) {
                let (a, b, sc) = &lo.layers[l][i];
                axpy(e, &y, &b.mm(e, &a.mm(e, x)?)?, *sc)?;
            }
            Ok(y)
        };
        // a prompt with pictures: rows [t, h * HD] to [h][t][HD], rotated by each row's own angles
        let rope_tab = dev.function(&crate::models::qwen3::vision::QWEN3VL, "vl_rope_heads")?;
        let place_pics = |src: &Tensor, h: usize, rot: bool, o: &Tensor, ang: &Tensor| -> Result<()> {
            let (xp, ap, op, ti, hi, di, ri) =
                (src.ptr(), ang.ptr(), o.ptr(), t as i32, h as i32, HD as i32, rot as i32);
            launch(
                dev,
                &rope_tab,
                (t as u32, h as u32, 1),
                (HD / 2) as u32,
                0,
                &mut [arg(&xp), arg(&ap), arg(&op), arg(&ti), arg(&hi), arg(&di), arg(&ri)],
            )
        };
        let mut x = x.clone();
        for (l, layer) in self.layers.iter().enumerate() {
            let h = ops::rms_norm(e, &x, Some(&layer.in_norm), EPS)?;
            let (q, k, v) = (lin(l, 0, &h)?, lin(l, 1, &h)?, lin(l, 2, &h)?);
            group(l, &[0, 1, 2], &h, &[&q, &k, &v])?;
            let q = ops::rms_norm(e, &q.reshape([t * heads, HD])?, Some(&layer.q_norm), EPS)?;
            let k = ops::rms_norm(e, &k.reshape([t * kvh, HD])?, Some(&layer.k_norm), EPS)?;
            let a = Tensor::alloc(dev, DType::F32, [t, heads * HD])?;
            if let Some(d) = dpos {
                place_d(&k, kvh, true, &c.k[l], c.cap, true, d)?;
                place_d(&v, kvh, false, &c.v[l], c.cap, true, d)?;
                let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
                place_d(&q, heads, true, &qh, t, false, d)?;
                self.attend(e, &qh, &c.k[l], &c.v[l], &a, c.pos + 1, c.cap, Some(d))?;
            } else if decoding {
                place(&k, kvh, true, &c.k[l], c.cap, c.pos)?;
                place(&v, kvh, false, &c.v[l], c.cap, c.pos)?;
                let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
                place(&q, heads, true, &qh, t, 0)?;
                self.attend(e, &qh, &c.k[l], &c.v[l], &a, c.pos + 1, c.cap, None)?;
            } else {
                let qh = Tensor::alloc(dev, DType::F32, [heads, t, HD])?;
                let kh = Tensor::alloc(dev, DType::F32, [kvh, t, HD])?;
                let vh = Tensor::alloc(dev, DType::F32, [kvh, t, HD])?;
                match pics {
                    Some(p) => {
                        place_pics(&q, heads, true, &qh, &p.ang)?;
                        place_pics(&k, kvh, true, &kh, &p.ang)?;
                        place_pics(&v, kvh, false, &vh, &p.ang)?;
                    }
                    None => {
                        place(&q, heads, true, &qh, t, 0)?;
                        place(&k, kvh, true, &kh, t, 0)?;
                        place(&v, kvh, false, &vh, t, 0)?;
                    }
                }
                let opts = AttnOpts {
                    scale: 1.0 / (HD as f32).sqrt(),
                    kv_group: heads / kvh,
                    causal: true,
                    int8: false,
                    int8_pv: false,
                    keys: None,
                };
                ops::attention_into(e, &qh, &kh, &vh, &a, OutLayout::rows(heads, HD), opts)?;
                let f = dev.function(&QWEN3, if bf { "to_cache_bf" } else { "to_cache" })?;
                for (src, dst) in [(&kh, &c.k[l]), (&vh, &c.v[l])] {
                    let (sp, dp, ti, di, ci, oi) = (src.ptr(), dst.ptr(), t as i32, HD as i32, c.cap as i32, 0i32);
                    launch(
                        dev,
                        &f,
                        (t as u32, kvh as u32, 1),
                        HD as u32,
                        0,
                        &mut [arg(&sp), arg(&dp), arg(&ti), arg(&di), arg(&ci), arg(&oi)],
                    )?;
                }
            }
            let o = lin(l, 3, &a)?;
            group(l, &[3], &a, &[&o])?;
            x = ops::add(e, &x, &o)?;
            let h = ops::rms_norm(e, &x, Some(&layer.post_norm), EPS)?;
            let (g, up) = (lin(l, 4, &h)?, lin(l, 5, &h)?);
            group(l, &[4, 5], &h, &[&g, &up])?;
            let down = if lora.is_none() && !decoding {
                layer.lin[6].mm_step(e, &g, Step::SwiGlu { up: &up })?
            } else {
                let act = ops::mul(e, &ops::silu(e, &g)?, &up)?;
                let down = lin(l, 6, &act)?;
                group(l, &[6], &act, &[&down])?;
                down
            };
            x = ops::add(e, &x, &down)?;
            // the pictures' deepstack rows, after the first layers, at their tokens
            if let Some(p) = pics {
                for (start, ds) in &p.spans {
                    if let Some(rows) = ds.get(l) {
                        let n = rows.shape.dims2("deepstack rows")?[0];
                        let v = x.slice0(*start, n)?;
                        ops::copy_cols(e, &ops::add(e, &v, rows)?, &v, 0)?;
                    }
                }
            }
            if stream {
                for w in layer.lin.iter().flat_map(Linear::weights) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        c.pos += t;
        Ok(x)
    }

    /// A decoding step's query rows' attention (q [heads, rows, 128]) over the caches, row r over their first `len`
    /// + r rows, into `o` [rows, heads * 128]: chunks of 64 keys each, then combined.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        e: &Engine,
        q: &Tensor,
        kc: &Tensor,
        vc: &Tensor,
        o: &Tensor,
        len: usize,
        cap: usize,
        dpos: Option<&Tensor>,
    ) -> Result<()> {
        let dev = &e.dev;
        let (heads, g) = (self.heads, self.heads / self.kv_heads);
        let rows = q.shape.dims3("decoding queries")?[1];
        // (the position on the GPU: chunks for the whole cache, those past the rows empty)
        let chunks = if dpos.is_some() { cap } else { len + rows - 1 }.div_ceil(64);
        let part = Tensor::alloc(dev, DType::F32, [rows, heads, chunks, HD + 2])?;
        let (qp, kp, vp, pp, op) = (q.ptr(), kc.ptr(), vc.ptr(), part.ptr(), o.ptr());
        let (gi, sc, li, ci, ch) = (
            g as i32,
            1.0 / (HD as f32).sqrt(),
            len as i32,
            cap as i32,
            chunks as i32,
        );
        let dp = dpos.map_or(0, |d| d.ptr());
        launch(
            dev,
            &dev.function(
                &QWEN3,
                match (dpos.is_some(), kc.dt == DType::BF16) {
                    (true, true) => "q3_attn_dec_d_bf",
                    (true, false) => "q3_attn_dec_d",
                    (false, true) => "q3_attn_dec_bf",
                    (false, false) => "q3_attn_dec",
                },
            )?,
            (heads as u32, chunks as u32, rows as u32),
            128,
            0,
            &mut [
                arg(&qp),
                arg(&kp),
                arg(&vp),
                arg(&pp),
                arg(&gi),
                arg(&sc),
                if dpos.is_some() { arg(&dp) } else { arg(&li) },
                arg(&ci),
            ],
        )?;
        launch(
            dev,
            &dev.function(&QWEN3, "q3_attn_comb")?,
            (heads as u32, rows as u32, 1),
            128,
            0,
            &mut [arg(&pp), arg(&op), arg(&ch)],
        )
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use cudarc::driver::sys;

    /// The GPU time (µs) of one `f`, from `reps` of it captured as one graph and replayed (as a decoding step runs).
    fn graph_us(e: &Engine, reps: usize, f: &dyn Fn(usize) -> Result<()>) -> f64 {
        let dev = &e.dev;
        f(0).unwrap();
        dev.synchronize().unwrap();
        let st = dev.cu_stream();
        unsafe {
            assert_eq!(
                sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                sys::CUresult::CUDA_SUCCESS
            );
        }
        for i in 0..reps {
            f(i).unwrap();
        }
        let mut g = std::ptr::null_mut();
        let mut x = std::ptr::null_mut();
        unsafe {
            assert_eq!(sys::cuStreamEndCapture(st, &mut g), sys::CUresult::CUDA_SUCCESS);
            assert_eq!(
                sys::cuGraphInstantiateWithFlags(&mut x, g, 0),
                sys::CUresult::CUDA_SUCCESS
            );
            sys::cuGraphLaunch(x, st);
        }
        dev.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..5 {
            unsafe { sys::cuGraphLaunch(x, st) };
        }
        dev.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / (5 * reps) as f64;
        unsafe {
            sys::cuGraphExecDestroy(x);
            sys::cuGraphDestroy(g);
        }
        us
    }

    /// The side products of a whole decoding step's LoRA (every layer's four groups, each projection's A and B in
    /// buffers of their own: nothing read from the cache), the narrow and the wide kernels, and how far apart their
    /// answers are (development measure: `cargo test --release lora_group_times -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn lora_group_times() {
        let Some(e) = crate::testing::engine() else { return };
        let dev = &e.dev;
        let (d, ff, rank) = (4096usize, 12288usize, 128usize);
        let ins = [d, d, d, d, d, d, ff];
        let outs = [d, 1024, 1024, d, ff, ff, d];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: usize, amp: f32| -> Tensor {
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * amp
                })
                .collect();
            Tensor::from_f32(dev, [n], &v).unwrap()
        };
        let bf = |t: Tensor| ops::cast(&e, &t, DType::BF16).unwrap();
        let layers: Vec<Vec<(Tensor, Tensor)>> = (0..36)
            .map(|_| {
                (0..7)
                    .map(|i| (bf(rnd(rank * ins[i], 0.05)), bf(rnd(outs[i] * rank, 0.05))))
                    .collect()
            })
            .collect();
        let (xd, xf) = (rnd(d, 2.0), rnd(ff, 2.0));
        let ys: Vec<Tensor> = (0..7)
            .map(|i| Tensor::zeros(dev, DType::F32, [outs[i]]).unwrap())
            .collect();
        let run = |l: usize, wide: bool| -> Result<()> {
            for members in [&[0usize, 1, 2][..], &[3], &[4, 5], &[6]] {
                let (mut a, mut b) = ([0u64; 3], [0u64; 3]);
                for (j, &i) in members.iter().enumerate() {
                    a[j] = layers[l][i].0.ptr();
                    b[j] = layers[l][i].1.ptr();
                }
                let y: Vec<u64> = (0..3).map(|j| members.get(j).map_or(0, |&i| ys[i].ptr())).collect();
                let n: Vec<i32> = (0..3).map(|j| members.get(j).map_or(0, |&i| outs[i] as i32)).collect();
                let k = ins[members[0]];
                let x = if k == d { &xd } else { &xf };
                group_launch(&e, wide, x, &a, &b, &y, &n, &[0.25; 3], members.len(), rank, k, 1)?;
            }
            Ok(())
        };
        // (what a layer adds to the outputs)
        let answer = |wide: bool| -> Vec<Vec<f32>> {
            let before: Vec<Vec<f32>> = ys.iter().map(|y| y.to_f32().unwrap()).collect();
            run(0, wide).unwrap();
            ys.iter()
                .zip(before)
                .map(|(y, b)| y.to_f32().unwrap().iter().zip(b).map(|(a, b)| a - b).collect())
                .collect()
        };
        let (narrow, wide) = (answer(false), answer(true));
        for i in 0..7 {
            let top = narrow[i].iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = narrow[i]
                .iter()
                .zip(&wide[i])
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("projection {i}: largest |y| {top:.4}, the kernels {diff:.2e} apart");
            assert!(diff <= top * 1e-5, "the wide kernels' answer differs");
        }
        let bytes: usize = (0..7).map(|i| rank * (ins[i] + outs[i]) * 2).sum();
        for wide in [false, true] {
            let us = graph_us(&e, 36, &|l| run(l, wide));
            eprintln!(
                "{}: {:.2} ms a token, {:.0} GB/s",
                if wide { "wide" } else { "narrow" },
                us * 36.0 / 1e3,
                bytes as f64 / us / 1e3
            );
        }
    }

    /// What a decoding step's int8 linears cost for several rows at once (a draft's tokens checked in one pass), per
    /// layer's four shapes, against one row (`cargo test --release int8_rows_times -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn int8_rows_times() {
        let Some(e) = crate::testing::engine() else { return };
        let dev = &e.dev;
        let (d, ff) = (4096, 12288);
        let mut base = 0.0;
        for rows in [1usize, 2, 3, 4, 5, 6, 8] {
            let mut total = 0.0;
            for (n, k, per) in [(d, d, 2.0), (1024, d, 2.0), (ff, d, 2.0), (d, ff, 1.0)] {
                let w: Vec<Tensor> = (0..36)
                    .map(|_| Tensor::alloc(dev, DType::I8, [n, k]).unwrap())
                    .collect();
                let s = Tensor::alloc(dev, DType::F32, [n]).unwrap();
                let x = Tensor::alloc(dev, DType::F32, [rows, k]).unwrap();
                let us = graph_us(&e, 100, &|i| {
                    let xr = crate::models::qwen35::lm::rot256(&e, &x)?;
                    crate::models::qwen35::lm::int8_rows(&e, &xr, w[i % 36].ptr(), s.ptr(), n, k).map(|_| ())
                });
                total += us * per * 36.0;
            }
            if rows == 1 {
                base = total;
            }
            eprintln!(
                "{rows} rows: {:.2} ms a step ({:.2} x one row)",
                total / 1e3,
                total / base
            );
        }
    }

    /// The decoding step's ops, each timed alone at the 8B text encoder's sizes (development measure: `cargo test
    /// --release decode_op_times -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn decode_op_times() {
        let Some(e) = crate::testing::engine() else { return };
        let dev = &e.dev;
        let reps = 200;
        let (d, ff, heads, kvh, rank, len, cap): (usize, usize, usize, usize, usize, usize, usize) =
            (4096, 12288, 32, 8, 128, 2500, 3500);
        let mut rows: Vec<(String, f64, f64)> = vec![];
        let mut add = |name: &str, us: f64, per_token: f64| rows.push((name.into(), us, per_token));
        for (n, k, per) in [(d, d, 2.0), (1024, d, 2.0), (ff, d, 2.0), (d, ff, 1.0)] {
            // (a weight a layer, so none is read from the cache)
            let w: Vec<Tensor> = (0..36)
                .map(|_| Tensor::alloc(dev, DType::I8, [n, k]).unwrap())
                .collect();
            let s = Tensor::alloc(dev, DType::F32, [n]).unwrap();
            let x = Tensor::alloc(dev, DType::F32, [1, k]).unwrap();
            let us = graph_us(&e, reps, &|i| {
                let xr = crate::models::qwen35::lm::rot256(&e, &x)?;
                crate::models::qwen35::lm::int8_rows(&e, &xr, w[i % 36].ptr(), s.ptr(), n, k).map(|_| ())
            });
            let gbs = (n * k) as f64 / us / 1e3;
            add(&format!("int8 {n} x {k} (with rotation) {gbs:.0} GB/s"), us, per * 36.0);
            let us = graph_us(&e, reps, &|_| crate::models::qwen35::lm::rot256(&e, &x).map(|_| ()));
            add(&format!("  of it the rotation of {k}"), us, 0.0);
        }
        let x = Tensor::alloc(dev, DType::F32, [1, d]).unwrap();
        let nw = Tensor::alloc(dev, DType::F32, [d]).unwrap();
        add(
            "rms norm 4096",
            graph_us(&e, reps, &|_| ops::rms_norm(&e, &x, Some(&nw), EPS).map(|_| ())),
            2.0 * 36.0,
        );
        let qk = Tensor::alloc(dev, DType::F32, [heads, 128]).unwrap();
        let hw = Tensor::alloc(dev, DType::F32, [128]).unwrap();
        add(
            "rms norm q heads",
            graph_us(&e, reps, &|_| ops::rms_norm(&e, &qk, Some(&hw), EPS).map(|_| ())),
            2.0 * 36.0,
        );
        add(
            "add 4096",
            graph_us(&e, reps, &|_| ops::add(&e, &x, &x).map(|_| ())),
            2.0 * 36.0,
        );
        let g = Tensor::alloc(dev, DType::F32, [1, ff]).unwrap();
        add(
            "silu and mul 12288",
            graph_us(&e, reps, &|_| ops::mul(&e, &ops::silu(&e, &g)?, &g).map(|_| ())),
            36.0,
        );
        // attention: one query over `len` of a cache `cap` long
        let kcs: Vec<Tensor> = (0..36)
            .map(|_| Tensor::alloc(dev, DType::F32, [kvh, cap, 128]).unwrap())
            .collect();
        let q = Tensor::alloc(dev, DType::F32, [heads, 1, 128]).unwrap();
        let o = Tensor::alloc(dev, DType::F32, [1, heads * 128]).unwrap();
        let att = |i: usize, chunks: usize| {
            let part = Tensor::alloc(dev, DType::F32, [heads, chunks, 130])?;
            let (qp, kp, pp, op) = (q.ptr(), kcs[i % 36].ptr(), part.ptr(), o.ptr());
            let (gi, sc, li, ci, ch) = (4i32, 0.088f32, len as i32, cap as i32, chunks as i32);
            launch(
                dev,
                &dev.function(&QWEN3, "q3_attn_dec")?,
                (heads as u32, chunks as u32, 1),
                128,
                0,
                &mut [
                    arg(&qp),
                    arg(&kp),
                    arg(&kp),
                    arg(&pp),
                    arg(&gi),
                    arg(&sc),
                    arg(&li),
                    arg(&ci),
                ],
            )?;
            launch(
                dev,
                &dev.function(&QWEN3, "q3_attn_comb")?,
                (heads as u32, 1, 1),
                128,
                0,
                &mut [arg(&pp), arg(&op), arg(&ch)],
            )
        };
        add(
            &format!("attention over {len}"),
            graph_us(&e, reps, &|i| att(i, len.div_ceil(64))),
            36.0,
        );
        add(
            &format!("  the same, a grid for {cap}"),
            graph_us(&e, reps, &|i| att(i, cap.div_ceil(64))),
            0.0,
        );
        // a LoRA group of three
        let aa: Vec<Tensor> = (0..36)
            .map(|_| Tensor::alloc(dev, DType::BF16, [rank, d]).unwrap())
            .collect();
        let bb: Vec<Tensor> = (0..36)
            .map(|_| Tensor::alloc(dev, DType::BF16, [d, rank]).unwrap())
            .collect();
        let y = Tensor::alloc(dev, DType::F32, [d]).unwrap();
        let lora = |i: usize, gn: u32, k: usize, n: usize| {
            let t = Tensor::alloc(dev, DType::F32, [3 * rank])?;
            let (xp, ap, tp, bp, yp) = (x.ptr(), aa[i % 36].ptr(), t.ptr(), bb[i % 36].ptr(), y.ptr());
            let (ki, ri, ni, s) = (k as i32, rank as i32, n as i32, 1f32);
            launch(
                dev,
                &dev.function(&QWEN3, "lora_down")?,
                (rank as u32, gn, 1),
                256,
                0,
                &mut [arg(&xp), arg(&ap), arg(&ap), arg(&ap), arg(&tp), arg(&ki), arg(&ri)],
            )?;
            launch(
                dev,
                &dev.function(&QWEN3, "lora_up")?,
                ((n as u32).div_ceil(8), gn, 1),
                256,
                0,
                &mut [
                    arg(&tp),
                    arg(&bp),
                    arg(&bp),
                    arg(&bp),
                    arg(&yp),
                    arg(&yp),
                    arg(&yp),
                    arg(&ni),
                    arg(&ni),
                    arg(&ni),
                    arg(&s),
                    arg(&s),
                    arg(&s),
                    arg(&ri),
                ],
            )
        };
        add(
            "LoRA group of 3 (4096 in, 4096 out each)",
            graph_us(&e, reps, &|i| lora(i, 3, d, d)),
            36.0 * 2.5,
        );
        add(
            "LoRA one (4096 in, 4096 out)",
            graph_us(&e, reps, &|i| lora(i, 1, d, d)),
            0.0,
        );
        let mut total = 0.0;
        for (name, us, per) in &rows {
            total += us * per;
            eprintln!(
                "{name:<52} {us:>8.1} µs  x{per:<5} = {:>6.2} ms a token",
                us * per / 1e3
            );
        }
        eprintln!("sum {:.2} ms a token", total / 1e3);
    }
}
