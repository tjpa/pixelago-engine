//! LoRAs for the MOSS-Image DiT, merged into the weights: a patched linear's weight becomes W + B A times the LoRA's
//! scale, so sampling costs nothing extra. The merged layers are a copy (the base model is unchanged and its unpatched
//! layers are shared); a new strength is a new merge.
//!
//! Targets: every block's q, k, v (or fused qkv), o, ffn_up_gate and ffn_down, and the text embedder's qkv, proj,
//! ffn_up, ffn_gate and ffn_down. Files: `<target>.lora_A[.weight]` / `.lora_B[.weight]` or `.lora_down.weight` /
//! `.lora_up.weight`, with an optional `<target>.alpha`; the scale is strength * alpha / rank, or strength without
//! alpha (an `alpha` in the file's metadata is not used). Prefixes `diffusion_model.`,
//! `model.diffusion_model.`, `transformer.` and `base_model.model.`, and kohya's `lora_unet_` names, are accepted.
//! Several LoRAs stack (each merges into the result of the last). A control adapter's file (MOSS-Image's colour/depth
//! control) also carries `video_embedder.weight` and `.bias`: they replace the embedder outright (it takes 384
//! channels: the latent's 128 and the control latents' 256).
//!
//! The int8 block weights are stored rotated (each row times the 256-wide Hadamard H) and quantized per row; a LoRA
//! merges in that basis: dequantize, add B (A H), quantize per row again (round half to even, not
//! stochastically).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::ops::{self, Precision};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{OwnedWeight, Weight};

use super::dit::{D, LAYERS, MOSS};

const FFN: usize = 8192;
/// Block linears in the order the forward uses them, with their (out, in) sizes.
pub(crate) const BLOCK: [(&str, usize, usize); 4] = [
    ("qkv", 3 * D, D),
    ("o", D, D),
    ("ffn_up_gate", 2 * FFN, D),
    ("ffn_down", D, FFN),
];
/// Text embedder linears, with their (out, in) sizes.
pub(crate) const TEXT: [(&str, usize, usize); 5] = [
    ("qkv", 3 * D, D),
    ("proj", D, D),
    ("ffn_up", FFN, D),
    ("ffn_gate", FFN, D),
    ("ffn_down", D, FFN),
];

/// A target's LoRA as read from a file: A [r, k], B [n, r] with the scale folded in (several pieces stacked).
pub(crate) struct Patch {
    pub r: usize,
    pub n: usize,
    pub k: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

fn strip(name: &str) -> &str {
    for p in [
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "base_model.model.",
    ] {
        if let Some(s) = name.strip_prefix(p) {
            return s;
        }
    }
    name
}

/// A module a LoRA may name: (module path, target, output row offset, output rows, out, in). A target is the weight
/// it patches; several modules may patch rows of one target (q, k and v of a fused qkv).
pub(crate) type Module = (String, String, usize, usize, usize, usize);

/// Every module a LoRA may name.
fn modules() -> Vec<Module> {
    let mut v = Vec::new();
    for l in 0..LAYERS {
        let t = format!("layers.{l}.proj.qkv");
        for (i, p) in ["q", "k", "v"].iter().enumerate() {
            v.push((format!("layers.{l}.proj.{p}"), t.clone(), i * D, D, 3 * D, D));
        }
        for (name, n, k) in BLOCK {
            v.push((
                format!("layers.{l}.proj.{name}"),
                format!("layers.{l}.proj.{name}"),
                0,
                n,
                n,
                k,
            ));
        }
    }
    for b in 0..2 {
        for (name, n, k) in TEXT {
            let m = format!("text_embedder.blocks.{b}.{name}");
            v.push((m.clone(), m, 0, n, n, k));
        }
    }
    v
}

/// What a LoRA file holds: patches by target (`layers.<l>.proj.<BLOCK name>` or `text_embedder.blocks.<b>.<TEXT
/// name>`), and whole tensors that replace a weight (`video_embedder.weight` and `.bias`), with their shapes.
pub(crate) struct LoraFile {
    pub patches: BTreeMap<String, Patch>,
    pub replace: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

/// The LoRA file at `path` at `strength` (which scales the patches, not the replacements: those are set as they are).
pub(crate) fn read(path: &Path, strength: f32) -> Result<LoraFile> {
    read_modules(
        path,
        strength,
        &modules(),
        &["video_embedder.weight", "video_embedder.bias"],
        "the DiT's blocks and text embedder",
    )
}

/// A LoRA file's patches on `mods` (by target) at `strength`, and its tensors named in `replaceable` (kept whole);
/// any other tensor is refused, the message saying the file may only patch `what`. Names are read with the prefixes
/// `strip` takes off, or as kohya's `lora_unet_` names; A and B as `.lora_A[.default][.weight]` / `.lora_B...` or
/// `.lora_down.weight` / `.lora_up.weight`, with an optional `.alpha`.
pub(crate) fn read_modules(
    path: &Path,
    strength: f32,
    mods: &[Module],
    replaceable: &[&str],
    what: &str,
) -> Result<LoraFile> {
    let ck = Checkpoint::open(path)?;
    let by_path: BTreeMap<&str, usize> = mods.iter().enumerate().map(|(i, m)| (m.0.as_str(), i)).collect();
    let by_kohya: BTreeMap<String, usize> = mods
        .iter()
        .enumerate()
        .map(|(i, m)| (format!("lora_unet_{}", m.0.replace('.', "_")), i))
        .collect();
    let mut pairs: BTreeMap<usize, [Option<String>; 3]> = BTreeMap::new();
    let mut unknown = Vec::new();
    let mut replace = BTreeMap::new();
    for name in ck.tensors.keys() {
        let s = strip(name);
        if replaceable.contains(&s) {
            let info = ck.get(name)?;
            replace.insert(s.to_string(), (info.shape.clone(), ck.read_f32(name)?));
            continue;
        }
        let found = [
            (".lora_A.default.weight", 0),
            (".lora_B.default.weight", 1),
            (".lora_A.weight", 0),
            (".lora_A", 0),
            (".lora_down.weight", 0),
            (".lora_B.weight", 1),
            (".lora_B", 1),
            (".lora_up.weight", 1),
            (".alpha", 2),
        ]
        .iter()
        .find_map(|(suf, slot)| s.strip_suffix(suf).map(|m| (m, *slot)));
        let Some((module, slot)) = found else {
            unknown.push(name.clone());
            continue;
        };
        match by_path.get(module).copied().or_else(|| by_kohya.get(module).copied()) {
            Some(i) => pairs.entry(i).or_default()[slot] = Some(name.clone()),
            None => unknown.push(name.clone()),
        }
    }
    if !unknown.is_empty() {
        let shown: Vec<&str> = unknown.iter().take(4).map(|s| s.as_str()).collect();
        return Err(Error::Checkpoint(format!(
            "{}: {} tensors this engine cannot apply (only LoRA A/B pairs on {what}), e.g. {}",
            path.display(),
            unknown.len(),
            shown.join(", ")
        )));
    }
    let mut out: BTreeMap<String, Patch> = BTreeMap::new();
    for (i, [a_name, b_name, alpha_name]) in pairs {
        let (module, target, row0, rows, n, k) = &mods[i];
        let (Some(a_name), Some(b_name)) = (a_name, b_name) else {
            return Err(Error::Checkpoint(format!(
                "{}: {module} has only one of its A and B",
                path.display()
            )));
        };
        let (a_info, b_info) = (ck.get(&a_name)?, ck.get(&b_name)?);
        ensure!(
            a_info.shape.len() == 2 && a_info.shape[1] == *k,
            "{a_name} is {:?}, expected [r, {k}]",
            a_info.shape
        );
        let r = a_info.shape[0];
        ensure!(
            b_info.shape == [*rows, r],
            "{b_name} is {:?}, expected [{rows}, {r}]",
            b_info.shape
        );
        let alpha = match alpha_name {
            Some(n) => Some(crate::models::linear::scalar(&ck, &n)?),
            None => None,
        };
        let scale = strength * alpha.map_or(1.0, |al| al / r as f32);
        let a = ck.read_f32(&a_name)?;
        let b: Vec<f32> = ck.read_f32(&b_name)?.iter().map(|v| v * scale).collect();
        let h = out.entry(target.clone()).or_insert(Patch {
            r: 0,
            n: *n,
            k: *k,
            a: vec![],
            b: vec![],
        });
        h.add(&a, &b, r, *row0, *rows);
    }
    Ok(LoraFile { patches: out, replace })
}

impl Patch {
    /// Adds a piece of rank r whose B covers output rows `row0..row0 + bn` of n.
    fn add(&mut self, a: &[f32], b: &[f32], r: usize, row0: usize, bn: usize) {
        let r2 = self.r + r;
        let mut nb = vec![0f32; self.n * r2];
        for row in 0..self.n {
            nb[row * r2..row * r2 + self.r].copy_from_slice(&self.b[row * self.r..(row + 1) * self.r]);
        }
        for row in 0..bn {
            nb[(row0 + row) * r2 + self.r..(row0 + row + 1) * r2].copy_from_slice(&b[row * r..(row + 1) * r]);
        }
        self.a.extend_from_slice(a);
        self.b = nb;
        self.r = r2;
    }

    /// B A, F32 [n, k] on the GPU; with A's rows rotated first when `rotate` (the int8 weights' basis).
    pub(crate) fn product(&self, e: &Engine, rotate: bool) -> Result<Tensor> {
        // matmul(x, w) = x w^T: x = B [n, r], w = A^T [k, r]
        let mut at = vec![0f32; self.k * self.r];
        for j in 0..self.r {
            let mut row = self.a[j * self.k..(j + 1) * self.k].to_vec();
            if rotate {
                super::hadamard(&mut row);
            }
            for c in 0..self.k {
                at[c * self.r + j] = row[c];
            }
        }
        let b = Tensor::from_f32(&e.dev, [self.n, self.r], &self.b)?;
        let a = Tensor::from_f32(&e.dev, [self.k, self.r], &at)?;
        ops::matmul(e, &b, &a, Precision::F32)
    }
}

/// An int8 weight (rotated, [n, k], row scales ws) with the patch merged: (int8 weight, row scales).
pub(crate) fn merge_int8(e: &Engine, w: &Tensor, ws: &Tensor, p: &Patch) -> Result<(Tensor, Tensor)> {
    let dev = &e.dev;
    let [n, k] = w.shape.dims2("int8 weight")?;
    ensure!(
        n == p.n && k == p.k,
        "LoRA patch is {} x {}, the weight {n} x {k}",
        p.n,
        p.k
    );
    ensure!(
        w.dt == DType::I8 && ws.dt == DType::F32 && ws.numel() == n,
        "an int8 weight of {:?} with {:?} scales is not one a LoRA merges into",
        w.shape,
        ws.shape
    );
    let f = Tensor::alloc(dev, DType::F32, [n, k])?;
    let kd = dev.function(&MOSS, "moss_deq8")?;
    let (wp, wsp, fp, ki, nn) = (w.ptr(), ws.ptr(), f.ptr(), k as i32, (n * k) as i64);
    launch(
        dev,
        &kd,
        (blocks_for(n * k), 1, 1),
        256,
        0,
        &mut [arg(&wp), arg(&wsp), arg(&fp), arg(&ki), arg(&nn)],
    )?;
    let sum = ops::add(e, &f, &p.product(e, true)?)?;
    let w2 = Tensor::alloc(dev, DType::I8, [n, k])?;
    let ws2 = Tensor::alloc(dev, DType::F32, [n])?;
    let kr = dev.function(&MOSS, "moss_req8")?;
    let (sp, w2p, ws2p) = (sum.ptr(), w2.ptr(), ws2.ptr());
    launch(
        dev,
        &kr,
        (n as u32, 1, 1),
        256,
        0,
        &mut [arg(&sp), arg(&w2p), arg(&ws2p), arg(&ki)],
    )?;
    Ok((w2, ws2))
}

/// An F32 weight [n, k] with the patch merged.
pub(crate) fn merge_f32(e: &Engine, w: &Tensor, p: &Patch) -> Result<Tensor> {
    ops::add(e, w, &p.product(e, false)?)
}

/// A merged int8 weight: on the GPU while a resident model holds it, otherwise parked in the weight store (pinned host
/// memory), from where a streamed model fetches it a block at a time like the base model's parked weights.
///
/// Models share one (a LoRA'd model and its Attention copy, or a further LoRA'd copy that left this layer alone), each
/// with its own residency, so it is on the GPU by holds, as the store's shared base weights are (`WeightStore::hold`):
/// it stays while any resident model holds it, whatever another model that shares it does (is evicted, or streams).
pub struct Merged {
    shape: [usize; 2],
    gpu: Mutex<Option<Tensor>>,
    parked: Mutex<Option<OwnedWeight>>,
    /// resident models holding it on the GPU (`hold`)
    holds: Mutex<u32>,
}

/// The merged weights a resident model holds on the GPU, let go when it is evicted (`Dit::evict`) or dropped. A clone
/// is another model's residency, as `Residence`'s is: it holds none.
#[derive(Default)]
pub(crate) struct Held(pub(crate) Mutex<Vec<std::sync::Arc<Merged>>>);

impl Clone for Held {
    fn clone(&self) -> Held {
        Held::default()
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // (a model dropped while resident: its holds go; a weight no model holds then leaves the GPU with its last
        // model, or when a model that shares it next streams)
        if let Ok(ms) = self.0.get_mut() {
            for m in ms.drain(..) {
                let mut h = m.holds.lock().unwrap();
                *h = h.saturating_sub(1);
            }
        }
    }
}

/// A merged weight as a matmul reads it: its GPU tensor, or its fetched parked copy.
pub(crate) enum MergedOperand {
    Gpu(Tensor),
    Parked(Weight),
}

impl Merged {
    pub(crate) fn new(t: Tensor) -> Result<Merged> {
        let shape = t.shape.dims2("merged weight")?;
        Ok(Merged {
            shape,
            gpu: Mutex::new(Some(t)),
            parked: Mutex::new(None),
            holds: Mutex::new(0),
        })
    }

    /// Keeps the weight on the GPU for a resident model (put there from the parked copy if it is not), until `unhold`.
    pub(crate) fn hold(&self, e: &Engine) -> Result<()> {
        drop(self.tensor(e)?);
        *self.holds.lock().unwrap() += 1;
        Ok(())
    }

    /// A resident model lets the weight go: it leaves the GPU (`evict`) unless another model holds it.
    pub(crate) fn unhold(&self, e: &Engine) -> Result<()> {
        {
            let mut h = self.holds.lock().unwrap();
            *h = h.saturating_sub(1);
        }
        self.evict(e)
    }

    fn held(&self) -> bool {
        *self.holds.lock().unwrap() > 0
    }

    /// The weight on the GPU as a tensor of its own (for a resident model; made from the parked copy if evicted).
    pub(crate) fn tensor(&self, e: &Engine) -> Result<Tensor> {
        let mut g = self.gpu.lock().unwrap();
        if g.is_none() {
            let p = self.parked.lock().unwrap();
            let w = &p.as_ref().ok_or_else(|| Error::Shape("merged weight lost".into()))?.w;
            e.weights.ensure_fetched(w)?;
            let t = e.weights.to_tensor(w)?;
            e.weights.drop_gpu(w)?;
            *g = Some(t);
        }
        Ok(g.as_ref().unwrap().clone())
    }

    /// What a matmul reads: the GPU tensor if there is one, else the parked copy (which must be fetched).
    pub(crate) fn operand(&self) -> Result<MergedOperand> {
        if let Some(t) = self.gpu.lock().unwrap().as_ref() {
            return Ok(MergedOperand::Gpu(t.clone()));
        }
        let p = self.parked.lock().unwrap();
        Ok(MergedOperand::Parked(
            p.as_ref()
                .ok_or_else(|| Error::Shape("merged weight lost".into()))?
                .w
                .clone(),
        ))
    }

    /// Moves the weight off the GPU, into the weight store (parked once; later evictions only drop the GPU tensor).
    /// Left where it is while a resident model holds it.
    pub(crate) fn evict(&self, e: &Engine) -> Result<()> {
        if self.held() {
            return Ok(());
        }
        let mut g = self.gpu.lock().unwrap();
        if let Some(t) = g.as_ref() {
            let mut p = self.parked.lock().unwrap();
            if p.is_none() {
                *p = Some(e.weights.park_tensor(t)?);
            }
            *g = None;
        }
        Ok(())
    }

    /// Queues the parked copy's fetch (for a streamed model), parking the GPU tensor first if there is one, and
    /// answers the copy's handle, for the streamed pass. None when a resident model holds the weight on the GPU: the
    /// pass reads it there, and has nothing to fetch or drop.
    pub(crate) fn fetch(&self, e: &Engine) -> Result<Option<Weight>> {
        if self.held() {
            drop(self.tensor(e)?);
            return Ok(None);
        }
        self.evict(e)?;
        let p = self.parked.lock().unwrap();
        let w = &p.as_ref().ok_or_else(|| Error::Shape("merged weight lost".into()))?.w;
        e.weights.ensure_fetched(w)?;
        Ok(Some(w.clone()))
    }

    /// Drops the fetched copy after the ops queued that read it (for a streamed model); nothing to drop when the
    /// weight was read from the GPU tensor a resident model holds.
    pub(crate) fn release(&self, e: &Engine) -> Result<()> {
        if self.gpu.lock().unwrap().is_some() {
            return Ok(());
        }
        if let Some(o) = self.parked.lock().unwrap().as_ref() {
            e.weights.drop_gpu(&o.w)?;
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        self.shape[0] * self.shape[1]
    }
}

/// For tests: an int8 weight (rotated, quantized per row) merged with a LoRA given as pieces (A [r, k], B [rows, r]
/// with the scale folded in, first output row), stacked into one target of n outputs the way a file's q, k, v are.
/// Answers the merged weight dequantized, F32 [n, k].
pub fn merge_for_test(
    e: &Engine,
    w: &[i8],
    ws: &[f32],
    n: usize,
    k: usize,
    pieces: &[(Vec<f32>, Vec<f32>, usize, usize)],
) -> Result<Vec<f32>> {
    let mut p = Patch {
        r: 0,
        n,
        k,
        a: vec![],
        b: vec![],
    };
    for (a, b, r, row0) in pieces {
        p.add(a, b, *r, *row0, b.len() / r);
    }
    let wb: Vec<u8> = w.iter().map(|v| *v as u8).collect();
    let (w2, ws2) = merge_int8(
        e,
        &Tensor::from_bytes(&e.dev, DType::I8, [n, k], &wb)?,
        &Tensor::from_f32(&e.dev, [n], ws)?,
        &p,
    )?;
    let (q, s) = (w2.to_bytes()?, ws2.to_f32()?);
    Ok((0..n * k).map(|i| (q[i] as i8) as f32 * s[i / k]).collect())
}
