//! Qwen3-VL's vision tower (with its deepstack mergers), as Krea 2's text encoder sees a picture; and Qwen3.5's (the
//! same tower without deepstack mergers, its block linears int8 convrot in groups of 64 and 16: each dequantized,
//! rotated back and rounded to bf16 for its product, as a text encoder's int8 layer is multiplied).
//!
//! A picture is scaled (`area_scale`: an average over each output pixel's share of the input, as torch's "area"), its
//! sides snapped to multiples of 32 (`smart_resize`, bilinear when they change), normalized to -1..1 and cut into 16 x 16
//! patches of two equal frames (1536 values each), listed 2 x 2 group by 2 x 2 group (`patches`). The tower: the patch
//! embedding (a linear of the 1536), plus the learned 48 x 48 position table interpolated to the grid; 24 blocks of
//! LayerNorm, attention (16 heads of 64, 2D rotate-half RoPE: the first 16 frequencies by row, the next 16 by column,
//! theta 10,000) and a tanh-GELU MLP; after blocks 5, 11 and 17 a deepstack merger (each 2 x 2 group's four rows side by
//! side, LayerNorm, linear, GELU, linear to the language model's width); at the end the merger (LayerNorm a row, the
//! groups' rows side by side, linear, GELU, linear). Its weights are bf16, multiplied with the rows rounded to bf16 and
//! F32 accumulation; the activations are F32.

use std::borrow::Cow;
use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{bf16_mm, small};
use crate::ops::{self, AttnOpts};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Weight};

pub(crate) static QWEN3VL: KernelSource = KernelSource {
    name: "qwen3vl",
    src: include_str!("../../../kernels/qwen3vl.cu"),
    no_fma: false,
};

const PATCH: usize = 16;
const MERGE: usize = 2;
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
/// The blocks after which a deepstack merger takes the rows.
pub const DEEPSTACK: [usize; 3] = [5, 11, 17];
/// The deepstack blocks of the larger towers (Qwen3-VL 8B's and 32B's: 27 blocks, 1152 wide).
pub const DEEPSTACK_27: [usize; 3] = [8, 16, 24];
/// The pixel count Krea 2's encode scales a picture to for the tower (384 x 384).
pub const PIXELS: usize = 384 * 384;

/// Python's round(): to the nearest, halves to even.
fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// The size a picture of `w` x `h` is scaled to for a pixel count of `total`, each side a multiple of `mult` (as the
/// text encoder's prompt encoding works it out).
pub fn scaled_size(w: usize, h: usize, total: usize, mult: usize) -> (usize, usize) {
    let k = (total as f64 / (w * h) as f64).sqrt();
    let m = mult as f64;
    (
        (round_even(w as f64 * k / m) * m) as usize,
        (round_even(h as f64 * k / m) * m) as usize,
    )
}

/// `rgb` (h x w x 3, 0..1) scaled to `ow` x `oh` by averaging each output pixel's share of the input (torch's
/// adaptive average: rows floor(i h / oh) .. ceil((i + 1) h / oh)).
pub fn area_scale(rgb: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let span = |i: usize, n: usize, o: usize| (i * n / o, ((i + 1) * n).div_ceil(o));
    let mut out = vec![0f32; ow * oh * 3];
    for y in 0..oh {
        let (y0, y1) = span(y, h, oh);
        for x in 0..ow {
            let (x0, x1) = span(x, w, ow);
            let mut s = [0f32; 3];
            for yy in y0..y1 {
                for xx in x0..x1 {
                    for c in 0..3 {
                        s[c] += rgb[(yy * w + xx) * 3 + c];
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as f32;
            for c in 0..3 {
                out[(y * ow + x) * 3 + c] = s[c] / n;
            }
        }
    }
    out
}

/// The Qwen2-VL processor's size for a picture: sides multiples of `factor`, the pixel count between its limits.
fn smart_resize(h: usize, w: usize, factor: usize) -> (usize, usize) {
    let (min, max) = (3136f64, 12_845_056f64);
    let f = factor as f64;
    let (hf, wf) = (h as f64, w as f64);
    let (mut hb, mut wb) = (round_even(hf / f) * f, round_even(wf / f) * f);
    if hb * wb > max {
        let beta = (hf * wf / max).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min {
        let beta = (min / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    (hb as usize, wb as usize)
}

/// `rgb` (h x w x 3) resized bilinearly to `ow` x `oh` (torch's, align_corners false, no antialiasing).
fn bilinear(rgb: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    let src = |o: usize, n: usize, on: usize| -> (usize, usize, f32) {
        let s = ((o as f32 + 0.5) * (n as f32 / on as f32) - 0.5).max(0.0);
        let i0 = (s.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        (i0, i1, s - i0 as f32)
    };
    let mut out = vec![0f32; ow * oh * 3];
    for y in 0..oh {
        let (y0, y1, ly) = src(y, h, oh);
        for x in 0..ow {
            let (x0, x1, lx) = src(x, w, ow);
            for c in 0..3 {
                let p = |yy: usize, xx: usize| rgb[(yy * w + xx) * 3 + c];
                let top = p(y0, x0) * (1.0 - lx) + p(y0, x1) * lx;
                let bot = p(y1, x0) * (1.0 - lx) + p(y1, x1) * lx;
                out[(y * ow + x) * 3 + c] = top * (1.0 - ly) + bot * ly;
            }
        }
    }
    out
}

/// A picture as the tower takes it: its patches ([grid h * grid w][1536]: channel, frame, row, column within a patch;
/// patches 2 x 2 group by 2 x 2 group) and the grid's sides in patches. `rgb` is h x w x 3 in 0..1, already scaled to
/// about `PIXELS`. Its two frames are the same.
pub fn patches(rgb: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    pair_patches([rgb, rgb], w, h)
}

/// `patches` for two frames of a clip.
fn pair_patches(frames: [&[f32]; 2], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (hb, wb) = smart_resize(h, w, PATCH * MERGE);
    let frames = frames.map(|rgb| {
        if (hb, wb) == (h, w) {
            Cow::Borrowed(rgb)
        } else {
            Cow::Owned(bilinear(rgb, w, h, wb, hb))
        }
    });
    let (gh, gw) = (hb / PATCH, wb / PATCH);
    let k = 3 * 2 * PATCH * PATCH;
    let mut out = vec![0f32; gh * gw * k];
    let mut i = 0;
    for bh in 0..gh / MERGE {
        for bw in 0..gw / MERGE {
            for mh in 0..MERGE {
                for mw in 0..MERGE {
                    let (pr, pc) = (bh * MERGE + mh, bw * MERGE + mw);
                    let row = &mut out[i * k..(i + 1) * k];
                    let mut j = 0;
                    for c in 0..3 {
                        for img in &frames {
                            for py in 0..PATCH {
                                for px in 0..PATCH {
                                    let (y, x) = (pr * PATCH + py, pc * PATCH + px);
                                    row[j] = (img[(y * wb + x) * 3 + c] - 0.5) / 0.5;
                                    j += 1;
                                }
                            }
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    (out, gh, gw)
}

/// A tower linear's weight: bf16 (widened to F32), or int8 convrot (a scale a row, rotated in groups of `group`).
enum TowerW {
    Wide(Weight),
    Int8 { w: Weight, scale: Tensor, group: usize },
}

/// A linear with a bias (the tower's).
struct Biased {
    w: TowerW,
    b: Tensor,
}

impl Biased {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Biased> {
        let name = format!("{pre}.weight");
        let w = if ck.get(&name)?.dtype == crate::safetensors::FileDType::I8 {
            let conf = crate::models::linear::layer_conf(ck, pre)
                .map_err(crate::error::Error::Checkpoint)?
                .unwrap_or_default();
            ensure!(
                conf["format"] == "int8_tensorwise" && conf["convrot"] == true,
                "vision tower: {name} is int8 but not int8 convrot"
            );
            let w = e.weights.load(ck, &name, Convert::None)?;
            let scale = small(e, ck, &format!("{pre}.weight_scale"))?;
            ensure!(
                scale.numel() == w.shape.0[0],
                "vision tower: {pre}.weight_scale has {} values for {} rows",
                scale.numel(),
                w.shape.0[0]
            );
            TowerW::Int8 {
                w,
                scale,
                group: conf["convrot_groupsize"].as_u64().unwrap_or(256) as usize,
            }
        } else {
            // (widened to F32 and multiplied in F32, as the tower runs: bf16 weights, F32 activations)
            TowerW::Wide(e.weights.load(ck, &name, Convert::Bf16ToF32)?)
        };
        Ok(Biased {
            w,
            b: small(e, ck, &format!("{pre}.bias"))?,
        })
    }

    fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let y = match &self.w {
            TowerW::Wide(w) => bf16_mm(e, x, w)?,
            TowerW::Int8 { w, scale, group } => ops::matmul(
                e,
                x,
                &crate::models::linear::int8_bf16_f32_grouped(e, w, scale, *group)?,
                ops::Precision::F32,
            )?,
        };
        let (yp, bp, d, n) = (y.ptr(), self.b.ptr(), self.b.numel() as i32, y.numel() as u64);
        launch(
            &e.dev,
            &e.dev.function(&QWEN3VL, "vl_bias")?,
            (blocks_for(y.numel()), 1, 1),
            256,
            0,
            &mut [arg(&yp), arg(&bp), arg(&d), arg(&n)],
        )?;
        Ok(y)
    }
}

/// A LayerNorm's weight and bias.
struct Norm {
    w: Tensor,
    b: Tensor,
}

impl Norm {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Norm> {
        Ok(Norm {
            w: small(e, ck, &format!("{pre}.weight"))?,
            b: small(e, ck, &format!("{pre}.bias"))?,
        })
    }

    fn apply(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let [rows, d] = x.shape.dims2("LayerNorm")?;
        ensure!(
            self.w.numel() == d,
            "vision tower: a LayerNorm of {} for rows of {d}",
            self.w.numel()
        );
        let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
        let (xp, wp, bp, op, di) = (x.ptr(), self.w.ptr(), self.b.ptr(), o.ptr(), d as i32);
        launch(
            &e.dev,
            &e.dev.function(&QWEN3VL, "vl_layer_norm")?,
            (rows as u32, 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&wp), arg(&bp), arg(&op), arg(&di), arg(&EPS)],
        )?;
        Ok(o)
    }
}

fn gelu(e: &Engine, x: &Tensor, exact: bool) -> Result<()> {
    let (xp, ex, n) = (x.ptr(), exact as i32, x.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&QWEN3VL, "vl_gelu")?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&ex), arg(&n)],
    )
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: Biased,
    proj: Biased,
    fc1: Biased,
    fc2: Biased,
}

/// A merger: a LayerNorm (of a row before the groups are joined: the main one; of the joined rows: a deepstack one),
/// then linear, GELU, linear.
struct Merger {
    norm: Norm,
    fc1: Biased,
    fc2: Biased,
    before_join: bool,
}

/// A side product added to a linear's output (a LoRA's): called with the linear's name in the tower (`blocks.3.attn.qkv`,
/// `merger.linear_fc1`, `deepstack_merger_list.0.linear_fc2`), its input and its output, to add to the output.
pub type Patch<'a> = &'a dyn Fn(&str, &Tensor, &Tensor) -> Result<()>;

/// `b`'s product, `patch`'s added under `name`.
fn mm_patched(e: &Engine, b: &Biased, x: &Tensor, name: &str, patch: Option<Patch>) -> Result<Tensor> {
    let y = b.mm(e, x)?;
    if let Some(p) = patch {
        p(name, x, &y)?;
    }
    Ok(y)
}

impl Merger {
    /// The merger on `x`, `patch` added to its linears (named `<name>.linear_fc1` and `.linear_fc2`).
    fn apply_patched(&self, e: &Engine, x: &Tensor, name: &str, patch: Option<Patch>) -> Result<Tensor> {
        let [n, d] = x.shape.dims2("merger input")?;
        let joined = |t: &Tensor| t.reshape([n / (MERGE * MERGE), d * MERGE * MERGE]);
        let h = if self.before_join {
            joined(&self.norm.apply(e, x)?)?
        } else {
            self.norm.apply(e, &joined(x)?)?
        };
        let h = mm_patched(e, &self.fc1, &h, &format!("{name}.linear_fc1"), patch)?;
        gelu(e, &h, true)?;
        mm_patched(e, &self.fc2, &h, &format!("{name}.linear_fc2"), patch)
    }
}

/// What the tower makes of a picture: its tokens for the language model ([groups, width]) and the deepstack mergers'
/// rows for the first three layers (each [groups, width]), and its grid in groups (rows, columns).
pub struct Seen {
    pub tokens: Tensor,
    pub deepstack: Vec<Tensor>,
    pub grid: (usize, usize),
}

pub struct Vision {
    patch: Biased,
    pos: Vec<f32>,
    pos_side: usize,
    d: usize,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<Merger>,
    /// the blocks the deepstack rows are taken after (by the tower's depth; none for a tower without deepstack
    /// mergers)
    taps: Vec<usize>,
}

/// The vision tower of a text encoder or language model that has one: loaded the first time a picture needs it, and
/// kept on the GPU until it is let go of (`forget`).
#[derive(Default)]
pub struct Tower(std::sync::Mutex<Option<std::sync::Arc<Vision>>>);

impl Tower {
    /// The tower, loaded from the file at `path` if it is not there.
    pub fn get(&self, e: &Engine, path: &std::path::Path) -> Result<std::sync::Arc<Vision>> {
        let mut kept = self.0.lock().unwrap();
        if let Some(v) = &*kept {
            return Ok(v.clone());
        }
        let v = std::sync::Arc::new(Vision::load(e, path)?);
        *kept = Some(v.clone());
        Ok(v)
    }

    /// The tower if it is loaded.
    pub fn loaded(&self) -> Option<std::sync::Arc<Vision>> {
        self.0.lock().unwrap().clone()
    }

    /// Lets go of its room on the GPU, once nothing uses it.
    pub fn forget(&self) {
        *self.0.lock().unwrap() = None;
    }
}

impl Vision {
    /// The tower of a Qwen3-VL file (under `model.visual.`, or MiniMax-H3's `visual.`), loaded to the GPU.
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<Vision> {
        let ck = Checkpoint::open(path)?;
        let pre = if ck.tensors.contains_key("visual.patch_embed.proj.weight") {
            "visual"
        } else {
            "model.visual"
        };
        let pw = ck.get(&format!("{pre}.patch_embed.proj.weight"))?.shape.clone();
        ensure!(
            pw.len() == 5 && pw[1..] == [3, 2, PATCH, PATCH],
            "vision tower: patch_embed.proj is {pw:?}, expected [width, 3, 2, {PATCH}, {PATCH}]"
        );
        let d = pw[0];
        let mut patch = Biased::load(e, &ck, &format!("{pre}.patch_embed.proj"))?;
        match &mut patch.w {
            TowerW::Wide(w) => w.shape = crate::tensor::Shape(vec![d, 3 * 2 * PATCH * PATCH]),
            TowerW::Int8 { .. } => {
                return Err(crate::error::Error::Checkpoint(
                    "vision tower: an int8 patch embedding".into(),
                ));
            }
        }
        let pos = ck.read_f32(&format!("{pre}.pos_embed.weight"))?;
        let pos_side = ((pos.len() / d) as f64).sqrt() as usize;
        ensure!(
            pos_side * pos_side * d == pos.len(),
            "vision tower: pos_embed is not a square grid"
        );
        let count = (0..)
            .take_while(|i| ck.tensors.contains_key(&format!("{pre}.blocks.{i}.norm1.weight")))
            .count();
        let blocks = (0..count)
            .map(|i| {
                let b = format!("{pre}.blocks.{i}");
                Ok(Block {
                    norm1: Norm::load(e, &ck, &format!("{b}.norm1"))?,
                    norm2: Norm::load(e, &ck, &format!("{b}.norm2"))?,
                    qkv: Biased::load(e, &ck, &format!("{b}.attn.qkv"))?,
                    proj: Biased::load(e, &ck, &format!("{b}.attn.proj"))?,
                    fc1: Biased::load(e, &ck, &format!("{b}.mlp.linear_fc1"))?,
                    fc2: Biased::load(e, &ck, &format!("{b}.mlp.linear_fc2"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let taps: Vec<usize> = if !ck
            .tensors
            .contains_key(&format!("{pre}.deepstack_merger_list.0.norm.weight"))
        {
            Vec::new()
        } else if blocks.len() >= 27 {
            DEEPSTACK_27.to_vec()
        } else {
            DEEPSTACK.to_vec()
        };
        ensure!(
            taps.last().is_none_or(|&t| blocks.len() > t),
            "vision tower: {} blocks, fewer than its deepstack layers need",
            blocks.len()
        );
        let merger = |m: &str, before_join: bool| -> Result<Merger> {
            Ok(Merger {
                norm: Norm::load(e, &ck, &format!("{m}.norm"))?,
                fc1: Biased::load(e, &ck, &format!("{m}.linear_fc1"))?,
                fc2: Biased::load(e, &ck, &format!("{m}.linear_fc2"))?,
                before_join,
            })
        };
        Ok(Vision {
            patch,
            pos,
            pos_side,
            d,
            blocks,
            merger: merger(&format!("{pre}.merger"), true)?,
            deepstack: (0..taps.len())
                .map(|i| merger(&format!("{pre}.deepstack_merger_list.{i}"), false))
                .collect::<Result<Vec<_>>>()?,
            taps,
        })
    }

    /// The position table interpolated to a `gh` x `gw` grid (bilinear over linspace(0, side - 1)), in the patches'
    /// order ([gh * gw][width]).
    fn positions(&self, gh: usize, gw: usize) -> Vec<f32> {
        let (s, d) = (self.pos_side, self.d);
        let lin = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    if n == 1 {
                        0.0
                    } else {
                        i as f32 * (s - 1) as f32 / (n - 1) as f32
                    }
                })
                .collect()
        };
        let (hs, ws) = (lin(gh), lin(gw));
        let at = |r: usize, c: usize| -> Vec<f32> {
            let (hf, wf) = (hs[r], ws[c]);
            let (h0, w0) = (hf as usize, wf as usize);
            let (h1, w1) = ((h0 + 1).min(s - 1), (w0 + 1).min(s - 1));
            let (dh, dw) = (hf - h0 as f32, wf - w0 as f32);
            let mut v = vec![0f32; d];
            for (idx, wt) in [
                (h0 * s + w0, (1.0 - dh) * (1.0 - dw)),
                (h0 * s + w1, (1.0 - dh) * dw),
                (h1 * s + w0, dh * (1.0 - dw)),
                (h1 * s + w1, dh * dw),
            ] {
                for (o, p) in v.iter_mut().zip(&self.pos[idx * d..(idx + 1) * d]) {
                    *o += p * wt;
                }
            }
            v
        };
        let mut out = Vec::with_capacity(gh * gw * d);
        for bh in 0..gh / MERGE {
            for bw in 0..gw / MERGE {
                for mh in 0..MERGE {
                    for mw in 0..MERGE {
                        out.extend(at(bh * MERGE + mh, bw * MERGE + mw));
                    }
                }
            }
        }
        out
    }

    /// The RoPE angles of the patches ([gh * gw][hd / 2]): for each, its row times the first quarter's frequencies,
    /// then its column times them (theta 10,000 over hd / 2).
    fn angles(&self, gh: usize, gw: usize) -> Vec<f32> {
        let hd = self.d / HEADS;
        let q = hd / 4;
        let inv: Vec<f32> = (0..q)
            .map(|k| 1.0 / crate::fma::powf32(10000.0, (2 * k) as f32 / (hd / 2) as f32))
            .collect();
        let mut out = Vec::with_capacity(gh * gw * hd / 2);
        for bh in 0..gh / MERGE {
            for bw in 0..gw / MERGE {
                for mh in 0..MERGE {
                    for mw in 0..MERGE {
                        let (r, c) = ((bh * MERGE + mh) as f32, (bw * MERGE + mw) as f32);
                        out.extend(inv.iter().map(|f| r * f));
                        out.extend(inv.iter().map(|f| c * f));
                    }
                }
            }
        }
        out
    }

    /// A picture (h x w x 3 in 0..1, already scaled to about `PIXELS`) through the tower. `trace` sees the stages by
    /// the checkpoint's module names (patch_embed, blocks.i, merger, deepstack_merger_list.i).
    pub fn see(
        &self,
        e: &Engine,
        rgb: &[f32],
        w: usize,
        h: usize,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Seen> {
        self.see_patched(e, rgb, w, h, trace, None)
    }

    /// `see`, `patch` added to the tower's linears (a LoRA's side products).
    pub fn see_patched(
        &self,
        e: &Engine,
        rgb: &[f32],
        w: usize,
        h: usize,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
        patch: Option<Patch>,
    ) -> Result<Seen> {
        self.see_patches(e, patches(rgb, w, h), trace, patch)
    }

    /// Two frames of a clip (as `see` takes a picture) through the tower, as one.
    pub fn see_pair(&self, e: &Engine, frames: [&[f32]; 2], w: usize, h: usize) -> Result<Seen> {
        self.see_patches(e, pair_patches(frames, w, h), &mut |_, _| Ok(()), None)
    }

    fn see_patches(
        &self,
        e: &Engine,
        (p, gh, gw): (Vec<f32>, usize, usize),
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
        patch: Option<Patch>,
    ) -> Result<Seen> {
        let dev = &e.dev;
        let n = gh * gw;
        let d = self.d;
        let hd = d / HEADS;
        let x = self
            .patch
            .mm(e, &Tensor::from_f32(dev, [n, 3 * 2 * PATCH * PATCH], &p)?)?;
        trace("patch_embed", &x)?;
        let mut x = ops::add(e, &x, &Tensor::from_f32(dev, [n, d], &self.positions(gh, gw))?)?;
        let ang = Tensor::from_f32(dev, [n, hd / 2], &self.angles(gh, gw))?;
        let heads = dev.function(&QWEN3VL, "vl_heads")?;
        let opts = AttnOpts {
            scale: 1.0 / (hd as f32).sqrt(),
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        let mut deepstack = Vec::with_capacity(self.taps.len());
        // (heads of a width the attention does not take, 72 in the larger towers, padded with zeros to 128: the
        // products are the same)
        let hp = if hd == 64 || hd == 128 { hd } else { 128 };
        for (i, b) in self.blocks.iter().enumerate() {
            let qkv = mm_patched(
                e,
                &b.qkv,
                &b.norm1.apply(e, &x)?,
                &format!("blocks.{i}.attn.qkv"),
                patch,
            )?;
            let part = |k: i32, rope: bool| -> Result<Tensor> {
                let o = if hp == hd {
                    Tensor::alloc(dev, DType::F32, [HEADS, n, hp])?
                } else {
                    Tensor::zeros(dev, DType::F32, [HEADS, n, hp])?
                };
                let (qp, ap, op, ni, hi, di, pi) = (
                    qkv.ptr(),
                    if rope { ang.ptr() } else { 0u64 },
                    o.ptr(),
                    n as i32,
                    HEADS as i32,
                    hd as i32,
                    hp as i32,
                );
                launch(
                    dev,
                    &heads,
                    (n as u32, HEADS as u32, 1),
                    (hd / 2) as u32,
                    0,
                    &mut [
                        arg(&qp),
                        arg(&ap),
                        arg(&op),
                        arg(&ni),
                        arg(&hi),
                        arg(&di),
                        arg(&k),
                        arg(&pi),
                    ],
                )?;
                Ok(o)
            };
            let a = ops::attention(e, &part(0, true)?, &part(1, true)?, &part(2, false)?, opts)?;
            let a = if hp == hd {
                a
            } else {
                // [n, heads * 128] back to [n, heads * hd]
                let o = Tensor::alloc(dev, DType::F32, [n, d])?;
                let (sp, op, ni, hi, di, pi) = (a.ptr(), o.ptr(), n as i32, HEADS as i32, hd as i32, hp as i32);
                launch(
                    dev,
                    &dev.function(&QWEN3VL, "vl_unpad_heads")?,
                    (n as u32, HEADS as u32, 1),
                    hd as u32,
                    0,
                    &mut [arg(&sp), arg(&op), arg(&ni), arg(&hi), arg(&di), arg(&pi)],
                )?;
                o
            };
            x = ops::add(
                e,
                &x,
                &mm_patched(e, &b.proj, &a, &format!("blocks.{i}.attn.proj"), patch)?,
            )?;
            let m = mm_patched(
                e,
                &b.fc1,
                &b.norm2.apply(e, &x)?,
                &format!("blocks.{i}.mlp.linear_fc1"),
                patch,
            )?;
            gelu(e, &m, false)?;
            x = ops::add(
                e,
                &x,
                &mm_patched(e, &b.fc2, &m, &format!("blocks.{i}.mlp.linear_fc2"), patch)?,
            )?;
            if i == 0 || i + 1 == self.blocks.len() {
                trace(&format!("blocks.{i}"), &x)?;
            }
            if let Some(k) = self.taps.iter().position(|&l| l == i) {
                let ds = self.deepstack[k].apply_patched(e, &x, &format!("deepstack_merger_list.{k}"), patch)?;
                trace(&format!("deepstack_merger_list.{k}"), &ds)?;
                deepstack.push(ds);
            }
        }
        let tokens = self.merger.apply_patched(e, &x, "merger", patch)?;
        trace("merger", &tokens)?;
        Ok(Seen {
            tokens,
            deepstack,
            grid: (gh / MERGE, gw / MERGE),
        })
    }
}
