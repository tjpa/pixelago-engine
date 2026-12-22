//! LoRAs merged into weights (FLUX.2 Klein's and Z-Image's DiTs; MOSS-Image's has its own, models::moss::lora, whose
//! file reading this shares): a patched linear's weight becomes W + B A times the LoRA's scale, the weight dequantized
//! (int8 convrot rotated back to the original basis) and the product added in F32. By the layer's format:
//! - bf16, fp8 and int8 convrot (int8 convrot being weight-only, its product taken in bf16): the merged layer is bf16,
//!   so it takes a bf16 layer's memory and speed;
//! - NVFP4 (its product taken in fp4): requantized to NVFP4 with new scales, rounded to nearest.
//!
//! Or, chosen on the LoRA node, fp8 and int8 layers are kept in their format (requantized after the merge: their
//! speed and memory, a picture as far from the bf16 merge's as that rounding takes it). The merged weights are a copy,
//! parked in the weight store (fetched like the file's: a merged model streams or stays resident as the base does);
//! the base model is unchanged and its unpatched weights are shared.

use std::sync::Arc;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::moss::lora::Patch;
use crate::ops::{self, MatB, fp8};
use crate::tensor::{DType, Shape, Tensor};
use crate::weights::{OwnedWeight, Weight};

pub(crate) use crate::models::moss::lora::{Module, read_modules};

/// A weight a model keeps loaded: the file's, or a LoRA merge's (a tensor of its own).
#[derive(Clone)]
pub(crate) enum Mat {
    W(Weight),
    T(Tensor),
}

impl MatB for Mat {
    fn operand(&self, e: &Engine) -> Result<(cudarc::driver::sys::CUdeviceptr, DType, Shape)> {
        match self {
            Mat::W(w) => w.operand(e),
            Mat::T(t) => t.operand(e),
        }
    }
}

impl Mat {
    /// A GPU copy (F32 or the weight's dtype).
    fn copy(&self, e: &Engine) -> Result<Tensor> {
        match self {
            Mat::W(w) => e.weights.copy_to_tensor(w),
            Mat::T(t) => Ok(t.clone()),
        }
    }
}

/// The merged weights a LoRA-patched model holds (parked in the weight store, freed with the last model that uses
/// them).
pub(crate) type Owned = Vec<Arc<OwnedWeight>>;

/// Parks `t` in the weight store; its handle, kept in `owned`.
pub(crate) fn park(e: &Engine, t: &Tensor, owned: &mut Owned) -> Result<Weight> {
    let o = Arc::new(e.weights.park_tensor(t)?);
    let w = o.w.clone();
    owned.push(o);
    Ok(w)
}

fn check(p: &Patch, shape: &Shape) -> Result<()> {
    let [n, k] = shape.dims2("patched weight")?;
    crate::error::ensure!(
        n == p.n && k == p.k,
        "LoRA patch is {} x {}, the weight {n} x {k}",
        p.n,
        p.k
    );
    Ok(())
}

/// `w` (F32, the dequantized weight) with the patch added, as bf16: the merged layer then multiplies in bf16.
fn add_to_bf16(e: &Engine, w: &Tensor, p: &Patch) -> Result<Tensor> {
    check(p, &w.shape)?;
    ops::cast(e, &ops::add(e, w, &p.product(e, false)?)?, DType::BF16)
}

/// A bf16 (or F32) weight with the patch merged, in its own dtype.
pub(crate) fn merge_plain(e: &Engine, w: &Mat, p: &Patch) -> Result<Tensor> {
    let t = w.copy(e)?;
    if t.dt == DType::F32 {
        check(p, &t.shape)?;
        return ops::add(e, &t, &p.product(e, false)?);
    }
    add_to_bf16(e, &ops::cast(e, &t, DType::F32)?, p)
}

/// An fp8 (e4m3 times `scale`) weight with the patch merged, as bf16 (dequantized to bf16 first).
pub(crate) fn merge_fp8(e: &Engine, w: &Weight, scale: f32, p: &Patch) -> Result<Tensor> {
    let t = e.weights.copy_to_tensor(w)?;
    add_to_bf16(e, &ops::cast(e, &fp8::e4m3_to_bf16(e, &t, scale)?, DType::F32)?, p)
}

/// An NVFP4 weight with the patch merged, still NVFP4 (requantized for its fp4 product, with the scales worked out
/// afresh: a global scale of max |w| / (448 * 6) and new block scales; rounded to nearest): its values, blocked block
/// scales and global scale.
pub(crate) fn merge_nvfp4(
    e: &Engine,
    w: &Weight,
    scales: &Weight,
    global: f32,
    p: &Patch,
) -> Result<(Tensor, Tensor, f32)> {
    let (t, s) = (e.weights.copy_to_tensor(w)?, e.weights.copy_to_tensor(scales)?);
    let wide = ops::cast(e, &fp8::nvfp4_to_bf16(e, &t, &s, global)?, DType::F32)?;
    check(p, &wide.shape)?;
    let sum = ops::add(e, &wide, &p.product(e, false)?)?;
    let g = (fp8::absmax(e, &sum)? / (448.0 * 6.0)).max(f32::MIN_POSITIVE);
    let (q, sc) = fp8::quantize_nvfp4(e, &sum, g)?;
    Ok((q, sc, g))
}

/// An int8 convrot weight (rotated, a scale a row) with the patch merged, as bf16: dequantized and rotated back to
/// the original basis first (`int8_unrotated`).
pub(crate) fn merge_int8(e: &Engine, w: &Weight, ws: &Tensor, p: &Patch) -> Result<Tensor> {
    add_to_bf16(e, &int8_unrotated(e, w, ws)?, p)
}

/// An int8 convrot weight (rotated, a scale a row) dequantized and rotated back to the original basis, F32 [n, k]
/// (not rounded to the model's dtype).
pub(crate) fn int8_unrotated(e: &Engine, w: &Weight, ws: &Tensor) -> Result<Tensor> {
    let dev = &e.dev;
    let q = e.weights.copy_to_tensor(w)?;
    let [n, k] = q.shape.dims2("int8 weight")?;
    // (a scale a row; the rotation back works on whole groups of 256 inputs)
    ensure!(
        q.dt == DType::I8 && ws.dt == DType::F32 && ws.numel() == n && k.is_multiple_of(256),
        "an int8 weight of {:?} with {:?} scales is not one a LoRA merges into",
        q.shape,
        ws.shape
    );
    let f = Tensor::alloc(dev, DType::F32, [n, k])?;
    let (qp, wsp, fp, ki, nn) = (q.ptr(), ws.ptr(), f.ptr(), k as i32, (n * k) as i64);
    launch(
        dev,
        &dev.function(&crate::models::moss::dit::MOSS, "moss_deq8")?,
        (blocks_for(n * k), 1, 1),
        256,
        0,
        &mut [arg(&qp), arg(&wsp), arg(&fp), arg(&ki), arg(&nn)],
    )?;
    // (a row in shared memory: past 48 KiB, as Krea 2's 16,384-wide MLP rows are, the limit is lifted first)
    let rot = dev.function(&crate::models::zimage::dit::ZIMAGE_I8, "zi8_rot")?;
    if k * 4 > 48 * 1024 {
        crate::launch::allow_smem(&rot, (k * 4) as u32)?;
    }
    launch(
        dev,
        &rot,
        (n as u32, 1, 1),
        256,
        (k * 4) as u32,
        &mut [arg(&fp), arg(&ki)],
    )?;
    Ok(f)
}

/// An fp8 weight with the patch merged, kept fp8 (as the LoRA node merges): the sum quantized again with
/// a scale of max |w| / 448, rounded to nearest. Faster than a bf16 layer, its picture as far from the bf16 merge's as
/// fp8 rounding takes it.
pub(crate) fn merge_fp8_keep(e: &Engine, w: &Weight, scale: f32, p: &Patch) -> Result<(Tensor, f32)> {
    let t = e.weights.copy_to_tensor(w)?;
    check(p, &t.shape)?;
    let sum = ops::add(e, &fp8::e4m3_to_f32(e, &t, scale)?, &p.product(e, false)?)?;
    let s = (fp8::absmax(e, &sum)? / 448.0).max(f32::MIN_POSITIVE);
    Ok((fp8::quantize_e4m3(e, &sum, s)?, s))
}

/// An int8 convrot weight with the patch merged, kept int8 (as the LoRA node merges): merged in the
/// rotated basis and quantized again a row at a time, as MOSS-Image's LoRAs are: the int8 weight and its row scales.
pub(crate) fn merge_int8_keep(e: &Engine, w: &Weight, ws: &Tensor, p: &Patch) -> Result<(Tensor, Tensor)> {
    crate::models::moss::lora::merge_int8(e, &e.weights.copy_to_tensor(w)?, ws, p)
}
