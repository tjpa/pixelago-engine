//! Generic element-wise ops and normalisations (kernels/generic.cu).

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::ops::GENERIC;
use crate::tensor::{DType, Tensor};

fn binary(e: &Engine, name: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ensure!(
        a.dt == DType::F32 && b.dt == DType::F32,
        "{name}: takes F32, got {:?} and {:?}",
        a.dt,
        b.dt
    );
    ensure!(
        a.shape == b.shape,
        "{name}: shapes {:?} and {:?} differ",
        a.shape,
        b.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, a.shape.clone())?;
    let f = e.dev.function(&GENERIC, &format!("{name}_f32"))?;
    let (ap, bp, op, n) = (a.ptr(), b.ptr(), o.ptr(), a.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(a.numel()), 1, 1),
        256,
        0,
        &mut [arg(&ap), arg(&bp), arg(&op), arg(&n)],
    )?;
    Ok(o)
}

/// a + b, element by element.
pub fn add(e: &Engine, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(e, "add", a, b)
}

/// a * b, element by element.
pub fn mul(e: &Engine, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(e, "mul", a, b)
}

/// x * sigmoid(x).
pub fn silu(e: &Engine, a: &Tensor) -> Result<Tensor> {
    ensure!(a.dt == DType::F32, "silu: takes F32, got {:?}", a.dt);
    let o = Tensor::alloc(&e.dev, DType::F32, a.shape.clone())?;
    let f = e.dev.function(&GENERIC, "silu_f32")?;
    let (ap, op, n) = (a.ptr(), o.ptr(), a.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(a.numel()), 1, 1),
        256,
        0,
        &mut [arg(&ap), arg(&op), arg(&n)],
    )?;
    Ok(o)
}

/// x (F32 [.., w]) times `s` (F32 [w], bf16 values) a column at a time, as bf16 activations multiply: x rounded to bf16,
/// the product rounded to bf16 (held in F32).
pub fn scale_cols_bf16(e: &Engine, x: &Tensor, s: &Tensor) -> Result<Tensor> {
    ensure!(x.dt == DType::F32 && s.dt == DType::F32, "scale_cols_bf16: takes F32");
    let w = *x.shape.0.last().unwrap_or(&0);
    ensure!(
        w > 0 && s.numel() == w,
        "scale_cols_bf16: {} scales for rows of {w}",
        s.numel()
    );
    let o = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
    let f = e.dev.function(&GENERIC, "scale_cols_bf16")?;
    let (xp, sp, op, rows, wu) = (x.ptr(), s.ptr(), o.ptr(), (x.numel() / w) as u64, w as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&sp), arg(&op), arg(&rows), arg(&wu)],
    )?;
    Ok(o)
}

/// A dtype conversion: BF16 or F16 to F32 exactly, F32 to BF16 or F16 rounded to nearest even.
pub fn cast(e: &Engine, a: &Tensor, to: DType) -> Result<Tensor> {
    if a.dt == to {
        return Ok(a.clone());
    }
    let o = Tensor::alloc(&e.dev, to, a.shape.clone())?;
    cast_into(e, a, &o)?;
    Ok(o)
}

/// `a` converted into `o`, as many values of another type.
pub fn cast_into(e: &Engine, a: &Tensor, o: &Tensor) -> Result<()> {
    ensure!(a.numel() == o.numel(), "cast: {:?} into {:?}", a.shape, o.shape);
    let kernel = match (a.dt, o.dt) {
        (DType::BF16, DType::F32) => "bf16_to_f32",
        (DType::F32, DType::BF16) => "f32_to_bf16",
        (DType::F16, DType::F32) => "f16_to_f32",
        (DType::F32, DType::F16) => "f32_to_f16",
        (x, y) => return Err(crate::Error::Shape(format!("cast: {x:?} to {y:?} is not supported"))),
    };
    let f = e.dev.function(&GENERIC, kernel)?;
    let (ap, op, n) = (a.ptr(), o.ptr(), a.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(a.numel()), 1, 1),
        256,
        0,
        &mut [arg(&ap), arg(&op), arg(&n)],
    )
}

/// Copies `x` ([rows, w] F32) into columns `off`.. of `o` ([rows, wo] F32).
pub fn copy_cols(e: &Engine, x: &Tensor, o: &Tensor, off: usize) -> Result<()> {
    let [rows, w] = x.shape.dims2("copy_cols input")?;
    let [r2, wo] = o.shape.dims2("copy_cols output")?;
    ensure!(
        x.dt == DType::F32 && o.dt == DType::F32 && rows == r2 && off.checked_add(w).is_some_and(|end| end <= wo),
        "copy_cols: {:?} into {:?} at {off}",
        x.shape,
        o.shape
    );
    let f = e.dev.function(&GENERIC, "copy_cols_f32")?;
    let (xp, op, r, wu, wou, offu) = (x.ptr(), o.ptr(), rows as u64, w as u64, wo as u64, off as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(rows * w), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&r), arg(&wu), arg(&wou), arg(&offu)],
    )
}

/// RMSNorm over the last dimension: x / sqrt(mean(x^2) + eps) * w; `w` (F32, one value a column) is optional.
pub fn rms_norm(e: &Engine, x: &Tensor, w: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    ensure!(x.dt == DType::F32, "rms_norm: takes F32, got {:?}", x.dt);
    let d = *x.shape.0.last().unwrap_or(&0);
    ensure!(d > 0, "rms_norm: empty rows");
    if let Some(w) = w {
        ensure!(
            w.dt == DType::F32 && w.numel() == d,
            "rms_norm: weight is {:?} {:?}, needs F32 [{d}]",
            w.dt,
            w.shape
        );
    }
    let rows = x.numel() / d;
    let o = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
    let f = e.dev.function(&GENERIC, "rms_norm_f32")?;
    let (xp, wp, op, di) = (x.ptr(), w.map_or(0, |w| w.ptr()), o.ptr(), d as i32);
    launch(
        &e.dev,
        &f,
        (rows as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&wp), arg(&op), arg(&di), arg(&eps)],
    )?;
    Ok(o)
}

/// The sinusoidal timestep embedding of `t` ([1, dim]: cos then sin; max period 10000), computed on the GPU as the
/// models' own code computes it (on the model's device): f32, CUDA's expf, cosf and sinf. On the host the C library's
/// functions differed between Windows and Linux, and from CUDA's.
pub fn timestep_embedding(e: &Engine, t: f32, dim: usize) -> Result<Tensor> {
    ensure!(dim.is_multiple_of(2), "timestep embedding: an even width, got {dim}");
    let o = Tensor::alloc(&e.dev, DType::F32, [1, dim])?;
    let f = e.dev.function(&GENERIC, "timestep_embed_f32")?;
    let (neg_ln, half, op) = (-(10000f64.ln()) as f32, (dim / 2) as i32, o.ptr());
    launch(
        &e.dev,
        &f,
        ((dim / 2).div_ceil(256) as u32, 1, 1),
        256,
        0,
        &mut [arg(&t), arg(&neg_ln), arg(&half), arg(&op)],
    )?;
    Ok(o)
}
