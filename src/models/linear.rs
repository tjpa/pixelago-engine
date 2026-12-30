//! A linear layer's weight in any of the common checkpoint formats, shared by the models that multiply a layer at a
//! time (Z-Image, FLUX.2, the Qwen3 text encoder): reading it from a file, its product, and merging a LoRA into it.
//!
//! The format is the weight's dtype (and, for int8, its `comfy_quant` tag): bf16; fp8 (e4m3, a per-tensor scale); int8
//! "convrot" (rows rotated by 256-wide Hadamard blocks, a scale a row); NVFP4 (e2m1 values, e4m3 scales per 16 values,
//! a global scale). How the quantized ones multiply is the model's: a diffusion model multiplies natively (the
//! activations quantized with the file's input scale: an fp8 product on Ada and newer, an fp4 product on Blackwell; an
//! older GPU expands the weight to bf16 for each product); a text encoder expands it on any GPU. int8 convrot always
//! multiplies in int8.
//!
//! A linear may carry AWQ's input scale (`pre_quant_scale`, one bf16 value an input): the input is multiplied by it
//! before the product, whatever the format. And a model may give a step that comes before the product (`Step`:
//! SwiGLU's gate and up, for now); every format runs it unfused, and a format with a fused kernel for it may run it
//! with its product. The plan: docs/linear-formats.md.
//!
//! MOSS-Image's and MiniMax-H3's int8 linears are not these yet: their products are fused into larger kernels.

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::lora::{Owned, merge_fp8, merge_fp8_keep, merge_int8, merge_int8_keep, merge_nvfp4};
use crate::models::lora::{merge_plain, park};
use crate::models::moss::lora::Patch;
use crate::ops::{self, Precision, fp8};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Shape, Tensor};
use crate::weights::{Convert, Residency, Weight};

/// The linear's own kernels (kernels/linear.cu), after the int8 helpers they use (kernels/fx_kernels.cu).
pub(super) static LINEAR: crate::device::KernelSource = crate::device::KernelSource {
    name: "linear",
    src: concat!(
        include_str!("../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../kernels/linear.cu")
    ),
    no_fma: false,
};

/// An int8 convrot weight (rotated, a scale a row) dequantized, rotated back to the original basis and rounded to
/// bf16, as F32 [n, k]: the values `int8_unrotated` then rounding to bf16 give, in one kernel (a 256-wide chunk a
/// block) instead of three passes over an F32 copy.
fn int8_bf16_f32(e: &Engine, w: &Weight, ws: &Tensor) -> Result<Tensor> {
    ensure!(
        w.dt == DType::I8,
        "an int8 weight of {:?} is {:?}, not int8",
        w.shape,
        w.dt
    );
    int8_expand(e, e.weights.gpu_ptr(w)?, &w.shape, ws)
}

/// `int8_bf16_f32` for an int8 weight held as a tensor (a LoRA merge's, on the GPU alone).
pub(crate) fn int8_tensor_f32(e: &Engine, w: &Tensor, ws: &Tensor) -> Result<Tensor> {
    ensure!(
        w.dt == DType::I8,
        "an int8 weight of {:?} is {:?}, not int8",
        w.shape,
        w.dt
    );
    int8_expand(e, w.ptr(), &w.shape, ws)
}

fn int8_expand(e: &Engine, qp: cudarc::driver::sys::CUdeviceptr, shape: &Shape, ws: &Tensor) -> Result<Tensor> {
    let [n, k] = shape.dims2("int8 weight")?;
    ensure!(
        ws.dt == DType::F32 && ws.numel() == n && k.is_multiple_of(256),
        "an int8 weight of {:?} with {:?} scales is not one this expands",
        shape,
        ws.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [n, k])?;
    let (wsp, op, ki) = (ws.ptr(), o.ptr(), k as i32);
    launch(
        &e.dev,
        &e.dev.function(&LINEAR, "lin_i8_f32")?,
        ((n * k / 256) as u32, 1, 1),
        256,
        0,
        &mut [arg(&qp), arg(&wsp), arg(&op), arg(&ki)],
    )?;
    Ok(o)
}

/// `int8_bf16_f32` for any convrot group size (`group` a power of 4 up to 256: Qwen3.5's vision tower rotates its
/// linears in groups of 64 and 16), a row a block.
pub(crate) fn int8_bf16_f32_grouped(e: &Engine, w: &Weight, ws: &Tensor, group: usize) -> Result<Tensor> {
    let [n, k] = [w.shape.0[0], w.shape.0[1]];
    ensure!(
        w.dt == DType::I8
            && ws.dt == DType::F32
            && ws.numel() == n
            && matches!(group, 4 | 16 | 64 | 256)
            && k.is_multiple_of(group)
            && k * 4 <= 48 * 1024,
        "an int8 weight of {:?} with {:?} scales in convrot groups of {group} is not one this expands",
        w.shape,
        ws.shape
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [n, k])?;
    let (qp, wsp, op, ki, gi) = (e.weights.gpu_ptr(w)?, ws.ptr(), o.ptr(), k as i32, group as i32);
    // (a power of two: exact)
    let sc = 1.0 / (group as f32).sqrt();
    launch(
        &e.dev,
        &e.dev.function(&LINEAR, "lin_i8_f32_g")?,
        (n as u32, 1, 1),
        256,
        (k * 4) as u32,
        &mut [arg(&qp), arg(&wsp), arg(&op), arg(&ki), arg(&gi), arg(&sc)],
    )?;
    Ok(o)
}

/// A weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Bf16,
    Fp8,
    Int8,
    Nvfp4,
}

/// Every format the shared linear reads, and their names in a sentence.
pub(crate) const ALL: [Format; 4] = [Format::Bf16, Format::Fp8, Format::Int8, Format::Nvfp4];
pub(crate) const READS: &str = "bf16, fp8, int8 convrot or NVFP4";

/// The format of the linear `pre` in a file, from its header (the weight's dtype and its `comfy_quant` tag), or what
/// it is in words when the shared linear does not read it.
pub(crate) fn format_of(ck: &Checkpoint, pre: &str) -> std::result::Result<Format, String> {
    let name = format!("{pre}.weight");
    let dt = ck.get(&name).map_err(|e| e.to_string())?.dtype.clone();
    let conf = layer_conf(ck, pre).map_err(|e| format!("of no type that can be told: {e}"))?;
    let tagged = conf.as_ref().and_then(|c| c["format"].as_str()).unwrap_or("bf16");
    match (&dt, tagged) {
        (FileDType::BF16 | FileDType::F16, "bf16") => Ok(Format::Bf16),
        (FileDType::F8E4M3, "bf16" | "float8_e4m3fn") => Ok(Format::Fp8),
        (FileDType::U8, "bf16" | "nvfp4") => Ok(Format::Nvfp4),
        (FileDType::I8, "int8_tensorwise") => {
            let c = conf.as_ref().unwrap();
            if c["convrot"] == true && c["convrot_groupsize"].as_u64().unwrap_or(256) == 256 {
                Ok(Format::Int8)
            } else {
                Err("int8 without convrot in groups of 256".into())
            }
        }
        (FileDType::I8, "asym_w4a8_int8") => Err("W4A8".into()),
        (FileDType::I8, "w6a8_int8") => Err("W6A8".into()),
        (d, t) => Err(format!("{d:?} (format tag {t})")),
    }
}

/// A quantized layer's settings: its `comfy_quant` tensor (a JSON object: its format, and optionally
/// `full_precision_matrix_mult` and convrot's), or else its entry in the header's `_quantization_metadata` (`{"layers":
/// {name: settings}}`, the same settings by layer name); none for a layer with neither.
pub(crate) fn layer_conf(ck: &Checkpoint, pre: &str) -> std::result::Result<Option<serde_json::Value>, String> {
    let tag = format!("{pre}.comfy_quant");
    if ck.tensors.contains_key(&tag) {
        let b = ck.read_bytes(&tag).map_err(|e| e.to_string())?;
        return serde_json::from_slice(&b)
            .map(Some)
            .map_err(|_| format!("{tag} is not the JSON it should be"));
    }
    let Some(meta) = ck.metadata.get("_quantization_metadata") else {
        return Ok(None);
    };
    let v: serde_json::Value =
        serde_json::from_str(meta).map_err(|_| "the header's _quantization_metadata is not the JSON it should be")?;
    Ok(v["layers"].get(pre).cloned())
}

/// The linear `pre`'s outputs and inputs [n, k], from its header (an NVFP4 weight holds two values a byte).
pub(crate) fn dims_of(ck: &Checkpoint, pre: &str) -> Result<[usize; 2]> {
    let name = format!("{pre}.weight");
    let t = ck.get(&name)?;
    ensure!(t.shape.len() == 2, "{name} is {:?}, not a matrix", t.shape);
    let packed = if t.dtype == FileDType::U8 { 2 } else { 1 };
    Ok([t.shape[0], t.shape[1] * packed])
}

impl Format {
    fn name(self) -> &'static str {
        match self {
            Format::Bf16 => "bf16",
            Format::Fp8 => "fp8",
            Format::Int8 => "int8 convrot",
            Format::Nvfp4 => "nvfp4",
        }
    }
}

/// How a model multiplies quantized weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Product {
    /// In their own format (a diffusion model): fp8 and NVFP4 with the file's input scale (without one, as `Bf16`).
    Native,
    /// Expanded to bf16 for each product, the input rounded to bf16 (a text encoder).
    Bf16,
    /// As `Bf16`, but a bf16 weight (or an int8 convrot one, dequantized and rotated back to bf16) widened to F32 and
    /// multiplied with the input as it is, in F32 (Krea 2's bf16 file four times nearer the expected conditioning than
    /// with the input rounded)
    F32,
}

#[derive(Clone)]
enum Q {
    Bf16(Weight),
    Fp8 {
        w: Weight,
        scale: f32,
        input: Option<f32>,
        /// no input scale in the file, the layer tagged as quantized, in a diffusion model: the input's scale worked
        /// out for each product (`fp8::dynamic_scale`)
        dynamic: bool,
    },
    Int8 {
        w: Weight,
        scale: Tensor,
    },
    Nvfp4 {
        w: Weight,
        scales: Weight,
        global: f32,
        input: Option<f32>,
        /// as Fp8's
        dynamic: bool,
    },
}

/// A linear layer's weight and how its model multiplies it.
#[derive(Clone)]
pub(crate) struct Linear {
    q: Q,
    product: Product,
    /// AWQ's input scale (F32, bf16 values, one an input), when the file has one
    pre: Option<Tensor>,
}

/// What comes before a linear's product, on the input it is given.
#[derive(Clone, Copy)]
pub(crate) enum Step<'a> {
    /// SwiGLU: the input is the gate, `up` the other half: silu(gate) * up.
    SwiGlu { up: &'a Tensor },
}

/// f32 rounded to bf16 (nearest, ties to even), as a f32 (a NaN stays a NaN).
pub(crate) fn bf16_round(v: f32) -> f32 {
    if v.is_nan() {
        return v;
    }
    let b = v.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// A file's per-tensor scale.
pub(crate) fn scalar(ck: &Checkpoint, name: &str) -> Result<f32> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == 1, "{name}: {} values, expected one", v.len());
    Ok(v[0])
}

/// A file's small tensor (F32 on the GPU).
pub(crate) fn small(e: &Engine, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    Tensor::from_f32(&e.dev, [v.len()], &v)
}

/// x (F32 [n, k]) . W^T for a bf16 weight (an F32 one multiplied in F32), F32 out.
pub(crate) fn bf16_mm(e: &Engine, x: &Tensor, w: &Weight) -> Result<Tensor> {
    if w.dt == DType::F32 {
        return ops::matmul(e, x, w, Precision::F32);
    }
    ops::matmul(e, &ops::cast(e, x, DType::BF16)?, w, Precision::F32)
}

impl Linear {
    /// The linear `pre` (its `pre.weight` and its format's scales), in one of the formats `takes` (`who`: the model,
    /// for the refusal), multiplied as `product` says.
    pub(crate) fn load(
        e: &Engine,
        ck: &Checkpoint,
        pre: &str,
        res: Residency,
        takes: &[Format],
        product: Product,
        who: &str,
    ) -> Result<Linear> {
        let name = format!("{pre}.weight");
        let format = format_of(ck, pre)
            .map_err(|what| Error::Checkpoint(format!("{name} is {what}: not a format {who} takes")))?;
        ensure!(
            takes.contains(&format),
            "{name} is {}: {who} takes {} weights",
            format.name(),
            takes.iter().map(|f| f.name()).collect::<Vec<_>>().join(", ")
        );
        // (an fp16 weight rounded to bf16 as it is read: multiplied as a bf16 one is)
        let convert = if ck.get(&name)?.dtype == FileDType::F16 {
            Convert::F16ToBf16
        } else {
            Convert::None
        };
        let w = e.weights.add(res, ck, &name, convert)?;
        // its sizes, and its scales' against them: the kernels read a scale for each row (int8) or each 16 values
        // (NVFP4) of the weight, and int8's rotation works on whole groups of 256 inputs
        let [n, kw] = w.shape.dims2(&name)?;
        let k = if format == Format::Nvfp4 { kw * 2 } else { kw };
        match format {
            Format::Int8 => ensure!(
                k.is_multiple_of(256),
                "{name}: {k} inputs, not a multiple of the 256 its rotation works on"
            ),
            Format::Nvfp4 => ensure!(k.is_multiple_of(16), "{name}: {k} inputs, not a multiple of 16"),
            _ => {}
        }
        // (the activations' scale, for a native product; a file without one: worked out from each input when the layer
        // is tagged as quantized (such a layer's input quantized with the scale max |x| gives), else the weight
        // expanded and multiplied in bf16, as an untagged layer is)
        // (a layer the file marks `full_precision_matrix_mult`: its weight expanded and multiplied in bf16 whatever the
        // product)
        let conf = layer_conf(ck, pre).map_err(Error::Checkpoint)?;
        let full = conf.as_ref().is_some_and(|c| c["full_precision_matrix_mult"] == true);
        let product = if full && product == Product::Native {
            Product::Bf16
        } else {
            product
        };
        let dynamic =
            product == Product::Native && !ck.tensors.contains_key(&format!("{pre}.input_scale")) && conf.is_some();
        let input = |product: Product| -> Result<Option<f32>> {
            let name = format!("{pre}.input_scale");
            match product {
                Product::Native if ck.tensors.contains_key(&name) => scalar(ck, &name).map(Some),
                _ => Ok(None),
            }
        };
        let q = match format {
            Format::Bf16 => Q::Bf16(w),
            Format::Fp8 => Q::Fp8 {
                w,
                scale: scalar(ck, &format!("{pre}.weight_scale"))?,
                input: input(product)?,
                dynamic,
            },
            Format::Int8 => {
                let scale = small(e, ck, &format!("{pre}.weight_scale"))?;
                ensure!(
                    scale.numel() == n,
                    "{pre}.weight_scale: {} values for the weight's {n} rows",
                    scale.numel()
                );
                Q::Int8 { w, scale }
            }
            Format::Nvfp4 => {
                let scales = e.weights.add(res, ck, &format!("{pre}.weight_scale"), Convert::None)?;
                ensure!(
                    scales.dt == DType::F8E4M3 && ops::fp8::nvfp4_scales(n, k) == Some(scales.shape.numel()),
                    "{pre}.weight_scale: {:?} {:?}, not the block scales of a {n} x {k} weight",
                    scales.dt,
                    scales.shape
                );
                Q::Nvfp4 {
                    w,
                    scales,
                    global: scalar(ck, &format!("{pre}.weight_scale_2"))?,
                    input: input(product)?,
                    dynamic,
                }
            }
        };
        // AWQ's input scale, one an input
        let pq = format!("{pre}.pre_quant_scale");
        let pre = if ck.tensors.contains_key(&pq) {
            let t = small(e, ck, &pq)?;
            ensure!(t.numel() == k, "{pq}: {} values for the weight's {k} inputs", t.numel());
            Some(t)
        } else {
            None
        };
        Ok(Linear { q, product, pre })
    }

    /// Its sizes are what its model reads it at: `n` outputs of `k` inputs (`what`: the layer, for the refusal). The
    /// models' own kernels read a product by the model's sizes, not by the weight's.
    pub(crate) fn expect(&self, n: usize, k: usize, what: &str) -> Result<()> {
        ensure!(
            self.dims() == [n, k],
            "{what}: a {:?} weight where the model has {n} outputs of {k} inputs",
            self.dims()
        );
        Ok(())
    }

    /// Its parked weights (fetched for a streamed pass, held by a resident model).
    pub(crate) fn weights(&self) -> Vec<Weight> {
        match &self.q {
            Q::Bf16(w) | Q::Fp8 { w, .. } | Q::Int8 { w, .. } => vec![w.clone()],
            Q::Nvfp4 { w, scales, .. } => vec![w.clone(), scales.clone()],
        }
    }

    /// Its output and input widths [n, k] (an NVFP4 weight holds two values a byte).
    pub(crate) fn dims(&self) -> [usize; 2] {
        let s = &self.weights()[0].shape.0;
        match self.q {
            Q::Nvfp4 { .. } => [s[0], s[1] * 2],
            _ => [s[0], s[1]],
        }
    }

    /// An int8 convrot linear's weight and row scales (for kernels that fuse its product); none for one with an input
    /// scale, which such kernels would skip (it goes through `mm`).
    pub(crate) fn int8(&self) -> Option<(&Weight, &Tensor)> {
        if self.pre.is_some() {
            return None;
        }
        match &self.q {
            Q::Int8 { w, scale } => Some((w, scale)),
            _ => None,
        }
    }

    /// An NVFP4 linear's weight, block scales, global scale and input scale, when it multiplies in fp4 (natively, on
    /// a GPU that does), and has no AWQ input scale (see `int8`).
    pub(crate) fn fp4(&self, e: &Engine) -> Option<(&Weight, &Weight, f32, f32)> {
        if self.pre.is_some() {
            return None;
        }
        match &self.q {
            Q::Nvfp4 {
                w,
                scales,
                global,
                input: Some(input),
                ..
            } if fp8::has_fp4(e) => Some((w, scales, *global, *input)),
            _ => None,
        }
    }

    /// x (F32 [n, k]) . W^T, F32 out (x scaled by the AWQ input scale first, when there is one).
    pub(crate) fn mm(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        match &self.pre {
            Some(s) => self.product(e, &ops::scale_cols_bf16(e, x, s)?),
            None => self.product(e, x),
        }
    }

    /// `mm` for a few rows (decoding): an int8 convrot weight through a GEMV that reads it once (the input rotated into
    /// its basis, the product in F32); other formats, and more rows, as `mm`.
    pub(crate) fn mm_few(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let [rows, k] = x.shape.dims2("linear input")?;
        if let Some((w, s)) = self.int8()
            && rows <= 4
            && k.is_multiple_of(512)
        {
            let (wp, _, _) = crate::ops::MatB::operand(w, e)?;
            let n = w.shape.dims2("int8 weight")?[0];
            let xr = crate::models::qwen35::lm::rot256(e, x)?;
            return crate::models::qwen35::lm::int8_rows(e, &xr, wp, s.ptr(), n, k);
        }
        self.mm(e, x)
    }

    /// `step` on x, then this linear's product (`mm`). int8 convrot fuses SwiGLU into its input's rotation and
    /// quantization (the product in shared memory, never written out); other formats run the step on its own, with
    /// the same arithmetic.
    pub(crate) fn mm_step(&self, e: &Engine, x: &Tensor, step: Step) -> Result<Tensor> {
        match (step, &self.q) {
            (Step::SwiGlu { up }, Q::Int8 { w, scale })
                if self.pre.is_none()
                    && self.product != Product::F32
                    && x.shape == up.shape
                    && x.shape.0.last().is_some_and(|&k| k <= 24_576) =>
            {
                int8_mm(e, x, Some(up), w, scale)
            }
            (Step::SwiGlu { up }, _) => self.mm(e, &ops::mul(e, &ops::silu(e, x)?, up)?),
        }
    }

    /// The product alone, by format.
    fn product(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let native = self.product == Product::Native;
        match &self.q {
            Q::Bf16(w) if self.product == Product::F32 => {
                ops::matmul(e, x, &ops::cast(e, &e.weights.view(w)?, DType::F32)?, Precision::F32)
            }
            Q::Bf16(w) => bf16_mm(e, x, w),
            Q::Fp8 {
                w,
                scale,
                input: Some(input),
                ..
            } if native && fp8::has_fp8(e) => fp8::matmul_fp8(e, &fp8::quantize_e4m3(e, x, *input)?, w, input * scale),
            Q::Fp8 {
                w,
                scale,
                dynamic: true,
                ..
            } if native && fp8::has_fp8(e) => {
                let s = fp8::dynamic_scale(e, x, 448.0, *scale)?;
                fp8::matmul_fp8_a(e, &fp8::quantize_e4m3_dyn(e, x, &s)?, w, fp8::Alpha::of(&s))
            }
            Q::Fp8 { w, scale, .. } => ops::matmul(
                e,
                &ops::cast(e, x, DType::BF16)?,
                &fp8::e4m3_to_bf16(e, w, *scale)?,
                Precision::F32,
            ),
            // (a text encoder's int8 layer: dequantized, rotated back and rounded to bf16, then multiplied with the
            // input as it is)
            Q::Int8 { w, scale } if self.product == Product::F32 => {
                ops::matmul(e, x, &int8_bf16_f32(e, w, scale)?, Precision::F32)
            }
            Q::Int8 { w, scale } => int8_mm(e, x, None, w, scale),
            Q::Nvfp4 {
                w,
                scales,
                global,
                input: Some(input),
                ..
            } if native && fp8::has_fp4(e) => {
                fp8::matmul_nvfp4(e, &fp8::quantize_nvfp4(e, x, *input)?, w, scales, input * global)
            }
            Q::Nvfp4 {
                w,
                scales,
                global,
                dynamic: true,
                ..
            } if native && fp8::has_fp4(e) => {
                let s = fp8::dynamic_scale(e, x, 6.0 * 448.0, *global)?;
                fp8::matmul_nvfp4_to(
                    e,
                    &fp8::quantize_nvfp4_dyn(e, x, &s)?,
                    w,
                    scales,
                    fp8::Alpha::of(&s),
                    DType::F32,
                )
            }
            Q::Nvfp4 { w, scales, global, .. } => ops::matmul(
                e,
                &ops::cast(e, x, DType::BF16)?,
                &fp8::nvfp4_to_bf16(e, w, scales, *global)?,
                Precision::F32,
            ),
        }
    }

    /// This linear with a LoRA patch merged: bf16 stays bf16; fp8 and int8 become bf16 (dequantized, the patch added)
    /// unless `keep` (requantized in their format: their speed); NVFP4 stays NVFP4 (requantized for its fp4 product).
    /// The merged weights are parked, their handles in `owned`.
    pub(crate) fn merge(&self, e: &Engine, p: &Patch, keep: bool, owned: &mut Owned) -> Result<Linear> {
        use crate::models::lora::Mat;
        // an AWQ weight is the original's columns divided by the input scale: a patch made for the original would
        // need the same division, which is not done here
        ensure!(
            self.pre.is_none(),
            "a LoRA on a linear with an AWQ input scale is not supported"
        );
        let q = match &self.q {
            Q::Bf16(w) => Q::Bf16(park(e, &merge_plain(e, &Mat::W(w.clone()), p)?, owned)?),
            Q::Fp8 {
                w,
                scale,
                input,
                dynamic,
            } if keep => {
                let (q, s) = merge_fp8_keep(e, w, *scale, p)?;
                Q::Fp8 {
                    w: park(e, &q, owned)?,
                    scale: s,
                    input: *input,
                    dynamic: *dynamic,
                }
            }
            Q::Fp8 { w, scale, .. } => Q::Bf16(park(e, &merge_fp8(e, w, *scale, p)?, owned)?),
            Q::Int8 { w, scale } if keep => {
                let (q, s) = merge_int8_keep(e, w, scale, p)?;
                Q::Int8 {
                    w: park(e, &q, owned)?,
                    scale: s,
                }
            }
            Q::Int8 { w, scale } => Q::Bf16(park(e, &merge_int8(e, w, scale, p)?, owned)?),
            Q::Nvfp4 {
                w,
                scales,
                global,
                input,
                dynamic,
            } => {
                let (q, sc, g) = merge_nvfp4(e, w, scales, *global, p)?;
                Q::Nvfp4 {
                    w: park(e, &q, owned)?,
                    scales: park(e, &sc, owned)?,
                    global: g,
                    input: *input,
                    dynamic: *dynamic,
                }
            }
        };
        Ok(Linear {
            q,
            product: self.product,
            pre: None,
        })
    }
}

/// The widest F32 row a kernel holds in shared memory: 96 KiB, which every supported GPU allows.
const ROW_IN_SMEM: usize = 24_576;

/// The rows `int8_mm` rotates at a time where one does not fit in shared memory.
const SCRATCH_ROWS: usize = 2048;

/// x (F32 [n, k]) . W^T for an int8 convrot weight: x rotated and quantized a row at a time, multiplied in int8, the
/// product scaled back by both rows' scales; F32 out.
/// x (or, with `up`, silu(x) * up: SwiGLU) rotated and quantized to int8 a row, times the int8 convrot weight.
fn int8_mm(e: &Engine, x: &Tensor, up: Option<&Tensor>, w: &Weight, scale: &Tensor) -> Result<Tensor> {
    use crate::models::moss::dit::MOSS;
    let dev = &e.dev;
    let [n, k] = x.shape.dims2("int8 linear input")?;
    ensure!(
        k % 256 == 0,
        "an int8 convrot linear takes {k} columns, not whole groups of 256"
    );
    let (q8, xs) = (
        Tensor::alloc(dev, DType::I8, [n, k])?,
        Tensor::alloc(dev, DType::F32, [n])?,
    );
    let (xp, qp, sp, ki) = (x.ptr(), q8.ptr(), xs.ptr(), k as i32);
    // SwiGLU: the product made in shared memory
    if let Some(up) = up {
        ensure!(
            k <= ROW_IN_SMEM,
            "a fused SwiGLU int8 linear of {k} columns ({ROW_IN_SMEM} at most)"
        );
        let f = dev.function(&MOSS, "moss_rq_swiglu")?;
        crate::launch::allow_smem(&f, 4 * ROW_IN_SMEM as u32)?;
        let upp = up.ptr();
        launch(
            dev,
            &f,
            (n as u32, 1, 1),
            256,
            (k * 4) as u32,
            &mut [arg(&xp), arg(&upp), arg(&qp), arg(&sp), arg(&ki)],
        )?;
    // each row rotated in shared memory
    } else if k <= ROW_IN_SMEM {
        let f = dev.function(&MOSS, "moss_rq")?;
        crate::launch::allow_smem(&f, 4 * ROW_IN_SMEM as u32)?;
        launch(
            dev,
            &f,
            (n as u32, 1, 1),
            256,
            (k * 4) as u32,
            &mut [arg(&xp), arg(&qp), arg(&sp), arg(&ki)],
        )?;
    // or, too wide for it (MiniMax-H3's MLP, 25,600), in a scratch row of the GPU's memory, some rows at a time: for all
    // of them it would be as large as x
    } else {
        let some = SCRATCH_ROWS.min(n);
        let scratch = Tensor::alloc(dev, DType::F32, [some, k])?;
        for r in (0..n).step_by(some) {
            let rows = some.min(n - r);
            let (x, q8, xs) = (x.slice0(r, rows)?, q8.slice0(r, rows)?, xs.slice0(r, rows)?);
            let (xp, rp, qp, sp) = (x.ptr(), scratch.ptr(), q8.ptr(), xs.ptr());
            launch(
                dev,
                &dev.function(&MOSS, "moss_rq_g")?,
                (rows as u32, 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&rp), arg(&qp), arg(&sp), arg(&ki)],
            )?;
        }
    }
    let c = ops::matmul(e, &q8, w, Precision::F32)?;
    drop(q8);
    let m = c.shape.0[1];
    // (each value scaled where it is: the product is as large as anything a step makes)
    let o = c.retyped(DType::F32)?;
    let (cp, wsp, op, mi, nn) = (c.ptr(), scale.ptr(), o.ptr(), m as i32, (n * m) as i64);
    launch(
        dev,
        &dev.function(&MOSS, "moss_dq")?,
        (blocks_for(n * m), 1, 1),
        256,
        0,
        &mut [arg(&cp), arg(&sp), arg(&wsp), arg(&op), arg(&mi), arg(&nn)],
    )?;
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An int8 linear's parts at Ideogram 4.6's sizes (4,763 rows), each timed alone: the input's rotation and
    /// quantization, the int8 product, the int32 product's scaling back to f32 (development measure: `cargo test
    /// --release int8_mm_parts -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn int8_mm_parts() {
        use crate::models::moss::dit::MOSS;
        let Some(e) = crate::testing::engine() else { return };
        let dev = &e.dev;
        let n = 4763usize;
        let time = |f: &dyn Fn() -> Result<()>| -> f64 {
            f().unwrap();
            dev.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..10 {
                f().unwrap();
            }
            dev.synchronize().unwrap();
            t.elapsed().as_secs_f64() * 1e3 / 10.0
        };
        let mut tot = [0f64; 3];
        for (m, k, per) in [
            (13824usize, 4608usize, 1.0),
            (4608, 4608, 1.0),
            (12288, 4608, 2.0),
            (4608, 12288, 1.0),
        ] {
            let x = Tensor::zeros(dev, DType::F32, [n, k]).unwrap();
            let w = Tensor::zeros(dev, DType::I8, [m, k]).unwrap();
            let ws = Tensor::zeros(dev, DType::F32, [m]).unwrap();
            let q8 = Tensor::alloc(dev, DType::I8, [n, k]).unwrap();
            let xs = Tensor::alloc(dev, DType::F32, [n]).unwrap();
            let (xp, qp, sp, ki) = (x.ptr(), q8.ptr(), xs.ptr(), k as i32);
            let rq = time(&|| {
                if k * 4 < 48 * 1024 {
                    launch(
                        dev,
                        &dev.function(&MOSS, "moss_rq")?,
                        (n as u32, 1, 1),
                        256,
                        (k * 4) as u32,
                        &mut [arg(&xp), arg(&qp), arg(&sp), arg(&ki)],
                    )
                } else {
                    let scratch = Tensor::alloc(dev, DType::F32, [n, k])?;
                    let rp = scratch.ptr();
                    launch(
                        dev,
                        &dev.function(&MOSS, "moss_rq_g")?,
                        (n as u32, 1, 1),
                        256,
                        0,
                        &mut [arg(&xp), arg(&rp), arg(&qp), arg(&sp), arg(&ki)],
                    )
                }
            });
            let mm = time(&|| ops::matmul(&e, &q8, &w, Precision::F32).map(|_| ()));
            let c = ops::matmul(&e, &q8, &w, Precision::F32).unwrap();
            let o = Tensor::alloc(dev, DType::F32, [n, m]).unwrap();
            let (cp, wsp, op, mi, nn) = (c.ptr(), ws.ptr(), o.ptr(), m as i32, (n * m) as i64);
            let dq = time(&|| {
                launch(
                    dev,
                    &dev.function(&MOSS, "moss_dq")?,
                    (blocks_for(n * m), 1, 1),
                    256,
                    0,
                    &mut [arg(&cp), arg(&sp), arg(&wsp), arg(&op), arg(&mi), arg(&nn)],
                )
            });
            let tops = 2.0 * (n * m * k) as f64 / mm / 1e9;
            eprintln!(
                "{m} x {k}: quantize {rq:.2} ms, int8 product {mm:.2} ms ({tops:.0} TOPS), back to f32 {dq:.2} ms"
            );
            for (t, v) in tot.iter_mut().zip([rq, mm, dq]) {
                *t += v * per * 34.0;
            }
        }
        eprintln!(
            "a step's 34 blocks: quantize {:.0} ms, int8 products {:.0} ms, back to f32 {:.0} ms",
            tot[0], tot[1], tot[2]
        );
    }

    /// The one-kernel expansion of an int8 convrot weight gives exactly the values dequantizing, rotating back and
    /// rounding to bf16 give (so a text encoder's F32 product is unchanged), over rows of several chunks.
    #[test]
    fn the_int8_expansion_is_the_three_passes() {
        let Some(e) = crate::testing::engine() else { return };
        let (n, k) = (40usize, 1024usize);
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let q: Vec<u8> = (0..n * k)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 56) as u8
            })
            .collect();
        let ws: Vec<f32> = (0..n).map(|i| 0.001 + i as f32 * 3.7e-4).collect();
        let f = write("i8-expand", &[("w", "I8", vec![n, k], q)]);
        let ck = Checkpoint::open(&f).unwrap();
        let w = e.weights.load(&ck, "w", Convert::None).unwrap();
        e.weights.ready().unwrap();
        let wst = Tensor::from_f32(&e.dev, [n], &ws).unwrap();
        let three = crate::models::lora::int8_unrotated(&e, &w, &wst).unwrap();
        let three = ops::cast(&e, &ops::cast(&e, &three, DType::BF16).unwrap(), DType::F32).unwrap();
        let one = int8_bf16_f32(&e, &w, &wst).unwrap();
        let (a, b) = (three.to_f32().unwrap(), one.to_f32().unwrap());
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "the expansions differ"
        );
        assert!(a.iter().any(|v| *v != 0.0));
        let _ = std::fs::remove_file(f);
    }

    /// The grouped expansion: at 256 the same values as the one-kernel expansion; at 16 and 64 the expected values
    /// (dequantized, times its Hadamard matrix kron(h4, ..., h4) / sqrt(g) over each group, rounded to bf16).
    #[test]
    fn the_grouped_int8_expansion_matches_its_hadamard_matrix() {
        let Some(e) = crate::testing::engine() else { return };
        let (n, k) = (24usize, 1024usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let q: Vec<u8> = (0..n * k)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 56) as u8
            })
            .collect();
        let ws: Vec<f32> = (0..n).map(|i| 0.002 + i as f32 * 2.9e-4).collect();
        let f = write("i8-expand-g", &[("w", "I8", vec![n, k], q.clone())]);
        let ck = Checkpoint::open(&f).unwrap();
        let w = e.weights.load(&ck, "w", Convert::None).unwrap();
        e.weights.ready().unwrap();
        let wst = Tensor::from_f32(&e.dev, [n], &ws).unwrap();
        let one = int8_bf16_f32(&e, &w, &wst).unwrap().to_f32().unwrap();
        let g256 = int8_bf16_f32_grouped(&e, &w, &wst, 256).unwrap().to_f32().unwrap();
        assert!(one.iter().zip(&g256).all(|(x, y)| x.to_bits() == y.to_bits()));
        let h4 = [
            [1f64, 1., 1., -1.],
            [1., 1., -1., 1.],
            [1., -1., 1., 1.],
            [-1., 1., 1., 1.],
        ];
        for g in [16usize, 64] {
            // kron(h4, ..., h4)
            let mut h = vec![vec![1f64]];
            while h.len() < g {
                let m = h.len();
                let mut nh = vec![vec![0f64; m * 4]; m * 4];
                for (i, row) in nh.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = h[i / 4][j / 4] * h4[i % 4][j % 4];
                    }
                }
                h = nh;
            }
            let got = int8_bf16_f32_grouped(&e, &w, &wst, g).unwrap().to_f32().unwrap();
            let mut off = 0;
            for r in 0..n {
                for c0 in (0..k).step_by(g) {
                    for j in 0..g {
                        let v: f64 = (0..g)
                            .map(|i| (q[r * k + c0 + i] as i8) as f64 * ws[r] as f64 * h[j][i])
                            .sum::<f64>()
                            / (g as f64).sqrt();
                        let want = bf16r(v as f32);
                        let have = got[r * k + c0 + j];
                        // (the sums' order differs: at most a bf16 step where the value sits on a rounding edge)
                        if have != want {
                            off += 1;
                            let tol = want.abs() / 128.0 + ws[r] * 1e-4;
                            assert!((have - want).abs() <= tol, "g {g}: {have} against {want}");
                        }
                    }
                }
            }
            assert!(off * 1000 < n * k, "g {g}: {off} values a bf16 step off");
        }
        let _ = std::fs::remove_file(f);
    }

    /// f32 rounded to bf16 (nearest, ties to even), as a f32.
    fn bf16r(v: f32) -> f32 {
        let b = v.to_bits();
        f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
    }

    /// A .safetensors file of (name, dtype, shape, bytes).
    fn write(name: &str, ts: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> std::path::PathBuf {
        write_meta(name, ts, None)
    }

    /// `write` with the header's `__metadata__` strings.
    fn write_meta(
        name: &str,
        ts: &[(&str, &str, Vec<usize>, Vec<u8>)],
        meta: Option<serde_json::Value>,
    ) -> std::path::PathBuf {
        let mut h = serde_json::Map::new();
        if let Some(m) = meta {
            h.insert("__metadata__".into(), m);
        }
        let mut data: Vec<u8> = Vec::new();
        for (n, d, sh, b) in ts {
            h.insert(
                n.to_string(),
                serde_json::json!({"dtype": d, "shape": sh, "data_offsets": [data.len(), data.len() + b.len()]}),
            );
            data.extend(b);
        }
        let mut head = serde_json::to_vec(&h).unwrap();
        while !head.len().is_multiple_of(8) {
            head.push(b' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend(head);
        bytes.extend(data);
        let p = std::env::temp_dir().join(format!("pixelago-linear-{}-{name}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((bf16r(*x).to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// A quantized layer's settings, from its tag or the header's `_quantization_metadata` alike, decide its product:
    /// tagged with no input scale, the input's scale is worked out from each input (fp8 here: the product near the
    /// exact one); marked `full_precision_matrix_mult`, its weight is expanded and multiplied in bf16; untagged, as
    /// before (no dynamic scale).
    #[test]
    fn a_layers_settings_decide_its_product() {
        let Some(e) = crate::testing::engine() else { return };
        let (n, k, rows) = (4, 64, 3);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.05).collect();
        let wmax = w.iter().fold(0f32, |a, v| a.max(v.abs()));
        let wscale = wmax / 448.0;
        // (e4m3 bytes of w / wscale, rounded to nearest by the format's own grid)
        let e4m3 = |v: f32| -> u8 {
            (0u8..=0x7e)
                .flat_map(|b| [b, b | 0x80])
                .min_by(|a, b| {
                    let d = |c: u8| (crate::ops::fp8::tests::e4m3(c) as f32 - v).abs();
                    d(*a).total_cmp(&d(*b))
                })
                .unwrap()
        };
        let wq: Vec<u8> = w.iter().map(|v| e4m3(v / wscale)).collect();
        let scale = wscale.to_le_bytes().to_vec();
        let layer = |p: &str| {
            vec![
                (format!("{p}.weight"), "F8_E4M3", vec![n, k], wq.clone()),
                (format!("{p}.weight_scale"), "F32", vec![], scale.clone()),
            ]
        };
        let mut ts: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![];
        for p in ["dyn", "full", "plain"] {
            ts.extend(layer(p));
        }
        let ts: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
            .iter()
            .map(|(a, b, c, d)| (a.as_str(), *b, c.clone(), d.clone()))
            .collect();
        let meta = serde_json::json!({"_quantization_metadata": serde_json::json!({"layers": {
            "dyn": {"format": "float8_e4m3fn"},
            "full": {"format": "float8_e4m3fn", "full_precision_matrix_mult": true},
        }}).to_string()});
        let f = write_meta("settings", &ts, Some(meta));
        let ck = Checkpoint::open(&f).unwrap();
        let load = |pre: &str| Linear::load(&e, &ck, pre, Residency::Load, &ALL, Product::Native, "the test").unwrap();
        let (dynl, full, plain) = (load("dyn"), load("full"), load("plain"));
        assert!(matches!(dynl.q, Q::Fp8 { dynamic: true, .. }) && dynl.product == Product::Native);
        assert!(matches!(full.q, Q::Fp8 { dynamic: false, .. }) && full.product == Product::Bf16);
        assert!(matches!(plain.q, Q::Fp8 { dynamic: false, .. }) && plain.product == Product::Native);
        // the dynamic product against the exact one (fp8's own error: a few percent)
        let x: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.61).sin() * 2.0).collect();
        let mm = |l: &Linear| {
            l.mm(&e, &Tensor::from_f32(&e.dev, [rows, k], &x).unwrap())
                .unwrap()
                .to_f32()
                .unwrap()
        };
        let got = mm(&dynl);
        let (mut num, mut den) = (0f64, 0f64);
        for r in 0..rows {
            for c in 0..n {
                let want: f32 = (0..k).map(|j| x[r * k + j] * w[c * k + j]).sum();
                num += ((got[r * n + c] - want) as f64).powi(2);
                den += (want as f64).powi(2);
            }
        }
        assert!(
            (num / den).sqrt() < 0.06,
            "dynamic fp8 product {:.3} from the exact",
            (num / den).sqrt()
        );
        // the same weight as a layer marked for bf16: the same product bit for bit on a GPU with no fp8 product (or
        // with it switched off), and not on one that has it, for an input scale from the file as for a dynamic one
        let mut fixed = dynl.clone();
        if let Q::Fp8 { input, dynamic, .. } = &mut fixed.q {
            (*input, *dynamic) = (Some(2.0 / 448.0), false);
        }
        let bf16 = mm(&full);
        assert_eq!(got != bf16, fp8::has_fp8(&e), "the dynamic layer's product");
        assert_eq!(mm(&fixed) != bf16, fp8::has_fp8(&e), "the fixed-scale layer's product");
        std::fs::remove_file(f).ok();
    }

    /// `a_layers_settings_decide_its_product` again with the fp8 product switched off, as on a GPU older than sm_89:
    /// in a process of its own, since the switch is read from the environment.
    #[test]
    fn fp8_multiplies_in_bf16_where_there_is_no_fp8_product() {
        if crate::testing::engine().is_none() {
            return;
        }
        let test = "models::linear::tests::a_layers_settings_decide_its_product";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact"])
            .env("PIXELAGO_FP8_BF16", "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && said.contains("1 passed"),
            "{said}{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// AWQ's input scale multiplies the input as bf16 activations do (x rounded to bf16, the product rounded to bf16)
    /// before the product, in whichever format: the scaled linear's product is bit for bit the plain one's on the
    /// input scaled on the host, and near the host's own sum. The accessors fused kernels use refuse it, so they fall
    /// back to `mm`. And SwiGLU as a step is the same arithmetic as around `mm`.
    #[test]
    fn an_awq_input_scale_scales_the_input_before_any_product() {
        let Some(e) = crate::testing::engine() else { return };
        let (n, k, rows) = (3, 256, 2);
        let w: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
        let s: Vec<f32> = (0..k).map(|c| 1.0 + (c % 4) as f32 * 0.25).collect();
        let x: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.37).sin() * 1.3).collect();
        let awq = write(
            "awq",
            &[
                ("l.weight", "BF16", vec![n, k], bf16_bytes(&w)),
                ("l.pre_quant_scale", "BF16", vec![k], bf16_bytes(&s)),
                ("p.weight", "BF16", vec![n, k], bf16_bytes(&w)),
            ],
        );
        let ck = Checkpoint::open(&awq).unwrap();
        let load = |pre: &str| {
            Linear::load(
                &e,
                &ck,
                pre,
                Residency::Load,
                &[Format::Bf16],
                Product::Bf16,
                "the test",
            )
            .unwrap()
        };
        let (scaled, plain) = (load("l"), load("p"));
        let xt = Tensor::from_f32(&e.dev, [rows, k], &x).unwrap();
        let got = scaled.mm(&e, &xt).unwrap().to_f32().unwrap();

        let xs: Vec<f32> = x.iter().enumerate().map(|(i, v)| bf16r(bf16r(*v) * s[i % k])).collect();
        let want = plain
            .mm(&e, &Tensor::from_f32(&e.dev, [rows, k], &xs).unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert_eq!(
            got, want,
            "the scaled product is the plain one on the host-scaled input"
        );
        for r in 0..rows {
            for o in 0..n {
                let sum: f64 = (0..k).map(|c| xs[r * k + c] as f64 * w[o * k + c] as f64).sum();
                assert!(
                    (got[r * n + o] as f64 - sum).abs() < 1e-3,
                    "row {r} out {o}: {} vs {sum}",
                    got[r * n + o]
                );
            }
        }
        assert_ne!(
            got,
            plain.mm(&e, &xt).unwrap().to_f32().unwrap(),
            "the scale is applied"
        );

        // an int8 convrot linear with the scale: not handed to fused kernels
        let tag = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.to_vec();
        let i8f = write(
            "awq8",
            &[
                ("q.weight", "I8", vec![n, k], vec![1u8; n * k]),
                ("q.weight_scale", "F32", vec![n], 1f32.to_le_bytes().repeat(n)),
                ("q.comfy_quant", "U8", vec![tag.len()], tag.clone()),
                ("q.pre_quant_scale", "BF16", vec![k], bf16_bytes(&s)),
                ("r.weight", "I8", vec![n, k], vec![1u8; n * k]),
                ("r.weight_scale", "F32", vec![n], 1f32.to_le_bytes().repeat(n)),
                ("r.comfy_quant", "U8", vec![tag.len()], tag),
            ],
        );
        let ck8 = Checkpoint::open(&i8f).unwrap();
        let load8 = |pre: &str| {
            Linear::load(
                &e,
                &ck8,
                pre,
                Residency::Load,
                &[Format::Int8],
                Product::Bf16,
                "the test",
            )
            .unwrap()
        };
        assert!(load8("q").int8().is_none(), "a scaled int8 linear goes through mm");
        assert!(load8("r").int8().is_some());

        // SwiGLU as a step: silu(gate) * up, then the product, as a model would write it around mm
        let gate = Tensor::from_f32(&e.dev, [rows, k], &x.iter().map(|v| v * 0.7).collect::<Vec<_>>()).unwrap();
        let stepped = plain
            .mm_step(&e, &gate, Step::SwiGlu { up: &xt })
            .unwrap()
            .to_f32()
            .unwrap();
        let around = plain
            .mm(&e, &ops::mul(&e, &ops::silu(&e, &gate).unwrap(), &xt).unwrap())
            .unwrap()
            .to_f32()
            .unwrap();
        assert_eq!(stepped, around);

        for p in [awq, i8f] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// An int8 convrot product of rows of any width is that of each row alone, wherever the rows are rotated: in shared
    /// memory (up to 24,576 wide), or `SCRATCH_ROWS` at a time in the GPU's.
    #[test]
    fn an_int8_products_rows_do_not_depend_on_each_other() {
        let Some(e) = crate::testing::engine() else { return };
        for (k, rows) in [(12_288usize, 9usize), (ROW_IN_SMEM, 5), (25_600, SCRATCH_ROWS + 3)] {
            let n = 4usize;
            let q: Vec<u8> = (0..n * k).map(|i| (i * 7919 % 251) as u8).collect();
            let scales: Vec<u8> = (0..n).flat_map(|i| (0.01f32 * (i + 1) as f32).to_le_bytes()).collect();
            let f = write(
                &format!("wide{k}"),
                &[("w", "I8", vec![n, k], q), ("s", "F32", vec![n], scales)],
            );
            let ck = Checkpoint::open(&f).unwrap();
            let w = e.weights.load(&ck, "w", Convert::None).unwrap();
            let s = Tensor::from_f32(&e.dev, [n], &(1..=n).map(|i| 0.01 * i as f32).collect::<Vec<_>>()).unwrap();
            let x: Vec<f32> = (0..rows * k).map(|i| ((i % 9973) as f32 * 0.37).sin()).collect();
            let xt = Tensor::from_f32(&e.dev, [rows, k], &x).unwrap();
            let all = int8_mm(&e, &xt, None, &w, &s).unwrap();
            assert_eq!(all.dt, DType::F32);
            let all = all.to_f32().unwrap();
            for r in [0, 1, rows / 2, rows - 2, rows - 1] {
                let one = Tensor::from_f32(&e.dev, [1, k], &x[r * k..(r + 1) * k]).unwrap();
                let one = int8_mm(&e, &one, None, &w, &s).unwrap().to_f32().unwrap();
                assert_eq!(all[r * n..(r + 1) * n], one[..], "row {r} of {k}");
                assert!(one.iter().any(|v| *v != 0.0));
            }
            // (and the kernel that rotates in shared memory rounds as the one that does in the GPU's)
            if k <= ROW_IN_SMEM {
                let dev = &e.dev;
                let scratch = Tensor::alloc(dev, DType::F32, [rows, k]).unwrap();
                let rounded = |wide: bool| -> (Vec<u8>, Vec<f32>) {
                    let q8 = Tensor::alloc(dev, DType::I8, [rows, k]).unwrap();
                    let xs = Tensor::alloc(dev, DType::F32, [rows]).unwrap();
                    let (xp, rp, qp, sp, ki) = (xt.ptr(), scratch.ptr(), q8.ptr(), xs.ptr(), k as i32);
                    let moss = &crate::models::moss::dit::MOSS;
                    if wide {
                        let f = dev.function(moss, "moss_rq_g").unwrap();
                        let args = &mut [arg(&xp), arg(&rp), arg(&qp), arg(&sp), arg(&ki)];
                        launch(dev, &f, (rows as u32, 1, 1), 256, 0, args).unwrap();
                    } else {
                        let f = dev.function(moss, "moss_rq").unwrap();
                        crate::launch::allow_smem(&f, 4 * ROW_IN_SMEM as u32).unwrap();
                        let args = &mut [arg(&xp), arg(&qp), arg(&sp), arg(&ki)];
                        launch(dev, &f, (rows as u32, 1, 1), 256, (k * 4) as u32, args).unwrap();
                    }
                    (q8.to_bytes().unwrap(), xs.to_f32().unwrap())
                };
                assert!(rounded(true) == rounded(false), "{k}: the two kernels round alike");
            }
            let _ = std::fs::remove_file(f);
        }
    }
}
