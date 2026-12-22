//! FP8 (e4m3) products and quantized weights, as fp8 checkpoints use them (kernels/fp8.cu, cuBLASLt):
//! - `quantize_e4m3`: activations to e4m3 with a fixed scale (a checkpoint's `input_scale`), clamped to ±448;
//! - `matmul_fp8`: C = X . W^T on e4m3 operands with F32 accumulation and output, times `alpha` (the product of the
//!   input's and the weight's scales), as torch's `_scaled_mm`;
//! - `e4m3_to_bf16`, `nvfp4_to_bf16`: weights expanded to bf16, for a bf16 product;
//! - `quantize_nvfp4`, `matmul_nvfp4`: activations to NVFP4 and the block-scaled fp4 product (sm_100/120).
//!
//! The kernels are their own source, compiled only when a model with fp8 or NVFP4 weights runs. They compile for any
//! GPU the engine runs on; the fp8 product needs sm_89 or newer (`has_fp8`), the fp4 product sm_100 or newer
//! (`has_fp4`). An older GPU multiplies the weights expanded to bf16.

use std::collections::HashMap;
use std::sync::Mutex;

use cudarc::cublaslt::sys as lt;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::ops::MatB;
use crate::tensor::{DType, Tensor};

pub(crate) static FP8: KernelSource = KernelSource {
    name: "fp8",
    src: include_str!("../../kernels/fp8.cu"),
    no_fma: false,
};

/// `x` (F32, an even number of values) / `scale`, as e4m3 (the shape kept).
pub fn quantize_e4m3(e: &Engine, x: &Tensor, scale: f32) -> Result<Tensor> {
    ensure!(x.dt == DType::F32, "quantize_e4m3: takes F32, got {:?}", x.dt);
    ensure!(
        x.numel().is_multiple_of(2),
        "quantize_e4m3: an odd number of values ({})",
        x.numel()
    );
    let q = Tensor::alloc(&e.dev, DType::F8E4M3, x.shape.clone())?;
    let f = e.dev.function(&FP8, "quant_e4m3")?;
    let (xp, qp, inv, pairs) = (x.ptr(), q.ptr(), 1.0f32 / scale, (x.numel() / 2) as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(pairs as usize), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&qp), arg(&inv), arg(&pairs)],
    )?;
    Ok(q)
}

/// e4m3 values (a weight's bytes on the GPU) times `scale`, as bf16: bf16(value) * bf16(scale), rounded to bf16.
pub fn e4m3_to_bf16(e: &Engine, w: &impl MatB, scale: f32) -> Result<Tensor> {
    let (wp, dt, shape) = w.operand(e)?;
    ensure!(dt == DType::F8E4M3, "e4m3_to_bf16: takes e4m3, got {dt:?}");
    let o = Tensor::alloc(&e.dev, DType::BF16, shape.clone())?;
    let f = e.dev.function(&FP8, "e4m3_to_bf16")?;
    let (op, n) = (o.ptr(), shape.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&wp), arg(&op), arg(&scale), arg(&n)],
    )?;
    Ok(o)
}

/// e4m3 values times `scale`, as F32 (for checks).
pub fn e4m3_to_f32(e: &Engine, w: &impl MatB, scale: f32) -> Result<Tensor> {
    let (wp, dt, shape) = w.operand(e)?;
    ensure!(dt == DType::F8E4M3, "e4m3_to_f32: takes e4m3, got {dt:?}");
    let o = Tensor::alloc(&e.dev, DType::F32, shape.clone())?;
    let f = e.dev.function(&FP8, "e4m3_to_f32")?;
    let (op, n) = (o.ptr(), shape.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&wp), arg(&op), arg(&scale), arg(&n)],
    )?;
    Ok(o)
}

/// The block scales a [rows, cols] NVFP4 matrix has, in cuBLAS's blocked layout: one for each 16 values, the
/// [rows, cols / 16] scale matrix padded to tiles of 128 rows by 4 columns. None when the count does not fit.
pub fn nvfp4_scales(rows: usize, cols: usize) -> Option<usize> {
    (rows.div_ceil(128).checked_mul(128)?).checked_mul((cols / 16).div_ceil(4).checked_mul(4)?)
}

/// NVFP4 weights (`packed`: [rows, cols / 2] bytes, two values each, high nibble first; `block_scales`: e4m3 bytes in
/// cuBLAS's blocked layout, one per 16 values; `global`: the tensor's scale) as bf16 [rows, cols].
pub fn nvfp4_to_bf16(e: &Engine, packed: &impl MatB, block_scales: &impl MatB, global: f32) -> Result<Tensor> {
    let (wp, dt, shape) = packed.operand(e)?;
    let (sp, sdt, sshape) = block_scales.operand(e)?;
    ensure!(
        dt == DType::U8 && sdt == DType::F8E4M3,
        "nvfp4_to_bf16: takes bytes and e4m3 scales, got {dt:?} and {sdt:?}"
    );
    let [rows, half] = shape.dims2("nvfp4 weight")?;
    let cols = half * 2;
    ensure!(cols % 16 == 0, "nvfp4_to_bf16: {cols} columns is not a multiple of 16");
    // (the kernel reads a scale for every 16 values, wherever the blocked layout puts it)
    ensure!(
        nvfp4_scales(rows, cols).is_some_and(|need| sshape.numel() >= need),
        "nvfp4_to_bf16: {:?} block scales for a {rows} x {cols} weight",
        sshape
    );
    let o = Tensor::alloc(&e.dev, DType::BF16, [rows, cols])?;
    let f = e.dev.function(&FP8, "nvfp4_to_bf16")?;
    let (op, r, c) = (o.ptr(), rows as u64, cols as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(rows * cols), 1, 1),
        256,
        0,
        &mut [arg(&wp), arg(&sp), arg(&global), arg(&op), arg(&r), arg(&c)],
    )?;
    Ok(o)
}

/// The cuBLASLt handle, its workspace, and the algorithm it chose for each product's shape.
struct Lt {
    handle: lt::cublasLtHandle_t,
    workspace: cudarc::driver::sys::CUdeviceptr,
    size: usize,
    /// (n, m, k, fp4, bf16 output)
    algos: HashMap<(usize, usize, usize, bool, bool, bool), lt::cublasLtMatmulAlgo_t>,
}

unsafe impl Send for Lt {}

static LT: Mutex<Option<Lt>> = Mutex::new(None);

fn ok(s: lt::cublasStatus_t, what: &str) -> Result<()> {
    if s == lt::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::Cuda(format!("{what}: {s:?}")))
    }
}

/// A product's descriptors: the operation (TN: the weight transposed, F32 compute and scale) and the layouts.
struct Descs {
    op: lt::cublasLtMatmulDesc_t,
    a: lt::cublasLtMatrixLayout_t,
    b: lt::cublasLtMatrixLayout_t,
    d: lt::cublasLtMatrixLayout_t,
}

impl Drop for Descs {
    fn drop(&mut self) {
        unsafe {
            lt::cublasLtMatrixLayoutDestroy(self.a);
            lt::cublasLtMatrixLayoutDestroy(self.b);
            lt::cublasLtMatrixLayoutDestroy(self.d);
            lt::cublasLtMatmulDescDestroy(self.op);
        }
    }
}

/// The operands' format: e4m3 with per-tensor scales (alpha), or NVFP4 with block scales (the weight's, the input's:
/// device pointers in cuBLAS's blocked layout).
#[derive(Clone, Copy)]
enum Operands {
    E4m3,
    Nvfp4 { w_scales: u64, x_scales: u64 },
}

fn descs(n: usize, m: usize, k: usize, ops: Operands, out: DType) -> Result<Descs> {
    let mut d = Descs {
        op: std::ptr::null_mut(),
        a: std::ptr::null_mut(),
        b: std::ptr::null_mut(),
        d: std::ptr::null_mut(),
    };
    unsafe {
        ok(
            lt::cublasLtMatmulDescCreate(
                &mut d.op,
                lt::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                lt::cudaDataType::CUDA_R_32F,
            ),
            "cublasLtMatmulDescCreate",
        )?;
        let t = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
        let nt = cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N;
        let size = std::mem::size_of::<cudarc::cublas::sys::cublasOperation_t>();
        ok(
            lt::cublasLtMatmulDescSetAttribute(
                d.op,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &t as *const _ as *const _,
                size,
            ),
            "TRANSA",
        )?;
        ok(
            lt::cublasLtMatmulDescSetAttribute(
                d.op,
                lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &nt as *const _ as *const _,
                size,
            ),
            "TRANSB",
        )?;
        // column-major: A is the weight (k x m, read transposed), B the input (k x n), D the output (m x n)
        let dt = match ops {
            Operands::E4m3 => lt::cudaDataType::CUDA_R_8F_E4M3,
            Operands::Nvfp4 { w_scales, x_scales } => {
                use lt::cublasLtMatmulDescAttributes_t as A;
                let mode = lt::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                let ms = std::mem::size_of::<lt::cublasLtMatmulMatrixScale_t>();
                ok(
                    lt::cublasLtMatmulDescSetAttribute(
                        d.op,
                        A::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                        &mode as *const _ as *const _,
                        ms,
                    ),
                    "A scale mode",
                )?;
                ok(
                    lt::cublasLtMatmulDescSetAttribute(
                        d.op,
                        A::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                        &mode as *const _ as *const _,
                        ms,
                    ),
                    "B scale mode",
                )?;
                ok(
                    lt::cublasLtMatmulDescSetAttribute(
                        d.op,
                        A::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        &w_scales as *const u64 as *const _,
                        8,
                    ),
                    "A scales",
                )?;
                ok(
                    lt::cublasLtMatmulDescSetAttribute(
                        d.op,
                        A::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        &x_scales as *const u64 as *const _,
                        8,
                    ),
                    "B scales",
                )?;
                lt::cudaDataType::CUDA_R_4F_E2M1
            }
        };
        ok(
            lt::cublasLtMatrixLayoutCreate(&mut d.a, dt, k as u64, m as u64, k as i64),
            "layout A",
        )?;
        ok(
            lt::cublasLtMatrixLayoutCreate(&mut d.b, dt, k as u64, n as u64, k as i64),
            "layout B",
        )?;
        ok(
            lt::cublasLtMatrixLayoutCreate(
                &mut d.d,
                if out == DType::BF16 {
                    lt::cudaDataType::CUDA_R_16BF
                } else {
                    lt::cudaDataType::CUDA_R_32F
                },
                m as u64,
                n as u64,
                m as i64,
            ),
            "layout D",
        )?;
    }
    Ok(d)
}

/// A product's alpha (and its beta, 0): a host value, or [alpha, beta] F32 on the GPU (`dynamic_scale`'s, from its
/// second value on), which cuBLASLt reads there.
#[derive(Clone, Copy)]
pub enum Alpha {
    Host(f32),
    Device(u64),
}

impl Alpha {
    /// `dynamic_scale`'s alpha and beta.
    pub fn of(s: &Tensor) -> Alpha {
        Alpha::Device(s.ptr() + 4)
    }
}

/// C (F32, n x m) = alpha * X . W^T, X e4m3 (n x k) and W e4m3 (m x k), everything row-major; k a multiple of 16.
pub fn matmul_fp8(e: &Engine, x: &Tensor, w: &impl MatB, alpha: f32) -> Result<Tensor> {
    matmul_fp8_a(e, x, w, Alpha::Host(alpha))
}

/// `matmul_fp8` with its alpha on the host or the GPU.
pub fn matmul_fp8_a(e: &Engine, x: &Tensor, w: &impl MatB, alpha: Alpha) -> Result<Tensor> {
    let [n, k] = x.shape.dims2("fp8 matmul input")?;
    let (wp, wdt, wshape) = w.operand(e)?;
    let [m, k2] = wshape.dims2("fp8 matmul weight")?;
    ensure!(k == k2, "fp8 matmul: input has {k} columns, weight has {k2}");
    ensure!(
        x.dt == DType::F8E4M3 && wdt == DType::F8E4M3,
        "fp8 matmul: takes e4m3, got {:?} and {wdt:?}",
        x.dt
    );
    ensure!(k % 16 == 0, "fp8 matmul: k = {k} is not a multiple of 16");
    lt_matmul(e, x.ptr(), wp, n, m, k, alpha, Operands::E4m3, DType::F32)
}

/// Whether a GPU of architecture `arch` ("sm_86") is sm_`first` or newer; an `arch` that does not read so is not.
fn sm_from(arch: &str, first: u32) -> bool {
    arch.strip_prefix("sm_")
        .and_then(|v| v.parse::<u32>().ok())
        .is_some_and(|v| v >= first)
}

/// Whether the GPU multiplies fp8 itself (Ada: sm_89 and newer), so `matmul_fp8` runs; set PIXELAGO_FP8_BF16 to use
/// bf16 products (weights expanded) anyway, as a GPU older than that does.
pub fn has_fp8(e: &Engine) -> bool {
    std::env::var_os("PIXELAGO_FP8_BF16").is_none() && sm_from(e.dev.arch(), 89)
}

/// Whether the GPU multiplies NVFP4 itself (Blackwell: sm_100 and newer), so `matmul_nvfp4` runs; set
/// PIXELAGO_NVFP4_BF16 to use bf16 products (weights expanded) anyway.
pub fn has_fp4(e: &Engine) -> bool {
    std::env::var_os("PIXELAGO_NVFP4_BF16").is_none() && sm_from(e.dev.arch(), 100)
}

/// max |x| over an F32 tensor (read back: a sync).
pub fn absmax(e: &Engine, x: &Tensor) -> Result<f32> {
    ensure!(x.dt == DType::F32, "absmax: takes F32, got {:?}", x.dt);
    let m = Tensor::zeros(&e.dev, DType::F32, [1])?;
    let f = e.dev.function(&FP8, "absmax_f32")?;
    let (xp, mp, n) = (x.ptr(), m.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(x.numel()).min(1024), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&mp), arg(&n)],
    )?;
    Ok(m.to_f32()?[0])
}

/// A dynamic input scale for `x`, worked out on the GPU (no read-back), for a quantized layer whose file has none: [3]
/// F32, the input scale max |x| / `div` (448 for e4m3, 6 x 448 for NVFP4), the product's alpha (that times `w`, the
/// weight's per-tensor scale), and its beta (0).
pub fn dynamic_scale(e: &Engine, x: &Tensor, div: f32, w: f32) -> Result<Tensor> {
    ensure!(x.dt == DType::F32, "dynamic_scale: takes F32, got {:?}", x.dt);
    let m = Tensor::zeros(&e.dev, DType::F32, [1])?;
    let (xp, mp, n) = (x.ptr(), m.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &e.dev.function(&FP8, "absmax_f32")?,
        (blocks_for(x.numel()).min(1024), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&mp), arg(&n)],
    )?;
    let s = Tensor::alloc(&e.dev, DType::F32, [3])?;
    let sp = s.ptr();
    launch(
        &e.dev,
        &e.dev.function(&FP8, "dyn_scale")?,
        (1, 1, 1),
        32,
        0,
        &mut [arg(&mp), arg(&sp), arg(&div), arg(&w)],
    )?;
    Ok(s)
}

/// `quantize_e4m3` with the scale `dynamic_scale` worked out on the GPU.
pub fn quantize_e4m3_dyn(e: &Engine, x: &Tensor, s: &Tensor) -> Result<Tensor> {
    ensure!(
        x.dt == DType::F32 && x.numel().is_multiple_of(2),
        "quantize_e4m3: takes F32 in pairs, got {:?} {:?}",
        x.dt,
        x.shape
    );
    let q = Tensor::alloc(&e.dev, DType::F8E4M3, x.shape.clone())?;
    let (xp, qp, sp, pairs) = (x.ptr(), q.ptr(), s.ptr(), (x.numel() / 2) as u64);
    launch(
        &e.dev,
        &e.dev.function(&FP8, "quant_e4m3_dev")?,
        (blocks_for(pairs as usize), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&qp), arg(&sp), arg(&pairs)],
    )?;
    Ok(q)
}

/// `quantize_nvfp4` with the per-tensor scale `dynamic_scale` worked out on the GPU.
pub fn quantize_nvfp4_dyn(e: &Engine, x: &Tensor, s: &Tensor) -> Result<(Tensor, Tensor)> {
    let [n, k] = x.shape.dims2("nvfp4 input")?;
    ensure!(
        x.dt == DType::F32 && k % 32 == 0,
        "quantize_nvfp4: takes F32 with columns a multiple of 32, got {:?} {:?}",
        x.dt,
        x.shape
    );
    let q = Tensor::alloc(&e.dev, DType::U8, [n, k / 2])?;
    let sc = Tensor::zeros(&e.dev, DType::F8E4M3, [n.div_ceil(128) * 128, (k / 16).div_ceil(4) * 4])?;
    let (xp, qp, scp, sp, r, c) = (x.ptr(), q.ptr(), sc.ptr(), s.ptr(), n as u64, k as u64);
    launch(
        &e.dev,
        &e.dev.function(&FP8, "quant_nvfp4_dev")?,
        (blocks_for(n * k / 16), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&qp), arg(&scp), arg(&sp), arg(&r), arg(&c)],
    )?;
    Ok((q, sc))
}

/// `x` (F32 [n, k], k a multiple of 32) as NVFP4 with per-tensor scale `global` (a layer's input_scale): the values,
/// U8 [n, k / 2], and their e4m3 block scales in cuBLAS's blocked layout, [n rounded up to 128, k / 16 rounded up to 4].
pub fn quantize_nvfp4(e: &Engine, x: &Tensor, global: f32) -> Result<(Tensor, Tensor)> {
    let [n, k] = x.shape.dims2("nvfp4 input")?;
    ensure!(
        x.dt == DType::F32 && k % 32 == 0,
        "quantize_nvfp4: takes F32 with columns a multiple of 32, got {:?} {:?}",
        x.dt,
        x.shape
    );
    let q = Tensor::alloc(&e.dev, DType::U8, [n, k / 2])?;
    let sc = Tensor::zeros(&e.dev, DType::F8E4M3, [n.div_ceil(128) * 128, (k / 16).div_ceil(4) * 4])?;
    let f = e.dev.function(&FP8, "quant_nvfp4")?;
    let (xp, qp, sp, r, c) = (x.ptr(), q.ptr(), sc.ptr(), n as u64, k as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(n * k / 16), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&qp), arg(&sp), arg(&global), arg(&r), arg(&c)],
    )?;
    Ok((q, sc))
}

/// C (F32, n x m) = alpha * X . W^T on NVFP4 operands with their block scales (`quantize_nvfp4`'s for X; the file's
/// for W, [m, k / 2] bytes and its blocked e4m3 scales); alpha the product of the two per-tensor scales.
pub fn matmul_nvfp4(
    e: &Engine,
    x: &(Tensor, Tensor),
    w: &impl MatB,
    w_scales: &impl MatB,
    alpha: f32,
) -> Result<Tensor> {
    matmul_nvfp4_to(e, x, w, w_scales, Alpha::Host(alpha), DType::F32)
}

/// `matmul_nvfp4` with the product written as `out` (F32, or BF16: accumulated in F32, rounded once).
pub fn matmul_nvfp4_to(
    e: &Engine,
    x: &(Tensor, Tensor),
    w: &impl MatB,
    w_scales: &impl MatB,
    alpha: Alpha,
    out: DType,
) -> Result<Tensor> {
    let [n, kh] = x.0.shape.dims2("nvfp4 matmul input")?;
    let (wp, wdt, wshape) = w.operand(e)?;
    let (wsp, wsdt, wsshape) = w_scales.operand(e)?;
    let [m, kh2] = wshape.dims2("nvfp4 matmul weight")?;
    ensure!(
        kh == kh2 && wdt == DType::U8 && wsdt == DType::F8E4M3,
        "nvfp4 matmul: input {:?}, weight {wdt:?} {:?}",
        x.0.shape,
        wshape
    );
    ensure!(
        x.0.dt == DType::U8 && x.1.dt == DType::F8E4M3,
        "nvfp4 matmul: the input is {:?} with {:?} scales, needs bytes and e4m3 scales",
        x.0.dt,
        x.1.dt
    );
    // (cuBLAS reads each side's block scales by the matrix's size, not by the scale tensor's)
    ensure!(
        (2 * kh).is_multiple_of(16),
        "nvfp4 matmul: {} columns is not a multiple of 16",
        2 * kh
    );
    ensure!(
        nvfp4_scales(m, 2 * kh).is_some_and(|need| wsshape.numel() >= need)
            && nvfp4_scales(n, 2 * kh).is_some_and(|need| x.1.numel() >= need),
        "nvfp4 matmul: block scales {:?} and {:?} for a {n} x {} input and a {m} x {} weight",
        x.1.shape,
        wsshape,
        2 * kh,
        2 * kh
    );
    lt_matmul(
        e,
        x.0.ptr(),
        wp,
        n,
        m,
        2 * kh,
        alpha,
        Operands::Nvfp4 {
            w_scales: wsp,
            x_scales: x.1.ptr(),
        },
        out,
    )
}

/// The cuBLASLt product of `descs`: C (F32, n x m) = alpha * X . W^T.
#[allow(clippy::too_many_arguments)]
fn lt_matmul(
    e: &Engine,
    xp: u64,
    wp: u64,
    n: usize,
    m: usize,
    k: usize,
    alpha: Alpha,
    ops: Operands,
    out: DType,
) -> Result<Tensor> {
    ensure!(
        out == DType::F32 || out == DType::BF16,
        "fp8 matmul: writes F32 or BF16, not {out:?}"
    );
    let fp4 = matches!(ops, Operands::Nvfp4 { .. });
    let c = Tensor::alloc(&e.dev, out, [n, m])?;
    e.dev.ctx.bind_to_thread()?;
    let mut g = LT.lock().unwrap();
    if g.is_none() {
        let mut handle = std::ptr::null_mut();
        unsafe { ok(lt::cublasLtCreate(&mut handle), "cublasLtCreate")? };
        let size = 32 << 20;
        let mut workspace = 0;
        crate::error::check(
            crate::device::alloc_retry(&e.dev.ctx, || unsafe {
                cudarc::driver::sys::cuMemAlloc_v2(&mut workspace, size)
            }),
            "cublasLt workspace",
        )?;
        *g = Some(Lt {
            handle,
            workspace,
            size,
            algos: HashMap::new(),
        });
    }
    let l = g.as_mut().unwrap();
    let d = descs(n, m, k, ops, out)?;
    let device = matches!(alpha, Alpha::Device(_));
    if device {
        let mode = lt::cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE;
        unsafe {
            ok(
                lt::cublasLtMatmulDescSetAttribute(
                    d.op,
                    lt::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE,
                    &mode as *const _ as *const _,
                    std::mem::size_of::<lt::cublasLtPointerMode_t>(),
                ),
                "pointer mode",
            )?;
        }
    }
    let algo = match l.algos.get(&(n, m, k, fp4, out == DType::BF16, device)) {
        Some(a) => *a,
        None => unsafe {
            let mut pref = std::ptr::null_mut();
            ok(
                lt::cublasLtMatmulPreferenceCreate(&mut pref),
                "cublasLtMatmulPreferenceCreate",
            )?;
            let ws = l.size as u64;
            let set = lt::cublasLtMatmulPreferenceSetAttribute(
                pref,
                lt::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &ws as *const u64 as *const _,
                8,
            );
            let mut res: lt::cublasLtMatmulHeuristicResult_t = std::mem::zeroed();
            let mut got = 0;
            let h = lt::cublasLtMatmulAlgoGetHeuristic(l.handle, d.op, d.a, d.b, d.d, d.d, pref, 1, &mut res, &mut got);
            lt::cublasLtMatmulPreferenceDestroy(pref);
            ok(set, "workspace preference")?;
            ok(h, &format!("fp8 matmul {n} x {m} x {k}: no algorithm"))?;
            ensure!(got > 0, "fp8 matmul {n} x {m} x {k}: cuBLASLt has no algorithm for it");
            l.algos.insert((n, m, k, fp4, out == DType::BF16, device), res.algo);
            res.algo
        },
    };
    // (on the GPU: alpha, then beta, next to it)
    let (alpha_host, beta) = (if let Alpha::Host(a) = alpha { a } else { 0.0 }, 0f32);
    let (ap, bp): (*const std::ffi::c_void, *const std::ffi::c_void) = match alpha {
        Alpha::Host(_) => (&alpha_host as *const f32 as *const _, &beta as *const f32 as *const _),
        Alpha::Device(p) => (p as *const _, (p + 4) as *const _),
    };
    let st = unsafe {
        lt::cublasLtMatmul(
            l.handle,
            d.op,
            ap,
            wp as *const _,
            d.a,
            xp as *const _,
            d.b,
            bp,
            c.ptr() as *const _,
            d.d,
            c.ptr() as *mut _,
            d.d,
            &algo,
            l.workspace as *mut _,
            l.size,
            e.dev.cu_stream() as *mut _,
        )
    };
    ok(
        st,
        &format!(
            "cublasLtMatmul ({}, {n} x {m} x {k})",
            if fp4 { "nvfp4" } else { "fp8" }
        ),
    )?;
    Ok(c)
}

#[cfg(test)]
pub(crate) mod tests {
    /// e4m3fn decoding, as the kernel does it, against the format's definition.
    pub fn e4m3(b: u8) -> f64 {
        let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
        let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
        if e == 0 {
            s * m / 8.0 * 2f64.powi(-6)
        } else {
            s * (1.0 + m / 8.0) * 2f64.powi(e - 7)
        }
    }

    /// Ampere (sm_80, sm_86) has neither product, Ada fp8's alone, Blackwell both.
    #[test]
    fn each_product_needs_its_architecture() {
        for (arch, fp8, fp4) in [
            ("sm_80", false, false),
            ("sm_86", false, false),
            ("sm_89", true, false),
            ("sm_90", true, false),
            ("sm_100", true, true),
            ("sm_120", true, true),
            ("", false, false),
        ] {
            assert_eq!(super::sm_from(arch, 89), fp8, "fp8 on {arch:?}");
            assert_eq!(super::sm_from(arch, 100), fp4, "fp4 on {arch:?}");
        }
    }

    #[test]
    fn e4m3_values() {
        assert_eq!(e4m3(0x7e), 448.0);
        assert_eq!(e4m3(0x01), 2f64.powi(-9));
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0xb8), -1.0);
    }
}
