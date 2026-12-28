//! Matrix products through cuBLAS: C(n x m) = X(n x k) . W(m x k)^T, everything row-major, W a weight or a tensor.

use cudarc::cublas::sys as cb;
use cudarc::driver::sys::CUdeviceptr;

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::tensor::{DType, Shape, Tensor};
use crate::weights::Weight;

/// How F32 products are computed. Other dtypes ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Full FP32 arithmetic.
    F32,
    /// Tensor cores in TF32: inputs rounded to a 10-bit mantissa, FP32 accumulation and output.
    Tf32,
}

/// The right-hand operand of a matmul: a weight from the store, or a tensor.
pub trait MatB {
    /// Its device address, dtype and shape; for a weight, after making the compute stream wait for its copy.
    fn operand(&self, e: &Engine) -> Result<(CUdeviceptr, DType, Shape)>;
}

impl MatB for Weight {
    fn operand(&self, e: &Engine) -> Result<(CUdeviceptr, DType, Shape)> {
        Ok((e.weights.gpu_ptr(self)?, self.dt, self.shape.clone()))
    }
}

impl MatB for Tensor {
    fn operand(&self, _: &Engine) -> Result<(CUdeviceptr, DType, Shape)> {
        Ok((self.ptr(), self.dt, self.shape.clone()))
    }
}

/// C = X . W^T. Takes int8 x int8 (int32 out; k and m multiples of 4), F32 x F32, BF16 x BF16 and F16 x F16 (F32 out).
pub fn matmul(e: &Engine, x: &Tensor, w: &impl MatB, prec: Precision) -> Result<Tensor> {
    let [n, k] = x.shape.dims2("matmul input")?;
    let (wp, wdt, wshape) = w.operand(e)?;
    let [m, k2] = wshape.dims2("matmul weight")?;
    ensure!(k == k2, "matmul: input has {k} columns, weight has {k2}");
    ensure!(x.dt == wdt, "matmul: input is {:?}, weight is {wdt:?}", x.dt);
    let (in_t, out_dt, out_t, compute) = match (x.dt, prec) {
        (DType::I8, _) => {
            // cuBLAS's int8 kernels need both leading dimensions (k, and m for the output) to be multiples of 4
            ensure!(k % 4 == 0, "int8 matmul: k = {k} is not a multiple of 4");
            ensure!(m % 4 == 0, "int8 matmul: m = {m} output columns is not a multiple of 4");
            (
                cb::cudaDataType::CUDA_R_8I,
                DType::I32,
                cb::cudaDataType::CUDA_R_32I,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32I,
            )
        }
        (DType::F32, Precision::F32) => (
            cb::cudaDataType::CUDA_R_32F,
            DType::F32,
            cb::cudaDataType::CUDA_R_32F,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        ),
        (DType::F32, Precision::Tf32) => (
            cb::cudaDataType::CUDA_R_32F,
            DType::F32,
            cb::cudaDataType::CUDA_R_32F,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        ),
        (DType::BF16, _) => (
            cb::cudaDataType::CUDA_R_16BF,
            DType::F32,
            cb::cudaDataType::CUDA_R_32F,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        ),
        (DType::F16, _) => (
            cb::cudaDataType::CUDA_R_16F,
            DType::F32,
            cb::cudaDataType::CUDA_R_32F,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        ),
        (d, _) => return Err(Error::Shape(format!("matmul does not take {d:?}"))),
    };
    let c = Tensor::alloc(&e.dev, out_dt, [n, m])?;
    if x.dt == DType::F32 && prec == Precision::F32 {
        // cublasSgemm, as torch calls it for an F32 product: the same cuBLAS entry point picks the same algorithm, so
        // F32 products are bit-identical to an f32 run of the model
        sgemm(e, true, false, m, n, k, wp, k, x.ptr(), k, c.ptr(), m)?;
        return Ok(c);
    }
    // row-major C(n x m) is column-major C^T(m x n) = W(m x k) . X^T: W read transposed from its k x m column-major view
    let (one_i, zero_i) = (1i32, 0i32);
    let (one_f, zero_f) = (1f32, 0f32);
    let (alpha, beta) = if out_dt == DType::I32 {
        (&one_i as *const i32 as *const _, &zero_i as *const i32 as *const _)
    } else {
        (&one_f as *const f32 as *const _, &zero_f as *const f32 as *const _)
    };
    let blas = e.dev.blas.lock().unwrap();
    e.dev.ctx.bind_to_thread()?;
    let st = unsafe {
        cb::cublasGemmEx(
            *blas.handle(),
            cb::cublasOperation_t::CUBLAS_OP_T,
            cb::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            wp as *const _,
            in_t,
            k as i32,
            x.ptr() as *const _,
            in_t,
            k as i32,
            beta,
            c.ptr() as *mut _,
            out_t,
            m as i32,
            compute,
            cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    };
    if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return Err(Error::Cuda(format!(
            "cublasGemmEx ({:?}, {n} x {m} x {k}): {st:?}",
            x.dt
        )));
    }
    Ok(c)
}

/// y += x . W^T in place: x [n, k] and W [m, k] bf16, y [n, m] F32 (F32 sums), as cuBLAS adds a product into its
/// output (beta 1): no product of y's size is written apart and added after.
pub fn matmul_acc_bf16(e: &Engine, x: &Tensor, w: &impl MatB, y: &Tensor) -> Result<()> {
    let [n, k] = x.shape.dims2("matmul input")?;
    let (wp, wdt, wshape) = w.operand(e)?;
    let [m, k2] = wshape.dims2("matmul weight")?;
    ensure!(k == k2, "matmul: input has {k} columns, weight has {k2}");
    ensure!(
        x.dt == DType::BF16 && wdt == DType::BF16,
        "matmul_acc_bf16: input {:?}, weight {wdt:?}",
        x.dt
    );
    ensure!(
        y.dt == DType::F32 && y.shape.0 == [n, m],
        "matmul_acc_bf16: an output of {:?} {:?} for {n} x {m}",
        y.dt,
        y.shape
    );
    let one = 1f32;
    let blas = e.dev.blas.lock().unwrap();
    e.dev.ctx.bind_to_thread()?;
    let st = unsafe {
        cb::cublasGemmEx(
            *blas.handle(),
            cb::cublasOperation_t::CUBLAS_OP_T,
            cb::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            k as i32,
            &one as *const f32 as *const _,
            wp as *const _,
            cb::cudaDataType::CUDA_R_16BF,
            k as i32,
            x.ptr() as *const _,
            cb::cudaDataType::CUDA_R_16BF,
            k as i32,
            &one as *const f32 as *const _,
            y.ptr() as *mut _,
            cb::cudaDataType::CUDA_R_32F,
            m as i32,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    };
    blas_check(st, &format!("cublasGemmEx accumulating ({n} x {m} x {k})"))
}

fn blas_check(st: cb::cublasStatus_t, what: &str) -> Result<()> {
    if st == cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::Cuda(format!("{what}: {st:?}")))
    }
}

fn op(t: bool) -> cb::cublasOperation_t {
    if t {
        cb::cublasOperation_t::CUBLAS_OP_T
    } else {
        cb::cublasOperation_t::CUBLAS_OP_N
    }
}

/// cublasSgemm in the default (FP32) math mode, column-major.
#[allow(clippy::too_many_arguments)]
fn sgemm(
    e: &Engine,
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    a: CUdeviceptr,
    lda: usize,
    b: CUdeviceptr,
    ldb: usize,
    c: CUdeviceptr,
    ldc: usize,
) -> Result<()> {
    let blas = e.dev.blas.lock().unwrap();
    e.dev.ctx.bind_to_thread()?;
    let (one, zero) = (1f32, 0f32);
    unsafe {
        blas_check(
            cb::cublasSetMathMode(*blas.handle(), cb::cublasMath_t::CUBLAS_DEFAULT_MATH),
            "cublasSetMathMode",
        )?;
        blas_check(
            cb::cublasSgemm_v2(
                *blas.handle(),
                op(ta),
                op(tb),
                m as i32,
                n as i32,
                k as i32,
                &one,
                a as *const f32,
                lda as i32,
                b as *const f32,
                ldb as i32,
                &zero,
                c as *mut f32,
                ldc as i32,
            ),
            "cublasSgemm",
        )
    }
}

/// A column-major product of half-precision values summed in F32: C(m x n) = A(m x k) . B(k x n), A and B of one type
/// (BF16 or F16), A's columns `lda` apart and B's without gaps, C F32 from its value `oc` on with columns `ldc` apart.
/// (An `lda` that is odd halves the rate.)
pub fn gemm_half(
    e: &Engine,
    [m, n, k]: [usize; 3],
    (a, lda): (&Tensor, usize),
    b: &Tensor,
    (c, ldc, oc): (&Tensor, usize, usize),
) -> Result<()> {
    let kind = match (a.dt, b.dt) {
        (DType::BF16, DType::BF16) => cb::cudaDataType::CUDA_R_16BF,
        (DType::F16, DType::F16) => cb::cudaDataType::CUDA_R_16F,
        (x, y) => return Err(Error::Shape(format!("gemm_half: {x:?} by {y:?}"))),
    };
    ensure!(
        m > 0 && n > 0 && k > 0 && lda >= m && ldc >= m && [lda, ldc, n, k].iter().all(|&x| x <= i32::MAX as usize),
        "gemm_half: {m} x {n} x {k}, columns {ldc} apart"
    );
    ensure!(
        a.numel() >= (k - 1) * lda + m
            && b.numel() >= k * n
            && c.dt == DType::F32
            && c.numel() >= oc + (n - 1) * ldc + m,
        "gemm_half: {:?} by {:?} into {:?} {:?}",
        a.shape,
        b.shape,
        c.dt,
        c.shape
    );
    let (one, zero) = (1f32, 0f32);
    let blas = e.dev.blas.lock().unwrap();
    e.dev.ctx.bind_to_thread()?;
    let st = unsafe {
        cb::cublasGemmEx(
            *blas.handle(),
            op(false),
            op(false),
            m as i32,
            n as i32,
            k as i32,
            &one as *const f32 as *const _,
            a.ptr() as *const _,
            kind,
            lda as i32,
            b.ptr() as *const _,
            kind,
            k as i32,
            &zero as *const f32 as *const _,
            (c.ptr() + 4 * oc as u64) as *mut _,
            cb::cudaDataType::CUDA_R_32F,
            ldc as i32,
            cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    };
    blas_check(st, &format!("cublasGemmEx ({:?}, {m} x {n} x {k})", a.dt))
}

/// A column-major F32 strided-batched product, exactly as torch calls it: for each batch b, C_b(m x n) = op(A_b) .
/// op(B_b), with A, B and C starting `oa`, `ob`, `oc` values into their tensors and strides `sa`, `sb`, `sc` values
/// between batches. `tf32` runs it on tensor cores in TF32.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_strided(
    e: &Engine,
    ta: bool,
    tb: bool,
    m: usize,
    n: usize,
    k: usize,
    a: (&Tensor, usize, usize, usize),
    b: (&Tensor, usize, usize, usize),
    c: (&Tensor, usize, usize, usize),
    batch: usize,
    tf32: bool,
) -> Result<()> {
    let ((at, lda, sa, oa), (bt, ldb, sb, ob), (ct, ldc, sc, oc)) = (a, b, c);
    for (t, name) in [(at, "A"), (bt, "B"), (ct, "C")] {
        ensure!(t.dt == DType::F32, "gemm_f32_strided: {name} is {:?}", t.dt);
    }
    // the last value each operand touches must lie inside its tensor
    // (None when it does not fit in a usize: then it is not inside anything)
    let span = |rows: usize, cols: usize, ld: usize, s: usize, o: usize| {
        let batches = (batch - 1).checked_mul(s)?;
        let columns = (cols - 1).checked_mul(ld)?;
        o.checked_add(batches)?.checked_add(columns)?.checked_add(rows)
    };
    let (ar, ac) = if ta { (k, m) } else { (m, k) };
    let (br, bc) = if tb { (n, k) } else { (k, n) };
    ensure!(
        batch >= 1 && m >= 1 && n >= 1 && k >= 1,
        "gemm_f32_strided: empty product"
    );
    let inside = |s: Option<usize>, t: &Tensor| s.is_some_and(|s| s <= t.numel());
    ensure!(inside(span(ar, ac, lda, sa, oa), at), "gemm_f32_strided: A too small");
    ensure!(inside(span(br, bc, ldb, sb, ob), bt), "gemm_f32_strided: B too small");
    ensure!(inside(span(m, n, ldc, sc, oc), ct), "gemm_f32_strided: C too small");
    // (cuBLAS takes each as a 32-bit int)
    ensure!(
        [m, n, k, lda, ldb, ldc, batch].iter().all(|&x| x <= i32::MAX as usize),
        "gemm_f32_strided: a size past 32 bits"
    );
    let blas = e.dev.blas.lock().unwrap();
    e.dev.ctx.bind_to_thread()?;
    let (one, zero) = (1f32, 0f32);
    let mode = if tf32 {
        cb::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
    } else {
        cb::cublasMath_t::CUBLAS_DEFAULT_MATH
    };
    unsafe {
        blas_check(cb::cublasSetMathMode(*blas.handle(), mode), "cublasSetMathMode")?;
        let r = cb::cublasSgemmStridedBatched(
            *blas.handle(),
            op(ta),
            op(tb),
            m as i32,
            n as i32,
            k as i32,
            &one,
            (at.ptr() + 4 * oa as u64) as *const f32,
            lda as i32,
            sa as i64,
            (bt.ptr() + 4 * ob as u64) as *const f32,
            ldb as i32,
            sb as i64,
            &zero,
            (ct.ptr() + 4 * oc as u64) as *mut f32,
            ldc as i32,
            sc as i64,
            batch as i32,
        );
        let back = cb::cublasSetMathMode(*blas.handle(), cb::cublasMath_t::CUBLAS_DEFAULT_MATH);
        blas_check(r, "cublasSgemmStridedBatched")?;
        blas_check(back, "cublasSetMathMode")
    }
}
