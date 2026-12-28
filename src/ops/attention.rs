//! Fused attention (FlashAttention-2 style): for every head h and row r,
//!   o[h, r] = sum_t softmax_t(scale * q[h, r] . k[h / gq, t]) * v[h / gq, t]
//! over all keys t, or t <= r when causal. q is [heads, n, hd], k and v [heads / gq, nk, hd], all F32; hd is 64, 128 or
//! 256 (nk = n when causal or at 256).
//! Products run on tensor cores in FP16 with FP32 accumulation, the softmax online in FP32.

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops::{ATTN, ATTN2, ATTN256};
use crate::tensor::{DType, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct AttnOpts {
    /// Multiplies q . k (usually 1 / sqrt(hd)).
    pub scale: f32,
    /// Query heads that share one key/value head (grouped-query attention); 1 for plain attention.
    pub kv_group: usize,
    pub causal: bool,
    /// S = Q K^T in int8 (Q and K Hadamard-rotated, K smoothed, per-row and per-key scales) when hd is 128 or 256, not
    /// causal and the output is one row-major matrix; otherwise this flag is ignored. About 20% faster, about ten
    /// times the error.
    pub int8: bool,
    /// Both products in int8, as SageAttention does: S as `int8`, and P V with P as unsigned 8-bit in 1/255ths of each
    /// row's largest in its 64-key tile (the tile's products scaled back by that largest) and V int8 with a scale a
    /// channel: 1.2 % from exact attention on Qwen-Image 2.1's (another int8 attention measured 1.5 %; P in 1/255ths of
    /// the row's overall largest was 5.4 %). Same conditions as `int8` (and takes its place) at hd 128; at hd 256 only
    /// S runs in int8 (as `int8`). About twice as fast as FP16 at long sequences (30 heads x 4160 rows on an RTX 5090:
    /// 0.79 ms against 1.6, preparing Q, K and V included).
    pub int8_pv: bool,
    /// Only the first `keys` keys are attended to (the rest masked, as a padded prompt's padding is); None: all.
    pub keys: Option<usize>,
}

/// Which attention a diffusion model runs (the Attention node's choice; a model without one keeps its own default).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttnMode {
    /// both products in FP16 with FP32 accumulation (FLUX.2 Klein's and Z-Image's default)
    Fp16,
    /// S = Q K^T in int8, P V in FP16 (`AttnOpts::int8`; MiniMax-H3's default)
    Int8Qk,
    /// both products in int8, as SageAttention does (`AttnOpts::int8_pv`; MOSS-Image's default)
    Int8,
}

impl AttnMode {
    /// The node's choice `i` (0, 1, 2: the order above).
    pub fn from_index(i: u32) -> Option<AttnMode> {
        [AttnMode::Fp16, AttnMode::Int8Qk, AttnMode::Int8]
            .get(i as usize)
            .copied()
    }

    /// `o` with this mode's products (the int8 ones apply where the attention takes them: hd 128, no causal mask, one
    /// output matrix, or S alone at hd 256; elsewhere FP16).
    pub fn apply(self, o: AttnOpts) -> AttnOpts {
        AttnOpts {
            int8: self != AttnMode::Fp16,
            int8_pv: self == AttnMode::Int8,
            ..o
        }
    }
}

/// Where each head's output goes: head h, row r, column d lands at
///   (h / heads_per_group) * group_stride + r * row_stride + col_offset + (h % heads_per_group) * hd + d.
/// `OutLayout::rows(heads, hd)` is one row-major [n, heads * hd] matrix.
#[derive(Clone, Copy, Debug)]
pub struct OutLayout {
    pub row_stride: usize,
    pub col_offset: usize,
    pub heads_per_group: usize,
    pub group_stride: usize,
}

impl OutLayout {
    pub fn rows(heads: usize, hd: usize) -> OutLayout {
        OutLayout {
            row_stride: heads * hd,
            col_offset: 0,
            heads_per_group: heads,
            group_stride: 0,
        }
    }
}

// shared memory of the fast kernel (two stages of a 64-key FP16 K tile and a 128 x 64 FP16 V^T tile, padded rows) and
// of the int8 one (two stages of a 64-key int8 K tile, a 128 x 64 FP16 V^T tile and the tile's 64 key scales)
const FAST_SMEM: u32 = 2 * (64 * 136 * 2 + 128 * 72 * 2);
/// attn_h256's double-buffered tiles: 32 keys of K (rows of 256 + 8 halves) and V^T (256 rows of 32 + 8 halves).
const SMEM_256: u32 = 2 * (32 * 264 * 2 + 256 * 40 * 2);
/// attn_h256_i8's: 32 keys of int8 K (rows of 256 + 16 bytes), the same V^T tile and the 32 key scales.
const SMEM_256_I8: u32 = 2 * (32 * 272 + 256 * 40 * 2 + 32 * 4);
const I8_SMEM: u32 = 2 * (64 * 144 + 128 * 72 * 2 + 64 * 4);
// int8 P V: two stages of a 64-key int8 K tile, a 128 x 64 int8 V^T tile (rows of 80 bytes) and the 64 key scales
const I8V_SMEM: u32 = 2 * (64 * 144 + 128 * 80 + 64 * 4);

/// Blocks that fill a GPU (attn_f16_64 and its kin run about two on each of an RTX 5090's 170 processors), and the
/// fewest keys worth a block of their own.
const SEGMENTED: usize = 340;
const SEGMENT: usize = 512;

/// Attention into a new [n, heads * hd] matrix.
pub fn attention(e: &Engine, q: &Tensor, k: &Tensor, v: &Tensor, opts: AttnOpts) -> Result<Tensor> {
    let [heads, n, hd] = q.shape.dims3("attention q")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [n, heads * hd])?;
    attention_into(e, q, k, v, &o, OutLayout::rows(heads, hd), opts)?;
    Ok(o)
}

/// Attention written into `o` at `layout`.
pub fn attention_into(
    e: &Engine,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: &Tensor,
    layout: OutLayout,
    opts: AttnOpts,
) -> Result<()> {
    let [heads, n, hd] = q.shape.dims3("attention q")?;
    let gq = opts.kv_group;
    ensure!(
        hd == 64 || hd == 128 || hd == 256,
        "attention: head dimension {hd} (64, 128 or 256)"
    );
    ensure!(
        gq >= 1 && heads % gq == 0,
        "attention: {heads} heads do not split into groups of {gq}"
    );
    let kvh = heads / gq;
    // keys and values may be other rows than the queries (a prompt's, references'), more of them or fewer
    let nk = k.shape.0.get(1).copied().unwrap_or(0);
    ensure!(nk >= 1, "attention: no keys");
    ensure!(
        k.shape.0 == [kvh, nk, hd],
        "attention: k is {:?}, expected [{kvh}, {nk}, {hd}]",
        k.shape
    );
    ensure!(
        v.shape.0 == [kvh, nk, hd],
        "attention: v is {:?}, expected [{kvh}, {nk}, {hd}]",
        v.shape
    );
    for (t, name) in [(q, "q"), (k, "k"), (v, "v"), (o, "o")] {
        ensure!(t.dt == DType::F32, "attention: {name} is {:?}, must be F32", t.dt);
    }
    let hpg = layout.heads_per_group;
    ensure!(
        hpg >= 1 && heads % hpg == 0,
        "attention: {heads} heads do not split into output groups of {hpg}"
    );
    ensure!(n >= 1, "attention: no rows");
    // (None when it does not fit in a usize: then the output does not hold it)
    let need = (|| {
        let groups = (heads / hpg - 1).checked_mul(layout.group_stride)?;
        let rows = (n - 1).checked_mul(layout.row_stride)?;
        groups
            .checked_add(rows)?
            .checked_add(layout.col_offset)?
            .checked_add(hpg.checked_mul(hd)?)
    })();
    ensure!(
        need.is_some_and(|need| o.numel() >= need),
        "attention: output holds {} values, the layout needs {need:?}",
        o.numel()
    );
    // (the kernels take these as 32-bit ints)
    ensure!(
        [n, nk, layout.row_stride, layout.col_offset]
            .iter()
            .all(|&x| x <= i32::MAX as usize),
        "attention: a size past 32 bits"
    );

    let scale_log2 = opts.scale * std::f32::consts::LOG2_E;
    let (qp, kp, vp, op) = (q.ptr(), k.ptr(), v.ptr(), o.ptr());
    let (ni, ldo, oo, gqi) = (n as i32, layout.row_stride as i32, layout.col_offset as i32, gq as i32);
    let one_matrix = hd == 128 && !opts.causal && hpg == heads && layout.group_stride == 0 && opts.keys.is_none();
    let dev = &e.dev;
    ensure!(
        nk == n || (!opts.causal && hd != 256),
        "attention: {nk} keys for {n} queries (another number needs heads of 64 or 128 and no causal mask)"
    );
    if hd == 256 && !opts.causal && hpg == heads && layout.group_stride == 0 && opts.keys.is_none() {
        // K and V converted to FP16 once (V transposed), then tiles of 32 keys streamed in double-buffered; int8: Q
        // and K rotated and quantized once instead (K smoothed first), V as before
        let npad = n.div_ceil(32) * 32;
        let npi = npad as i32;
        let int8 = opts.int8 || opts.int8_pv;
        let vt16 = Tensor::alloc(dev, DType::F16, [kvh, 256, npad])?;
        let k16 = if int8 {
            None
        } else {
            Some(Tensor::alloc(dev, DType::F16, [kvh, npad, 256])?)
        };
        let (k16p, vt16p) = (k16.as_ref().map_or(0, |t| t.ptr()), vt16.ptr());
        launch(
            dev,
            &dev.function(&ATTN256, "prep_kv16_256")?,
            (npad as u32 / 32, kvh as u32, 1),
            256,
            0,
            &mut [arg(&kp), arg(&vp), arg(&k16p), arg(&vt16p), arg(&ni), arg(&npi)],
        )?;
        let grid = (n.div_ceil(128) as u32, heads as u32, 1);
        let tail = [
            arg(&op),
            arg(&ni),
            arg(&npi),
            arg(&ldo),
            arg(&oo),
            arg(&scale_log2),
            arg(&gqi),
        ];
        if !int8 {
            let f = dev.function(&ATTN256, "attn_h256")?;
            set_smem(&f, SMEM_256)?;
            let mut args = vec![arg(&qp), arg(&k16p), arg(&vt16p)];
            args.extend(tail);
            return launch(dev, &f, grid, 256, SMEM_256, &mut args);
        }
        let mean = Tensor::alloc(dev, DType::F32, [kvh, 256])?;
        let k8 = Tensor::alloc(dev, DType::I8, [kvh, npad, 256])?;
        let ks = Tensor::alloc(dev, DType::F32, [kvh, npad])?;
        let q8 = Tensor::alloc(dev, DType::I8, [heads, n, 256])?;
        let qs = Tensor::alloc(dev, DType::F32, [heads, n])?;
        let (meanp, k8p, ksp, q8p, qsp, nul) = (mean.ptr(), k8.ptr(), ks.ptr(), q8.ptr(), qs.ptr(), 0u64);
        launch(
            dev,
            &dev.function(&ATTN256, "kmean256")?,
            (kvh as u32, 1, 1),
            256,
            0,
            &mut [arg(&kp), arg(&meanp), arg(&ni)],
        )?;
        let prep = dev.function(&ATTN256, "prep8r_256")?;
        launch(
            dev,
            &prep,
            (npad.div_ceil(8) as u32, kvh as u32, 1),
            256,
            0,
            &mut [arg(&kp), arg(&meanp), arg(&k8p), arg(&ksp), arg(&ni), arg(&npi)],
        )?;
        launch(
            dev,
            &prep,
            (n.div_ceil(8) as u32, heads as u32, 1),
            256,
            0,
            &mut [arg(&qp), arg(&nul), arg(&q8p), arg(&qsp), arg(&ni), arg(&ni)],
        )?;
        let f = dev.function(&ATTN256, "attn_h256_i8")?;
        set_smem(&f, SMEM_256_I8)?;
        let mut args = vec![arg(&q8p), arg(&qsp), arg(&k8p), arg(&ksp), arg(&vt16p)];
        args.extend(tail);
        return launch(dev, &f, grid, 256, SMEM_256_I8, &mut args);
    }
    if one_matrix && opts.int8_pv {
        return int8_pv(e, [q, k, v], o, layout, opts, I8vKernel::Fast);
    }
    if one_matrix {
        // K and V converted to FP16 once (V transposed) into scratch, then tiles streamed in double-buffered
        let npad = nk.div_ceil(64) * 64;
        let (npi, nki) = (npad as i32, nk as i32);
        let k16 = Tensor::alloc(dev, DType::F16, [kvh, npad, 128])?;
        let vt16 = Tensor::alloc(dev, DType::F16, [kvh, 128, npad])?;
        let (k16p, vt16p) = (k16.ptr(), vt16.ptr());
        let prep = dev.function(&ATTN2, "prep_kv16")?;
        launch(
            dev,
            &prep,
            (npad as u32 / 64, kvh as u32, 1),
            256,
            0,
            &mut [arg(&kp), arg(&vp), arg(&k16p), arg(&vt16p), arg(&nki), arg(&npi)],
        )?;
        if opts.int8 {
            let k8 = Tensor::alloc(dev, DType::I8, [kvh, npad, 128])?;
            let ks = Tensor::alloc(dev, DType::F32, [kvh, npad])?;
            let mean = Tensor::alloc(dev, DType::F32, [kvh, 128])?;
            let q8 = Tensor::alloc(dev, DType::I8, [heads, n, 128])?;
            let qs = Tensor::alloc(dev, DType::F32, [heads, n])?;
            let (k8p, ksp, meanp, q8p, qsp) = (k8.ptr(), ks.ptr(), mean.ptr(), q8.ptr(), qs.ptr());
            let kmean = dev.function(&ATTN2, "kmean8")?;
            launch(
                dev,
                &kmean,
                (kvh as u32, 1, 1),
                256,
                0,
                &mut [arg(&kp), arg(&meanp), arg(&nki)],
            )?;
            let kprep = dev.function(&ATTN2, "prep_k8r")?;
            launch(
                dev,
                &kprep,
                (npad as u32 / 64, kvh as u32, 1),
                256,
                0,
                &mut [arg(&kp), arg(&meanp), arg(&k8p), arg(&ksp), arg(&nki), arg(&npi)],
            )?;
            let qprep = dev.function(&ATTN2, "prep_q8r")?;
            launch(
                dev,
                &qprep,
                (n.div_ceil(8) as u32, heads as u32, 1),
                256,
                0,
                &mut [arg(&qp), arg(&q8p), arg(&qsp), arg(&ni)],
            )?;
            let f = dev.function(&ATTN2, "attn_i8")?;
            set_smem(&f, I8_SMEM)?;
            launch(
                dev,
                &f,
                (n.div_ceil(128) as u32, heads as u32, 1),
                256,
                I8_SMEM,
                &mut [
                    arg(&qp),
                    arg(&q8p),
                    arg(&qsp),
                    arg(&k8p),
                    arg(&ksp),
                    arg(&vt16p),
                    arg(&op),
                    arg(&nki),
                    arg(&npi),
                    arg(&ldo),
                    arg(&oo),
                    arg(&scale_log2),
                    arg(&gqi),
                    arg(&ni),
                ],
            )?;
        } else {
            let f = dev.function(&ATTN2, "attn_h0")?;
            set_smem(&f, FAST_SMEM)?;
            let nul = 0u64;
            launch(
                dev,
                &f,
                (n.div_ceil(128) as u32, heads as u32, 1),
                256,
                FAST_SMEM,
                &mut [
                    arg(&qp),
                    arg(&k16p),
                    arg(&nul),
                    arg(&nul),
                    arg(&vt16p),
                    arg(&op),
                    arg(&nki),
                    arg(&npi),
                    arg(&ldo),
                    arg(&oo),
                    arg(&scale_log2),
                    arg(&gqi),
                    arg(&ni),
                ],
            )?;
        }
    } else {
        let name = match hd {
            128 => "attn_f16",
            256 => "attn_f16_256",
            _ => "attn_f16_64",
        };
        let f = dev.function(&ATTN, name)?;
        let causal = opts.causal as i32;
        let hpgi = hpg as i32;
        let kv_len = opts.keys.map_or(nk, |k| k.min(nk)).max(1) as i32;
        let (gstride, nki) = (layout.group_stride as i64, nk as i32);
        // few queries over many keys: too few blocks to fill the GPU, so each takes a segment of the keys
        let segs = if opts.causal {
            1
        } else {
            (SEGMENTED / (n.div_ceil(128) * heads)).min(nk / SEGMENT).max(1)
        };
        let part = (segs > 1)
            .then(|| Tensor::alloc(dev, DType::F32, [heads, n, segs, hd + 2]))
            .transpose()?;
        // (whole tiles of keys, 32 or 64)
        let seg = if segs > 1 {
            (nk.div_ceil(segs).div_ceil(64) * 64) as i32
        } else {
            0
        };
        let partp = part.as_ref().map_or(0, |t| t.ptr());
        launch(
            dev,
            &f,
            (n.div_ceil(128) as u32, heads as u32, segs as u32),
            256,
            0,
            &mut [
                arg(&qp),
                arg(&kp),
                arg(&vp),
                arg(&op),
                arg(&ni),
                arg(&ldo),
                arg(&oo),
                arg(&scale_log2),
                arg(&gqi),
                arg(&causal),
                arg(&hpgi),
                arg(&gstride),
                arg(&kv_len),
                arg(&nki),
                arg(&seg),
                arg(&partp),
            ],
        )?;
        if segs > 1 {
            let (hdi, si) = (hd as i32, segs as i32);
            launch(
                dev,
                &dev.function(&ATTN, "attn_join")?,
                (n as u32, heads as u32, 1),
                hd as u32,
                0,
                &mut [
                    arg(&partp),
                    arg(&op),
                    arg(&ni),
                    arg(&hdi),
                    arg(&si),
                    arg(&ldo),
                    arg(&oo),
                    arg(&hpgi),
                    arg(&gstride),
                ],
            )?;
        }
    }
    Ok(())
}

/// Which kernel runs the all-int8 attention: attn_i8v3, or attn_i8v (the simpler kernel it must match bit for bit).
#[derive(Clone, Copy, PartialEq, Eq)]
enum I8vKernel {
    Fast,
    #[cfg_attr(not(test), allow(dead_code))]
    Reference,
}

/// Both products in int8 (`AttnOpts::int8_pv`) into `o` at `layout` (one matrix: all heads in one group): q
/// [heads, n, 128], k and v [heads / kv_group, nk, 128] (the caller has checked the shapes).
fn int8_pv(
    e: &Engine,
    [q, k, v]: [&Tensor; 3],
    o: &Tensor,
    layout: OutLayout,
    opts: AttnOpts,
    kernel: I8vKernel,
) -> Result<()> {
    let [heads, n, _] = q.shape.dims3("attention q")?;
    let gq = opts.kv_group;
    let kvh = heads / gq;
    let nk = k.shape.0[1];
    let scale_log2 = opts.scale * std::f32::consts::LOG2_E;
    let (qp, kp, vp, op) = (q.ptr(), k.ptr(), v.ptr(), o.ptr());
    let (ldo, oo, gqi) = (layout.row_stride as i32, layout.col_offset as i32, gq as i32);
    let dev = &e.dev;
    // n queries, nk keys
    let (nq, nqi, ni) = (n, n as i32, nk as i32);
    let npad = nk.div_ceil(64) * 64;
    let npi = npad as i32;
    let k8 = Tensor::alloc(dev, DType::I8, [kvh, npad, 128])?;
    let ks = Tensor::alloc(dev, DType::F32, [kvh, npad])?;
    let mean = Tensor::alloc(dev, DType::F32, [kvh, 128])?;
    let q8 = Tensor::alloc(dev, DType::I8, [heads, nq, 128])?;
    let qs = Tensor::alloc(dev, DType::F32, [heads, nq])?;
    let v8 = Tensor::alloc(dev, DType::I8, [kvh, 128, npad])?;
    let vs = Tensor::alloc(dev, DType::F32, [kvh, 128])?;
    let (k8p, ksp, meanp, q8p, qsp, v8p, vsp) =
        (k8.ptr(), ks.ptr(), mean.ptr(), q8.ptr(), qs.ptr(), v8.ptr(), vs.ptr());
    // K's mean and V's channel scales, over chunks of 128 keys
    let chunks = nk.div_ceil(128);
    let ksum = Tensor::alloc(dev, DType::F32, [kvh, chunks, 128])?;
    let vmax = Tensor::zeros(dev, DType::I32, [kvh, 128])?;
    let (ksump, vmaxp, per) = (ksum.ptr(), vmax.ptr(), 128i32);
    let f = dev.function(&ATTN2, "kv_stats")?;
    launch(
        dev,
        &f,
        (kvh as u32, chunks as u32, 1),
        256,
        0,
        &mut [arg(&kp), arg(&vp), arg(&ksump), arg(&vmaxp), arg(&ni), arg(&per)],
    )?;
    let f = dev.function(&ATTN2, "kv_final")?;
    let (total, ci) = ((kvh * 128) as i32, chunks as i32);
    launch(
        dev,
        &f,
        ((kvh * 128).div_ceil(256) as u32, 1, 1),
        256,
        0,
        &mut [
            arg(&ksump),
            arg(&vmaxp),
            arg(&meanp),
            arg(&vsp),
            arg(&ni),
            arg(&total),
            arg(&ci),
        ],
    )?;
    let f = dev.function(&ATTN2, "prep_k8r")?;
    launch(
        dev,
        &f,
        (npad as u32 / 64, kvh as u32, 1),
        256,
        0,
        &mut [arg(&kp), arg(&meanp), arg(&k8p), arg(&ksp), arg(&ni), arg(&npi)],
    )?;
    let f = dev.function(&ATTN2, "prep_q8r")?;
    launch(
        dev,
        &f,
        (nq.div_ceil(8) as u32, heads as u32, 1),
        256,
        0,
        &mut [arg(&qp), arg(&q8p), arg(&qsp), arg(&nqi)],
    )?;
    let f = dev.function(&ATTN2, "prep_v8t")?;
    launch(
        dev,
        &f,
        (npad as u32 / 32, kvh as u32, 1),
        256,
        0,
        &mut [arg(&vp), arg(&vsp), arg(&v8p), arg(&ni), arg(&npi)],
    )?;
    // attn_i8v3: 128 query rows a block of 4 warps; attn_i8v: 128 rows a block of 8 warps, the same arithmetic
    let (name, threads) = match kernel {
        I8vKernel::Fast => ("attn_i8v3", 128),
        I8vKernel::Reference => ("attn_i8v", 256),
    };
    let f = dev.function(&ATTN2, name)?;
    set_smem(&f, I8V_SMEM)?;
    launch(
        dev,
        &f,
        (nq.div_ceil(128) as u32, heads as u32, 1),
        threads,
        I8V_SMEM,
        &mut [
            arg(&q8p),
            arg(&qsp),
            arg(&k8p),
            arg(&ksp),
            arg(&v8p),
            arg(&vsp),
            arg(&op),
            arg(&ni),
            arg(&npi),
            arg(&ldo),
            arg(&oo),
            arg(&scale_log2),
            arg(&gqi),
            arg(&nqi),
        ],
    )
}

fn set_smem(f: &cudarc::driver::CudaFunction, bytes: u32) -> Result<()> {
    use cudarc::driver::sys;
    crate::error::check(
        unsafe {
            sys::cuFuncSetAttribute(
                f.cu_function(),
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
        },
        "cuFuncSetAttribute",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// attn_i8v3 (what runs) gives attn_i8v's output to the bit on random inputs: grouped heads, more keys than
    /// queries, and row counts that are not multiples of the tiles. Needs a GPU (crate::testing).
    #[test]
    fn attn_i8v3_matches_attn_i8v_bit_for_bit() {
        let Some(e) = crate::testing::engine() else { return };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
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
        // (query heads, kv group, queries, keys)
        for (heads, gq, n, nk) in [
            (1, 1, 1, 1),
            (2, 1, 64, 64),
            (4, 2, 300, 300),
            (3, 1, 130, 517),
            (6, 3, 1100, 1100),
        ] {
            let kvh = heads / gq;
            let q = Tensor::from_f32(&e.dev, [heads, n, 128], &rand(heads * n * 128, 3.0)).unwrap();
            let k = Tensor::from_f32(&e.dev, [kvh, nk, 128], &rand(kvh * nk * 128, 3.0)).unwrap();
            let v = Tensor::from_f32(&e.dev, [kvh, nk, 128], &rand(kvh * nk * 128, 1.0)).unwrap();
            let opts = AttnOpts {
                scale: 1.0 / (128f32).sqrt(),
                kv_group: gq,
                causal: false,
                int8: true,
                int8_pv: true,
                keys: None,
            };
            let run = |kernel| {
                let o = Tensor::alloc(&e.dev, DType::F32, [n, heads * 128]).unwrap();
                int8_pv(&e, [&q, &k, &v], &o, OutLayout::rows(heads, 128), opts, kernel).unwrap();
                o.to_f32().unwrap()
            };
            let (fast, reference) = (run(I8vKernel::Fast), run(I8vKernel::Reference));
            assert!(fast.iter().any(|x| *x != 0.0), "all zero at {heads} heads, {n} x {nk}");
            for (i, (a, b)) in fast.iter().zip(&reference).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{heads} heads (groups of {gq}), {n} queries, {nk} keys: row {}, column {}: {a} against {b}",
                    i / (heads * 128),
                    i % (heads * 128)
                );
            }
        }
    }

    /// Head dimension 256 (attn_h256, attn_h256_i8, or attn_f16_256 with a causal mask) against exact attention in f64
    /// on random inputs, rows not a multiple of the tiles, grouped heads, a causal mask: within FP16's error, or
    /// int8's.
    #[test]
    fn head_dimension_256_is_attention() {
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
        const HD: usize = 256;
        for (heads, gq, n, causal, int8) in [
            (1, 1, 1, false, false),
            (2, 1, 77, false, false),
            (4, 2, 300, true, false),
            (4, 2, 300, false, false),
            (3, 1, 129, false, false),
            (1, 1, 1, false, true),
            (2, 1, 77, false, true),
            (4, 2, 300, false, true),
            (3, 1, 129, false, true),
        ] {
            let kvh = heads / gq;
            let (q, k, v) = (
                rand(heads * n * HD, 0.25),
                rand(kvh * n * HD, 0.25),
                rand(kvh * n * HD, 1.0),
            );
            let o = attention(
                &e,
                &Tensor::from_f32(&e.dev, [heads, n, HD], &q).unwrap(),
                &Tensor::from_f32(&e.dev, [kvh, n, HD], &k).unwrap(),
                &Tensor::from_f32(&e.dev, [kvh, n, HD], &v).unwrap(),
                AttnOpts {
                    scale: 1.0 / (HD as f32).sqrt(),
                    kv_group: gq,
                    causal,
                    int8,
                    int8_pv: false,
                    keys: None,
                },
            )
            .unwrap()
            .to_f32()
            .unwrap();
            let (mut err, mut norm) = (0f64, 0f64);
            for h in 0..heads {
                let kh = h / gq;
                for r in 0..n {
                    let keys = if causal { r + 1 } else { n };
                    let s: Vec<f64> = (0..keys)
                        .map(|t| {
                            (0..HD)
                                .map(|d| q[(h * n + r) * HD + d] as f64 * k[(kh * n + t) * HD + d] as f64)
                                .sum::<f64>()
                                / (HD as f64).sqrt()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = p.iter().sum();
                    for d in 0..HD {
                        let want: f64 = (0..keys).map(|t| p[t] * v[(kh * n + t) * HD + d] as f64).sum::<f64>() / z;
                        let got = o[r * heads * HD + h * HD + d] as f64;
                        err += (got - want).powi(2);
                        norm += want.powi(2);
                    }
                }
            }
            let rel = (err / norm).sqrt();
            let bound = if int8 { 2e-2 } else { 2e-3 };
            assert!(
                rel < bound,
                "{heads} heads (groups of {gq}), {n} rows, causal {causal}, int8 {int8}: rel L2 {rel:.2e}"
            );
        }
    }

    /// Another number of keys than of queries (a prompt's, or the other stream's of LTX-2.5), at heads of 64 and 128 in
    /// each mode: exact attention within FP16's error, or int8's. Few queries over many keys take the keys in segments
    /// (`SEGMENTED`), joined after.
    #[test]
    fn keys_need_not_be_as_many_as_queries() {
        let Some(e) = crate::testing::engine() else { return };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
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
        for (hd, heads, n, nk, mode) in [
            (64, 3, 130, 517, AttnMode::Fp16),
            (64, 2, 300, 70, AttnMode::Fp16),
            (64, 2, 9, 3000, AttnMode::Fp16),
            (64, 3, 126, 1101, AttnMode::Fp16),
            (128, 3, 130, 517, AttnMode::Fp16),
            (128, 2, 300, 70, AttnMode::Fp16),
            (128, 3, 130, 517, AttnMode::Int8Qk),
            (128, 2, 300, 70, AttnMode::Int8Qk),
            (128, 3, 130, 517, AttnMode::Int8),
            (128, 2, 300, 70, AttnMode::Int8),
        ] {
            let (q, k, v) = (
                rand(heads * n * hd, 1.0),
                rand(heads * nk * hd, 1.0),
                rand(heads * nk * hd, 1.0),
            );
            let scale = 1.0 / (hd as f32).sqrt();
            let opts = mode.apply(AttnOpts {
                scale,
                kv_group: 1,
                causal: false,
                int8: false,
                int8_pv: false,
                keys: None,
            });
            let o = attention(
                &e,
                &Tensor::from_f32(&e.dev, [heads, n, hd], &q).unwrap(),
                &Tensor::from_f32(&e.dev, [heads, nk, hd], &k).unwrap(),
                &Tensor::from_f32(&e.dev, [heads, nk, hd], &v).unwrap(),
                opts,
            )
            .unwrap()
            .to_f32()
            .unwrap();
            let (mut err, mut norm) = (0f64, 0f64);
            for h in 0..heads {
                for r in 0..n {
                    let qr = &q[(h * n + r) * hd..][..hd];
                    let key = |t: usize| (h * nk + t) * hd;
                    let p: Vec<f64> = (0..nk)
                        .map(|t| {
                            let s: f64 = (qr.iter().zip(&k[key(t)..])).map(|(a, b)| *a as f64 * *b as f64).sum();
                            (s * scale as f64).exp()
                        })
                        .collect();
                    let z: f64 = p.iter().sum();
                    for d in 0..hd {
                        let want = (0..nk).map(|t| p[t] * v[key(t) + d] as f64).sum::<f64>() / z;
                        err += (o[(r * heads + h) * hd + d] as f64 - want).powi(2);
                        norm += want.powi(2);
                    }
                }
            }
            let rel = (err / norm).sqrt();
            let bound = if mode == AttnMode::Fp16 { 2e-3 } else { 5e-2 };
            assert!(
                rel < bound,
                "hd {hd}, {n} queries, {nk} keys, {mode:?}: rel L2 {rel:.2e}"
            );
        }
    }
}
