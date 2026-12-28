//! The fused row kernels (kernels/fx_kernels.cu), launched by kernel id, with six arrays, a row count and twelve 32-bit
//! parameters (F32 parameters as their bits). The launch table (grid, block, shared memory) and the size each array
//! must have are fixed per kernel: the results depend on them bit for bit.
//!
//! Arrays are F32 or 32-bit integer cells; int8 tensors are seen as their packed words.
//!
//! The DiT's kernels (nq, rnq, sq, res, qkv) take a last `f32` parameter for linears in a format other than int8
//! convrot: their products come in already F32 (made by the shared linear) and the rows they make for the next product
//! go out in F32, unrotated, where the q8 array was. Left 0 (as the text encoder leaves it), they are the int8 kernels.

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, launch};
use crate::tensor::{DType, Tensor};

pub(crate) static FX: KernelSource = KernelSource {
    name: "fx",
    src: include_str!("../../kernels/fx_kernels.cu"),
    no_fma: false,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fx {
    /// norm (and modulation), Hadamard rotation, int8 row quantization: x, P, m, q8, xs
    Nq = 0,
    /// rotation, quantization: a, q8, xs
    Rq = 1,
    /// gated residual, then Nq of the new rows: x, c, P, xs, m, q8
    Rnq = 2,
    /// SwiGLU of the int32 GEMM output, rotation, quantization: c, P, xs, q8
    Sq = 3,
    /// gated residual, per-segment sums of squares: x, c, P, xs, m, ps
    Res = 4,
    /// DiT q, k, v: dequantize, per-head RMS norm, RoPE at the rows' positions: c, P, xs, qh, kh, vh
    Qkv = 5,
    /// text encoder q, k or v: dequantize, per-head norm, RoPE: c, P, xs, invf, o
    Tq = 6,
    /// text encoder SwiGLU of two int32 outputs, rotation, quantization: cg, cu, P, xs, q8, rot
    S2q = 7,
    /// VAE RMSNorm: x, P, out
    Vnorm = 8,
    /// VAE q, k, v: bias, norms, RoPE over the tile's grid: c, P, invf, qh, kh, vh
    Vqkv = 9,
    /// VAE bias, gated residual, optional RMSNorm: h, c, P, out
    Bresn = 10,
    /// VAE bias, SwiGLU: c, P, out
    Bsw = 11,
    /// VAE tile blend: dt, b0, b1, plan
    Vblend = 12,
    /// standard normal noise from a seed: out
    Noise = 13,
}

const NAMES: [&str; 14] = [
    "fx_nq",
    "fx_rq",
    "fx_rnq",
    "fx_sq",
    "fx_res",
    "fx_qkv",
    "fx_tq",
    "fx_s2q",
    "fx_vnorm",
    "fx_vqkv",
    "fx_bresn",
    "fx_bsw",
    "fx_vblend",
    "fx_noise",
];

fn max3(a: u64, b: u64, c: u64) -> u64 {
    a.max(b).max(c)
}

/// The F32 bits of x, for a kernel parameter.
pub fn bits(x: f32) -> u32 {
    x.to_bits()
}

/// Runs fused kernel `id` over `rows` rows. `arrays` are the kernel's six arrays (None: an unused slot); `params` up
/// to eleven parameters (the rest are 0).
pub fn fx(e: &Engine, id: Fx, arrays: [Option<&Tensor>; 6], rows: u32, params: &[u32]) -> Result<()> {
    ensure!(params.len() <= 12, "{}: at most 12 parameters", NAMES[id as usize]);
    ensure!(rows > 0, "{}: no rows", NAMES[id as usize]);
    let mut p = [0u32; 12];
    p[..params.len()].copy_from_slice(params);
    let v: [u64; 12] = p.map(|x| x as u64);
    let r = rows as u64;
    let mut need = [1u64; 6];
    let (mut gy, mut block, mut smem) = (1u32, 256u32, 0u32);
    let bad = |why: &str| Error::Shape(format!("{}: {why}", NAMES[id as usize]));
    match id {
        Fx::Nq => {
            need[0] = r * v[0];
            need[1] = v[3] + v[0];
            need[2] = max3(v[4], v[5], 0) + v[6] + v[0];
            // (int8 bytes, or with f32 the row as it is)
            need[3] = if v[8] != 0 { r * v[0] } else { r * v[0] / 4 };
            need[4] = r;
            // (the Hadamard pass works on whole chunks of 256 cells, in shared memory of the row's size)
            if !v[0].is_multiple_of(256) || v[0] * 4 > u32::MAX as u64 {
                return Err(bad("row length not a multiple of 256, or too long"));
            }
            smem = (v[0] * 4) as u32;
        }
        Fx::Rq => {
            need[0] = r * v[0];
            need[1] = r * v[0] / 4;
            need[2] = r;
            // (the Hadamard pass works on whole chunks of 256 cells, in shared memory of the row's size)
            if !v[0].is_multiple_of(256) || v[0] * 4 > u32::MAX as u64 {
                return Err(bad("row length not a multiple of 256, or too long"));
            }
            smem = (v[0] * 4) as u32;
        }
        Fx::Rnq => {
            need[0] = r * v[0];
            need[1] = r * v[0];
            need[2] = v[3].max(v[5]) + v[0];
            need[3] = r;
            need[4] = max3(v[4], v[6], v[7]) + v[8] + v[0];
            need[5] = if v[10] != 0 { r * v[0] } else { r * v[0] / 4 };
            // (the Hadamard pass works on whole chunks of 256 cells, in shared memory of the row's size)
            if !v[0].is_multiple_of(256) || v[0] * 4 > u32::MAX as u64 {
                return Err(bad("row length not a multiple of 256, or too long"));
            }
            smem = (v[0] * 4) as u32;
        }
        Fx::Sq => {
            need[0] = r * 2 * v[0];
            need[1] = v[1] + 2 * v[0];
            need[2] = r;
            need[3] = if v[2] != 0 { r * v[0] } else { r * v[0] / 4 };
            // (the Hadamard pass works on whole chunks of 256 cells, in shared memory of the row's size)
            if !v[0].is_multiple_of(256) || v[0] * 4 > u32::MAX as u64 {
                return Err(bad("row length not a multiple of 256, or too long"));
            }
            smem = (v[0] * 4) as u32;
            block = 1024;
        }
        Fx::Res => {
            need[0] = r * v[0];
            need[1] = r * v[0];
            need[2] = v[2] + v[0];
            need[3] = r;
            need[4] = v[3] + v[4] + v[0];
            need[5] = r * v[5];
        }
        Fx::Qkv => {
            need[0] = r * v[0];
            need[1] = max3(v[7] + 3 * v[1], v[8] + 128, v[9] + 128);
            // (every row's scale, then the rows' positions at v[4])
            need[2] = v[2].max(v[4] + 3 * v[2]);
            need[3] = v[10] * v[2] * 128;
            need[4] = need[3];
            need[5] = need[3];
            gy = v[10] as u32;
            block = 128;
            if v[3] + r > v[2] || (v[6] + v[10]) * 128 > v[1] {
                return Err(bad("rows or heads out of range"));
            }
            // (v's columns are the third run of a row: after q's and k's)
            if 2 * v[1] + (v[6] + v[10]) * 128 > v[0] {
                return Err(bad("the q, k and v columns do not fit a row"));
            }
        }
        Fx::Tq => {
            need[0] = r * v[0];
            need[1] = (v[5] + v[1] * 128).max(v[6] + 128);
            need[2] = r;
            need[3] = if v[7] != 0 { r * 64 } else { 64 };
            need[4] = v[1] * v[2] * 128;
            gy = v[1] as u32;
            block = 128;
            if r > v[2] || v[1] * 128 > v[0] {
                return Err(bad("rows or heads out of range"));
            }
        }
        Fx::S2q => {
            need[0] = r * v[0];
            need[1] = r * v[0];
            need[2] = v[1].max(v[2]) + v[0];
            need[3] = r;
            need[4] = r * v[0] / 4;
            need[5] = r * v[0];
            if !v[0].is_multiple_of(256) {
                return Err(bad("row length not a multiple of 256"));
            }
        }
        Fx::Vnorm => {
            need[0] = r * v[0];
            need[1] = v[2] + v[0];
            need[2] = r * v[0];
        }
        Fx::Vqkv => {
            need[0] = r * v[3] * 192;
            need[1] = v[1] + v[3] * 192;
            need[2] = 8;
            need[3] = r * v[3] * 64;
            need[4] = need[3];
            need[5] = need[3];
            gy = v[3] as u32;
            block = 64;
            if v[2] == 0 || v[3] == 0 || !r.is_multiple_of(v[2]) {
                return Err(bad("rows not whole tiles"));
            }
        }
        Fx::Bresn => {
            need[0] = r * v[0];
            need[1] = r * v[0];
            need[2] = max3(v[2], v[3], if v[5] != 0 { v[4] } else { 0 }) + v[0];
            need[3] = if v[5] != 0 { r * v[0] } else { 1 };
        }
        Fx::Bsw => {
            need[0] = r * 2 * v[0];
            need[1] = v[1] + 2 * v[0];
            need[2] = r * v[0];
        }
        Fx::Vblend => {
            need[1] = 3 * v[0] * v[1];
            need[2] = need[1];
            need[3] = 64;
            if r != 3 * v[1] {
                return Err(bad("rows must be 3 * h"));
            }
        }
        Fx::Noise => {
            need[0] = v[0];
            if r * 2 * 256 < v[0] {
                return Err(bad("too few rows for n"));
            }
        }
    }
    let dev = &e.dev;
    // an unused slot gets a one-cell array, as the effect's callers passed
    let dummy = Tensor::zeros(dev, DType::F32, [1])?;
    let mut ptrs = [0u64; 6];
    for (i, a) in arrays.iter().enumerate() {
        let t = a.unwrap_or(&dummy);
        ensure!(
            t.dt.size() == 4 || t.dt == DType::I8,
            "{}: array {i} is {:?}",
            NAMES[id as usize],
            t.dt
        );
        let cells = (t.bytes() / 4) as u64;
        ensure!(
            cells >= need[i],
            "{}: array {i} holds {cells} cells, needs {}",
            NAMES[id as usize],
            need[i]
        );
        ptrs[i] = t.ptr();
    }
    let f = dev.function(&FX, NAMES[id as usize])?;
    if smem > 48 * 1024 {
        crate::error::check(
            unsafe {
                cudarc::driver::sys::cuFuncSetAttribute(
                    f.cu_function(),
                    cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                )
            },
            "cuFuncSetAttribute",
        )?;
    }
    launch(
        dev,
        &f,
        (rows, gy, 1),
        block,
        smem,
        &mut [
            arg(&ptrs[0]),
            arg(&ptrs[1]),
            arg(&ptrs[2]),
            arg(&ptrs[3]),
            arg(&ptrs[4]),
            arg(&ptrs[5]),
            arg(&p),
        ],
    )
}
