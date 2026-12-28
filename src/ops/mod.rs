//! The op library. Each op checks dtypes and shapes, computes its output's shape, and queues its kernels on the
//! compute stream; it returns at once.

mod attention;
mod conv;
mod elementwise;
pub mod fp8;
pub(crate) mod fx;
mod matmul;

pub use attention::{AttnMode, AttnOpts, OutLayout, attention, attention_into};
pub use conv::{
    add_channels, conv2d, conv2d_s2, conv2d_scratch, copy_window, from_rgb8, group_moments, group_norm,
    group_norm_given, patch2, scale_shift_ch, softmax_rows, to_rgb8, to_u8, unpatch2, upsample2,
};
pub use elementwise::{add, cast, cast_into, copy_cols, mul, rms_norm, scale_cols_bf16, silu, timestep_embedding};
pub use fx::{Fx, bits, fx};
pub use matmul::{MatB, Precision, gemm_f32_strided, gemm_half, matmul, matmul_acc_bf16};

use crate::device::KernelSource;

pub(crate) static GENERIC: KernelSource = KernelSource {
    name: "generic",
    src: include_str!("../../kernels/generic.cu"),
    no_fma: false,
};
pub(crate) static CONV: KernelSource = KernelSource {
    name: "conv",
    src: include_str!("../../kernels/conv.cu"),
    no_fma: false,
};
pub(crate) static ATTN: KernelSource = KernelSource {
    name: "attn",
    src: include_str!("../../kernels/attn_kernel.cu"),
    no_fma: false,
};
pub(crate) static ATTN256: KernelSource = KernelSource {
    name: "attn256",
    src: include_str!("../../kernels/attn256_kernel.cu"),
    no_fma: false,
};
pub(crate) static ATTN2: KernelSource = KernelSource {
    name: "attn2",
    src: include_str!("../../kernels/attn2_kernel.cu"),
    no_fma: false,
};
/// Simple kernels whose results must be bit-identical to unfused f32 arithmetic, compiled without fused multiply-adds.
pub(crate) static NO_FMA: KernelSource = KernelSource {
    name: "no_fma",
    src: include_str!("../../kernels/no_fma.cu"),
    no_fma: true,
};
