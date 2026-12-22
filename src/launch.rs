//! Launching a compiled kernel on the compute stream with raw arguments.

use std::ffi::c_void;

use cudarc::driver::{CudaFunction, result};

use crate::device::Device;
use crate::error::{Error, Result};

/// A kernel argument: a pointer to a value whose layout matches the kernel parameter (device pointers as u64, `int`
/// as i32, `float` as f32, `long long` and `unsigned long long` as i64 and u64).
pub(crate) fn arg<T>(v: &T) -> *mut c_void {
    v as *const T as *mut c_void
}

/// Queues `f` on the compute stream. The values behind `args` must live until this returns (the driver copies them).
pub(crate) fn launch(
    dev: &Device,
    f: &CudaFunction,
    grid: (u32, u32, u32),
    block: u32,
    smem: u32,
    args: &mut [*mut c_void],
) -> Result<()> {
    dev.ctx.bind_to_thread()?;
    unsafe { result::launch_kernel(f.cu_function(), grid, (block, 1, 1), smem, dev.cu_stream(), args) }
        .map_err(|e| Error::driver(e.0, format!("launch: {e:?}")))
}

/// Blocks for a grid-stride loop over n elements: enough to fill the GPU, no more than the loop needs.
pub(crate) fn blocks_for(n: usize) -> u32 {
    (n.div_ceil(256)).clamp(1, 65_535 * 8) as u32
}

/// Lets `f` take `bytes` of dynamic shared memory (needed above 48 KiB).
pub(crate) fn allow_smem(f: &cudarc::driver::CudaFunction, bytes: u32) -> Result<()> {
    crate::error::check(
        unsafe {
            cudarc::driver::sys::cuFuncSetAttribute(
                f.cu_function(),
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                bytes as i32,
            )
        },
        "cuFuncSetAttribute",
    )
}
