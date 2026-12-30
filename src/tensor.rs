//! Tensors: device memory with a dtype and an exact shape.
//!
//! A tensor's memory comes from CUDA's stream-ordered pool on the compute stream and goes back to it when the last
//! clone of the tensor is dropped, after the GPU work already queued on that stream. So model code allocates freely and
//! a node's temporaries die at the end of their scope.

use std::fmt;
use std::sync::Arc;

use cudarc::driver::sys;

use crate::device::Device;
use crate::error::{Result, check, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    I32,
    /// fp8 e4m3fn (fp8 checkpoints' weights, and activations quantized for an fp8 product)
    F8E4M3,
    /// bytes (NVFP4's packed values)
    U8,
}

impl DType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::F8E4M3 | DType::U8 => 1,
        }
    }
}

/// Sizes, outermost first.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    pub fn numel(&self) -> usize {
        self.0.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// The two sizes of a matrix, or a shape error naming `what`.
    pub fn dims2(&self, what: &str) -> Result<[usize; 2]> {
        ensure!(self.0.len() == 2, "{what} must be a matrix, got shape {self:?}");
        Ok([self.0[0], self.0[1]])
    }

    /// The three sizes of a rank-3 tensor, or a shape error naming `what`.
    pub fn dims3(&self, what: &str) -> Result<[usize; 3]> {
        ensure!(self.0.len() == 3, "{what} must have rank 3, got shape {self:?}");
        Ok([self.0[0], self.0[1], self.0[2]])
    }

    /// The four sizes of a rank-4 tensor, or a shape error naming `what`.
    pub fn dims4(&self, what: &str) -> Result<[usize; 4]> {
        ensure!(self.0.len() == 4, "{what} must have rank 4, got shape {self:?}");
        Ok([self.0[0], self.0[1], self.0[2], self.0[3]])
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(s: [usize; N]) -> Self {
        Shape(s.to_vec())
    }
}

impl From<&[usize]> for Shape {
    fn from(s: &[usize]) -> Self {
        Shape(s.to_vec())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(s: Vec<usize>) -> Self {
        Shape(s)
    }
}

/// Device memory from the pool, returned to it on drop in compute-stream order; or memory another owner keeps (a
/// weight store's weight, `Tensor::borrowed`), left as it is.
pub(crate) struct DeviceBuf {
    pub(crate) ptr: sys::CUdeviceptr,
    dev: Arc<Device>,
    owned: bool,
}

impl DeviceBuf {
    pub(crate) fn new(dev: &Arc<Device>, bytes: usize) -> Result<DeviceBuf> {
        let mut ptr = 0;
        // a zero-byte request still gets an address, so every tensor has a valid pointer
        dev.ctx.bind_to_thread()?;
        check(
            crate::device::alloc_retry(&dev.ctx, || unsafe {
                sys::cuMemAllocAsync(&mut ptr, bytes.max(1), dev.cu_stream())
            }),
            "cuMemAllocAsync",
        )?;
        Ok(DeviceBuf {
            ptr,
            dev: dev.clone(),
            owned: true,
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        let _ = self.dev.ctx.bind_to_thread();
        unsafe {
            sys::cuMemFreeAsync(self.ptr, self.dev.cu_stream());
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    pub(crate) buf: Arc<DeviceBuf>,
    /// where this tensor starts in `buf`, in bytes (a view's offset; 0 for a whole buffer)
    off: usize,
    pub dt: DType,
    pub shape: Shape,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor({:?}, {:?})", self.dt, self.shape)
    }
}

impl Tensor {
    /// A tensor whose contents are whatever the pool hands back: every op that allocates its output writes all of it.
    pub fn alloc(dev: &Arc<Device>, dt: DType, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        let buf = DeviceBuf::new(dev, shape.numel() * dt.size())?;
        Ok(Tensor {
            buf: Arc::new(buf),
            off: 0,
            dt,
            shape,
        })
    }

    /// A tensor over device memory something else owns and frees (a weight's GPU copy, `WeightStore::view`): it must
    /// stay allocated while ops that read this tensor are queued.
    pub(crate) fn borrowed(dev: &Arc<Device>, ptr: sys::CUdeviceptr, dt: DType, shape: impl Into<Shape>) -> Tensor {
        Tensor {
            buf: Arc::new(DeviceBuf {
                ptr,
                dev: dev.clone(),
                owned: false,
            }),
            off: 0,
            dt,
            shape: shape.into(),
        }
    }

    pub fn zeros(dev: &Arc<Device>, dt: DType, shape: impl Into<Shape>) -> Result<Tensor> {
        let t = Tensor::alloc(dev, dt, shape)?;
        check(
            unsafe { sys::cuMemsetD8Async(t.ptr(), 0, t.bytes(), dev.cu_stream()) },
            "cuMemsetD8Async",
        )?;
        Ok(t)
    }

    /// A tensor holding `bytes`, which must be exactly the shape's size in this dtype.
    pub fn from_bytes(dev: &Arc<Device>, dt: DType, shape: impl Into<Shape>, bytes: &[u8]) -> Result<Tensor> {
        let shape = shape.into();
        ensure!(
            bytes.len() == shape.numel() * dt.size(),
            "{} bytes do not fill a {dt:?} tensor of shape {shape:?}",
            bytes.len()
        );
        let t = Tensor::alloc(dev, dt, shape)?;
        // from pageable memory the copy is complete when the call returns, so `bytes` may be dropped at once
        check(
            unsafe { sys::cuMemcpyHtoDAsync_v2(t.ptr(), bytes.as_ptr() as *const _, bytes.len(), dev.cu_stream()) },
            "cuMemcpyHtoDAsync",
        )?;
        Ok(t)
    }

    pub fn from_f32(dev: &Arc<Device>, shape: impl Into<Shape>, data: &[f32]) -> Result<Tensor> {
        Tensor::from_bytes(dev, DType::F32, shape, bytemuck_f32(data))
    }

    /// The contents, copied to the host after everything queued so far.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.bytes()];
        let dev = &self.buf.dev;
        check(
            unsafe { sys::cuMemcpyDtoHAsync_v2(out.as_mut_ptr() as *mut _, self.ptr(), out.len(), dev.cu_stream()) },
            "cuMemcpyDtoHAsync",
        )?;
        dev.synchronize()?;
        Ok(out)
    }

    /// A window of `n` (rows, columns) of every channel copied between this [C, H, W] F32 tensor at `here` (y, x) and
    /// a host array [C][hh][hw] at `there`, either way (`to_host`), one 2D copy a channel. Done when it returns.
    #[allow(clippy::too_many_arguments)]
    fn window_host(
        &self,
        here: (usize, usize),
        host: *mut u8,
        host_len: usize,
        elem: usize,
        (hh, hw): (usize, usize),
        there: (usize, usize),
        (ny, nx): (usize, usize),
        to_host: bool,
    ) -> Result<()> {
        ensure!(
            self.dt.size() == elem,
            "a window of a {:?} tensor to host values of {elem} bytes",
            self.dt
        );
        let b = elem;
        let [c, h, w] = self.shape.dims3("a window's tensor")?;
        ensure!(
            host_len == c * hh * hw && here.0 + ny <= h && here.1 + nx <= w && there.0 + ny <= hh && there.1 + nx <= hw,
            "a window of {ny}x{nx} at {here:?} of {c}x{h}x{w} and at {there:?} of {host_len} values ({hh}x{hw} a channel)"
        );
        if ny == 0 || nx == 0 {
            return Ok(());
        }
        let dev = &self.buf.dev;
        for ch in 0..c {
            let (dev_x, dev_y, dev_pitch) = (here.1 * b, ch * h + here.0, w * b);
            let (host_x, host_y, host_pitch) = (there.1 * b, ch * hh + there.0, hw * b);
            let (device, hosted) = (
                sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                sys::CUmemorytype::CU_MEMORYTYPE_HOST,
            );
            let (null, null_mut, array) = (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut());
            let m = if to_host {
                sys::CUDA_MEMCPY2D {
                    srcXInBytes: dev_x,
                    srcY: dev_y,
                    srcMemoryType: device,
                    srcHost: null,
                    srcDevice: self.ptr(),
                    srcArray: array,
                    srcPitch: dev_pitch,
                    dstXInBytes: host_x,
                    dstY: host_y,
                    dstMemoryType: hosted,
                    dstHost: host as *mut _,
                    dstDevice: 0,
                    dstArray: array,
                    dstPitch: host_pitch,
                    WidthInBytes: nx * b,
                    Height: ny,
                }
            } else {
                sys::CUDA_MEMCPY2D {
                    srcXInBytes: host_x,
                    srcY: host_y,
                    srcMemoryType: hosted,
                    srcHost: host as *const _,
                    srcDevice: 0,
                    srcArray: array,
                    srcPitch: host_pitch,
                    dstXInBytes: dev_x,
                    dstY: dev_y,
                    dstMemoryType: device,
                    dstHost: null_mut,
                    dstDevice: self.ptr(),
                    dstArray: array,
                    dstPitch: dev_pitch,
                    WidthInBytes: nx * b,
                    Height: ny,
                }
            };
            check(
                unsafe { sys::cuMemcpy2DAsync_v2(&m, dev.cu_stream()) },
                "cuMemcpy2DAsync",
            )?;
        }
        dev.synchronize()
    }

    /// A window of `n` (rows, columns) of every channel copied from this [C, H, W] tensor at `from` (y, x) into a
    /// host array [C][hh][hw] at `to`, of values the tensor's size (F32 as f32, BF16 as u16).
    pub fn window_to_host<T: Copy>(
        &self,
        from: (usize, usize),
        host: &mut [T],
        size: (usize, usize),
        to: (usize, usize),
        n: (usize, usize),
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        self.window_host(from, host.as_mut_ptr() as *mut u8, host.len(), elem, size, to, n, true)
    }

    /// A window of `n` (rows, columns) of every channel copied from a host array [C][hh][hw] at `from` (y, x) into
    /// this [C, H, W] tensor at `to`, of values the tensor's size (F32 as f32, BF16 as u16).
    pub fn window_from_host<T: Copy>(
        &self,
        to: (usize, usize),
        host: &[T],
        size: (usize, usize),
        from: (usize, usize),
        n: (usize, usize),
    ) -> Result<()> {
        let elem = std::mem::size_of::<T>();
        self.window_host(to, host.as_ptr() as *mut u8, host.len(), elem, size, from, n, false)
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        ensure!(self.dt == DType::F32, "to_f32 on a {:?} tensor", self.dt);
        Ok(self
            .to_bytes()?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn to_i32(&self) -> Result<Vec<i32>> {
        ensure!(self.dt == DType::I32, "to_i32 on a {:?} tensor", self.dt);
        Ok(self
            .to_bytes()?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The same memory seen as values of another type of the same size, for a kernel that turns each into the other where
    /// it is.
    pub(crate) fn retyped(&self, dt: DType) -> Result<Tensor> {
        ensure!(
            dt.size() == self.dt.size(),
            "cannot see {:?} values as {dt:?}: their sizes differ",
            self.dt
        );
        Ok(Tensor {
            buf: self.buf.clone(),
            off: self.off,
            dt,
            shape: self.shape.clone(),
        })
    }

    /// The same memory seen with another shape of the same size.
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        ensure!(
            shape.numel() == self.shape.numel(),
            "cannot reshape {:?} to {shape:?}",
            self.shape
        );
        Ok(Tensor {
            buf: self.buf.clone(),
            off: self.off,
            dt: self.dt,
            shape,
        })
    }

    /// The first `shape.numel()` elements of the same memory, seen with `shape` (a scratch buffer reused for
    /// smaller tensors).
    pub fn prefix(&self, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        ensure!(
            shape.numel() <= self.shape.numel(),
            "{shape:?} does not fit in {:?}",
            self.shape
        );
        Ok(Tensor {
            buf: self.buf.clone(),
            off: self.off,
            dt: self.dt,
            shape,
        })
    }

    /// Entries `start..start + count` along the first dimension, as a view of the same memory (no copy).
    pub fn slice0(&self, start: usize, count: usize) -> Result<Tensor> {
        ensure!(!self.shape.0.is_empty(), "slice0 of a scalar");
        let d0 = self.shape.0[0];
        ensure!(
            start.checked_add(count).is_some_and(|end| end <= d0),
            "slice0: {count} from {start} of {:?}",
            self.shape
        );
        let inner = self.shape.numel() / d0.max(1);
        let mut dims = self.shape.0.clone();
        dims[0] = count;
        Ok(Tensor {
            buf: self.buf.clone(),
            off: self.off + start * inner * self.dt.size(),
            dt: self.dt,
            shape: Shape(dims),
        })
    }

    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    pub fn bytes(&self) -> usize {
        self.numel() * self.dt.size()
    }

    pub(crate) fn ptr(&self) -> sys::CUdeviceptr {
        self.buf.ptr + self.off as u64
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.buf.dev
    }
}

fn bytemuck_f32(data: &[f32]) -> &[u8] {
    // f32 has no padding and any byte pattern is a valid u8
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

/// Values in the host's memory (F32 as f32, BF16 as u16), page-locked while they live so the GPU's copies to and from
/// them run at full speed (plain memory where the driver will not lock them).
pub struct Pinned<T: Copy + Default = f32> {
    v: Vec<T>,
    locked: bool,
}

impl<T: Copy + Default> Pinned<T> {
    /// `n` zeros.
    pub fn zeros(n: usize) -> Pinned<T> {
        Pinned::zeros_as(n, true)
    }

    /// `n` zeros, locked in memory only if `lock`: what is not can be swapped out, so it cannot starve the system.
    pub fn zeros_as(n: usize, lock: bool) -> Pinned<T> {
        let mut v = vec![T::default(); n];
        let bytes = std::mem::size_of_val(&v[..]);
        let locked = lock
            && n > 0
            && unsafe { sys::cuMemHostRegister_v2(v.as_mut_ptr() as *mut _, bytes, 0) } == sys::CUresult::CUDA_SUCCESS;
        Pinned { v, locked }
    }
}

impl Pinned<u16> {
    /// Queues a copy of a 16-bit tensor to the values from `at` on. They must live, and be left alone, until the device
    /// has been waited for.
    pub(crate) fn take(&mut self, at: usize, t: &Tensor) -> Result<()> {
        ensure!(
            t.dt.size() == 2 && at + t.numel() <= self.v.len(),
            "a copy of {:?} to the host at {at}",
            t.shape
        );
        let dev = t.device();
        dev.ctx.bind_to_thread()?;
        let to = self.v[at..].as_mut_ptr() as *mut _;
        check(
            unsafe { sys::cuMemcpyDtoHAsync_v2(to, t.ptr(), t.bytes(), dev.cu_stream()) },
            "cuMemcpyDtoHAsync",
        )
    }

    /// Queues a copy of the values from `at` on to a 16-bit tensor, under `take`'s rule.
    pub(crate) fn give(&self, at: usize, t: &Tensor) -> Result<()> {
        ensure!(
            t.dt.size() == 2 && at + t.numel() <= self.v.len(),
            "a copy of {:?} from the host at {at}",
            t.shape
        );
        let dev = t.device();
        dev.ctx.bind_to_thread()?;
        let from = self.v[at..].as_ptr() as *const _;
        check(
            unsafe { sys::cuMemcpyHtoDAsync_v2(t.ptr(), from, t.bytes(), dev.cu_stream()) },
            "cuMemcpyHtoDAsync",
        )
    }
}

impl<T: Copy + Default> std::ops::Deref for Pinned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.v
    }
}

impl<T: Copy + Default> std::ops::DerefMut for Pinned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.v
    }
}

impl<T: Copy + Default> Drop for Pinned<T> {
    fn drop(&mut self) {
        if self.locked {
            unsafe {
                sys::cuMemHostUnregister(self.v.as_mut_ptr() as *mut _);
            }
        }
    }
}
