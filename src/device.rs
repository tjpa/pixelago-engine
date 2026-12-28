//! The GPU the engine runs on: a CUDA context, one compute stream that every op queues on, a cuBLAS handle bound to
//! that stream, and CUDA kernels compiled from source with NVRTC and cached on disk.
//!
//! Everything the compute stream runs is ordered by the stream itself, so ops need no events among themselves. The only
//! other stream is the weight store's copy stream; a matmul waits for its weight's copy through that weight's event
//! (see `weights.rs`).

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cudarc::cublas::CudaBlas;
use cudarc::driver::sys;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream};
use cudarc::nvrtc::Ptx;

use crate::error::{Error, Result, check};

/// CUDA C source for a set of kernels, compiled together as one module.
pub struct KernelSource {
    /// A short name, used for the cache file and in error messages.
    pub name: &'static str,
    /// The source text.
    pub src: &'static str,
    /// Compile without fused multiply-adds (`--fmad=false`): for kernels whose results must be bit-identical to
    /// separate multiplies and adds (a host form's, for one).
    pub no_fma: bool,
}

pub struct Device {
    pub(crate) ctx: Arc<CudaContext>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) blas: Mutex<CudaBlas>,
    arch: String,
    modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
}

/// This process's spill folder, if `spill_dir` made it.
pub(crate) fn spill_dir_if_made() -> Option<PathBuf> {
    let d = cache_dir()?
        .parent()?
        .join("spill")
        .join(std::process::id().to_string());
    d.is_dir().then_some(d)
}

/// Gives the memory pool's unused cache back to the driver, after the GPU work queued so far (so what it freed is
/// free): for an allocation that found the card full. The pool keeps what it frees (its release threshold is
/// unbounded, so allocating stays fast), and memory allocated outside it (a weight loaded straight to the GPU, a
/// cuBLAS workspace, or a block of another size) cannot use that cache; on a large card it never matters.
pub(crate) fn trim_pool(ctx: &CudaContext) {
    unsafe {
        let _ = ctx.bind_to_thread();
        sys::cuCtxSynchronize();
        let mut pool = std::ptr::null_mut();
        if sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()) == sys::CUresult::CUDA_SUCCESS {
            sys::cuMemPoolTrimTo(pool, 0);
        }
    }
}

/// Runs a CUDA allocation, and once more after `trim_pool` if it found the card full.
pub(crate) fn alloc_retry(ctx: &CudaContext, mut f: impl FnMut() -> sys::CUresult) -> sys::CUresult {
    match f() {
        sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY => {
            trim_pool(ctx);
            f()
        }
        r => r,
    }
}

/// The NVIDIA driver the engine runs on: Ok with the CUDA version it supports (13000 for 13.0), or, in words for the
/// person at the machine, why it cannot be used. The engine needs CUDA 13, which comes with driver 580 or newer.
pub fn driver() -> std::result::Result<i32, String> {
    let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
    // (libloading's message is "dlopen failed"; the loader's own reason is its source)
    let why = |e: libloading::Error| match std::error::Error::source(&e) {
        Some(s) => s.to_string(),
        None => e.to_string(),
    };
    let advice = "Pixelago needs an NVIDIA GPU with the NVIDIA driver, version 580 or newer, installed";
    // SAFETY: loading the driver runs only its initialisers; cuDriverGetVersion writes one int and needs no cuInit
    let version = unsafe {
        let lib = libloading::Library::new(name)
            .map_err(|e| format!("No NVIDIA driver was found ({}). {advice}.", why(e)))?;
        let get: libloading::Symbol<unsafe extern "C" fn(*mut c_int) -> c_int> = lib
            .get(b"cuDriverGetVersion\0")
            .map_err(|e| format!("The NVIDIA driver ({name}) cannot be used ({}). {advice}.", why(e)))?;
        let mut v: c_int = 0;
        if get(&mut v) != 0 {
            return Err(format!(
                "The NVIDIA driver ({name}) did not say which CUDA version it supports. {advice}."
            ));
        }
        v
    };
    if version < 13000 {
        return Err(format!(
            "The NVIDIA driver supports CUDA {}.{}, and Pixelago needs CUDA 13, which comes with driver 580 or newer. Update the NVIDIA driver.",
            version / 1000,
            version % 1000 / 10
        ));
    }
    Ok(version)
}

/// The window streamed models' layers pass through on their way to the GPU, in MiB: fetched copies may take the
/// budget for resident models plus this. (On a card with less than 24 GiB free, `stream_mb`: smaller.)
pub const STREAM_MB: u64 = 4096;

/// The streaming window when `free` MiB of the GPU are free: STREAM_MB from 24 GiB free, less below (a quarter of
/// what is free past 8 GiB, at least 1 GiB), so a 12 GB card keeps room for a model to stay resident. (It grows by a
/// quarter as much as what is free: the budget never shrinks as the card grows.)
pub fn stream_mb(free: u64) -> u64 {
    (free.saturating_sub(8 << 10) / 4).clamp(1024, STREAM_MB)
}

/// GPU 0's free memory in MiB as the engine starts (what the desktop and other programs leave), from the driver; None
/// when there is no driver to ask.
pub fn free_memory_mb() -> Option<u64> {
    driver().ok()?;
    let ctx = cudarc::driver::CudaContext::new(0).ok()?;
    ctx.bind_to_thread().ok()?;
    cudarc::driver::result::mem_get_info()
        .ok()
        .map(|(free, _)| free as u64 >> 20)
}

/// The memory budget for resident models when `free` MiB of the GPU are free: all of it but the streaming window
/// (`stream_mb`) and 3.5 GiB for a run's temporaries, at least 1 GiB. (The budget plus the window must fit in what is
/// free, or a run fails for want of GPU memory.)
pub fn budget_mb(free: u64) -> u32 {
    free.saturating_sub(stream_mb(free) + 3584)
        .max(1024)
        .min(u32::MAX as u64) as u32
}

/// The CUDA libraries the engine loads, each as it is named on this system. cudarc panics when one cannot be loaded
/// (with advice about `LD_LIBRARY_PATH`, even on Windows), so the driver and they are looked at first, and a missing
/// one is an error that says what to do.
fn missing_libraries() -> Result<()> {
    driver().map_err(Error::Cuda)?;
    let (blas, rtc) = if cfg!(windows) {
        ("cublas64_13.dll and cublasLt64_13.dll", "nvrtc64_130_0.dll")
    } else {
        ("libcublas.so.13 and libcublasLt.so.13", "libnvrtc.so.13")
    };
    // (cuBLAS loads only with cuBLASLt beside it)
    let libs: [(String, unsafe fn() -> bool); 2] = [
        (format!("cuBLAS ({blas})"), cudarc::cublas::sys::is_culib_present),
        (format!("NVRTC ({rtc})"), cudarc::nvrtc::sys::is_culib_present),
    ];
    // (each only tries to load the library, and drops it)
    let missing: Vec<String> = libs
        .into_iter()
        .filter(|(_, present)| !unsafe { present() })
        .map(|(name, _)| name)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let path = if cfg!(windows) { "PATH" } else { "the library path" };
    Err(Error::Cuda(format!(
        "CUDA 13's {} cannot be loaded. Install CUDA 13, or put its libraries on {path}.",
        missing.join(" and ")
    )))
}

/// A point in the compute stream's work (`Device::mark`).
pub struct Mark(sys::CUevent);

impl Mark {
    /// Waits until the work queued before the mark has finished.
    pub fn wait(&self) -> Result<()> {
        check(unsafe { sys::cuEventSynchronize(self.0) }, "cuEventSynchronize")
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        unsafe {
            sys::cuEventDestroy_v2(self.0);
        }
    }
}

impl Device {
    /// Opens GPU `ordinal`. Freed device memory stays in CUDA's default pool for reuse instead of going back to the
    /// driver, so allocating a node's temporaries again on the next step is cheap.
    pub fn new(ordinal: usize) -> Result<Arc<Device>> {
        missing_libraries()?;
        let ctx = CudaContext::new(ordinal)?;
        // The engine orders its own work (one compute stream, events for weight copies), so cudarc's per-allocation
        // event tracking would only add work.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let blas = CudaBlas::new(stream.clone())?;
        let (major, minor) = ctx.compute_capability()?;
        unsafe {
            let mut pool = std::ptr::null_mut();
            check(
                sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()),
                "cuDeviceGetDefaultMemPool",
            )?;
            let mut keep: u64 = u64::MAX;
            check(
                sys::cuMemPoolSetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    &mut keep as *mut u64 as *mut _,
                ),
                "cuMemPoolSetAttribute",
            )?;
        }
        Ok(Arc::new(Device {
            ctx,
            stream,
            blas: Mutex::new(blas),
            arch: format!("sm_{major}{minor}"),
            modules: Mutex::new(HashMap::new()),
        }))
    }

    /// The compute stream's raw handle.
    pub(crate) fn cu_stream(&self) -> sys::CUstream {
        self.stream.cu_stream()
    }

    /// Waits until the GPU has finished everything queued on the compute stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    /// The GPU memory free now, in bytes (every process's use counted).
    pub fn free_memory(&self) -> Result<u64> {
        self.ctx.bind_to_thread()?;
        Ok(cudarc::driver::result::mem_get_info()?.0 as u64)
    }

    /// An attribute of the default memory pool, which the engine allocates from.
    fn pool_attr(&self, attr: sys::CUmemPool_attribute) -> Result<u64> {
        self.ctx.bind_to_thread()?;
        let mut v: u64 = 0;
        unsafe {
            let mut pool = std::ptr::null_mut();
            check(
                sys::cuDeviceGetDefaultMemPool(&mut pool, self.ctx.cu_device()),
                "cuDeviceGetDefaultMemPool",
            )?;
            check(
                sys::cuMemPoolGetAttribute(pool, attr, &mut v as *mut u64 as *mut _),
                "cuMemPoolGetAttribute",
            )?;
        }
        Ok(v)
    }

    /// The GPU memory an allocation could have now, in bytes: the driver's free memory, and what the engine's pool
    /// holds that nothing uses.
    pub fn available_memory(&self) -> Result<u64> {
        use sys::CUmemPool_attribute::*;
        let reserved = self.pool_attr(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
        let used = self.pool_attr(CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
        Ok(self.free_memory()? + reserved.saturating_sub(used))
    }

    /// The GPU memory the engine's pool holds now, in bytes: in use, and freed but kept for later allocations.
    pub fn reserved_memory(&self) -> Result<u64> {
        self.pool_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
    }

    /// The GPU memory the engine's pool has in use now, in bytes.
    pub fn used_memory(&self) -> Result<u64> {
        self.pool_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
    }

    /// The most GPU memory the engine's pool has had in use since `reset_peak_memory` (or since it began), in bytes.
    pub fn peak_memory(&self) -> Result<u64> {
        self.pool_attr(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH)
    }

    /// Starts `peak_memory` again from what is in use now.
    pub fn reset_peak_memory(&self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        unsafe {
            let mut pool = std::ptr::null_mut();
            check(
                sys::cuDeviceGetDefaultMemPool(&mut pool, self.ctx.cu_device()),
                "cuDeviceGetDefaultMemPool",
            )?;
            let mut zero: u64 = 0;
            check(
                sys::cuMemPoolSetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                    &mut zero as *mut u64 as *mut _,
                ),
                "cuMemPoolSetAttribute",
            )
        }
    }

    /// A mark in the compute stream after the work queued so far, to wait for that work alone (`Mark::wait`) while
    /// more is queued behind it.
    pub fn mark(&self) -> Result<Mark> {
        self.ctx.bind_to_thread()?;
        let mut ev = std::ptr::null_mut();
        unsafe {
            check(
                sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32),
                "cuEventCreate",
            )?;
            if let Err(e) = check(sys::cuEventRecord(ev, self.cu_stream()), "cuEventRecord") {
                sys::cuEventDestroy_v2(ev);
                return Err(e);
            }
        }
        Ok(Mark(ev))
    }

    /// The GPU's architecture, as NVRTC names it (for example `sm_120`).
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// A kernel from `source`, compiling the module on first use. Compiled modules are cached on disk under
    /// `$XDG_CACHE_HOME/pixelago/kernels` (or `~/.cache/...`; on Windows `%LOCALAPPDATA%\pixelago\cache\kernels`), keyed by the source, the architecture and the NVRTC
    /// version, so only the first run on a machine pays NVRTC's time.
    pub fn function(&self, source: &KernelSource, name: &str) -> Result<CudaFunction> {
        let module = self.module(source)?;
        module
            .load_function(name)
            .map_err(|e| Error::driver(e.0, format!("kernel {name} in {}: {e:?}", source.name)))
    }

    fn module(&self, source: &KernelSource) -> Result<Arc<CudaModule>> {
        let mut modules = self.modules.lock().unwrap();
        if let Some(m) = modules.get(source.name) {
            return Ok(m.clone());
        }
        let mut opts = nvrtc_options(&self.arch);
        if source.no_fma {
            opts.push("--fmad=false".to_string());
        }
        let (nv_major, nv_minor) = nvrtc_version();
        let mut key = fnv1a(0xcbf2_9ce4_8422_2325, source.src.as_bytes());
        key = fnv1a(key, HALF_H.as_bytes());
        for o in &opts {
            key = fnv1a(key, o.as_bytes());
        }
        key = fnv1a(key, format!("nvrtc {nv_major}.{nv_minor}").as_bytes());
        // (`.cubin2`: a module with its hash after it, `read_cache`. Versions before kept the bare module as `.cubin`
        // and load it unchecked, so the two never share a file)
        let path = cache_dir().map(|d| d.join(format!("{}-{key:016x}.cubin2", source.name)));
        let cached = path.as_ref().and_then(|p| read_cache(p));
        let module = match cached.map(|c| self.ctx.load_module(Ptx::from_binary(c))) {
            Some(Ok(m)) => m,
            // none cached (or a file that is not whole: `read_cache`), or one the driver does not load: compiled, and
            // kept in its place, so a bad file costs one compile and not every start
            _ => {
                let c = compile(source, &opts)?;
                if let Some(p) = &path {
                    write_cache(p, &c);
                }
                self.ctx.load_module(Ptx::from_binary(c))?
            }
        };
        modules.insert(source.name, module.clone());
        Ok(module)
    }
}

/// The NVRTC options every kernel is compiled with: this GPU's architecture and C++17. No include path: the one header
/// the kernels use (HALF_H) is handed to NVRTC with the source, so no CUDA toolkit is needed, only its libraries.
fn nvrtc_options(arch: &str) -> Vec<String> {
    vec![format!("--gpu-architecture={arch}"), "-std=c++17".to_string()]
}

/// The kernels' half and bfloat16 header (in place of CUDA's cuda_fp16.h and cuda_bf16.h), included as "half.h".
const HALF_H: &str = include_str!("../kernels/half.h");

fn nvrtc_version() -> (i32, i32) {
    let (mut major, mut minor): (c_int, c_int) = (0, 0);
    unsafe {
        cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor);
    }
    (major, minor)
}

fn compile(source: &KernelSource, opts: &[String]) -> Result<Vec<u8>> {
    use cudarc::nvrtc::{result, sys as nv};
    let src = CString::new(source.src).map_err(|_| Error::Cuda(format!("{}: NUL in source", source.name)))?;
    let name = CString::new(format!("{}.cu", source.name)).unwrap();
    let header = CString::new(HALF_H).unwrap();
    let header_name = CString::new("half.h").unwrap();
    let mut prog = std::ptr::null_mut();
    let created = unsafe {
        nv::nvrtcCreateProgram(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            1,
            &header.as_ptr(),
            &header_name.as_ptr(),
        )
    };
    if created != nv::nvrtcResult::NVRTC_SUCCESS {
        return Err(Error::Cuda(format!("nvrtc create: {created:?}")));
    }
    let out = (|| unsafe {
        if let Err(e) = result::compile_program(prog, opts) {
            let log = result::get_program_log(prog).unwrap_or_default();
            let log = CStr::from_ptr(log.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            return Err(Error::Cuda(format!(
                "NVRTC compile of {} failed ({e:?}):\n{log}",
                source.name
            )));
        }
        let mut size = 0usize;
        if nv::nvrtcGetCUBINSize(prog, &mut size) != nv::nvrtcResult::NVRTC_SUCCESS {
            return Err(Error::Cuda(format!("{}: no CUBIN", source.name)));
        }
        let mut cubin = vec![0u8; size];
        if nv::nvrtcGetCUBIN(prog, cubin.as_mut_ptr() as *mut c_char) != nv::nvrtcResult::NVRTC_SUCCESS {
            return Err(Error::Cuda(format!("{}: no CUBIN", source.name)));
        }
        Ok(cubin)
    })();
    unsafe {
        let _ = result::destroy_program(prog);
    }
    out
}

/// Where the weight store writes weights it can keep neither on the GPU nor in host memory (LoRA-merged copies on a
/// machine short of RAM): `spill/<process id>` beside the kernel cache, made on first use. Folders other engines left
/// (their processes gone: Linux) are removed then.
pub fn spill_dir() -> Option<PathBuf> {
    let root = cache_dir()?.parent()?.join("spill");
    let mine = root.join(std::process::id().to_string());
    if !mine.is_dir() {
        if cfg!(target_os = "linux")
            && let Ok(rd) = std::fs::read_dir(&root)
        {
            for d in rd.flatten() {
                let name = d.file_name().to_string_lossy().into_owned();
                if name.parse::<u32>().is_ok() && !std::path::Path::new("/proc").join(&name).exists() {
                    let _ = std::fs::remove_dir_all(d.path());
                }
            }
        }
        std::fs::create_dir_all(&mine).ok()?;
    }
    Some(mine)
}

#[cfg(windows)]
fn cache_dir() -> Option<PathBuf> {
    let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())?);
    Some(base.join("pixelago").join("cache").join("kernels"))
}

#[cfg(not(windows))]
fn cache_dir() -> Option<PathBuf> {
    let base = match std::env::var("XDG_CACHE_HOME") {
        Ok(x) if !x.is_empty() => PathBuf::from(x),
        _ => PathBuf::from(std::env::var("HOME").ok()?).join(".cache"),
    };
    Some(base.join("pixelago").join("kernels"))
}

/// A cached module's bytes, if the file is whole: `write_cache` ends it with its bytes' hash (8 bytes, little-endian),
/// and a file cut short, empty or changed (a full disk, a crash before its bytes reached the disk) does not check. The
/// driver is given a module's address and no length, so it must never be handed part of one.
fn read_cache(path: &std::path::Path) -> Option<Vec<u8>> {
    let mut file = std::fs::read(path).ok()?;
    let at = file.len().checked_sub(8).filter(|n| *n > 0)?;
    let sum = u64::from_le_bytes(file[at..].try_into().ok()?);
    file.truncate(at);
    (fnv1a(CACHE_SEED, &file) == sum).then_some(file)
}

const CACHE_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Writes a compiled module where the next run finds it, with its hash after it (`read_cache`): to a temporary name
/// of this write's own first, then renamed, so a reader never sees half a file. A failure only costs the next run a
/// compile.
fn write_cache(path: &std::path::Path, cubin: &[u8]) {
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // (two devices in one process may compile the same module at once)
    let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}-{n}.tmp", std::process::id()));
    let mut file = cubin.to_vec();
    file.extend_from_slice(&fnv1a(CACHE_SEED, cubin).to_le_bytes());
    if std::fs::write(&tmp, &file).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h = (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    /// A cached module is read back only whole: one cut short, empty, changed, or written before files carried their
    /// hash is not, and is compiled again.
    #[test]
    fn a_cached_module_that_is_not_whole_is_not_loaded() {
        use super::{read_cache, write_cache};
        let dir = std::env::temp_dir().join(format!("pixelago-kernel-cache-{}", std::process::id()));
        let path = dir.join("generic-0123456789abcdef.cubin2");
        let cubin: Vec<u8> = (0..5000u32).map(|i| (i * 31 % 251) as u8).collect();
        assert_eq!(read_cache(&path), None, "no file");
        write_cache(&path, &cubin);
        assert_eq!(read_cache(&path).as_deref(), Some(&cubin[..]));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let whole = std::fs::read(&path).unwrap();
        let mut changed = whole.clone();
        changed[100] ^= 1;
        for bad in [
            &whole[..whole.len() - 1],
            &whole[..2000],
            &whole[..8],
            &[][..],
            &cubin[..],
            &changed[..],
        ] {
            std::fs::write(&path, bad).unwrap();
            assert_eq!(read_cache(&path), None, "{} bytes", bad.len());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every kernel source compiles for the oldest GPUs the engine runs on (Ampere, sm_86) and for Ada (sm_89): a
    /// module fails whole, so one newer instruction (an fp8 conversion) would cost every kernel beside it. Only the
    /// NVFP4 activation kernels, run before Blackwell's FP4 product alone, are left out. Needs NVRTC, not a GPU.
    #[test]
    fn every_kernel_compiles_for_ampere_and_ada() {
        use crate::models::{flux2, ideogram, krea2, ltx, minimax, moss, qi21, qwen3, seedvr2, tiles, wan, zimage};
        let all = [
            &crate::ops::GENERIC,
            &crate::ops::CONV,
            &crate::ops::ATTN,
            &crate::ops::ATTN2,
            &crate::ops::ATTN256,
            &crate::ops::NO_FMA,
            &crate::ops::fx::FX,
            &crate::ops::fp8::FP8,
            &crate::sampling::solvers::SAMPLING,
            &flux2::dit::FLUX2,
            &moss::dit::MOSS,
            &moss::te::QWEN35,
            &qwen3::te::QWEN3,
            &qwen3::vision::QWEN3VL,
            &zimage::dit::ZIMAGE,
            &zimage::dit::ZIMAGE_I8,
            &krea2::dit::KREA2,
            &qi21::dit::QI21,
            &qi21::dit::QI21_I8,
            &krea2::dit::KREA2_I8,
            &ideogram::dit::IDEOGRAM,
            &wan::vae::WAN,
            &seedvr2::dit::SEEDVR2,
            &tiles::TILES,
            &crate::models::sound::SOUND,
            &minimax::H3V,
            &ltx::te::GEMMA4,
            &ltx::dit::LTX,
            &ltx::video_decoder::LTX_VAE,
            &crate::video::nvdec::VIDEO,
        ];
        for arch in ["sm_86", "sm_89"] {
            for k in all {
                let mut opts = super::nvrtc_options(arch);
                if k.no_fma {
                    opts.push("--fmad=false".into());
                }
                if let Err(e) = super::compile(k, &opts) {
                    panic!("{} for {arch}: {e}", k.name);
                }
            }
        }
    }

    #[test]
    fn budgets() {
        assert_eq!(super::budget_mb(31800), 24120, "a 32 GB card, the desktop elsewhere");
        assert_eq!(super::stream_mb(31800), 4096);
        assert_eq!(super::budget_mb(11263), 6655, "a 12 GB card with the desktop on it");
        assert_eq!(super::stream_mb(11263), 1024);
        assert_eq!(super::stream_mb(20000), 2952);
        assert_eq!(super::budget_mb(6144), 1536, "an 8 GB card");
        assert_eq!(super::budget_mb(4096), 1024, "never under 1 GiB");
        // the budget, the window and the temporaries fit in what is free (above the 1 GiB floor)
        for free in [6144, 8704, 11000, 11263, 16000, 24000, 24576, 31800] {
            assert!(
                super::budget_mb(free) as u64 + super::stream_mb(free) + 3584 <= free,
                "{free}"
            );
        }
        // a bigger card never gets a smaller budget
        for free in 4096..40000u64 {
            assert!(super::budget_mb(free + 1) >= super::budget_mb(free), "{free}");
        }
    }
}
