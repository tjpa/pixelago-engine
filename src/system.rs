//! The engine machine's load, for frontends watching it (protocol 7): CPU and memory from Linux's /proc (on Windows,
//! from GetSystemTimes and GlobalMemoryStatusEx), and the GPU's load, memory and temperature from NVIDIA's management
//! library (NVML), loaded at run time. Without NVML those figures are left out.
//!
//! The GPU is the one the engine runs on, CUDA device 0, found in NVML by its PCI bus id: NVML numbers GPUs by bus
//! order, CUDA by speed (and after CUDA_VISIBLE_DEVICES), so their indices can differ.

use std::ffi::{c_char, c_int, c_uint, c_void};

use pixelago_protocol::SystemStats;

/// CPU time counters from /proc/stat's first line: busy and total jiffies.
#[cfg(not(windows))]
fn cpu_times() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let line = text.lines().next()?;
    let v: Vec<u64> = line.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    if v.len() < 4 {
        return None;
    }
    // user nice system idle iowait irq softirq steal (guest time is already in user)
    let idle = v[3] + v.get(4).copied().unwrap_or(0);
    let total: u64 = v.iter().take(8).sum();
    Some((total - idle, total))
}

/// Memory in use (total less available) and total, bytes, from /proc/meminfo.
#[cfg(not(windows))]
pub(crate) fn memory() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> {
        let l = text.lines().find(|l| l.starts_with(name))?;
        l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
    };
    let total = field("MemTotal:")?;
    let avail = field("MemAvailable:")?;
    Some((total.saturating_sub(avail), total))
}

/// The memory (available, total), bytes, a limit on this process's control group leaves it: a container's, or a
/// systemd scope's with MemoryMax. The tightest of the group's and those it is in; None without one.
#[cfg(not(windows))]
pub(crate) fn memory_limit() -> Option<(u64, u64)> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let own = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let root = std::path::Path::new("/sys/fs/cgroup");
    let own = root.join(own);
    let read = |dir: &std::path::Path, name: &str| std::fs::read_to_string(dir.join(name)).ok();
    own.ancestors()
        .take_while(|d| d.starts_with(root))
        .filter_map(|d| {
            limit_leaves(
                &read(d, "memory.max")?,
                &read(d, "memory.current")?,
                &read(d, "memory.stat")?,
            )
        })
        .min()
}

/// What a control group's `memory.max` leaves, given its other files: file pages it holds count as free, as the kernel
/// drops them first.
#[cfg(not(windows))]
fn limit_leaves(max: &str, current: &str, stat: &str) -> Option<(u64, u64)> {
    let max: u64 = max.trim().parse().ok()?;
    let used: u64 = current.trim().parse().ok()?;
    let files: u64 = stat
        .lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(k, _)| matches!(*k, "inactive_file" | "active_file"))
        .filter_map(|(_, v)| v.trim().parse::<u64>().ok())
        .sum();
    Some((max.saturating_sub(used.saturating_sub(files)), max))
}

#[cfg(windows)]
pub(crate) fn memory_limit() -> Option<(u64, u64)> {
    None
}

#[cfg(windows)]
use win::cpu_times;
#[cfg(windows)]
pub(crate) use win::memory;

#[cfg(windows)]
mod win {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn get(self) -> u64 {
            (self.high as u64) << 32 | self.low as u64
        }
    }

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }

    /// CPU time counters, busy and total, in 100 ns units summed over the cores (kernel time includes idle time).
    pub fn cpu_times() -> Option<(u64, u64)> {
        let (mut idle, mut kernel, mut user) = (FileTime::default(), FileTime::default(), FileTime::default());
        if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
            return None;
        }
        let total = kernel.get() + user.get();
        Some((total.saturating_sub(idle.get()), total))
    }

    /// Memory in use (total less available) and total, bytes.
    pub fn memory() -> Option<(u64, u64)> {
        let mut m: MemoryStatusEx = unsafe { std::mem::zeroed() };
        m.length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        Some((m.total_phys.saturating_sub(m.avail_phys), m.total_phys))
    }
}

/// Where NVML is: with the driver, on Linux as libnvidia-ml, on Windows as nvml.dll in System32 (older drivers kept it
/// in NVSMI under Program Files).
#[cfg(not(windows))]
const NVML_NAMES: &[&str] = &["libnvidia-ml.so.1", "libnvidia-ml.so"];
#[cfg(windows)]
const NVML_NAMES: &[&str] = &["nvml.dll", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"];

#[repr(C)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

type Device = *mut c_void;

/// The NVML calls used, bound once.
struct Nvml {
    _lib: libloading::Library,
    device: Device,
    utilization: unsafe extern "C" fn(Device, *mut Utilization) -> c_int,
    memory: unsafe extern "C" fn(Device, *mut Memory) -> c_int,
    temperature: unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> c_int,
}

// (the handle is NVML's, valid for the process; NVML is thread-safe)
unsafe impl Send for Nvml {}

/// CUDA device 0's PCI bus id ("0000:01:00.0").
fn cuda_bus_id() -> Option<String> {
    use cudarc::driver::{result, sys};
    result::init().ok()?;
    let dev = result::device::get(0).ok()?;
    let mut buf = [0 as c_char; 32];
    let r = unsafe { sys::cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as c_int, dev) };
    if r != sys::CUresult::CUDA_SUCCESS {
        return None;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
    Some(s.to_string_lossy().into_owned())
}

impl Nvml {
    fn open() -> Option<Nvml> {
        unsafe {
            let lib = NVML_NAMES.iter().find_map(|n| libloading::Library::new(*n).ok())?;
            let init: libloading::Symbol<unsafe extern "C" fn() -> c_int> = lib.get(b"nvmlInit_v2\0").ok()?;
            if init() != 0 {
                return None;
            }
            let by_bus: libloading::Symbol<unsafe extern "C" fn(*const c_char, *mut Device) -> c_int> =
                lib.get(b"nvmlDeviceGetHandleByPciBusId_v2\0").ok()?;
            let by_index: libloading::Symbol<unsafe extern "C" fn(c_uint, *mut Device) -> c_int> =
                lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let mut device: Device = std::ptr::null_mut();
            let found = match cuda_bus_id().and_then(|b| std::ffi::CString::new(b).ok()) {
                Some(bus) => by_bus(bus.as_ptr(), &mut device) == 0,
                None => false,
            };
            if !found && by_index(0, &mut device) != 0 {
                return None;
            }
            let utilization = *lib.get(b"nvmlDeviceGetUtilizationRates\0").ok()?;
            let memory = *lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let temperature = *lib.get(b"nvmlDeviceGetTemperature\0").ok()?;
            Some(Nvml {
                _lib: lib,
                device,
                utilization,
                memory,
                temperature,
            })
        }
    }

    /// Load (percent), memory used and total (bytes), temperature (°C).
    fn read(&self) -> (Option<f32>, Option<(u64, u64)>, Option<u32>) {
        unsafe {
            let mut u = Utilization { gpu: 0, memory: 0 };
            let load = ((self.utilization)(self.device, &mut u) == 0).then_some(u.gpu as f32);
            let mut m = Memory {
                total: 0,
                free: 0,
                used: 0,
            };
            let mem = ((self.memory)(self.device, &mut m) == 0).then_some((m.used, m.total));
            let mut t: c_uint = 0;
            // (sensor 0: the GPU's own)
            let temp = ((self.temperature)(self.device, 0, &mut t) == 0).then_some(t);
            (load, mem, temp)
        }
    }
}

/// Samples the machine's load; each `sample` covers the time since the one before.
pub struct Sampler {
    cpu_last: Option<(u64, u64)>,
    /// NVML, once tried (None inside: not available)
    nvml: Option<Option<Nvml>>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Sampler {
    pub fn new() -> Sampler {
        Sampler {
            cpu_last: cpu_times(),
            nvml: None,
        }
    }

    pub fn sample(&mut self) -> SystemStats {
        let now = cpu_times();
        let cpu = match (self.cpu_last, now) {
            (Some((b0, t0)), Some((b1, t1))) if t1 > t0 => (b1.saturating_sub(b0)) as f32 / (t1 - t0) as f32 * 100.0,
            _ => 0.0,
        };
        self.cpu_last = now;
        let (ram_used, ram_total) = memory().unwrap_or((0, 0));
        let nvml = self.nvml.get_or_insert_with(Nvml::open);
        let (gpu, vram, gpu_temp) = nvml.as_ref().map_or((None, None, None), |n| n.read());
        SystemStats {
            cpu,
            ram_used,
            ram_total,
            gpu,
            vram_used: vram.map(|v| v.0),
            vram_total: vram.map(|v| v.1),
            gpu_temp,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_machine() {
        let mut s = Sampler::new();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let st = s.sample();
        assert!((0.0..=100.0).contains(&st.cpu), "cpu {}", st.cpu);
        assert!(st.ram_total > 0 && st.ram_used <= st.ram_total);
        if let (Some(u), Some(t)) = (st.vram_used, st.vram_total) {
            assert!(u <= t);
        }
    }
}

#[cfg(all(test, not(windows)))]
mod limit_tests {
    #[test]
    fn a_memory_limit_counts_file_pages_as_free() {
        let stat = "anon 100\nfile 700\ninactive_file 200\nactive_file 50\nshmem 450\n";
        assert_eq!(super::limit_leaves("1000\n", "900\n", stat), Some((350, 1000)));
        assert_eq!(super::limit_leaves("max\n", "900\n", stat), None);
        assert_eq!(super::limit_leaves("800\n", "1200\n", ""), Some((0, 800)));
    }
}
