//! The weight store: a model's weights in GPU memory, or parked in pinned host memory and fetched to the GPU when they
//! are needed. Its design:
//!
//! - One worker thread takes jobs in the order they are queued: load (file to GPU), park (file to pinned host memory)
//!   and fetch (pinned host memory to a new GPU buffer).
//! - A load or park reads each 16 MB chunk with 16 threads at once (positioned reads) into one of two pinned staging
//!   buffers, widens it there when the weight is converted to F32, and copies it to the GPU asynchronously on the
//!   store's own stream, so reading the next chunk overlaps copying this one.
//! - A fetch waits until the fetched bytes not yet dropped leave room under the budget, then copies in 4 MB pieces.
//! - After a job's last copy the worker records the weight's event. An op that uses the weight waits only for that
//!   weight: on the host until the worker has queued the job's copies, then on the GPU (the compute stream waits for
//!   the event). So weights can be queued early and the GPU computes while they arrive.
//!
//! Dropping a fetched copy frees it in compute-stream order, after the ops already queued that read it.
//!
//! Parking is lazy: a parked weight has no host copy until a fetch wants one. A model that streams (`fetch`, for a pass)
//! gets its copy from its first fetch, read from the file then; a model kept on the GPU (`fetch_resident`, `hold`)
//! reads its file straight to the GPU and keeps none, and lets go of a copy it had. So host memory holds only what
//! streams: a Z-Image run on a large card held its 12 GB of files in host memory beside the GPU's copy, and now holds
//! none (and its first run reads each file once instead of twice).
//!
//! A weight parked when the system will not pin more memory but has room for it (Windows locks far less than it has
//! free) is kept in ordinary memory, copied to the GPU through the worker's pinned staging buffers. One parked when
//! the system cannot spare the memory at all (`take_host`) keeps no host copy: each fetch reads it from its file instead (through the page cache, so a machine with memory to spare for
//! that reads it from memory). Slower for a model that streams, the same for one that stays resident (fetched once),
//! and it lets a machine with less memory than its models run them at all.

use crate::fileio::ReadAt;
use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use cudarc::driver::sys;

use crate::device::Device;
use crate::error::{Error, Result, check};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Shape};

const CHUNK: usize = 16 << 20;
const FETCH_CHUNK: usize = 4 << 20;
const THREADS: usize = 16;

/// How a weight's file bytes become its GPU bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convert {
    /// Kept as stored (int8, bf16, fp16 or F32).
    None,
    /// bf16 widened to F32 (exactly: the bits shifted up 16).
    Bf16ToF32,
    /// fp16 widened to F32 (exactly).
    F16ToF32,
    /// fp16 rounded to bf16 (to nearest even), in place: the same size.
    F16ToBf16,
}

impl Convert {
    /// Whether the GPU copy is twice the file's bytes (16 bits widened to F32).
    fn widens(self) -> bool {
        matches!(self, Convert::Bf16ToF32 | Convert::F16ToF32)
    }
}

/// fp16 bits to bf16 bits, rounded to nearest even (a NaN stays a NaN).
pub(crate) fn f16_to_bf16(h: u16) -> u16 {
    let b = half::f16::from_bits(h).to_f32().to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Where a model keeps its weights between uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// On the GPU from load to free.
    Load,
    /// In pinned host memory; fetched to the GPU for each use and dropped after it.
    Park,
}

/// A weight's handle. Cloning it does not copy the weight. The weight (its GPU buffer, its pinned host copy) is freed
/// when its last handle is dropped, as when the model holding it leaves the executor's cache, or before by `free`.
#[derive(Clone)]
pub struct Weight {
    pub(crate) id: usize,
    /// The dtype of the GPU copy.
    pub dt: DType,
    pub shape: Shape,
    _owner: Arc<Owner>,
}

impl std::fmt::Debug for Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Weight")
            .field("id", &self.id)
            .field("dt", &self.dt)
            .field("shape", &self.shape)
            .finish()
    }
}

/// Frees a weight when the last of its handles goes (unless `free` did already, or the store has stopped).
struct Owner {
    sh: std::sync::Weak<Shared>,
    id: usize,
}

impl Drop for Owner {
    fn drop(&mut self) {
        let Some(sh) = self.sh.upgrade() else { return };
        {
            let st = sh.st.lock().unwrap();
            if st.stop || !st.tab.get(self.id).is_some_and(|e| e.live) {
                return;
            }
        }
        if let Err(e) = free_in(&sh, self.id) {
            crate::elog_error!("weight store: freeing weight {}: {e}", self.id);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Park,
    Fetch,
}

struct Job {
    kind: Kind,
    id: usize,
    path: PathBuf,
    offset: u64,
    bytes: u64,
    convert: Convert,
}

struct Ent {
    ptr: sys::CUdeviceptr,
    /// bytes on the GPU (and in host memory, for a parked weight)
    bytes: u64,
    parked: bool,
    host: HostPtr,
    /// the job that last put this weight's bytes in place (load, park or fetch)
    seq: u64,
    /// a parked weight with a fetch queued and no drop since
    fetched: bool,
    /// its last fetch has been given room under the budget (it is copying, or done)
    started: bool,
    /// its last fetch was abandoned before it started: the worker skips it
    cancel: bool,
    ready: sys::CUevent,
    live: bool,
    /// why the last job for this weight failed (cleared when its next fetch is queued: a fetch that failed for want
    /// of GPU memory, or over a read error, is tried again)
    failed: Option<Failed>,
    /// resident models holding it on the GPU (`hold`): while any does, `drop_gpu` leaves it (a weight models share: a
    /// LoRA'd model's unpatched layers are its base's)
    holds: u32,
    /// a parked weight with no host copy: where its fetches read it
    src: Option<Src>,
    /// its host copy is ordinary (pageable) memory, not pinned: `pageable_alloc`
    pageable: bool,
    /// its host copy is new and does not hold the weight yet: the next fetch to run reads it from `origin` first. (A
    /// fetch cancelled, or that found the GPU full, leaves this set, so the one after it fills the copy.)
    empty: bool,
    /// where a parked weight's bytes are in a model file (none for a tensor parked from the GPU): what a fetch reads
    /// when it has no host copy, and what lets `fetch_resident` let its host copy go
    origin: Option<Src>,
}

/// Why a weight's job failed: the reason, and whether it was the GPU's memory being full (told as
/// `Error::OutOfMemory`, which the executor makes room for and runs the node again).
struct Failed {
    oom: bool,
    why: String,
}

/// A weight's bytes in its file (a parked weight kept on disk instead of in pinned memory).
#[derive(Clone)]
struct Src {
    path: PathBuf,
    offset: u64,
    bytes: u64,
    convert: Convert,
    /// a file of the store's own (a spilled tensor, `park_tensor`): removed when the weight is freed
    own: bool,
}

/// Pinned host memory (or none). Raw pointers are not Send; the store hands each buffer to one thread at a time.
#[derive(Clone, Copy)]
struct HostPtr(*mut u8);
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl HostPtr {
    /// The pointer; a method, so a closure captures the whole Send wrapper rather than its raw field.
    fn get(self) -> *mut u8 {
        self.0
    }
}

// An entry's raw handles (its event, its pinned memory) are only used under the store's lock or by the one worker.
unsafe impl Send for Ent {}

struct State {
    tab: Vec<Ent>,
    jobs: VecDeque<Job>,
    queued: u64,
    done: u64,
    /// GPU bytes allowed for fetched copies, held by them now, and the most they held since `reset_peak`
    budget: u64,
    used: u64,
    peak: u64,
    /// the part of the budget kept for streamed layers (`set_window`)
    window: u64,
    /// the bytes the next model made resident may hold (`limit_next_hold`), and whether only for a step
    /// (`stay_next_hold`)
    hold_limit: Option<(u64, bool)>,
    /// some fetched copy has been dropped (its memory is reused only after the work queued before the drop)
    dropped: bool,
    stop: bool,
    /// why the store's worker ended early (it could not start, or panicked): what waiting on it answers
    dead: Option<String>,
    /// files whose weights are read from disk for want of host memory (said once each in the log)
    from_disk: std::collections::HashSet<PathBuf>,
    /// files whose weights are kept in ordinary memory, the system pinning no more (said once each in the log)
    unpinned: std::collections::HashSet<PathBuf>,
    /// host memory the store's weights hold (pinned or ordinary), and what it may hold: the memory free when it first
    /// parked a weight, less the system's reserve (`take_host`)
    host_used: u64,
    host_budget: Option<u64>,
}

struct Shared {
    st: Mutex<State>,
    cv: Condvar,
    dev: Arc<Device>,
    copy_stream: SendStream,
    pool: SendPool,
    drop_ev: SendEvent,
    /// the compute stream is being captured into a graph (`capturing`): no waits on weights' fetch events, which a
    /// capture cannot take (the weights it reads were all on the GPU, and waited for, before it began)
    capturing: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy)]
struct SendStream(sys::CUstream);
unsafe impl Send for SendStream {}
unsafe impl Sync for SendStream {}
#[derive(Clone, Copy)]
struct SendPool(sys::CUmemoryPool);
unsafe impl Send for SendPool {}
unsafe impl Sync for SendPool {}
#[derive(Clone, Copy)]
struct SendEvent(sys::CUevent);
unsafe impl Send for SendEvent {}
unsafe impl Sync for SendEvent {}

pub struct WeightStore {
    sh: Arc<Shared>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl WeightStore {
    pub fn new(dev: &Arc<Device>) -> Result<WeightStore> {
        dev.ctx.bind_to_thread()?;
        let mut copy_stream = std::ptr::null_mut();
        let mut pool = std::ptr::null_mut();
        let mut drop_ev = std::ptr::null_mut();
        unsafe {
            check(
                sys::cuStreamCreate(&mut copy_stream, sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32),
                "cuStreamCreate",
            )?;
            check(
                sys::cuDeviceGetDefaultMemPool(&mut pool, dev.ctx.cu_device()),
                "cuDeviceGetDefaultMemPool",
            )?;
            check(sys::cuEventCreate(&mut drop_ev, EVENT_FLAGS), "cuEventCreate")?;
        }
        let sh = Arc::new(Shared {
            st: Mutex::new(State {
                tab: Vec::new(),
                jobs: VecDeque::new(),
                queued: 0,
                done: 0,
                budget: 4 << 30,
                used: 0,
                peak: 0,
                window: 0,
                hold_limit: None,
                dropped: false,
                stop: false,
                dead: None,
                from_disk: Default::default(),
                unpinned: Default::default(),
                host_used: 0,
                host_budget: None,
            }),
            cv: Condvar::new(),
            dev: dev.clone(),
            copy_stream: SendStream(copy_stream),
            pool: SendPool(pool),
            drop_ev: SendEvent(drop_ev),
            capturing: Default::default(),
        });
        let sh2 = sh.clone();
        let worker = std::thread::Builder::new()
            .name("weight-store".into())
            .spawn(move || worker(sh2))
            .map_err(Error::Io)?;
        Ok(WeightStore {
            sh,
            worker: Some(worker),
        })
    }

    /// Queues a checkpoint tensor's copy to a new GPU buffer and answers its handle at once.
    pub fn load(&self, ck: &Checkpoint, name: &str, convert: Convert) -> Result<Weight> {
        let info = ck.get(name)?;
        let dt = gpu_dtype(&info.dtype, convert, name)?;
        self.add_job(
            Kind::Load,
            &ck.path,
            info.offset,
            info.bytes,
            dt,
            info.shape.clone().into(),
            convert,
        )
    }

    /// Queues a checkpoint tensor's copy to pinned host memory and answers its handle at once; `fetch` puts a GPU
    /// copy in place when it is needed.
    pub fn park(&self, ck: &Checkpoint, name: &str, convert: Convert) -> Result<Weight> {
        let info = ck.get(name)?;
        let dt = gpu_dtype(&info.dtype, convert, name)?;
        self.add_job(
            Kind::Park,
            &ck.path,
            info.offset,
            info.bytes,
            dt,
            info.shape.clone().into(),
            convert,
        )
    }

    /// `load` or `park`, by residency.
    pub fn add(&self, res: Residency, ck: &Checkpoint, name: &str, convert: Convert) -> Result<Weight> {
        match res {
            Residency::Load => self.load(ck, name, convert),
            Residency::Park => self.park(ck, name, convert),
        }
    }

    /// Like `load`, for bytes anywhere in any file.
    pub fn load_range(
        &self,
        path: &Path,
        offset: u64,
        bytes: u64,
        dt: DType,
        shape: Shape,
        convert: Convert,
    ) -> Result<Weight> {
        self.add_job(Kind::Load, path, offset, bytes, dt, shape, convert)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_job(
        &self,
        kind: Kind,
        path: &Path,
        offset: u64,
        bytes: u64,
        dt: DType,
        shape: Shape,
        convert: Convert,
    ) -> Result<Weight> {
        let widen = convert.widens();
        if widen && !bytes.is_multiple_of(2) {
            return Err(Error::Checkpoint(format!("odd byte count {bytes} for a 16-bit weight")));
        }
        let gbytes = if widen { bytes * 2 } else { bytes };
        if gbytes != (shape.numel() * dt.size()) as u64 {
            return Err(Error::Shape(format!(
                "{gbytes} bytes do not fill a {dt:?} weight of shape {shape:?}"
            )));
        }
        self.sh.dev.ctx.bind_to_thread()?;
        let mut ready = std::ptr::null_mut();
        check(unsafe { sys::cuEventCreate(&mut ready, EVENT_FLAGS) }, "cuEventCreate")?;
        let mut ptr = 0;
        let host = HostPtr(std::ptr::null_mut());
        let mut src = None;
        let pageable = false;
        if kind == Kind::Load {
            check(
                crate::device::alloc_retry(&self.sh.dev.ctx, || unsafe {
                    sys::cuMemAlloc_v2(&mut ptr, gbytes.max(1) as usize)
                }),
                "Wt.load: cuMemAlloc",
            )
            .map_err(|e| match e {
                Error::OutOfMemory(m) => Error::OutOfMemory(format!("{m}: cannot allocate {gbytes} bytes on the GPU")),
                e => Error::Cuda(format!("{e}: cannot allocate {gbytes} bytes on the GPU")),
            })?;
        } else {
            // (parked lazily: no host copy until a fetch wants one; a model that stays on the GPU never has one)
            src = Some(Src {
                path: path.to_path_buf(),
                offset,
                bytes,
                convert,
                own: false,
            });
        }
        let mut st = self.sh.st.lock().unwrap();
        let id = st.tab.len();
        st.tab.push(Ent {
            ptr,
            bytes: gbytes,
            parked: kind == Kind::Park,
            host,
            seq: 0,
            fetched: false,
            started: false,
            cancel: false,
            ready,
            live: true,
            failed: None,
            holds: 0,
            src: None,
            pageable,
            empty: false,
            origin: src.clone(),
        });
        // (a weight kept on disk has nothing to read until it is fetched)
        st.tab[id].seq = if src.is_some() {
            NO_JOB
        } else {
            push(
                &mut st,
                Job {
                    kind,
                    id,
                    path: path.to_path_buf(),
                    offset,
                    bytes,
                    convert,
                },
            )
        };
        st.tab[id].src = src;
        self.sh.cv.notify_all();
        Ok(Weight {
            id,
            dt,
            shape,
            _owner: Arc::new(Owner {
                sh: Arc::downgrade(&self.sh),
                id,
            }),
        })
    }

    /// Host memory for a copy of `gbytes` of `path`'s weights: pinned, or ordinary when the system pins no more but has
    /// room (said once a file in the log), or none when it has no room beside what it keeps (`take_host`; said once a
    /// file: the weight is then read from its file at each fetch). The bool: ordinary memory.
    fn host_copy(&self, gbytes: u64, path: &Path) -> Option<(HostPtr, bool)> {
        let file = path
            .file_name()
            .map_or_else(|| path.display().to_string(), |f| f.to_string_lossy().into_owned());
        let mut p = std::ptr::null_mut();
        // (None: no room beside what the system keeps; Some: the pinning failed)
        let pinned = self.take_host(gbytes).then_some(()).ok_or(None).and_then(|()| {
            if no_pin() {
                return Err(Some(Error::Cuda("PIXELAGO_NO_PIN".into())));
            }
            self.sh.dev.ctx.bind_to_thread().map_err(|e| Some(Error::from(e)))?;
            check(
                unsafe { sys::cuMemHostAlloc(&mut p, gbytes.max(1) as usize, 0) },
                "Wt.park: cuMemHostAlloc",
            )
            .map_err(Some)
        });
        match pinned {
            Ok(()) => Some((HostPtr(p as *mut u8), false)),
            Err(why) => {
                // the system pins no more but has room: ordinary memory (none when it has no room at all)
                let unpinned = if why.is_some() { pageable_alloc(gbytes) } else { None };
                let mut st = self.sh.st.lock().unwrap();
                // (room taken for it and not used: given back)
                if why.is_some() && unpinned.is_none() {
                    st.host_used -= gbytes;
                }
                if let Some(h) = unpinned {
                    if st.unpinned.insert(path.to_path_buf()) {
                        crate::elog!(
                            "weight store: the system would not lock more memory (RAM) for {file}, so the rest of it is kept in ordinary memory: a little slower, and the run goes on"
                        );
                    }
                    Some((h, true))
                } else {
                    if st.from_disk.insert(path.to_path_buf()) {
                        crate::elog!(
                            "weight store: there is not enough free memory (RAM) to keep all of {file}, so the rest of it is read from disk when it is needed: slower, and the run goes on"
                        );
                    }
                    None
                }
            }
        }
    }

    /// Queues a copy of a parked weight to a new GPU buffer and returns at once. Fetches run in the order they are
    /// queued, each once the fetched bytes not yet dropped leave room for it under the budget (a weight larger than
    /// the budget is fetched when nothing else is held). Drop in the order you fetch: a fetch that needs room only a
    /// later drop would free waits for ever.
    ///
    /// A weight fetched this way is one a model streams (fetched for a pass and dropped after it), so one with no host
    /// copy gets one, read from its file by this fetch: the next fetches copy from host memory. (A model that stays on
    /// the GPU fetches with `fetch_resident`, and keeps none.)
    pub fn fetch(&self, w: &Weight) -> Result<()> {
        self.fetch_as(w, true)
    }

    /// `fetch`; `keep`: make a host copy if the weight has none (and its file is where it came from).
    fn fetch_as(&self, w: &Weight, keep: bool) -> Result<()> {
        let want = {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "fetch")?;
            if !e.parked {
                return Err(Error::Checkpoint(format!("fetch: weight {} is not parked", w.id)));
            }
            if e.fetched {
                return Err(Error::Checkpoint(format!("fetch: weight {} is already fetched", w.id)));
            }
            match &e.src {
                Some(s) if keep && !s.own && e.host.0.is_null() => Some((e.bytes, s.path.clone())),
                _ => None,
            }
        };
        let made = want.and_then(|(gbytes, path)| self.host_copy(gbytes, &path));
        let mut st = self.sh.st.lock().unwrap();
        let e = live(&mut st, w.id, "fetch")?;
        e.fetched = true;
        e.started = false;
        // (a fetch that failed before is over: this one's outcome is the weight's)
        e.failed = None;
        if let Some((h, pageable)) = made {
            e.host = h;
            e.pageable = pageable;
            e.empty = true;
            e.src = None;
        }
        // (from its file when it has no host copy; an empty one is filled by the worker: `Ent::empty`)
        let job = match e.src.clone() {
            Some(src) => Job {
                kind: Kind::Fetch,
                id: w.id,
                path: src.path,
                offset: src.offset,
                bytes: src.bytes,
                convert: src.convert,
            },
            None => Job {
                kind: Kind::Fetch,
                id: w.id,
                path: PathBuf::new(),
                offset: 0,
                bytes: 0,
                convert: Convert::None,
            },
        };
        let seq = push(&mut st, job);
        st.tab[w.id].seq = seq;
        self.sh.cv.notify_all();
        Ok(())
    }

    /// `fetch` unless the weight is already fetched (or not parked): for weights several models share.
    pub fn ensure_fetched(&self, w: &Weight) -> Result<()> {
        self.ensure_fetched_as(w, true)
    }

    /// `ensure_fetched` for a weight read once (a LoRA merge's base weight): no host copy is made for it.
    pub fn ensure_fetched_once(&self, w: &Weight) -> Result<()> {
        self.ensure_fetched_as(w, false)
    }

    fn ensure_fetched_as(&self, w: &Weight, keep: bool) -> Result<()> {
        {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "ensure_fetched")?;
            if !e.parked || e.fetched {
                return Ok(());
            }
        }
        self.fetch_as(w, keep)
    }

    /// `ensure_fetched` for a model that stays on the GPU (made resident): no host copy is made, and one the weight
    /// has (from passes it streamed in before) is let go, its file being where a later fetch reads it. So a model kept
    /// on the GPU holds no second copy in host memory. A tensor parked from the GPU (no file) keeps its copy.
    pub fn fetch_resident(&self, w: &Weight) -> Result<()> {
        self.ensure_fetched_as(w, false)?;
        let has = {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "fetch_resident")?;
            !e.host.0.is_null() && e.origin.is_some()
        };
        if !has {
            return Ok(());
        }
        // (its copy to the GPU, from that host copy, done first)
        self.wait_queued(w.id)?;
        self.sh.dev.ctx.bind_to_thread()?;
        let ready = self.sh.st.lock().unwrap().tab[w.id].ready;
        check(unsafe { sys::cuEventSynchronize(ready) }, "cuEventSynchronize")?;
        let mut st = self.sh.st.lock().unwrap();
        let e = live(&mut st, w.id, "fetch_resident")?;
        host_free(e.host, e.bytes, e.pageable);
        let b = e.bytes;
        e.host = HostPtr(std::ptr::null_mut());
        e.pageable = false;
        e.empty = false;
        e.src = e.origin.clone();
        st.host_used -= b;
        Ok(())
    }

    /// Keeps a parked weight on the GPU for a resident model: fetched if it is not, and left there by `drop_gpu` until
    /// every model holding it has let it go (`unhold`). Several models may hold one weight.
    pub fn hold(&self, w: &Weight) -> Result<()> {
        self.fetch_resident(w)?;
        self.held_once_more(w)
    }

    /// `hold` for one step: a copy it has in host memory stays there, and one is made (where there is room) when `copy`.
    fn hold_for_a_step(&self, w: &Weight, copy: bool) -> Result<()> {
        self.ensure_fetched_as(w, copy)?;
        self.held_once_more(w)
    }

    fn held_once_more(&self, w: &Weight) -> Result<()> {
        let mut st = self.sh.st.lock().unwrap();
        live(&mut st, w.id, "hold")?.holds += 1;
        Ok(())
    }

    /// Whether a resident model holds the weight on the GPU (`hold`), or it was loaded there for good.
    pub fn is_held(&self, w: &Weight) -> bool {
        let mut st = self.sh.st.lock().unwrap();
        live(&mut st, w.id, "is_held").is_ok_and(|e| !e.parked || e.holds > 0)
    }

    /// Lets go of a weight `hold` kept: dropped from the GPU when nothing else holds it.
    pub fn unhold(&self, w: &Weight) -> Result<()> {
        unhold_in(&self.sh, w.id)
    }

    /// Releases a fetched GPU copy after the work already queued on the compute stream (the ops that read it). A weight
    /// a resident model holds stays (a streamed pass of another model that shares it is done with it, not that model).
    pub fn drop_gpu(&self, w: &Weight) -> Result<()> {
        drop_gpu_in(&self.sh, w.id)
    }

    /// Gives up a fetched copy that will not be used (a streamed pass that ended part-way): a fetch still waiting for
    /// room is cancelled, one copying or copied is dropped as `drop_gpu` drops it, and a weight not fetched is left as
    /// it is. Abandoning a pass's weights in the order they were fetched never waits for ever: each drop makes room for
    /// the fetches after it.
    pub fn abandon(&self, w: &Weight) -> Result<()> {
        {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "abandon")?;
            // (a weight a resident model holds is that model's, whatever the pass)
            if !e.parked || !e.fetched || e.holds > 0 {
                return Ok(());
            }
            if !e.started {
                e.cancel = true;
                e.fetched = false;
                self.sh.cv.notify_all();
                return Ok(());
            }
        }
        self.drop_gpu(w)
    }

    /// The GPU bytes fetched copies may hold at once.
    pub fn budget(&self) -> u64 {
        self.sh.st.lock().unwrap().budget
    }

    /// The GPU bytes fetched copies may hold at once (4 GiB by default).
    pub fn set_budget(&self, bytes: u64) {
        self.sh.st.lock().unwrap().budget = bytes;
        self.sh.cv.notify_all();
    }

    /// Takes room in host memory for `bytes` more of the store's weights (pinned or ordinary), or answers false: it
    /// never takes the system below its reserve (5 % of the memory, at least 2 GB; PIXELAGO_RAM_RESERVE_MB), and on
    /// Windows, which pages other programs out to keep memory free and so never reports it gone, the store holds at
    /// most what was free when it first parked a weight, less that reserve. (On Linux the free figure is reliable, and
    /// that budget would keep less than the machine can hold: Klein 9B's warm run on a 16 GB machine went from 23 to
    /// 29 s with it.) Freeing a weight gives its room back.
    fn take_host(&self, bytes: u64) -> bool {
        let mut st = self.sh.st.lock().unwrap();
        let Some((avail, total)) = host_memory() else {
            return true;
        };
        let reserve = reserve(total);
        let used = st.host_used;
        let budget = *st
            .host_budget
            .get_or_insert_with(|| (avail + used).saturating_sub(reserve));
        if (cfg!(windows) && used + bytes > budget) || avail.saturating_sub(bytes) < reserve {
            return false;
        }
        st.host_used += bytes;
        true
    }

    /// Bytes of host memory the store may hold in all: what it holds now and what the system has free past its
    /// reserve (`take_host`'s rule; on Windows, its budget once set).
    pub fn host_room(&self) -> u64 {
        let st = self.sh.st.lock().unwrap();
        let Some((avail, total)) = host_memory() else {
            return u64::MAX;
        };
        let room = (avail + st.host_used).saturating_sub(reserve(total));
        match st.host_budget {
            Some(b) if cfg!(windows) => room.min(b),
            _ => room,
        }
    }

    /// Bytes of host memory the store may still take (`host_room` less what it holds): room for the copies of the
    /// models evicted next.
    pub fn host_free(&self) -> u64 {
        let used = self.sh.st.lock().unwrap().host_used;
        self.host_room().saturating_sub(used)
    }

    /// Makes `bytes` of room in host memory (`host_free`), as far as it goes, by letting go of host copies of weights
    /// whose files hold them and that no pass has fetched: the next fetch of each reads its file.
    pub fn make_host_room(&self, bytes: u64) -> Result<()> {
        if self.host_free() >= bytes {
            return Ok(());
        }
        // (no copy from them under way)
        self.ready()?;
        let copies: Vec<usize> = {
            let st = self.sh.st.lock().unwrap();
            let lasts = |e: &Ent| e.live && e.parked && !e.fetched && !e.host.0.is_null();
            (0..st.tab.len())
                .filter(|&i| lasts(&st.tab[i]) && st.tab[i].origin.as_ref().is_some_and(|o| !o.own))
                .collect()
        };
        for i in copies {
            if self.host_free() >= bytes {
                break;
            }
            let mut st = self.sh.st.lock().unwrap();
            let e = &mut st.tab[i];
            if e.fetched || e.host.0.is_null() {
                continue;
            }
            host_free(e.host, e.bytes, e.pageable);
            let b = e.bytes;
            e.host = HostPtr(std::ptr::null_mut());
            e.pageable = false;
            e.empty = false;
            e.src = e.origin.clone();
            st.host_used -= b;
        }
        Ok(())
    }

    /// Holds the next model made resident (`Residence::make_resident`) in part: the first of its weights (in the
    /// order its passes use them) that fit in `bytes`, the rest still streamed. None: whole.
    pub fn limit_next_hold(&self, bytes: Option<u64>) {
        self.sh.st.lock().unwrap().hold_limit = bytes.map(|b| (b, false));
    }

    /// `limit_next_hold` for a model that streams and is held for one step: what it holds keeps its copies in host
    /// memory, for the next step that streams it, and the weights with no copy there are held before the others: those
    /// would be read from their file at every pass.
    pub fn stay_next_hold(&self, bytes: u64) {
        self.sh.st.lock().unwrap().hold_limit = Some((bytes, true));
    }

    /// The weights of `ws` with no copy in host memory first, each part in the order it had, and those weights' bytes.
    fn not_copied_first(&self, ws: Vec<Weight>) -> (Vec<Weight>, u64) {
        let st = self.sh.st.lock().unwrap();
        let copied = |w: &Weight| st.tab.get(w.id).is_some_and(|e| !e.host.0.is_null());
        let (has, mut first): (Vec<Weight>, Vec<Weight>) = ws.into_iter().partition(copied);
        let bytes = first.iter().filter_map(|w| st.tab.get(w.id)).map(|e| e.bytes).sum();
        first.extend(has);
        (first, bytes)
    }

    fn take_hold_limit(&self) -> Option<(u64, bool)> {
        self.sh.st.lock().unwrap().hold_limit.take()
    }

    /// Before a resident model lets go of a weight for the last time (`Residence::evict`): a weight it fetched with no
    /// host copy (`fetch_resident`, its bytes read from a file) gets one again, copied from the GPU, when the host has
    /// room for it. Its next fetch then copies from host memory instead of reading the file: a model evicted to make
    /// room comes back in a fraction of a second, not after a read of its file.
    pub fn copy_back(&self, w: &Weight) -> Result<()> {
        let (ready, path) = {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "copy_back")?;
            let last = e.holds == 1 && e.parked && e.fetched && e.host.0.is_null();
            match (&e.origin, last) {
                (Some(o), true) if !o.own => (e.ready, o.path.clone()),
                _ => return Ok(()),
            }
        };
        // (its fetch done first: the GPU copy is whole)
        self.wait_queued(w.id)?;
        self.sh.dev.ctx.bind_to_thread()?;
        check(unsafe { sys::cuEventSynchronize(ready) }, "cuEventSynchronize")?;
        let (ptr, bytes) = {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "copy_back")?;
            // (its fetch, done by now, failed: nothing on the GPU to copy)
            if e.failed.is_some() {
                return Ok(());
            }
            (e.ptr, e.bytes)
        };
        let Some((host, pageable)) = self.host_copy(bytes, &path) else {
            return Ok(());
        };
        if let Err(e) = check(
            unsafe { sys::cuMemcpyDtoH_v2(host.0 as *mut _, ptr, bytes as usize) },
            "copy_back: cuMemcpyDtoH",
        ) {
            host_free(host, bytes, pageable);
            self.sh.st.lock().unwrap().host_used -= bytes;
            return Err(e);
        }
        let mut st = self.sh.st.lock().unwrap();
        let e = live(&mut st, w.id, "copy_back")?;
        e.host = host;
        e.pageable = pageable;
        e.src = None;
        Ok(())
    }

    /// The part of the budget streamed layers pass through (what `spare` leaves them).
    pub fn set_window(&self, bytes: u64) {
        self.sh.st.lock().unwrap().window = bytes;
    }

    /// The part of the budget kept for streamed layers.
    pub fn window(&self) -> u64 {
        self.sh.st.lock().unwrap().window
    }

    /// GPU bytes of the budget no fetched copy holds, past the streaming window: what may still go on the GPU without
    /// crowding out the models the plan makes resident or the layers that stream.
    pub fn spare(&self) -> u64 {
        let st = self.sh.st.lock().unwrap();
        // (fetches still queued count: they will take their room)
        let fetched: u64 = st
            .tab
            .iter()
            .filter(|e| e.live && e.parked && e.fetched)
            .map(|e| e.bytes)
            .sum();
        st.budget.saturating_sub(fetched).saturating_sub(st.window)
    }

    /// Waits until every job queued so far is done and its copies have reached the GPU.
    pub fn ready(&self) -> Result<()> {
        let mut st = self.sh.st.lock().unwrap();
        let k = st.queued;
        while st.done < k {
            if let Some(why) = &st.dead {
                return Err(Error::Checkpoint(format!("the weight store has stopped: {why}")));
            }
            st = self.sh.cv.wait(st).unwrap();
        }
        drop(st);
        self.sh.dev.ctx.bind_to_thread()?;
        check(
            unsafe { sys::cuStreamSynchronize(self.sh.copy_stream.0) },
            "cuStreamSynchronize",
        )
    }

    /// The most GPU memory fetched copies held at once (resident models' and streamed layers in flight) since the last
    /// `reset_peak`: what a node's peak use of the GPU took for weights, the rest being its own.
    pub fn peak_fetched(&self) -> u64 {
        let st = self.sh.st.lock().unwrap();
        st.peak.max(st.used)
    }

    /// Starts `peak_fetched` again from what fetched copies hold now.
    pub fn reset_peak(&self) {
        let mut st = self.sh.st.lock().unwrap();
        st.peak = st.used;
    }

    /// Bytes of parked weights on the GPU now (fetched: a resident model's, or a streamed pass's not yet dropped), the
    /// part of `held`'s GPU memory the models' budget accounts for.
    pub fn parked_on_gpu(&self) -> u64 {
        let st = self.sh.st.lock().unwrap();
        st.tab
            .iter()
            .filter(|e| e.live && e.parked && e.fetched)
            .map(|e| e.bytes)
            .sum()
    }

    /// Bytes the store holds now: (pinned host memory, GPU memory), its weights' and fetched copies' (not the
    /// worker's staging buffers).
    pub fn held(&self) -> (u64, u64) {
        let st = self.sh.st.lock().unwrap();
        st.tab.iter().filter(|e| e.live).fold((0, 0), |(h, g), e| {
            let h = if e.parked && e.src.is_none() { h + e.bytes } else { h };
            let g = if !e.parked || e.fetched { g + e.bytes } else { g };
            (h, g)
        })
    }

    /// Releases a weight; its handle must not be used again.
    pub fn free(&self, w: Weight) -> Result<()> {
        free_in(&self.sh, w.id)
    }

    /// Parks a copy of `t` (on the GPU) in pinned host memory: a weight fetched and dropped like a file's parked ones,
    /// freed when its handle is dropped. For weights computed on the GPU (LoRA-merged copies) that a streamed model
    /// passes through the GPU a block at a time. With no room to pin it, it is written to a file of its own in
    /// `device::spill_dir` instead and read from there (removed when it is freed).
    pub fn park_tensor(&self, t: &crate::Tensor) -> Result<OwnedWeight> {
        let dev = &self.sh.dev;
        dev.ctx.bind_to_thread()?;
        let bytes = t.bytes();
        let mut p = std::ptr::null_mut();
        let room = self.take_host(bytes as u64);
        let pinned = room
            && !no_pin()
            && check(
                unsafe { sys::cuMemHostAlloc(&mut p, bytes.max(1), 0) },
                "park_tensor: cuMemHostAlloc",
            )
            .is_ok();
        // (pinned memory; else ordinary memory if there is room, as Windows pins less than it has free; else a file)
        let mut pageable = false;
        let host = if pinned {
            HostPtr(p as *mut u8)
        } else {
            match room.then(|| pageable_alloc(bytes as u64)).flatten() {
                Some(h) => {
                    pageable = true;
                    p = h.0 as *mut _;
                    h
                }
                None => {
                    if room {
                        self.sh.st.lock().unwrap().host_used -= bytes as u64;
                    }
                    return self.spill(t);
                }
            }
        };
        let copied = unsafe { sys::cuMemcpyDtoHAsync_v2(p, t.ptr(), bytes, dev.cu_stream()) }
            .result()
            .map_err(|e| Error::driver(e.0, format!("park_tensor: {e:?}")));
        let copied = copied.and_then(|_| Ok(dev.stream.synchronize()?));
        let mut ready = std::ptr::null_mut();
        let created =
            copied.and_then(|_| check(unsafe { sys::cuEventCreate(&mut ready, EVENT_FLAGS) }, "cuEventCreate"));
        if let Err(e) = created {
            host_free(host, bytes as u64, pageable);
            self.sh.st.lock().unwrap().host_used -= bytes as u64;
            return Err(e);
        }
        let mut st = self.sh.st.lock().unwrap();
        let id = st.tab.len();
        st.tab.push(Ent {
            ptr: 0,
            bytes: bytes as u64,
            parked: true,
            host,
            // no job put these bytes in place: the copy above is done
            seq: NO_JOB,
            fetched: false,
            started: false,
            cancel: false,
            ready,
            live: true,
            failed: None,
            holds: 0,
            src: None,
            pageable,
            empty: false,
            origin: None,
        });
        Ok(OwnedWeight {
            w: Weight {
                id,
                dt: t.dt,
                shape: t.shape.clone(),
                _owner: Arc::new(Owner {
                    sh: Arc::downgrade(&self.sh),
                    id,
                }),
            },
        })
    }
}

/// A streamed pass's weights (from `pass`): whatever of them is still fetched when the pass ends, as when it failed
/// part-way, is abandoned in order, so the next pass starts with nothing left over. A pass that dropped all it fetched
/// leaves nothing to do.
pub struct Pass<'a> {
    store: &'a WeightStore,
    ws: Vec<Weight>,
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        for w in &self.ws {
            if let Err(e) = self.store.abandon(w) {
                crate::elog_error!("weight store: abandoning weight {}: {e}", w.id);
            }
        }
    }
}

impl WeightStore {
    /// Watches a streamed pass's weights, given in the order they were fetched (see `Pass`).
    pub fn pass(&self, ws: Vec<Weight>) -> Pass<'_> {
        Pass { store: self, ws }
    }
}

/// A parked copy of a GPU tensor (from `park_tensor`), freed with its last handle as every weight is.
pub struct OwnedWeight {
    pub w: Weight,
}

/// Host memory the system keeps out of the weight store's reach: pinned memory cannot be swapped or reclaimed, so
/// taking the last of it leaves the kernel nothing but to kill processes (the engine, or whatever runs beside it).
/// 5 % of it, at least 2 GB; PIXELAGO_RAM_RESERVE_MB sets it (to keep more for other programs).
fn reserve(total: u64) -> u64 {
    match std::env::var("PIXELAGO_RAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        Some(mb) => mb << 20,
        None => (2u64 << 30).max(total / 20),
    }
}

/// The system's memory: (available, total), in bytes (Linux's /proc/meminfo, Windows' GlobalMemoryStatusEx: the
/// figures the engine reports as its machine's load), or what a limit on this process leaves of it.
fn host_memory() -> Option<(u64, u64)> {
    let (used, total) = crate::system::memory()?;
    let free = total.saturating_sub(used);
    Some(match crate::system::memory_limit() {
        Some((left, limit)) => (free.min(left), total.min(limit)),
        None => (free, total),
    })
}

fn unhold_in(sh: &Shared, id: usize) -> Result<()> {
    let last = {
        let mut st = sh.st.lock().unwrap();
        let e = live(&mut st, id, "unhold")?;
        e.holds = e.holds.saturating_sub(1);
        e.holds == 0 && e.parked && e.fetched
    };
    if last { drop_gpu_in(sh, id) } else { Ok(()) }
}

fn drop_gpu_in(sh: &Shared, id: usize) -> Result<()> {
    {
        let mut st = sh.st.lock().unwrap();
        if live(&mut st, id, "drop")?.holds > 0 {
            return Ok(());
        }
    }
    wait_queued_in(sh, id)?;
    let dev = &sh.dev;
    dev.ctx.bind_to_thread()?;
    let mut st = sh.st.lock().unwrap();
    let e = live(&mut st, id, "drop")?;
    if !e.fetched {
        return Err(Error::Checkpoint(format!("drop: weight {id} is not fetched")));
    }
    unsafe {
        // (no buffer: its fetch failed before it had one, and only its room under the budget is given back)
        if e.ptr != 0 {
            check(sys::cuMemFreeAsync(e.ptr, dev.cu_stream()), "cuMemFreeAsync")?;
        }
        check(sys::cuEventRecord(sh.drop_ev.0, dev.cu_stream()), "cuEventRecord")?;
    }
    e.ptr = 0;
    e.fetched = false;
    let b = e.bytes;
    st.used -= b;
    st.dropped = true;
    sh.cv.notify_all();
    Ok(())
}

/// A model's residency, which every model keeps the same way: loaded on the GPU (`Residency::Load`: there for good),
/// or parked, and then either streamed (each pass fetches its weights and drops each after use) or made resident (its
/// weights held on the GPU until `evict`).
///
/// Residency is by holds (`WeightStore::hold`), so models sharing weights (a LoRA'd or Attention copy and the model it
/// came from) never take each other's weights off the GPU: a weight stays while any resident model holds it, and a
/// streamed pass's drop leaves a held weight where it is. A model dropped while resident lets go of its holds.
///
/// A clone is a new model's residency over the same weights: parked as this one is, and not resident.
pub struct Residence {
    parked: bool,
    /// the weights it holds while resident (None: not resident)
    held: std::sync::Mutex<Option<Held>>,
}

/// A resident model's weights on the GPU: all of them, or the first of them (held in part: the rest stream).
struct Held {
    ws: Vec<Weight>,
    whole: bool,
    /// the room in host memory their copies leave when they are let go (`SPARED_HOST` for a model it cannot hold)
    spared: u64,
}

/// What a model that host memory cannot hold leaves of it when the weights that stayed for a step get their copies.
/// Filled to the reserve, Windows compressed some of the copies, and the next images took twice as long; the weights
/// that go without are those that stay next time.
const SPARED_HOST: u64 = 768 << 20;

impl Residence {
    pub fn new(res: Residency) -> Residence {
        Residence {
            parked: res == Residency::Park,
            held: std::sync::Mutex::new(None),
        }
    }

    /// Whether the model's weights are parked (not loaded on the GPU for good).
    pub fn parked(&self) -> bool {
        self.parked
    }

    /// Whether its weights pass through the GPU a pass at a time: parked and not resident, or resident in part (its
    /// passes then fetch only the weights not held).
    pub fn streams(&self) -> bool {
        self.parked && self.held.lock().unwrap().as_ref().is_none_or(|h| !h.whole)
    }

    /// Holds `ws` (the model's parked weights, in the order its passes use them) on the GPU until `evict`: all of them,
    /// or, when the store limits this hold (`WeightStore::limit_next_hold`), the first that fit the limit. Answers
    /// whether it was not resident before (a no-op if it was, or if it is not parked).
    pub fn make_resident(&self, store: &WeightStore, ws: impl IntoIterator<Item = Weight>) -> Result<bool> {
        let limit = store.take_hold_limit();
        let mut held = self.held.lock().unwrap();
        if !self.parked || held.is_some() {
            return Ok(false);
        }
        let mut got = Vec::new();
        let (mut total, mut whole) = (0u64, true);
        let stays = limit.is_some_and(|(_, stays)| stays);
        let mut ws: Vec<Weight> = ws.into_iter().collect();
        let mut copy = false;
        if stays {
            let (first, bytes) = store.not_copied_first(ws);
            // (with no room in host memory for all of the model, the room is for what streams)
            copy = bytes <= store.host_free();
            ws = first;
        }
        for w in ws {
            let b = (w.shape.numel() * w.dt.size()) as u64;
            if limit.is_some_and(|(l, _)| total + b > l) {
                whole = false;
                break;
            }
            let hold = if stays {
                store.hold_for_a_step(&w, copy)
            } else {
                store.hold(&w)
            };
            if let Err(e) = hold {
                for g in &got {
                    let _ = store.unhold(g);
                }
                return Err(e);
            }
            total += b;
            got.push(w);
        }
        let spared = if stays && !copy { SPARED_HOST } else { 0 };
        *held = Some(Held { ws: got, whole, spared });
        Ok(true)
    }

    /// Lets go of the weights `make_resident` held (each leaves the GPU unless another model holds it); answers whether
    /// it was resident.
    pub fn evict(&self, store: &WeightStore) -> Result<bool> {
        let Some(Held { ws, spared, .. }) = self.held.lock().unwrap().take() else {
            return Ok(false);
        };
        let mut first = Ok(());
        for w in &ws {
            // (a copy in host memory first, when there is room: fetched again from there, not from its file)
            if (spared == 0 || store.host_free() >= spared)
                && let Err(e) = store.copy_back(w)
            {
                crate::elog!("weight store: keeping a copy of weight {} in host memory: {e}", w.id);
            }
            if let Err(e) = store.unhold(w)
                && first.is_ok()
            {
                first = Err(e);
            }
        }
        first.map(|_| true)
    }

    /// Starts a pass over `ws` (in the order the pass uses them): when streamed, queues their fetches (those not on
    /// the GPU) and answers the `Pass` to keep until it ends; the pass then drops each weight after its use
    /// (`WeightStore::drop_gpu`). None when not streamed: the weights are on the GPU.
    pub fn stream<'s>(&self, store: &'s WeightStore, ws: Vec<Weight>) -> Result<Option<Pass<'s>>> {
        if !self.streams() {
            return Ok(None);
        }
        for w in &ws {
            store.ensure_fetched(w)?;
        }
        Ok(Some(store.pass(ws)))
    }
}

impl Clone for Residence {
    fn clone(&self) -> Residence {
        Residence {
            parked: self.parked,
            held: std::sync::Mutex::new(None),
        }
    }
}

impl Drop for Residence {
    fn drop(&mut self) {
        let Some(Held { ws, .. }) = self.held.get_mut().ok().and_then(|h| h.take()) else {
            return;
        };
        for w in ws {
            let Some(sh) = w._owner.sh.upgrade() else { continue };
            if sh.st.lock().unwrap().stop {
                continue;
            }
            if let Err(e) = unhold_in(&sh, w.id) {
                crate::elog_error!("weight store: letting go of weight {}: {e}", w.id);
            }
        }
    }
}

/// `seq` of an entry no job filled (a parked tensor): nothing to wait for.
const NO_JOB: u64 = u64::MAX;

fn wait_queued_in(sh: &Shared, id: usize) -> Result<()> {
    let mut st = sh.st.lock().unwrap();
    let seq = st
        .tab
        .get(id)
        .map(|e| e.seq)
        .ok_or_else(|| Error::Checkpoint(format!("no weight {id}")))?;
    while seq != NO_JOB && st.done <= seq {
        if st.stop {
            let why = st.dead.as_deref().map_or(String::new(), |w| format!(": {w}"));
            return Err(Error::Checkpoint(format!(
                "weight {id}: the weight store has stopped{why}"
            )));
        }
        st = sh.cv.wait(st).unwrap();
    }
    Ok(())
}

/// Releases weight `id`; its handle must not be used again.
fn free_in(sh: &Shared, id: usize) -> Result<()> {
    wait_queued_in(sh, id)?;
    let dev = &sh.dev;
    dev.ctx.bind_to_thread()?;
    dev.synchronize()?;
    let mut st = sh.st.lock().unwrap();
    let mut freed_host = 0;
    let e = live(&mut st, id, "free")?;
    unsafe {
        check(sys::cuStreamWaitEvent(dev.cu_stream(), e.ready, 0), "cuStreamWaitEvent")?;
        dev.stream.synchronize()?;
        if e.parked {
            if e.fetched && e.ptr != 0 {
                sys::cuMemFreeAsync(e.ptr, dev.cu_stream());
            }
            if !e.host.0.is_null() {
                host_free(e.host, e.bytes, e.pageable);
                freed_host = e.bytes;
            }
            if let Some(s) = e.src.as_ref().filter(|s| s.own) {
                let _ = std::fs::remove_file(&s.path);
            }
        } else {
            sys::cuMemFree_v2(e.ptr);
        }
        sys::cuEventDestroy_v2(e.ready);
    }
    let was_fetched = e.parked && e.fetched;
    let b = e.bytes;
    e.ptr = 0;
    e.host = HostPtr(std::ptr::null_mut());
    e.fetched = false;
    e.live = false;
    if was_fetched {
        st.used -= b;
    }
    st.host_used -= freed_host;
    sh.cv.notify_all();
    Ok(())
}

impl WeightStore {
    /// A tensor holding a copy of the weight (for biases, norm scales and other weights an element-wise op reads).
    pub fn to_tensor(&self, w: &Weight) -> Result<crate::Tensor> {
        let dev = &self.sh.dev;
        let src = self.gpu_ptr(w)?;
        let t = crate::Tensor::alloc(dev, w.dt, w.shape.clone())?;
        check(
            unsafe { sys::cuMemcpyDtoDAsync_v2(t.ptr(), src, t.bytes(), dev.cu_stream()) },
            "cuMemcpyDtoDAsync",
        )?;
        Ok(t)
    }

    /// The weight's GPU copy seen as a tensor, not copied (for ops that take tensors, as convolutions do): for ops
    /// queued while the weight is on the GPU (loaded, held, or fetched for a pass). A drop or eviction after them frees
    /// it in compute-stream order, after they have read it; the tensor must not be used after that.
    pub fn view(&self, w: &Weight) -> Result<crate::Tensor> {
        let ptr = self.gpu_ptr(w)?;
        Ok(crate::Tensor::borrowed(&self.sh.dev, ptr, w.dt, w.shape.clone()))
    }

    /// A GPU copy of the weight whether or not it is fetched: a parked one not fetched is fetched for the copy and
    /// dropped after (LoRA merging reads every weight it patches once).
    pub fn copy_to_tensor(&self, w: &Weight) -> Result<crate::Tensor> {
        let fetch = {
            let mut st = self.sh.st.lock().unwrap();
            let e = live(&mut st, w.id, "copy_to_tensor")?;
            e.parked && !e.fetched
        };
        // (read once, for a copy: no host copy is made for it)
        if fetch {
            self.fetch_as(w, false)?;
        }
        let t = self.to_tensor(w)?;
        if fetch {
            self.drop_gpu(w)?;
        }
        Ok(t)
    }

    /// Says the compute stream is (or is no longer) being captured into a graph: `gpu_ptr` then queues no waits. Only
    /// for work that reads weights already on the GPU and waited for (the stream synchronized before the capture).
    pub(crate) fn capturing(&self, on: bool) {
        self.sh.capturing.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// The weight's GPU address, for an op about to read it: waits until the worker has queued the weight's copies,
    /// then makes the compute stream wait for them (unless `capturing`).
    pub(crate) fn gpu_ptr(&self, w: &Weight) -> Result<sys::CUdeviceptr> {
        self.wait_queued(w.id)?;
        let st = self.sh.st.lock().unwrap();
        let e = st
            .tab
            .get(w.id)
            .filter(|e| e.live)
            .ok_or_else(|| Error::Checkpoint(format!("no weight {}", w.id)))?;
        if let Some(f) = &e.failed {
            let m = format!("weight {}: {}", w.id, f.why);
            return Err(if f.oom {
                Error::OutOfMemory(m)
            } else {
                Error::Checkpoint(m)
            });
        }
        if e.parked && !e.fetched {
            return Err(Error::Checkpoint(format!("weight {} is parked and not fetched", w.id)));
        }
        if !self.sh.capturing.load(std::sync::atomic::Ordering::Relaxed) {
            check(
                unsafe { sys::cuStreamWaitEvent(self.sh.dev.cu_stream(), e.ready, 0) },
                "cuStreamWaitEvent",
            )?;
        }
        Ok(e.ptr)
    }

    fn wait_queued(&self, id: usize) -> Result<()> {
        wait_queued_in(&self.sh, id)
    }
}

impl Drop for WeightStore {
    fn drop(&mut self) {
        // (weights still held as the store stops are not freed one by one: their spill files go here)
        for e in self.sh.st.lock().unwrap().tab.iter().filter(|e| e.live) {
            if let Some(s) = e.src.as_ref().filter(|s| s.own) {
                let _ = std::fs::remove_file(&s.path);
            }
        }
        if let Some(d) = crate::device::spill_dir_if_made() {
            let _ = std::fs::remove_dir(d);
        }
        self.sh.st.lock().unwrap().stop = true;
        self.sh.cv.notify_all();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

const EVENT_FLAGS: u32 = sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32;

fn gpu_dtype(file: &FileDType, convert: Convert, name: &str) -> Result<DType> {
    Ok(match (file, convert) {
        (FileDType::I8, Convert::None) => DType::I8,
        (FileDType::F8E4M3, Convert::None) => DType::F8E4M3,
        (FileDType::U8, Convert::None) => DType::U8,
        (FileDType::BF16, Convert::None) => DType::BF16,
        (FileDType::F16, Convert::None) => DType::F16,
        (FileDType::F32, Convert::None) => DType::F32,
        (FileDType::BF16, Convert::Bf16ToF32) => DType::F32,
        (FileDType::F16, Convert::F16ToF32) => DType::F32,
        (FileDType::F16, Convert::F16ToBf16) => DType::BF16,
        (d, c) => {
            return Err(Error::Checkpoint(format!(
                "{name}: cannot load a {d:?} tensor with {c:?}"
            )));
        }
    })
}

fn live<'a>(st: &'a mut State, id: usize, who: &str) -> Result<&'a mut Ent> {
    st.tab
        .get_mut(id)
        .filter(|e| e.live)
        .ok_or_else(|| Error::Checkpoint(format!("{who}: no weight {id}")))
}

fn push(st: &mut State, job: Job) -> u64 {
    let k = st.queued;
    st.jobs.push_back(job);
    st.queued += 1;
    k
}

// ---- the worker ----

/// The worker's own resources: two pinned staging buffers (and their widened twins), one event each.
struct Io {
    buf: [HostPtr; 2],
    wide: [HostPtr; 2],
    ev: [sys::CUevent; 2],
    busy: [bool; 2],
}

/// Marks the store stopped when its worker ends for any reason (a failed start, a panic), and wakes every waiter:
/// otherwise the next fetch would wait forever for a worker that is gone.
struct Ending<'a>(&'a Shared);

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        let mut st = self.0.st.lock().unwrap_or_else(|p| p.into_inner());
        if !st.stop {
            st.stop = true;
            if st.dead.is_none() {
                st.dead = Some("its worker ended unexpectedly".into());
            }
        }
        self.0.cv.notify_all();
    }
}

fn worker(sh: Arc<Shared>) {
    let _ending = Ending(&sh);
    let died = |why: String| {
        crate::elog_error!("weight store: {why}");
        sh.st.lock().unwrap().dead = Some(why);
    };
    if let Err(e) = sh.dev.ctx.bind_to_thread() {
        return died(format!("its worker could not use the GPU: {e}"));
    }
    let mut io = match Io::new() {
        Ok(io) => io,
        Err(e) => return died(e.to_string()),
    };
    loop {
        let job = {
            let mut st = sh.st.lock().unwrap();
            loop {
                if let Some(j) = st.jobs.pop_front() {
                    break j;
                }
                if st.stop {
                    return;
                }
                st = sh.cv.wait(st).unwrap();
            }
        };
        let r = match job.kind {
            Kind::Fetch => run_fetch(&sh, &mut io, &job),
            _ => run_load(&sh, &mut io, &job),
        };
        let mut st = sh.st.lock().unwrap();
        if let Err(e) = r {
            st.tab[job.id].failed = Some(match e {
                Error::OutOfMemory(why) => Failed { oom: true, why },
                e => Failed {
                    oom: false,
                    why: e.to_string(),
                },
            });
        }
        st.done += 1;
        sh.cv.notify_all();
    }
}

impl Io {
    fn new() -> Result<Io> {
        let mut io = Io {
            buf: [HostPtr(std::ptr::null_mut()); 2],
            wide: [HostPtr(std::ptr::null_mut()); 2],
            ev: [std::ptr::null_mut(); 2],
            busy: [false; 2],
        };
        for i in 0..2 {
            let (mut b, mut w) = (std::ptr::null_mut(), std::ptr::null_mut());
            unsafe {
                check(sys::cuMemHostAlloc(&mut b, CHUNK, 0), "cuMemHostAlloc")?;
                check(sys::cuMemHostAlloc(&mut w, 2 * CHUNK, 0), "cuMemHostAlloc")?;
                check(sys::cuEventCreate(&mut io.ev[i], EVENT_FLAGS), "cuEventCreate")?;
            }
            io.buf[i] = HostPtr(b as *mut u8);
            io.wide[i] = HostPtr(w as *mut u8);
        }
        Ok(io)
    }

    fn slot_wait(&mut self, b: usize) -> Result<()> {
        if self.busy[b] {
            check(unsafe { sys::cuEventSynchronize(self.ev[b]) }, "copy")?;
        }
        self.busy[b] = false;
        Ok(())
    }

    fn copy(&mut self, sh: &Shared, dst: sys::CUdeviceptr, src: *const u8, n: usize, b: usize) -> Result<()> {
        unsafe {
            check(
                sys::cuMemcpyHtoDAsync_v2(dst, src as *const _, n, sh.copy_stream.0),
                "cuMemcpyHtoDAsync",
            )?;
            check(sys::cuEventRecord(self.ev[b], sh.copy_stream.0), "cuEventRecord")?;
        }
        self.busy[b] = true;
        Ok(())
    }
}

/// The file opened for `read_parallel`: once on Unix, where positional reads on one file run side by side; on Windows
/// once per thread, as Windows serializes the reads on a file opened for synchronous I/O (std's `File::open`).
fn open_readers(path: &Path) -> Result<Vec<File>> {
    let n = if cfg!(windows) { THREADS } else { 1 };
    (0..n)
        .map(|_| File::open(path).map_err(|e| Error::Checkpoint(format!("cannot open {}: {e}", path.display()))))
        .collect()
}

/// Reads `n` bytes at `off` with up to THREADS threads into `dst`, widening into `wide` when converting; thread k
/// reads through `files[k % files.len()]`.
fn read_parallel(files: &[File], off: u64, n: usize, dst: HostPtr, convert: Convert, wide: HostPtr) -> Result<()> {
    let slice = (n.div_ceil(THREADS) + 4095) & !4095;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut s0 = 0;
        while s0 < n {
            let m = slice.min(n - s0);
            let (dst, wide) = (dst, wide);
            let f = &files[handles.len() % files.len()];
            handles.push(s.spawn(move || -> std::io::Result<()> {
                // each thread owns its disjoint slice of the staging buffers
                let d = unsafe { std::slice::from_raw_parts_mut(dst.get().add(s0), m) };
                f.read_exact_at(d, off + s0 as u64)?;
                match convert {
                    Convert::None => {}
                    Convert::F16ToBf16 => {
                        for c in d.chunks_exact_mut(2) {
                            let o = f16_to_bf16(u16::from_le_bytes([c[0], c[1]])).to_le_bytes();
                            c.copy_from_slice(&o);
                        }
                    }
                    Convert::Bf16ToF32 => {
                        let w = unsafe { std::slice::from_raw_parts_mut((wide.get() as *mut u32).add(s0 / 2), m / 2) };
                        for (i, o) in w.iter_mut().enumerate() {
                            *o = (u16::from_le_bytes([d[2 * i], d[2 * i + 1]]) as u32) << 16;
                        }
                    }
                    Convert::F16ToF32 => {
                        let w = unsafe { std::slice::from_raw_parts_mut((wide.get() as *mut f32).add(s0 / 2), m / 2) };
                        for (i, o) in w.iter_mut().enumerate() {
                            *o = half::f16::from_le_bytes([d[2 * i], d[2 * i + 1]]).to_f32();
                        }
                    }
                }
                Ok(())
            }));
            s0 += m;
        }
        for h in handles {
            h.join()
                .map_err(|_| std::io::Error::other("a thread reading the file panicked"))??;
        }
        Ok::<(), std::io::Error>(())
    })?;
    Ok(())
}

/// Reads `job`'s bytes from its file into the host copy at `host`, widened as the job says (a park, or a fetch that
/// fills a new host copy).
fn read_to_host(io: &mut Io, job: &Job, host: HostPtr) -> Result<()> {
    let widen = job.convert.widens();
    let f = open_readers(&job.path)?;
    let mut b = 0;
    let mut at = 0usize;
    let total = job.bytes as usize;
    while at < total {
        let n = CHUNK.min(total - at);
        if !widen {
            // straight into the host copy (converted in place when the conversion keeps the size)
            read_parallel(
                &f,
                job.offset + at as u64,
                n,
                HostPtr(unsafe { host.0.add(at) }),
                job.convert,
                host,
            )?;
        } else {
            io.slot_wait(b)?;
            read_parallel(&f, job.offset + at as u64, n, io.buf[b], job.convert, io.wide[b])?;
            unsafe { std::ptr::copy_nonoverlapping(io.wide[b].0, host.0.add(2 * at), 2 * n) };
        }
        // (memory short, under half of it available: the page cache's copy of what the store now holds is let go, so
        // it does not push out files read again, such as a LoRA; with memory to spare it stays, for the next start)
        if host_memory().is_some_and(|(avail, total)| avail < total / 2) {
            crate::fileio::drop_cached(&f[0], job.offset + at as u64, n as u64);
        }
        at += n;
        b ^= 1;
    }
    Ok(())
}

fn run_load(sh: &Shared, io: &mut Io, job: &Job) -> Result<()> {
    let (dptr, host, ready) = {
        let st = sh.st.lock().unwrap();
        let e = &st.tab[job.id];
        (e.ptr, e.host, e.ready)
    };
    if job.kind == Kind::Park {
        read_to_host(io, job, host)?;
        return check(unsafe { sys::cuEventRecord(ready, sh.copy_stream.0) }, "cuEventRecord");
    }
    let widen = job.convert.widens();
    let f = open_readers(&job.path)?;
    let mut b = 0;
    let mut at = 0usize;
    let total = job.bytes as usize;
    while at < total {
        let n = CHUNK.min(total - at);
        io.slot_wait(b)?;
        read_parallel(&f, job.offset + at as u64, n, io.buf[b], job.convert, io.wide[b])?;
        let (src, len, dst_off) = if widen {
            (io.wide[b].0, 2 * n, 2 * at)
        } else {
            (io.buf[b].0, n, at)
        };
        io.copy(sh, dptr + dst_off as u64, src, len, b)?;
        at += n;
        b ^= 1;
    }
    check(unsafe { sys::cuEventRecord(ready, sh.copy_stream.0) }, "cuEventRecord")
}

/// The worker's fetches' time by part since `fetch_times` last took it, in µs: waiting for room under the budget,
/// allocating the GPU buffer, reading or copying it in; and their bytes (a development measure).
static FETCH_TIMES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `FETCH_TIMES` as text, and reset.
pub fn fetch_times() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [w, a, r, b] = [0, 1, 2, 3].map(|i| FETCH_TIMES[i].swap(0, Relaxed));
    format!(
        "fetched {} MB: waiting for room {} ms, allocating {} ms, reading and copying {} ms",
        b >> 20,
        w / 1000,
        a / 1000,
        r / 1000
    )
}

fn run_fetch(sh: &Shared, io: &mut Io, job: &Job) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let t0 = std::time::Instant::now();
    let r = run_fetch_timed(sh, io, job, t0);
    FETCH_TIMES[2].fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    r
}

fn run_fetch_timed(sh: &Shared, io: &mut Io, job: &Job, t0: std::time::Instant) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let (bytes, host, ready, pageable, fill) = {
        let st = sh.st.lock().unwrap();
        let e = &st.tab[job.id];
        (
            e.bytes,
            e.host,
            e.ready,
            e.pageable,
            e.origin.clone().filter(|_| e.empty),
        )
    };
    let dropped = {
        let mut st = sh.st.lock().unwrap();
        while !st.tab[job.id].cancel && st.used > 0 && st.used + bytes > st.budget {
            st = sh.cv.wait(st).unwrap();
        }
        // abandoned before it had room: nothing to copy
        if st.tab[job.id].cancel {
            st.tab[job.id].cancel = false;
            return Ok(());
        }
        st.used += bytes;
        st.peak = st.peak.max(st.used);
        st.tab[job.id].started = true;
        st.dropped
    };
    let waited = t0.elapsed().as_micros() as u64;
    FETCH_TIMES[0].fetch_add(waited, Relaxed);
    FETCH_TIMES[2].fetch_sub(waited, Relaxed);
    FETCH_TIMES[3].fetch_add(bytes, Relaxed);
    let t1 = std::time::Instant::now();
    unsafe {
        // memory a drop freed is reused only after the GPU work queued before that drop
        if dropped {
            check(
                sys::cuStreamWaitEvent(sh.copy_stream.0, sh.drop_ev.0, 0),
                "cuStreamWaitEvent",
            )?;
        }
    }
    let mut d = 0;
    check(
        crate::device::alloc_retry(&sh.dev.ctx, || unsafe {
            sys::cuMemAllocFromPoolAsync(&mut d, bytes.max(1) as usize, sh.pool.0, sh.copy_stream.0)
        }),
        "fetch: cuMemAllocFromPoolAsync",
    )?;
    let alloc = t1.elapsed().as_micros() as u64;
    FETCH_TIMES[1].fetch_add(alloc, Relaxed);
    FETCH_TIMES[2].fetch_sub(alloc, Relaxed);
    // (set before the copies, so a drop after a failed read still frees the buffer)
    sh.st.lock().unwrap().tab[job.id].ptr = d;
    // a new host copy: read from the file first (then copied to the GPU from it, as later fetches copy)
    if let Some(src) = fill {
        let read = Job {
            kind: Kind::Fetch,
            id: job.id,
            path: src.path.clone(),
            offset: src.offset,
            bytes: src.bytes,
            convert: src.convert,
        };
        let r = read_to_host(io, &read, host);
        let mut st = sh.st.lock().unwrap();
        let e = &mut st.tab[job.id];
        e.empty = false;
        if let Err(err) = r {
            // let go, so the next fetch reads the file again (nothing else reads the copy yet: the GPU copies from it
            // are queued after it is filled)
            host_free(e.host, e.bytes, e.pageable);
            let b = e.bytes;
            e.host = HostPtr(std::ptr::null_mut());
            e.pageable = false;
            e.src = Some(src);
            st.host_used -= b;
            return Err(err);
        }
    }
    if host.0.is_null() {
        // kept on disk: read from its file as a load reads
        read_to_gpu(sh, io, job, d)?;
    } else {
        let mut b = 0;
        let mut at = 0usize;
        while at < bytes as usize {
            let n = FETCH_CHUNK.min(bytes as usize - at);
            io.slot_wait(b)?;
            // (ordinary memory goes through a pinned staging buffer: the copy can then run asynchronously)
            let src = if pageable {
                unsafe { std::ptr::copy_nonoverlapping(host.0.add(at), io.buf[b].0, n) };
                io.buf[b].0 as *const u8
            } else {
                unsafe { host.0.add(at) as *const u8 }
            };
            io.copy(sh, d + at as u64, src, n, b)?;
            at += n;
            b ^= 1;
        }
    }
    check(unsafe { sys::cuEventRecord(ready, sh.copy_stream.0) }, "cuEventRecord")
}

/// Reads `job`'s bytes from its file to the GPU buffer at `d`, widened as the job says (a parked weight kept on disk,
/// fetched).
fn read_to_gpu(sh: &Shared, io: &mut Io, job: &Job, d: sys::CUdeviceptr) -> Result<()> {
    let widen = job.convert.widens();
    let f = open_readers(&job.path)?;
    let mut b = 0;
    let mut at = 0usize;
    let total = job.bytes as usize;
    while at < total {
        let n = CHUNK.min(total - at);
        io.slot_wait(b)?;
        read_parallel(&f, job.offset + at as u64, n, io.buf[b], job.convert, io.wide[b])?;
        let (src, len, dst_off) = if widen {
            (io.wide[b].0, 2 * n, 2 * at)
        } else {
            (io.buf[b].0, n, at)
        };
        io.copy(sh, d + dst_off as u64, src, len, b)?;
        at += n;
        b ^= 1;
    }
    Ok(())
}

impl WeightStore {
    /// `park_tensor` with no room in host memory: `t`'s bytes written to a file of the store's own, a weight read from
    /// it at each fetch.
    fn spill(&self, t: &crate::Tensor) -> Result<OwnedWeight> {
        use std::io::Write;
        let dev = &self.sh.dev;
        let dir = crate::device::spill_dir().ok_or_else(|| {
            Error::Checkpoint(
                "not enough free memory (RAM) for a LoRA-merged weight, and no folder to keep it in on disk".into(),
            )
        })?;
        let path = {
            let mut st = self.sh.st.lock().unwrap();
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let p = dir.join(format!(
                "{}.bin",
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            if st.from_disk.insert(dir.clone()) {
                crate::elog!(
                    "weight store: there is not enough free memory (RAM) for LoRA-merged weights, so they are kept on disk in {} and read from there: slower, and the run goes on",
                    dir.display()
                );
            }
            p
        };
        let bytes = t.bytes();
        dev.stream.synchronize()?;
        let written = (|| -> Result<()> {
            let mut f = std::io::BufWriter::new(File::create(&path)?);
            let mut buf = vec![0u8; CHUNK.min(bytes.max(1))];
            let mut at = 0;
            while at < bytes {
                let n = CHUNK.min(bytes - at);
                check(
                    unsafe { sys::cuMemcpyDtoH_v2(buf.as_mut_ptr() as *mut _, t.ptr() + at as u64, n) },
                    "spill: cuMemcpyDtoH",
                )?;
                f.write_all(&buf[..n])?;
                at += n;
            }
            f.flush()?;
            Ok(())
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&path);
            return Err(Error::Checkpoint(format!(
                "not enough free memory (RAM) for a LoRA-merged weight, and writing it to {} failed: {e}",
                path.display()
            )));
        }
        let mut ready = std::ptr::null_mut();
        check(unsafe { sys::cuEventCreate(&mut ready, EVENT_FLAGS) }, "cuEventCreate")?;
        let mut st = self.sh.st.lock().unwrap();
        let id = st.tab.len();
        st.tab.push(Ent {
            ptr: 0,
            bytes: bytes as u64,
            parked: true,
            host: HostPtr(std::ptr::null_mut()),
            seq: NO_JOB,
            fetched: false,
            started: false,
            cancel: false,
            ready,
            live: true,
            failed: None,
            holds: 0,
            src: Some(Src {
                path,
                offset: 0,
                bytes: bytes as u64,
                convert: Convert::None,
                own: true,
            }),
            pageable: false,
            empty: false,
            origin: None,
        });
        Ok(OwnedWeight {
            w: Weight {
                id,
                dt: t.dt,
                shape: t.shape.clone(),
                _owner: Arc::new(Owner {
                    sh: Arc::downgrade(&self.sh),
                    id,
                }),
            },
        })
    }
}

/// Ordinary (pageable) host memory for a weight of `bytes` (its room taken by `take_host`); None when there is none.
fn pageable_alloc(bytes: u64) -> Option<HostPtr> {
    let layout = std::alloc::Layout::from_size_align(bytes.max(1) as usize, 4096).ok()?;
    let p = unsafe { std::alloc::alloc_zeroed(layout) };
    (!p.is_null()).then_some(HostPtr(p))
}

/// Frees a weight's host copy: pinned (cuMemFreeHost) or ordinary (`pageable_alloc`'s); none, nothing.
fn host_free(h: HostPtr, bytes: u64, pageable: bool) {
    if h.0.is_null() {
        return;
    }
    if pageable {
        if let Ok(layout) = std::alloc::Layout::from_size_align(bytes.max(1) as usize, 4096) {
            unsafe { std::alloc::dealloc(h.0, layout) };
        }
    } else {
        unsafe { sys::cuMemFreeHost(h.0 as *mut _) };
    }
}

/// PIXELAGO_NO_PIN=1: the store pins no weights, as if the system would lock no more memory (for tests of the
/// ordinary-memory path on Linux, where pinning seldom fails, and to try a machine as Windows runs it).
fn no_pin() -> bool {
    std::env::var_os("PIXELAGO_NO_PIN").is_some_and(|v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::f16_to_bf16;

    /// fp16 to bf16 keeps what bf16 can hold, rounds the rest to the nearest (ties to even), and keeps a NaN one.
    #[test]
    fn f16_to_bf16_rounds_to_nearest_even() {
        let bf = |x: f32| half::bf16::from_f32(x).to_bits();
        for x in [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            65504.0,
            6.1035156e-5,
            5.9604645e-8,
            f32::INFINITY,
        ] {
            let h = half::f16::from_f32(x);
            assert_eq!(f16_to_bf16(h.to_bits()), bf(h.to_f32()), "{x}");
        }
        // 1 + 2^-8 + 2^-10 in fp16: past bf16's 7 bits, above the half-way point: rounds up
        let h = half::f16::from_f32(1.0 + 1.0 / 256.0 + 1.0 / 1024.0);
        assert_eq!(f16_to_bf16(h.to_bits()), bf(1.0 + 1.0 / 128.0));
        // exactly half-way (1 + 2^-8): to the even neighbour, 1
        let h = half::f16::from_f32(1.0 + 1.0 / 256.0);
        assert_eq!(f16_to_bf16(h.to_bits()), bf(1.0));
        assert!(half::bf16::from_bits(f16_to_bf16(half::f16::NAN.to_bits())).is_nan());
    }
}
