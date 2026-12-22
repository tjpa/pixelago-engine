//! The engine as a WebSocket server (protocol in docs/protocol.md).
//! Usage: pixelago-server --models <dir> --out <dir>
//!                        [--input <dir>] [--graphs <dir>] [--web <browser app folder>] [--budget-mb <MB; default: the GPU's free memory less a streaming window and 3.5 GB>] [--listen 127.0.0.1:8190]
//!                        [--token <file> | --new-token] [--require-token] [--tls-cert <pem> --tls-key <pem>]
//!                        [--exit-with-parent]
//! `--exit-with-parent`: the engine ends when the program that started it does (the app that carries it, even when
//! that app is killed and cannot stop it), so no engine is left holding the GPU.
//! `--token <file>`: the access token another machine's connection needs to use the engine at all (its first
//! line). Without it, an engine listening beyond this machine makes one, kept in the graphs folder as `.token`; a
//! connection from this machine needs none. `--new-token`: a new one in its place.
//! `--require-token`: connections from this machine need the token too. For an engine behind a proxy on this machine,
//! where every connection seems to be from it.
//! `--tls-cert`, `--tls-key`: a certificate (with its chain) and its key, PEM files: other machines then connect with
//! wss:// (and browsers https://) only, and this one with either. A renewed certificate is read without a restart.
use std::path::PathBuf;

use std::sync::atomic::AtomicBool;

use pixelago_engine::exec::{Config, Event, Executor, Graph};
use pixelago_engine::nodes::catalog;
use pixelago_engine::server::Runner;

/// The executor, made at the first job: until then the engine holds no CUDA context, no GPU memory and no
/// tokenizer, so an app that starts it and is not used costs neither its GPU nor its RAM. The models' budget comes from
/// what the GPU has free then (unless --budget-mb gave it). If CUDA cannot start, that job fails with the reason and
/// the next tries again.
struct Lazy {
    cfg: Config,
    /// the budget comes from the GPU's free memory when the executor is made
    auto_budget: bool,
    ex: Option<Executor>,
    release_te: bool,
}

impl Lazy {
    fn executor(&mut self) -> pixelago_engine::error::Result<&mut Executor> {
        if self.ex.is_none() {
            let mut started_free = None;
            if self.auto_budget {
                let free = pixelago_engine::device::free_memory_mb();
                started_free = free;
                // (24 GB only when the driver cannot say)
                self.cfg.budget_mb = free.map_or(24_000, pixelago_engine::device::budget_mb);
                self.cfg.stream_mb =
                    free.map_or(pixelago_engine::device::STREAM_MB, pixelago_engine::device::stream_mb);
                if let Some(f) = free {
                    pixelago_engine::elog!(
                        "pixelago-server: models may use {} MB of GPU memory ({f} MB free; streamed layers take up to {} more)",
                        self.cfg.budget_mb,
                        self.cfg.stream_mb
                    );
                }
            }
            let mut ex = Executor::new(self.cfg.clone())?;
            ex.set_release_text_encoders(self.release_te);
            // (a budget from what is free: each job's then from what its graph was measured to need)
            if let Some(f) = started_free {
                ex.budget_from_free(f);
            }
            pixelago_engine::elog!("pixelago-server: the GPU is ready (CUDA started for the first job)");
            self.ex = Some(ex);
        }
        Ok(self.ex.as_mut().unwrap())
    }
}

impl Runner for Lazy {
    fn submit(
        &mut self,
        g: &Graph,
        ev: &mut dyn FnMut(Event),
        stop: &AtomicBool,
    ) -> pixelago_engine::error::Result<()> {
        self.executor()?.submit_until(g, ev, stop)
    }
    fn cache(&self) -> pixelago_protocol::CacheKeys {
        self.ex.as_ref().map(Executor::shared_cache).unwrap_or_default()
    }
    fn unload(&mut self) -> (u32, (u64, u64), (u64, u64)) {
        self.ex.as_mut().map_or((0, (0, 0), (0, 0)), Executor::unload)
    }
    fn release_text_encoders(&mut self, on: bool) {
        self.release_te = on;
        if let Some(ex) = &mut self.ex {
            ex.set_release_text_encoders(on);
        }
    }
    fn chat(
        &mut self,
        c: &pixelago_engine::exec::ChatRequest,
        ev: &mut dyn FnMut(pixelago_engine::exec::ChatEvent),
        stop: &AtomicBool,
    ) -> pixelago_engine::error::Result<pixelago_engine::exec::ChatAnswer> {
        self.executor()?.chat(c, ev, stop)
    }
}

/// Ends the engine when its parent process ends (on a thread of its own).
#[cfg(unix)]
fn exit_with_parent() {
    let parent = std::os::unix::process::parent_id();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            // (an orphan is taken over by another process: its parent changes)
            if std::os::unix::process::parent_id() != parent {
                pixelago_engine::elog!("pixelago-server: the program that started it ended; stopping");
                std::process::exit(0);
            }
        }
    });
}

/// Ends the engine when its parent process ends: Windows keeps no parent link to poll, so the parent is found once
/// (in a process snapshot), opened, and waited on. A parent already gone (its id unknown, or now another process's,
/// one started after this one) ends the engine at once.
#[cfg(windows)]
fn exit_with_parent() {
    let gone = || -> ! {
        pixelago_engine::elog!("pixelago-server: the program that started it ended; stopping");
        std::process::exit(0)
    };
    match win::open_parent() {
        Some(h) => {
            std::thread::spawn(move || {
                win::wait(h);
                gone()
            });
        }
        None => gone(),
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;

    type Handle = *mut c_void;

    #[repr(C)]
    struct ProcessEntry32W {
        size: u32,
        usage: u32,
        pid: u32,
        heap_id: usize,
        module_id: u32,
        threads: u32,
        parent_pid: u32,
        pri_class_base: i32,
        flags: u32,
        exe_file: [u16; 260],
    }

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

    const TH32CS_SNAPPROCESS: u32 = 0x2;
    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const INFINITE: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Process32FirstW(snap: Handle, entry: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snap: Handle, entry: *mut ProcessEntry32W) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn GetCurrentProcess() -> Handle;
        fn GetCurrentProcessId() -> u32;
        fn GetProcessTimes(
            h: Handle,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn WaitForSingleObject(h: Handle, ms: u32) -> u32;
    }

    fn parent_pid() -> Option<u32> {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let me = GetCurrentProcessId();
            let mut e: ProcessEntry32W = std::mem::zeroed();
            e.size = std::mem::size_of::<ProcessEntry32W>() as u32;
            let mut found = None;
            let mut ok = Process32FirstW(snap, &mut e) != 0;
            while ok {
                if e.pid == me {
                    found = Some(e.parent_pid);
                    break;
                }
                ok = Process32NextW(snap, &mut e) != 0;
            }
            CloseHandle(snap);
            found
        }
    }

    fn created(h: Handle) -> Option<u64> {
        let (mut c, mut x, mut k, mut u) = (
            FileTime::default(),
            FileTime::default(),
            FileTime::default(),
            FileTime::default(),
        );
        (unsafe { GetProcessTimes(h, &mut c, &mut x, &mut k, &mut u) } != 0).then(|| c.get())
    }

    /// The parent process, opened to wait on; None when it has ended.
    pub fn open_parent() -> Option<usize> {
        let pid = parent_pid()?;
        unsafe {
            let h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            // (a process id is reused once its process ends: a "parent" started after this process is not it)
            match (created(h), created(GetCurrentProcess())) {
                (Some(p), Some(me)) if p <= me => Some(h as usize),
                _ => {
                    CloseHandle(h);
                    None
                }
            }
        }
    }

    /// Waits until the process `h` (from `open_parent`) ends.
    pub fn wait(h: usize) {
        unsafe {
            WaitForSingleObject(h as Handle, INFINITE);
        }
    }
}

/// Stops the engine for `why` (a sentence): logged as an error, and written to the file `PIXELAGO_EXIT_REASON` names
/// when it is set (the app that started the engine sets it, and says this when the engine has gone, without reading
/// it out of the log).
fn stop(why: &str, code: i32) -> ! {
    if let Some(p) = std::env::var_os("PIXELAGO_EXIT_REASON") {
        let _ = std::fs::write(p, why);
    }
    pixelago_engine::elog_error!("pixelago-server: {why}");
    std::process::exit(code)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.iter().any(|x| x == "--exit-with-parent") {
        exit_with_parent();
    }
    // (asked by the app before it starts the engine: is there a driver it can run on?)
    if a.iter().any(|x| x == "--check-driver") {
        match pixelago_engine::device::driver() {
            Ok(v) => println!("CUDA {}.{}", v / 1000, v % 1000 / 10),
            Err(why) => {
                println!("{why}");
                std::process::exit(1)
            }
        }
        return;
    }
    let flag = |name: &str| a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned();
    let need = |name: &str| {
        flag(name).unwrap_or_else(|| {
            eprintln!("usage: pixelago-server --models <dir> --out <dir> [--input <dir>] [--graphs <dir>] [--web <browser app folder>] [--budget-mb <MB; default: the GPU's free memory less a streaming window and 3.5 GB>] [--listen 127.0.0.1:8190] [--token <file> | --new-token] [--require-token] [--tls-cert <pem> --tls-key <pem>] [--exit-with-parent]\n       pixelago-server --check-driver");
            stop(&format!("missing {name}"), 2)
        })
    };
    if flag("--core").is_some() {
        pixelago_engine::elog!("pixelago-server: --core is no longer needed (the graph core is built in); ignored");
    }
    for old in ["--tokenizer", "--moss-tokenizer", "--qwen3-tokenizer"] {
        if flag(old).is_some() {
            pixelago_engine::elog!("pixelago-server: {old} is no longer needed (the tokenizers are built in); ignored");
        }
    }
    let cfg = Config {
        models_dir: need("--models").into(),
        out_dir: need("--out").into(),
        input_dir: flag("--input").unwrap_or_else(|| "input".into()).into(),
        // (unless given, from what is free on the GPU at the first job: Lazy)
        budget_mb: match flag("--budget-mb") {
            Some(s) => s
                .parse()
                .unwrap_or_else(|_| stop(&format!("--budget-mb takes a number of MB, not {s:?}"), 2)),
            None => 0,
        },
        stream_mb: pixelago_engine::device::STREAM_MB,
    };
    let auto_budget = flag("--budget-mb").is_none();
    if !auto_budget {
        pixelago_engine::elog!("pixelago-server: models may use {} MB of GPU memory", cfg.budget_mb);
    }
    let graphs: PathBuf = flag("--graphs").unwrap_or_else(|| "graphs".into()).into();
    let listen = flag("--listen").unwrap_or_else(|| "127.0.0.1:8190".into());
    let beyond = listen
        .parse::<std::net::SocketAddr>()
        .map_or(true, |a| !a.ip().is_loopback());
    let given = |name: &str| a.iter().any(|x| x == name);
    // the access token: given, or made and kept when a connection may need it (only its file's place is logged: the
    // log is shown to any connection)
    let (require_token, renew) = (given("--require-token"), given("--new-token"));
    let mut token_file = None;
    let token = match flag("--token") {
        Some(f) if renew => stop(
            &format!("--new-token replaces the token the engine made; the one in {f} (--token) is changed there"),
            2,
        ),
        Some(f) => match pixelago_engine::access::read(f.as_ref()) {
            Ok(Some(t)) => Some(t),
            Ok(None) => stop(&format!("--token {f}: no token in it"), 2),
            Err(e) => stop(&e, 2),
        },
        None if beyond || require_token || renew => {
            let f = graphs.join(".token");
            let t = pixelago_engine::access::kept(&f, renew).unwrap_or_else(|e| stop(&e, 2));
            pixelago_engine::elog!(
                "pixelago-server: using this engine {}needs the access token in {}",
                if require_token { "" } else { "from another machine " },
                f.display()
            );
            token_file = Some(f);
            Some(t)
        }
        None => None,
    };
    let tls = match (flag("--tls-cert"), flag("--tls-key")) {
        (Some(c), Some(k)) => match pixelago_engine::tls::Tls::open(c.into(), k.into()) {
            Ok(t) => Some(std::sync::Arc::new(t)),
            Err(e) => stop(&e, 2),
        },
        (None, None) => None,
        _ => stop("--tls-cert and --tls-key go together: the certificate and its key", 2),
    };
    if beyond && tls.is_none() {
        pixelago_engine::elog!(
            "pixelago-server: warning: connections from other machines are not encrypted, the access token included; use --tls-cert and --tls-key, or a private network that encrypts"
        );
    }
    let site = pixelago_engine::server::Site {
        web: flag("--web").map(PathBuf::from),
        models: Some(cfg.models_dir.clone()),
        input: Some(cfg.input_dir.clone()),
        output: Some(cfg.out_dir.clone()),
        graphs: Some(graphs.into()),
        token,
        token_file,
        require_token,
        tls,
    };
    let scheme = if site.tls.is_some() { "wss" } else { "ws" };
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let r = rt.block_on(async {
        let l = tokio::net::TcpListener::bind(&listen).await?;
        pixelago_engine::elog!("pixelago-server: listening on {scheme}://{listen}");
        pixelago_engine::server::serve(l, &catalog(), site, move || {
            Ok(Lazy {
                cfg,
                auto_budget,
                ex: None,
                release_te: false,
            })
        })
        .await
    });
    if let Err(e) = r {
        stop(&e.to_string(), 1);
    }
}
