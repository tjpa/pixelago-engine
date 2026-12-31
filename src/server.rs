//! The WebSocket server: frontends submit graphs, the engine runs them one at a time, and each job's events go back
//! to the connection that submitted it.
//!
//! One worker thread owns the runner (the executor, with the GPU), so jobs run in the order they were queued. The
//! sockets live on tokio; a job carries a channel to its connection's writer, so a slow client never holds up the GPU
//! and a client that leaves loses only its messages (its jobs still run, and their images are still saved).
//!
//! A plain HTTP request to the same port gets the frontend's browser build when the server has one (`--web`), else
//! a page that says the engine is running and how to use it (running.html).
//!
//! What it speaks is in docs/protocol.md; pixelago-protocol has the types.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use pixelago_protocol::{
    CacheKeys, ClientMsg, InputKind, InputSpec, NodeTypeSpec, OutputSpec, QueuedJob, Reply, Request, RunSummary,
    ServerMsg,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio_tungstenite::tungstenite::Message;

use crate::error::{Error, Result};
use crate::exec::{ChatAnswer, ChatEvent, ChatRequest, Event, Executor, Graph};
use crate::files::Root;
use crate::folder::Folder;
use crate::graph::Spec;
use crate::nodes::Kind;
use crate::queue_file::{Kept, QueueFile};

pub use pixelago_protocol::PROTOCOL;

/// What runs a job: the executor, or a stand-in in tests.
pub trait Runner {
    /// Runs a job; once `stop` is set it should end soon with `Error::Interrupted`.
    fn submit(&mut self, g: &Graph, ev: &mut dyn FnMut(Event), stop: &AtomicBool) -> Result<()>;
    /// The keys of the outputs it holds, as frontends match them (none for a runner without a cache).
    fn cache(&self) -> CacheKeys {
        CacheKeys::default()
    }
    /// Unloads the models it holds (protocol 11): how many, and the weights' (host, GPU) bytes before and after.
    fn unload(&mut self) -> (u32, (u64, u64), (u64, u64)) {
        (0, (0, 0), (0, 0))
    }
    /// Whether jobs release their text encoders after encoding (protocol 11), set before each job.
    fn release_text_encoders(&mut self, _on: bool) {}
    /// Forgets what it loaded from the model files at or under `paths` (paths in the models folder: moved or
    /// deleted), so a file put in their place is read afresh (protocol 16).
    fn forget_files(&mut self, _paths: &[String]) {}
    /// Answers a conversation (protocol 14), telling its text as it comes; once `stop` is set it should end soon
    /// with `Error::Interrupted`.
    fn chat(&mut self, _c: &ChatRequest, _ev: &mut dyn FnMut(ChatEvent), _stop: &AtomicBool) -> Result<ChatAnswer> {
        Err(Error::Node("Chat: this engine has no language models".into()))
    }
}

impl Runner for Executor {
    fn submit(&mut self, g: &Graph, ev: &mut dyn FnMut(Event), stop: &AtomicBool) -> Result<()> {
        self.submit_until(g, ev, stop)
    }
    fn cache(&self) -> CacheKeys {
        self.shared_cache()
    }
    fn unload(&mut self) -> (u32, (u64, u64), (u64, u64)) {
        Executor::unload(self)
    }
    fn release_text_encoders(&mut self, on: bool) {
        self.set_release_text_encoders(on)
    }
    fn forget_files(&mut self, paths: &[String]) {
        let n = Executor::forget_files(self, paths);
        if n > 0 {
            crate::elog!("pixelago-server: models moved or deleted: {n} cached result(s) forgotten");
        }
    }
    fn chat(&mut self, c: &ChatRequest, ev: &mut dyn FnMut(ChatEvent), stop: &AtomicBool) -> Result<ChatAnswer> {
        Executor::chat(self, c, ev, stop)
    }
}

/// The catalog as the frontend reads it: each node type's named inputs and outputs.
pub fn catalog(kinds: &[Kind]) -> Vec<NodeTypeSpec> {
    // in the palette's order (a stable sort: a generic node's resolved types stay after it, in their own order)
    let mut kinds: Vec<&Kind> = kinds.iter().collect();
    kinds.sort_by_key(|k| crate::nodes::palette_rank(k.name));
    kinds
        .into_iter()
        .map(|k| {
            let (title, category, help) = crate::nodes::type_ui(k.name);
            let some = |s: &str| (!s.is_empty()).then(|| s.to_string());
            NodeTypeSpec {
                name: k.name.to_string(),
                inputs: k
                    .inputs
                    .iter()
                    .map(|(n, s)| InputSpec {
                        name: n.to_string(),
                        kind: match s {
                            Spec::Wire { port, required } => InputKind::Wire {
                                port: *port,
                                required: *required,
                            },
                            Spec::Num { lo, hi } => InputKind::Num { lo: *lo, hi: *hi },
                            Spec::Text => InputKind::Text,
                            Spec::Enum { n } => InputKind::Enum { n: *n },
                        },
                        ui: crate::nodes::input_ui(k.name, n),
                    })
                    .collect(),
                outputs: k
                    .outputs
                    .iter()
                    .map(|(n, p)| OutputSpec {
                        name: n.to_string(),
                        port: *p,
                    })
                    .collect(),
                output: k.output,
                title: some(title),
                category: some(category),
                help: some(help),
                kind: some(crate::nodes::type_kind(k.name)),
                volatile: k.volatile,
                resolves: crate::nodes::resolved(k.name).map(|r| r.0.to_string()),
                family: crate::nodes::family(k.name).map(str::to_string),
            }
        })
        .collect()
}

struct Job {
    id: u64,
    conn: u64,
    graph: Graph,
    /// a conversation to answer instead of the graph (protocol 14), which is then empty
    chat: Option<Box<ChatRequest>>,
    to: UnboundedSender<Message>,
    label: String,
    /// ms since the Unix epoch
    submitted: u64,
    /// the id of the message that submitted it, if it had one: its "queued" carries it
    re: Option<u64>,
    /// how many times it was started before the engine stopped (protocol 26: it was kept over a restart)
    starts: u32,
}

impl Job {
    fn info(&self, conn: u64) -> QueuedJob {
        QueuedJob {
            job: self.id,
            label: self.label.clone(),
            mine: self.conn == conn,
            submitted: self.submitted,
        }
    }

    /// The job as the queue's file keeps it (none: a conversation, which is not kept).
    fn kept(&self) -> Option<Kept> {
        self.chat.is_none().then(|| Kept {
            job: self.id,
            label: self.label.clone(),
            submitted: self.submitted,
            starts: self.starts,
            graph: self.graph.clone(),
        })
    }

    /// A job kept over a restart: no connection's any more, so what it says goes nowhere (its run is in the history,
    /// its files in the output folder).
    fn restored(k: Kept) -> Job {
        Job {
            id: k.job,
            conn: 0,
            graph: k.graph,
            chat: None,
            to: unbounded_channel().0,
            label: k.label,
            submitted: k.submitted,
            re: None,
            starts: k.starts,
        }
    }
}

/// The running job, as the queue shows it, and its connection's writer (it hears a stop asked by another).
struct Running {
    id: u64,
    conn: u64,
    label: String,
    submitted: u64,
    to: UnboundedSender<Message>,
    /// the texts its graph holds (the model files it loads among them), so the files stay while it runs
    texts: Vec<String>,
    kept: Option<Kept>,
}

impl Job {
    /// The texts its graph (or conversation) holds: the model files it loads among them.
    fn texts(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(v) = serde_json::to_value(&self.graph) {
            crate::files::texts_of(&v, &mut out);
        }
        if let Some(c) = &self.chat {
            out.push(c.model.clone());
        }
        out
    }
}

#[derive(Default)]
struct Waiting {
    jobs: VecDeque<Job>,
    running: Option<Running>,
    /// connections that asked to free memory (protocol 11), answered when the worker has unloaded
    /// (each with the id of its message, if it had one)
    free: Vec<(UnboundedSender<Message>, Option<u64>)>,
    /// unload the models after this long with no job (protocol 11's `MemorySettings`; none: never)
    idle: Option<std::time::Duration>,
    /// nothing has run since the models were last unloaded (so an idle engine unloads once)
    unloaded: bool,
    /// model files moved or deleted (protocol 16), whose loads the runner forgets before the next job
    forget: Vec<String>,
    /// (protocol 26) no graph starts; a conversation still does (someone waits for its answer)
    paused: bool,
    file: QueueFile,
}

impl Waiting {
    /// The place of the job to run next.
    fn first(&self) -> Option<usize> {
        match self.paused {
            false => (!self.jobs.is_empty()).then_some(0),
            true => self.jobs.iter().position(|j| j.chat.is_some()),
        }
    }

    /// The jobs kept in the file, the running one first.
    fn kept(&self) -> Vec<Kept> {
        let running = self.running.iter().filter_map(|r| r.kept.clone());
        running.chain(self.jobs.iter().filter_map(Job::kept)).collect()
    }

    fn running_is_kept(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.kept.is_some())
    }

    /// Rewrites the file when it has grown well past what it says.
    fn tidy(&mut self) {
        let jobs = self.jobs.iter().filter(|j| j.chat.is_none()).count() + self.running_is_kept() as usize;
        if self.file.is_long(jobs) {
            let (kept, running, paused) = (self.kept(), self.running_is_kept(), self.paused);
            self.file.rewrite(kept, running, paused);
        }
    }
}

/// What the worker does next.
enum Work {
    Run(Job),
    /// unload the models, then tell these connections (none: unloading because the engine was idle)
    Unload(Vec<(UnboundedSender<Message>, Option<u64>)>),
    /// forget the loads of these model files (moved or deleted)
    Forget(Vec<String>),
}

/// How often a job may be started, with `Site::resume`, when the engine stops as it runs.
const MOST_STARTS: u32 = 2;
const STOPPED_TWICE: &str = "the engine stopped twice as this job ran, so it was not started again";

/// Runs kept in the history.
pub const HISTORY_KEEP: usize = 500;

/// The runs that ended, newest last, with the graphs they ran; kept in a file of JSON lines (each
/// `{"run": summary, "graph": graph}`), appended to as runs end and rewritten when it holds a fifth more than it keeps.
#[derive(Default)]
struct History {
    path: Option<PathBuf>,
    runs: VecDeque<(RunSummary, serde_json::Value)>,
    /// lines in the file
    lines: usize,
}

#[derive(Serialize, Deserialize)]
struct HistoryLine {
    run: RunSummary,
    graph: serde_json::Value,
}

impl History {
    /// The history in `path` (a line that does not read is skipped).
    fn open(path: Option<PathBuf>) -> History {
        let mut h = History {
            path,
            ..Default::default()
        };
        if let Some(text) = h.path.as_deref().and_then(|p| std::fs::read_to_string(p).ok()) {
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                h.lines += 1;
                if let Ok(l) = serde_json::from_str::<HistoryLine>(line) {
                    h.runs.push_back((l.run, l.graph));
                }
            }
            while h.runs.len() > HISTORY_KEEP {
                h.runs.pop_front();
            }
        }
        h
    }

    fn last_job(&self) -> u64 {
        self.runs.iter().map(|(r, _)| r.job).max().unwrap_or(0)
    }

    fn add(&mut self, run: RunSummary, graph: serde_json::Value) {
        use std::io::Write;
        let line = serde_json::to_string(&HistoryLine {
            run: run.clone(),
            graph: graph.clone(),
        })
        .expect("a run serializes");
        self.runs.push_back((run, graph));
        while self.runs.len() > HISTORY_KEEP {
            self.runs.pop_front();
        }
        let Some(path) = self.path.clone() else { return };
        self.lines += 1;
        let r = if self.lines > HISTORY_KEEP + HISTORY_KEEP / 5 {
            // rewritten to what is kept, then swapped in
            let text: String = self
                .runs
                .iter()
                .map(|(r, g)| {
                    serde_json::to_string(&HistoryLine {
                        run: r.clone(),
                        graph: g.clone(),
                    })
                    .expect("a run serializes")
                        + "\n"
                })
                .collect();
            let tmp = path.with_extension("jsonl.part");
            self.lines = self.runs.len();
            std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &path))
        } else {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .and_then(|mut f| writeln!(f, "{line}"))
        };
        if let Err(e) = r {
            crate::elog_error!("pixelago-server: cannot keep the history in {}: {e}", path.display());
        }
    }
}

struct Queue {
    w: Mutex<Waiting>,
    ready: Condvar,
    /// Set to stop the running job; cleared, under the lock, as each job starts.
    stop: AtomicBool,
    /// jobs release their text encoders after encoding (protocol 11's `MemorySettings`)
    release_te: AtomicBool,
    /// connections watching the queue, by connection
    watchers: Mutex<HashMap<u64, UnboundedSender<Message>>>,
    history: Mutex<History>,
    /// the output folder, which the history names images in
    output: Option<PathBuf>,
    /// the runner's cache after the last run, and the connections watching it (protocol 6)
    cache: Mutex<(CacheKeys, HashMap<u64, UnboundedSender<Message>>)>,
    /// connections watching the machine's load (protocol 7)
    system: Mutex<HashMap<u64, UnboundedSender<Message>>>,
}

/// ms since the Unix epoch.
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

impl Queue {
    /// The queue with the jobs that waited when the engine stopped (the one that ran first among them): paused when
    /// there are any, for someone to resume, or going on by itself (`resume`).
    fn new(output: Option<PathBuf>, resume: bool) -> Queue {
        let mut history = History::open(output.as_ref().map(|o| o.join("history.jsonl")));
        let (file, mut jobs, was_paused) = QueueFile::open(output.as_ref().map(|o| o.join("queue.jsonl")));
        if resume {
            // (a job the engine keeps ending on would otherwise be started for ever)
            for j in jobs.extract_if(.., |j| j.starts >= MOST_STARTS) {
                crate::elog_error!("pixelago-server: job {}: failed: {STOPPED_TWICE}", j.job);
                let run = RunSummary {
                    job: j.job,
                    label: j.label,
                    submitted: j.submitted,
                    ms: 0,
                    outcome: "failed".into(),
                    error: Some(STOPPED_TWICE.into()),
                    images: vec![],
                    videos: vec![],
                    files: vec![],
                };
                history.add(run, serde_json::to_value(&j.graph).unwrap_or_default());
            }
        }
        let paused = !jobs.is_empty() && (!resume || was_paused);
        if !jobs.is_empty() {
            crate::elog!(
                "pixelago-server: {} waiting when the engine stopped{}",
                match jobs.len() {
                    1 => "1 job was".to_string(),
                    n => format!("{n} jobs were"),
                },
                if paused { ": the queue is paused" } else { "" }
            );
        }
        let mut w = Waiting {
            jobs: jobs.into_iter().map(Job::restored).collect(),
            paused,
            file,
            ..Default::default()
        };
        let kept = w.kept();
        w.file.rewrite(kept, false, paused);
        Queue {
            w: Mutex::new(w),
            ready: Condvar::new(),
            stop: AtomicBool::new(false),
            release_te: AtomicBool::new(false),
            watchers: Mutex::new(HashMap::new()),
            history: Mutex::new(history),
            output,
            cache: Mutex::new((CacheKeys::default(), HashMap::new())),
            system: Mutex::new(HashMap::new()),
        }
    }

    /// The queue as connection `conn` sees it.
    fn state(w: &Waiting, conn: u64) -> ServerMsg {
        ServerMsg::Queue {
            running: w.running.as_ref().map(|r| QueuedJob {
                job: r.id,
                label: r.label.clone(),
                mine: r.conn == conn,
                submitted: r.submitted,
            }),
            waiting: w.jobs.iter().map(|j| j.info(conn)).collect(),
            paused: w.paused,
        }
    }

    /// Tells every watching connection the queue (called under the queue's lock, so the states arrive in order).
    fn broadcast(&self, w: &Waiting) {
        for (conn, to) in self.watchers.lock().unwrap().iter() {
            let _ = to.send(text(Queue::state(w, *conn)));
        }
    }

    fn watch(&self, conn: u64, to: &UnboundedSender<Message>, re: Option<u64>) {
        let w = self.w.lock().unwrap();
        self.watchers.lock().unwrap().insert(conn, to.clone());
        let _ = to.send(answer(re, Queue::state(&w, conn)));
    }

    fn unwatch(&self, conn: u64) {
        self.watchers.lock().unwrap().remove(&conn);
        self.cache.lock().unwrap().1.remove(&conn);
        self.system.lock().unwrap().remove(&conn);
    }

    /// Answers the cache now and after each run.
    fn watch_cache(&self, conn: u64, to: &UnboundedSender<Message>, re: Option<u64>) {
        let mut c = self.cache.lock().unwrap();
        let _ = to.send(answer(re, ServerMsg::Cache { cache: c.0.clone() }));
        c.1.insert(conn, to.clone());
    }

    /// The runner's cache after a run: kept, and told to the connections watching it.
    fn set_cache(&self, cache: CacheKeys) {
        let mut c = self.cache.lock().unwrap();
        for to in c.1.values() {
            let _ = to.send(text(ServerMsg::Cache { cache: cache.clone() }));
        }
        c.0 = cache;
    }

    /// Queues a job and tells its connection so while holding the lock: the worker sends "started" only after it
    /// takes the lock to pop the job, so "queued" always comes first.
    fn push(&self, j: Job) {
        let mut w = self.w.lock().unwrap();
        let _ = j.to.send(answer(
            j.re,
            ServerMsg::Queued {
                job: j.id,
                ahead: w.jobs.len() as u64,
            },
        ));
        if let Some(k) = j.kept() {
            w.file.add(k);
        }
        w.jobs.push_back(j);
        self.broadcast(&w);
        self.ready.notify_one();
    }

    /// (protocol 26) Pauses the queue once the running job ends, or lets it go on. Answers the queue on `reply` unless
    /// that connection watches (then the broadcast tells it).
    fn pause(&self, conn: u64, paused: bool, reply: &UnboundedSender<Message>, re: Option<u64>) {
        let mut w = self.w.lock().unwrap();
        if w.paused != paused {
            w.paused = paused;
            if !w.kept().is_empty() {
                w.file.paused(paused);
                w.tidy();
            }
            crate::elog!(
                "pixelago-server: the queue {}",
                if paused { "is paused" } else { "goes on" }
            );
        }
        self.told(&w, conn, reply, re);
        self.ready.notify_all();
    }

    /// Tells everyone watching the queue, and connection `conn` if it does not watch.
    fn told(&self, w: &Waiting, conn: u64, reply: &UnboundedSender<Message>, re: Option<u64>) {
        self.broadcast(w);
        if !self.watchers.lock().unwrap().contains_key(&conn) {
            let _ = reply.send(answer(re, Queue::state(w, conn)));
        }
    }

    /// The next job, now the running one.
    /// The worker's next work: the next job; else a requested unload (`FreeMemory`: asked while jobs ran, it waits for
    /// the queue to empty); else, once no job has come for the idle time since the last ended, an unload (once).
    fn next(&self) -> Work {
        let since = Instant::now();
        let mut w = self.w.lock().unwrap();
        loop {
            // (before any job: one that names a file put where a moved one was reads it afresh)
            if !w.forget.is_empty() {
                return Work::Forget(std::mem::take(&mut w.forget));
            }
            if let Some(j) = w.first().and_then(|i| w.jobs.remove(i)) {
                w.running = Some(Running {
                    id: j.id,
                    conn: j.conn,
                    label: j.label.clone(),
                    submitted: j.submitted,
                    to: j.to.clone(),
                    texts: j.texts(),
                    kept: j.kept(),
                });
                if j.chat.is_none() {
                    w.file.started(j.id);
                }
                w.unloaded = false;
                self.stop.store(false, Ordering::Relaxed);
                self.broadcast(&w);
                return Work::Run(j);
            }
            if !w.free.is_empty() {
                w.unloaded = true;
                return Work::Unload(std::mem::take(&mut w.free));
            }
            match w.idle {
                Some(d) if !w.unloaded => {
                    let left = d.saturating_sub(since.elapsed());
                    if left.is_zero() {
                        w.unloaded = true;
                        return Work::Unload(vec![]);
                    }
                    w = self.ready.wait_timeout(w, left).unwrap().0;
                }
                _ => w = self.ready.wait(w).unwrap(),
            }
        }
    }

    /// Model files moved or deleted: the runner forgets their loads before the next job.
    fn forget(&self, paths: &[String]) {
        self.w.lock().unwrap().forget.extend(paths.iter().cloned());
        self.ready.notify_all();
    }

    /// The jobs waiting and running that name a file at or under one of `paths` (a model folder's path): the first
    /// such, as words for a refusal.
    fn using(&self, paths: &[String]) -> Option<String> {
        let w = self.w.lock().unwrap();
        let hit = |texts: &[String]| {
            paths
                .iter()
                .find(|p| texts.iter().any(|t| crate::files::within(t, p)))
                .cloned()
        };
        if let Some(r) = &w.running
            && let Some(p) = hit(&r.texts)
        {
            return Some(format!(
                "{p:?} is in use by the job running ({}); try again once it ends",
                r.label
            ));
        }
        w.jobs.iter().find_map(|j| {
            hit(&j.texts()).map(|p| {
                format!(
                    "{p:?} is in use by a job waiting ({}); try again once it has run",
                    j.label
                )
            })
        })
    }

    /// `FreeMemory` from a connection: the worker unloads when no job is left, and answers `to`.
    fn free_memory(&self, to: &UnboundedSender<Message>, re: Option<u64>) {
        self.w.lock().unwrap().free.push((to.clone(), re));
        self.ready.notify_all();
    }

    /// `MemorySettings`: the time with no job after which the worker unloads (0 seconds: never), and whether jobs
    /// release their text encoders.
    fn memory_settings(&self, seconds: u32, release_te: bool) {
        self.release_te.store(release_te, Ordering::Relaxed);
        self.w.lock().unwrap().idle = (seconds > 0).then(|| std::time::Duration::from_secs(seconds as u64));
        self.ready.notify_all();
    }

    /// Called before the job's last message: it takes the lock, so a "stopping" sent under it comes first.
    fn finished(&self) {
        let mut w = self.w.lock().unwrap();
        if let Some(k) = w.running.take().and_then(|r| r.kept) {
            w.file.gone(k.job);
            w.tidy();
        }
        self.broadcast(&w);
    }

    /// Keeps a run in the history and tells the watching connections.
    fn record(&self, run: RunSummary, graph: serde_json::Value) {
        self.history.lock().unwrap().add(run.clone(), graph);
        for to in self.watchers.lock().unwrap().values() {
            let _ = to.send(text(ServerMsg::Ran { run: run.clone() }));
        }
    }

    /// Cancels a job, any connection's: removes it if it waits, asks it to stop if it runs. Answers on `to`, and on
    /// the job's own connection when that is another, under the lock, so "stopping" comes before the job's
    /// "interrupted".
    fn cancel(&self, id: u64, to: &UnboundedSender<Message>, re: Option<u64>) {
        let mut w = self.w.lock().unwrap();
        let (m, owner) = if let Some(r) = w.running.as_ref().filter(|r| r.id == id) {
            self.stop.store(true, Ordering::Relaxed);
            (ServerMsg::Stopping { job: id }, Some(r.to.clone()))
        } else if let Some(i) = w.jobs.iter().position(|j| j.id == id) {
            let j = w.jobs.remove(i).expect("the position is in the queue");
            if j.chat.is_none() {
                w.file.gone(id);
                w.tidy();
            }
            (ServerMsg::Cancelled { job: id }, Some(j.to))
        } else {
            (
                ServerMsg::Error {
                    code: Some(pixelago_protocol::code::NOT_FOUND.into()),
                    message: format!("job {id} is not waiting or running"),
                },
                None,
            )
        };
        let _ = to.send(answer(re, m.clone()));
        if let Some(o) = owner.filter(|o| !o.same_channel(to)) {
            let _ = o.send(text(m));
        }
        self.broadcast(&w);
    }

    /// Moves a waiting job to position `to` among the waiting. Answers the queue on `reply` unless that connection
    /// watches (then the broadcast tells it).
    fn move_job(&self, conn: u64, id: u64, to: u64, reply: &UnboundedSender<Message>, re: Option<u64>) {
        let mut w = self.w.lock().unwrap();
        let Some(i) = w.jobs.iter().position(|j| j.id == id) else {
            let _ = reply.send(answer(
                re,
                ServerMsg::Error {
                    code: Some(pixelago_protocol::code::NOT_FOUND.into()),
                    message: format!("job {id} is not waiting"),
                },
            ));
            return;
        };
        let j = w.jobs.remove(i).expect("the position is in the queue");
        let at = (to as usize).min(w.jobs.len());
        w.jobs.insert(at, j);
        let order = w.jobs.iter().filter(|j| j.chat.is_none()).map(|j| j.id).collect();
        w.file.order(order);
        w.tidy();
        self.told(&w, conn, reply, re);
    }

    fn list_history(&self) -> ServerMsg {
        ServerMsg::History {
            runs: self
                .history
                .lock()
                .unwrap()
                .runs
                .iter()
                .rev()
                .map(|(r, _)| r.clone())
                .collect(),
        }
    }

    fn get_run(&self, id: u64) -> ServerMsg {
        match self.history.lock().unwrap().runs.iter().find(|(r, _)| r.job == id) {
            Some((run, graph)) => ServerMsg::RunGraph {
                run: run.clone(),
                graph: graph.clone(),
            },
            None => ServerMsg::Error {
                code: Some(pixelago_protocol::code::NOT_FOUND.into()),
                message: format!("run {id} is not in the history"),
            },
        }
    }
}

// ---- the log ----

/// Lines kept for a connection that starts watching the log.
const LOG_KEEP: usize = 500;

#[derive(Default)]
struct LogState {
    lines: VecDeque<String>,
    watchers: Vec<UnboundedSender<Message>>,
}

static LOG: Mutex<LogState> = Mutex::new(LogState {
    lines: VecDeque::new(),
    watchers: Vec::new(),
});

/// Logs a line: to stderr (the engine's log file when an app runs it), to the last lines kept, and to every connection
/// watching the log (protocol 10).
pub fn log(line: String) {
    eprintln!("{line}");
    let mut l = LOG.lock().unwrap();
    let msg = text(ServerMsg::Log {
        lines: vec![line.clone()],
    });
    l.watchers.retain(|w| w.send(msg.clone()).is_ok());
    l.lines.push_back(line);
    while l.lines.len() > LOG_KEEP {
        l.lines.pop_front();
    }
}

/// `eprintln!` that also goes to the engine's log watchers (server::log).
#[macro_export]
macro_rules! elog {
    ($($t:tt)*) => { $crate::server::log(format!($($t)*)) };
}

/// `elog!` for an error: the line is marked as one (protocol 21, `pixelago_protocol::log_line`), so the frontends show
/// it as an error.
#[macro_export]
macro_rules! elog_error {
    ($($t:tt)*) => { $crate::server::log(pixelago_protocol::log_line(&format!($($t)*), true)) };
}

/// A connection starts watching the log: the lines kept now, then each new one.
fn watch_log(to: &UnboundedSender<Message>, re: Option<u64>) {
    let mut l = LOG.lock().unwrap();
    let _ = to.send(answer(
        re,
        ServerMsg::Log {
            lines: l.lines.iter().cloned().collect(),
        },
    ));
    l.watchers.push(to.clone());
}

fn text(v: ServerMsg) -> Message {
    answer(None, v)
}

/// A message that answers the client's message numbered `re` (protocol 13), or no numbered one.
fn answer(re: Option<u64>, msg: ServerMsg) -> Message {
    Message::text(serde_json::to_string(&Reply { re, msg }).expect("a server message serializes"))
}

/// The id of a client message that could not be read as one, if it is JSON with an id: its error still says which
/// message it refuses.
fn id_of(text: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()?
        .get("id")?
        .as_u64()
}

/// One job's events as messages; an image is its JSON message and then the PNG as a binary frame, a video its message
/// and then its first frame. `output`: the folder saved files are named in.
fn send_event(to: &UnboundedSender<Message>, job: u64, output: Option<&Path>, e: Event) {
    let m = match e {
        Event::Accepted { run, reused } => ServerMsg::Accepted { job, run, reused },
        Event::Rejected(problems) => {
            let errors = problems
                .iter()
                .map(|p| match (p.node, &p.input) {
                    (Some(n), Some(i)) => format!("node {n}, input {i}: {}", p.message),
                    (Some(n), None) => format!("node {n}: {}", p.message),
                    _ => p.message.clone(),
                })
                .collect();
            ServerMsg::Rejected { job, errors, problems }
        }
        Event::NodeStart { node } => ServerMsg::NodeStart { job, node },
        Event::Progress { node, step, of } => ServerMsg::Progress { job, node, step, of },
        Event::NodeDone { node, ms } => ServerMsg::NodeDone { job, node, ms },
        Event::Text { node, text } => ServerMsg::Text { job, node, text },
        Event::Notice { node, text } => ServerMsg::Notice { job, node, text },
        Event::Preview { node, step, w, h, rgb } => {
            let _ = to.send(text(ServerMsg::Preview { job, node, step, w, h }));
            let _ = to.send(Message::binary(rgb));
            return;
        }
        Event::Image { node, path, png } => {
            let m = ServerMsg::Image {
                job,
                node,
                path: path.display().to_string(),
                bytes: png.len() as u64,
                input: None,
            };
            let _ = to.send(text(m));
            let _ = to.send(Message::binary(png.as_ref().clone()));
            return;
        }
        Event::Video {
            node,
            path,
            about,
            poster,
        } => {
            let m = ServerMsg::Video {
                job,
                node,
                name: output_name(output, &path),
                path: path.display().to_string(),
                bytes: poster.len() as u64,
                size: about.size,
                w: about.w,
                h: about.h,
                frames: about.frames,
                fps: about.fps,
                sound: about.sound,
            };
            let _ = to.send(text(m));
            let _ = to.send(Message::binary(poster.as_ref().clone()));
            return;
        }
        Event::File { node, path, size } => ServerMsg::OutputFile {
            job,
            node,
            name: output_name(output, &path),
            path: path.display().to_string(),
            size,
        },
        Event::Shown { node, input, png } => {
            let m = ServerMsg::Image {
                job,
                node,
                path: String::new(),
                bytes: png.len() as u64,
                input: Some(input.into()),
            };
            let _ = to.send(text(m));
            let _ = to.send(Message::binary(png.as_ref().clone()));
            return;
        }
    };
    let _ = to.send(text(m));
}

fn worker<R: Runner>(mut runner: R, q: Arc<Queue>) {
    loop {
        let j = match q.next() {
            Work::Run(j) => j,
            Work::Forget(paths) => {
                if let Err(e) = catch_panic(|| {
                    runner.forget_files(&paths);
                    Ok(())
                }) {
                    crate::elog_error!("pixelago-server: forgetting moved models failed: {e}");
                }
                q.set_cache(runner.cache());
                continue;
            }
            Work::Unload(asked) => {
                let mut got = (0, (0, 0), (0, 0));
                if let Err(e) = catch_panic(|| {
                    got = runner.unload();
                    Ok(())
                }) {
                    crate::elog_error!("pixelago-server: unloading failed: {e}");
                }
                let (models, before, after) = got;
                let mb = |b: u64| b >> 20;
                crate::elog!(
                    "pixelago-server: {} {models} model{} ({} MB of host memory and {} MB of GPU memory held before, {} MB and {} MB now)",
                    if asked.is_empty() {
                        "idle: unloaded"
                    } else {
                        "freeing memory: unloaded"
                    },
                    if models == 1 { "" } else { "s" },
                    mb(before.0),
                    mb(before.1),
                    mb(after.0),
                    mb(after.1)
                );
                q.set_cache(runner.cache());
                let m = ServerMsg::Unloaded {
                    models,
                    host_mb: [mb(before.0), mb(after.0)],
                    gpu_mb: [mb(before.1), mb(after.1)],
                };
                for (to, re) in asked {
                    let _ = to.send(answer(re, m.clone()));
                }
                continue;
            }
        };
        let t0 = Instant::now();
        let _ = j.to.send(text(ServerMsg::Started { job: j.id }));
        let to = j.to.clone();
        if let Some(c) = &j.chat {
            chat_job(&mut runner, &q, &j, c, t0);
            continue;
        }
        // (its log: each node it runs, how long it took, and why it failed; the native app shows it in its console)
        let kind = |id: u32| {
            j.graph
                .nodes
                .iter()
                .find(|n| n.id == id)
                .map_or("?", |n| n.kind.as_str())
                .to_string()
        };
        crate::elog!("pixelago-server: job {}: started ({} nodes)", j.id, j.graph.nodes.len());
        // the node running when the job failed, if any; the images, videos and other files it saved; whether it was rejected
        let mut running = None;
        let (mut images, mut videos, mut files) = (Vec::new(), Vec::new(), Vec::new());
        let mut rejected = false;
        runner.release_text_encoders(q.release_te.load(Ordering::Relaxed));
        // a panic in the runner (a bug) fails this job instead of ending the worker, which would leave the queue
        // stuck with no answer; the models are then unloaded, as their state is not known
        let r = catch_panic(|| {
            runner.submit(
                &j.graph,
                &mut |e| {
                    match &e {
                        Event::NodeStart { node } => running = Some(*node),
                        Event::NodeDone { node, ms } => {
                            running = None;
                            crate::elog!(
                                "pixelago-server: job {}: {} (node {node}) ran in {:.2} s",
                                j.id,
                                kind(*node),
                                *ms as f64 / 1000.0
                            );
                        }
                        Event::Accepted { run, reused } if !reused.is_empty() => {
                            crate::elog!(
                                "pixelago-server: job {}: {} nodes to run, {} from the cache",
                                j.id,
                                run.len(),
                                reused.len()
                            )
                        }
                        Event::Rejected(p) => {
                            rejected = true;
                            for p in p {
                                crate::elog_error!("pixelago-server: job {}: rejected: {}", j.id, p.message);
                            }
                        }
                        Event::Image { path, .. } => images.push(output_name(q.output.as_deref(), path)),
                        Event::Video { path, .. } => videos.push(output_name(q.output.as_deref(), path)),
                        Event::File { path, .. } => files.push(output_name(q.output.as_deref(), path)),
                        _ => {}
                    }
                    send_event(&to, j.id, q.output.as_deref(), e)
                },
                &q.stop,
            )
        });
        if let Err(Error::Internal(m)) = &r {
            crate::elog_error!(
                "pixelago-server: job {}: the engine panicked ({m}); unloading the models",
                j.id
            );
            let _ = catch_panic(|| {
                runner.unload();
                Ok(())
            });
        }
        let ms = t0.elapsed().as_millis() as u64;
        // the cache before the job's last message, so a frontend that hears "done" already knows what it holds
        q.set_cache(runner.cache());
        q.finished();
        match (&r, running) {
            (Ok(()), _) if !rejected => {
                crate::elog!("pixelago-server: job {}: done in {:.2} s", j.id, ms as f64 / 1000.0)
            }
            (Err(Error::Interrupted), _) => crate::elog!("pixelago-server: job {}: stopped", j.id),
            (Err(e), Some(n)) => {
                crate::elog_error!("pixelago-server: job {}: failed in {} (node {n}): {e}", j.id, kind(n))
            }
            (Err(e), None) => crate::elog_error!("pixelago-server: job {}: failed: {e}", j.id),
            _ => {}
        }
        let (m, outcome, error) = match r {
            Ok(()) => (
                ServerMsg::Done { job: j.id, ms },
                if rejected { "rejected" } else { "done" },
                None,
            ),
            Err(Error::Interrupted) => (ServerMsg::Interrupted { job: j.id }, "interrupted", None),
            Err(e) => (
                ServerMsg::Failed {
                    job: j.id,
                    error: e.to_string(),
                    node: running,
                    code: Some(e.code().into()),
                },
                "failed",
                Some(e.to_string()),
            ),
        };
        let _ = j.to.send(text(m));
        let run = RunSummary {
            job: j.id,
            label: j.label,
            submitted: j.submitted,
            ms,
            outcome: outcome.into(),
            error,
            images,
            videos,
            files,
        };
        q.record(run, serde_json::to_value(&j.graph).unwrap_or_default());
    }
}

/// Runs a conversation's job: its text as it comes (`ChatDelta`), then its answer (`ChatDone`) and `Done`; or
/// `Interrupted`, or `Failed`. It is not kept in the history (which holds graphs).
fn chat_job<R: Runner>(runner: &mut R, q: &Queue, j: &Job, c: &ChatRequest, t0: Instant) {
    crate::elog!(
        "pixelago-server: job {}: chat with {} ({} messages, {} tools)",
        j.id,
        c.model,
        c.messages.len(),
        c.tools.len()
    );
    let mut got = None;
    let r = catch_panic(|| {
        let a = runner.chat(
            c,
            &mut |e| match e {
                ChatEvent::Delta { thinking, text: t } => {
                    let _ = j.to.send(text(ServerMsg::ChatDelta {
                        job: j.id,
                        thinking,
                        text: t,
                    }));
                }
            },
            &q.stop,
        )?;
        got = Some(a);
        Ok(())
    });
    if let Err(Error::Internal(m)) = &r {
        crate::elog_error!(
            "pixelago-server: job {}: the engine panicked ({m}); unloading the models",
            j.id
        );
        let _ = catch_panic(|| {
            runner.unload();
            Ok(())
        });
    }
    let ms = t0.elapsed().as_millis() as u64;
    q.set_cache(runner.cache());
    q.finished();
    let m = match (r, got) {
        (Ok(()), Some(a)) => {
            crate::elog!("pixelago-server: job {}: done in {:.2} s", j.id, ms as f64 / 1000.0);
            let _ = j.to.send(text(ServerMsg::ChatDone {
                job: j.id,
                thinking: a.thinking,
                content: a.content,
                calls: a.calls,
                finished: a.finished,
                prompt_tokens: a.prompt_tokens,
                prompt_run: a.prompt_run,
                generated: a.generated,
                ms: a.ms,
            }));
            ServerMsg::Done { job: j.id, ms }
        }
        (Err(Error::Interrupted), _) => {
            crate::elog!("pixelago-server: job {}: stopped", j.id);
            ServerMsg::Interrupted { job: j.id }
        }
        (r, _) => {
            let code = r.as_ref().err().map_or(pixelago_protocol::code::INTERNAL, |e| e.code());
            let error = r.err().map_or_else(|| "no answer".to_string(), |e| e.to_string());
            crate::elog_error!("pixelago-server: job {}: failed: {error}", j.id);
            ServerMsg::Failed {
                job: j.id,
                error,
                node: None,
                code: Some(code.into()),
            }
        }
    };
    let _ = j.to.send(text(m));
}

/// Runs `f`, answering a panic in it as `Error::Internal` with the panic's message.
fn catch_panic(f: impl FnOnce() -> Result<()>) -> Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let m = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic".into());
        Err(Error::Internal(m))
    })
}

/// An image's name in the output folder (its file name if it is elsewhere).
fn output_name(output: Option<&Path>, path: &Path) -> String {
    let rel = output
        .and_then(|o| path.strip_prefix(o).ok())
        .unwrap_or_else(|| path.file_name().map_or(path, Path::new));
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// The folders the server reads and writes besides the runner's.
#[derive(Clone, Debug, Default)]
pub struct Site {
    /// The frontend's browser build, served on plain HTTP requests.
    pub web: Option<PathBuf>,
    /// The models folder, whose subfolders `list_files` lists.
    pub models: Option<Folder>,
    /// The input folder: LoadImage's images, and where uploads go.
    pub input: Option<Folder>,
    /// The output folder (SaveImage's), for the gallery.
    pub output: Option<Folder>,
    /// Where graph files are kept.
    pub graphs: Option<Folder>,
    /// The access token a connection from another machine needs (none: such connections may do nothing).
    pub token: Option<String>,
    /// Where the engine keeps the token it made, so it can replace it (none: the token was given).
    pub token_file: Option<PathBuf>,
    /// Connections from this machine need the token too (behind a proxy, every connection seems to be from it).
    pub require_token: bool,
    /// Go on by itself with the jobs that waited when the engine stopped (otherwise they wait for someone to resume the
    /// queue).
    pub resume: bool,
    /// The certificate and key, for TLS.
    pub tls: Option<Arc<crate::tls::Tls>>,
}

struct Shared {
    q: Arc<Queue>,
    hello: String,
    next_job: Mutex<u64>,
    site: Site,
    /// the access token now (`Site::token` until it is replaced)
    token: Mutex<Option<String>>,
    /// tells the connections that are not from this machine that the token was replaced: they end
    replaced: tokio::sync::watch::Sender<()>,
    /// the connections watching the variables library (protocol 15)
    vars_watchers: Mutex<HashMap<u64, UnboundedSender<Message>>>,
    /// (one save of the library at a time, so the file and what the watchers hear agree)
    vars_lock: tokio::sync::Mutex<()>,
    /// (protocol 16) the files: who watches each folder and the trash, the settings, and a way to have a folder
    /// listed again
    files: Files,
    /// (protocol 18) the model files the engine fetches
    fetcher: crate::fetch::Fetcher,
}

/// The state of managing files (protocol 16).
struct Files {
    /// the connections watching each root's tree
    folder_watchers: Mutex<HashMap<Root, HashMap<u64, UnboundedSender<Message>>>>,
    /// the connections watching the trash
    trash_watchers: Mutex<HashMap<u64, UnboundedSender<Message>>>,
    settings: Mutex<pixelago_protocol::FileSettings>,
    /// tells a root's lister something changed (it lists the root again after 200 ms of quiet, to its watchers)
    dirty: HashMap<Root, std::sync::mpsc::Sender<()>>,
    /// (one change at a time)
    lock: tokio::sync::Mutex<()>,
    /// the file system watchers (kept alive)
    _watchers: Mutex<Vec<Box<dyn notify::Watcher + Send>>>,
}

impl Site {
    fn root(&self, r: Root) -> Option<&Folder> {
        match r {
            Root::Graphs => self.graphs.as_ref(),
            Root::Models => self.models.as_ref(),
            Root::Input => self.input.as_ref(),
            Root::Output => self.output.as_ref(),
        }
    }
}

impl Files {
    fn touched(&self, r: Root) {
        if let Some(d) = self.dirty.get(&r) {
            let _ = d.send(());
        }
    }

    /// Sends `m` to the connections watching `r`'s tree, but `not` (which hears it as an answer).
    fn tell(&self, r: Root, not: u64, m: &ServerMsg) {
        if let Some(w) = self.folder_watchers.lock().unwrap().get(&r) {
            for (c, to) in w {
                if *c != not {
                    let _ = to.send(text(m.clone()));
                }
            }
        }
    }

    /// The trash of every root, newest first, with the settings.
    fn trash(&self, site: &Site) -> ServerMsg {
        let mut items: Vec<pixelago_protocol::TrashItem> = Root::ALL
            .into_iter()
            .filter_map(|r| site.root(r).map(|d| crate::files::trash_items(r, d)))
            .flatten()
            .collect();
        items.sort_by_key(|t| std::cmp::Reverse(t.trashed));
        ServerMsg::Trash {
            items,
            settings: *self.settings.lock().unwrap(),
        }
    }

    /// Sends the trash to its watchers, but `not`.
    fn tell_trash(&self, site: &Site, not: u64) {
        let m = text(self.trash(site));
        for (c, to) in self.trash_watchers.lock().unwrap().iter() {
            if *c != not {
                let _ = to.send(m.clone());
            }
        }
    }
}

/// Watches each root (made if missing) for changes, by anyone: a thread per root lists it again 200 ms after the
/// last notice and sends it to those watching. The file system's own notices where it gives them, else a poll every
/// 2 s (a file system notify cannot watch).
type Watching = (
    HashMap<Root, std::sync::mpsc::Sender<()>>,
    Vec<(Root, std::sync::mpsc::Receiver<()>)>,
    Vec<Box<dyn notify::Watcher + Send>>,
);

/// Makes the model folders `models` lacks, so there is a place to put each kind of file. A `models` that is not there is
/// not made: its path may be mistyped, or its drive not mounted. One that can't be written to is used as it is.
fn make_model_folders(models: &Path) -> [&'static str; MODEL_FOLDERS.len()] {
    if models.is_dir() {
        for f in MODEL_FOLDERS {
            let _ = std::fs::create_dir(models.join(f));
        }
    }
    MODEL_FOLDERS
}

fn watch_roots(site: &Site) -> Watching {
    let mut dirty = HashMap::new();
    let mut listen = Vec::new();
    let mut kept: Vec<Box<dyn notify::Watcher + Send>> = Vec::new();
    for r in Root::ALL {
        let Some(dir) = site.root(r) else { continue };
        // what is watched: the graphs, input and output folders (made if missing); the models folder's model folders
        // (made if missing), not the rest of a folder another app may share
        let paths: Vec<PathBuf> = match r {
            Root::Graphs | Root::Input | Root::Output => {
                let _ = std::fs::create_dir_all(dir.path());
                vec![dir.path().to_path_buf()]
            }
            Root::Models => make_model_folders(dir.path())
                .iter()
                .map(|f| dir.path().join(f))
                .filter(|p| p.is_dir())
                .collect(),
        };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        dirty.insert(r, tx.clone());
        listen.push((r, rx));
        // (a notice about the engine's own files, as the trash or the variables, is not a change to the tree; nor is a
        // file opened or read, as listing a folder reads its models' headers: that would list it again, and again)
        let base = dir.path().to_path_buf();
        let handler = move |res: notify::Result<notify::Event>| {
            let shown = match &res {
                Ok(ev) if matches!(ev.kind, notify::EventKind::Access(_)) => false,
                Ok(ev) => ev.paths.iter().any(|p| {
                    p.strip_prefix(&base).map_or(true, |rel| {
                        !rel.components()
                            .any(|c| c.as_os_str().to_string_lossy().starts_with('.'))
                    })
                }),
                Err(_) => true,
            };
            if shown {
                let _ = tx.send(());
            }
        };
        let path = dir.path().to_path_buf();
        let watch_all = |w: &mut dyn notify::Watcher| {
            paths
                .iter()
                .all(|p| w.watch(p, notify::RecursiveMode::Recursive).is_ok())
        };
        let native = notify::recommended_watcher(handler.clone())
            .ok()
            .and_then(|mut w| watch_all(&mut w).then_some(w));
        let watcher: Option<Box<dyn notify::Watcher + Send>> = match native {
            Some(w) => Some(Box::new(w)),
            None => {
                let config = notify::Config::default().with_poll_interval(Duration::from_secs(2));
                let polled = notify::PollWatcher::new(handler, config)
                    .ok()
                    .and_then(|mut w| watch_all(&mut w).then_some(w));
                match polled {
                    Some(w) => {
                        crate::elog!("pixelago-server: polling {} for changes", path.display());
                        Some(Box::new(w))
                    }
                    None => {
                        crate::elog!(
                            "pixelago-server: cannot watch {}: changes made outside the engine show on asking again",
                            path.display()
                        );
                        None
                    }
                }
            }
        };
        kept.extend(watcher);
    }
    (dirty, listen, kept)
}

/// A root's lister: after each change (and 200 ms of quiet after it), the tree to those watching.
fn lister(s: Arc<Shared>, r: Root, rx: std::sync::mpsc::Receiver<()>) {
    while rx.recv().is_ok() {
        while rx.recv_timeout(Duration::from_millis(200)).is_ok() {}
        let has_watchers = s
            .files
            .folder_watchers
            .lock()
            .unwrap()
            .get(&r)
            .is_some_and(|w| !w.is_empty());
        let Some(dir) = s.site.root(r).filter(|_| has_watchers) else {
            continue;
        };
        let m = ServerMsg::Folder {
            root: r.name().into(),
            entries: list_root(&s.site, r, dir),
            free: crate::files::free_space(dir.path()),
        };
        s.files.tell(r, 0, &m);
    }
}

/// A root's tree (`files::list`), each model with its family (from its header, remembered until the file changes).
fn list_root(site: &Site, r: Root, dir: &Folder) -> Vec<pixelago_protocol::FileEntry> {
    let mut entries = crate::files::list(r, dir);
    if r == Root::Models
        && let Some(m) = site.models.as_ref()
    {
        for e in entries.iter_mut().filter(|e| !e.dir) {
            let top = e.path.split('/').next().unwrap_or_default();
            if let Some(part) = crate::formats::Part::from_folder(top) {
                e.family = crate::formats::family_of(m, part, &e.path).ok();
            }
        }
    }
    entries
}

/// What a connection may do: `write`, anything (it is on the engine's machine, or has shown the token; without it, a
/// connection from another machine may only show it), and whether it is on the engine's machine.
#[derive(Clone, Copy)]
struct Access {
    write: bool,
    local: bool,
}

/// The answer to anything but `Access` from another machine before it has shown the token.
fn no_access() -> ServerMsg {
    ServerMsg::Error {
        code: Some(pixelago_protocol::code::NO_ACCESS.into()),
        message: "using this engine needs its access token".into(),
    }
}

/// The answer to a change of files when this connection may not make one.
fn no_write() -> ServerMsg {
    ServerMsg::Error {
        code: Some(pixelago_protocol::code::NO_ACCESS.into()),
        message: "changing files on this engine needs its access token".into(),
    }
}

/// Replaces the access token (protocol 22), ending every connection that is not from this machine.
fn new_token(s: &Shared) -> std::result::Result<String, String> {
    let mut now = s.token.lock().unwrap();
    if now.is_none() {
        return Err("this engine only takes connections from its own machine: it has no access token".into());
    }
    let Some(f) = &s.site.token_file else {
        return Err(
            "this engine's access token is in the file it was started with (--token): change it there, then restart the engine"
                .into(),
        );
    };
    let t = crate::access::new_token()?;
    crate::access::write(f, &t)?;
    *now = Some(t.clone());
    s.replaced.send_replace(());
    crate::elog!("pixelago-server: the access token was replaced; connections from other machines were ended");
    Ok(t)
}

/// A root by name, with its folder.
fn root_of(site: &Site, name: &str) -> std::result::Result<(Root, Folder), String> {
    let r = Root::parse(name).ok_or_else(|| {
        format!(
            "no folder {name:?} to manage: the folders are {}",
            Root::ALL.map(Root::name).join(", ")
        )
    })?;
    let dir = site
        .root(r)
        .cloned()
        .ok_or_else(|| format!("this engine has no {name} folder"))?;
    Ok((r, dir))
}

/// The answer to a move: models' and inputs' loads forgotten, and (`rewrite`) the saved workflows that name the models
/// changed to name them where they went.
fn moved(s: &Shared, r: Root, root: String, moves: Vec<[String; 2]>, rewrite: bool) -> ServerMsg {
    if !matches!(r, Root::Models | Root::Input) || moves.is_empty() {
        return ServerMsg::Moved {
            root,
            moves,
            rewritten: None,
        };
    }
    let from: Vec<String> = moves.iter().map(|[f, _]| f.clone()).collect();
    s.q.forget(&from);
    let rewrite = rewrite && r == Root::Models;
    let rewritten = rewrite.then(|| match s.site.graphs.as_ref() {
        Some(g) => crate::files::rewrite_graphs(g, &moves),
        None => vec![],
    });
    if rewritten.as_ref().is_some_and(|w| !w.is_empty()) {
        s.files.touched(Root::Graphs);
    }
    ServerMsg::Moved { root, moves, rewritten }
}

/// A change of files (protocol 16), done on a blocking thread, one at a time: its answer to this connection, and
/// what it tells the others.
async fn change_files(s: &Arc<Shared>, conn: u64, access: Access, msg: ClientMsg) -> ServerMsg {
    if !access.write {
        return no_write();
    }
    let _held = s.files.lock.lock().await;
    // a model or input a job waiting or running loads stays where it is
    let loaded = |root: &str| matches!(Root::parse(root), Some(Root::Models | Root::Input));
    let touches_models = match &msg {
        ClientMsg::MoveFiles { root, paths, .. } | ClientMsg::DeleteFiles { root, paths } if loaded(root) => {
            Some(paths.clone())
        }
        ClientMsg::RenameFile { root, path, .. } if loaded(root) => Some(vec![path.clone()]),
        _ => None,
    };
    if let Some(paths) = &touches_models
        && let Some(why) = s.q.using(paths)
    {
        return ServerMsg::Error {
            code: None,
            message: why,
        };
    }
    let s2 = s.clone();
    let trash = s.files.settings.lock().unwrap().trash;
    let r = tokio::task::spawn_blocking(move || {
        use crate::files as f;
        let site = &s2.site;
        let err = |message: String| ServerMsg::Error { code: None, message };
        // (the answer, the root it changed, and whether the trash changed)
        let done = |m: ServerMsg, r: Root, t: bool| (m, Some(r), t);
        match msg {
            ClientMsg::MoveFiles {
                root,
                paths,
                to,
                rewrite,
            } => match root_of(site, &root) {
                Err(e) => (err(e), None, false),
                Ok((r, dir)) => match f::move_files(r, &dir, &paths, &to) {
                    Ok(moves) => done(moved(&s2, r, root, moves, rewrite), r, false),
                    Err(h) => {
                        // (what moved all the same is followed up, and told to the asker too, before why it stopped)
                        if !h.done.is_empty() {
                            s2.files.tell(r, 0, &moved(&s2, r, root, h.done, rewrite));
                        }
                        (err(h.why), Some(r), false)
                    }
                },
            },
            ClientMsg::RenameFile {
                root,
                path,
                name,
                rewrite,
            } => match root_of(site, &root) {
                Err(e) => (err(e), None, false),
                Ok((r, dir)) => match f::rename(r, &dir, &path, &name) {
                    Ok(mv) => done(moved(&s2, r, root, vec![mv], rewrite), r, false),
                    Err(e) => (err(e), None, false),
                },
            },
            ClientMsg::NewFolder { root, path } => match root_of(site, &root) {
                Err(e) => (err(e), None, false),
                Ok((r, dir)) => match f::new_folder(r, &dir, &path) {
                    Ok(path) => done(ServerMsg::Made { root, path }, r, false),
                    Err(e) => (err(e), None, false),
                },
            },
            ClientMsg::DuplicateFile { root, path } => match root_of(site, &root) {
                Err(e) => (err(e), None, false),
                Ok((r, dir)) => match f::duplicate(r, &dir, &path) {
                    Ok(path) => done(ServerMsg::Made { root, path }, r, false),
                    Err(e) => (err(e), None, false),
                },
            },
            ClientMsg::DeleteFiles { root, paths } => match root_of(site, &root) {
                Err(e) => (err(e), None, false),
                Ok((r, dir)) => match f::delete(r, &dir, &paths, trash) {
                    Ok(ids) if matches!(r, Root::Models | Root::Input) => {
                        s2.q.forget(&paths);
                        done(
                            ServerMsg::Deleted {
                                root,
                                paths,
                                trash: ids,
                            },
                            r,
                            trash,
                        )
                    }
                    Ok(ids) => done(
                        ServerMsg::Deleted {
                            root,
                            paths,
                            trash: ids,
                        },
                        r,
                        trash,
                    ),
                    Err(h) => {
                        // (what went all the same is followed up, and told to the asker too, before why it stopped)
                        let (gone, ids): (Vec<String>, Vec<Option<String>>) = h.done.into_iter().unzip();
                        if matches!(r, Root::Models | Root::Input) {
                            let touched: Vec<String> = gone.iter().cloned().chain(h.partly).collect();
                            if !touched.is_empty() {
                                s2.q.forget(&touched);
                            }
                        }
                        if !gone.is_empty() {
                            let m = ServerMsg::Deleted {
                                root,
                                paths: gone,
                                trash: ids.into_iter().flatten().collect(),
                            };
                            s2.files.tell(r, 0, &m);
                        }
                        (err(h.why), Some(r), trash)
                    }
                },
            },
            ClientMsg::CopyFiles {
                from_root,
                paths,
                root,
                to,
            } => match (
                from_root.as_str(),
                root.as_str(),
                site.output.as_ref(),
                site.input.as_ref(),
            ) {
                ("output", "input", Some(from), Some(dir)) => match f::copy_files(from, &paths, dir, &to) {
                    Ok(copies) => done(ServerMsg::Copied { root, copies }, Root::Input, false),
                    Err(e) => (err(e), Some(Root::Input), false),
                },
                ("output", "input", ..) => (err("this engine has no input or no output folder".into()), None, false),
                _ => (
                    err(format!(
                        "files are copied from output to input only, not {from_root} to {root}"
                    )),
                    None,
                    false,
                ),
            },
            ClientMsg::RestoreTrash { ids } => {
                let mut result = Ok(());
                for r in Root::ALL {
                    if let Some(dir) = site.root(r)
                        && let Err(e) = f::restore(r, dir, &ids)
                    {
                        result = Err(e);
                    }
                    s2.files.touched(r);
                }
                match result {
                    Ok(()) => (s2.files.trash(site), None, true),
                    Err(e) => (err(e), None, true),
                }
            }
            ClientMsg::EmptyTrash { ids } => {
                let mut result = Ok(());
                for r in Root::ALL {
                    if let Some(dir) = site.root(r)
                        && let Err(e) = f::empty(dir, &ids, 0)
                    {
                        result = Err(e);
                    }
                }
                match result {
                    Ok(()) => (s2.files.trash(site), None, true),
                    Err(e) => (err(e), None, true),
                }
            }
            ClientMsg::SetFileSettings { settings } => match f::save_settings(site.graphs.as_ref(), &settings) {
                Ok(()) => {
                    *s2.files.settings.lock().unwrap() = settings;
                    for r in Root::ALL {
                        if let Some(dir) = site.root(r) {
                            let _ = f::expire(dir, &settings);
                        }
                    }
                    (s2.files.trash(site), None, true)
                }
                Err(e) => (err(e), None, false),
            },
            _ => (err("not a change of files".into()), None, false),
        }
    })
    .await;
    let (m, changed, trash_changed) = r.unwrap_or_else(|e| {
        (
            ServerMsg::Error {
                code: None,
                message: e.to_string(),
            },
            None,
            false,
        )
    });
    if let Some(r) = changed {
        if matches!(m, ServerMsg::Moved { .. } | ServerMsg::Deleted { .. }) {
            s.files.tell(r, conn, &m);
        }
        s.files.touched(r);
    }
    if trash_changed {
        // (the asking connection hears the trash as its answer, when that is the answer)
        let not = if matches!(m, ServerMsg::Trash { .. }) { conn } else { 0 };
        s.files.tell_trash(&s.site, not);
    }
    m
}

/// The model folders `list_files` lists (the loaders' inputs name files under them).
pub use crate::files::MODEL_FOLDERS;

/// Files under `dir` (recursively, sorted, at most 10,000) whose names end with `ext`, as paths relative to `base`
/// with forward slashes.
fn files_under(base: &Path, dir: &Path, ext: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
                && let Ok(rel) = p.strip_prefix(base)
            {
                out.push(
                    rel.components()
                        .map(|c| c.as_os_str().to_string_lossy())
                        .collect::<Vec<_>>()
                        .join("/"),
                );
            }
            if out.len() >= 10_000 {
                break;
            }
        }
    }
    out.sort();
    out
}

/// The picture files under a folder (PNG and JPEG), as `files_under` names them.
fn pictures_under(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = crate::picture::EXTENSIONS
        .iter()
        .flat_map(|ext| files_under(dir, dir, ext))
        .collect();
    v.sort();
    v
}

/// The files under a folder that end as one of `kinds`, as `files_under` names them.
fn kinds_under(dir: &Path, kinds: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = kinds.iter().flat_map(|ext| files_under(dir, dir, ext)).collect();
    v.sort();
    v
}

/// The answer to `list_files`.
fn list_files(site: &Site, folder: &str) -> ServerMsg {
    let names = match folder {
        "input" => site.input.as_ref().map(|d| pictures_under(d.path())),
        pixelago_protocol::SOUNDS => {
            (site.input.as_ref()).map(|d| kinds_under(d.path(), &pixelago_protocol::SOUND_FILES))
        }
        pixelago_protocol::VIDEOS => {
            (site.input.as_ref()).map(|d| kinds_under(d.path(), &pixelago_protocol::VIDEO_FILES))
        }
        "output" => site.output.as_ref().map(Folder::path).map(|d| {
            // newest first (the gallery's order)
            let mut v: Vec<(std::time::SystemTime, String)> = pictures_under(d)
                .into_iter()
                .map(|n| {
                    (
                        std::fs::metadata(d.join(&n))
                            .and_then(|m| m.modified())
                            .unwrap_or(std::time::UNIX_EPOCH),
                        n,
                    )
                })
                .collect();
            v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            v.into_iter().map(|(_, n)| n).collect()
        }),
        "graphs" => site.graphs.as_ref().map(Folder::path).map(|d| {
            files_under(d, d, "json")
                .into_iter()
                // (a file whose name starts with a dot is the engine's own, as the variables library: not a graph)
                .filter(|n| !n.rsplit('/').next().unwrap_or_default().starts_with('.'))
                .map(|n| n.trim_end_matches(".json").to_string())
                .collect()
        }),
        f if MODEL_FOLDERS.contains(&f) => site
            .models
            .as_ref()
            .map(|m| files_under(m.path(), &m.path().join(f), "safetensors")),
        _ => {
            return ServerMsg::Error {
                code: Some(pixelago_protocol::code::NO_FOLDER.into()),
                message: format!(
                    "no folder {folder:?}: the folders are input, sounds, videos, output, graphs, {}",
                    MODEL_FOLDERS.join(", ")
                ),
            };
        }
    };
    // each model's family, from its header (remembered until the file changes)
    let families = match (crate::formats::Part::from_folder(folder), site.models.as_ref(), &names) {
        (Some(part), Some(m), Some(names)) => names
            .iter()
            .map(|n| Some(crate::formats::family_of(m, part, n)))
            .collect(),
        _ => vec![],
    };
    match names {
        Some(names) => ServerMsg::Files {
            folder: folder.to_string(),
            names,
            families,
        },
        None => ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: format!("this server has no {folder} folder"),
        },
    }
}

/// A graph's name: its path in the graphs folder without `.json` (folders before it, `/` between); each part letters,
/// digits, spaces, `-`, `_` and `.`, not starting with `.`, at most 100 characters, and not a name Windows keeps for a
/// device (`CON`, `NUL`...: refused on every system, so a graphs folder can be copied to Windows).
fn graph_name(name: &str) -> bool {
    crate::files::graph_path(name)
}

/// Why a request is refused: the error's code, if it has one, and its words.
type Refusal = (Option<&'static str>, String);

/// The answer to `get_image`: the message and the PNG.
fn get_image(site: &Site, folder: &str, name: &str, max: u32) -> std::result::Result<(ServerMsg, Vec<u8>), Refusal> {
    let plain = |message: String| (None, message);
    let dir = match folder {
        "input" => site.input.as_ref(),
        "output" => site.output.as_ref(),
        _ => {
            return Err(plain(format!(
                "no image folder {folder:?}: the image folders are input and output"
            )));
        }
    }
    .ok_or_else(|| plain(format!("this server has no {folder} folder")))?;
    let path = dir
        .file(name)
        .map_err(|_| plain(format!("{name:?} is not a file name in a folder")))?;
    let cannot = |e: &dyn std::fmt::Display| plain(format!("{folder}/{name}: {e}"));
    // (a video: the picture it carries to be shown in its place, never the whole file read)
    let (bytes, own) = if pixelago_protocol::file_kind(name) == Some("video") {
        let mut f = std::io::BufReader::new(std::fs::File::open(path).map_err(|e| cannot(&e))?);
        let (jpeg, size) = crate::video::read_poster(&mut f).ok_or_else(|| {
            let code = pixelago_protocol::code::NO_PICTURE;
            (Some(code), format!("{folder}/{name} has no picture of itself inside"))
        })?;
        (jpeg, Some(size))
    } else {
        (std::fs::read(path).map_err(|e| cannot(&e))?, None)
    };
    let (rgb, alpha, w, h) = crate::picture::read_rgba(&bytes).map_err(|e| cannot(&e.why()))?;
    // (any other kind is sent as a PNG, upright: the frontend shows what Load image reads)
    let not_png = crate::picture::Kind::of(&bytes) != Some(crate::picture::Kind::Png);
    let full = own.or(Some([w, h]));
    let (png, w, h) = if max > 0 && (w > max || h > max) {
        // (a picture with an alpha keeps it, small)
        let (px, ch) = match alpha {
            Some(a) => (
                rgb.chunks(3)
                    .zip(&a)
                    .flat_map(|(c, &al)| [c[0], c[1], c[2], al])
                    .collect(),
                4,
            ),
            None => (rgb, 3),
        };
        let (small, sw, sh) = crate::png::shrink(&px, ch, w, h, max);
        (
            crate::png::encode_text(&small, ch, sw, sh, &[]).map_err(|e| plain(e.to_string()))?,
            sw,
            sh,
        )
    } else if not_png {
        let png = match &alpha {
            Some(a) => {
                let px: Vec<u8> = rgb
                    .chunks(3)
                    .zip(a)
                    .flat_map(|(c, &al)| [c[0], c[1], c[2], al])
                    .collect();
                crate::png::encode_text(&px, 4, w, h, &[])
            }
            None => crate::png::encode_rgb(&rgb, w, h),
        };
        (png.map_err(|e| plain(e.to_string()))?, w, h)
    } else {
        (bytes, w, h)
    };
    let m = ServerMsg::ImageData {
        folder: folder.into(),
        name: name.into(),
        max,
        w,
        h,
        bytes: png.len() as u64,
        full,
    };
    Ok((m, png))
}

fn save_graph(site: &Site, name: &str, graph: &serde_json::Value) -> ServerMsg {
    let Some(dir) = site.graphs.as_ref() else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: "this server has no graphs folder".into(),
        };
    };
    if !graph_name(name) {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::BAD_NAME.into()),
            message: format!(
                "{name:?}: a workflow's name has letters, digits, spaces, - _ and . (not first), and is not a name Windows keeps (CON, NUL, COM1...)"
            ),
        };
    }
    // (a graph's name is plain, so these are files in the folder)
    // (written beside it, hidden, then moved over it)
    let (folder, base) = name.rsplit_once('/').map_or(("", name), |(d, b)| (d, b));
    let tmp_name = if folder.is_empty() {
        format!(".{base}.json.part")
    } else {
        format!("{folder}/.{base}.json.part")
    };
    let (Ok(path), Ok(tmp)) = (dir.file(&format!("{name}.json")), dir.file(&tmp_name)) else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::BAD_NAME.into()),
            message: format!("{name:?} is not a workflow's name"),
        };
    };
    let text = serde_json::to_string_pretty(graph).expect("a JSON value serializes");
    match std::fs::create_dir_all(path.parent().unwrap_or(dir.path()))
        .and_then(|_| std::fs::write(&tmp, text))
        .and_then(|_| std::fs::rename(&tmp, &path))
    {
        Ok(()) => ServerMsg::Saved { name: name.into() },
        Err(e) => ServerMsg::Error {
            code: None,
            message: format!("saving {name}: {e}"),
        },
    }
}

/// The variables library's file: hidden in the graphs folder (a graph's name never starts with a dot, and the graphs'
/// list leaves such files out).
const VARIABLES_FILE: &str = ".variables.json";

/// The variables library as kept: `Variables`, `null` before any was saved.
fn load_variables(site: &Site) -> ServerMsg {
    let Some(dir) = site.graphs.as_ref() else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: "this server has no graphs folder, where the variables are kept".into(),
        };
    };
    let Ok(path) = dir.file(VARIABLES_FILE) else {
        return ServerMsg::Error {
            code: None,
            message: "the variables file is outside the graphs folder".into(),
        };
    };
    match std::fs::read_to_string(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => ServerMsg::Variables {
            library: serde_json::Value::Null,
        },
        Err(e) => ServerMsg::Error {
            code: None,
            message: format!("variables: {e}"),
        },
        Ok(t) => match serde_json::from_str(&t) {
            Ok(library) => ServerMsg::Variables { library },
            Err(e) => ServerMsg::Error {
                code: None,
                message: format!("variables: {e}"),
            },
        },
    }
}

/// Keeps the variables library (written beside, then moved over the old, so a reader never sees half of it).
fn save_variables(site: &Site, library: &serde_json::Value) -> std::result::Result<(), String> {
    let dir = site
        .graphs
        .as_ref()
        .ok_or("this server has no graphs folder, where the variables are kept")?;
    let (Ok(path), Ok(tmp)) = (dir.file(VARIABLES_FILE), dir.file(".variables.json.part")) else {
        return Err("the variables file is outside the graphs folder".into());
    };
    let text = serde_json::to_string_pretty(library).expect("a JSON value serializes");
    std::fs::create_dir_all(dir.path())
        .and_then(|_| std::fs::write(&tmp, text))
        .and_then(|_| std::fs::rename(&tmp, &path))
        .map_err(|e| format!("saving the variables: {e}"))
}

fn load_graph(site: &Site, name: &str) -> ServerMsg {
    let Some(dir) = site.graphs.as_ref() else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: "this server has no graphs folder".into(),
        };
    };
    if !graph_name(name) {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::BAD_NAME.into()),
            message: format!("{name:?} is not a workflow's name"),
        };
    }
    match dir
        .file(&format!("{name}.json"))
        .and_then(|p| Ok(std::fs::read_to_string(p)?))
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
    {
        Ok(graph) => ServerMsg::GraphFile {
            name: name.into(),
            graph,
        },
        Err(e) => ServerMsg::Error {
            code: None,
            message: format!("workflow {name}: {e}"),
        },
    }
}

/// 64-bit FNV-1a of `b` (an upload's name: equal images share a file).
fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, x| {
        (h ^ *x as u64).wrapping_mul(0x100000001b3)
    })
}

/// (protocol 17) A piece of a put, as its message announced it.
struct Piece {
    root: String,
    path: String,
    size: u64,
    offset: u64,
    bytes: u64,
    sha256: String,
}

/// (protocol 17) A put started or stopped: where it has come to.
fn put_msg(site: &Site, m: ClientMsg) -> ServerMsg {
    let r = match m {
        ClientMsg::PutFile { root, path, size, ends } => root_of(site, &root).and_then(|(r, dir)| {
            let (path, offset, done) = match &ends {
                None => {
                    let offset = crate::files::put_start(r, &dir, &path, size)?;
                    (path, offset, false)
                }
                Some(ends) => crate::files::put_beside(r, &dir, &path, size, ends)?,
            };
            Ok(ServerMsg::PutAt {
                root,
                path,
                offset,
                size,
                done,
            })
        }),
        ClientMsg::CancelPut { root, path, forget } => root_of(site, &root).and_then(|(r, dir)| {
            let offset = crate::files::put_stop(r, &dir, &path, forget)?;
            Ok(ServerMsg::PutAt {
                root,
                path,
                offset,
                size: 0,
                done: false,
            })
        }),
        _ => Err("not a put".into()),
    };
    r.unwrap_or_else(|message| ServerMsg::Error { code: None, message })
}

/// (protocol 17) A piece of a put kept: where the put has come to, and the root changed once it is whole and in place.
fn put_piece(site: &Site, p: Piece, bytes: &[u8]) -> (ServerMsg, Option<Root>) {
    let r = root_of(site, &p.root).and_then(|(r, dir)| {
        let (offset, done) = crate::files::put_piece(r, &dir, &p.path, p.size, p.offset, bytes, &p.sha256)?;
        Ok((r, offset, done))
    });
    match r {
        Ok((r, offset, done)) => (
            ServerMsg::PutAt {
                root: p.root,
                path: p.path,
                offset,
                size: p.size,
                done,
            },
            done.then_some(r),
        ),
        Err(message) => (ServerMsg::Error { code: None, message }, None),
    }
}

/// The largest upload taken.
pub const MAX_UPLOAD: u64 = 64 << 20;

/// The largest WebSocket frame (and message) taken: an upload of `MAX_UPLOAD` bytes in one frame.
const MAX_FRAME: usize = MAX_UPLOAD as usize;

/// The extension of an image, a sound or a video, by its content; what it seems to be and why it is not read, if this
/// engine does not read it.
fn readable(bytes: &[u8]) -> std::result::Result<&'static str, (&'static str, Error)> {
    let sound = crate::sound::kind(bytes);
    let (read, what) = if sound == Some("mp4") {
        // (there for its pictures or its sound: the node that takes it says what it lacks)
        let pictures = crate::video::demux::track(&mut std::io::Cursor::new(bytes)).map(|_| ());
        let read = pictures.or_else(|why| crate::sound::check(bytes.to_vec()).map_err(|_| Error::Shape(why)));
        (read, "a video")
    } else if sound.is_some() {
        (crate::sound::check(bytes.to_vec()), "a sound")
    } else {
        (crate::picture::read_rgba(bytes).map(|_| ()), "an image")
    };
    read.map_err(|e| (what, e))?;
    Ok(sound.unwrap_or_else(|| crate::picture::Kind::of(bytes).map_or("png", crate::picture::Kind::ext)))
}

/// An upload that is not what this engine reads.
fn unreadable(name: &str, (what, e): (&str, Error)) -> ServerMsg {
    ServerMsg::Error {
        code: Some(pixelago_protocol::code::UNREADABLE_FILE.into()),
        message: format!("upload {name}: not {what} this engine reads: {}", e.why()),
    }
}

/// Keeps an uploaded image, sound or video in the folder `to` of the input folder under its own name.
fn keep_upload(site: &Site, to: &str, name: String, bytes: &[u8]) -> ServerMsg {
    let Some(dir) = site.input.as_ref() else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: "this server has no input folder".into(),
        };
    };
    // (a file of a kind no node reads yet is kept as it is)
    let read = pixelago_protocol::file_kind(&name) == Some("image") || pixelago_protocol::is_sound_file(&name);
    if read && let Err(e) = readable(bytes) {
        return unreadable(&name, e);
    }
    match crate::files::keep_upload(dir, to, &name, bytes) {
        Ok(file) => ServerMsg::Uploaded { name, file },
        Err(e) => ServerMsg::Error {
            code: None,
            message: format!("upload {name}: {e}"),
        },
    }
}

/// Keeps an uploaded image, sound or video under the input folder (uploads/<hash>.png); answers `uploaded` or an error.
fn store_upload(site: &Site, name: String, bytes: &[u8]) -> ServerMsg {
    let Some(input) = site.input.as_ref() else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_FOLDER.into()),
            message: "this server has no input folder".into(),
        };
    };
    // (by its content: the name is the client's, for its own records)
    let ext = match readable(bytes) {
        Ok(ext) => ext,
        Err(e) => return unreadable(&name, e),
    };
    let file = format!("uploads/{:016x}.{ext}", fnv64(bytes));
    let (Ok(path), Ok(tmp)) = (input.file(&file), input.file(&format!("{file}.part"))) else {
        return ServerMsg::Error {
            code: Some(pixelago_protocol::code::BAD_NAME.into()),
            message: format!("upload {name}: no place for it in the input folder"),
        };
    };
    if !path.exists() {
        let r = std::fs::create_dir_all(input.path().join("uploads"))
            .and_then(|_| std::fs::write(&tmp, bytes))
            .and_then(|_| std::fs::rename(&tmp, &path));
        if let Err(e) = r {
            return ServerMsg::Error {
                code: None,
                message: format!("upload {name}: {e}"),
            };
        }
    }
    ServerMsg::Uploaded { name, file }
}

/// A stream with the bytes already read from it put back in front.
struct Replay<S> {
    head: Vec<u8>,
    at: usize,
    stream: S,
}

impl<S: AsyncRead + Unpin> AsyncRead for Replay<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        if self.at < self.head.len() {
            let n = buf.remaining().min(self.head.len() - self.at);
            buf.put_slice(&self.head[self.at..self.at + n]);
            self.at += n;
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Replay<S> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, b: &[u8]) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, b)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

/// The longest a client may take over its TLS handshake, and over its request's headers.
const OPENING: Duration = Duration::from_secs(10);

/// The longest a request's headers may be.
const MAX_HEAD: usize = 64 << 10;

/// Reads a request's headers (and whatever came with them). None: the client left, was too slow, or sent too much.
async fn read_head<S: AsyncRead + Unpin>(stream: &mut S) -> Option<Vec<u8>> {
    let read = async {
        let mut head = Vec::with_capacity(4096);
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            if head.len() >= MAX_HEAD || stream.read_buf(&mut head).await.ok()? == 0 {
                return None;
            }
        }
        Some(head)
    };
    tokio::time::timeout(OPENING, read).await.ok()?
}

/// What a browser is shown without a web folder: that the engine is running, and how to use it.
const PAGE: &str = include_str!("running.html");

/// Answers a plain HTTP request (not a WebSocket upgrade; `head`, read from `stream`) on the same port: with a web folder (the frontend's
/// browser build), its files, `/` being its index.html; without one, `PAGE` at `/`. 404 otherwise. Returns whether it
/// did (and the connection is done).
async fn plain_http<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    head: &[u8],
    web: Option<&std::path::Path>,
) -> bool {
    let raw = String::from_utf8_lossy(head);
    if raw.to_ascii_lowercase().contains("upgrade: websocket") {
        return false;
    }
    // the path as sent (case kept), without a query
    let path = raw
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();
    let (status, ctype, body): (&str, &str, Vec<u8>) = match (web, path.as_str()) {
        (None, "/" | "/index.html") => ("200 OK", "text/html; charset=utf-8", PAGE.as_bytes().to_vec()),
        (Some(dir), p) if !p.contains("..") && !p.contains('\\') && !p.contains(':') => {
            let rel = if p == "/" {
                "index.html"
            } else {
                p.trim_start_matches('/')
            };
            match std::fs::read(dir.join(rel)) {
                Ok(b) => {
                    let t = match rel.rsplit('.').next() {
                        Some("html") => "text/html; charset=utf-8",
                        Some("js" | "mjs") => "text/javascript",
                        Some("wasm") => "application/wasm",
                        Some("css") => "text/css",
                        Some("png") => "image/png",
                        Some("jpg" | "jpeg") => "image/jpeg",
                        Some("webp") => "image/webp",
                        Some("tif" | "tiff") => "image/tiff",
                        Some("gif") => "image/gif",
                        Some("bmp") => "image/bmp",
                        Some("mp4") => "video/mp4",
                        _ => "application/octet-stream",
                    };
                    ("200 OK", t, b)
                }
                Err(_) => ("404 Not Found", "text/plain", b"not found".to_vec()),
            }
        }
        _ => ("404 Not Found", "text/plain", b"not found".to_vec()),
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes()).await;
    let _ = stream.write_all(&body).await;
    let _ = stream.shutdown().await;
    true
}

/// Whether a WebSocket handshake may go on. Browsers send the page's `Origin`; other clients (the native app, tests)
/// send none and may connect. A page may connect only from the engine's own address (the browser build it serves),
/// so another site open in the browser cannot queue jobs or read images. Listening on a loopback address, the page's
/// host must be a local name too: a site whose name is made to point at 127.0.0.1 (DNS rebinding) is refused.
fn origin_allowed(origin: Option<&str>, host: Option<&str>, loopback: bool) -> bool {
    let Some(origin) = origin else { return true };
    let Some(host) = host else { return false };
    let Some(authority) = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
    else {
        return false;
    };
    if !authority.eq_ignore_ascii_case(host) {
        return false;
    }
    if !loopback {
        return true;
    }
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(n, _)| n),
    }
    .to_ascii_lowercase();
    name == "localhost"
        || name.ends_with(".localhost")
        || name.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Takes a connection: over TLS when the engine has a certificate. Without TLS then only from this machine, where
/// nothing crosses a network and the certificate's name is another.
async fn accept(s: Arc<Shared>, conn: u64, mut stream: TcpStream) {
    let at = Place {
        loopback: stream.local_addr().is_ok_and(|a| a.ip().is_loopback()),
        // (an IPv4 address seen through an IPv6 socket, ::ffff:127.0.0.1, is this machine too)
        from_here: stream.peer_addr().is_ok_and(|a| a.ip().to_canonical().is_loopback()),
    };
    let Some(tls) = s.site.tls.clone() else {
        return connection(s, conn, stream, at).await;
    };
    let mut first = [0u8; 1];
    let Ok(Ok(1)) = tokio::time::timeout(OPENING, stream.peek(&mut first)).await else {
        return;
    };
    // (a TLS connection starts with a handshake record: 22)
    if first[0] == 22 {
        if let Ok(Ok(stream)) = tokio::time::timeout(OPENING, tls.acceptor().accept(stream)).await {
            connection(s, conn, stream, at).await
        }
    } else if at.from_here {
        connection(s, conn, stream, at).await
    } else if read_head(&mut stream).await.is_some() {
        let body = "This engine uses TLS: open it with https:// (or connect with wss://).\n";
        let _ = stream
            .write_all(
                format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .await;
        let _ = stream.shutdown().await;
    }
}

/// Where a connection comes from: to a loopback address, and from this machine.
#[derive(Clone, Copy)]
struct Place {
    loopback: bool,
    from_here: bool,
}

async fn connection<S>(s: Arc<Shared>, conn: u64, mut stream: S, at: Place)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let Some(head) = read_head(&mut stream).await else {
        return;
    };
    if plain_http(&mut stream, &head, s.site.web.as_deref()).await {
        return;
    }
    let stream = Replay { head, at: 0, stream };
    // (heard from before the token is checked, so none replaced meanwhile is missed)
    let mut replaced = s.replaced.subscribe();
    // a web page's name need not be this machine's when the token is needed anyway
    let loopback = at.loopback && !s.site.require_token;
    // passed on by a proxy: from this machine, but not from someone at it
    let passed_on = AtomicBool::new(false);
    // (the answer's type is the library's)
    #[allow(clippy::result_large_err)]
    let check = |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                 resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
        let header = |name: &str| req.headers().get(name).and_then(|v| v.to_str().ok());
        if ["forwarded", "x-forwarded-for", "x-real-ip", "via"]
            .iter()
            .any(|h| req.headers().contains_key(*h))
        {
            passed_on.store(true, Ordering::Relaxed);
        }
        if origin_allowed(header("origin"), header("host"), loopback) {
            Ok(resp)
        } else {
            crate::elog!(
                "pixelago-server: refused a connection from a web page at {}",
                header("origin").unwrap_or("?")
            );
            let mut no = tokio_tungstenite::tungstenite::handshake::server::ErrorResponse::new(Some(
                "this engine only answers pages it serves".into(),
            ));
            *no.status_mut() = tokio_tungstenite::tungstenite::http::StatusCode::FORBIDDEN;
            Err(no)
        }
    };
    // (a frame as large as the largest upload: the library's own limit, 16 MiB, would end the connection of a client
    // that sent a larger image, with no answer)
    let limits = tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default()
        .max_frame_size(Some(MAX_FRAME))
        .max_message_size(Some(MAX_FRAME));
    let Ok(ws) = tokio_tungstenite::accept_hdr_async_with_config(stream, check, Some(limits)).await else {
        return;
    };
    // a connection from this machine may do anything; any other once it shows the token (protocol 19; before, only
    // changing files needed it)
    let from_here = at.from_here && !s.site.require_token && !passed_on.load(Ordering::Relaxed);
    let mut access = Access {
        write: from_here,
        local: from_here,
    };
    let (mut sink, mut source) = ws.split();
    let (to, mut from) = unbounded_channel::<Message>();
    let mut writer = tokio::spawn(async move {
        while let Some(m) = from.recv().await {
            let last = matches!(m, Message::Close(_));
            if sink.send(m).await.is_err() || last {
                break;
            }
        }
    });
    let _ = to.send(Message::text(s.hello.clone()));
    // an upload waiting for its bytes: (name, length, its message's id)
    let mut upload: Option<(String, u64, Option<String>, Option<u64>)> = None;
    // (protocol 17) a piece of a put waiting for its bytes, and its message's id
    let mut piece: Option<(Piece, Option<u64>)> = None;
    let mut cut = false;
    loop {
        let m = tokio::select! {
            biased;
            _ = replaced.changed(), if !access.local => {
                cut = true;
                break;
            }
            m = source.next() => match m {
                Some(Ok(m)) => m,
                _ => break,
            },
        };
        // (the answer, and the id of the message it answers)
        let (re, reply) = match m {
            Message::Text(t) => {
                let (re, msg) = match serde_json::from_str::<Request>(&t) {
                    Ok(r) => (r.id, Ok(r.msg)),
                    Err(e) => (id_of(&t), Err(e)),
                };
                let reply = match msg {
                    // from another machine, nothing but the token until it is shown (a job, a file read, a saved
                    // workflow: all of it is the engine owner's)
                    Ok(m) if !access.write && !matches!(m, ClientMsg::Access { .. }) => no_access(),
                    Ok(ClientMsg::Submit { graph, label }) => {
                        let id = {
                            let mut n = s.next_job.lock().unwrap();
                            *n += 1;
                            *n
                        };
                        s.q.push(Job {
                            id,
                            conn,
                            graph,
                            chat: None,
                            to: to.clone(),
                            label,
                            submitted: now_ms(),
                            re,
                            starts: 0,
                        });
                        continue;
                    }
                    Ok(ClientMsg::Cancel { job }) => {
                        s.q.cancel(job, &to, re);
                        continue;
                    }
                    Ok(ClientMsg::PauseQueue { paused }) => {
                        s.q.pause(conn, paused, &to, re);
                        continue;
                    }
                    Ok(ClientMsg::WatchQueue) => {
                        s.q.watch(conn, &to, re);
                        continue;
                    }
                    Ok(ClientMsg::WatchCache) => {
                        s.q.watch_cache(conn, &to, re);
                        continue;
                    }
                    Ok(ClientMsg::WatchLog) => {
                        watch_log(&to, re);
                        continue;
                    }
                    Ok(ClientMsg::FreeMemory) => {
                        s.q.free_memory(&to, re);
                        continue;
                    }
                    Ok(ClientMsg::MemorySettings {
                        idle_unload,
                        release_text_encoders,
                    }) => {
                        s.q.memory_settings(idle_unload, release_text_encoders);
                        continue;
                    }
                    Ok(ClientMsg::WatchSystem) => {
                        s.q.system.lock().unwrap().insert(conn, to.clone());
                        continue;
                    }
                    Ok(ClientMsg::MoveJob { job, to: at }) => {
                        s.q.move_job(conn, job, at, &to, re);
                        continue;
                    }
                    Ok(ClientMsg::ListHistory) => s.q.list_history(),
                    Ok(ClientMsg::GetRun { job }) => s.q.get_run(job),
                    Ok(ClientMsg::ListFiles { folder }) => {
                        let site = s.site.clone();
                        tokio::task::spawn_blocking(move || list_files(&site, &folder))
                            .await
                            .unwrap_or_else(|e| ServerMsg::Error {
                                code: None,
                                message: e.to_string(),
                            })
                    }
                    Ok(ClientMsg::Upload { name, bytes, .. }) if bytes > MAX_UPLOAD => ServerMsg::Error {
                        code: Some(pixelago_protocol::code::TOO_BIG.into()),
                        message: format!("upload {name}: {bytes} bytes; the most taken is {MAX_UPLOAD}"),
                    },
                    Ok(ClientMsg::Upload { name, bytes, to }) => {
                        upload = Some((name, bytes, to, re));
                        continue;
                    }
                    Ok(ClientMsg::PutChunk {
                        root,
                        path,
                        size,
                        offset,
                        bytes,
                        sha256,
                    }) => {
                        piece = Some((
                            Piece {
                                root,
                                path,
                                size,
                                offset,
                                bytes,
                                sha256,
                            },
                            re,
                        ));
                        continue;
                    }
                    Ok(m @ (ClientMsg::PutFile { .. } | ClientMsg::CancelPut { .. })) => {
                        if access.write {
                            let _held = s.files.lock.lock().await;
                            let site = s.site.clone();
                            tokio::task::spawn_blocking(move || put_msg(&site, m))
                                .await
                                .unwrap_or_else(|e| ServerMsg::Error {
                                    code: None,
                                    message: e.to_string(),
                                })
                        } else {
                            no_write()
                        }
                    }
                    Ok(ClientMsg::GetFile { root, path, offset }) => {
                        let site = s.site.clone();
                        let r = tokio::task::spawn_blocking(move || {
                            let (r, dir) = root_of(&site, &root)?;
                            let (size, bytes) = crate::files::get_piece(r, &dir, &path, offset)?;
                            let m = ServerMsg::FileData {
                                root,
                                path,
                                size,
                                offset,
                                bytes: bytes.len() as u64,
                            };
                            Ok::<_, String>((m, bytes))
                        })
                        .await
                        .unwrap_or_else(|e| Err(e.to_string()));
                        match r {
                            Ok((m, bytes)) => {
                                let _ = to.send(answer(re, m));
                                let _ = to.send(Message::binary(bytes));
                                continue;
                            }
                            Err(message) => ServerMsg::Error { code: None, message },
                        }
                    }
                    Ok(ClientMsg::GetImage { folder, name, max }) => {
                        let site = s.site.clone();
                        let r = tokio::task::spawn_blocking(move || get_image(&site, &folder, &name, max))
                            .await
                            .unwrap_or_else(|e| Err((None, e.to_string())));
                        match r {
                            Ok((m, png)) => {
                                let _ = to.send(answer(re, m));
                                let _ = to.send(Message::binary(png));
                                continue;
                            }
                            Err((code, message)) => ServerMsg::Error {
                                code: code.map(Into::into),
                                message,
                            },
                        }
                    }
                    Ok(ClientMsg::SaveGraph { name, graph }) => {
                        let site = s.site.clone();
                        tokio::task::spawn_blocking(move || save_graph(&site, &name, &graph))
                            .await
                            .unwrap_or_else(|e| ServerMsg::Error {
                                code: None,
                                message: e.to_string(),
                            })
                    }
                    Ok(ClientMsg::WatchVariables) => {
                        let _held = s.vars_lock.lock().await;
                        let site = s.site.clone();
                        let m = tokio::task::spawn_blocking(move || load_variables(&site))
                            .await
                            .unwrap_or_else(|e| ServerMsg::Error {
                                code: None,
                                message: e.to_string(),
                            });
                        if matches!(m, ServerMsg::Variables { .. }) {
                            s.vars_watchers.lock().unwrap().insert(conn, to.clone());
                        }
                        m
                    }
                    Ok(ClientMsg::SaveVariables { library }) => {
                        let _held = s.vars_lock.lock().await;
                        let site = s.site.clone();
                        let kept = library.clone();
                        let r = tokio::task::spawn_blocking(move || save_variables(&site, &library))
                            .await
                            .unwrap_or_else(|e| Err(e.to_string()));
                        match r {
                            Ok(()) => {
                                let m = ServerMsg::Variables { library: kept };
                                for (c, w) in s.vars_watchers.lock().unwrap().iter() {
                                    if *c != conn {
                                        let _ = w.send(text(m.clone()));
                                    }
                                }
                                m
                            }
                            Err(message) => ServerMsg::Error { code: None, message },
                        }
                    }
                    Ok(ClientMsg::Access { token }) => {
                        if let Some(t) = &*s.token.lock().unwrap()
                            && !token.is_empty()
                            && crate::access::same_token(&token, t)
                        {
                            access.write = true;
                        }
                        ServerMsg::Access {
                            write: access.write,
                            local: access.local,
                            renew: access.local && s.site.token_file.is_some(),
                        }
                    }
                    Ok(ClientMsg::NewToken) if !access.local => ServerMsg::Error {
                        code: Some(pixelago_protocol::code::NO_ACCESS.into()),
                        message: "only an app on the engine's own machine can replace its access token".into(),
                    },
                    Ok(ClientMsg::NewToken) => match new_token(&s) {
                        Ok(token) => ServerMsg::Token { token },
                        Err(message) => ServerMsg::Error { code: None, message },
                    },
                    Ok(ClientMsg::WatchFolder { root }) => match root_of(&s.site, &root) {
                        Err(message) => ServerMsg::Error { code: None, message },
                        Ok((r, dir)) => {
                            s.files
                                .folder_watchers
                                .lock()
                                .unwrap()
                                .entry(r)
                                .or_default()
                                .insert(conn, to.clone());
                            let site = s.site.clone();
                            let (entries, free) = tokio::task::spawn_blocking(move || {
                                (list_root(&site, r, &dir), crate::files::free_space(dir.path()))
                            })
                            .await
                            .unwrap_or_default();
                            ServerMsg::Folder { root, entries, free }
                        }
                    },
                    Ok(ClientMsg::ModelUses) => {
                        let site = s.site.clone();
                        tokio::task::spawn_blocking(move || ServerMsg::ModelUses {
                            uses: site.graphs.as_ref().map(crate::files::model_uses).unwrap_or_default(),
                        })
                        .await
                        .unwrap_or_else(|e| ServerMsg::Error {
                            code: None,
                            message: e.to_string(),
                        })
                    }
                    Ok(ClientMsg::WatchFetches) => s.fetcher.watch(conn, to.clone()),
                    Ok(ClientMsg::Fetch {
                        path,
                        url,
                        size,
                        sha256,
                    }) => {
                        if access.write {
                            let f = s.fetcher.clone();
                            let asker = crate::fetch::Asker {
                                conn,
                                to: to.clone(),
                                re,
                            };
                            match tokio::task::spawn_blocking(move || f.add(&path, &url, size, sha256, asker))
                                .await
                                .unwrap_or_else(|e| Err(e.to_string()))
                            {
                                Ok(()) => continue,
                                Err(message) => ServerMsg::Error { code: None, message },
                            }
                        } else {
                            no_write()
                        }
                    }
                    Ok(ClientMsg::StopFetch { path, forget }) => {
                        if access.write {
                            let asker = crate::fetch::Asker {
                                conn,
                                to: to.clone(),
                                re,
                            };
                            s.fetcher.stop(&path, forget, asker);
                            continue;
                        } else {
                            no_write()
                        }
                    }
                    Ok(ClientMsg::WatchTrash) => {
                        s.files.trash_watchers.lock().unwrap().insert(conn, to.clone());
                        let s2 = s.clone();
                        tokio::task::spawn_blocking(move || s2.files.trash(&s2.site))
                            .await
                            .unwrap_or_else(|e| ServerMsg::Error {
                                code: None,
                                message: e.to_string(),
                            })
                    }
                    Ok(
                        m @ (ClientMsg::MoveFiles { .. }
                        | ClientMsg::RenameFile { .. }
                        | ClientMsg::NewFolder { .. }
                        | ClientMsg::DuplicateFile { .. }
                        | ClientMsg::CopyFiles { .. }
                        | ClientMsg::DeleteFiles { .. }
                        | ClientMsg::RestoreTrash { .. }
                        | ClientMsg::EmptyTrash { .. }
                        | ClientMsg::SetFileSettings { .. }),
                    ) => change_files(&s, conn, access, m).await,
                    Ok(ClientMsg::LoadGraph { name }) => {
                        let site = s.site.clone();
                        tokio::task::spawn_blocking(move || load_graph(&site, &name))
                            .await
                            .unwrap_or_else(|e| ServerMsg::Error {
                                code: None,
                                message: e.to_string(),
                            })
                    }
                    Ok(ClientMsg::Chat {
                        model,
                        messages,
                        tools,
                        options,
                        label,
                    }) => {
                        let id = {
                            let mut n = s.next_job.lock().unwrap();
                            *n += 1;
                            *n
                        };
                        s.q.push(Job {
                            id,
                            conn,
                            graph: Graph::default(),
                            chat: Some(Box::new(ChatRequest {
                                model,
                                messages,
                                tools,
                                options,
                            })),
                            to: to.clone(),
                            label: if label.is_empty() { "Chat".into() } else { label },
                            submitted: now_ms(),
                            re,
                            starts: 0,
                        });
                        continue;
                    }
                    Err(e) => ServerMsg::Error {
                        code: Some(pixelago_protocol::code::UNREADABLE_MESSAGE.into()),
                        message: format!("unreadable message: {e}"),
                    },
                };
                (re, reply)
            }
            Message::Close(_) => break,
            // (no upload or piece is announced without the token: a frame then is refused all the same)
            Message::Binary(_) if !access.write => (None, no_access()),
            Message::Binary(b) if piece.is_some() => {
                let (p, re) = piece.take().unwrap();
                if !access.write {
                    (re, no_write())
                } else if p.bytes != b.len() as u64 {
                    let message = format!("{}: {} bytes came, {} were announced", p.path, b.len(), p.bytes);
                    (re, ServerMsg::Error { code: None, message })
                } else {
                    let _held = s.files.lock.lock().await;
                    let site = s.site.clone();
                    let (m, done) = tokio::task::spawn_blocking(move || put_piece(&site, p, &b))
                        .await
                        .unwrap_or_else(|e| {
                            (
                                ServerMsg::Error {
                                    code: None,
                                    message: e.to_string(),
                                },
                                None,
                            )
                        });
                    if let Some(r) = done {
                        s.files.touched(r);
                    }
                    (re, m)
                }
            }
            Message::Binary(b) => match upload.take() {
                Some((name, n, None, re)) if n == b.len() as u64 => {
                    let site = s.site.clone();
                    let m = tokio::task::spawn_blocking(move || store_upload(&site, name, &b))
                        .await
                        .unwrap_or_else(|e| ServerMsg::Error {
                            code: None,
                            message: e.to_string(),
                        });
                    (re, m)
                }
                // (protocol 16) kept under its own name, a change of files
                Some((_, n, Some(_), re)) if n == b.len() as u64 && !access.write => (re, no_write()),
                Some((name, n, Some(to), re)) if n == b.len() as u64 => {
                    let _held = s.files.lock.lock().await;
                    let site = s.site.clone();
                    let m = tokio::task::spawn_blocking(move || keep_upload(&site, &to, name, &b))
                        .await
                        .unwrap_or_else(|e| ServerMsg::Error {
                            code: None,
                            message: e.to_string(),
                        });
                    s.files.touched(Root::Input);
                    (re, m)
                }
                Some((name, n, _, re)) => (
                    re,
                    ServerMsg::Error {
                        code: Some(pixelago_protocol::code::UNREADABLE_MESSAGE.into()),
                        message: format!("upload {name}: {} bytes came, {n} were announced", b.len()),
                    },
                ),
                None => (
                    None,
                    ServerMsg::Error {
                        code: Some(pixelago_protocol::code::UNREADABLE_MESSAGE.into()),
                        message: "a binary frame without an upload message before it".into(),
                    },
                ),
            },
            _ => continue,
        };
        let _ = to.send(answer(re, reply));
    }
    s.q.unwatch(conn);
    s.vars_watchers.lock().unwrap().remove(&conn);
    for w in s.files.folder_watchers.lock().unwrap().values_mut() {
        w.remove(&conn);
    }
    s.files.trash_watchers.lock().unwrap().remove(&conn);
    s.fetcher.unwatch(conn);
    if cut {
        // (a job or the log may still hold this connection's channel: the close ends the writer all the same, and a
        // client that does not read is not waited for)
        let _ = to.send(text(ServerMsg::Error {
            code: Some(pixelago_protocol::code::NO_ACCESS.into()),
            message: "the engine's access token was replaced: enter the new one".into(),
        }));
        let _ = to.send(Message::Close(None));
        if tokio::time::timeout(Duration::from_secs(2), &mut writer).await.is_err() {
            writer.abort();
        }
        return;
    }
    drop(to);
    let _ = writer.await;
}

/// Serves on `listener` until the process ends. `make` builds the runner on the worker thread (the executor's GPU
/// context belongs to the thread that made it); if it fails, the error is returned before any connection is taken.
pub async fn serve<R, F>(listener: TcpListener, kinds: &[Kind], site: Site, make: F) -> Result<()>
where
    R: Runner + 'static,
    F: FnOnce() -> Result<R> + Send + 'static,
{
    let q = Arc::new(Queue::new(
        site.output.as_ref().map(|o| o.path().to_path_buf()),
        site.resume,
    ));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let wq = q.clone();
    std::thread::spawn(move || match make() {
        Ok(r) => {
            let _ = ready_tx.send(Ok(()));
            worker(r, wq)
        }
        Err(e) => {
            let _ = ready_tx.send(Err(e));
        }
    });
    ready_rx.await.expect("the worker thread ended before it started")?;
    let hello = serde_json::to_string(&ServerMsg::Hello {
        protocol: PROTOCOL,
        engine: concat!("pixelago-engine ", env!("CARGO_PKG_VERSION")).to_string(),
        catalog: catalog(kinds),
    })
    .expect("the hello serializes");
    // the machine's load, once a second to those watching (sampled only while someone is)
    let sq = q.clone();
    std::thread::spawn(move || {
        let mut sampler = crate::system::Sampler::new();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let watchers: Vec<UnboundedSender<Message>> = sq.system.lock().unwrap().values().cloned().collect();
            if watchers.is_empty() {
                // (keeps the CPU counters current, so the first sample after a lull covers one second)
                sampler = crate::system::Sampler::new();
                continue;
            }
            let m = text(ServerMsg::System {
                system: sampler.sample(),
            });
            for to in watchers {
                let _ = to.send(m.clone());
            }
        }
    });
    // job numbers carry on from the history's and the queue's
    let waiting = q.w.lock().unwrap().jobs.iter().map(|j| j.id).max();
    let first = q.history.lock().unwrap().last_job().max(waiting.unwrap_or(0));
    // (protocol 16) the folders watched for changes, and the file settings
    let (dirty, listen, watchers) = watch_roots(&site);
    let settings = crate::files::load_settings(site.graphs.as_ref());
    let fetcher = crate::fetch::Fetcher::start(
        site.models.clone(),
        site.graphs.as_ref(),
        dirty.get(&Root::Models).cloned(),
    );
    let s = Arc::new(Shared {
        fetcher,
        q,
        hello,
        next_job: Mutex::new(first),
        vars_watchers: Mutex::new(HashMap::new()),
        vars_lock: tokio::sync::Mutex::new(()),
        files: Files {
            folder_watchers: Mutex::new(HashMap::new()),
            trash_watchers: Mutex::new(HashMap::new()),
            settings: Mutex::new(settings),
            dirty,
            lock: tokio::sync::Mutex::new(()),
            _watchers: Mutex::new(watchers),
        },
        token: Mutex::new(site.token.clone()),
        replaced: tokio::sync::watch::channel(()).0,
        site,
    });
    for (r, rx) in listen {
        let s2 = s.clone();
        std::thread::spawn(move || lister(s2, r, rx));
    }
    // the trash's old items deleted, now and every hour (when the settings keep things for a time)
    let s2 = s.clone();
    std::thread::spawn(move || {
        loop {
            let settings = *s2.files.settings.lock().unwrap();
            let mut gone = 0;
            for r in Root::ALL {
                if let Some(dir) = s2.site.root(r) {
                    match crate::files::expire(dir, &settings) {
                        Ok(n) => gone += n,
                        Err(e) => crate::elog_error!("pixelago-server: {e}"),
                    }
                }
            }
            if gone > 0 {
                s2.files.tell_trash(&s2.site, 0);
            }
            std::thread::sleep(Duration::from_secs(3600));
        }
    });
    let mut conn = 0u64;
    loop {
        let (stream, _) = listener.accept().await?;
        conn += 1;
        tokio::spawn(accept(s.clone(), conn, stream));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sound is kept and listed as one, and a file that only has a sound's name is refused.
    #[test]
    fn an_uploaded_sound_is_kept_and_listed() {
        let dir = std::env::temp_dir().join(format!("pixelago-sounds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let site = Site {
            input: Some(Folder::new(&dir)),
            ..Default::default()
        };
        let wav = crate::sound::tests::wav(1, 1, 8000, 16, &[0; 32]);
        let ServerMsg::Uploaded { file, .. } = store_upload(&site, "a voice.wav#1".into(), &wav) else {
            panic!("not kept");
        };
        assert!(file.starts_with("uploads/") && file.ends_with(".wav"), "{file}");
        let listed = |folder: &str| match list_files(&site, folder) {
            ServerMsg::Files { names, .. } => names,
            m => panic!("{m:?}"),
        };
        assert_eq!(listed(pixelago_protocol::SOUNDS), [file]);
        assert!(listed("input").is_empty() && listed(pixelago_protocol::VIDEOS).is_empty());
        // (a silent video)
        let ServerMsg::Uploaded { file, .. } = store_upload(&site, "a.mov#1".into(), &crate::video::test_file(b""))
        else {
            panic!("not kept");
        };
        assert_eq!(listed(pixelago_protocol::VIDEOS), [file]);
        let refused = store_upload(&site, "b.wav".into(), b"not a sound");
        assert!(matches!(refused, ServerMsg::Error { .. }), "{refused:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A video in the output folder is shown by the picture inside it, with the video's own size; one without is
    /// refused by a code of its own.
    #[test]
    fn missing_model_folders_are_made_in_a_models_folder_that_is_there() {
        let dir = std::env::temp_dir().join(format!("pixelago-model-folders-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        make_model_folders(&dir);
        assert!(!dir.exists());
        std::fs::create_dir_all(dir.join("vae")).unwrap();
        std::fs::write(dir.join("vae/a.safetensors"), b"x").unwrap();
        make_model_folders(&dir);
        assert!(MODEL_FOLDERS.iter().all(|f| dir.join(f).is_dir()));
        assert!(dir.join("vae/a.safetensors").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_videos_picture_is_got_as_an_image() {
        let dir = std::env::temp_dir().join(format!("pixelago-poster-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&[90; 40 * 20 * 3], 40, 20, image::ExtendedColorType::Rgb8)
            .unwrap();
        for (name, poster) in [("a.mp4", &jpeg[..]), ("bare.mp4", b"")] {
            std::fs::write(dir.join(name), crate::video::test_file(poster)).unwrap();
        }
        std::fs::write(dir.join("junk.webm"), b"not a video").unwrap();
        let site = Site {
            output: Some(crate::folder::Folder::new(&dir)),
            ..Default::default()
        };
        let (m, png) = get_image(&site, "output", "a.mp4", 10).unwrap();
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
        assert!(
            matches!(
                m,
                ServerMsg::ImageData {
                    w: 10,
                    h: 5,
                    full: Some([64, 32]),
                    ..
                }
            ),
            "{m:?}"
        );
        for name in ["bare.mp4", "junk.webm"] {
            let (code, _) = get_image(&site, "output", name, 10).unwrap_err();
            assert_eq!(code, Some(pixelago_protocol::code::NO_PICTURE), "{name}");
        }
        assert_eq!(get_image(&site, "output", "gone.mp4", 10).unwrap_err().0, None);
        for name in ["a.mp4", "bare.mp4", "junk.webm"] {
            std::fs::remove_file(dir.join(name)).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    fn run(job: u64) -> RunSummary {
        RunSummary {
            job,
            label: String::new(),
            submitted: 0,
            ms: 1,
            outcome: "done".into(),
            error: None,
            images: vec![],
            videos: vec![],
            files: vec![],
        }
    }

    #[test]
    fn only_the_engines_own_pages_may_connect() {
        // no Origin: not a browser (the native app)
        assert!(origin_allowed(None, Some("127.0.0.1:8190"), true));
        // the browser build the engine serves
        assert!(origin_allowed(
            Some("http://127.0.0.1:8190"),
            Some("127.0.0.1:8190"),
            true
        ));
        assert!(origin_allowed(
            Some("http://localhost:8190"),
            Some("localhost:8190"),
            true
        ));
        assert!(origin_allowed(Some("http://[::1]:8190"), Some("[::1]:8190"), true));
        // another site open in the browser
        assert!(!origin_allowed(
            Some("https://evil.example"),
            Some("127.0.0.1:8190"),
            true
        ));
        assert!(!origin_allowed(
            Some("http://127.0.0.1:9000"),
            Some("127.0.0.1:8190"),
            true
        ));
        assert!(!origin_allowed(Some("null"), Some("127.0.0.1:8190"), true));
        assert!(!origin_allowed(Some("http://127.0.0.1:8190"), None, true));
        // a site whose name was pointed at 127.0.0.1 (DNS rebinding): origin and host agree, but the name is not local
        assert!(!origin_allowed(
            Some("http://evil.example:8190"),
            Some("evil.example:8190"),
            true
        ));
        // listening on the network (chosen with --listen): the engine's own address by any name
        assert!(origin_allowed(Some("http://tj-box:8190"), Some("tj-box:8190"), false));
        assert!(!origin_allowed(Some("http://evil.example"), Some("tj-box:8190"), false));
    }

    /// An error's log line is marked (protocol 21) as the log keeps it and sends it; any other is as it was written.
    #[test]
    fn an_errors_log_line_is_marked() {
        crate::elog!("pixelago-server: test 21: started");
        crate::elog_error!("pixelago-server: test 21: failed: out of memory");
        let l = LOG.lock().unwrap();
        let ours: Vec<&String> = l.lines.iter().filter(|x| x.contains("test 21")).collect();
        assert_eq!(
            ours,
            [
                "pixelago-server: test 21: started",
                "pixelago-server: error: test 21: failed: out of memory"
            ]
        );
        assert!(!pixelago_protocol::is_error_line(ours[0]) && pixelago_protocol::is_error_line(ours[1]));
    }

    #[test]
    fn graph_names_are_plain_and_not_windows_devices() {
        for ok in ["moss t2i", "v1.2", "control_gate-2", "console"] {
            assert!(graph_name(ok), "{ok}");
        }
        assert!(graph_name("portraits/moss t2i"), "a graph may be in a folder");
        for bad in [
            "",
            ".hidden",
            "a//b",
            "a/.b",
            "../x",
            "CON",
            "nul",
            "Com3",
            "LPT1.backup",
            "aux",
            "x/CON",
        ] {
            assert!(!graph_name(bad), "{bad:?}");
        }
    }

    #[test]
    fn history_keeps_the_last_runs_across_restarts() {
        let dir = std::env::temp_dir().join(format!("pixelago-history-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.jsonl");
        let mut h = History::open(Some(path.clone()));
        assert_eq!(h.last_job(), 0);
        for j in 1..=HISTORY_KEEP as u64 + 150 {
            h.add(run(j), serde_json::json!({"nodes": []}));
        }
        assert_eq!(h.runs.len(), HISTORY_KEEP);
        // the file was rewritten once it held a fifth more, so it never grows past that
        let lines = std::fs::read_to_string(&path).unwrap().lines().count();
        assert!(
            (HISTORY_KEEP..=HISTORY_KEEP + HISTORY_KEEP / 5).contains(&lines),
            "{lines}"
        );
        // reopened: the same runs, and job numbers carry on from the last
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut f| std::io::Write::write_all(&mut f, b"not json\n"))
            .unwrap();
        let again = History::open(Some(path));
        assert_eq!(again.runs.len(), HISTORY_KEEP);
        assert_eq!(again.last_job(), HISTORY_KEEP as u64 + 150);
        assert_eq!(again.runs.front().unwrap().0.job, 151);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
