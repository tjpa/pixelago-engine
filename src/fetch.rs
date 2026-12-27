//! Model files fetched by the engine itself (protocol 18): a queue of fetches, run one at a time on a thread of its own,
//! so they go on whether or not any frontend is connected, and every connection watching sees how they go.
//!
//! A fetch goes into the hidden `.name.part` beside where the file goes (as a put does), hashed as it comes. One cut
//! short (stopped, the network gone, the engine stopped) leaves what came, and the next fetch of that file reads it
//! back and asks the server for the rest only (an HTTP Range request; a server that ignores it sends the whole file
//! again, which then starts over). The room it needs is checked before anything comes. Once whole, its size and
//! SHA-256 are checked where they were given, and that it opens as a model; only then is it renamed into place.
//!
//! Addresses are https (redirects too); plain http only to this machine. The queue (what waits and what was stopped)
//! is kept in the graphs folder as `.fetches.json`, so an engine started again carries on.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pixelago_protocol::{FetchItem, FetchState, Reply, ServerMsg};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc::UnboundedSender;
use tokio_tungstenite::tungstenite::Message;

use crate::files::{Root, free_space, make_folder_for, part_of, put_place};
use crate::folder::Folder;

/// How often a fetch's progress is told, at most.
const TELL_EVERY: Duration = Duration::from_millis(500);

/// The engine's fetches.
#[derive(Clone)]
pub struct Fetcher {
    inner: Arc<Inner>,
}

struct Inner {
    models: Option<Folder>,
    /// where the queue is kept (`.fetches.json` in the graphs folder)
    keep: Option<PathBuf>,
    st: Mutex<St>,
    wake: Condvar,
    watchers: Mutex<HashMap<u64, UnboundedSender<Message>>>,
    /// told when a file is put in place (the models folder is listed again)
    placed: Option<Mutex<std::sync::mpsc::Sender<()>>>,
}

#[derive(Default)]
struct St {
    items: Vec<FetchItem>,
    /// the running fetch's path, and what stops it
    running: Option<String>,
    stop: Arc<AtomicBool>,
    told: Option<Instant>,
}

/// Why a fetch ended without the file.
enum Why {
    Stopped,
    Failed(String),
}

impl From<String> for Why {
    fn from(s: String) -> Why {
        Why::Failed(s)
    }
}

fn message(re: Option<u64>, m: ServerMsg) -> Message {
    Message::text(serde_json::to_string(&Reply { re, msg: m }).expect("a server message serializes"))
}

/// Who asked for a change: its connection (which hears the answer, not the telling) and its message's number.
pub struct Asker {
    pub conn: u64,
    pub to: UnboundedSender<Message>,
    pub re: Option<u64>,
}

/// "12.4 GB", "249 MB".
fn size_text(b: u64) -> String {
    if b >= 1_000_000_000 {
        format!("{:.1} GB", b as f64 / 1e9)
    } else {
        format!("{:.0} MB", (b as f64 / 1e6).max(1.0))
    }
}

/// Whether `url` may be fetched: https, or plain http to this machine. Answers whether it is to this machine.
pub fn address_ok(url: &str) -> Result<bool, String> {
    if let Some(rest) = url.strip_prefix("https://") {
        return if rest.is_empty() {
            Err("the address has no host".into())
        } else {
            Ok(false)
        };
    }
    if let Some(rest) = url.strip_prefix("http://") {
        let host = rest.split(['/', '?', '#']).next().unwrap_or("");
        let host = match host.rsplit_once(':') {
            Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => h,
            _ => host,
        };
        if matches!(host, "127.0.0.1" | "localhost" | "[::1]") {
            return Ok(true);
        }
    }
    Err(format!("{url:?}: an address to fetch from starts with https://"))
}

impl Fetcher {
    /// The queue as kept in `graphs` (what was under way waits again), its thread started. `placed` is told when a
    /// file is put in place.
    pub fn start(models: Option<Folder>, graphs: Option<&Folder>, placed: Option<std::sync::mpsc::Sender<()>>) -> Self {
        let keep = graphs.map(|g| g.path().join(".fetches.json"));
        let items: Vec<FetchItem> = keep
            .as_ref()
            .and_then(|k| std::fs::read(k).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let items = items
            .into_iter()
            .map(|mut i| {
                if !matches!(i.state, FetchState::Stopped) {
                    i.state = FetchState::Waiting;
                }
                i.rate = 0;
                i
            })
            .collect();
        let inner = Arc::new(Inner {
            models,
            keep,
            st: Mutex::new(St {
                items,
                ..Default::default()
            }),
            wake: Condvar::new(),
            watchers: Mutex::new(HashMap::new()),
            placed: placed.map(Mutex::new),
        });
        let w = inner.clone();
        std::thread::spawn(move || worker(w));
        Fetcher { inner }
    }

    /// The fetches as they stand.
    pub fn list(&self) -> ServerMsg {
        ServerMsg::Fetches {
            items: self.inner.st.lock().unwrap().items.clone(),
        }
    }

    pub fn watch(&self, conn: u64, to: UnboundedSender<Message>) -> ServerMsg {
        self.inner.watchers.lock().unwrap().insert(conn, to);
        self.list()
    }

    pub fn unwatch(&self, conn: u64) {
        self.inner.watchers.lock().unwrap().remove(&conn);
    }

    /// Queues a fetch of `url` into `path` of the models folder: refused if the address, the place or the room will
    /// not do. Watchers but `not` are told.
    pub fn add(
        &self,
        path: &str,
        url: &str,
        size: Option<u64>,
        sha256: Option<String>,
        asker: Asker,
    ) -> Result<(), String> {
        address_ok(url)?;
        let dir = self.inner.models.as_ref().ok_or("the engine has no models folder")?;
        if let Some(s) = &sha256
            && (s.len() != 64 || !s.chars().all(|c| c.is_ascii_hexdigit()))
        {
            return Err(format!("{s:?} is not a SHA-256 (64 hex digits)"));
        }
        make_folder_for(Root::Models, dir, path)?;
        let at = put_place(Root::Models, dir, path)?;
        // (room first, where the size is known)
        if let Some(size) = size {
            let have = std::fs::metadata(part_of(&at)).map_or(0, |m| m.len()).min(size);
            if let Some(free) = free_space(&at)
                && free < size - have
            {
                return Err(format!(
                    "{path:?} needs {} and the disk has {} free",
                    size_text(size - have),
                    size_text(free)
                ));
            }
        }
        {
            let mut st = self.inner.st.lock().unwrap();
            if let Some(i) = st.items.iter().position(|i| i.path == path) {
                if matches!(
                    st.items[i].state,
                    FetchState::Waiting | FetchState::Resuming | FetchState::Fetching
                ) {
                    return Err(format!("{path:?} is being fetched already"));
                }
                st.items.remove(i);
            }
            st.items.push(FetchItem {
                path: path.into(),
                url: url.into(),
                size,
                sha256: sha256.map(|s| s.to_lowercase()),
                ..Default::default()
            });
        }
        self.inner.save();
        self.inner.wake.notify_all();
        self.inner.tell(Some(asker));
        Ok(())
    }

    /// Stops the fetch of `path`, or takes an ended one off the list; with `forget`, takes it off and deletes what
    /// came. Watchers but `not` are told. A path not on the list is as asked already (two frontends may each clear a file
    /// that has come): the list is the answer.
    pub fn stop(&self, path: &str, forget: bool, asker: Asker) {
        {
            let mut st = self.inner.st.lock().unwrap();
            let Some(i) = st.items.iter().position(|i| i.path == path) else {
                drop(st);
                return self.inner.tell(Some(asker));
            };
            let running = st.running.as_deref() == Some(path);
            if running {
                st.stop.store(true, Ordering::Relaxed);
            }
            let under_way = matches!(
                st.items[i].state,
                FetchState::Waiting | FetchState::Resuming | FetchState::Fetching
            );
            if forget || !under_way {
                st.items.remove(i);
            } else {
                st.items[i].state = FetchState::Stopped;
                st.items[i].rate = 0;
            }
        }
        if forget
            && let Some(dir) = &self.inner.models
            && let Ok(at) = dir.file(path)
        {
            let _ = std::fs::remove_file(part_of(&at));
        }
        self.inner.save();
        self.inner.tell(Some(asker));
    }
}

impl Inner {
    /// Keeps what waits or was stopped, to carry on after a restart.
    fn save(&self) {
        let Some(k) = &self.keep else { return };
        let kept: Vec<FetchItem> = self
            .st
            .lock()
            .unwrap()
            .items
            .iter()
            .filter(|i| !matches!(i.state, FetchState::Done | FetchState::Failed))
            .map(|i| FetchItem {
                done: 0,
                rate: 0,
                ..i.clone()
            })
            .collect();
        let tmp = k.with_extension("json.part");
        if let Ok(b) = serde_json::to_vec_pretty(&kept)
            && std::fs::write(&tmp, b).is_ok()
        {
            let _ = std::fs::rename(&tmp, k);
        }
    }

    /// Tells every watcher the fetches, and the asker its answer: under the queue's lock, so every connection hears
    /// them in the order they changed.
    fn tell(&self, asker: Option<Asker>) {
        let mut st = self.st.lock().unwrap();
        st.told = Some(Instant::now());
        let m = ServerMsg::Fetches {
            items: st.items.clone(),
        };
        let text = message(None, m.clone());
        let not = asker.as_ref().map(|a| a.conn);
        for (c, to) in self.watchers.lock().unwrap().iter() {
            if Some(*c) != not {
                let _ = to.send(text.clone());
            }
        }
        if let Some(a) = asker {
            let _ = a.to.send(message(a.re, m));
        }
        drop(st);
    }

    /// Sets the running fetch's progress; tells the watchers if a while has passed.
    fn progress(&self, path: &str, state: FetchState, done: u64, size: Option<u64>, rate: u64) {
        let due = {
            let mut st = self.st.lock().unwrap();
            let Some(i) = st.items.iter_mut().find(|i| i.path == path) else {
                return;
            };
            if i.state == FetchState::Stopped {
                return;
            }
            i.state = state;
            i.done = done;
            i.rate = rate;
            if i.size.is_none() {
                i.size = size;
            }
            st.told.is_none_or(|t| t.elapsed() >= TELL_EVERY)
        };
        if due {
            self.tell(None);
        }
    }
}

fn worker(inner: Arc<Inner>) {
    loop {
        let (item, stop) = {
            let mut st = inner.st.lock().unwrap();
            let i = loop {
                if let Some(i) = st.items.iter().position(|i| i.state == FetchState::Waiting) {
                    break i;
                }
                st = inner.wake.wait(st).unwrap();
            };
            let stop = Arc::new(AtomicBool::new(false));
            st.stop = stop.clone();
            st.running = Some(st.items[i].path.clone());
            let it = &mut st.items[i];
            it.state = FetchState::Fetching;
            it.error = None;
            it.done = 0;
            (it.clone(), stop)
        };
        inner.tell(None);
        let end = fetch_one(&inner, &item, &stop);
        {
            let mut st = inner.st.lock().unwrap();
            st.running = None;
            if let Some(i) = st.items.iter_mut().find(|i| i.path == item.path) {
                i.rate = 0;
                match &end {
                    Ok(size) => {
                        i.state = FetchState::Done;
                        i.done = *size;
                        i.size = Some(*size);
                    }
                    Err(Why::Stopped) => i.state = FetchState::Stopped,
                    Err(Why::Failed(e)) => {
                        i.state = FetchState::Failed;
                        i.error = Some(e.clone());
                    }
                }
            }
        }
        inner.save();
        inner.tell(None);
        if end.is_ok()
            && let Some(p) = &inner.placed
        {
            let _ = p.lock().unwrap().send(());
        }
    }
}

/// Bytes a second over the last few seconds.
struct Rate {
    since: Instant,
    bytes: u64,
    rate: f64,
}

impl Rate {
    fn add(&mut self, n: u64) -> u64 {
        self.bytes += n;
        let t = self.since.elapsed().as_secs_f64();
        if t >= 1.0 {
            let now = self.bytes as f64 / t;
            self.rate = if self.rate == 0.0 {
                now
            } else {
                0.6 * self.rate + 0.4 * now
            };
            self.since = Instant::now();
            self.bytes = 0;
        }
        self.rate as u64
    }
}

/// Asks for `item` from byte `have` on. Answers None when `have` is all of it: the server has nothing past there, and
/// says its size is that (an earlier fetch whose size was not known ended before its file was put in place). A server
/// that has nothing past there but another size, or tells none, is asked once more, for the whole file: what is here
/// is then written over.
fn ask(item: &FetchItem, local: bool, have: u64) -> Result<Option<ureq::http::Response<ureq::Body>>, Why> {
    let url = &item.url;
    // (a refusal is an answer too: a 416 tells the file's size)
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(!local)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into();
    let whole = || agent.get(url).call().map_err(|e| format!("{url}: {e}"));
    let mut resp = if have == 0 {
        whole()?
    } else {
        let part = agent.get(url).header("Range", format!("bytes={have}-"));
        part.call().map_err(|e| format!("{url}: {e}"))?
    };
    if have > 0 && resp.status().as_u16() == 416 {
        // ("bytes */1234")
        let total = resp
            .headers()
            .get("content-range")
            .and_then(|r| r.to_str().ok()?.trim().strip_prefix("bytes")?.trim().strip_prefix("*/"))
            .and_then(|n| n.trim().parse::<u64>().ok());
        if total == Some(have) {
            return match item.size {
                Some(want) if want != have => Err(Why::Failed(wrong_size(have, want))),
                _ => Ok(None),
            };
        }
        resp = whole()?;
    }
    let status = resp.status();
    if status.is_client_error() || status.is_server_error() {
        return Err(Why::Failed(format!(
            "{url}: {}",
            ureq::Error::StatusCode(status.as_u16())
        )));
    }
    Ok(Some(resp))
}

fn wrong_size(is: u64, want: u64) -> String {
    format!("the file at the address is {is} bytes, not the {want} expected")
}

/// Fetches `item` into its place: answers its size.
fn fetch_one(inner: &Inner, item: &FetchItem, stop: &AtomicBool) -> Result<u64, Why> {
    let local = address_ok(&item.url)?;
    let dir = inner
        .models
        .as_ref()
        .ok_or("the engine has no models folder".to_string())?;
    make_folder_for(Root::Models, dir, &item.path)?;
    let at = put_place(Root::Models, dir, &item.path)?;
    let part = part_of(&at);
    let path = item.path.as_str();
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    // what an earlier fetch left, read back
    let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
    if item.size.is_some_and(|s| have > s) {
        std::fs::remove_file(&part).map_err(|e| format!("{path:?}: {e}"))?;
        have = 0;
    }
    if have > 0 {
        let mut f = std::fs::File::open(&part).map_err(|e| format!("{path:?}: {e}"))?;
        let mut read = 0u64;
        while read < have {
            if stop.load(Ordering::Relaxed) {
                return Err(Why::Stopped);
            }
            let n = f.read(&mut buf).map_err(|e| format!("{path:?}: {e}"))?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            read += n as u64;
            inner.progress(path, FetchState::Resuming, read, item.size, 0);
        }
        have = read;
    }
    let mut size = item.size;
    if size != Some(have)
        && let Some(resp) = ask(item, local, have)?
    {
        let header = |k: &str| resp.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
        let partial = have > 0 && resp.status().as_u16() == 206;
        let length = header("content-length").and_then(|l| l.trim().parse::<u64>().ok());
        let total = if partial {
            header("content-range")
                .and_then(|r| r.rsplit('/').next()?.trim().parse::<u64>().ok())
                .or(length.map(|l| l + have))
        } else {
            length
        };
        if let (Some(want), Some(t)) = (item.size, total)
            && want != t
        {
            return Err(Why::Failed(wrong_size(t, want)));
        }
        size = size.or(total);
        let mut out = if partial {
            std::fs::OpenOptions::new().append(true).open(&part)
        } else {
            // (a server that ignores the range sends it all again)
            hash = Sha256::new();
            have = 0;
            std::fs::File::create(&part)
        }
        .map_err(|e| format!("{path:?}: {e}"))?;
        // room first
        if let Some(t) = size
            && let Some(free) = free_space(&part)
            && free < t.saturating_sub(have)
        {
            return Err(Why::Failed(format!(
                "{path:?} needs {} and the disk has {} free",
                size_text(t - have),
                size_text(free)
            )));
        }
        inner.progress(path, FetchState::Fetching, have, size, 0);
        let mut rate = Rate {
            since: Instant::now(),
            bytes: 0,
            rate: 0.0,
        };
        let mut body = resp.into_body().into_reader();
        loop {
            if stop.load(Ordering::Relaxed) {
                let _ = out.sync_all();
                return Err(Why::Stopped);
            }
            let n = body
                .read(&mut buf)
                .map_err(|e| format!("the connection broke off ({e}): what came is kept, to carry on from"))?;
            if n == 0 {
                break;
            }
            have += n as u64;
            if size.is_some_and(|s| have > s) {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err(Why::Failed("more came than the file's size".into()));
            }
            hash.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| format!("{path:?}: {e}"))?;
            let r = rate.add(n as u64);
            inner.progress(path, FetchState::Fetching, have, size, r);
        }
        out.sync_all().map_err(|e| format!("{path:?}: {e}"))?;
    }
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if size.is_some_and(|s| s != have) {
        return Err(Why::Failed(format!(
            "the connection ended after {have} bytes: what came is kept, to carry on from"
        )));
    }
    if item.sha256.as_ref().is_some_and(|s| !s.eq_ignore_ascii_case(&hex)) {
        let _ = std::fs::remove_file(&part);
        return Err(Why::Failed(
            "it did not arrive as it should (its SHA-256 is wrong): try again".into(),
        ));
    }
    if let Err(e) = crate::safetensors::Checkpoint::open(&part) {
        let _ = std::fs::remove_file(&part);
        let why = e.to_string().replace(&format!("{}: ", part.display()), "");
        let why = why.strip_prefix("checkpoint: ").unwrap_or(&why).to_string();
        return Err(Why::Failed(format!("{path:?} is not a model Pixelago reads: {why}")));
    }
    if std::fs::symlink_metadata(&at).is_ok() {
        return Err(Why::Failed(format!("{path:?} is there already")));
    }
    std::fs::rename(&part, &at).map_err(|e| format!("{path:?}: {e}"))?;
    Ok(have)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An engine started again carries on with the fetches it kept: what waited is fetched.
    #[test]
    fn a_kept_queue_carries_on() {
        use std::io::Write as _;
        let root = std::env::temp_dir().join(format!("pixelago-fetch-keep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (models, graphs) = (root.join("models"), root.join("graphs"));
        std::fs::create_dir_all(models.join("vae")).unwrap();
        std::fs::create_dir_all(&graphs).unwrap();
        let mut body = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#.to_vec();
        while !(body.len() + 8).is_multiple_of(8) {
            body.push(b' ');
        }
        let mut file = (body.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&body);
        file.extend_from_slice(&[0u8; 16]);
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        let served = file.clone();
        std::thread::spawn(move || {
            let (mut s, _) = server.accept().unwrap();
            let mut req = [0u8; 2048];
            let _ = std::io::Read::read(&mut s, &mut req);
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                served.len()
            );
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(&served).unwrap();
        });
        // kept by an engine that stopped while it was fetching
        let kept = vec![FetchItem {
            path: "vae/k.safetensors".into(),
            url: format!("http://127.0.0.1:{port}/k"),
            state: FetchState::Fetching,
            ..Default::default()
        }];
        std::fs::write(graphs.join(".fetches.json"), serde_json::to_vec(&kept).unwrap()).unwrap();
        let f = Fetcher::start(Some(Folder::new(&models)), Some(&Folder::new(&graphs)), None);
        // fetched, and (once it has ended) not kept
        let kept = || -> Vec<FetchItem> {
            serde_json::from_slice(&std::fs::read(graphs.join(".fetches.json")).unwrap()).unwrap_or_default()
        };
        let t = Instant::now();
        loop {
            let ServerMsg::Fetches { items } = f.list() else {
                unreachable!()
            };
            if items[0].state == FetchState::Done && kept().is_empty() {
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(10), "{items:?} {:?}", kept());
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(std::fs::read(models.join("vae/k.safetensors")).unwrap(), file);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn addresses_are_https_or_this_machine() {
        assert_eq!(address_ok("https://huggingface.co/a/b"), Ok(false));
        assert_eq!(address_ok("http://127.0.0.1:8000/x"), Ok(true));
        assert_eq!(address_ok("http://localhost/x"), Ok(true));
        assert!(address_ok("http://example.com/x").is_err());
        assert!(address_ok("http://127.0.0.1.example.com/x").is_err());
        assert!(address_ok("ftp://x").is_err());
        assert!(address_ok("https://").is_err());
    }
}
