//! The jobs waiting, kept in a file so that a restart does not lose them: `queue.jsonl` in the output folder, beside the
//! history. It is a log, a JSON line for each change (a job added, started or gone, a new order, the queue paused or
//! not), so that a job added costs one line however many wait. It is rewritten when it has grown well past what it says,
//! and goes when nothing waits. Conversations are not kept: whoever asked is gone with the connection.

use std::path::PathBuf;

use pixelago_protocol::Graph;
use serde::{Deserialize, Serialize};

/// A job as the file keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    pub job: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// ms since the Unix epoch
    pub submitted: u64,
    /// how many times it was started: more than 0 only when the engine stopped as it ran
    #[serde(default, skip_serializing_if = "is_zero")]
    pub starts: u32,
    pub graph: Graph,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// One line of the file.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Line {
    Add(Kept),
    /// this job runs now
    Started(u64),
    /// this job ended, or was cancelled
    Gone(u64),
    /// the order of the jobs waiting
    Order(Vec<u64>),
    Paused(bool),
}

/// Lines the file may hold beyond four for each job, before it is rewritten.
const SPARE_LINES: usize = 64;

#[derive(Default)]
pub struct QueueFile {
    /// none: nothing is kept
    path: Option<PathBuf>,
    lines: usize,
}

impl QueueFile {
    /// What the file at `path` holds: the jobs waiting, the one that ran when the engine stopped first, and whether the
    /// queue was paused. A line that does not read (the last, cut short) is skipped.
    pub fn open(path: Option<PathBuf>) -> (QueueFile, Vec<Kept>, bool) {
        let (mut jobs, mut running, mut paused): (Vec<Kept>, Option<Kept>, bool) = (vec![], None, false);
        let mut lines = 0;
        let bytes = path.as_deref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        for line in bytes.split(|b| *b == b'\n').filter(|l| !l.is_empty()) {
            lines += 1;
            match serde_json::from_slice(line) {
                Ok(Line::Add(j)) => jobs.push(j),
                Ok(Line::Started(id)) => {
                    if let Some(i) = jobs.iter().position(|j| j.job == id) {
                        let mut j = jobs.remove(i);
                        j.starts += 1;
                        running = Some(j);
                    }
                }
                Ok(Line::Gone(id)) => {
                    jobs.retain(|j| j.job != id);
                    running = running.filter(|j| j.job != id);
                }
                Ok(Line::Order(ids)) => {
                    jobs.sort_by_key(|j| ids.iter().position(|id| *id == j.job).unwrap_or(ids.len()));
                }
                Ok(Line::Paused(p)) => paused = p,
                Err(_) => {}
            }
        }
        if let Some(j) = running {
            jobs.insert(0, j);
        }
        (QueueFile { path, lines }, jobs, paused)
    }

    fn write(&mut self, l: &Line) {
        use std::io::Write;
        let Some(path) = &self.path else { return };
        self.lines += 1;
        let line = serde_json::to_string(l).expect("a line serializes") + "\n";
        // (in one write: a line cut short by the engine's end is the last)
        let r = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(line.as_bytes()));
        self.failed(r);
    }

    fn failed(&self, r: std::io::Result<()>) {
        if let (Err(e), Some(p)) = (r, &self.path) {
            crate::elog_error!("pixelago-server: cannot keep the queue in {}: {e}", p.display());
        }
    }

    pub fn add(&mut self, j: Kept) {
        self.write(&Line::Add(j));
    }

    pub fn started(&mut self, job: u64) {
        self.write(&Line::Started(job));
    }

    pub fn gone(&mut self, job: u64) {
        self.write(&Line::Gone(job));
    }

    pub fn order(&mut self, jobs: Vec<u64>) {
        self.write(&Line::Order(jobs));
    }

    pub fn paused(&mut self, paused: bool) {
        self.write(&Line::Paused(paused));
    }

    /// Whether the file holds much more than `jobs` jobs need: then `rewrite` it.
    pub fn is_long(&self, jobs: usize) -> bool {
        self.path.is_some() && self.lines > if jobs == 0 { 0 } else { 4 * jobs + SPARE_LINES }
    }

    /// The file with these jobs only (`running`: the first runs now); no file when there are none.
    pub fn rewrite(&mut self, jobs: Vec<Kept>, running: bool, paused: bool) {
        let Some(path) = &self.path else { return };
        let first = jobs.first().map(|j| j.job).filter(|_| running);
        let mut lines: Vec<Line> = jobs.into_iter().map(Line::Add).collect();
        let r = if lines.is_empty() {
            std::fs::remove_file(path).or_else(|e| match e.kind() {
                std::io::ErrorKind::NotFound => Ok(()),
                _ => Err(e),
            })
        } else {
            lines.extend(first.map(Line::Started));
            lines.extend(paused.then_some(Line::Paused(true)));
            let text: String = lines
                .iter()
                .map(|l| serde_json::to_string(l).expect("a line serializes") + "\n")
                .collect();
            let tmp = path.with_extension("jsonl.part");
            std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, path))
        };
        self.lines = lines.len();
        self.failed(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(id: u64) -> Kept {
        Kept {
            job: id,
            label: format!("run {id}"),
            submitted: id,
            starts: 0,
            graph: Graph::new(vec![]),
        }
    }

    fn ids(jobs: &[Kept]) -> Vec<u64> {
        jobs.iter().map(|j| j.job).collect()
    }

    #[test]
    fn a_restart_finds_the_jobs_as_they_were() {
        let dir = std::env::temp_dir().join(format!("pixelago-queue-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("queue.jsonl");
        let open = || QueueFile::open(Some(path.clone()));
        let (mut q, jobs, paused) = open();
        assert!(jobs.is_empty() && !paused);
        for id in 1..=5 {
            q.add(job(id));
        }
        q.started(1);
        q.order(vec![4, 2, 3, 5]);
        q.gone(3);
        q.paused(true);
        // (one added after the order was last told goes last)
        q.add(job(6));
        let (_, jobs, paused) = open();
        assert_eq!((ids(&jobs), paused), (vec![1, 4, 2, 5, 6], true));
        assert_eq!(jobs.iter().map(|j| j.starts).collect::<Vec<_>>(), [1, 0, 0, 0, 0]);
        // a line cut short is as if it had not been written
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 9]).unwrap();
        assert_eq!(ids(&open().1), [1, 4, 2, 5]);

        // rewritten, it says the same; the starts add up over restarts
        let (mut q, jobs, _) = open();
        assert!(!q.is_long(4));
        q.rewrite(jobs, true, true);
        let (mut q, jobs, paused) = open();
        assert_eq!((ids(&jobs), paused, jobs[0].starts), (vec![1, 4, 2, 5], true, 2));
        for _ in 0..80 {
            q.paused(false);
        }
        assert!(q.is_long(4));
        q.rewrite(jobs, false, false);
        assert!(!q.is_long(4) && !open().2);
        // nothing waits: no file
        q.rewrite(vec![], false, true);
        assert!(!path.exists() && !q.is_long(0));
        q.rewrite(vec![], false, false);
        std::fs::remove_dir(&dir).unwrap();
    }
}
