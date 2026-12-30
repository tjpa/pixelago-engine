//! Plants each bug in MUTANTS in the graph core (src/graph_core/core.rs), one at a time, and requires the law tests
//! (src/graph_core/laws.rs) to catch each. The bugs go into copies of this crate in target/mutants/, so the source
//! itself is never touched; several copies are built and tested at once.
//!
//! Usage (from protocol/): `cargo run --example mutants` for every mutant (exits 1 if any survives), or
//! `cargo run --example mutants -- tie` for only those whose description contains "tie".

use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, fs, io, thread};

/// Copies tested at once (the tests in each use several threads of their own).
const COPIES: usize = 4;
const CORE: &str = "src/graph_core/core.rs";
const LAWS: &str = "graph_core::core::laws";

/// Bugs the laws must catch: (description, text in core.rs, replacement). (A model that exactly fits taken as not
/// fitting is not among them: the room branch then evicts nothing and loads it, the same plan.)
#[rustfmt::skip]
const MUTANTS: &[(&str, &str, &str)] = &[
    ("eviction tie-break: the last of equals", "(Some(x), Some(y)) => y < x,", "(Some(x), Some(y)) => y <= x,"),
    ("a step's own models count as room to evict", "let Some(v) = first_best(later, &evictable(&after, step)) else {", "let Some(v) = first_best(later, &after) else {"),
    ("victims bigger than the model are evicted for it", "let worth = used_mb(&victims) <= m.mb * (passes - 1);", "let worth = true;"),
    ("a load's first pass counts as saved", "let worth = used_mb(&victims) <= m.mb * (passes - 1);", "let worth = used_mb(&victims) <= m.mb * passes;"),
    ("a step's passes are left out of what an eviction may cost", "let worth = used_mb(&victims) <= m.mb * (passes - 1);", "let worth = used_mb(&victims) <= m.mb;"),
    ("a load's victims need no room for their copies", "if fits && worth && host.need(&victims) <= host.left {", "if fits && worth {"),
    ("a load's evictions leave the copies' room as it was", "*res = after;\n            host.take(&victims);", "*res = after;"),
    ("an eviction over the step's budget leaves the copies' room as it was", "host.take(std::slice::from_ref(&v));\n                    mem.evict.push(v.k);", "mem.evict.push(v.k);"),
    ("copies counted for models the job has not used", "vs.iter().filter(|v| self.used.contains(&v.k)).map(|v| v.mb).sum()", "vs.iter().map(|v| v.mb).sum()"),
    ("the models the job used are not recorded", "                for k in &step {\n                    if !host.used.contains(k) {", "                for k in &step[..0] {\n                    if !host.used.contains(k) {"),
    ("a part's passes are left out of what it may evict", " || used_mb(&spare) > room * passes ||", " || used_mb(&spare) > room ||"),
    ("a part's victims need no room for their copies", " || used_mb(&spare) > room * passes || host.need(&spare) > host.left {", " || used_mb(&spare) > room * passes {"),
    ("a model is loaded that evictions leave no room for", "let fits = m.mb <= budget.saturating_sub(used_mb(&after));", "let fits = true;"),
    ("a step over its budget keeps what it does not need", "                    if used_mb(&res) <= base {\n                        break;", "                    if true {\n                        break;"),
    ("a node's need is left out of its step's budget", "let base = budget.saturating_sub(room.needs.get(i).copied().unwrap_or(0) as u64);", "let base = budget;"),
    ("a streaming step keeps no window", "mem_window(\n                        base.saturating_sub(window),", "mem_window(\n                        base,"),
    ("the window evicts more than the window", "if taken + v.mb > window {", "if false {"),
    ("a window for a step that streams nothing", "if !mem.stream.is_empty() || !mem.part.is_empty() {\n                    mem_window", "if true {\n                    mem_window"),
    ("a part ignores the window", "mem_part(\n                    base.saturating_sub(window),", "mem_part(\n                    base,"),
    ("a part for a single pass", "if floor == 0 || passes < 2 {", "if floor == 0 {"),
    ("a part of all of the model", "|| room >= whole ||", "||"),
    ("a part evicts more than it holds", " || used_mb(&spare) > room * passes ||", " ||"),
    ("residents exactly at the budget are evicted", "if budget >= used_mb(&res) {", "if budget > used_mb(&res) {"),
    ("a stuck output's feeders are not checked", "if stuck_out {\n            for &c in &stuck {", "if false {\n            for &c in &stuck {"),
    ("a node's models are not deduplicated", "if !out.iter().any(|m| m.k == k) {", "if true {"),
    ("a number at its upper bound is out of range", "(!(lo <= v && v <= hi)).then_some(Range)", "(!(lo <= v && v < hi)).then_some(Range)"),
    ("the cache keeps only running nodes' keys", "let keep: HashSet<&Key> = an.needed.iter()", "let keep: HashSet<&Key> = runs.iter()"),
    ("an output node is served from the cache", "if out || !keys[i].as_ref().is_some_and(|k| cached.contains(k)) {", "if !keys[i].as_ref().is_some_and(|k| cached.contains(k)) {"),
    ("a wire's key leaves out its slot", "k.extend([5, *slot]);", "k.push(5);"),
    ("no cycle error when an output is stuck", "if stuck_out {\n            errs.extend", "if false {\n            errs.extend"),
    ("unused nodes are checked too", "for i in (0..n).filter(|&i| is_needed[i]) {", "for i in 0..n {"),
    ("a repeated resident is kept twice", "let skip = is_local(k) || seen.contains(k);", "let skip = is_local(k);"),
    ("a job-local model is loaded", "    if is_local(&m.k) {\n        mem.stream.push(m.k);", "    if false {\n        mem.stream.push(m.k);"),
    ("a part one MB too big", "let mb = budget.saturating_sub(used_mb(res) + keep);\n    mem.part.push", "let mb = budget.saturating_sub(used_mb(res) + keep) + 1;\n    mem.part.push"),
    ("a part leaves no room for later loads", "let keep = later_loads(budget, later, all, res, &mem.stream[at]);", "let keep = 0;"),
    ("a part leaves room for later residents", "&& !res.iter().any(|r| &r.k == k) {\n            seen.push(k);", "{\n            seen.push(k);"),
    ("a part leaves room for later models too big to load", ".filter(|&mb| mb <= budget)\n        .sum()", ".sum()"),
    ("a part leaves room for job-local models", "if k != part && !is_local(k) && !seen.contains(&k)", "if k != part && !seen.contains(&k)"),
    ("a part under the floor", "if room < floor ||", "if room + 1 < floor ||"),
    ("a part with a floor of 0", "if floor == 0 || passes < 2 {", "if passes < 2 {"),
    ("a part of a job-local model", "mem.stream.iter().position(|k| !is_local(k))", "mem.stream.iter().position(|_| true)"),
    ("a part evicts what a later step needs", ".filter(|r| next_use(later, &r.k).is_none())", ".filter(|_| true)"),
    ("a part leaves spare residents", "    for v in spare {\n        remove_key(res, &v.k);\n        mem.evict.push(v.k);\n    }\n    let k = mem.stream.remove(at);", "    let k = mem.stream.remove(at);"),
    ("a model that fits is streamed", "} else if m.mb <= free {\n        mem.load.push(m.k.clone());\n        res.push(m);", "} else if m.mb <= free {\n        mem.stream.push(m.k.clone());"),
];

fn copy_folder(from: &Path, to: &Path) -> io::Result<()> {
    fs::create_dir_all(to)?;
    for e in fs::read_dir(from)? {
        let e = e?;
        let to = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_folder(&e.path(), &to)?;
        } else {
            fs::copy(e.path(), to)?;
        }
    }
    Ok(())
}

/// A fresh copy of the crate's source in the folder, a workspace of its own (what it built before is kept), with the
/// protocol's page beside it, which the crate's tests read.
fn copy_crate(krate: &Path, to: &Path) -> io::Result<()> {
    if to.join("src").exists() {
        fs::remove_dir_all(to.join("src"))?;
    }
    copy_folder(&krate.join("src"), &to.join("src"))?;
    fs::write(
        to.join("Cargo.toml"),
        fs::read_to_string(krate.join("Cargo.toml"))? + "\n[workspace]\n",
    )?;
    fs::copy(krate.join("../Cargo.lock"), to.join("Cargo.lock"))?;
    fs::create_dir_all(to.join("../docs"))?;
    fs::copy(krate.join("../docs/protocol.md"), to.join("../docs/protocol.md"))?;
    Ok(())
}

/// The names of the failing law tests in the copy (empty when all pass).
fn run_laws(copy: &Path) -> Result<Vec<String>, String> {
    let mut cargo = Command::new("cargo");
    cargo
        .args(["test", "--lib", LAWS])
        .current_dir(copy)
        .env("CARGO_TARGET_DIR", copy.join("target"));
    let out = cargo.output().map_err(|e| format!("cannot run cargo: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let name = |l: &str| {
        Some(
            l.strip_prefix("---- ")?
                .strip_prefix(LAWS)?
                .strip_prefix("::")?
                .split(' ')
                .next()?
                .to_string(),
        )
    };
    let failed: Vec<String> = text
        .lines()
        .filter(|l| l.ends_with(" stdout ----"))
        .filter_map(name)
        .collect();
    // (a run that tested nothing is no pass)
    let ran = text.lines().any(|l| l.starts_with("test ") && l.contains(LAWS));
    if (!out.status.success() && failed.is_empty()) || !ran {
        return Err(format!(
            "the law tests did not build or run:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(failed)
}

/// Tests mutants until none are left, taking the next each time; how many survived.
fn worker(
    copy: &Path,
    core: &str,
    todo: &[&(&str, &str, &str)],
    next: &AtomicUsize,
    print: &Mutex<()>,
) -> Result<usize, String> {
    let mut missed = 0;
    while let Some((what, old, new)) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
        fs::write(copy.join(CORE), core.replace(old, new)).map_err(|e| e.to_string())?;
        let failed = run_laws(copy).map_err(|e| format!("{what}: {e}"))?;
        let _one = print.lock();
        if failed.is_empty() {
            println!("SURVIVED  {what}");
            missed += 1;
        } else {
            println!("caught    {what}   ({})", failed.join(", "));
        }
    }
    Ok(missed)
}

fn run() -> Result<usize, String> {
    let only: Vec<String> = env::args().skip(1).collect();
    let krate = Path::new(env!("CARGO_MANIFEST_DIR"));
    let core = fs::read_to_string(krate.join(CORE)).map_err(|e| format!("{CORE}: {e}"))?;
    if let Some((what, old, _)) = MUTANTS.iter().find(|m| core.matches(m.1).count() != 1) {
        return Err(format!("{what}: its text is not in core.rs exactly once: {old:?}"));
    }
    let todo: Vec<_> = MUTANTS
        .iter()
        .filter(|m| only.is_empty() || only.iter().any(|o| m.0.contains(o)))
        .collect();
    if todo.is_empty() {
        return Err("no mutant's description contains that".into());
    }
    let copies: Vec<PathBuf> = (0..COPIES.min(todo.len()))
        .map(|i| krate.join(format!("../target/mutants/{i}/protocol")))
        .collect();
    for c in &copies {
        copy_crate(krate, c).map_err(|e| format!("cannot copy the crate to {}: {e}", c.display()))?;
    }
    if !run_laws(&copies[0])?.is_empty() {
        return Err("the laws fail on the unmutated core; fix that first".into());
    }
    let (next, print) = (AtomicUsize::new(0), Mutex::new(()));
    let results: Vec<_> = thread::scope(|s| {
        let runs: Vec<_> = copies
            .iter()
            .map(|c| s.spawn(|| worker(c, &core, &todo, &next, &print)))
            .collect();
        runs.into_iter()
            .map(|r| r.join().unwrap_or_else(|_| Err("a worker panicked".into())))
            .collect()
    });
    results.into_iter().sum()
}

fn main() {
    match run() {
        Ok(0) => {}
        Ok(n) => {
            eprintln!("{n} mutants survived");
            exit(1);
        }
        Err(e) => {
            eprintln!("{e}");
            exit(1);
        }
    }
}
