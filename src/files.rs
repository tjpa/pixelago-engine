//! Managing the engine's files (protocol 16): listing a folder as a tree, moving, renaming, making folders, copying,
//! deleting to a trash, and the trash itself.
//!
//! A root is one of the engine's folders a client may manage (`Root`): the graphs folder, the models folder's model
//! folders (`MODEL_FOLDERS`: the folders themselves stay; what is in them, and between them, may change), and the
//! input and output folders (the files `pixelago_protocol::file_kind` knows). Every path a client
//! sends is a path inside its root: `pixelago_protocol::plain_name` (relative, no `..`, no backslash or NUL), no part
//! starting with a dot (the engine's own files: `.variables.json`, `.trash`, `.files.json`), and no symbolic link on
//! the way out of the root (`inside`). Moves stay within their root; the one copy between roots is an output into the
//! input folder (`copy_files`).
//!
//! Deleting moves to the root's `.trash` folder by default: `.trash/<id>/<name>`, with `.trash/index.json` saying
//! where each item came from and when. A move inside one file system, so deleting a large file costs nothing. The
//! settings (`FileSettings`: trash or delete at once, and how many days the trash keeps things) are kept in the
//! graphs folder's `.files.json`.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use pixelago_protocol::{FileEntry, FileSettings, TrashItem};
use serde::{Deserialize, Serialize};

use crate::folder::Folder;

/// The most entries a tree lists.
const MAX_ENTRIES: usize = 20_000;

/// The model folders the engine lists and loads from (the loaders' inputs name files under them).
pub const MODEL_FOLDERS: [&str; 6] = [
    "diffusion_models",
    "text_encoders",
    "vae",
    "latent_upscale_models",
    "loras",
    "model_patches",
];

/// A folder a client may manage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Root {
    Graphs,
    Models,
    Input,
    Output,
}

impl Root {
    pub const ALL: [Root; 4] = [Root::Graphs, Root::Models, Root::Input, Root::Output];

    pub fn parse(name: &str) -> Option<Root> {
        Root::ALL.into_iter().find(|r| r.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Root::Graphs => "graphs",
            Root::Models => "models",
            Root::Input => "input",
            Root::Output => "output",
        }
    }

    /// Whether a file of this name belongs in the root's tree (a folder always does).
    fn shows(self, file: &str) -> bool {
        let ext = |e: &str| {
            file.rsplit_once('.')
                .is_some_and(|(stem, x)| !stem.is_empty() && x.eq_ignore_ascii_case(e))
        };
        match self {
            Root::Graphs => ext("json"),
            Root::Models => ext("safetensors"),
            Root::Input => pixelago_protocol::file_kind(file).is_some_and(|k| k != "text"),
            Root::Output => pixelago_protocol::file_kind(file).is_some(),
        }
    }

    /// Whether the root's top shows `name` (the models folder's: only its model folders).
    fn top_shows(self, name: &str, dir: bool) -> bool {
        match self {
            Root::Graphs | Root::Input | Root::Output => true,
            Root::Models => dir && MODEL_FOLDERS.contains(&name),
        }
    }

    /// Refuses a change to `path` itself (moving, renaming, deleting it) when it may not change: a model folder.
    fn fixed(self, path: &str) -> Result<(), String> {
        match self {
            Root::Models if !path.contains('/') => Err(format!(
                "{path:?} is a model folder: it stays (what is in it may change)"
            )),
            _ => Ok(()),
        }
    }

    /// Refuses `folder` as where things go, when nothing goes there: the models folder's top.
    fn holds(self, folder: &str) -> Result<(), String> {
        match self {
            Root::Models if folder.is_empty() => Err("a model goes into a model folder".into()),
            Root::Models if !MODEL_FOLDERS.contains(&folder.split('/').next().unwrap_or_default()) => {
                Err(format!("{folder:?} is not in a model folder"))
            }
            _ => Ok(()),
        }
    }

    /// Whether `name` may be a file's or folder's name in this root (one part, no `/`).
    fn name_ok(self, name: &str, dir: bool) -> Result<(), String> {
        if name.is_empty() || name.contains('/') {
            return Err(format!("{name:?}: a name is one part, with no /"));
        }
        if name.starts_with('.') {
            return Err(format!("{name:?}: a name does not start with a dot"));
        }
        if !pixelago_protocol::plain_name(name) || pixelago_protocol::reserved_name(name) {
            return Err(format!("{name:?} is not a name a file can have"));
        }
        if name.chars().count() > 120 {
            return Err("a name has at most 120 characters".into());
        }
        match self {
            Root::Graphs if dir => graph_part(name),
            Root::Graphs => match name.strip_suffix(".json") {
                Some(stem) => graph_part(stem),
                None => Err(format!("{name:?}: a workflow's file ends with .json")),
            },
            Root::Models if dir => Ok(()),
            Root::Models => match name.strip_suffix(".safetensors") {
                Some(stem) if !stem.is_empty() && !stem.ends_with([' ', '.']) => Ok(()),
                _ => Err(format!("{name:?}: a model's file ends with .safetensors")),
            },
            Root::Input | Root::Output if dir => Ok(()),
            Root::Input | Root::Output => match pixelago_protocol::file_kind(name) {
                Some(k) if !name.ends_with([' ', '.']) && (k != "text" || self == Root::Output) => Ok(()),
                _ => Err(format!(
                    "{name:?}: a file here ends with the extension of an image, a sound or a video (.png, .wav, .mp4...)"
                )),
            },
        }
    }
}

/// A part of a graph's path: letters, digits, spaces, `-`, `_` and `.`, not starting with a dot, at most 100
/// characters, and not a name Windows keeps for a device (so a graphs folder can be copied to Windows).
fn graph_part(p: &str) -> Result<(), String> {
    let ok = !p.is_empty()
        && p.chars().count() <= 100
        && !p.starts_with('.')
        && !p.ends_with([' ', '.'])
        && !pixelago_protocol::reserved_name(p)
        && p.chars()
            .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{p:?}: a workflow's or folder's name has letters, digits, spaces, - _ and . (not first or last), and is not a name Windows keeps (CON, NUL, COM1...)"
        ))
    }
}

/// A graph's name (its path in the graphs folder without `.json`): parts as `graph_part` takes them, `/` between.
pub fn graph_path(name: &str) -> bool {
    name.split('/').all(|p| graph_part(p).is_ok())
}

/// Milliseconds since 1970 of a time.
fn ms(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn now() -> u64 {
    ms(SystemTime::now())
}

/// Whether a path a client sent is one it may name: inside its root, and none of the engine's own files.
fn path_ok(path: &str) -> Result<(), String> {
    if !pixelago_protocol::plain_name(path) || path.split('/').any(|p| p.starts_with('.')) {
        return Err(format!("{path:?} is not a path in this folder"));
    }
    Ok(())
}

/// Whether `p` (which may not exist yet) stays inside `root` once symbolic links are followed: its nearest existing
/// ancestor, made canonical, is under the root's canonical path.
fn inside(root: &Path, p: &Path) -> bool {
    let Ok(base) = root.canonicalize() else { return false };
    let mut at = p.to_path_buf();
    loop {
        if let Ok(c) = at.canonicalize() {
            return c.starts_with(&base);
        }
        if !at.pop() {
            return false;
        }
    }
}

/// The real path of a client's path in a root, checked (see the module's notes).
fn resolve(dir: &Folder, path: &str) -> Result<PathBuf, String> {
    path_ok(path)?;
    let p = dir.file(path).map_err(|e| e.to_string())?;
    // (a link itself may be moved or deleted: what must stay inside is where it sits, its parent)
    let parent = p
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dir.path().to_path_buf());
    if !inside(dir.path(), &parent) {
        return Err(format!("{path:?} leads out of the folder"));
    }
    Ok(p)
}

fn exists(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok()
}

/// A path's parent folder in the client's terms ("" for the top).
fn parent_of(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

fn base_of(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, b)| b)
}

fn join(folder: &str, name: &str) -> String {
    if folder.is_empty() {
        name.to_string()
    } else {
        format!("{folder}/{name}")
    }
}

/// The size of a file, or of all a folder holds (links not followed).
fn size_of(p: &Path) -> u64 {
    let Ok(m) = std::fs::symlink_metadata(p) else { return 0 };
    if !m.is_dir() {
        return m.len();
    }
    std::fs::read_dir(p)
        .map(|rd| rd.flatten().map(|e| size_of(&e.path())).sum())
        .unwrap_or(0)
}

/// How many files under `at` (a folder; links not followed) the root does not list, not counting those whose names
/// start with a dot.
fn unlisted(root: Root, at: &Path) -> usize {
    let Ok(m) = std::fs::symlink_metadata(at) else { return 0 };
    if !m.is_dir() {
        return 0;
    }
    std::fs::read_dir(at)
        .map(|rd| {
            rd.flatten()
                .map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    match e.file_type() {
                        _ if name.starts_with('.') => 0,
                        Ok(t) if t.is_dir() => unlisted(root, &e.path()),
                        Ok(t) if t.is_file() && !root.shows(&name) => 1,
                        _ => 0,
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}

/// The tree of a root: every folder, and every file it shows, folders first then by path. A part starting with a dot
/// is left out (the engine's own files, the trash), and so is a folder holding only files the root does not list
/// (another program's, in a folder they share), with what is in it.
pub fn list(root: Root, dir: &Folder) -> Vec<FileEntry> {
    let base = dir.path();
    let mut out = Vec::new();
    // (the files left out: by their paths)
    let mut others: Vec<String> = Vec::new();
    let mut stack = vec![base.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let p = ent.path();
            // (a link is shown as what it points at, but a linked folder is not walked: it may lead anywhere)
            let Ok(m) = std::fs::metadata(&p) else { continue };
            let is_link = ent.file_type().is_ok_and(|t| t.is_symlink());
            let Ok(rel) = p.strip_prefix(base) else { continue };
            let rel = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            if d == base && !root.top_shows(&name, m.is_dir()) {
                continue;
            }
            if m.is_dir() {
                if !is_link {
                    stack.push(p.clone());
                }
            } else if !root.shows(&name) {
                others.push(rel);
                continue;
            }
            out.push(FileEntry {
                path: rel,
                dir: m.is_dir(),
                size: if m.is_dir() { 0 } else { m.len() },
                modified: m.modified().map_or(0, ms),
                family: None,
            });
            if out.len() >= MAX_ENTRIES {
                break;
            }
        }
        if out.len() >= MAX_ENTRIES {
            break;
        }
    }
    // a folder that holds no file shown but others' files goes, with what is in it
    let gone: Vec<String> = out
        .iter()
        .filter(|e| e.dir)
        .filter(|e| {
            let under = |p: &String| within(p, &e.path) && *p != e.path;
            !out.iter().any(|f| !f.dir && under(&f.path)) && others.iter().any(under)
        })
        .map(|e| e.path.clone())
        .collect();
    out.retain(|e| !gone.iter().any(|g| within(&e.path, g)));
    // a folder's size: what it shows
    let files: Vec<(String, u64)> = out
        .iter()
        .filter(|e| !e.dir)
        .map(|e| (e.path.clone(), e.size))
        .collect();
    for e in out.iter_mut().filter(|e| e.dir) {
        let prefix = format!("{}/", e.path);
        e.size = files
            .iter()
            .filter(|(p, _)| p.starts_with(&prefix))
            .map(|(_, s)| s)
            .sum();
    }
    out.sort_by(|a, b| {
        b.dir
            .cmp(&a.dir)
            .then_with(|| a.path.to_lowercase().cmp(&b.path.to_lowercase()))
    });
    out
}

/// A change of several files that did not go through. What could not go is found before anything changes, and what a
/// failure at the disk leaves half done is undone, so mostly nothing has changed; `done` is what did and could not be
/// undone (a file deleted at once), for the caller to follow up.
#[derive(Debug)]
pub struct Halted<T> {
    pub why: String,
    pub done: Vec<T>,
    /// a folder being deleted at once when it failed: some of what it held may be gone
    pub partly: Option<String>,
}

impl<T> From<String> for Halted<T> {
    fn from(why: String) -> Self {
        Halted {
            why,
            done: Vec::new(),
            partly: None,
        }
    }
}

/// `why`, and which files had gone (`verb`: "moved") by then and stay so.
fn why_halted<'a>(why: String, verb: &str, gone: impl ExactSizeIterator<Item = &'a str>) -> String {
    const NAMED: usize = 5;
    let n = gone.len();
    if n == 0 {
        return why;
    }
    let names: Vec<String> = gone.take(NAMED).map(|p| format!("{p:?}")).collect();
    let more = match n.saturating_sub(NAMED) {
        0 => String::new(),
        k => format!(" and {k} more"),
    };
    format!("{why} (already {verb}: {}{more})", names.join(", "))
}

/// Refuses `path` when it is one of `before` or inside one: gone with it by the time its turn comes.
fn not_twice<'a>(path: &str, mut before: impl Iterator<Item = &'a str>) -> Result<(), String> {
    match before.find(|b| within(path, b)) {
        Some(b) if b == path => Err(format!("{path:?} is named twice")),
        Some(b) => Err(format!("{path:?} is in {b:?}, which goes too")),
        None => Ok(()),
    }
}

/// Moves `paths` into the folder `to` of the root, each keeping its name: all of them, or (if one cannot move) none.
/// Answers each `[from, to]` moved.
pub fn move_files(
    root: Root,
    dir: &Folder,
    paths: &[String],
    to: &str,
) -> Result<Vec<[String; 2]>, Halted<[String; 2]>> {
    let plan = plan_moves(root, dir, paths, to)?;
    for (k, m) in plan.iter().enumerate() {
        // (looked at again: a rename would take the place of a file that came since)
        let r = if exists(&m.dest) {
            Err(format!("{:?} is there already", m.names[1]))
        } else {
            std::fs::rename(&m.src, &m.dest).map_err(|e| format!("moving {:?}: {e}", m.names[0]))
        };
        let Err(why) = r else { continue };
        // those before it go back, the last first
        let mut done: Vec<[String; 2]> = plan[..k]
            .iter()
            .rev()
            .filter(|m| exists(&m.src) || std::fs::rename(&m.dest, &m.src).is_err())
            .map(|m| m.names.clone())
            .collect();
        done.reverse();
        return Err(Halted {
            why: why_halted(why, "moved", done.iter().map(|[from, _]| from.as_str())),
            done,
            partly: None,
        });
    }
    Ok(plan.into_iter().map(|m| m.names).collect())
}

/// A move that may go: `[from, to]` in the client's terms, and the real paths.
struct Move {
    names: [String; 2],
    src: PathBuf,
    dest: PathBuf,
}

/// The moves of `paths` into `to`, each checked (one there already is left out).
fn plan_moves(root: Root, dir: &Folder, paths: &[String], to: &str) -> Result<Vec<Move>, String> {
    let target = if to.is_empty() {
        dir.path().to_path_buf()
    } else {
        resolve(dir, to)?
    };
    if !to.is_empty() && !target.is_dir() {
        return Err(format!("{to:?} is not a folder"));
    }
    root.holds(to)?;
    let mut plan: Vec<Move> = Vec::new();
    for from in paths {
        root.fixed(from)?;
        let src = resolve(dir, from)?;
        if !exists(&src) {
            return Err(format!("{from:?} is not there"));
        }
        let name = base_of(from);
        let dest_rel = join(to, name);
        if dest_rel == *from {
            continue;
        }
        if within(to, from) {
            return Err(format!("{from:?} cannot go inside itself"));
        }
        not_twice(from, plan.iter().map(|m| m.names[0].as_str()))?;
        root.name_ok(name, src.is_dir())?;
        let dest = resolve(dir, &dest_rel)?;
        if exists(&dest) {
            return Err(format!("{dest_rel:?} is there already"));
        }
        if let Some(m) = plan.iter().find(|m| m.names[1] == dest_rel) {
            return Err(format!("{:?} and {from:?} have the same name", m.names[0]));
        }
        plan.push(Move {
            names: [from.clone(), dest_rel],
            src,
            dest,
        });
    }
    Ok(plan)
}

/// Renames a file or folder in place.
pub fn rename(root: Root, dir: &Folder, path: &str, name: &str) -> Result<[String; 2], String> {
    root.fixed(path)?;
    let src = resolve(dir, path)?;
    if !exists(&src) {
        return Err(format!("{path:?} is not there"));
    }
    root.name_ok(name, src.is_dir())?;
    let dest_rel = join(parent_of(path), name);
    if dest_rel == path {
        return Ok([path.into(), dest_rel]);
    }
    let dest = resolve(dir, &dest_rel)?;
    // (a change of case alone is a rename on a case-blind file system too)
    if exists(&dest) && !dest_rel.eq_ignore_ascii_case(path) {
        return Err(format!("{name:?} is there already"));
    }
    std::fs::rename(&src, &dest).map_err(|e| format!("renaming {path:?}: {e}"))?;
    Ok([path.into(), dest_rel])
}

/// Makes the folder `path` (and the folders above it).
pub fn new_folder(root: Root, dir: &Folder, path: &str) -> Result<String, String> {
    for part in path.split('/') {
        root.name_ok(part, true)?;
    }
    root.holds(parent_of(path))?;
    let p = resolve(dir, path)?;
    if exists(&p) {
        return Err(format!("{path:?} is there already"));
    }
    std::fs::create_dir_all(&p).map_err(|e| format!("making {path:?}: {e}"))?;
    Ok(path.into())
}

/// The `k`th name beside `path`: itself, "name copy", "name copy 2"... (`suffix` instead of "copy").
fn beside(path: &str, suffix: &str, k: usize) -> String {
    if k == 0 {
        return path.to_string();
    }
    let folder = parent_of(path);
    let base = base_of(path);
    let (stem, ext) = match base.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s, format!(".{e}")),
        _ => (base, String::new()),
    };
    let name = if k == 1 {
        format!("{stem} {suffix}{ext}")
    } else {
        format!("{stem} {suffix} {k}{ext}")
    };
    join(folder, &name)
}

/// A name beside `path` that is free: "name copy", then "name copy 2"... (`suffix` instead of "copy").
fn free_beside(dir: &Folder, path: &str, suffix: &str) -> Result<String, String> {
    for k in 1..1000 {
        let rel = beside(path, suffix, k);
        if !exists(&resolve(dir, &rel)?) {
            return Ok(rel);
        }
    }
    Err(format!("no free name beside {path:?}"))
}

fn copy_all(src: &Path, dest: &Path) -> std::io::Result<()> {
    let m = std::fs::symlink_metadata(src)?;
    if m.is_dir() {
        std::fs::create_dir(dest)?;
        for e in std::fs::read_dir(src)?.flatten() {
            copy_all(&e.path(), &dest.join(e.file_name()))?;
        }
        Ok(())
    } else if m.file_type().is_symlink() {
        // (a link is not followed: it may lead out of the folder)
        Ok(())
    } else {
        std::fs::copy(src, dest).map(|_| ())
    }
}

/// Whether two files hold the same bytes.
fn same_content(a: &Path, b: &Path) -> bool {
    use std::io::Read;
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else {
        return false;
    };
    if !ma.is_file() || !mb.is_file() || ma.len() != mb.len() {
        return false;
    }
    let (Ok(mut fa), Ok(mut fb)) = (std::fs::File::open(a), std::fs::File::open(b)) else {
        return false;
    };
    let (mut ba, mut bb) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let (Ok(na), Ok(nb)) = (fa.read(&mut ba), fb.read(&mut bb)) else {
            return false;
        };
        // (a regular file's reads fill the buffer until its end, so the two stay in step)
        if na != nb || ba[..na] != bb[..nb] {
            return false;
        }
        if na == 0 {
            return true;
        }
    }
}

/// Where a file named `name` goes in the folder `to` of `root`: its path there, or a free name beside it ("name
/// copy") if another file has it; with `same` the file already there under one of those, when it holds the same content
/// (used as it is).
fn place(
    root: Root,
    dir: &Folder,
    to: &str,
    name: &str,
    dir_kind: bool,
    same: impl Fn(&Path) -> bool,
) -> Result<(String, bool), String> {
    let path = join(to, name);
    for k in 0..1000 {
        let rel = beside(&path, "copy", k);
        root.name_ok(base_of(&rel), dir_kind)?;
        let at = resolve(dir, &rel)?;
        if !exists(&at) {
            return Ok((rel, false));
        }
        if !dir_kind && same(&at) {
            return Ok((rel, true));
        }
    }
    Err(format!("no free name beside {path:?}"))
}

/// The folder `to` of `root`, checked as a place to put things: answers its real path.
fn target(root: Root, dir: &Folder, to: &str) -> Result<PathBuf, String> {
    root.holds(to)?;
    let t = if to.is_empty() {
        dir.path().to_path_buf()
    } else {
        resolve(dir, to)?
    };
    if !t.is_dir() {
        return Err(format!("{to:?} is not a folder"));
    }
    Ok(t)
}

/// Writes `bytes` at `dest` whole: to a hidden file beside it, then renamed over it.
fn write_whole(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let tmp = dest.with_file_name(format!(".{name}.part"));
    std::fs::write(&tmp, bytes)
        .and_then(|_| std::fs::rename(&tmp, dest))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
}

/// Copies files and folders of `from` (the output folder) into the folder `to` of the input folder `dir`, each
/// keeping its name (see `place`). Answers each `[from, to]`; stops at the first that cannot be copied.
pub fn copy_files(from: &Folder, paths: &[String], dir: &Folder, to: &str) -> Result<Vec<[String; 2]>, String> {
    let root = Root::Input;
    target(root, dir, to)?;
    let mut out = Vec::new();
    for path in paths {
        let src = resolve(from, path)?;
        let Ok(m) = std::fs::symlink_metadata(&src) else {
            return Err(format!("{path:?} is not there"));
        };
        if !m.is_dir() && !Root::Output.shows(base_of(path)) {
            return Err(format!("{path:?} is not a file the output folder lists"));
        }
        let (rel, there) = place(root, dir, to, base_of(path), m.is_dir(), |at| same_content(&src, at))?;
        if !there {
            let dest = resolve(dir, &rel)?;
            let r = if m.is_dir() {
                copy_all(&src, &dest)
            } else {
                std::fs::read(&src).and_then(|b| write_whole(&dest, &b))
            };
            r.map_err(|e| format!("copying {path:?}: {e}"))?;
        }
        out.push([path.clone(), rel]);
    }
    Ok(out)
}

/// Keeps an uploaded file as `name` in the folder `to` of the input folder (see `place`); answers its path.
pub fn keep_upload(dir: &Folder, to: &str, name: &str, bytes: &[u8]) -> Result<String, String> {
    let root = Root::Input;
    target(root, dir, to)?;
    let (rel, there) = place(root, dir, to, name, false, |at| {
        std::fs::read(at).is_ok_and(|b| b == bytes)
    })?;
    if !there {
        write_whole(&resolve(dir, &rel)?, bytes).map_err(|e| format!("keeping {name:?}: {e}"))?;
    }
    Ok(rel)
}

/// The bytes free on the disk `at` is on (its nearest existing folder), where that can be told (`df`, on Linux and
/// macOS; none elsewhere).
pub fn free_space(at: &Path) -> Option<u64> {
    if cfg!(windows) {
        return None;
    }
    let at = at.ancestors().find(|a| a.exists())?;
    let out = std::process::Command::new("df").arg("-Pk").arg(at).output().ok()?;
    let line = String::from_utf8_lossy(&out.stdout).lines().nth(1)?.to_string();
    line.split_whitespace().nth(3)?.parse::<u64>().ok().map(|k| k * 1024)
}

/// The hidden file a put collects into, beside where it goes.
pub(crate) fn part_of(at: &Path) -> PathBuf {
    let name = at
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    at.with_file_name(format!(".{name}.part"))
}

/// Where a put of `path` (`size` bytes) goes, checked: its place, which must be free, in a folder that holds it.
pub(crate) fn put_place(root: Root, dir: &Folder, path: &str) -> Result<PathBuf, String> {
    root.name_ok(base_of(path), false)?;
    target(root, dir, parent_of(path))?;
    let at = resolve(dir, path)?;
    if exists(&at) {
        return Err(format!("{path:?} is there already"));
    }
    Ok(at)
}

/// Makes the folder `path` goes into, where it may be (inside a model folder, for a model), and each folder above it:
/// each part's name is checked, and nothing is made outside the root.
pub(crate) fn make_folder_for(root: Root, dir: &Folder, path: &str) -> Result<(), String> {
    root.name_ok(base_of(path), false)?;
    let parent = parent_of(path);
    root.holds(parent)?;
    let mut at = String::new();
    for part in parent.split('/').filter(|p| !p.is_empty()) {
        at = if at.is_empty() {
            part.to_string()
        } else {
            format!("{at}/{part}")
        };
        let p = resolve(dir, &at)?;
        if !exists(&p) {
            root.name_ok(part, true)?;
            std::fs::create_dir(&p).map_err(|e| format!("{at:?}: {e}"))?;
        }
    }
    Ok(())
}

/// Starts or carries on a put of `size` bytes at `path`: answers where to carry on from (what an earlier put left).
/// Refused when the file would not fit on the disk.
pub fn put_start(root: Root, dir: &Folder, path: &str, size: u64) -> Result<u64, String> {
    let at = put_place(root, dir, path)?;
    let part = part_of(&at);
    let mut have = std::fs::metadata(&part).map_or(0, |m| m.len());
    if have > size {
        // (another file's, or a size since changed: started afresh)
        std::fs::remove_file(&part).map_err(|e| format!("{path:?}: {e}"))?;
        have = 0;
    }
    if let Some(free) = free_space(&at)
        && free < size - have
    {
        return Err(format!(
            "{path:?} needs {:.1} GB more, and the engine's disk has {:.1} GB free",
            (size - have) as f64 / 1e9,
            free as f64 / 1e9
        ));
    }
    Ok(have)
}

/// The SHA-256 of the `len` bytes of `at` from `from`; none if they cannot be read.
fn hash_of(at: &Path, from: u64, len: u64) -> Option<String> {
    use sha2::Digest;
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(at).ok()?;
    f.seek(SeekFrom::Start(from)).ok()?;
    let mut b = vec![0; len as usize];
    f.read_exact(&mut b).ok()?;
    Some(sha2::Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect())
}

/// Starts or carries on a put of a file that wishes for the name `path`, known by its size and its `ends` (the SHA-256
/// of its first and last `ENDS` bytes). Answers the path it has, where to carry on from, and whether it is there
/// already: a different file keeps its name and this one goes beside it, and so does what came of another's put.
pub fn put_beside(
    root: Root,
    dir: &Folder,
    path: &str,
    size: u64,
    ends: &[String; 2],
) -> Result<(String, u64, bool), String> {
    let n = size.min(pixelago_protocol::ENDS);
    let is = |at: &Path, from: u64, end: &String| hash_of(at, from, n).is_some_and(|h| h.eq_ignore_ascii_case(end));
    target(root, dir, parent_of(path))?;
    for k in 0..1000 {
        let rel = beside(path, "copy", k);
        root.name_ok(base_of(&rel), false)?;
        let at = resolve(dir, &rel)?;
        if exists(&at) {
            let same = std::fs::metadata(&at).is_ok_and(|m| m.is_file() && m.len() == size);
            if same && is(&at, 0, &ends[0]) && is(&at, size - n, &ends[1]) {
                return Ok((rel, size, true));
            }
            continue;
        }
        let part = part_of(&at);
        let have = std::fs::metadata(&part).map_or(0, |m| m.len());
        if have > size || have > 0 && !is(&part, 0, &ends[0]) {
            continue;
        }
        let have = put_start(root, dir, &rel, size)?;
        return Ok((rel, have, false));
    }
    Err(format!("no free name beside {path:?}"))
}

/// A piece of a put: kept if its SHA-256 is `sha256` and it starts where what came ends (else nothing is written, and
/// the answer says where to carry on). Answers how far the put has come, and whether it is whole and in place (a
/// model's header read first: a file that is not one is deleted).
pub fn put_piece(
    root: Root,
    dir: &Folder,
    path: &str,
    size: u64,
    offset: u64,
    bytes: &[u8],
    sha256: &str,
) -> Result<(u64, bool), String> {
    use sha2::Digest;
    use std::io::Write;
    let at = put_place(root, dir, path)?;
    let part = part_of(&at);
    let have = std::fs::metadata(&part).map_or(0, |m| m.len());
    if have != offset {
        return Ok((have, false));
    }
    if offset + bytes.len() as u64 > size || bytes.len() as u64 > pixelago_protocol::PIECE {
        return Err(format!("{path:?}: a piece past the file's {size} bytes"));
    }
    let got = sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    if got != sha256.to_ascii_lowercase() {
        return Err(format!(
            "{path:?}: a piece came changed (its SHA-256 differs): send it again"
        ));
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&part)
        .map_err(|e| format!("{path:?}: {e}"))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_data())
        .map_err(|e| format!("{path:?}: {e}"))?;
    let now = offset + bytes.len() as u64;
    if now < size {
        return Ok((now, false));
    }
    if root == Root::Models
        && let Err(e) = crate::safetensors::Checkpoint::open(&part)
    {
        let _ = std::fs::remove_file(&part);
        // (what was wrong, without the engine's own paths: the client may be on another machine)
        let why = e.to_string().replace(&format!("{}: ", part.display()), "");
        let why = why.strip_prefix("checkpoint: ").unwrap_or(&why);
        return Err(format!("{path:?} is not a model Pixelago reads: {why}"));
    }
    std::fs::rename(&part, &at).map_err(|e| format!("{path:?}: {e}"))?;
    Ok((now, true))
}

/// Stops a put: answers what came (0 when `forget` deleted it).
pub fn put_stop(root: Root, dir: &Folder, path: &str, forget: bool) -> Result<u64, String> {
    root.name_ok(base_of(path), false)?;
    let part = part_of(&resolve(dir, path)?);
    if forget {
        if exists(&part) {
            std::fs::remove_file(&part).map_err(|e| format!("{path:?}: {e}"))?;
        }
        return Ok(0);
    }
    Ok(std::fs::metadata(&part).map_or(0, |m| m.len()))
}

/// A piece of a file the root lists, as it is: its size, and at most `PIECE` bytes from `offset`.
pub fn get_piece(root: Root, dir: &Folder, path: &str, offset: u64) -> Result<(u64, Vec<u8>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let at = resolve(dir, path)?;
    let m = std::fs::metadata(&at).map_err(|_| format!("{path:?} is not there"))?;
    if m.is_dir() || !root.shows(base_of(path)) {
        return Err(format!("{path:?} is not a file this folder lists"));
    }
    let size = m.len();
    let n = size.saturating_sub(offset).min(pixelago_protocol::PIECE);
    let mut f = std::fs::File::open(&at).map_err(|e| format!("{path:?}: {e}"))?;
    let mut buf = vec![0u8; n as usize];
    f.seek(SeekFrom::Start(offset))
        .and_then(|_| f.read_exact(&mut buf))
        .map_err(|e| format!("{path:?}: {e}"))?;
    Ok((size, buf))
}

/// Copies a file or folder beside itself; answers the copy's path.
pub fn duplicate(root: Root, dir: &Folder, path: &str) -> Result<String, String> {
    root.fixed(path)?;
    let src = resolve(dir, path)?;
    if !exists(&src) {
        return Err(format!("{path:?} is not there"));
    }
    let rel = free_beside(dir, path, "copy")?;
    root.name_ok(base_of(&rel), src.is_dir())?;
    let dest = resolve(dir, &rel)?;
    if let Err(e) = copy_all(&src, &dest) {
        let _ = if dest.is_dir() {
            std::fs::remove_dir_all(&dest)
        } else {
            std::fs::remove_file(&dest)
        };
        return Err(format!("copying {path:?}: {e}"));
    }
    Ok(rel)
}

// ---- the trash ----

/// What the trash's index keeps of an item.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Kept {
    id: String,
    path: String,
    #[serde(default)]
    dir: bool,
    #[serde(default)]
    size: u64,
    trashed: u64,
}

fn trash_dir(dir: &Folder) -> PathBuf {
    dir.path().join(".trash")
}

fn read_index(dir: &Folder) -> Vec<Kept> {
    std::fs::read_to_string(trash_dir(dir).join("index.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

fn write_index(dir: &Folder, items: &[Kept]) -> Result<(), String> {
    let t = trash_dir(dir);
    std::fs::create_dir_all(&t)
        .and_then(|_| std::fs::write(t.join("index.json.part"), serde_json::to_string_pretty(items).unwrap()))
        .and_then(|_| std::fs::rename(t.join("index.json.part"), t.join("index.json")))
        .map_err(|e| format!("the trash: {e}"))
}

/// A new item's id: the time, and a count for those made in the same millisecond.
fn new_id(taken: &[Kept]) -> String {
    let t = now();
    (0..)
        .map(|k| if k == 0 { t.to_string() } else { format!("{t}-{k}") })
        .find(|id| !taken.iter().any(|i| &i.id == id))
        .unwrap()
}

/// Deletes `paths`: into the trash (answering each item's id) or, without one, at once (answering none). If one cannot
/// go, none does, but for a failure at the disk while deleting at once: what went before it is gone (`Halted::done`,
/// each path with its trash item's id).
pub fn delete(
    root: Root,
    dir: &Folder,
    paths: &[String],
    trash: bool,
) -> Result<Vec<String>, Halted<(String, Option<String>)>> {
    let mut plan: Vec<(&str, PathBuf)> = Vec::new();
    for p in paths {
        root.fixed(p)?;
        let at = resolve(dir, p)?;
        if !exists(&at) {
            return Err(format!("{p:?} is not there").into());
        }
        not_twice(p, plan.iter().map(|(b, _)| *b))?;
        // (a folder holding what this root does not list is another's: the browser does not show what would go)
        let n = unlisted(root, &at);
        if n > 0 {
            return Err(format!(
                "{p:?} holds {n} file(s) this folder does not list, which deleting it would take too: delete it outside Pixelago"
            )
            .into());
        }
        plan.push((p, at));
    }
    let is_dir = |p: &Path| std::fs::symlink_metadata(p).is_ok_and(|m| m.is_dir());
    if !trash {
        for (k, (path, at)) in plan.iter().enumerate() {
            let dir = is_dir(at);
            let r = if dir {
                std::fs::remove_dir_all(at)
            } else {
                std::fs::remove_file(at)
            };
            if let Err(e) = r {
                let gone = plan[..k].iter().map(|(p, _)| *p);
                return Err(Halted {
                    why: why_halted(format!("deleting {path:?}: {e}"), "deleted", gone.clone()),
                    done: gone.map(|p| (p.to_string(), None)).collect(),
                    partly: dir.then(|| path.to_string()),
                });
            }
        }
        return Ok(vec![]);
    }
    let mut index = read_index(dir);
    let before = index.len();
    let mut result = Ok(());
    for (path, src) in &plan {
        let id = new_id(&index);
        let into = trash_dir(dir).join(&id);
        let item = Kept {
            id,
            path: path.to_string(),
            dir: is_dir(src),
            size: size_of(src),
            trashed: now(),
        };
        let r = std::fs::create_dir_all(&into).and_then(|_| std::fs::rename(src, into.join(base_of(path))));
        if let Err(e) = r {
            let _ = std::fs::remove_dir(&into);
            result = Err(format!("moving {path:?} to the trash: {e}"));
            break;
        }
        index.push(item);
    }
    let Err(why) = result.and_then(|_| write_index(dir, &index)) else {
        return Ok(index.drain(before..).map(|k| k.id).collect());
    };
    // those before it come back, the last first
    let mut done = Vec::new();
    for k in (before..index.len()).rev() {
        let into = trash_dir(dir).join(&index[k].id);
        let (path, src) = &plan[k - before];
        if !exists(src) && std::fs::rename(into.join(base_of(path)), src).is_ok() {
            let _ = std::fs::remove_dir(&into);
            index.remove(k);
        } else {
            done.insert(0, (path.to_string(), Some(index[k].id.clone())));
        }
    }
    if done.is_empty() {
        let _ = std::fs::remove_dir(trash_dir(dir));
    } else {
        let _ = write_index(dir, &index);
    }
    Err(Halted {
        why: why_halted(why, "moved to the trash", done.iter().map(|(p, _)| p.as_str())),
        done,
        partly: None,
    })
}

/// The items in a root's trash, newest first.
pub fn trash_items(root: Root, dir: &Folder) -> Vec<TrashItem> {
    let mut v: Vec<TrashItem> = read_index(dir)
        .into_iter()
        .map(|k| TrashItem {
            id: k.id,
            root: root.name().into(),
            path: k.path,
            dir: k.dir,
            size: k.size,
            trashed: k.trashed,
        })
        .collect();
    v.sort_by(|a, b| b.trashed.cmp(&a.trashed).then_with(|| b.id.cmp(&a.id)));
    v
}

/// Puts the items `ids` (those of this root's trash) back; answers where each went.
pub fn restore(root: Root, dir: &Folder, ids: &[String]) -> Result<Vec<String>, String> {
    let mut index = read_index(dir);
    let mut back = Vec::new();
    let mut result = Ok(());
    for id in ids {
        let Some(k) = index.iter().position(|i| &i.id == id) else {
            continue;
        };
        let item = index[k].clone();
        let from = trash_dir(dir).join(&item.id).join(base_of(&item.path));
        // its place, or beside it if that is taken; its folder made again if it went
        let mut rel = item.path.clone();
        let to = match resolve(dir, &rel) {
            Ok(p) if exists(&p) => match free_beside(dir, &rel, "restored").and_then(|r| {
                root.name_ok(base_of(&r), item.dir)?;
                rel = r;
                resolve(dir, &rel)
            }) {
                Ok(p) => p,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            },
            Ok(p) => p,
            Err(e) => {
                result = Err(e);
                break;
            }
        };
        let r = to
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|_| std::fs::rename(&from, &to));
        if let Err(e) = r {
            result = Err(format!("restoring {:?}: {e}", item.path));
            break;
        }
        let _ = std::fs::remove_dir(trash_dir(dir).join(&item.id));
        index.remove(k);
        back.push(rel);
    }
    write_index(dir, &index)?;
    result.map(|_| back)
}

/// Deletes trashed items for good: `ids` (all if empty), and any older than `keep_days` (if not 0).
pub fn empty(dir: &Folder, ids: &[String], keep_days: u32) -> Result<usize, String> {
    let index = read_index(dir);
    let cutoff = now().saturating_sub(keep_days as u64 * 86_400_000);
    let (gone, kept): (Vec<Kept>, Vec<Kept>) = index.into_iter().partition(|k| {
        if keep_days == 0 && ids.is_empty() {
            true
        } else if ids.is_empty() {
            k.trashed < cutoff
        } else {
            ids.contains(&k.id)
        }
    });
    let mut result = Ok(gone.len());
    let mut left = kept;
    for k in gone {
        let p = trash_dir(dir).join(&k.id);
        if let Err(e) = std::fs::remove_dir_all(&p)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            result = Err(format!("emptying the trash: {e}"));
            left.push(k);
        }
    }
    if left.is_empty() {
        let _ = std::fs::remove_file(trash_dir(dir).join("index.json"));
        let _ = std::fs::remove_dir(trash_dir(dir));
    } else {
        write_index(dir, &left)?;
    }
    result
}

/// Deletes from the trash what is older than the settings keep (nothing when they keep it all).
pub fn expire(dir: &Folder, settings: &FileSettings) -> Result<usize, String> {
    if settings.keep_days == 0 || read_index(dir).is_empty() {
        return Ok(0);
    }
    empty(dir, &[], settings.keep_days)
}

// ---- the workflows that name models ----

/// `path` is `of`, or inside the folder `of`.
pub fn within(path: &str, of: &str) -> bool {
    path == of || path.strip_prefix(of).is_some_and(|r| r.starts_with('/'))
}

/// Every text in a JSON document (a graph's file values among them).
pub fn texts_of(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::String(s) => out.push(s.clone()),
        serde_json::Value::Array(a) => a.iter().for_each(|x| texts_of(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| texts_of(x, out)),
        _ => {}
    }
}

/// The saved workflows: each one's name (its path without `.json`) and its file.
fn graph_files(graphs: &Folder) -> Vec<(String, PathBuf)> {
    list(Root::Graphs, graphs)
        .into_iter()
        .filter(|e| !e.dir)
        .filter_map(|e| {
            let name = e.path.strip_suffix(".json")?.to_string();
            Some((name, graphs.path().join(&e.path)))
        })
        .collect()
}

/// The saved workflows that name each model file (`model_names`), by the model's path.
pub fn model_uses(graphs: &Folder) -> std::collections::BTreeMap<String, Vec<String>> {
    let catalog = crate::nodes::catalog();
    let mut uses: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for (name, file) in graph_files(graphs) {
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        for m in crate::model_names::named(&text, &catalog) {
            uses.entry(m).or_default().push(name.clone());
        }
    }
    uses
}

/// A text with each move applied: a model moved, or one in a folder moved (`[from, to]`, paths in the models folder).
pub(crate) fn moved_text(t: &str, moves: &[[String; 2]]) -> Option<String> {
    moves
        .iter()
        .find(|[from, _]| within(t, from))
        .map(|[from, to]| format!("{to}{}", &t[from.len()..]))
}

/// Changes the saved workflows that name moved models to name them where they went, the rest of each file as it was;
/// answers the workflows changed. Each file is written beside and moved over the old one; one that cannot be written
/// is logged, and the others still follow.
pub fn rewrite_graphs(graphs: &Folder, moves: &[[String; 2]]) -> Vec<String> {
    let catalog = crate::nodes::catalog();
    let mut changed = Vec::new();
    for (name, file) in graph_files(graphs) {
        let Some(new) = std::fs::read_to_string(&file)
            .ok()
            .and_then(|t| crate::model_names::follow(&t, &catalog, moves))
        else {
            continue;
        };
        match write_whole(&file, new.as_bytes()) {
            Ok(()) => changed.push(name),
            Err(e) => crate::elog_error!("pixelago-server: updating the workflow {name:?}: {e}"),
        }
    }
    changed
}

// ---- settings ----

/// The file settings' file, in the graphs folder.
const SETTINGS_FILE: &str = ".files.json";

pub fn load_settings(graphs: Option<&Folder>) -> FileSettings {
    graphs
        .and_then(|g| std::fs::read_to_string(g.path().join(SETTINGS_FILE)).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_settings(graphs: Option<&Folder>, s: &FileSettings) -> Result<(), String> {
    let g = graphs.ok_or("this engine has no graphs folder, where the file settings are kept")?;
    let part = g.path().join(".files.json.part");
    std::fs::create_dir_all(g.path())
        .and_then(|_| std::fs::write(&part, serde_json::to_string_pretty(s).unwrap()))
        .and_then(|_| std::fs::rename(&part, g.path().join(SETTINGS_FILE)))
        .map_err(|e| format!("saving the file settings: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh(name: &str) -> Folder {
        let d = std::env::temp_dir().join(format!("pixelago-files-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Folder::new(d)
    }

    fn paths(v: &[FileEntry]) -> Vec<String> {
        v.iter().map(|e| e.path.clone()).collect()
    }

    #[test]
    fn a_tree_lists_folders_first_and_leaves_the_engines_own_files_out() {
        let g = fresh("list");
        std::fs::create_dir_all(g.path().join("b/inner")).unwrap();
        std::fs::create_dir_all(g.path().join("empty")).unwrap();
        for f in ["a.json", "b/x.json", "b/inner/y.json", ".variables.json", "notes.txt"] {
            std::fs::write(g.path().join(f), b"{}").unwrap();
        }
        delete(Root::Graphs, &g, &["a.json".into()], true).unwrap();
        std::fs::write(g.path().join("a.json"), b"{}").unwrap();
        let t = list(Root::Graphs, &g);
        assert_eq!(
            paths(&t),
            ["b", "b/inner", "empty", "a.json", "b/inner/y.json", "b/x.json"]
        );
        assert_eq!(
            t.iter().find(|e| e.path == "b").unwrap().size,
            4,
            "a folder's size is what it holds"
        );
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    #[test]
    fn paths_stay_inside_and_names_are_checked() {
        let g = fresh("paths");
        std::fs::write(g.path().join("a.json"), b"{}").unwrap();
        for bad in [
            "../x.json",
            "/etc/passwd",
            ".trash/x",
            "a/../../x",
            ".variables.json",
            "a\\b",
        ] {
            assert!(resolve(&g, bad).is_err(), "{bad}");
        }
        assert!(
            rename(Root::Graphs, &g, "a.json", "b.txt").is_err(),
            "a workflow stays .json"
        );
        assert!(rename(Root::Graphs, &g, "a.json", "x/b.json").is_err());
        assert!(rename(Root::Graphs, &g, "a.json", "CON.json").is_err());
        assert!(new_folder(Root::Graphs, &g, ".hidden").is_err());
        #[cfg(unix)]
        {
            let out = fresh("paths-out");
            std::os::unix::fs::symlink(out.path(), g.path().join("link")).unwrap();
            assert!(resolve(&g, "link/x.json").is_err(), "a link may not lead out");
            assert!(new_folder(Root::Graphs, &g, "link/inner").is_err());
            std::fs::remove_dir_all(out.path()).unwrap();
        }
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    #[test]
    fn moves_renames_folders_and_copies() {
        let g = fresh("ops");
        std::fs::write(g.path().join("a.json"), b"1").unwrap();
        std::fs::write(g.path().join("b.json"), b"2").unwrap();
        assert_eq!(new_folder(Root::Graphs, &g, "f").unwrap(), "f");
        assert!(new_folder(Root::Graphs, &g, "f").is_err());
        let m = move_files(Root::Graphs, &g, &["a.json".into(), "b.json".into()], "f").unwrap();
        assert_eq!(
            m,
            [
                ["a.json".to_string(), "f/a.json".into()],
                ["b.json".into(), "f/b.json".into()]
            ]
        );
        assert!(
            move_files(Root::Graphs, &g, &["f".into()], "f").is_err(),
            "not into itself"
        );
        new_folder(Root::Graphs, &g, "f/g").unwrap();
        assert!(
            move_files(Root::Graphs, &g, &["f".into()], "f/g").is_err(),
            "not into its own folder"
        );
        std::fs::write(g.path().join("a.json"), b"3").unwrap();
        assert!(
            move_files(Root::Graphs, &g, &["a.json".into()], "f").is_err(),
            "a name taken"
        );
        assert_eq!(
            rename(Root::Graphs, &g, "f/a.json", "c.json").unwrap(),
            ["f/a.json".to_string(), "f/c.json".into()]
        );
        assert!(rename(Root::Graphs, &g, "f/c.json", "b.json").is_err(), "a name taken");
        assert_eq!(duplicate(Root::Graphs, &g, "f/c.json").unwrap(), "f/c copy.json");
        assert_eq!(duplicate(Root::Graphs, &g, "f/c.json").unwrap(), "f/c copy 2.json");
        assert_eq!(duplicate(Root::Graphs, &g, "f").unwrap(), "f copy");
        assert_eq!(std::fs::read(g.path().join("f copy/c.json")).unwrap(), b"1");
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    #[test]
    fn a_large_file_is_carried_on_beside_another_of_its_name() {
        use sha2::Digest;
        let d = fresh("beside");
        let hex = |b: &[u8]| {
            sha2::Sha256::digest(b)
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect::<String>()
        };
        let end = pixelago_protocol::ENDS as usize;
        let file: Vec<u8> = (0..3 * end).map(|i| (i / 7) as u8).collect();
        let size = file.len() as u64;
        let ends = [hex(&file[..end]), hex(&file[2 * end..])];
        // (the same length and beginning, another end)
        let mut other = file.clone();
        *other.last_mut().unwrap() ^= 1;
        std::fs::write(d.path().join("a.wav"), &other).unwrap();
        let put = |e: &[String; 2]| put_beside(Root::Input, &d, "a.wav", size, e).unwrap();
        assert_eq!(put(&ends), ("a copy.wav".into(), 0, false));
        let sha = hex(&file[..2 * end]);
        put_piece(Root::Input, &d, "a copy.wav", size, 0, &file[..2 * end], &sha).unwrap();
        assert_eq!(put(&ends), ("a copy.wav".into(), 2 * end as u64, false));
        assert_eq!(put(&[hex(b"x"), hex(b"y")]).0, "a copy 2.wav");
        let sha = hex(&file[2 * end..]);
        put_piece(
            Root::Input,
            &d,
            "a copy.wav",
            size,
            2 * end as u64,
            &file[2 * end..],
            &sha,
        )
        .unwrap();
        assert_eq!(put(&ends), ("a copy.wav".into(), size, true));
        assert_eq!(std::fs::read(d.path().join("a copy.wav")).unwrap(), file);
        assert!(put_beside(Root::Input, &d, "none/a.wav", size, &ends).is_err());
    }

    #[test]
    fn the_trash_keeps_restores_and_empties() {
        let g = fresh("trash");
        std::fs::create_dir_all(g.path().join("f")).unwrap();
        std::fs::write(g.path().join("f/a.json"), b"abc").unwrap();
        std::fs::write(g.path().join("b.json"), b"b").unwrap();
        let ids = delete(Root::Graphs, &g, &["f".into(), "b.json".into()], true).unwrap();
        assert_eq!(ids.len(), 2);
        assert!(!g.path().join("f").exists());
        let items = trash_items(Root::Graphs, &g);
        assert_eq!(items.len(), 2);
        let f = items.iter().find(|i| i.path == "f").unwrap();
        assert!(f.dir && f.size == 3);
        // back where it was; beside it, if that place is taken now
        std::fs::write(g.path().join("b.json"), b"new").unwrap();
        let back = restore(Root::Graphs, &g, &ids).unwrap();
        assert_eq!(back, ["f", "b restored.json"]);
        assert_eq!(std::fs::read(g.path().join("f/a.json")).unwrap(), b"abc");
        assert_eq!(std::fs::read(g.path().join("b restored.json")).unwrap(), b"b");
        assert!(trash_items(Root::Graphs, &g).is_empty());
        // emptied: chosen items, then all
        let ids = delete(Root::Graphs, &g, &["f".into(), "b.json".into()], true).unwrap();
        assert_eq!(empty(&g, &ids[..1], 0).unwrap(), 1);
        assert_eq!(trash_items(Root::Graphs, &g).len(), 1);
        assert_eq!(empty(&g, &[], 0).unwrap(), 1);
        assert!(!g.path().join(".trash").exists());
        // kept for a time: nothing is old enough yet
        delete(Root::Graphs, &g, &["b restored.json".into()], true).unwrap();
        let keep = FileSettings {
            trash: true,
            keep_days: 30,
        };
        assert_eq!(expire(&g, &keep).unwrap(), 0);
        assert_eq!(trash_items(Root::Graphs, &g).len(), 1);
        // deleted at once: no trash
        std::fs::write(g.path().join("c.json"), b"c").unwrap();
        assert!(delete(Root::Graphs, &g, &["c.json".into()], false).unwrap().is_empty());
        assert!(!g.path().join("c.json").exists());
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    #[test]
    fn model_folders_stay_and_workflows_follow_their_models() {
        let d = fresh("models");
        for f in ["diffusion_models/old", "vae", "checkpoints"] {
            std::fs::create_dir_all(d.path().join(f)).unwrap();
        }
        std::fs::write(d.path().join("diffusion_models/old/m.safetensors"), b"x").unwrap();
        std::fs::write(d.path().join("vae/v.safetensors"), b"x").unwrap();
        std::fs::write(d.path().join("checkpoints/c.safetensors"), b"x").unwrap();
        let paths: Vec<String> = list(Root::Models, &d).into_iter().map(|e| e.path).collect();
        assert_eq!(
            paths,
            [
                "diffusion_models",
                "diffusion_models/old",
                "vae",
                "diffusion_models/old/m.safetensors",
                "vae/v.safetensors"
            ]
        );
        assert!(rename(Root::Models, &d, "vae", "x").is_err());
        assert!(move_files(Root::Models, &d, &["vae/v.safetensors".into()], "").is_err());
        assert!(move_files(Root::Models, &d, &["vae/v.safetensors".into()], "checkpoints").is_err());
        assert!(new_folder(Root::Models, &d, "x").is_err());
        assert!(new_folder(Root::Models, &d, "vae/x").is_ok());
        // the workflows naming a model, and a folder of them moved
        let g = fresh("models-graphs");
        let wf = serde_json::json!({"nodes": [{"inputs": {"file": "diffusion_models/old/m.safetensors", "p": "old"}}]});
        std::fs::write(g.path().join("a.json"), wf.to_string()).unwrap();
        std::fs::write(g.path().join("b.json"), "{\"nodes\": []}").unwrap();
        assert_eq!(model_uses(&g)["diffusion_models/old/m.safetensors"], ["a"]);
        let moves = move_files(Root::Models, &d, &["diffusion_models/old".into()], "vae").unwrap();
        assert_eq!(rewrite_graphs(&g, &moves), ["a"]);
        let back: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(g.path().join("a.json")).unwrap()).unwrap();
        assert_eq!(back["nodes"][0]["inputs"]["file"], "vae/old/m.safetensors");
        assert_eq!(back["nodes"][0]["inputs"]["p"], "old");
        let _ = std::fs::remove_dir_all(d.path());
        let _ = std::fs::remove_dir_all(g.path());
    }

    /// A folder's files, with what each holds (the trash and the engine's own files too).
    fn contents(d: &Path) -> std::collections::BTreeMap<String, String> {
        fn walk(base: &Path, d: &Path, out: &mut std::collections::BTreeMap<String, String>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(base, &p, out);
                } else {
                    let rel = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
                    out.insert(rel, String::from_utf8_lossy(&std::fs::read(&p).unwrap()).to_string());
                }
            }
        }
        let mut out = Default::default();
        walk(d, d, &mut out);
        out
    }

    /// Several files moved or deleted in one go: if one of them cannot go, none does.
    #[test]
    fn a_change_of_several_files_is_all_or_nothing() {
        let d = fresh("whole");
        for f in ["loras/to", "loras/f/g", "loras/h", "vae"] {
            std::fs::create_dir_all(d.path().join(f)).unwrap();
        }
        for f in [
            "loras/a.safetensors",
            "loras/taken.safetensors",
            "loras/to/taken.safetensors",
            "loras/f/twin.safetensors",
            "loras/h/twin.safetensors",
            "loras/bad.txt",
        ] {
            std::fs::write(d.path().join(f), f).unwrap();
        }
        let before = contents(d.path());
        let a = "loras/a.safetensors";
        for (paths, to) in [
            (vec![a, "loras/gone.safetensors"], "loras/to"),
            (vec![a, "loras/taken.safetensors"], "loras/to"),
            (
                vec![a, "loras/f/twin.safetensors", "loras/h/twin.safetensors"],
                "loras/to",
            ),
            (vec![a, "loras/bad.txt"], "loras/to"),
            (vec![a, "loras/f"], "loras/f/g"),
            (vec![a, "loras/f", "loras/f/twin.safetensors"], "loras/to"),
            (vec![a, a], "loras/to"),
            (vec![a, "../x"], "loras/to"),
            (vec![a, "vae"], "loras/to"),
        ] {
            let paths: Vec<String> = paths.into_iter().map(String::from).collect();
            assert!(move_files(Root::Models, &d, &paths, to).is_err(), "{paths:?}");
            assert_eq!(contents(d.path()), before, "moving {paths:?}");
        }
        for trash in [true, false] {
            for last in ["loras/gone.safetensors", a, "../x", "vae"] {
                let paths = [a.to_string(), last.to_string()];
                assert!(delete(Root::Models, &d, &paths, trash).is_err(), "{paths:?}");
                assert_eq!(contents(d.path()), before, "deleting {paths:?}");
            }
        }
        // (what is in a folder may go before the folder itself)
        let both = ["loras/f/twin.safetensors".to_string(), "loras/f".into()];
        assert_eq!(move_files(Root::Models, &d, &both, "vae").unwrap().len(), 2);
        std::fs::remove_dir_all(d.path()).unwrap();
    }

    /// One that fails at the disk, after every check: those before it are put back.
    #[cfg(unix)]
    #[test]
    fn a_change_the_disk_refuses_is_undone() {
        use std::os::unix::fs::PermissionsExt;
        let d = fresh("undone");
        for f in ["loras/locked", "vae"] {
            std::fs::create_dir_all(d.path().join(f)).unwrap();
        }
        let paths = ["loras/a.safetensors".to_string(), "loras/locked/b.safetensors".into()];
        for f in &paths {
            std::fs::write(d.path().join(f), f).unwrap();
        }
        let locked = d.path().join("loras/locked");
        let mode = |m| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o555);
        // (root is refused nothing: there is no failure to see)
        if std::fs::write(locked.join("probe"), b"").is_err() {
            let before = contents(d.path());
            assert!(move_files(Root::Models, &d, &paths, "vae").is_err());
            assert_eq!(contents(d.path()), before);
            assert!(delete(Root::Models, &d, &paths, true).is_err());
            assert!(d.path().join(&paths[0]).exists(), "back from the trash");
            assert!(trash_items(Root::Models, &d).is_empty());
        }
        mode(0o755);
        std::fs::remove_dir_all(d.path()).unwrap();
    }

    /// The workflows follow a moved model where they name a model, and nowhere else: not in a prompt, a file name
    /// prefix, a note or a title that reads the same.
    #[test]
    fn only_model_inputs_follow_a_move() {
        let g = fresh("inputs");
        let m = "loras/old/m.safetensors";
        let wf = serde_json::json!({
            "nodes": [
                {"id": 1, "type": "Lora", "inputs": {"model": [9, 0], "lora": m, "strength": 100}},
                {"id": 2, "type": "EncodeText", "inputs": {"prompt": "loras/old"}},
                {"id": 3, "type": "EncodeText", "inputs": {"prompt": m}},
                {"id": 4, "type": "SaveImage", "inputs": {"filename_prefix": "loras/old/x"}},
                {"id": 5, "type": "some-plugin/Blend", "inputs": {"first": m, "second": "loras/old/x", "third": format!("like\n{m}")}},
                {"id": 6, "type": "Lora", "inputs": {"lora": "{{ mine }}"}}
            ],
            "editor": {
                "nodes": {"2": {"title": "loras/old"}},
                "notes": [{"text": m}],
                "values": {
                    "20": {"kind": "\u{0}value:Lora\u{2}lora", "value": m},
                    "21": {"kind": "\u{0}value:SaveImage\u{2}filename_prefix", "value": "loras/old/x"},
                    "22": {"kind": "\u{0}value:SaveImage\u{2}filename_prefix", "value": m}
                },
                "value_wires": [[21, 4, "filename_prefix"], [22, 1, "lora"]],
                "vars": [
                    {"name": "mine", "kind": "list", "value": format!("{m}\nloras/other.safetensors")},
                    {"name": "style", "value": m}
                ]
            },
            "source": {"nodes": [
                {"id": 1, "type": "Lora", "inputs": {"lora": m}},
                {"id": 2, "type": "EncodeText", "inputs": {"prompt": m}}
            ]}
        });
        std::fs::write(g.path().join("a.json"), wf.to_string()).unwrap();
        // (it names no model: a prompt reads as one)
        let prompt = serde_json::json!({"nodes": [{"id": 1, "type": "EncodeText", "inputs": {"prompt": m}}]});
        std::fs::write(g.path().join("prompt.json"), prompt.to_string()).unwrap();
        let uses = model_uses(&g);
        assert_eq!(uses[m], ["a"]);
        assert_eq!(uses["loras/other.safetensors"], ["a"], "a variable a loader takes");
        assert_eq!(rewrite_graphs(&g, &[["loras/old".into(), "loras/new".into()]]), ["a"]);
        let n = "loras/new/m.safetensors";
        let mut want = wf.clone();
        want["nodes"][0]["inputs"]["lora"] = n.into();
        want["nodes"][4]["inputs"]["first"] = n.into();
        want["editor"]["values"]["20"]["value"] = n.into();
        want["editor"]["values"]["22"]["value"] = n.into();
        want["editor"]["vars"][0]["value"] = format!("{n}\nloras/other.safetensors").into();
        want["source"]["nodes"][0]["inputs"]["lora"] = n.into();
        let back = std::fs::read_to_string(g.path().join("a.json")).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&back).unwrap(), want);
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    /// A workflow that follows a move changes in the names alone: its layout, its keys' order and its numbers stay.
    #[test]
    fn a_rewrite_leaves_the_rest_of_the_file() {
        let g = fresh("bytes");
        let wf = concat!(
            "{ \"zeta\": 1.50, \"nodes\" : [\r\n\t{\"type\":\"Lora\",\"id\":1,",
            "\"inputs\":{\"strength\":1e2, \"lora\":\"loras\\/\u{e9}\\\\ \\\"q\\\" [{.safetensors\"}},\r\n",
            "\t{\"type\":\"EncodeText\",\"inputs\":{\"prompt\":\"a \\u00e9 \\\"b\\\" ] } \u{1f98a}\"}}\r\n],",
            "\"alpha\":[ ], \"o\":{ }, \"t\":true,\"n\":null }\n\n"
        );
        std::fs::write(g.path().join("a.json"), wf).unwrap();
        let from = "loras/\u{e9}\\ \"q\" [{.safetensors";
        assert_eq!(
            rewrite_graphs(&g, &[[from.into(), "vae/new.safetensors".into()]]),
            ["a"]
        );
        let old = "\"loras\\/\u{e9}\\\\ \\\"q\\\" [{.safetensors\"";
        assert!(wf.contains(old));
        assert_eq!(
            std::fs::read_to_string(g.path().join("a.json")).unwrap(),
            wf.replace(old, "\"vae/new.safetensors\"")
        );
        std::fs::remove_dir_all(g.path()).unwrap();
    }

    #[test]
    fn graph_paths_may_have_folders() {
        assert!(graph_path("moss t2i") && graph_path("portraits/moss t2i"));
        assert!(!graph_path("a//b") && !graph_path("../x") && !graph_path("a/.b") && !graph_path("CON/x"));
    }
}
