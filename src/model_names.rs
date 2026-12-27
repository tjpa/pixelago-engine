//! The places in a saved workflow that name a model file, found and changed in the file's own text: what is not a
//! model's name (a prompt or a file name prefix that reads the same, the layout, the keys' order, how a number is
//! written) stays as it is, byte for byte.
//!
//! A model is named by (docs/graph-format.md):
//! - a node's input the catalog says names a file of a model folder (`InputUi::folder`);
//! - an input the catalog does not have (a newer engine's, a plugin's), if its text ends as a model file's name does;
//! - the frontend's part (`editor`): a value node wired into such an input, or shaped as one, and a variable such an
//!   input takes whole (`{{name}}`; a list's items are its lines);
//! - the same in `source`, the workflow a run was made from.

use std::ops::Range;

use crate::files::{MODEL_FOLDERS, moved_text};

/// A JSON value: where its texts are in the document.
enum Json {
    /// a text, with its quotes
    Text(Range<usize>),
    List(Vec<Json>),
    Object(Vec<(String, Json)>),
    /// a number, `true`, `false` or `null`
    Other(Range<usize>),
}

impl Json {
    /// A document's (None: it is not JSON).
    fn read(text: &str) -> Option<Json> {
        // (checked first, how deep it goes too: `value` reads only what is well formed)
        serde_json::from_str::<serde_json::Value>(text).ok()?;
        Some(Json::value(text, &mut 0))
    }

    fn value(text: &str, at: &mut usize) -> Json {
        let b = text.as_bytes();
        let skip = |at: &mut usize, those: &[u8]| {
            while b.get(*at).is_some_and(|c| those.contains(c)) {
                *at += 1;
            }
        };
        const BETWEEN: &[u8] = b" \t\r\n,:";
        skip(at, BETWEEN);
        let start = *at;
        match b[start] {
            b'"' => {
                *at += 1;
                while b[*at] != b'"' {
                    *at += if b[*at] == b'\\' { 2 } else { 1 };
                }
                *at += 1;
                Json::Text(start..*at)
            }
            open @ (b'[' | b'{') => {
                *at += 1;
                let (mut list, mut object) = (Vec::new(), Vec::new());
                loop {
                    skip(at, BETWEEN);
                    if matches!(b[*at], b']' | b'}') {
                        *at += 1;
                        break;
                    }
                    let v = Json::value(text, at);
                    if open == b'[' {
                        list.push(v);
                    } else {
                        object.push((v.text(text).unwrap_or_default(), Json::value(text, at)));
                    }
                }
                if open == b'[' {
                    Json::List(list)
                } else {
                    Json::Object(object)
                }
            }
            _ => {
                while b.get(*at).is_some_and(|c| !b" \t\r\n,]}".contains(c)) {
                    *at += 1;
                }
                Json::Other(start..*at)
            }
        }
    }

    /// What a text says.
    fn text(&self, doc: &str) -> Option<String> {
        match self {
            Json::Text(r) => serde_json::from_str(&doc[r.clone()]).ok(),
            _ => None,
        }
    }

    /// An object's value (of a key written twice, the last: as any reader takes it).
    fn get(&self, key: &str) -> Option<&Json> {
        self.entries().iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn entries(&self) -> &[(String, Json)] {
        match self {
            Json::Object(o) => o,
            _ => &[],
        }
    }

    fn items(&self) -> &[Json] {
        match self {
            Json::List(l) => l,
            _ => &[],
        }
    }

    /// A node's id, as a key of the frontend's part writes it.
    fn id<'a>(&self, doc: &'a str) -> Option<&'a str> {
        match self {
            Json::Other(r) => Some(&doc[r.clone()]),
            _ => None,
        }
    }
}

/// Whether an input names a model file.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Takes {
    /// it does not: a prompt, a file name prefix, an image...
    Other,
    /// the catalog does not have it: it does if its text ends as a model file's name does
    Unknown,
    Model,
}

/// What the input `input` of the node type `kind` takes.
fn takes(catalog: &[crate::nodes::Kind], kind: &str, input: &str) -> Takes {
    let known = catalog
        .iter()
        .any(|k| k.name == kind && k.inputs.iter().any(|(n, _)| *n == input));
    if !known {
        return Takes::Unknown;
    }
    match crate::nodes::input_ui(kind, input).folder {
        Some(f) if MODEL_FOLDERS.contains(&f.as_str()) => Takes::Model,
        _ => Takes::Other,
    }
}

/// A text that names a model.
struct Place {
    at: Range<usize>,
    text: String,
    takes: Takes,
    /// a variable's value: each line may be a name
    lines: bool,
}

fn is_model_file(name: &str) -> bool {
    name.to_lowercase().ends_with(".safetensors")
}

impl Place {
    /// The texts in it that may each be a name.
    fn parts(&self) -> Vec<&str> {
        if self.lines {
            self.text.split('\n').map(str::trim).collect()
        } else {
            vec![&self.text]
        }
    }

    /// Whether `part`, one of its parts, names a model.
    fn is_name(&self, part: &str) -> bool {
        self.takes == Takes::Model || is_model_file(part)
    }

    /// The text with the moved models named where they went (None: nothing in it moved).
    fn moved(&self, moves: &[[String; 2]]) -> Option<String> {
        let moved = |part: &str| moved_text(part, moves).filter(|_| self.is_name(part));
        if !self.lines {
            return moved(&self.text);
        }
        let lines: Vec<String> = self
            .text
            .split('\n')
            .map(|line| match moved(line.trim()) {
                Some(to) => line.replacen(line.trim(), &to, 1),
                None => line.to_string(),
            })
            .collect();
        Some(lines.join("\n")).filter(|t| *t != self.text)
    }
}

/// The variable a text takes whole: `{{name}}`.
fn variable(text: &str) -> Option<&str> {
    Some(text.trim().strip_prefix("{{")?.strip_suffix("}}")?.trim())
}

/// The value nodes' kinds, as the frontend writes them: this, the type and the field each is shaped as, and a U+0002
/// between the two.
const VALUE_KIND: &str = "\u{0}value:";

/// Adds the places in the workflow `g` (a part of the document `doc`) that name a model.
fn places_in(doc: &str, g: &Json, catalog: &[crate::nodes::Kind], out: &mut Vec<Place>) {
    let first = out.len();
    let mut add = |v: &Json, takes: Takes| {
        if let (Json::Text(at), Some(text)) = (v, v.text(doc))
            && takes != Takes::Other
        {
            out.push(Place {
                at: at.clone(),
                text,
                takes,
                lines: false,
            });
        }
    };
    let nodes = g.get("nodes").map_or(&[][..], Json::items);
    let kind_of = |n: &Json| n.get("type").and_then(|t| t.text(doc)).unwrap_or_default();
    for n in nodes {
        let kind = kind_of(n);
        for (input, v) in n.get("inputs").map_or(&[][..], Json::entries) {
            add(v, takes(catalog, &kind, input));
        }
    }
    if let Some(editor) = g.get("editor") {
        // the value nodes: each by what it is wired into, or if nothing by what it is shaped as
        let wires = editor.get("value_wires").map_or(&[][..], Json::items);
        for (id, v) in editor.get("values").map_or(&[][..], Json::entries) {
            let wired = wires.iter().filter_map(|w| match w.items() {
                [from, to, field] if from.id(doc) == Some(id.as_str()) => {
                    let node = nodes
                        .iter()
                        .find(|n| n.get("id").and_then(|i| i.id(doc)) == to.id(doc))?;
                    Some(takes(catalog, &kind_of(node), &field.text(doc)?))
                }
                _ => None,
            });
            let shaped = || {
                let kind = v.get("kind").and_then(|k| k.text(doc)).unwrap_or_default();
                let of = kind.strip_prefix(VALUE_KIND).and_then(|k| k.split_once('\u{2}'));
                of.map_or(Takes::Unknown, |(kind, field)| takes(catalog, kind, field))
            };
            if let Some(value) = v.get("value") {
                add(value, wired.max().unwrap_or_else(shaped));
            }
        }
        // the variables those take (so a value node's too)
        let taken: Vec<(String, Takes)> = out[first..]
            .iter()
            .filter_map(|p| Some((variable(&p.text)?.to_string(), p.takes)))
            .collect();
        for var in editor.get("vars").map_or(&[][..], Json::items) {
            let name = var.get("name").and_then(|n| n.text(doc)).unwrap_or_default();
            let by = taken.iter().filter(|(n, _)| *n == name).map(|(_, t)| *t).max();
            if let (Some(by), Some(v)) = (by, var.get("value"))
                && let (Json::Text(at), Some(text)) = (v, v.text(doc))
            {
                out.push(Place {
                    at: at.clone(),
                    text,
                    takes: by,
                    lines: true,
                });
            }
        }
    }
    if let Some(source) = g.get("source") {
        places_in(doc, source, catalog, out);
    }
}

fn places(doc: &str, catalog: &[crate::nodes::Kind]) -> Vec<Place> {
    let mut out = Vec::new();
    if let Some(g) = Json::read(doc) {
        places_in(doc, &g, catalog, &mut out);
    }
    out
}

/// The model files the workflow `doc` names, each once.
pub fn named(doc: &str, catalog: &[crate::nodes::Kind]) -> Vec<String> {
    let mut names: Vec<String> = places(doc, catalog)
        .iter()
        .flat_map(Place::parts)
        .filter(|n| is_model_file(n))
        .map(String::from)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The workflow `doc` naming moved models where they went (None: it names none of them).
pub fn follow(doc: &str, catalog: &[crate::nodes::Kind], moves: &[[String; 2]]) -> Option<String> {
    let mut places = places(doc, catalog);
    // (from the last to the first, so those still to change stay where they were found)
    places.sort_by_key(|p| std::cmp::Reverse(p.at.start));
    let mut new = doc.to_string();
    let mut changed = false;
    for p in &places {
        if let Some(text) = p.moved(moves) {
            new.replace_range(p.at.clone(), &serde_json::Value::String(text).to_string());
            changed = true;
        }
    }
    changed.then_some(new)
}
