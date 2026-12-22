//! Golden graphs: workflows as Pixelago saved them (tests/golden, frozen copies of the built-in templates), which
//! every later engine must still read and check without a problem. A node type or input renamed or taken away, a
//! choice dropped, a range narrowed, a wire's type changed: any of them fails here, before it fails a saved workflow.
//! A golden graph is never edited to make this pass; a change that breaks one is a change to think again about.
//!
//! Each model file's family is as the engine read it from the file's header (families.json), so no model is needed.

use std::collections::HashMap;

use pixelago_engine::graph::{check_problems, check_request};
use pixelago_engine::nodes::catalog;
use pixelago_engine::server;
use pixelago_protocol::graph_core::Answer;
use pixelago_protocol::{Graph, Problem, code};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");

/// The problems the engine finds in `g` (resolving its generic nodes by `families`), as Rejected would say them; and
/// the inputs resolving drops, as values left from another family, which in a golden graph are a renamed input's
/// values lost without a word.
fn problems(g: &Graph, families: &HashMap<String, String>) -> Vec<Problem> {
    let cat = server::catalog(&catalog());
    let family_of = |_: &str, file: &str| families.get(file).map(|f| Ok(f.clone()));
    let (resolved, mut read) = pixelago_protocol::graph_core::resolve(&cat, g, &family_of);
    for (n, r) in g.nodes.iter().zip(&resolved.nodes) {
        let Some(t) = cat.iter().find(|t| t.name == r.kind) else {
            continue;
        };
        for k in n.inputs.keys().filter(|k| !t.inputs.iter().any(|i| &i.name == *k)) {
            read.push(Problem {
                node: Some(n.id),
                input: Some(k.clone()),
                message: format!("{} has no such input: its value would be dropped", r.kind),
                code: None,
            });
        }
    }
    let (req, more) = check_request(&cat, &resolved);
    read.extend(more);
    let Some(req) = req else { return read };
    let a = Answer::Errors(pixelago_engine::graph::check(&req));
    check_problems(&cat, &resolved, &req, read, &a)
}

#[test]
fn every_golden_graph_still_reads_and_checks() {
    let families: HashMap<String, String> =
        serde_json::from_str(&std::fs::read_to_string(format!("{DIR}/families.json")).unwrap()).unwrap();
    let mut names: Vec<_> = std::fs::read_dir(DIR)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".json") && n != "families.json")
        .collect();
    names.sort();
    assert!(names.len() >= 26, "the golden graphs are missing: {names:?}");
    let mut failed = vec![];
    for name in &names {
        let text = std::fs::read_to_string(format!("{DIR}/{name}")).unwrap();
        let g: Graph = match serde_json::from_str(&text) {
            Ok(g) => g,
            Err(e) => {
                failed.push(format!("{name}: unreadable: {e}"));
                continue;
            }
        };
        // every model file it names has its family here (a new golden graph's files are added to families.json)
        for n in &g.nodes {
            for v in n.inputs.values() {
                if let pixelago_protocol::Input::Text(t) = v
                    && t.ends_with(".safetensors")
                    && !t.starts_with("loras/")
                    && !families.contains_key(t)
                {
                    failed.push(format!("{name}: {t} has no family in families.json"));
                }
            }
        }
        // (a template leaves the picture to edit for the person to choose: "choose a file" is how it was saved)
        for p in problems(&g, &families)
            .into_iter()
            .filter(|p| p.code.as_deref() != Some(code::NO_FILE))
        {
            failed.push(format!("{name}: node {:?} input {:?}: {}", p.node, p.input, p.message));
        }
    }
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}

/// The files Pixelago offers to fetch are listed under the family the engine reads from them, where a golden graph
/// uses them (families.json).
#[test]
fn listed_files_are_of_the_family_they_are_listed_for() {
    let families: HashMap<String, String> =
        serde_json::from_str(&std::fs::read_to_string(format!("{DIR}/families.json")).unwrap()).unwrap();
    let mut checked = 0;
    for (_, family, files) in pixelago_protocol::models::FILES {
        for d in *files {
            if let Some(f) = families.get(d.file) {
                assert_eq!(f, family, "{}", d.file);
                checked += 1;
            }
        }
    }
    assert!(checked >= 20, "only {checked} listed files are in families.json");
}

/// The golden pictures (the app's tests/golden): an 8 x 8 picture in each format Save image writes a graph
/// into, with a golden graph inside, as the engine wrote them. Made once and kept: never made again to make a test
/// pass (a frontend that cannot read them cannot read pictures people have saved). Run with `--ignored` only to add a
/// format, into a fresh folder.
#[test]
#[ignore]
fn make_golden_pictures() {
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/golden-pictures");
    std::fs::create_dir(&out).expect("a fresh folder");
    let g: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{DIR}/moss-text-to-image.json")).unwrap()).unwrap();
    let graph = serde_json::to_string(&g).unwrap();
    let rgb: Vec<u8> = (0..8 * 8).flat_map(|i| [i as u8 * 4, 255 - i as u8 * 4, 128]).collect();
    use pixelago_engine::{picture, png};
    for (name, bytes) in [
        (
            "saved.png",
            png::encode_rgb_text(&rgb, 8, 8, &[("pixelago", &graph)]).unwrap(),
        ),
        ("saved.webp", picture::encode_webp(&rgb, 3, 8, 8, &graph).unwrap()),
        ("saved.tif", picture::encode_tiff(&rgb, 3, 8, 8, &graph).unwrap()),
    ] {
        std::fs::write(out.join(name), bytes).unwrap();
    }
}

/// Every name in the catalog keeps to the naming rule (docs/graph-format.md, Names): a built-in type is capitalised
/// words of letters and digits, with a family after `·` when the engine resolved it; never a `/`, which is a plugin's;
/// an input is lower-case words joined by `_`, once per type.
#[test]
fn every_name_keeps_to_the_naming_rule() {
    let cat = server::catalog(&catalog());
    let type_ok = |n: &str| {
        let base = n.split_once('·').map_or(n, |(b, fam)| {
            assert!(!fam.is_empty(), "{n}: no family after ·");
            b
        });
        base.starts_with(|c: char| c.is_ascii_uppercase()) && base.chars().all(|c| c.is_ascii_alphanumeric())
    };
    let input_ok = |n: &str| {
        n.starts_with(|c: char| c.is_ascii_lowercase())
            && n.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            && !n.ends_with('_')
            && !n.contains("__")
    };
    let mut bad = vec![];
    for t in &cat {
        if !type_ok(&t.name) || t.name.contains('/') {
            bad.push(format!("type {:?}", t.name));
        }
        let mut seen = std::collections::HashSet::new();
        for i in &t.inputs {
            if !input_ok(&i.name) || !seen.insert(&i.name) {
                bad.push(format!("{}: input {:?}", t.name, i.name));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
