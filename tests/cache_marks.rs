//! A frontend's cache marks (protocol 6), as the frontends make them: the engine's cache keys shared by content
//! (graph_core::share_cache), the frontend's request against them (graph_core::marks_request) through the core's
//! check and reuse (graph_core::check, reuse), against the plan the core makes for the same graph with the engine's
//! own text ids. The nodes marked "cached" must be exactly those the next run reuses.

use std::collections::HashMap;

use pixelago_engine::nodes::catalog;
use pixelago_engine::server;
use pixelago_protocol::Graph;
use pixelago_protocol::graph_core::{
    Answer, Key, Marks, Request, Step, check, marks_request, plan, read_nodes, reuse, share_cache,
};
use serde_json::json;

/// Every model file in these graphs is a MOSS-Image one, its VAE FLUX.2's (as the engine reads them from the files' headers).
fn moss(g: &Graph) -> Graph {
    let (r, problems) = pixelago_protocol::graph_core::resolve(&server::catalog(&catalog()), g, &|folder, _| {
        Some(Ok(if folder == "vae" { "FLUX.2" } else { "MOSS-Image" }.into()))
    });
    assert!(problems.is_empty(), "{problems:?}");
    r
}

/// The engine's side: its interned texts (ids it chose, unrelated to any frontend's) and its cache.
struct Engine {
    texts: Vec<String>,
    ids: HashMap<String, u32>,
    cache: Vec<Key>,
    /// what LoadImage's file stamps read as now
    stamps: HashMap<String, String>,
}

impl Engine {
    fn new() -> Engine {
        let mut e = Engine {
            texts: vec![],
            ids: HashMap::new(),
            cache: vec![],
            stamps: HashMap::new(),
        };
        for t in ["an older prompt", "x", "something else"] {
            e.intern(t);
        }
        e
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(i) = self.ids.get(s) {
            return *i;
        }
        self.texts.push(s.into());
        self.ids.insert(s.into(), self.texts.len() as u32 - 1);
        self.texts.len() as u32 - 1
    }

    /// Plans a graph as the executor does, keeps its cache as the executor does (the latest job's outputs), and
    /// answers the ids of the nodes the plan reuses.
    fn run(&mut self, g: &Graph) -> Vec<u32> {
        let g = &moss(g);
        let cat = server::catalog(&catalog());
        let stamps = self.stamps.clone();
        let (nodes, problems) = read_nodes(&cat, g, &mut |t, _, s: &str| {
            if t.name == "LoadImage" {
                self.intern(&format!("{s}\0{}", stamps.get(s).cloned().unwrap_or_default()))
            } else {
                self.intern(s)
            }
        });
        assert!(problems.is_empty());
        let req = Request {
            types: catalog().iter().map(|k| k.node_type()).collect(),
            nodes,
            cache: self.cache.clone(),
            resident: vec![],
            parts: vec![],
            part_floor_mb: 0,
            need_mb: vec![],
            stream_mb: 0,
            passes: vec![],
            host_mb: u32::MAX,
            budget_mb: 24000,
        };
        let Answer::Plan(p) = plan(&req) else {
            panic!("the engine rejects the graph")
        };
        // as the executor does: drop what the plan drops, keep what each running node makes
        self.cache.retain(|k| !p.drop_cache.contains(k));
        for s in &p.steps {
            if let Step::Run { key: Some(k), .. } = s
                && !self.cache.contains(k)
            {
                self.cache.push(k.clone());
            }
        }
        p.steps
            .iter()
            .filter_map(|s| match s {
                Step::Reuse { node, .. } => Some(g.nodes[*node].id),
                _ => None,
            })
            .collect()
    }
}

/// The frontend's side: the nodes it marks "cached" for a graph, given the engine's shared cache.
fn marks(e: &Engine, g: &Graph) -> Vec<u32> {
    let g = &moss(g);
    let cat = server::catalog(&catalog());
    let shared = share_cache(&e.cache, &|id| e.texts[id as usize].clone());
    let (req, read) = marks_request(&cat, g, &shared);
    assert!(read.is_empty());
    let req = req.unwrap();
    let m = Marks {
        answer: Answer::Errors(check(&req)),
        reused: reuse(&req),
    };
    assert_eq!(m.answer, Answer::Errors(vec![]));
    m.reused_ids(g)
}

fn graph(v: serde_json::Value) -> Graph {
    serde_json::from_value(v).unwrap()
}

#[test]
fn marks_are_what_the_next_run_reuses() {
    let mut e = Engine::new();
    let mut moss = json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "t"}},
        {"id": 11, "type": "LoadDiffusionModel", "inputs": {"file": "d"}},
        {"id": 12, "type": "LoadVAE", "inputs": {"file": "v"}},
        {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "a fox"}},
        {"id": 3, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "blurry"}},
        {"id": 4, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
        {"id": 5, "type": "Sample", "inputs": {"diffusion_model": [11, 0], "positive": [2, 0], "negative": [3, 0], "latent": [4, 0], "seed": 42, "sampler": "euler"}},
        {"id": 6, "type": "Decode", "inputs": {"vae": [12, 0], "latent": [5, 0]}},
        {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": "x"}}
    ]});
    // nothing cached yet: nothing marked, nothing reused
    assert_eq!(marks(&e, &graph(moss.clone())), Vec::<u32>::new());
    assert_eq!(e.run(&graph(moss.clone())), Vec::<u32>::new());
    // only Save image's prefix changed: the decoded image is marked, and reused; the nodes behind it are not needed
    // at all (neither run nor reused: law steps_only_live)
    moss["nodes"][8]["inputs"]["filename_prefix"] = json!("fox");
    let marked = marks(&e, &graph(moss.clone()));
    assert_eq!(marked, vec![6]);
    assert_eq!(e.run(&graph(moss.clone())), marked);
    // the prompt changed: the loaders, the negative and the latent stay; the rest reruns
    moss["nodes"][3]["inputs"]["prompt"] = json!("a red fox");
    let marked = marks(&e, &graph(moss.clone()));
    assert_eq!(marked, vec![1, 11, 12, 3, 4]);
    assert_eq!(e.run(&graph(moss.clone())), marked);
    // a text the engine never saw ("a red fox" is new to it, then known) and one it saw before this cache
    moss["nodes"][3]["inputs"]["prompt"] = json!("an older prompt");
    let marked = marks(&e, &graph(moss.clone()));
    assert_eq!(marked, vec![1, 11, 12, 3, 4]);
    assert_eq!(e.run(&graph(moss.clone())), marked);
}

#[test]
fn an_input_image_matches_by_name() {
    let mut e = Engine::new();
    e.stamps.insert("cat.png".into(), "t1/100".into());
    let mut g = json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "t"}},
        {"id": 11, "type": "LoadDiffusionModel", "inputs": {"file": "d"}},
        {"id": 12, "type": "LoadVAE", "inputs": {"file": "v"}},
        {"id": 2, "type": "LoadImage", "inputs": {"image": "cat.png"}},
        {"id": 3, "type": "SaveImage", "inputs": {"image": [2, 0], "filename_prefix": "x"}}
    ]});
    e.run(&graph(g.clone()));
    g["nodes"][4]["inputs"]["filename_prefix"] = json!("y");
    let marked = marks(&e, &graph(g.clone()));
    assert_eq!(marked, vec![2]);
    assert_eq!(e.run(&graph(g.clone())), marked);
    // another image: not marked
    g["nodes"][3]["inputs"]["image"] = json!("dog.png");
    assert_eq!(marks(&e, &graph(g.clone())), Vec::<u32>::new());
}
