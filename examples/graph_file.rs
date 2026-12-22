//! A graph file (a template's or a saved graph's JSON) through the whole engine, with the GPU budget and streaming
//! window the server works out from what is free; reports each node's time, the job's, and the host and GPU memory
//! the weight store held after it. Runs it twice (or N times) when asked, each time after the first with every seed one more (a warm run:
//! the models and the encoded prompts come from the cache, the sampling runs again). LoadImage nodes with no image
//! take `--image <file in the input dir>`.
//! Usage: graph_file <models dir> <out dir> <graph.json>
//!        [--twice | --runs <N>] [--new-prompt] [--image <name>] [--input <dir>] [--release-text-encoders] [--free-mb <N>] [--parts]
use std::path::PathBuf;
use std::time::Instant;

use pixelago_engine::device;
use pixelago_engine::exec::{Config, Event, Executor, Graph};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let flag = |n: &str| {
        a.iter()
            .position(|x| x == n)
            .and_then(|i| a.get(i + 1))
            .map(PathBuf::from)
    };
    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[3]).unwrap()).unwrap();
    let image = a
        .iter()
        .position(|x| x == "--image")
        .and_then(|i| a.get(i + 1))
        .cloned();
    for n in doc["nodes"].as_array_mut().unwrap() {
        if n["type"] == "LoadImage" && n["inputs"]["image"] == "" && image.is_some() {
            n["inputs"]["image"] = serde_json::json!(image.clone().unwrap());
        }
    }
    // `--new-prompt`: each run after the first also ends every prompt with its number (a new prompt to encode)
    let new_prompt = a.iter().any(|x| x == "--new-prompt");
    let graph = |bump: u64| -> Graph {
        let mut d = doc.clone();
        for n in d["nodes"].as_array_mut().unwrap() {
            if let Some(s) = n["inputs"]["seed"].as_u64() {
                n["inputs"]["seed"] = serde_json::json!(s + bump);
            }
            if new_prompt
                && bump > 0
                && let Some(p) = n["inputs"]["prompt"].as_str()
            {
                n["inputs"]["prompt"] = serde_json::json!(format!("{p} ({bump})"));
            }
        }
        serde_json::from_value(d).unwrap()
    };
    // `--free-mb N` plans as if the card had N MB free (a smaller card's plan on a larger one).
    let real_free = device::free_memory_mb().expect("no CUDA driver");
    let free = match flag("--free-mb") {
        Some(n) => n
            .to_str()
            .and_then(|n| n.parse().ok())
            .expect("--free-mb takes a number of MB"),
        None => real_free,
    };
    let cfg = Config {
        models_dir: a[1].as_str().into(),
        out_dir: a[2].as_str().into(),
        input_dir: flag("--input").unwrap_or_else(|| PathBuf::from("input")).into(),
        budget_mb: device::budget_mb(free),
        stream_mb: device::stream_mb(free),
    };
    println!(
        "GPU: {free} MB free; models may use {} MB, streamed layers {} MB more",
        cfg.budget_mb, cfg.stream_mb
    );
    let mut ex = Executor::new(cfg).unwrap();
    ex.budget_from_free(free);
    ex.pretend_free(real_free);
    ex.hold_in_part(a.iter().any(|x| x == "--parts"));
    ex.set_release_text_encoders(a.iter().any(|x| x == "--release-text-encoders"));
    let runs = match flag("--runs") {
        Some(n) => n.to_str().and_then(|n| n.parse().ok()).expect("--runs takes a number"),
        None if a.iter().any(|x| x == "--twice") => 2,
        None => 1,
    };
    for run in 1..=runs {
        let t0 = Instant::now();
        let r = ex.submit(&graph(run - 1), &mut |e| match e {
            Event::Rejected(es) => println!("rejected: {es:?}"),
            Event::NodeDone { node, ms } => println!("  node {node}: {ms} ms"),
            Event::Image { path, .. } => println!("  image {}", path.display()),
            Event::Text { node, text } => println!("  node {node} shows:\n{text}"),
            Event::Notice { node, text } => println!("  node {node} notice: {text}"),
            _ => {}
        });
        let (h, g) = ex.e.weights.held();
        println!(
            "run {run}: {:?} in {:.1} s; the weight store holds {:.1} GB of host memory, {:.1} GB on the GPU",
            r.err(),
            t0.elapsed().as_secs_f64(),
            h as f64 / 1e9,
            g as f64 / 1e9
        );
    }
}
