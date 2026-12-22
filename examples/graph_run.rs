//! A graph through the whole engine: the graph core plans it, the executor runs it. Submits a MiniMax-H3 graph, the
//! same graph again, then one with a new seed, and reports what ran and what came from the cache.
//! Usage: graph_run <models dir> <out dir> <prompt file> [reference.png]
use std::time::Instant;

use pixelago_engine::exec::{Config, Event, Executor, Graph};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let prompt = std::fs::read_to_string(&a[3]).unwrap();
    let graph = |seed: u32| -> Graph {
        serde_json::from_value(serde_json::json!({"nodes": [
            {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"}},
            {"id": 21, "type": "LoadDiffusionModel", "inputs": {"file": "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"}},
            {"id": 22, "type": "LoadVAE", "inputs": {"file": "vae/minimax_h3_image_vae_fp16.safetensors"}},
            {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": prompt}},
            {"id": 3, "type": "EmptyLatent", "inputs": {"width": 2048, "height": 2048}},
            {"id": 4, "type": "Sample", "inputs": {"diffusion_model": [21, 0], "positive": [2, 0], "latent": [3, 0], "seed": seed}},
            {"id": 5, "type": "Decode", "inputs": {"vae": [22, 0], "latent": [4, 0]}},
            {"id": 6, "type": "SaveImage", "inputs": {"image": [5, 0], "filename_prefix": "pixelago"}}
        ]})).unwrap()
    };
    let mut ex = Executor::new(Config {
        models_dir: a[1].as_str().into(),
        out_dir: a[2].as_str().into(),
        input_dir: "input".into(),
        budget_mb: 24_000,
        stream_mb: pixelago_engine::device::STREAM_MB,
    })
    .unwrap();
    for (label, seed) in [("first run", 7u32), ("same graph again", 7), ("new seed", 8)] {
        let t0 = Instant::now();
        let mut last = None;
        ex.submit(&graph(seed), &mut |e| match e {
            Event::Accepted { run, reused } => println!("{label}: runs {run:?}, reuses {reused:?}"),
            Event::Rejected(es) => println!("{label}: rejected: {es:?}"),
            Event::NodeDone { node, ms } => println!("  node {node}: {ms} ms"),
            Event::Image { path, .. } => last = Some(path),
            _ => {}
        })
        .unwrap();
        println!("  job {:.2} s", t0.elapsed().as_secs_f64());
        if let (Some(p), Some(r), 7) = (&last, a.get(5), seed) {
            println!(
                "  byte-identical to {r}: {}",
                std::fs::read(p).unwrap() == std::fs::read(r).unwrap()
            );
        }
    }
}
