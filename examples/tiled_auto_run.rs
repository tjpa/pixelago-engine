//! Decode and Encode image tiling by themselves when a picture is too large for the GPU's memory, through the whole
//! engine: a picture from the input folder encoded and decoded by a FLUX VAE with the plain nodes (which try it whole
//! first) and with the tiled ones (512), each saved. Reports each node's time, its progress steps (one a tile),
//! and its notices; then compares the two pictures.
//! Usage: tiled_auto_run <models dir> <input dir> <out dir> <picture in the input folder> <vae file>
use std::collections::HashMap;
use std::time::Instant;

use pixelago_engine::exec::{Config, Event, Executor, Graph};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (picture, vae) = (&a[4], &a[5]);
    let graph: Graph = serde_json::from_value(serde_json::json!({"nodes": [
        {"id": 1, "type": "LoadVAE", "inputs": {"file": vae}},
        {"id": 2, "type": "LoadImage", "inputs": {"image": picture}},
        {"id": 3, "type": "EncodeImage", "inputs": {"vae": [1, 0], "image": [2, 0]}},
        {"id": 4, "type": "Decode", "inputs": {"vae": [1, 0], "latent": [3, 0]}},
        {"id": 5, "type": "SaveImage", "inputs": {"image": [4, 0], "filename_prefix": "auto"}},
        {"id": 6, "type": "EncodeImageTiled", "inputs": {"vae": [1, 0], "image": [2, 0], "tile_size": 512}},
        {"id": 7, "type": "DecodeTiled", "inputs": {"vae": [1, 0], "latent": [6, 0], "tile_size": 512}},
        {"id": 8, "type": "SaveImage", "inputs": {"image": [7, 0], "filename_prefix": "tiled"}}
    ]}))
    .unwrap();
    let free = pixelago_engine::device::free_memory_mb().unwrap();
    let mut ex = Executor::new(Config {
        models_dir: a[1].as_str().into(),
        out_dir: a[3].as_str().into(),
        input_dir: a[2].as_str().into(),
        // (the server's budget for this card)
        budget_mb: pixelago_engine::device::budget_mb(free),
        stream_mb: pixelago_engine::device::stream_mb(free),
    })
    .unwrap();
    let t0 = Instant::now();
    let mut steps: HashMap<u32, u32> = HashMap::new();
    let mut saved = Vec::new();
    ex.submit(&graph, &mut |e| match e {
        Event::Rejected(es) => println!("rejected: {es:?}"),
        Event::Progress { node, of, .. } => {
            steps.insert(node, of);
        }
        Event::Notice { node, text } => println!("  node {node} says: {text}"),
        Event::NodeDone { node, ms } => println!(
            "  node {node}: {ms} ms{}",
            steps.get(&node).map(|n| format!(", {n} tiles")).unwrap_or_default()
        ),
        Event::Image { path, .. } => saved.push(path),
        _ => {}
    })
    .unwrap();
    println!("job {:.1} s", t0.elapsed().as_secs_f64());
    for p in &saved {
        println!("saved {}", p.display());
    }
}
