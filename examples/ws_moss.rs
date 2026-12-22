//! A MOSS-Image graph through a running pixelago-server: a first run, the same graph again (only the save runs), then
//! a new seed; reports each job's time at the client and writes the PNGs it receives.
//! Usage: ws_moss <ws://host:port> <prompt file> <out dir>
//! WS_SAMPLER=1 samples with er_sde; WS_LORA=<file under the models folder> [WS_LORA_STRENGTH=100] adds a LoRA;
//! WS_CONTROL=<colour.png>,<depth.png> (under the server's input folder) adds colour/depth control (with WS_LORA set to
//! the control LoRA); WS_EDIT=<reference.png> (under the input folder) encodes both prompts with it for an edit LoRA
//! (the prompt file then holds the instruction).
use std::time::Instant;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let prompt = std::fs::read_to_string(&a[2]).unwrap();
    std::fs::create_dir_all(&a[3]).unwrap();
    let sampler: u32 = std::env::var("WS_SAMPLER").map_or(0, |v| v.parse().unwrap());
    let scheduler: u32 = std::env::var("WS_SCHEDULER").map_or(0, |v| v.parse().unwrap());
    let lora = std::env::var("WS_LORA").ok();
    let strength: u32 = std::env::var("WS_LORA_STRENGTH").map_or(100, |v| v.parse().unwrap());
    let control = std::env::var("WS_CONTROL").ok();
    let edit = std::env::var("WS_EDIT").ok();
    let graph = |seed: u32| {
        let (pos, neg) = if control.is_some() {
            (json!([11, 0]), json!([11, 1]))
        } else {
            (json!([2, 0]), json!([3, 0]))
        };
        let maps: Vec<&str> = control
            .as_deref()
            .map(|c| c.split(',').collect())
            .unwrap_or_else(|| vec!["", ""]);
        let encode = if edit.is_some() { "EncodeEdit" } else { "EncodeText" };
        let ein = |p: &str| {
            if edit.is_some() {
                json!({"text_encoder": [1, 0], "prompt": p, "vae": [22, 0], "image": [12, 0]})
            } else {
                json!({"text_encoder": [1, 0], "prompt": p})
            }
        };
        json!({"nodes": [
            {"id": 12, "type": "LoadImage", "inputs": {"image": edit.clone().unwrap_or_default()}},
            {"id": 9, "type": "LoadImage", "inputs": {"image": maps[0]}},
            {"id": 10, "type": "LoadImage", "inputs": {"image": maps[1]}},
            {"id": 11, "type": "ControlMOSS", "inputs": {"positive": [2, 0], "negative": [3, 0], "vae": [22, 0], "color_map": [9, 0],
                "depth_map": [10, 0], "strength": 100, "start": 0, "end": 1000}},
            {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "text_encoders/qwen3.5_9b_int8_convrot.safetensors"}},
            {"id": 21, "type": "LoadDiffusionModel", "inputs": {"file": "diffusion_models/moss_image_base_int8_convrot.safetensors"}},
            {"id": 22, "type": "LoadVAE", "inputs": {"file": "vae/flux2-vae_small.safetensors"}},
            {"id": 2, "type": encode, "inputs": ein(&prompt)},
            {"id": 3, "type": encode, "inputs": ein("nsfw, worst quality, bad anatomy, watermark, jpeg artifact")},
            {"id": 4, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
            {"id": 5, "type": "Sample", "inputs": {"diffusion_model": if lora.is_some() { json!([8, 0]) } else { json!([21, 0]) },
                "positive": pos, "negative": neg, "latent": [4, 0],
                "seed": seed, "steps": 25, "cfg": 250, "skip_layer_guidance": 1, "sampler": sampler, "scheduler": scheduler}},
            {"id": 8, "type": "Lora", "inputs": {"diffusion_model": [21, 0], "lora": lora.clone().unwrap_or_default(), "strength": strength}},
            {"id": 6, "type": "Decode", "inputs": {"vae": [22, 0], "latent": [5, 0]}},
            {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": "moss"}}
        ]})
    };
    let (mut ws, _) = tokio_tungstenite::connect_async(&a[1]).await.expect("no server");
    ws.next().await; // hello
    for (label, seed) in [("first run", 42u32), ("same graph again", 42), ("new seed", 43)] {
        let t0 = Instant::now();
        ws.send(Message::text(
            json!({"type": "submit", "graph": graph(seed)}).to_string(),
        ))
        .await
        .unwrap();
        loop {
            match ws.next().await.unwrap().unwrap() {
                Message::Binary(b) => std::fs::write(format!("{}/seed{seed}.png", a[3]), &b).unwrap(),
                Message::Text(t) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    match v["type"].as_str().unwrap() {
                        "accepted" => println!("{label}: runs {}, reuses {}", v["run"], v["reused"]),
                        "rejected" => panic!("{label}: rejected {}", v["errors"]),
                        "node_done" => println!("  node {}: {} ms", v["node"], v["ms"]),
                        "failed" => panic!("{label}: failed: {}", v["error"]),
                        "done" => break,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        println!("  job {:.2} s (client)", t0.elapsed().as_secs_f64());
    }
}
