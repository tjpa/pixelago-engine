//! A frontend's view of the engine: submits graph_run's three jobs to a running pixelago-server over WebSocket and
//! reports each job's time (submit to "done", as the client sees it) and whether the PNG it received is
//! byte-identical to a reference. Then stops a job at its first sampler step, reports how long the stop took, and
//! runs the same graph again (it must reuse what the stopped job finished).
//! Usage: ws_run <ws://host:port> <prompt file> [reference.png]
use std::time::Instant;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let prompt = std::fs::read_to_string(&a[2]).unwrap();
    let graph = |seed: u32| {
        json!({"nodes": [
            {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"}},
            {"id": 21, "type": "LoadDiffusionModel", "inputs": {"file": "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"}},
            {"id": 22, "type": "LoadVAE", "inputs": {"file": "vae/minimax_h3_image_vae_fp16.safetensors"}},
            {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": prompt}},
            {"id": 3, "type": "EmptyLatent", "inputs": {"width": 2048, "height": 2048}},
            {"id": 4, "type": "Sample", "inputs": {"diffusion_model": [21, 0], "positive": [2, 0], "latent": [3, 0], "seed": seed}},
            {"id": 5, "type": "Decode", "inputs": {"vae": [22, 0], "latent": [4, 0]}},
            {"id": 6, "type": "SaveImage", "inputs": {"image": [5, 0], "filename_prefix": "pixelago"}}
        ]})
    };
    let (mut ws, _) = tokio_tungstenite::connect_async(&a[1]).await.expect("no server");
    let hello: Value = match ws.next().await.unwrap().unwrap() {
        Message::Text(t) => serde_json::from_str(&t).unwrap(),
        m => panic!("expected hello, got {m:?}"),
    };
    println!(
        "hello: protocol {}, {} node types",
        hello["protocol"],
        hello["catalog"].as_array().unwrap().len()
    );
    for (label, seed) in [("first run", 7u32), ("same graph again", 7), ("new seed", 8)] {
        let t0 = Instant::now();
        ws.send(Message::text(
            json!({"type": "submit", "graph": graph(seed)}).to_string(),
        ))
        .await
        .unwrap();
        let mut png = None;
        loop {
            match ws.next().await.unwrap().unwrap() {
                Message::Binary(b) => png = Some(b),
                Message::Text(t) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    match v["type"].as_str().unwrap() {
                        "accepted" => println!("{label}: runs {}, reuses {}", v["run"], v["reused"]),
                        "rejected" => println!("{label}: rejected {}", v["errors"]),
                        "node_done" => println!("  node {}: {} ms", v["node"], v["ms"]),
                        "failed" => panic!("{label}: failed: {}", v["error"]),
                        "done" => break,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        println!(
            "  job {:.2} s (client), PNG {} bytes",
            t0.elapsed().as_secs_f64(),
            png.as_ref().map_or(0, |p| p.len())
        );
        if let (Some(p), Some(r), 7) = (&png, a.get(3), seed) {
            println!(
                "  byte-identical to {r}: {}",
                p.as_ref() == std::fs::read(r).unwrap().as_slice()
            );
        }
    }

    // stop a job in the sampler, then run it again
    ws.send(Message::text(json!({"type": "submit", "graph": graph(9)}).to_string()))
        .await
        .unwrap();
    let mut asked = None;
    loop {
        let Message::Text(t) = ws.next().await.unwrap().unwrap() else {
            continue;
        };
        let v: Value = serde_json::from_str(&t).unwrap();
        match v["type"].as_str().unwrap() {
            "progress" if asked.is_none() => {
                println!("stop at sampler step {}", v["step"]);
                ws.send(Message::text(json!({"type": "cancel", "job": v["job"]}).to_string()))
                    .await
                    .unwrap();
                asked = Some(Instant::now());
            }
            "node_done" => println!("  node {} done", v["node"]),
            "stopping" => println!("  stopping"),
            "interrupted" => {
                println!(
                    "  interrupted {:.2} s after the request",
                    asked.unwrap().elapsed().as_secs_f64()
                );
                break;
            }
            "done" | "failed" => panic!("the job ended {t}"),
            _ => {}
        }
    }
    let t0 = Instant::now();
    ws.send(Message::text(json!({"type": "submit", "graph": graph(9)}).to_string()))
        .await
        .unwrap();
    loop {
        let Message::Text(t) = ws.next().await.unwrap().unwrap() else {
            continue;
        };
        let v: Value = serde_json::from_str(&t).unwrap();
        match v["type"].as_str().unwrap() {
            "accepted" => println!("again: runs {}, reuses {}", v["run"], v["reused"]),
            "node_done" => println!("  node {}: {} ms", v["node"], v["ms"]),
            "done" => break,
            "failed" | "interrupted" => panic!("the job ended {t}"),
            _ => {}
        }
    }
    println!("  job {:.2} s (client)", t0.elapsed().as_secs_f64());
}
