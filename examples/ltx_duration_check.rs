//! LTX-2.5's duration model against recorded values: from the recorded prompt after the connectors, and with a diffusion
//! model from the text encoder's features through its own connectors.
//! Usage: ltx_duration_check <duration model file> <diffusion model file or "-"> <ref dir>...
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::dit::Dit;
use pixelago_engine::models::ltx::duration::{Duration, frames_within};
use pixelago_engine::models::ltx::te::Features;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::tensor::Tensor;
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    let bytes = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let values = bytes.chunks_exact(4);
    values.map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let model = Duration::load(&Checkpoint::open(&a[1]).unwrap()).unwrap();
    println!("loaded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let dit = (a[2] != "-").then(|| {
        let e = Engine::new(0).unwrap();
        let dit = Dit::load(&e, &a[2], Residency::Park).unwrap();
        (e, dit)
    });
    for dir in &a[3..] {
        let get = |n: &str| read(&format!("{dir}/{n}.f32"));
        let text = std::fs::read_to_string(format!("{dir}/duration.json")).unwrap();
        let want: serde_json::Value = serde_json::from_str(&text).unwrap();
        let exact = want["seconds_f64"].as_f64().unwrap();
        let (v, s) = (get("ctx_v"), get("ctx_a"));
        let t0 = Instant::now();
        let got = model.seconds(&v, &s).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let frames = frames_within(got, 24.0, 1.0, 20.0);
        println!(
            "{dir}: {got:.4} s, {frames} frames in {ms:.1} ms; recorded {exact:.4} s (f64), {} frames; {:.1e} off",
            want["frames"],
            (got / exact - 1.0).abs()
        );
        assert_eq!(Some(frames as u64), want["frames"].as_u64());
        if let Some((e, dit)) = &dit {
            let (v, s) = (get("text_v"), get("text_a"));
            let f = Features {
                video: Tensor::from_f32(&e.dev, [v.len() / 4096, 4096], &v).unwrap(),
                audio: Tensor::from_f32(&e.dev, [s.len() / 2048, 2048], &s).unwrap(),
            };
            let p = dit.prompt(e, &f).unwrap();
            let own = model
                .seconds(&p.video.to_f32().unwrap(), &p.sound.to_f32().unwrap())
                .unwrap();
            println!(
                "  through our own connectors: {own:.4} s, {:.1e} off",
                (own / exact - 1.0).abs()
            );
        }
    }
}
