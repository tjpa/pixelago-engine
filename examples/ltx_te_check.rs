//! LTX-2.5's text encoder (Gemma 4 12B read at every layer) against the recorded values: the token ids, the hidden
//! states after some layers, and both streams' features, for each prompt recorded.
//! Usage: ltx_te_check <text encoder file> <ref dir> [park]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::te::TextEncoder;
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let dir = &a[2];
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let res = if a.get(3).is_some_and(|v| v == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let t0 = Instant::now();
    let te = TextEncoder::load(&e, &a[1], res).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let layers: Vec<usize> = m["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    for (i, p) in m["prompts"].as_array().unwrap().iter().enumerate() {
        let ids = te.tokens(p["text"].as_str().unwrap()).unwrap();
        let want: Vec<u32> = p["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        println!(
            "prompt {i}: tokens {} ({} of them)",
            if ids == want { "identical" } else { "DIFFER" },
            ids.len()
        );
        // (the time without the trace's copies, the kernels compiled)
        for _ in 0..2 {
            let t0 = Instant::now();
            te.encode_ids(&e, &want, None).unwrap();
            e.dev.synchronize().unwrap();
            println!("  encoded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut trace = vec![];
        let f = te.encode_ids(&e, &want, Some((&layers, &mut trace))).unwrap();
        for (l, t) in &trace {
            println!(
                "  after layer {l:2}: rel L2 {:.2e}",
                rel(&t.to_f32().unwrap(), &read(&format!("{dir}/p{i}_layer{l}.f32")))
            );
        }
        for (name, t) in [("video", &f.video), ("audio", &f.audio)] {
            println!(
                "  {name} {:?}: rel L2 {:.2e}",
                t.shape.0,
                rel(&t.to_f32().unwrap(), &read(&format!("{dir}/p{i}_{name}.f32")))
            );
        }
    }
}
