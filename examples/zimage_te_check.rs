//! Z-Image's text encoder (Qwen3 4B read as Z-Image reads it: the hidden state after layer 34, the prompt not padded)
//! against the recorded values: the token ids, the hidden states after layers 0, 17
//! and 34, and the conditioning for the prompt and the negative prompt.
//! Usage: zimage_te_check <text encoder file> <tokenizer.json> <ref dir>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen3::te::{TextEncoder, Use};
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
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
    let dir = &a[3];
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let t0 = Instant::now();
    let te = TextEncoder::load_as(&e, &a[1], &a[2], Residency::Load, Use::ZImage.layers()).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    for (name, prompt) in [
        ("cond", m["prompt"].as_str().unwrap()),
        ("uncond", m["negative"].as_str().unwrap()),
    ] {
        let ids = te.tokens_for(prompt, Use::ZImage).unwrap();
        let want: Vec<u32> = m[format!("{name}_tokens")]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        println!(
            "{name}: tokens {} ({} of them)",
            if ids == want { "identical" } else { "DIFFER" },
            ids.len()
        );
        let mut trace = vec![];
        let t0 = Instant::now();
        let out = te
            .encode_ids_for(
                &e,
                &ids,
                Use::ZImage,
                if name == "cond" {
                    Some((&[0, 17, 34][..], &mut trace))
                } else {
                    None
                },
            )
            .unwrap();
        e.dev.synchronize().unwrap();
        println!("  encoded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        for (l, t) in &trace {
            println!(
                "  after layer {l:2}: rel L2 {:.2e}",
                rel(&t.to_f32().unwrap(), &read(&format!("{dir}/te_layer{l}.f32")))
            );
        }
        println!(
            "  conditioning {:?}: rel L2 {:.2e}",
            out.shape.0,
            rel(&out.to_f32().unwrap(), &read(&format!("{dir}/{name}.f32")))
        );
    }
}
