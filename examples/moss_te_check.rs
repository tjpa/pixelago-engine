//! The Qwen3.5 text encoder against the recorded values: token ids, embeddings,
//! hidden states after layers 0, 1, 3, 15 and 31, and the conditioning; with the encode time.
//! Usage: moss_te_check <encoder.safetensors> <tokenizer.json> <recording dir> <prompt file>
use std::time::Instant;

use pixelago_engine::models::moss::te::TextEncoder;
use pixelago_engine::{Engine, Residency};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(g: &[f32], w: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in g.iter().zip(w) {
        n += (*a as f64 - *b as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[3];
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let te = TextEncoder::load_as(&e, &a[1], &a[2], Residency::Load).unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let prompt = std::fs::read_to_string(&a[4]).unwrap();
    let ids = te.tokens(&prompt).unwrap();
    let want: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/tokens.json")).unwrap()).unwrap();
    println!(
        "tokens: {} (recorded {}), identical: {}",
        ids.len(),
        want.len(),
        ids == want
    );
    let mut trace = Some(Vec::new());
    let out = te.encode_ids(&e, &want, &mut trace).unwrap().to_f32().unwrap();
    for (li, h) in trace.unwrap() {
        if [0, 1, 3, 15, 31].contains(&li) {
            println!(
                "  after layer {li:2}: rel L2 {:.2e}",
                rel(&h, &read(&format!("{dir}/layer{li}.f32")))
            );
        }
    }
    println!(
        "conditioning: rel L2 {:.2e}",
        rel(&out, &read(&format!("{dir}/out.f32")))
    );
    let t1 = Instant::now();
    let _ = te.encode_ids(&e, &want, &mut None).unwrap().to_f32().unwrap();
    println!("encode {:.1} ms", t1.elapsed().as_secs_f64() * 1e3);
}
