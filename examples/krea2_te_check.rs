//! Krea 2's text encoder (Qwen3-VL 4B's language model, read as Krea 2 reads it: the hidden states before layers 2,
//! 5, ... 35 side by side, from the prompt on) against the recorded values: the
//! token ids, the hidden states after layers 1 and 34, each tapped layer of the conditioning, and the conditioning.
//! Usage: krea2_te_check <text encoder file> <tokenizer.json> <ref dir>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen3::te::{KREA2_TAPS, TextEncoder, Use, krea2_start};
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "sizes differ");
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
    let te = TextEncoder::load_krea2(&e, &a[1], &a[2], Residency::Load).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let ids = te.tokens_for(m["prompt"].as_str().unwrap(), Use::Krea2).unwrap();
    let want: Vec<u32> = m["cond_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    println!(
        "tokens {} ({} of them, the conditioning from {})",
        if ids == want { "identical" } else { "DIFFER" },
        ids.len(),
        krea2_start(&ids)
    );
    let mut trace = vec![];
    let t0 = Instant::now();
    let out = te
        .encode_ids_for(&e, &ids, Use::Krea2, Some((&[1, 34][..], &mut trace)))
        .unwrap();
    e.dev.synchronize().unwrap();
    println!("encoded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    for (l, t) in &trace {
        println!(
            "after layer {l:2}: rel L2 {:.2e}",
            rel(&t.to_f32().unwrap(), &read(&format!("{dir}/te_layer{l}.f32")))
        );
    }
    let got = out.to_f32().unwrap();
    let want = read(&format!("{dir}/cond.f32"));
    let (rows, w) = (out.shape.0[0], out.shape.0[1]);
    let d = w / KREA2_TAPS.len();
    for (i, k) in KREA2_TAPS.iter().enumerate() {
        let col = |v: &[f32]| -> Vec<f32> {
            (0..rows)
                .flat_map(|r| v[r * w + i * d..r * w + (i + 1) * d].to_vec())
                .collect()
        };
        println!("  before layer {k:2}: rel L2 {:.2e}", rel(&col(&got), &col(&want)));
    }
    println!("conditioning {:?}: rel L2 {:.2e}", out.shape.0, rel(&got, &want));
}
