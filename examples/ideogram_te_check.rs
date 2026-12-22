//! Ideogram 4.6's text encoder (Qwen3-VL 8B, the 13 tapped layers) against a recording: the prompt's token ids, the
//! first and last tapped layers, and the conditioning.
//! Usage: ideogram_te_check <text encoder file> <tokenizer.json> <ref dir> [park]
use pixelago_engine::Engine;
use pixelago_engine::models::ideogram::dit::{TAPS, TXT_DIM};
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
    let dir = &a[3];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let res = if a.get(4).is_some_and(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let te = TextEncoder::load_qi21(&e, &a[1], &a[2], res).unwrap();
    e.weights.ready().unwrap();
    let refs = m["refs"].as_array().is_some_and(|r| !r.is_empty());
    let ids = te.tokens_ideogram(m["prompt"].as_str().unwrap(), refs).unwrap();
    let want: Vec<u32> = m["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    println!(
        "tokens: {} ({} of them)",
        if ids == want { "the same" } else { "DIFFER" },
        ids.len()
    );
    let mut got = vec![];
    let c = te
        .encode_ids_for(&e, &want, Use::Ideogram, Some((&[0, 35], &mut got)))
        .unwrap()
        .to_f32()
        .unwrap();
    for (l, t) in &got {
        println!(
            "layer {l}: rel L2 {:.2e}",
            rel(&t.to_f32().unwrap(), &read(&format!("{dir}/te_layer{l}.f32")))
        );
    }
    let cond = read(&format!("{dir}/cond.f32"));
    let nt = want.len();
    let mut inter = vec![0f32; c.len()];
    for t in 0..nt {
        for k in 0..TAPS {
            for u in 0..TXT_DIM {
                inter[t * TAPS * TXT_DIM + u * TAPS + k] = c[t * TAPS * TXT_DIM + k * TXT_DIM + u];
            }
        }
    }
    println!("conditioning: rel L2 {:.2e}", rel(&inter, &cond));
}
