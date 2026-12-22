//! FLUX.2 Klein's text encoder (Qwen3 8B, the mixed fp8/NVFP4/bf16 file) against the recorded values: the token ids,
//! the hidden states after some layers, and the conditioning for the prompt and the
//! empty negative.
//! Usage: klein_te_check <text encoder file> <tokenizer.json> <ref dir>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen3::te::TextEncoder;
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
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{}/manifest.json", a[3])).unwrap()).unwrap();
    let t0 = Instant::now();
    let te = TextEncoder::load_as(
        &e,
        &a[1],
        &a[2],
        Residency::Load,
        pixelago_engine::models::qwen3::te::Use::Klein.layers(),
    )
    .unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    for (name, prompt) in [
        ("cond", m["prompt"].as_str().unwrap()),
        ("uncond", m["negative"].as_str().unwrap()),
    ] {
        let ids = te.tokens(prompt).unwrap();
        let want: Vec<u32> = m[format!("{name}_tokens")]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        println!(
            "{name}: tokens {}",
            if ids == want {
                "identical".to_string()
            } else {
                format!("DIFFERENT ({} vs {})", ids.len(), want.len())
            }
        );
        let mut trace = vec![];
        let at = [0usize, 8, 17, 26];
        let t0 = Instant::now();
        let out = te
            .encode_ids(&e, &ids, (name == "cond").then_some((&at[..], &mut trace)))
            .unwrap();
        let got = out.to_f32().unwrap();
        println!("  encoded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        for (l, t) in &trace {
            println!(
                "  after layer {l:2}: rel L2 {:.2e}",
                rel(&t.to_f32().unwrap(), &read(&format!("{}/te_layer{l}.f32", a[3])))
            );
        }
        let want = read(&format!("{}/{name}.f32", a[3]));
        // the prompt's own tokens and the padding separately (the padding's states differ most)
        let real = ids.iter().rposition(|i| *i != 151643).map_or(1, |p| p + 1);
        let w = te.out_dim();
        println!(
            "  conditioning: rel L2 {:.2e} (prompt tokens {:.2e}, padding {:.2e})",
            rel(&got, &want),
            rel(&got[..real * w], &want[..real * w]),
            rel(&got[real * w..], &want[real * w..])
        );
    }
}
