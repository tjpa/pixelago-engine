//! MiniMax-H3's latent upscaler against recorded values, with its times.
//! Usage: h3_upscale_check <upscaler file> <ref dir> [park]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::minimax::latent_upscaler::LatentUpscaler;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::tensor::Tensor;
use pixelago_engine::weights::Residency;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let read = |name: &str| -> Vec<f32> {
        (std::fs::read(format!("{}/{name}.f32", a[2])).unwrap().chunks_exact(4))
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let j: serde_json::Value =
        serde_json::from_slice(&std::fs::read(format!("{}/manifest.json", a[2])).unwrap()).unwrap();
    let shape = |name: &str| -> Vec<usize> {
        let d = j["tensors"][name].as_array().unwrap();
        d.iter().map(|v| v.as_u64().unwrap() as usize).collect()
    };
    let e = Engine::new(0).unwrap();
    let park = a.iter().any(|v| v == "park");
    let res = if park { Residency::Park } else { Residency::Load };
    let t = Instant::now();
    let m = LatentUpscaler::load(&e, &Checkpoint::open(&a[1]).unwrap(), res).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
    let x = Tensor::from_f32(&e.dev, shape("latent"), &read("latent")).unwrap();
    for i in (0..).take_while(|i| j["tensors"].get(format!("up{i}")).is_some()) {
        let name = format!("up{i}");
        let (to, want) = (shape(&name), read(&name));
        for _ in 0..2 {
            e.dev.reset_peak_memory().unwrap();
            let t = Instant::now();
            let got = m.upscale(&e, &x, [to[2], to[3]], &mut |_, _| Ok(())).unwrap();
            let got = got.to_f32().unwrap();
            let taken = t.elapsed().as_secs_f64();
            assert_eq!(got.len(), want.len());
            let (mut n, mut d) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) {
                n += (*g as f64 - *w as f64).powi(2);
                d += (*w as f64).powi(2);
            }
            println!(
                "{} x {}: {:.3e} in {taken:.2} s, {} MB at the most; recorded in {:.2} s",
                to[3] * 16,
                to[2] * 16,
                (n / d).sqrt(),
                e.dev.peak_memory().unwrap() >> 20,
                j["seconds"][&name].as_f64().unwrap()
            );
        }
    }
}
