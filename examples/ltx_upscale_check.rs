//! LTX-2.5's latent upscaler against recorded values, then its times.
//! Usage: ltx_upscale_check <upscaler file> <video VAE file> <ref dir> [park] [f32|fp16] [<width>x<height>x<frames>]...
//! (the sizes: the smaller video's, the latent repeated to it)
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::latent_upscaler::LatentUpscaler;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::tensor::{DType, Tensor};
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks_exact(4)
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
    let has = |w: &str| a.iter().any(|v| v == w);
    let dir = &a[3];
    let e = Engine::new(0).unwrap();
    let vae = Checkpoint::open(&a[2]).unwrap();
    let stat = |n: &str| vae.read_f32(&format!("per_channel_statistics.{n}")).unwrap();
    let (mean, std) = (stat("mean-of-means"), stat("std-of-means"));
    let t = Instant::now();
    let res = if has("park") { Residency::Park } else { Residency::Load };
    let mut m = LatentUpscaler::load(&e, &Checkpoint::open(&a[1]).unwrap(), res).unwrap();
    if has("f32") {
        m.reads = DType::F32;
    } else if has("fp16") {
        m.reads = DType::F16;
    }
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
    let j: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let d: Vec<usize> = j["tensors"]["latent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let lat = read(&format!("{dir}/latent.f32"));
    let x = Tensor::from_f32(&e.dev, d.clone(), &lat).unwrap();
    let got = m
        .upscale_traced(&e, &x, &mean, &std, &mut |name, t| {
            println!(
                "{name:>9}: {:.2e}",
                rel(&t.to_f32()?, &read(&format!("{dir}/{name}.f32")))
            );
            Ok(())
        })
        .unwrap();
    println!(
        " upscaled: {:.2e}",
        rel(&got.to_f32().unwrap(), &read(&format!("{dir}/upscaled.f32")))
    );
    for size in a[4..].iter().filter(|v| v.contains('x')) {
        let s: Vec<usize> = size.split('x').map(|v| v.parse().unwrap()).collect();
        let [f, h, w] = [(s[2] - 1) / 8 + 1, s[1] / 32, s[0] / 32];
        let mut big = Vec::with_capacity(128 * f * h * w);
        for i in 0..128 * f * h * w {
            let (c, t, y, x) = (i / (f * h * w), i / (h * w) % f, i / w % h, i % w);
            big.push(lat[((c * d[1] + t % d[1]) * d[2] + y % d[2]) * d[3] + x % d[3]]);
        }
        let x = Tensor::from_f32(&e.dev, [128, f, h, w], &big).unwrap();
        for _ in 0..3 {
            e.dev.reset_peak_memory().unwrap();
            let t = Instant::now();
            m.upscale(&e, &x, &mean, &std).unwrap();
            e.dev.synchronize().unwrap();
            println!(
                "{size}: {:.3} s, {} MB at the most",
                t.elapsed().as_secs_f64(),
                e.dev.peak_memory().unwrap() >> 20
            );
        }
    }
}
