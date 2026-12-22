//! Checks the sampler against the recorded values: from the same text states and noise, the latent after each step.
//! Usage: sample_check <dit checkpoint> <recording dir: te.f32, noise.f32, lat1..6.f32>
use std::time::Instant;

use pixelago_engine::models::minimax::sampler::{SIGMAS, Sampler, f32_lit};
use pixelago_engine::models::minimax::te;
use pixelago_engine::{DType, Engine, Tensor};

fn compare(label: &str, got: &[u8], want: &[u8]) {
    let f = |b: &[u8]| {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect::<Vec<_>>()
    };
    let (g, w) = (f(got), f(want));
    let num: f64 = g.iter().zip(&w).map(|(a, b)| (a - b).powi(2)).sum();
    let den: f64 = w.iter().map(|b| b * b).sum();
    let diff = got
        .chunks_exact(4)
        .zip(want.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "{label}: bit-identical {} ({diff} of {} differ, relative L2 {:.3e})",
        got == want,
        g.len(),
        (num / den).sqrt()
    );
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[2]);
    // sigma literals read once or through f64 (as a parser might): the same F32 either way?
    for s in SIGMAS {
        let via64 = s.parse::<f64>().unwrap() as f32;
        assert_eq!(
            f32_lit(s).to_bits(),
            via64.to_bits(),
            "sigma {s} rounds differently through f64"
        );
    }
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let sm = Sampler::load(&e, &a[1]).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let text = std::fs::read(dir.join("te.f32")).unwrap();
    let t = text.len() / 4 / te::D;
    let text = Tensor::from_bytes(&e.dev, DType::F32, [t, te::D], &text).unwrap();
    let noise = std::fs::read(dir.join("noise.f32")).unwrap();
    let l = ((noise.len() / 4 / 24) as f64).sqrt() as usize;
    for run in 0..2 {
        let lat = Tensor::from_bytes(&e.dev, DType::F32, [24, l, l], &noise).unwrap();
        let t1 = Instant::now();
        let txt = sm.refine(&e, &text).unwrap();
        e.dev.synchronize().unwrap();
        println!("run {run}: refiner {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
        let mut last = Instant::now();
        sm.sample(&e, &txt, &lat, |k, lat| {
            let got = lat.to_bytes()?;
            let ms = last.elapsed().as_secs_f64() * 1e3;
            last = Instant::now();
            let want = std::fs::read(dir.join(format!("lat{}.f32", k + 1))).unwrap();
            compare(&format!("  step {} ({ms:.0} ms)", k + 1), &got, &want);
            Ok(())
        })
        .unwrap();
    }
}
