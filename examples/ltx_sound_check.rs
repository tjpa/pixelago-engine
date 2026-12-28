//! LTX-2.5's sound VAE against recorded values, then its times.
//! Usage: ltx_sound_check <sound VAE file> <ref dir> [<latent frames>]...   (the latent repeated to the length)
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::sound_vae::SoundVae;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::tensor::Tensor;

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

/// [rows, cols] to [cols, rows]
fn turned(v: &[f32], cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| v.iter().skip(c).step_by(cols).copied())
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let t = Instant::now();
    let vae = SoundVae::load(&Checkpoint::open(&a[1]).unwrap()).unwrap();
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
    let lat = read(&format!("{dir}/latent.f32"));
    let len = lat.len() / 128;
    let x = Tensor::from_f32(&e.dev, [8, len, 16], &lat).unwrap();
    let got = vae
        .decode_traced(&e, &x, &mut |name, t| {
            let (v, want) = (t.to_f32()?, read(&format!("{dir}/{name}.f32")));
            // (the engine's signals are rows of channels, the recorded ones channels of samples)
            let v = if name == "mel" { v } else { turned(&v, t.shape.0[1]) };
            println!("{name:>9} {:?}: {:.2e}", t.shape, rel(&v, &want));
            Ok(())
        })
        .unwrap();
    println!(
        "    sound: {:.2e}",
        rel(&got.concat(), &read(&format!("{dir}/sound.f32")))
    );
    for n in a[3..].iter().map(|v| v.parse::<usize>().unwrap()) {
        let big: Vec<f32> = (0..8 * n * 16)
            .map(|i| lat[(i / (n * 16) * len + i / 16 % n % len) * 16 + i % 16])
            .collect();
        let x = Tensor::from_f32(&e.dev, [8, n, 16], &big).unwrap();
        for _ in 0..3 {
            e.dev.reset_peak_memory().unwrap();
            let t = Instant::now();
            let s = vae.decode(&e, &x).unwrap();
            println!(
                "{n} latent frames, {:.2} s of sound: {:.3} s, {} MB at the most",
                s[0].len() as f64 / 48e3,
                t.elapsed().as_secs_f64(),
                e.dev.peak_memory().unwrap() >> 20
            );
        }
    }
}
