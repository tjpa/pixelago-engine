//! SeedVR2's VAE against a recording: the padded picture encoded whole, against
//! the recording's latent; the sampled latent decoded whole, against the recording's picture. Relative L2 for the
//! latent, PSNR (8-bit) and the largest difference in 8-bit steps for the picture, and the times.
//! Usage: seedvr2_vae_check <vae file> <recording dir>
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::{Engine, Tensor};

fn read(dir: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape: Vec<usize> = serde_json::from_value(m["tensors"][name].clone()).unwrap();
    let v = std::fs::read(format!("{dir}/{name}.f32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    (v, shape)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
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
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, &a[1], false).unwrap();
    assert!(vae.is_seedvr2());

    let (px, s) = read(dir, "padded");
    let (h, w) = (s[0], s[1]);
    let px: Vec<f32> = px.iter().map(|v| v * 2.0 - 1.0).collect();
    let t = Instant::now();
    let lat = vae.encode_f32(&e, &px, w, h).unwrap().to_f32().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (want, _) = read(dir, "latent_whole");
    println!(
        "encode {w} x {h}: rel L2 {:.2e} from the recording, {ms:.0} ms",
        rel_l2(&lat, &want)
    );

    let (z, zs) = read(dir, "sampled");
    let z = Tensor::from_f32(&e.dev, [zs[0], zs[1], zs[2]], &z).unwrap();
    let t = Instant::now();
    let img = vae.decode_f32(&e, &z).unwrap().to_f32().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (want, ws) = read(dir, "decoded_whole");
    let (oh, ow) = (ws[0], ws[1]);
    let (mut se, mut most) = (0f64, 0f64);
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..3 {
                let g = ((img[(c * oh + y) * ow + x] + 1.0) / 2.0).clamp(0.0, 1.0) as f64 * 255.0;
                let d = g - want[(y * ow + x) * 3 + c] as f64 * 255.0;
                se += d * d;
                most = most.max(d.abs());
            }
        }
    }
    let psnr = 10.0 * (255f64.powi(2) / (se / (oh * ow * 3) as f64)).log10();
    println!("decode {ow} x {oh}: {psnr:.1} dB, at most {most:.1} steps from the recording, {ms:.0} ms");
}
