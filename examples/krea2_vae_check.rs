//! The Wan 2.1 VAE's decoder (Krea 2's) against the benchmark: the recorded final
//! latent (as the VAE takes it: times each channel's deviation, plus its mean) taken back to the model's and decoded,
//! against the recorded picture decoded in f32 and in the default dtype; the picture's PSNR, and the time.
//! Usage: krea2_vae_check <vae file> <recording dir> [out.png]
use std::time::Instant;

use pixelago_engine::models::wan::vae::Vae;
use pixelago_engine::{Engine, Tensor};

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

/// PSNR of two 0..1 pictures, each rounded to 8 bits first.
fn psnr8(a: &[f32], b: &[f32]) -> f64 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as f64;
    let mse = a.iter().zip(b).map(|(x, y)| (q(*x) - q(*y)).powi(2)).sum::<f64>() / a.len() as f64;
    10.0 * (255f64 * 255.0 / mse.max(1e-12)).log10()
}

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922,
    -0.9497, 0.2503, -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
    2.8251, 1.9160,
];

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let s: Vec<usize> = m["tensors"]["final"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let (h, w) = (s[s.len() - 2], s[s.len() - 1]);
    let vae = Vae::load(&e, &a[1], std::env::var_os("TF32").is_some()).unwrap();
    let fin = read(&format!("{dir}/final.f32"));
    let lat: Vec<f32> = fin
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let c = i / (h * w);
            (v - MEAN[c]) / STD[c]
        })
        .collect();
    let lt = Tensor::from_f32(&e.dev, [16, h, w], &lat).unwrap();
    vae.decode_f32(&e, &lt).unwrap();
    e.dev.synchronize().unwrap();
    let t0 = Instant::now();
    let x = vae.decode_f32(&e, &lt).unwrap();
    e.dev.synchronize().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    // [3, H, W] in -1..1 to H x W x 3 in 0..1, as the recorded picture
    let v = x.to_f32().unwrap();
    let (ph, pw) = (x.shape.0[1], x.shape.0[2]);
    let mut img = vec![0f32; ph * pw * 3];
    for c in 0..3 {
        for p in 0..ph * pw {
            img[p * 3 + c] = ((v[c * ph * pw + p] + 1.0) / 2.0).clamp(0.0, 1.0);
        }
    }
    println!("decoded {pw} x {ph} in {ms:.0} ms");
    for name in ["image_f32", "image"] {
        let want = read(&format!("{dir}/{name}.f32"));
        println!(
            "against the recorded {name} ({}): rel L2 {:.2e}, {:.1} dB",
            m[format!("{name}_dtype")],
            rel(&img, &want),
            psnr8(&img, &want)
        );
    }
    if let Some(out) = a.get(3) {
        let (rgb, w, h) = vae.decode(&e, &lt).unwrap();
        pixelago_engine::png::write_rgb(std::path::Path::new(out), &rgb, w, h).unwrap();
        println!("wrote {out}");
    }
}
