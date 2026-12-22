//! Qwen-Image 2.1's VAE decoder against the recorded values: the recorded final
//! latent (the VAE's, taken back to the model's) decoded, every channel (RGBA) against the recorded F32 decode, and the
//! 8-bit RGB's PSNR.
//! Usage: qi21_vae_check <vae file> <ref dir>
use std::time::Instant;

use pixelago_engine::models::qi21::{LATENT_MEAN, LATENT_STD};
use pixelago_engine::models::wan::vae::Vae;
use pixelago_engine::{Engine, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let vae = Vae::load(&e, &a[1], false).unwrap();
    let s = m["tensors"]["final"].as_array().unwrap();
    let (c, h, w) = (
        s[1].as_u64().unwrap() as usize,
        s[2].as_u64().unwrap() as usize,
        s[3].as_u64().unwrap() as usize,
    );
    let hw = h * w;
    let lat: Vec<f32> = read(&format!("{dir}/final.f32"))
        .iter()
        .enumerate()
        .map(|(i, v)| (v - LATENT_MEAN[i / hw]) / LATENT_STD[i / hw])
        .collect();
    let lat = Tensor::from_f32(&e.dev, [c, h, w], &lat).unwrap();
    let t0 = Instant::now();
    let x = vae.decode_all(&e, &lat).unwrap();
    e.dev.synchronize().unwrap();
    println!("decoded {:?} in {:.0} ms", x.shape.0, t0.elapsed().as_secs_f64() * 1e3);
    let [ch, ph, pw] = x.shape.dims3("picture").unwrap();
    let got = x.to_f32().unwrap();
    let want = read(&format!("{dir}/image_f32.f32"));
    assert_eq!(want.len(), ph * pw * ch, "the recorded picture is another size");
    let (mut se, mut n) = (vec![0f64; ch], vec![0f64; ch]);
    let mut se8 = 0f64;
    for y in 0..ph {
        for xx in 0..pw {
            for k in 0..ch {
                let g = ((got[(k * ph + y) * pw + xx] + 1.0) / 2.0).clamp(0.0, 1.0) as f64;
                let r = want[(y * pw + xx) * ch + k] as f64;
                se[k] += (g - r).powi(2);
                n[k] += r * r;
                if k < 3 {
                    se8 += ((g * 255.0).round() - (r * 255.0).round()).powi(2);
                }
            }
        }
    }
    for k in 0..ch {
        println!("channel {k}: rel L2 {:.2e}", (se[k] / n[k]).sqrt());
    }
    let mse = se8 / (ph * pw * 3) as f64;
    println!("RGB 8-bit PSNR {:.1} dB", 10.0 * (255.0f64 * 255.0 / mse).log10());
}
