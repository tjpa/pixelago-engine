//! The tiled VAE passes against the recorded ones (whose tiles are blended):
//! the recorded latent decoded as Decode (tiled) at 512 pixels and in the out-of-memory fallback's 64-cell tiles, and
//! (FLUX.2, FLUX.1) the recorded picture encoded as Encode image (tiled) at 512; each against the recording's in F32,
//! with the whole passes beside them (ours tiled against ours whole, and against the recording's whole latent).
//! Usage: vae_tiled_check <flux2|flux1|wan21|qi21> <vae file> <ref dir>
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae as FluxVae;
use pixelago_engine::models::wan::vae::Vae as WanVae;
use pixelago_engine::{Engine, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn shape(p: &str) -> Vec<usize> {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// A decoded picture ([C, H, W] in -1..1) as the recording holds it: [H, W, C] in 0..1.
fn to_hwc01(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; c * h * w];
    for ch in 0..c {
        for i in 0..h * w {
            o[i * c + ch] = ((x[ch * h * w + i] + 1.0) / 2.0).clamp(0.0, 1.0);
        }
    }
    o
}

/// Largest and mean absolute difference, and the PSNR of the two as 8-bit pictures (values in 0..1).
fn compare(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: sizes differ");
    let (mut worst, mut sum, mut se) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        worst = worst.max(d);
        sum += d;
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as f64;
        se += (q(*x) - q(*y)).powi(2);
    }
    let n = a.len() as f64;
    let psnr = 10.0 * (255.0f64.powi(2) / (se / n).max(1e-12)).log10();
    println!(
        "{what:<44} max {worst:.5}  mean {:.6}  8-bit PSNR {psnr:.1} dB",
        sum / n
    );
}

/// Largest and mean absolute difference relative to the recording's mean magnitude (latents).
fn compare_latent(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: sizes differ");
    let scale = b.iter().map(|v| v.abs() as f64).sum::<f64>() / b.len() as f64;
    let (mut worst, mut sum) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        worst = worst.max(d);
        sum += d;
    }
    println!(
        "{what:<44} max {worst:.5}  mean {:.6}  ({:.3} % of the mean magnitude)",
        sum / a.len() as f64,
        100.0 * sum / a.len() as f64 / scale
    );
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, file, dir) = (a[1].as_str(), &a[2], &a[3]);
    let e = Engine::new(0).unwrap();
    let ls = shape(&format!("{dir}/lat.json"));
    let lat_host = read(&format!("{dir}/lat.f32"));
    let lat = Tensor::from_f32(&e.dev, [ls[0], ls[1], ls[2]], &lat_host).unwrap();
    let ts = shape(&format!("{dir}/tiled.json"));
    let (h, w, c) = (ts[0], ts[1], ts[2]);
    let tiled_ref = read(&format!("{dir}/tiled.f32"));
    let fallback_ref = read(&format!("{dir}/fallback.f32"));
    let mut quiet = |_: usize, _: usize| {};
    let pic = |x: Tensor| to_hwc01(&x.to_f32().unwrap(), c, h, w);
    let t0 = Instant::now();
    match kind {
        "flux2" | "flux1" => {
            let vae = FluxVae::load(&e, file, false).unwrap();
            let k = vae.downscale();
            let whole = pic(vae.decode_f32(&e, &lat).unwrap());
            let tiled = pic(vae.decode_tiled_f32(&e, &lat, 512 / k, &mut quiet).unwrap());
            let fallback = pic(vae.decode_tiled_f32(&e, &lat, 64, &mut quiet).unwrap());
            compare("Decode (tiled) 512 vs the recording's tiled", &tiled, &tiled_ref);
            compare(
                "fallback (64 cells) vs the recording's fallback",
                &fallback,
                &fallback_ref,
            );
            compare("(ours whole vs the recording's tiled)", &whole, &tiled_ref);
            compare("(ours tiled vs ours whole)", &tiled, &whole);
            let rgb = std::fs::read(format!("{dir}/pixels.u8")).unwrap();
            let enc = vae
                .encode_tiled(&e, &rgb, w, h, 512, &mut quiet)
                .unwrap()
                .to_f32()
                .unwrap();
            let enc_ref = read(&format!("{dir}/enc_tiled.f32"));
            compare_latent("Encode image (tiled) 512 vs the recording's tiled", &enc, &enc_ref);
            let enc_whole = vae.encode(&e, &rgb, w, h).unwrap().to_f32().unwrap();
            compare_latent("(ours whole vs the recording's whole)", &enc_whole, &lat_host);
            compare_latent("(ours whole vs the recording's tiled)", &enc_whole, &enc_ref);
            compare_latent("(ours tiled vs the recording's whole)", &enc, &lat_host);
        }
        "wan21" | "qi21" => {
            let vae = WanVae::load(&e, file, false).unwrap();
            let k = vae.downscale();
            let whole = pic(vae.decode_all(&e, &lat).unwrap());
            let tiled = pic(vae.decode_tiled_all(&e, &lat, 512 / k, &mut quiet).unwrap());
            let fallback = pic(vae.decode_tiled_all(&e, &lat, 64, &mut quiet).unwrap());
            compare("Decode (tiled) 512 vs the recording's tiled", &tiled, &tiled_ref);
            compare(
                "fallback (64 cells) vs the recording's fallback",
                &fallback,
                &fallback_ref,
            );
            compare("(ours whole vs the recording's tiled)", &whole, &tiled_ref);
            compare("(ours tiled vs ours whole)", &tiled, &whole);
        }
        k => panic!("no VAE kind {k}"),
    }
    println!("({:.1} s)", t0.elapsed().as_secs_f64());
}
