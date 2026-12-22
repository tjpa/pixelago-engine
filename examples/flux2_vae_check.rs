//! The FLUX.2 VAE decoder against the recorded values: relative L2 and largest error
//! of the decoder's output, in F32 and in TF32, and the decode time.
//! Usage: flux2_vae_check <vae.safetensors> <ref dir> <size> [image.png: also the encoder, against its recording]
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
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
    let size: usize = a[3].parse().unwrap();
    let e = Engine::new(0).unwrap();
    let lat = read(&format!("{}/lat.f32", a[2]));
    let want = read(&format!("{}/img.f32", a[2]));
    let lt = Tensor::from_f32(&e.dev, [128, size / 16, size / 16], &lat).unwrap();
    {
        let vae = Vae::load(&e, &a[1], false).unwrap();
        for (name, t) in vae.stages(&e, &lt).unwrap() {
            let got = t.to_f32().unwrap();
            let want = read(&format!("{}/{name}.f32", a[2]));
            let (mut num, mut den) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) {
                num += (*g as f64 - *w as f64).powi(2);
                den += (*w as f64).powi(2);
            }
            println!(
                "  {name:22} {:?}: rel L2 {:.2e} ({} vs {} values)",
                t.shape,
                (num / den).sqrt(),
                got.len(),
                want.len()
            );
            if (num / den).sqrt() > 1e-2 {
                // where the error is: by channel (first, middle, last) and by eighths of the pixels
                let [c, h, w] = t.shape.dims3("stage").unwrap();
                let hw = h * w;
                for ch in [0, c / 2, c - 1] {
                    let row: Vec<String> = (0..8)
                        .map(|k| {
                            let (lo, hi) = (ch * hw + k * hw / 8, ch * hw + (k + 1) * hw / 8);
                            let (mut n2, mut d2) = (0f64, 0f64);
                            for i in lo..hi {
                                n2 += (got[i] as f64 - want[i] as f64).powi(2);
                                d2 += (want[i] as f64).powi(2);
                            }
                            format!("{:.0e}", (n2 / d2).sqrt())
                        })
                        .collect();
                    println!("    channel {ch}: {}", row.join(" "));
                }
                break;
            }
        }
    }
    if let Some(png) = a.get(4) {
        let (rgb, w, h) = pixelago_engine::png::read_rgb(&std::fs::read(png).unwrap()).unwrap();
        let vae = Vae::load(&e, &a[1], false).unwrap();
        let _ = vae.encode(&e, &rgb, w as usize, h as usize).unwrap().to_f32().unwrap();
        let t0 = Instant::now();
        let got = vae.encode(&e, &rgb, w as usize, h as usize).unwrap();
        let shape = got.shape.clone();
        let got = got.to_f32().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let want = read(&format!("{}/enc_lat.f32", a[2]));
        let (mut n, mut d) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            n += (*g as f64 - *w as f64).powi(2);
            d += (*w as f64).powi(2);
        }
        println!(
            "encode {w} x {h} -> {shape:?}: rel L2 {:.2e} against the recorded f32 encode, {ms:.0} ms",
            (n / d).sqrt()
        );
    }
    for tf32 in [false, true] {
        let vae = Vae::load(&e, &a[1], tf32).unwrap();
        let _ = vae.decode_f32(&e, &lt).unwrap().to_f32().unwrap(); // warm-up: kernels compiled, pools grown
        let t0 = Instant::now();
        let got = vae.decode_f32(&e, &lt).unwrap().to_f32().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let (mut num, mut den, mut max) = (0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            let d = (*g as f64 - *w as f64).abs();
            num += d * d;
            den += (*w as f64) * (*w as f64);
            max = max.max(d);
        }
        println!(
            "{}: rel L2 {:.2e}, max abs {:.2e} (output range about -1..1), {ms:.0} ms",
            if tf32 { "TF32" } else { "F32 " },
            (num / den).sqrt(),
            max
        );
    }
}
