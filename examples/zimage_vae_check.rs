//! The FLUX.1 VAE (ae.safetensors, Z-Image's) against the benchmark: the final
//! latent decoded (against the recorded f32 decode), and a picture encoded (its latent as the model takes it).
//! Usage: zimage_vae_check <ae.safetensors> <recording dir>
use pixelago_engine::models::flux2::vae::Vae;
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape = |n: &str| -> Vec<usize> {
        m["tensors"][n]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    // VAE_TF32=1: the convolutions on tensor cores in TF32
    let vae = Vae::load(&e, &a[1], std::env::var_os("VAE_TF32").is_some()).unwrap();
    println!(
        "FLUX.1: {}, latent channels {}, /{}",
        vae.is_flux1(),
        vae.latent_channels(),
        vae.downscale()
    );
    // the recorded final latent is the VAE's (the latent format undone): to the model's form, (z - 0.1159) x 0.3611
    let fs = shape("final");
    let fin: Vec<f32> = read(&format!("{dir}/final.f32"))
        .iter()
        .map(|z| (z - 0.1159) * 0.3611)
        .collect();
    let lat = Tensor::from_f32(&e.dev, [fs[1], fs[2], fs[3]], &fin).unwrap();
    let t0 = std::time::Instant::now();
    vae.decode_f32(&e, &lat).unwrap();
    e.dev.synchronize().unwrap();
    let cold = t0.elapsed().as_secs_f64() * 1e3;
    // warm: a second decode (kernels compiled, memory pooled)
    let t0 = std::time::Instant::now();
    let img = vae.decode_f32(&e, &lat).unwrap();
    e.dev.synchronize().unwrap();
    // the recorded image: H x W x 3 in 0..1; ours [3, H, W] in -1..1
    let got = img.to_f32().unwrap();
    let want = read(&format!("{dir}/image_f32.f32"));
    let (h, w) = (fs[2] * 8, fs[3] * 8);
    let got_hwc: Vec<f32> = (0..h * w * 3)
        .map(|i| {
            let (p, c) = (i / 3, i % 3);
            ((got[c * h * w + p] + 1.0) / 2.0).clamp(0.0, 1.0)
        })
        .collect();
    let mse = got_hwc
        .iter()
        .zip(&want)
        .map(|(g, w)| ((g - w) * 255.0) as f64)
        .map(|d| d * d)
        .sum::<f64>()
        / want.len() as f64;
    // and against the recorded default decode (bf16 for this VAE), as 8-bit pictures
    let want16 = read(&format!("{dir}/image.f32"));
    let mse16 = got_hwc
        .iter()
        .zip(&want16)
        .map(|(g, w)| ((g * 255.0).round() - (w.clamp(0.0, 1.0) * 255.0).round()) as f64)
        .map(|d| d * d)
        .sum::<f64>()
        / want16.len() as f64;
    println!(
        "decode: {:.0} ms warm ({cold:.0} cold); vs the recorded f32 decode rel L2 {:.2e}, PSNR {:.1} dB; vs its default (bf16) decode {:.1} dB",
        t0.elapsed().as_secs_f64() * 1e3,
        rel(&got_hwc, &want),
        10.0 * (255.0f64 * 255.0 / mse).log10(),
        10.0 * (255.0f64 * 255.0 / mse16).log10()
    );
    if let Some(p) = m["enc_image"].as_str() {
        let (rgb, iw, ih) = pixelago_engine::png::read_rgb(&std::fs::read(p).unwrap()).unwrap();
        let enc = vae.encode(&e, &rgb, iw as usize, ih as usize).unwrap();
        println!(
            "encode {iw} x {ih}: latent {:?}; vs recorded (as the model takes it) rel L2 {:.2e}",
            enc.shape.0,
            rel(&enc.to_f32().unwrap(), &read(&format!("{dir}/enc_in.f32")))
        );
        if std::env::var("ZDBG").is_ok() {
            let (g, wv) = (enc.to_f32().unwrap(), read(&format!("{dir}/enc_in.f32")));
            let [c, lh, lw] = enc.shape.dims3("e").unwrap();
            for ch in 0..c {
                let r = rel(
                    &g[ch * lh * lw..(ch + 1) * lh * lw],
                    &wv[ch * lh * lw..(ch + 1) * lh * lw],
                );
                print!("{ch}:{r:.1e} ");
            }
            println!();
            let (mut bn, mut bd, mut inn, mut ind) = (0f64, 0f64, 0f64, 0f64);
            for ch in 0..c {
                for y in 0..lh {
                    for x in 0..lw {
                        let i = (ch * lh + y) * lw + x;
                        let d = (g[i] - wv[i]) as f64;
                        let w2 = (wv[i] as f64).powi(2);
                        if y < 2 || x < 2 || y >= lh - 2 || x >= lw - 2 {
                            bn += d * d;
                            bd += w2
                        } else {
                            inn += d * d;
                            ind += w2
                        }
                    }
                }
            }
            println!(
                "border rel {:.2e}, interior rel {:.2e}",
                (bn / bd).sqrt(),
                (inn / ind).sqrt()
            );
            let raw = read(&format!("{dir}/enc_raw.f32"));
            let mine_raw: Vec<f32> = g.iter().map(|v| v / 0.3611 + 0.1159).collect();
            println!(
                "vs enc_raw rel {:.2e}; means mine {:.4} recorded {:.4}",
                rel(&mine_raw, &raw),
                mine_raw.iter().sum::<f32>() / mine_raw.len() as f32,
                raw.iter().sum::<f32>() / raw.len() as f32
            );
            if let Ok(nt) = std::fs::read(format!("{dir}/enc_raw_notf32.f32")) {
                let nt: Vec<f32> = nt
                    .chunks(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                println!(
                    "vs the recorded encode with TF32 off (true f32): rel {:.2e}",
                    rel(&mine_raw, &nt)
                );
            }
        }
    }
}
