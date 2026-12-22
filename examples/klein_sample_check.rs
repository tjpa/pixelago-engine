//! FLUX.2 Klein end to end against the benchmark: the engine's text encoder, DiT,
//! sampler and VAE from the recorded starting noise, the final latent and the image compared with the recorded ones
//! (relative L2, PSNR), and the image written beside the recording as engine.png. An edit's reference images are
//! scaled to 1 MP and encoded by the engine, their latents checked against the recorded ones first. KLEIN_REF_COND=1
//! uses the recorded text states instead of the engine's (to tell the text encoder's part from the DiT's).
//! Usage: klein_sample_check <models dir> <tokenizer.json> <recording dir>
use std::time::Instant;

use pixelago_engine::models::flux2::dit::{Cond, Dit};
use pixelago_engine::models::flux2::sampler::{self, Guidance};
use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::qwen3::te::TextEncoder;
use pixelago_engine::weights::Residency;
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
    let (models, dir) = (&a[1], &a[3]);
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let (w, h) = (
        m["width"].as_u64().unwrap() as usize,
        m["height"].as_u64().unwrap() as usize,
    );
    let steps = m["steps"].as_u64().unwrap() as usize;
    let cfg = m["cfg"].as_f64().unwrap() as f32;
    let (cond, uncond) = if std::env::var("KLEIN_REF_COND").is_ok() {
        let c = |n: &str| {
            Tensor::from_f32(
                &e.dev,
                [512, m["tensors"]["cond"][1].as_u64().unwrap() as usize],
                &read(&format!("{dir}/{n}.f32")),
            )
            .unwrap()
        };
        (c("cond"), c("uncond"))
    } else {
        let te_file = m["te"]
            .as_str()
            .unwrap_or("text_encoders/qwen_3_8b_fp8mixed.safetensors");
        let te = TextEncoder::load_as(
            &e,
            format!("{models}/{te_file}"),
            &a[2],
            Residency::Load,
            pixelago_engine::models::qwen3::te::Use::Klein.layers(),
        )
        .unwrap();
        let t0 = Instant::now();
        let c = te.encode(&e, m["prompt"].as_str().unwrap()).unwrap();
        let u = te.encode(&e, m["negative"].as_str().unwrap()).unwrap();
        e.dev.synchronize().unwrap();
        println!(
            "text encoder: {:.0} ms for both prompts; vs recorded rel L2 {:.2e}",
            t0.elapsed().as_secs_f64() * 1e3,
            rel(&c.to_f32().unwrap(), &read(&format!("{dir}/cond.f32")))
        );
        (c, u)
    };
    // an edit's reference images, as Encode edit makes them: scaled to 1 MP (resize::scale_to_megapixels), VAE-encoded
    let vae = Vae::load(
        &e,
        format!("{models}/vae/full_encoder_small_decoder.safetensors"),
        false,
    )
    .unwrap();
    let mut refs = vec![];
    for (j, path) in m["edit"]
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let (rgb, iw, ih) = pixelago_engine::png::read_rgb(&std::fs::read(path.as_str().unwrap()).unwrap()).unwrap();
        let t0 = Instant::now();
        let (s, sw, sh) = pixelago_engine::resize::scale_to_megapixels(&rgb, iw as usize, ih as usize, 1.0);
        let r = vae.encode(&e, &s, sw, sh).unwrap();
        e.dev.synchronize().unwrap();
        println!(
            "reference {j}: {iw} x {ih} -> {sw} x {sh} -> latent {:?} in {:.0} ms; vs recorded (as the DiT got it) rel L2 {:.2e}",
            r.shape.0,
            t0.elapsed().as_secs_f64() * 1e3,
            rel(&r.to_f32().unwrap(), &read(&format!("{dir}/call0_ref{j}.f32")))
        );
        refs.push(r);
    }
    // a LoRA the recording merged: into the model loaded parked, then made resident
    let lora = m["lora"].as_array().cloned();
    let mut dit = Dit::load_as(
        &e,
        format!("{models}/{}", m["dit"].as_str().unwrap()),
        if lora.is_some() {
            Residency::Park
        } else {
            Residency::Load
        },
    )
    .unwrap();
    e.weights.ready().unwrap();
    if let Some(l) = &lora {
        e.weights.set_budget(64 << 30);
        let t0 = Instant::now();
        dit = dit
            .with_lora(
                &e,
                format!("{models}/{}", l[0].as_str().unwrap()),
                l[1].as_f64().unwrap() as f32,
                std::env::var_os("LORA_KEEP").is_some(),
            )
            .unwrap();
        dit.make_resident(&e).unwrap();
        println!(
            "LoRA {} at {} merged in {:.2} s",
            l[0],
            l[1],
            t0.elapsed().as_secs_f64()
        );
    }
    let sig = sampler::sigmas(steps, w, h);
    let want: Vec<f64> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let worst = sig
        .iter()
        .zip(&want)
        .map(|(s, w)| (*s as f64 - w).abs())
        .fold(0.0, f64::max);
    println!(
        "sigmas: {} steps, largest difference from the recorded {worst:.1e}",
        steps
    );
    let x = Tensor::from_f32(&e.dev, [128, h / 16, w / 16], &read(&format!("{dir}/noise.f32"))).unwrap();
    let g = Guidance {
        inpaint: None,
        cond: Cond {
            ctx: &cond,
            refs: &refs,
        },
        uncond: Some(Cond {
            ctx: &uncond,
            refs: &refs,
        }),
        cfg,
        preview: false,
    };
    let t0 = Instant::now();
    sampler::sample(
        &e,
        &dit,
        pixelago_engine::sampling::solvers::Sampler::Euler,
        &g,
        &x,
        &sig,
        |_| unreachable!(),
        |k, n, xs, _| {
            let s = read(&format!("{dir}/step{}.f32", k - 1));
            println!(
                "  step {k}/{n}: latent vs recorded rel L2 {:.2e}",
                rel(&xs.to_f32()?, &s)
            );
            Ok(())
        },
    )
    .unwrap();
    println!(
        "sampling: {:.2} s ({steps} steps, cfg {cfg})",
        t0.elapsed().as_secs_f64()
    );
    let fin = x.to_f32().unwrap();
    println!(
        "final latent vs recorded: rel L2 {:.2e}",
        rel(&fin, &read(&format!("{dir}/final.f32")))
    );
    drop(dit);
    let (rgb, iw, ih) = vae.decode(&e, &x).unwrap();
    pixelago_engine::png::write_rgb(std::path::Path::new(&format!("{dir}/engine.png")), &rgb, iw, ih).unwrap();
    // the recorded image ([H, W, 3], 0..1, the default VAE dtype) as 8-bit, against ours
    let want = read(&format!("{dir}/image.f32"));
    let mse: f64 = rgb
        .iter()
        .zip(&want)
        .map(|(g, w)| {
            let d = *g as f64 - (w.clamp(0.0, 1.0) as f64 * 255.0).round();
            d * d
        })
        .sum::<f64>()
        / rgb.len() as f64;
    println!(
        "image vs recorded: PSNR {:.1} dB (wrote {dir}/engine.png)",
        10.0 * (255.0f64 * 255.0 / mse).log10()
    );
}
