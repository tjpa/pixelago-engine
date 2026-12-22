//! Z-Image end to end against the recorded values: the engine's text encoder
//! (Qwen3 4B as Z-Image reads it), DiT, sampler and the FLUX.1 VAE, from the engine's own starting noise for the seed
//! (checked against the recorded noise first); each step's latent, the final latent and the image compared with the
//! recorded ones (relative L2, PSNR), and the image written beside the recording as engine.png. ZIMAGE_REF_COND=1 uses
//! the recorded text states instead of the engine's (to tell the text encoder's part from the DiT's).
//! Usage: zimage_sample_check <models dir> <tokenizer.json> <ref dir> [park]
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::qwen3::te::{TextEncoder, Use};
use pixelago_engine::models::zimage::dit::{CH, Dit};
use pixelago_engine::models::zimage::sampler::{self, Guidance};
use pixelago_engine::sampling::schedule::schedule;
use pixelago_engine::sampling::solvers::SAMPLERS;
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
    let res = if a.get(4).is_some_and(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let (w, h) = (
        m["width"].as_u64().unwrap() as usize,
        m["height"].as_u64().unwrap() as usize,
    );
    let steps = m["steps"].as_u64().unwrap() as usize;
    let cfg = m["cfg"].as_f64().unwrap() as f32;
    let seed = m["seed"].as_u64().unwrap() as u32;
    let sampler_name = m["sampler"].as_str().unwrap();
    let shape = |name: &str| -> Vec<usize> {
        m["tensors"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let (cond, uncond) = if std::env::var("ZIMAGE_REF_COND").is_ok() {
        let c = |n: &str| {
            let s = shape(n);
            Tensor::from_f32(&e.dev, [s[0], s[1]], &read(&format!("{dir}/{n}.f32"))).unwrap()
        };
        (c("cond"), c("uncond"))
    } else {
        let te = TextEncoder::load_as(
            &e,
            format!("{models}/{}", m["te"].as_str().unwrap()),
            &a[2],
            res,
            Use::ZImage.layers(),
        )
        .unwrap();
        e.weights.ready().unwrap();
        let t0 = Instant::now();
        let c = te.encode_for(&e, m["prompt"].as_str().unwrap(), Use::ZImage).unwrap();
        let u = te.encode_for(&e, m["negative"].as_str().unwrap(), Use::ZImage).unwrap();
        e.dev.synchronize().unwrap();
        println!(
            "text encoder: {:.0} ms for both prompts; vs recorded rel L2 {:.2e} (prompt), {:.2e} (negative)",
            t0.elapsed().as_secs_f64() * 1e3,
            rel(&c.to_f32().unwrap(), &read(&format!("{dir}/cond.f32"))),
            rel(&u.to_f32().unwrap(), &read(&format!("{dir}/uncond.f32")))
        );
        (c, u)
    };
    let t0 = Instant::now();
    // (a LoRA merges into a parked model: loaded parked, then made resident unless `park` was asked for)
    let lora = m["lora"].as_array().cloned();
    let mut dit = Dit::load_as(
        &e,
        format!("{models}/{}", m["dit"].as_str().unwrap()),
        if lora.is_some() { Residency::Park } else { res },
    )
    .unwrap();
    e.weights.ready().unwrap();
    // a LoRA merged into the recording (needs the model parked: run with `park`)
    if let Some(l) = &lora {
        // (making the merged model resident fetches all of it: the fetch window must hold it)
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
        if res == Residency::Load {
            dit.make_resident(&e).unwrap();
        }
        println!(
            "LoRA {} at {} merged in {:.2} s",
            l[0],
            l[1],
            t0.elapsed().as_secs_f64()
        );
    }
    // ATTENTION=int8|int8qk|fp16: the Attention node's choice
    if let Ok(a) = std::env::var("ATTENTION") {
        use pixelago_engine::ops::AttnMode;
        let mode = match a.as_str() {
            "int8" => AttnMode::Int8,
            "int8qk" => AttnMode::Int8Qk,
            _ => AttnMode::Fp16,
        };
        dit = dit.with_attention(mode);
        println!("attention {mode:?}");
    }
    println!("DiT loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let sig = schedule("simple", &sampler::SAMPLING, steps, 0).unwrap();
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
    println!("sigmas: {steps} steps, largest difference from the recorded ones {worst:.1e}");
    let x = sampler::noise(&e, h / 8, w / 8, seed).unwrap();
    let nw = read(&format!("{dir}/noise.f32"));
    let nx = x.to_f32().unwrap();
    println!(
        "noise for seed {seed}: {} of {} values differ from the recorded noise",
        nx.iter().zip(&nw).filter(|(a, b)| a != b).count(),
        nw.len()
    );
    assert_eq!(nx.len(), CH * (h / 8) * (w / 8));
    let kind = SAMPLERS
        .iter()
        .find(|s| s.0 == sampler_name)
        .unwrap_or_else(|| panic!("no sampler {sampler_name}"))
        .1;
    let g = Guidance {
        inpaint: None,
        cond: &cond,
        uncond: Some(&uncond),
        cfg,
        preview: false,
    };
    e.dev.synchronize().unwrap();
    let t0 = Instant::now();
    sampler::sample(
        &e,
        &dit,
        kind,
        &g,
        &x,
        &sig,
        |_| unreachable!(),
        |k, n, xs, _| {
            let p = format!("{dir}/step{}.f32", k - 1);
            if std::path::Path::new(&p).exists() && k < n {
                // the recorded step k is the latent before step k + 1: ours after step k
                println!(
                    "  step {k}/{n}: latent vs recorded rel L2 {:.2e}",
                    rel(&xs.to_f32()?, &read(&format!("{dir}/step{k}.f32")))
                );
            }
            Ok(())
        },
    )
    .unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "sampling: {:.2} s ({steps} steps, {sampler_name}, cfg {cfg})",
        t0.elapsed().as_secs_f64()
    );
    drop(dit);
    let vae = Vae::load(&e, format!("{models}/vae/ae.safetensors"), false).unwrap();
    let (rgb, iw, ih) = vae.decode(&e, &x).unwrap();
    pixelago_engine::png::write_rgb(std::path::Path::new(&format!("{dir}/engine.png")), &rgb, iw, ih).unwrap();
    // the recorded final latent is in the VAE's form (process_out applied): compare after the same
    let fin: Vec<f32> = x.to_f32().unwrap().iter().map(|v| v / 0.3611 + 0.1159).collect();
    println!(
        "final latent vs recorded: rel L2 {:.2e}",
        rel(&fin, &read(&format!("{dir}/final.f32")))
    );
    // the recorded image ([H, W, 3], 0..1) as 8-bit, against ours
    for name in ["image", "image_f32"] {
        let want = read(&format!("{dir}/{name}.f32"));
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
            "image vs recorded {name}: PSNR {:.1} dB",
            10.0 * (255.0f64 * 255.0 / mse).log10()
        );
    }
    println!("wrote {dir}/engine.png");
}
