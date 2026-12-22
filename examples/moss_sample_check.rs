//! MOSS-Image sampling against the recorded run: the same starting noise and
//! text states, Euler with CFG and skip-layer guidance; the latent compared after every step, then the decoded image
//! (PSNR against the recording's f32 decode and its default fp16 one). Writes the engine's PNG.
//! Usage: moss_sample_check <models dir> <ref dir> <out.png>
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::moss::dit::Dit;
use pixelago_engine::models::moss::sampler::{self, Guidance, Slg};
use pixelago_engine::sampling::solvers::Sampler;
use pixelago_engine::{Engine, Residency, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(g: &[f32], w: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in g.iter().zip(w) {
        n += (*a as f64 - *b as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d).sqrt()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

fn to_u8(img_hwc: &[f32]) -> Vec<u8> {
    img_hwc
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (models, dir) = (&a[1], &a[2]);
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
    let e = Engine::new(0).unwrap();
    let dit = Dit::load_as(
        &e,
        format!("{models}/diffusion_models/moss_image_base_int8_convrot.safetensors"),
        Residency::Load,
    )
    .unwrap();
    let vae = Vae::load(&e, format!("{models}/vae/flux2-vae_small.safetensors"), false).unwrap();
    let ctx_of = |name: &str| {
        let s = shape(name);
        Tensor::from_f32(
            &e.dev,
            [s[s.len() - 2], s[s.len() - 1]],
            &read(&format!("{dir}/{name}.f32")),
        )
        .unwrap()
    };
    // MOSS_TE=1: the engine's own text encoder instead of the recorded conditioning
    let (cond, uncond) = if std::env::var("MOSS_TE").is_ok() {
        let te = pixelago_engine::models::moss::te::TextEncoder::load_as(
            &e,
            format!("{models}/text_encoders/qwen3.5_9b_int8_convrot.safetensors"),
            std::env::var("MOSS_TOK").expect("MOSS_TOK: the tokenizer.json"),
            Residency::Load,
        )
        .unwrap();
        let (c, u) = (
            te.encode(&e, m["prompt"].as_str().unwrap()).unwrap(),
            te.encode(&e, m["negative"].as_str().unwrap()).unwrap(),
        );
        let (cr, ur) = (read(&format!("{dir}/cond.f32")), read(&format!("{dir}/uncond.f32")));
        println!(
            "engine text encoder: cond rel L2 {:.2e}, uncond {:.2e}",
            rel(&c.to_f32().unwrap(), &cr),
            rel(&u.to_f32().unwrap(), &ur)
        );
        (c, u)
    } else {
        (ctx_of("cond"), ctx_of("uncond"))
    };
    let steps = m["steps"].as_u64().unwrap() as usize;
    let want_s: Vec<f64> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let got_s = pixelago_engine::sampling::schedule::schedule("simple", &sampler::SAMPLING, steps, 0).unwrap();
    let ds = got_s
        .iter()
        .zip(&want_s)
        .map(|(g, w)| (*g as f64 - w).abs())
        .fold(0.0, f64::max);
    println!(
        "sigmas: {} values, largest difference from the recording's {ds:.1e}",
        got_s.len()
    );
    let ns = shape("noise");
    let x = Tensor::from_f32(&e.dev, [ns[1], ns[2], ns[3]], &read(&format!("{dir}/noise.f32"))).unwrap();
    let slg = &m["slg"];
    let g = Guidance {
        inpaint: None,
        cond: &cond,
        uncond: Some(&uncond),
        cfg: m["cfg"].as_f64().unwrap() as f32,
        slg: Some(Slg {
            layer: slg["layer"].as_u64().unwrap() as usize,
            start: slg["start"].as_f64().unwrap(),
            end: slg["end"].as_f64().unwrap(),
        }),
        control: None,
        refs: None,
        uncond_refs: None,
        preview: false,
    };
    // MOSS_SAMPLER=er_sde: er_sde on the recorded noise draws, against the
    // recorded er_sde run
    let er = std::env::var("MOSS_SAMPLER").is_ok_and(|v| v == "er_sde");
    let (pre, fin_name) = if er { ("er_step", "er_final") } else { ("step", "final") };
    let t0 = Instant::now();
    let each = |k: usize, n: usize, x: &Tensor, _| {
        if k < n && (k <= 3 || k.is_multiple_of(6)) {
            let want = read(&format!("{dir}/{pre}{k}.f32"));
            println!("  after step {k:2}: latent rel L2 {:.2e}", rel(&x.to_f32()?, &want));
        }
        Ok(())
    };
    if er {
        let nshape = [ns[1], ns[2], ns[3]];
        sampler::sample(
            &e,
            &dit,
            &x,
            Sampler::ErSde,
            &got_s,
            &g,
            |i| Tensor::from_f32(&e.dev, nshape, &read(&format!("{dir}/sde_noise{i}.f32"))),
            each,
        )
        .unwrap();
    } else {
        sampler::sample(&e, &dit, &x, Sampler::Euler, &got_s, &g, |_| unreachable!(), each).unwrap();
    }
    e.dev.synchronize().unwrap();
    let ts = t0.elapsed().as_secs_f64();
    let fin = x.to_f32().unwrap();
    println!(
        "final latent rel L2 {:.2e}; sampling {ts:.2} s ({:.0} ms a step)",
        rel(&fin, &read(&format!("{dir}/{fin_name}.f32"))),
        ts * 1e3 / steps as f64
    );
    let t1 = Instant::now();
    let (rgb, w, h) = vae.decode(&e, &x).unwrap();
    println!("decode {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
    if er {
        // the recorded er_sde latent decoded by the engine's VAE: the same decoder, so only the sampling differs
        let lt = Tensor::from_f32(&e.dev, [ns[1], ns[2], ns[3]], &read(&format!("{dir}/er_final.f32"))).unwrap();
        let (want, _, _) = vae.decode(&e, &lt).unwrap();
        println!(
            "PSNR against the recorded er_sde latent (decoded here): {:.2} dB",
            psnr(&rgb, &want)
        );
    }
    for name in ["image_f32", "image"] {
        let want = to_u8(&read(&format!("{dir}/{name}.f32")));
        println!("PSNR against the recorded {name}: {:.2} dB", psnr(&rgb, &want));
    }
    let a32 = to_u8(&read(&format!("{dir}/image_f32.f32")));
    let a16 = to_u8(&read(&format!("{dir}/image.f32")));
    println!("(the recording's own f32 vs fp16 decode: {:.2} dB)", psnr(&a32, &a16));
    pixelago_engine::png::write_rgb(std::path::Path::new(&a[3]), &rgb, w, h).unwrap();
}
