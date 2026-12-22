//! Z-Image against its authors' own code (recorded on the original release; the engine reading
//! checkpoints converted from that release): the prompt's tokens and the text encoder's output; each transformer call
//! from the recorded inputs (its output, and the denoised latent x - sigma * out); the whole run from the recorded
//! noise with the release's sampling (flow-match Euler on the manifest's sigmas: x += (s' - s) out), each step's latent
//! against the recorded one; and the decoded picture in dB.
//! Usage: zimage_release_check <dit.safetensors> <text encoder.safetensors> <vae.safetensors> <tokenizer.json>
//!        <dump dir> [out.png]
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::qwen3::te::{TextEncoder, Use};
use pixelago_engine::models::zimage::dit::{CH, Dit};
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor, png};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks(4)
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dit_file, te_file, vae_file, tok, dir) = (&a[1], &a[2], &a[3], &a[4], &a[5]);
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape = |n: &str| -> Vec<usize> {
        m["tensors"][n]
            .as_array()
            .unwrap_or_else(|| panic!("no {n} in the dump"))
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let e = Engine::new(0).unwrap();

    // the text encoder
    let te = TextEncoder::load_as(&e, te_file, tok, Residency::Load, Use::ZImage.layers()).unwrap();
    let prompt = m["prompt"].as_str().unwrap();
    let ids = te.tokens_for(prompt, Use::ZImage).unwrap();
    let want_ids: Vec<u32> = m["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    println!(
        "tokens: {} (recorded {}), {}",
        ids.len(),
        want_ids.len(),
        if ids == want_ids { "identical" } else { "DIFFERENT" }
    );
    let cond = te.encode_ids_for(&e, &ids, Use::ZImage, None).unwrap();
    let want_cond = read(&format!("{dir}/cond.f32"));
    let cond_v = cond.to_f32().unwrap();
    if cond_v.len() == want_cond.len() {
        println!("text encoder: rel L2 {:.2e}", rel(&cond_v, &want_cond));
    } else {
        println!("text encoder: {:?}, recorded {:?}", cond.shape, shape("cond"));
    }
    drop(te);

    // each transformer call, from the recorded inputs
    let t0 = Instant::now();
    let dit = Dit::load_as(&e, dit_file, Residency::Load).unwrap();
    e.weights.ready().unwrap();
    println!("transformer loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let ts: Vec<f64> = m["t"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    for (i, t) in ts.iter().enumerate() {
        let sigma = (1.0 - t) as f32;
        let xs = shape(&format!("call{i}_x"));
        let cs = shape(&format!("call{i}_ctx"));
        let x = read(&format!("{dir}/call{i}_x.f32"));
        let xt = Tensor::from_f32(&e.dev, [CH, xs[1], xs[2]], &x).unwrap();
        let ct = Tensor::from_f32(&e.dev, [cs[0], cs[1]], &read(&format!("{dir}/call{i}_ctx.f32"))).unwrap();
        let out = dit.forward(&e, &xt, sigma, &ct).unwrap().to_f32().unwrap();
        let want = read(&format!("{dir}/call{i}_out.f32"));
        let den = |o: &[f32]| -> Vec<f32> { x.iter().zip(o).map(|(x, o)| x - sigma * o).collect() };
        println!(
            "call {i} sigma {sigma:.4}: output rel L2 {:.2e}, denoised {:.2e}",
            rel(&out, &want),
            rel(&den(&out), &den(&want))
        );
    }

    // the whole run: the recorded noise, the engine's own conditioning, the release's Euler steps
    let sigmas: Vec<f32> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let ns = shape("noise");
    let mut x = read(&format!("{dir}/noise.f32"));
    for x in x.iter_mut() {
        *x *= sigmas[0];
    }
    let t0 = Instant::now();
    for k in 0..sigmas.len() - 1 {
        let xt = Tensor::from_f32(&e.dev, [CH, ns[1], ns[2]], &x).unwrap();
        let out = dit.forward(&e, &xt, sigmas[k], &cond).unwrap().to_f32().unwrap();
        let d = sigmas[k + 1] - sigmas[k];
        for (x, o) in x.iter_mut().zip(&out) {
            *x += d * o;
        }
        println!(
            "step {}: latent rel L2 {:.2e}",
            k + 1,
            rel(&x, &read(&format!("{dir}/step{}.f32", k + 1)))
        );
    }
    println!("sampling: {:.1} s", t0.elapsed().as_secs_f64());
    drop(dit);

    // the picture
    let vae = Vae::load(&e, vae_file, false).unwrap();
    let lat = Tensor::from_f32(&e.dev, [CH, ns[1], ns[2]], &x).unwrap();
    let img = vae.decode_f32(&e, &lat).unwrap().to_f32().unwrap();
    let (h, w) = (ns[1] * 8, ns[2] * 8);
    let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round();
    let got: Vec<f32> = (0..h * w * 3)
        .map(|i| (img[(i % 3) * h * w + i / 3] + 1.0) / 2.0)
        .collect();
    let want = read(&format!("{dir}/image.f32"));
    let mse = got
        .iter()
        .zip(&want)
        .map(|(g, w)| ((to8(*g) - to8(*w)) as f64).powi(2))
        .sum::<f64>()
        / want.len() as f64;
    println!(
        "picture: {:.1} dB against the recorded one (8-bit)",
        10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10()
    );
    if let Some(p) = a.get(6) {
        let rgb: Vec<u8> = got.iter().map(|v| to8(*v) as u8).collect();
        png::write_rgb(std::path::Path::new(p), &rgb, w as u32, h as u32).unwrap();
        println!("wrote {p}");
    }
}
