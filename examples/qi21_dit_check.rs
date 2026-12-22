//! Qwen-Image 2.1's diffusion model against the recorded values: each call's
//! denoised prediction from the same input latent, sigma and text states (the text's prefix computed once, as a run
//! does), the first call's stages, and then the whole sampling loop (euler at the recording's sigmas) against the
//! recorded steps.
//! Usage: qi21_dit_check <dit file> <ref dir> [calls] [park]
//! QI21_LORA=<file>[:strength[:bf16]] merges a LoRA first (its int8 layers kept int8, or with `bf16` merged to bf16).
use std::collections::HashMap;
use std::time::Instant;

use pixelago_engine::models::qi21::dit::{CH, Dit};
use pixelago_engine::models::qi21::{LATENT_MEAN, LATENT_STD};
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
    assert_eq!(got.len(), want.len(), "sizes differ");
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
    let calls: usize = a.get(3).map_or(3, |s| s.parse().unwrap());
    let res = if a.get(4).is_some_and(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let t0 = Instant::now();
    let lora = std::env::var("QI21_LORA").ok();
    let dit = Dit::load_as(&e, &a[1], if lora.is_some() { Residency::Park } else { res }).unwrap();
    e.weights.ready().unwrap();
    let dit = match &lora {
        Some(l) => {
            e.weights.set_budget(64 << 30);
            let mut p = l.split(':');
            let file = p.next().unwrap();
            let strength: f32 = p.next().map_or(1.0, |s| s.parse().unwrap());
            let keep = p.next() != Some("bf16");
            let d = dit.with_lora(&e, file, strength, keep).unwrap();
            if res == Residency::Load {
                d.make_resident(&e).unwrap();
            }
            d
        }
        None => dit,
    };
    // QI21_ATTN=int8 | int8qk | fp16: every block's attention as the Attention node sets it (unset: the file's choice)
    let dit = match std::env::var("QI21_ATTN").as_deref() {
        Ok("int8") => dit.with_attention(pixelago_engine::ops::AttnMode::Int8),
        Ok("int8qk") => dit.with_attention(pixelago_engine::ops::AttnMode::Int8Qk),
        Ok("fp16") => dit.with_attention(pixelago_engine::ops::AttnMode::Fp16),
        _ => dit,
    };
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let shape = |n: &str| -> Vec<usize> {
        m["tensors"][n]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let ctx_shape = shape("call0_ctx");
    let (nt, cw) = (ctx_shape[1], ctx_shape[2]);
    let ctx = Tensor::from_f32(&e.dev, [nt, cw], &read(&format!("{dir}/call0_ctx.f32"))).unwrap();
    let ls = shape("call0_x");
    let (h, w) = (ls[2], ls[3]);
    let mut stages: HashMap<String, Vec<f32>> = HashMap::new();
    let t0 = Instant::now();
    let prefix = dit
        .prefix_traced(&e, &ctx, &mut |n, t| {
            stages.insert(n.to_string(), t.to_f32()?);
            Ok(())
        })
        .unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "text prefix ({nt} tokens) in {:.0} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    let sigmas: Vec<f32> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let n_calls = m["calls"].as_array().unwrap().len();
    for i in 0..calls.min(n_calls) {
        let x = Tensor::from_f32(&e.dev, [CH, h, w], &read(&format!("{dir}/call{i}_x.f32"))).unwrap();
        let sigma = read(&format!("{dir}/call{i}_t.f32"))[0];
        let t0 = Instant::now();
        let out = dit
            .forward_traced(&e, &x, sigma, &prefix, &mut |n, t| {
                if i == 0 {
                    stages.insert(n.to_string(), t.to_f32()?);
                    // QI21_DUMP=<dir>: the traced attention inputs there (raw f32, their shapes in shapes.txt)
                    if let (Ok(dir), true) = (std::env::var("QI21_DUMP"), n.starts_with("attn.")) {
                        let v = t.to_f32()?;
                        std::fs::write(
                            format!("{dir}/{n}.f32"),
                            v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
                        )?;
                        let line = format!("{n} {:?}\n", t.shape.0);
                        use std::io::Write;
                        std::fs::OpenOptions::new()
                            .append(true)
                            .create(true)
                            .open(format!("{dir}/shapes.txt"))?
                            .write_all(line.as_bytes())?;
                    }
                }
                Ok(())
            })
            .unwrap();
        e.dev.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        // (the recording holds the denoised prediction, x - sigma * out)
        let xv = read(&format!("{dir}/call{i}_x.f32"));
        let den: Vec<f32> = xv
            .iter()
            .zip(&out.to_f32().unwrap())
            .map(|(x, o)| x - sigma * o)
            .collect();
        let want = read(&format!("{dir}/call{i}_out.f32"));
        let v_want: Vec<f32> = xv.iter().zip(&want).map(|(x, d)| (x - d) / sigma.max(1e-6)).collect();
        let v_got: Vec<f32> = xv.iter().zip(&den).map(|(x, d)| (x - d) / sigma.max(1e-6)).collect();
        println!(
            "call {i:2} (sigma {sigma:.4}): denoised rel L2 {:.2e}, velocity {:.2e}, {ms:.0} ms",
            rel(&den, &want),
            rel(&v_got, &v_want)
        );
        if i == 0 {
            let mut names: Vec<_> = stages.keys().cloned().collect();
            names.sort();
            for n in names {
                let f = format!("{dir}/call0_{}.f32", n.replace('.', "_"));
                if std::path::Path::new(&f).exists() {
                    let want = read(&f);
                    let got = &stages[&n];
                    if got.len() == want.len() {
                        println!("  {n:24} rel L2 {:.2e}", rel(got, &want));
                    } else {
                        println!("  {n:24} {} values, the recording {}", got.len(), want.len());
                    }
                }
            }
        }
    }
    // the whole loop: euler at the recording's sigmas from its noise (the recording holds x before each step, and its
    // final latent in the VAE's space: times the deviation plus the mean)
    let mut x = Tensor::from_f32(&e.dev, [CH, h, w], &read(&format!("{dir}/noise.f32"))).unwrap();
    let t0 = Instant::now();
    for (k, pair) in sigmas.windows(2).enumerate() {
        let xv = x.to_f32().unwrap();
        let p = format!("{dir}/step{k}.f32");
        if std::path::Path::new(&p).exists() && (k % 4 == 0 || k + 2 == sigmas.len()) {
            println!("  before step {k:2}: rel L2 {:.2e}", rel(&xv, &read(&p)));
        }
        let vv = dit.forward(&e, &x, pair[0], &prefix).unwrap().to_f32().unwrap();
        let next: Vec<f32> = xv.iter().zip(&vv).map(|(x, v)| x + (pair[1] - pair[0]) * v).collect();
        x = Tensor::from_f32(&e.dev, [CH, h, w], &next).unwrap();
    }
    let hw = h * w;
    let out: Vec<f32> = x
        .to_f32()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| v * LATENT_STD[i / hw] + LATENT_MEAN[i / hw])
        .collect();
    println!(
        "{} steps in {:.2} s; final rel L2 {:.2e}",
        sigmas.len() - 1,
        t0.elapsed().as_secs_f64(),
        rel(&out, &read(&format!("{dir}/final.f32")))
    );
    std::fs::write(
        format!("{dir}/ours_final.f32"),
        out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
}
