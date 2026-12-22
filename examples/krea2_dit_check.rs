//! Krea 2's diffusion model against the recorded values: each call's denoised
//! prediction x - sigma * out from the same input latent, sigma, text states and reference latents (if any), and the
//! first call's stages.
//! Usage: krea2_dit_check <dit file> <ref dir> [calls] [park]
use std::collections::HashMap;
use std::time::Instant;

use pixelago_engine::models::flux2::dit::Dit as Flux2Dit;
use pixelago_engine::models::krea2::dit::{CH, Dit};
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
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let t0 = Instant::now();
    let res = if a.get(4).is_some_and(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let lora = m["lora"].as_array().cloned();
    let mut dit = Dit::load_as(&e, &a[1], if lora.is_some() { Residency::Park } else { res }).unwrap();
    e.weights.ready().unwrap();
    // a LoRA the recording merged (the file under the models folder beside the diffusion model's); LORA_KEEP: int8
    // layers kept int8
    if let Some(l) = &lora {
        let models = std::path::Path::new(&a[1]).parent().unwrap().parent().unwrap();
        e.weights.set_budget(64 << 30);
        dit = dit
            .with_lora(
                &e,
                models.join(l[0].as_str().unwrap()),
                l[1].as_f64().unwrap() as f32,
                std::env::var_os("LORA_KEEP").is_some(),
            )
            .unwrap();
        if res == Residency::Load {
            dit.make_resident(&e).unwrap();
        }
        println!("LoRA {} at {} merged", l[0], l[1]);
    }
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let calls = m["calls"].as_array().unwrap().len();
    let limit = a.get(3).map_or(calls, |s| s.parse().unwrap());
    let shape = |name: &str| -> Vec<usize> {
        m["tensors"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    for i in 0..calls.min(limit) {
        let xs = shape(&format!("call{i}_x"));
        let (h, w) = (xs[xs.len() - 2], xs[xs.len() - 1]);
        let x = read(&format!("{dir}/call{i}_x.f32"));
        let ctx = read(&format!("{dir}/call{i}_ctx.f32"));
        let want = read(&format!("{dir}/call{i}_out.f32"));
        let sigma = read(&format!("{dir}/call{i}_t.f32"))[0];
        let cs = shape(&format!("call{i}_ctx"));
        let (nt, cw) = (cs[1], cs[2]);
        let xt = Tensor::from_f32(&e.dev, [CH, h, w], &x).unwrap();
        // the reference latents the call was given (a style reference's recording)
        let refs: Vec<Tensor> = (0..)
            .map_while(|j| {
                let name = format!("call{i}_ref{j}");
                m["tensors"].get(&name)?;
                let s = shape(&name);
                let (rh, rw) = (s[s.len() - 2], s[s.len() - 1]);
                Some(Tensor::from_f32(&e.dev, [CH, rh, rw], &read(&format!("{dir}/{name}.f32"))).unwrap())
            })
            .collect();
        let ct = Tensor::from_f32(&e.dev, [nt, cw], &ctx).unwrap();
        let mut stages: HashMap<String, Vec<f32>> = HashMap::new();
        e.dev.synchronize().unwrap();
        let t0 = Instant::now();
        let v = dit
            .forward_traced(&e, &xt, sigma, &ct, &refs, &mut |name, t| {
                if i == 0 {
                    stages.insert(name.to_string(), t.to_f32()?);
                }
                Ok(())
            })
            .unwrap();
        let den = Flux2Dit::denoised(&e, &xt, &v, sigma).unwrap().to_f32().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "call {i} sigma {sigma:.4}: denoised rel L2 {:.2e} ({ms:.0} ms)",
            rel(&den, &want)
        );
        let mut names: Vec<&String> = stages.keys().collect();
        names.sort();
        for name in names {
            let got = &stages[name];
            let file = format!("{dir}/call0_{name}.f32");
            if std::fs::metadata(&file).is_err() {
                continue;
            }
            let want = read(&file);
            // (the recording's last layer runs on every token, this one on the image's: the image's rows of it, after
            // the text's, before any reference's)
            let want = if *name == "last" {
                let ctx_rows = shape("call0_ctx")[1];
                &want[ctx_rows * 64..ctx_rows * 64 + got.len()]
            } else {
                &want[want.len() - got.len()..]
            };
            println!("  {name}: rel L2 {:.2e} ({} values)", rel(got, want), got.len());
            // DUMP=<dir>: each stage written there, to compare with another run
            if let Ok(d) = std::env::var("DUMP") {
                let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{d}/{name}.f32"), bytes).unwrap();
            }
        }
    }
}
