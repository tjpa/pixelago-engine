//! Z-Image's DiT against the recorded values: each DiT call's denoised prediction
//! x - sigma * out from the same input latent, sigma and text states, and the first call's stages.
//! Usage: zimage_dit_check <dit file> <ref dir> [calls] [park]
use std::collections::HashMap;
use std::time::Instant;

use pixelago_engine::models::flux2::dit::Dit as Flux2Dit;
use pixelago_engine::models::zimage::dit::{CH, Dit};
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
    // a LoRA merged into the recording (the file under the models folder beside the diffusion model's)
    if let Some(l) = &lora {
        let models = std::path::Path::new(&a[1]).parent().unwrap().parent().unwrap();
        // (making the merged model resident fetches all of it: the fetch window must hold it)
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
        let (b, h, w) = (xs[0], xs[2], xs[3]);
        let x = read(&format!("{dir}/call{i}_x.f32"));
        let ctx = read(&format!("{dir}/call{i}_ctx.f32"));
        let want = read(&format!("{dir}/call{i}_out.f32"));
        let sigmas = read(&format!("{dir}/call{i}_t.f32"));
        let cs = shape(&format!("call{i}_ctx"));
        let (nt, cw) = (cs[1], cs[2]);
        let lat = CH * h * w;
        for k in 0..b {
            let sigma = sigmas[k.min(sigmas.len() - 1)];
            let xt = Tensor::from_f32(&e.dev, [CH, h, w], &x[k * lat..(k + 1) * lat]).unwrap();
            let ct = Tensor::from_f32(&e.dev, [nt, cw], &ctx[k * nt * cw..(k + 1) * nt * cw]).unwrap();
            let mut stages: HashMap<String, Vec<f32>> = HashMap::new();
            e.dev.synchronize().unwrap();
            let t0 = Instant::now();
            let v = dit
                .forward_traced(&e, &xt, sigma, &ct, &mut |name, t| {
                    if i == 0 && k == 0 {
                        stages.insert(name.to_string(), t.to_f32()?);
                    }
                    Ok(())
                })
                .unwrap();
            let den = Flux2Dit::denoised(&e, &xt, &v, sigma).unwrap().to_f32().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "call {i} [{k}] sigma {sigma:.4}: denoised rel L2 {:.2e} ({ms:.0} ms)",
                rel(&den, &want[k * lat..(k + 1) * lat])
            );
            let mut names: Vec<&String> = stages.keys().collect();
            names.sort();
            if std::env::var("ZDBG").is_ok() {
                // every stage's largest magnitude and non-finite count (where values blow up)
                let mut all: Vec<&String> = names.clone();
                all.sort_by_key(|n| {
                    (
                        n.split('.').next().map(|p| {
                            [
                                "x_embedder",
                                "cap_embedder",
                                "t_embedder",
                                "context_refiner",
                                "noise_refiner",
                                "layers",
                                "final_layer",
                            ]
                            .iter()
                            .position(|q| q == &p)
                        }),
                        n.rsplit('.').next().and_then(|i| i.parse::<usize>().ok()),
                    )
                });
                for n in all {
                    let v = &stages[n];
                    println!(
                        "    {:20} max |x| {:.3e}, {} non-finite",
                        n,
                        v.iter().filter(|x| x.is_finite()).fold(0f32, |m, x| m.max(x.abs())),
                        v.iter().filter(|x| !x.is_finite()).count()
                    );
                }
            }
            for name in names {
                let p = format!("{dir}/call0_{name}.f32");
                if std::path::Path::new(&p).exists() {
                    let want = read(&p);
                    let got = &stages[name];
                    let note = if got.len() != want.len() {
                        format!(" (lengths {} vs {})", got.len(), want.len())
                    } else {
                        String::new()
                    };
                    println!("    {:20} rel L2 {:.2e}{note}", name, rel(got, &want));
                }
            }
        }
    }
    // the prompt and the negative prompt in one pass (their lengths differ): each pair of calls at one sigma (a CFG
    // run's), against the two passes on their own and against the recording
    let calls_v = m["calls"].as_array().unwrap();
    for i in 0..calls.min(limit).saturating_sub(1) {
        let (ti, tj) = (
            read(&format!("{dir}/call{i}_t.f32"))[0],
            read(&format!("{dir}/call{}_t.f32", i + 1))[0],
        );
        if ti != tj || calls_v[i]["text_len"] == calls_v[i + 1]["text_len"] {
            continue;
        }
        let xs = shape(&format!("call{i}_x"));
        let (h, w) = (xs[2], xs[3]);
        let x = Tensor::from_f32(&e.dev, [CH, h, w], &read(&format!("{dir}/call{i}_x.f32"))).unwrap();
        let ctx = |j: usize| {
            let s = shape(&format!("call{j}_ctx"));
            Tensor::from_f32(&e.dev, [s[1], s[2]], &read(&format!("{dir}/call{j}_ctx.f32"))).unwrap()
        };
        let (c0, c1) = (ctx(i), ctx(i + 1));
        let one: Vec<Vec<f32>> = [&c0, &c1]
            .iter()
            .map(|c| dit.forward(&e, &x, ti, c).unwrap().to_f32().unwrap())
            .collect();
        e.dev.synchronize().unwrap();
        let t0 = Instant::now();
        let both = dit.forward_batch(&e, &x, ti, &[&c0, &c1], &mut |_, _| Ok(())).unwrap();
        e.dev.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for (k, v) in both.iter().enumerate() {
            let den = Flux2Dit::denoised(&e, &x, v, ti).unwrap().to_f32().unwrap();
            println!(
                "calls {i}+{} batched [{k}]: denoised rel L2 {:.2e} vs recorded, output {:.2e} vs its own pass ({ms:.0} ms for both)",
                i + 1,
                rel(&den, &read(&format!("{dir}/call{}_out.f32", i + k))),
                rel(&v.to_f32().unwrap(), &one[k])
            );
        }
        break;
    }
}
