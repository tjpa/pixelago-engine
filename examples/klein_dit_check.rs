//! The FLUX.2 DiT (FLUX.2 Klein) against the recorded values: each DiT call's
//! denoised prediction x - sigma * v from the same input latent, sigma and text states, and the first call's stages.
//! Usage: klein_dit_check <dit file> <ref dir> [calls]
use std::collections::HashMap;
use std::time::Instant;

use pixelago_engine::models::flux2::dit::{Cond, Dit};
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
    let dit = Dit::load_as(&e, &a[1], Residency::Load).unwrap();
    e.weights.ready().unwrap();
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
        let sigma = read(&format!("{dir}/call{i}_t.f32"))[0];
        let cs = shape(&format!("call{i}_ctx"));
        let (nt, cw) = (cs[1], cs[2]);
        let lat = 128 * h * w;
        // the reference images' latents as the DiT received them (an edit), one batch entry's
        let refs: Vec<Tensor> = (0..)
            .map_while(|j| {
                let name = format!("call{i}_ref{j}");
                m["tensors"].get(&name).map(|_| {
                    let s = shape(&name);
                    let v = read(&format!("{dir}/{name}.f32"));
                    Tensor::from_f32(&e.dev, [128, s[2], s[3]], &v[..128 * s[2] * s[3]]).unwrap()
                })
            })
            .collect();
        if i == 0 && !refs.is_empty() {
            println!(
                "{} reference image(s): {:?}",
                refs.len(),
                refs.iter().map(|r| r.shape.0.clone()).collect::<Vec<_>>()
            );
        }
        for k in 0..b {
            let xt = Tensor::from_f32(&e.dev, [128, h, w], &x[k * lat..(k + 1) * lat]).unwrap();
            let ct = Tensor::from_f32(&e.dev, [nt, cw], &ctx[k * nt * cw..(k + 1) * nt * cw]).unwrap();
            let mut stages: HashMap<String, Vec<f32>> = HashMap::new();
            let t0 = Instant::now();
            let v = dit
                .forward_traced(&e, &xt, sigma, &ct, &refs, &mut |name, t| {
                    if i == 0 && k == 0 {
                        stages.insert(name.to_string(), t.to_f32()?);
                    }
                    Ok(())
                })
                .unwrap();
            let den = Dit::denoised(&e, &xt, &v, sigma).unwrap().to_f32().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "call {i} [{k}] sigma {sigma:.4}: denoised rel L2 {:.2e} ({ms:.0} ms)",
                rel(&den, &want[k * lat..(k + 1) * lat])
            );
            let mut names: Vec<&String> = stages.keys().collect();
            names.sort();
            for name in names {
                for suffix in ["", "_bf16lin", "_again"] {
                    let p = format!("{dir}/call0_{name}{suffix}.f32");
                    if std::path::Path::new(&p).exists() {
                        println!(
                            "    {:26} rel L2 {:.2e}",
                            format!("{name}{suffix}"),
                            rel(&stages[name], &read(&p))
                        );
                    }
                }
            }
        }
        // the batch in one pass (the prompt and the negative prompt, as the sampler runs them): against the recording,
        // and against the calls one at a time
        if b == 2 {
            let xt = Tensor::from_f32(&e.dev, [128, h, w], &x[..lat]).unwrap();
            let x1 = Tensor::from_f32(&e.dev, [128, h, w], &x[lat..2 * lat]).unwrap();
            assert_eq!(xt.to_f32().unwrap(), x1.to_f32().unwrap(), "the batch's latents differ");
            let cts: Vec<Tensor> = (0..2)
                .map(|k| Tensor::from_f32(&e.dev, [nt, cw], &ctx[k * nt * cw..(k + 1) * nt * cw]).unwrap())
                .collect();
            let one: Vec<Vec<f32>> = cts
                .iter()
                .map(|c| {
                    dit.forward_traced(&e, &xt, sigma, c, &refs, &mut |_, _| Ok(()))
                        .unwrap()
                        .to_f32()
                        .unwrap()
                })
                .collect();
            e.dev.synchronize().unwrap();
            let t0 = Instant::now();
            let vs = dit
                .forward_batch(
                    &e,
                    &xt,
                    sigma,
                    &[
                        Cond {
                            ctx: &cts[0],
                            refs: &refs,
                        },
                        Cond {
                            ctx: &cts[1],
                            refs: &refs,
                        },
                    ],
                    &mut |_, _| Ok(()),
                )
                .unwrap();
            e.dev.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            for k in 0..2 {
                let den = Dit::denoised(&e, &xt, &vs[k], sigma).unwrap().to_f32().unwrap();
                let v = vs[k].to_f32().unwrap();
                println!(
                    "call {i} [{k}] batched: denoised rel L2 {:.2e} vs recorded, velocity {:.2e} vs unbatched ({ms:.0} ms for both)",
                    rel(&den, &want[k * lat..(k + 1) * lat]),
                    rel(&v, &one[k])
                );
            }
        }
    }
}
