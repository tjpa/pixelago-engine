//! The MOSS-Image DiT against the recorded values: for the first few recorded DiT
//! calls, the same input latent, sigma and text states, and the denoised prediction x - sigma * v compared to the
//! recorded one; with the time a forward takes.
//! Usage: moss_dit_check <dit.safetensors> <ref dir> [calls]
use std::time::Instant;

use pixelago_engine::models::moss::dit::Dit;
use pixelago_engine::models::moss::sampler;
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let calls: usize = a.get(3).map_or(2, |s| s.parse().unwrap());
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let mut dit = Dit::load_as(&e, &a[1], Residency::Load).unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    // MOSS_LORA=<file>: the LoRA at strength 1, against the recorded calls (lora_call<i>_out)
    // MOSS_LORA_STRENGTH: the strength it was recorded with (default 1)
    let lora = std::env::var("MOSS_LORA").ok();
    let base_dit = dit.clone();
    if let Some(p) = &lora {
        let st: f32 = std::env::var("MOSS_LORA_STRENGTH").map_or(1.0, |v| v.parse().unwrap());
        let t1 = Instant::now();
        dit = dit.with_lora(&e, p, st).unwrap();
        println!(
            "LoRA merged in {:.2} s ({} MB of merged weights), strength {st}",
            t1.elapsed().as_secs_f64(),
            dit.merged_mb()
        );
    }
    let shape = |n: &str| -> Vec<usize> {
        m["tensors"][n]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let ctx_of = |name: &str| {
        let s = shape(name);
        Tensor::from_f32(
            &e.dev,
            [s[s.len() - 2], s[s.len() - 1]],
            &read(&format!("{dir}/{name}.f32")),
        )
        .unwrap()
    };
    let (cond, uncond) = (ctx_of("cond"), ctx_of("uncond"));
    let slg = &m["slg"];
    let sigmas: Vec<f64> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let picks: Vec<usize> = if calls == 0 {
        vec![0, 1, 24, 25, 48, 49]
    } else {
        (0..calls).collect()
    };
    for i in picks {
        let tl = m["calls"][i]["text_len"].as_u64().unwrap() as usize;
        let (ctx, which) = if tl == cond.shape.0[0] {
            (&cond, "cond")
        } else {
            (&uncond, "uncond")
        };
        let xs = shape(&format!("call{i}_x"));
        let x = read(&format!("{dir}/call{i}_x.f32"));
        let sigma = read(&format!("{dir}/call{i}_t.f32"))[0];
        let lat = Tensor::from_f32(&e.dev, [xs[1], xs[2], xs[3]], &x).unwrap();
        // skip-layer guidance leaves block 22 out of the negative prompt's calls while sigma is in its range
        let _ = &sigmas;
        let (hi, lo) = (
            sampler::percent_to_sigma(slg["start"].as_f64().unwrap()),
            sampler::percent_to_sigma(slg["end"].as_f64().unwrap()),
        );
        let in_range = (sigma as f64) <= hi && (sigma as f64) >= lo;
        let skip = if which == "uncond" && in_range {
            slg["layer"].as_u64().map(|l| l as usize)
        } else {
            None
        };
        let mut trace = Some(Vec::new());
        let _ = dit
            .forward_traced(&e, &lat, sigma, ctx, skip, None, None, &mut trace)
            .unwrap()
            .to_f32()
            .unwrap();
        if i == 0 && lora.is_some() {
            // the LoRA's effect at the first places it acts, against the recorded one (lora_call0_<module> minus
            // call0_<module>)
            let mut bt = Some(Vec::new());
            let _ = base_dit
                .forward_traced(&e, &lat, sigma, ctx, skip, None, None, &mut bt)
                .unwrap();
            let bt = bt.unwrap();
            for (name, v) in trace.as_ref().unwrap() {
                let p = format!("{dir}/lora_call0_{name}.f32");
                if !std::path::Path::new(&p).exists() {
                    continue;
                }
                let bp = std::env::var("MOSS_LORA_BASE").unwrap_or_default();
                let (cl, cb) = (read(&p), read(&format!("{dir}/{bp}call0_{name}.f32")));
                let eb = &bt.iter().find(|(n, _)| n == name).unwrap().1;
                let eff_c: Vec<f32> = cl.iter().zip(&cb).map(|(a, b)| a - b).collect();
                let eff_e: Vec<f32> = v.iter().zip(eb).map(|(a, b)| a - b).collect();
                println!(
                    "  {name:14} the LoRA moves the recording by {:.2e}; the engine's effect is {:.2e} from the recorded effect",
                    rel(&cl, &cb),
                    rel(&eff_e, &eff_c)
                );
            }
        }
        if i == 0 {
            for (name, v) in trace.unwrap() {
                let p = format!("{dir}/call0_{name}.f32");
                if std::path::Path::new(&p).exists() {
                    println!("  {name:26} rel L2 {:.2e}", rel(&v, &read(&p)));
                }
            }
        }
        let t1 = Instant::now();
        let v = dit
            .forward(&e, &lat, sigma, ctx, skip, None, None)
            .unwrap()
            .to_f32()
            .unwrap();
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let den: Vec<f32> = x.iter().zip(&v).map(|(xi, vi)| xi - sigma * vi).collect();
        let bp = std::env::var("MOSS_LORA_BASE").unwrap_or_default();
        let base = read(&format!("{dir}/{bp}call{i}_out.f32"));
        let want = if lora.is_some() {
            read(&format!("{dir}/lora_call{i}_out.f32"))
        } else {
            base.clone()
        };
        println!(
            "call {i} ({which}, sigma {sigma:.4}, skip {skip:?}): denoised rel L2 {:.2e}, {ms:.0} ms",
            rel(&den, &want)
        );
        if lora.is_some() {
            // the LoRA's effect in each: (with - without), the engine's against the recorded one
            let vb = base_dit
                .forward(&e, &lat, sigma, ctx, skip, None, None)
                .unwrap()
                .to_f32()
                .unwrap();
            let den_b: Vec<f32> = x.iter().zip(&vb).map(|(xi, vi)| xi - sigma * vi).collect();
            let eff_e: Vec<f32> = den.iter().zip(&den_b).map(|(a, b)| a - b).collect();
            let eff_c: Vec<f32> = want.iter().zip(&base).map(|(a, b)| a - b).collect();
            println!(
                "  the LoRA moves the recorded prediction by {:.2e} of it; the engine's effect is {:.2e} from the recorded effect",
                rel(&want, &base),
                rel(&eff_e, &eff_c)
            );
        }
    }
}
