//! Ideogram 4.6's diffusion model against a recording: each call's velocity from
//! the same image tokens, time, text states and reference latents, and the first call's blocks.
//! Usage: ideogram_dit_check <dit file> <ref dir> [calls] [park] [fp16 | int8qk | int8]   (the attention; default the
//! model's own) [lora=<file> [strength=<s>]] [want=<prefix>]   (a LoRA applied, its strength 1 by default; the
//! calls' velocities to compare from <prefix><i>_out.f32, a recording of the same calls with the LoRA, instead of
//! the recording's own)
use std::time::Instant;

use pixelago_engine::models::ideogram::dit::{CH, Dit, TAPS, TXT_DIM};
use pixelago_engine::ops::AttnMode;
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
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

/// The recording's image tokens ([cells][128], element patch * 32 + channel) as the packed latent [128][cells].
fn packed(tok: &[f32], cells: usize) -> Vec<f32> {
    let mut x = vec![0f32; CH * cells];
    for cell in 0..cells {
        for p in 0..4 {
            for ch in 0..32 {
                x[(ch * 4 + p) * cells + cell] = tok[cell * CH + p * 32 + ch];
            }
        }
    }
    x
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape = |name: &str| -> Vec<usize> {
        m["tensors"][name]
            .as_array()
            .unwrap_or_else(|| panic!("no {name}"))
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let opt = |k: &str| a.iter().skip(3).find_map(|s| s.strip_prefix(k).map(str::to_string));
    let lora = opt("lora=");
    let res = if lora.is_some() || a.iter().skip(4).any(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let t0 = Instant::now();
    let mut dit = Dit::load_as(&e, &a[1], res).unwrap();
    e.weights.ready().unwrap();
    let modes = ["fp16", "int8qk", "int8"];
    if let Some(i) = a.iter().skip(4).find_map(|s| modes.iter().position(|m| m == s)) {
        dit = dit.with_attention(AttnMode::from_index(i as u32).unwrap());
    }
    if let Some(f) = &lora {
        let s: f32 = opt("strength=").map_or(1.0, |v| v.parse().unwrap());
        dit = dit.with_lora(&e, f, s).unwrap();
        println!("LoRA {f} at {s}");
    }
    let want_at = opt("want=").unwrap_or_else(|| format!("{dir}/call"));
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let (h, w) = (
        m["height"].as_u64().unwrap() as usize / 16,
        m["width"].as_u64().unwrap() as usize / 16,
    );
    // the text states: the recording's are interleaved (unit * 13 + layer), the engine's side by side
    let cs = shape("cond");
    let nt = cs[0];
    let cond = read(&format!("{dir}/cond.f32"));
    let mut side = vec![0f32; nt * TAPS * TXT_DIM];
    for t in 0..nt {
        for u in 0..TXT_DIM {
            for k in 0..TAPS {
                side[t * TAPS * TXT_DIM + k * TXT_DIM + u] = cond[t * TAPS * TXT_DIM + u * TAPS + k];
            }
        }
    }
    let ctx = Tensor::from_f32(&e.dev, [nt, TAPS * TXT_DIM], &side).unwrap();
    // the references: the recording's 4 x 4 patch tokens back to packed latents [128][2 gh][2 gw]
    let mut refs = vec![];
    if let Some(grids) = m["ref_grids"].as_array() {
        let all = read(&format!("{dir}/ref_latents.f32"));
        let mut at = 0;
        for g in grids {
            let (gh, gw) = (g[0].as_u64().unwrap() as usize, g[1].as_u64().unwrap() as usize);
            let (ph, pw) = (2 * gh, 2 * gw);
            let mut x = vec![0f32; CH * ph * pw];
            for r in 0..gh {
                for c in 0..gw {
                    let tok = &all[(at + r * gw + c) * 512..][..512];
                    for (k, v) in tok.iter().enumerate() {
                        let (pr, pc, ch) = (k / 128, (k / 32) % 4, k % 32);
                        let (dr, py, dc, px) = (pr / 2, pr % 2, pc / 2, pc % 2);
                        x[((ch * 4 + py * 2 + px) * ph + 2 * r + dr) * pw + 2 * c + dc] = *v;
                    }
                }
            }
            at += gh * gw;
            refs.push(Tensor::from_f32(&e.dev, [CH, ph, pw], &x).unwrap());
        }
    }
    let c = dit.condition(&e, &ctx, &refs).unwrap();
    let ts: Vec<f64> = m["t"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let limit = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(ts.len());
    for (i, &t) in ts.iter().enumerate().take(limit) {
        let x = packed(&read(&format!("{dir}/call{i}_x.f32")), h * w);
        let want: Vec<f32> = packed(&read(&format!("{want_at}{i}_out.f32")), h * w)
            .iter()
            .map(|v| -v)
            .collect();
        let xt = Tensor::from_f32(&e.dev, [CH, h, w], &x).unwrap();
        let sigma = (1.0 - t) as f32;
        let mut stages: Vec<(String, Vec<f32>)> = vec![];
        e.dev.synchronize().unwrap();
        let t0 = Instant::now();
        let v = dit
            .forward_traced(&e, &xt, sigma, &c, &mut |name, t| {
                if i == 0 {
                    stages.push((name.to_string(), t.to_f32()?));
                }
                Ok(())
            })
            .unwrap()
            .to_f32()
            .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("call {i} t {t:.5}: velocity rel L2 {:.2e} ({ms:.0} ms)", rel(&v, &want));
        for (name, got) in &stages {
            let file = format!("{dir}/call0_{}.f32", name.replace('.', "_"));
            if std::fs::metadata(&file).is_err() {
                continue;
            }
            println!("  {name}: rel L2 {:.2e}", rel(got, &read(&file)));
        }
    }
}
