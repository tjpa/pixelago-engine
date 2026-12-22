//! Ideogram 4.6 end to end against a recording: the engine's diffusion model and
//! sampler (Euler, the `ideogram` schedule) from the recorded starting noise and text states (and references), each
//! step's latent and the final one compared with the recorded ones, the picture decoded by the engine's VAE and
//! compared with the recorded picture (PSNR), and written beside it as `engine-<tag>.png`.
//! Tag `recorded`: no sampling, the recorded final latent decoded.
//! Usage: ideogram_sample_check <dit file> <vae file> <recording dir> <tag> [park] [fp16 | int8qk | int8]   (the
//! attention; default the model's own)
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::ideogram::dit::{CH, Dit, TAPS, TXT_DIM, from_model};
use pixelago_engine::models::ideogram::sampler::{self, Guidance};
use pixelago_engine::ops::AttnMode;
use pixelago_engine::sampling::solvers::Sampler;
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
    let (dir, tag) = (&a[3], &a[4]);
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let (w, h) = (
        m["width"].as_u64().unwrap() as usize,
        m["height"].as_u64().unwrap() as usize,
    );
    let (lh, lw) = (h / 16, w / 16);
    let steps = m["steps"].as_u64().unwrap() as usize;
    let res = if a[5..].iter().any(|s| s == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let mut dit = Dit::load_as(&e, &a[1], res).unwrap();
    e.weights.ready().unwrap();
    let modes = ["fp16", "int8qk", "int8"];
    if let Some(i) = a[5..].iter().find_map(|s| modes.iter().position(|m| m == s)) {
        dit = dit.with_attention(AttnMode::from_index(i as u32).unwrap());
    }
    // the recorded text states, interleaved (unit * 13 + tap), side by side as the engine's encoder gives them
    let nt = m["tensors"]["cond"][0].as_u64().unwrap() as usize;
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
                    for (k, v) in all[(at + r * gw + c) * 512..][..512].iter().enumerate() {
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
    let sig = sampler::sigmas(steps, w * h);
    let start = if tag == "recorded" { "final" } else { "noise" };
    let x = Tensor::from_f32(
        &e.dev,
        [CH, lh, lw],
        &packed(&read(&format!("{dir}/{start}.f32")), lh * lw),
    )
    .unwrap();
    let g = Guidance {
        cond: &c,
        uncond: None,
        cfg: 1.0,
        preview: false,
        inpaint: None,
    };
    e.dev.synchronize().unwrap();
    let t0 = Instant::now();
    if tag != "recorded" {
        sampler::sample(
            &e,
            &dit,
            Sampler::Euler,
            &g,
            &x,
            &sig,
            |_| unreachable!(),
            |k, n, xs, _| {
                let s = packed(&read(&format!("{dir}/step{k}.f32")), lh * lw);
                println!(
                    "  step {k}/{n}: latent vs recorded rel L2 {:.2e}",
                    rel(&xs.to_f32()?, &s)
                );
                Ok(())
            },
        )
        .unwrap();
    }
    println!("sampling: {:.2} s", t0.elapsed().as_secs_f64());
    let fin = x.to_f32().unwrap();
    println!(
        "final latent vs recorded: rel L2 {:.2e}",
        rel(&fin, &packed(&read(&format!("{dir}/final.f32")), lh * lw))
    );
    let lat = from_model(&e, &x).unwrap();
    drop(dit);
    let vae = Vae::load(&e, &a[2], false).unwrap();
    let (rgb, iw, ih) = vae.decode(&e, &lat).unwrap();
    let out = format!("{dir}/engine-{tag}.png");
    pixelago_engine::png::write_rgb(std::path::Path::new(&out), &rgb, iw, ih).unwrap();
    // the recorded picture ([H, W, 3], 0..1) as 8-bit, against ours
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
        "picture vs recorded: PSNR {:.2} dB (wrote {out})",
        10.0 * (255.0f64 * 255.0 / mse).log10()
    );
}
