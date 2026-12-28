//! Checks MiniMax-H3's video model and its two decoders against a recorded run (raw F32 files and manifest.json): the
//! refined text, single calls on the recorded inputs, a whole sampling from the recorded noise, the frames decoded from
//! the recorded latent, and the sound.
//! Usage: h3_video_check <recording dir> <video model> <video VAE> <audio VAE> [part ...]
//! (parts: calls, sample, video, audio; all of them without any)
use std::path::Path;
use std::time::Instant;

use pixelago_engine::models::minimax::audio_vae::AudioVae;
use pixelago_engine::models::minimax::sampler::Sampler;
use pixelago_engine::models::minimax::video::{SHIFT, VideoShape, noise, split};
use pixelago_engine::models::minimax::video_vae::VideoVae;
use pixelago_engine::sampling::schedule::{ModelSampling, schedule};
use pixelago_engine::sampling::solvers::{self, Pred};
use pixelago_engine::{Engine, Residency, Tensor};

fn read(dir: &Path, name: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).unwrap_or_else(|e| panic!("{name}: {e}"));
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        n += (*a as f64 - *b as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let on = |part: &str| a.len() < 6 || a[5..].iter().any(|p| p == part);
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let num = |k: &str| m[k].as_u64().unwrap() as usize;
    let frames = m["frames_shape"].as_array().unwrap();
    let frames = frames[frames.len() - 4].as_u64().unwrap() as usize;
    let shape = VideoShape::of(num("width"), num("height"), frames);
    println!("{shape:?}, {} values", shape.values());
    let e = Engine::new(0).unwrap();
    let peak = |what: &str| {
        println!("{what}: {} MB at the most", e.dev.peak_memory().unwrap() >> 20);
        e.dev.reset_peak_memory().unwrap();
    };
    let sync = || e.dev.synchronize().unwrap();
    let up = |v: &[f32], s: &[usize]| Tensor::from_f32(&e.dev, s.to_vec(), v).unwrap();
    if on("calls") || on("sample") {
        let mut sm = Sampler::load(&e, &a[2]).unwrap();
        if a[5..].iter().any(|x| x == "fp16") {
            sm = sm.with_attention(pixelago_engine::ops::AttnMode::Fp16);
        }
        e.weights.ready().unwrap();
        let text = read(dir, "cond");
        let txt = sm.refine(&e, &up(&text, &[text.len() / 5120, 5120])).unwrap();
        println!(
            "refined text: {:.3e}",
            error(&txt.to_f32().unwrap(), &read(dir, "refined"))
        );
        let run = sm.video_run(&e, &txt, shape).unwrap();
        let steps = num("steps");
        if on("calls") {
            for i in [0, steps / 2, steps - 1] {
                let s = read(dir, &format!("call{i}_t"))[0] / 1000.0;
                let base = s / (12.0 - 11.0 * s);
                let sa = 3.0 * base / (1.0 + 2.0 * base);
                let (mut x, xa) = (read(dir, &format!("call{i}_xv")), read(dir, &format!("call{i}_xa")));
                x.extend(xa.iter().map(|v| v * s / sa));
                let got = run.velocity(&e, &up(&x, &[x.len()]), s).unwrap().to_f32().unwrap();
                // (what a change of a thousandth in the input does: the int8 activations' own noise)
                let mut k = 0u32;
                let near: Vec<f32> = (x.iter())
                    .map(|v| {
                        k = k.wrapping_mul(1664525).wrapping_add(1013904223);
                        v * (1.0 + 1e-3 * (k as f32 / 2f32.powi(31) - 1.0))
                    })
                    .collect();
                let near = run.velocity(&e, &up(&near, &[x.len()]), s).unwrap().to_f32().unwrap();
                println!("  its own noise: {:.3e}", error(&near, &got));
                let (gv, ga) = got.split_at(shape.video_values());
                let ga: Vec<f32> = (ga.iter().zip(&xa))
                    .map(|(v, x)| (v + 3.0 * x) / (1.0 + 3.0 * sa))
                    .collect();
                println!(
                    "call {i} (sigma {s:.4}): video {:.3e}, sound {:.3e}",
                    error(gv, &read(dir, &format!("call{i}_outv"))),
                    error(&ga, &read(dir, &format!("call{i}_outa")))
                );
            }
        }
        if on("sample") {
            let x = noise(&e, &shape, num("seed") as u64).unwrap();
            if dir.join("noise_v.f32").exists() {
                let mut want = read(dir, "noise_v");
                want.extend(read(dir, "noise_a"));
                println!("noise the same: {}", x.to_f32().unwrap() == want);
            }
            let ms = ModelSampling::DiscreteFlow {
                shift: SHIFT,
                multiplier: 1000.0,
            };
            let sig = schedule("simple", &ms, steps, 0).unwrap();
            let want: Vec<f32> = m["sigmas"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            println!("sigmas: {:.3e}", error(&sig, &want));
            let kind = solvers::SAMPLERS.iter().find(|s| s.0 == m["sampler"]).unwrap().1;
            sync();
            let t = Instant::now();
            solvers::sample(
                &e,
                kind,
                &ms,
                &x,
                &sig,
                None,
                &mut |x, s| {
                    Ok(Pred {
                        vc: run.velocity(&e, x, s)?,
                        vu: None,
                        cfg: 1.0,
                    })
                },
                &mut |_| unreachable!(),
                &mut |_, _, _| Ok(()),
            )
            .unwrap();
            sync();
            println!("sampled in {:.2} s", t.elapsed().as_secs_f64());
            peak("sampling");
            let (v, s) = split(&e, &x, &shape).unwrap();
            println!(
                "final latents: video {:.3e}, sound {:.3e}",
                error(&v.to_f32().unwrap(), &read(dir, "final_v")),
                error(&s.to_f32().unwrap(), &read(dir, "final_a"))
            );
        }
    }
    if on("video") {
        let vae = VideoVae::load(&e, &a[3], Residency::Load).unwrap();
        e.weights.ready().unwrap();
        let lat = up(&read(dir, "final_v"), &[24, shape.frames, shape.h, shape.w]);
        let want = dir.join("frames.f32").exists().then(|| read(dir, "frames"));
        let (mut sq, mut worst) = (0f64, 0f64);
        for pass in 0..2 {
            sync();
            let t = Instant::now();
            let mut k = 0;
            (sq, worst) = (0.0, 0.0);
            vae.decode(&e, &lat, &mut |rgb| {
                if let (Some(want), 1) = (&want, pass) {
                    let n = rgb.len();
                    let s: f64 = (rgb.iter().zip(&want[k * n..(k + 1) * n]))
                        .map(|(a, b)| (*a as f64 / 255.0 - *b as f64).powi(2))
                        .sum();
                    sq += s;
                    worst = worst.max(s / n as f64);
                }
                k += 1;
                Ok(())
            })
            .unwrap();
            println!("decoded {k} frames in {:.2} s", t.elapsed().as_secs_f64());
            peak("the video VAE");
        }
        if let Some(w) = &want {
            println!(
                "frames: {:.1} dB (the worst {:.1})",
                -10.0 * (sq / w.len() as f64).log10(),
                -10.0 * worst.log10()
            );
        }
    }
    if on("audio") {
        let vae = AudioVae::load(&a[4]).unwrap();
        let lat = up(&read(dir, "final_a"), &[32, 2, shape.audio]);
        for _ in 0..2 {
            sync();
            let t = Instant::now();
            let s = vae.decode(&e, &lat).unwrap().concat();
            println!(
                "decoded {} samples an ear in {:.2} s",
                s.len() / 2,
                t.elapsed().as_secs_f64()
            );
            if dir.join("sound.f32").exists() {
                println!("sound: {:.3e}", error(&s, &read(dir, "sound")));
            }
        }
    }
}
