//! LTX-2.5's diffusion model against the recorded values: the prompt after the connectors, the rows after some blocks,
//! and both velocities of the calls recorded, each from the recorded inputs.
//! Usage: ltx_dit_check <diffusion model file> <ref dir> [park] [fp16|int8qk|int8 (the default)] [head parts]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::dit::{Anew, Dit, Prompt, Video};
use pixelago_engine::models::ltx::te::Features;
use pixelago_engine::ops::AttnMode;
use pixelago_engine::tensor::Tensor;
use pixelago_engine::weights::Residency;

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
    let has = |w: &str| a[3..].iter().any(|v| v == w);
    let e = Engine::new(0).unwrap();
    let dir = &a[2];
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let num = |k: &str| m[k].as_u64().unwrap() as usize;
    let list = |k: &str| -> Option<Vec<f64>> { Some(m[k].as_array()?.iter().map(|v| v.as_f64().unwrap()).collect()) };
    // (a recording made for its times has no tensors: another one's prompt)
    let prompt = if std::path::Path::new(&format!("{dir}/ctx_v.f32")).exists() {
        dir.clone()
    } else {
        format!("{dir}/../dit-small")
    };
    let get = |n: &str| {
        let d = if n.starts_with("text") || n.starts_with("ctx") {
            &prompt
        } else {
            dir
        };
        read(&format!("{d}/{n}.f32"))
    };
    let t0 = Instant::now();
    let mut dit = Dit::load(&e, &a[1], if has("park") { Residency::Park } else { Residency::Load }).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    if has("int8qk") {
        dit.attention = AttnMode::Int8Qk;
    } else if has("fp16") {
        dit.attention = AttnMode::Fp16;
    }
    let tensor = |v: &[f32], d: usize| Tensor::from_f32(&e.dev, [v.len() / d, d], v).unwrap();
    let f = Features {
        video: tensor(&get("text_v"), 4096),
        audio: tensor(&get("text_a"), 2048),
    };
    for _ in 0..2 {
        let t0 = Instant::now();
        dit.prompt(&e, &f).unwrap();
        e.dev.synchronize().unwrap();
        println!("connectors in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    let p = dit.prompt(&e, &f).unwrap();
    let (cv, ca) = (get("ctx_v"), get("ctx_a"));
    println!("prompt, video: rel L2 {:.2e}", rel(&p.video.to_f32().unwrap(), &cv));
    println!("prompt, sound: rel L2 {:.2e}", rel(&p.sound.to_f32().unwrap(), &ca));
    // (the calls from the recorded prompt, so that their difference is their own)
    let p = Prompt {
        video: tensor(&cv, 4096),
        sound: tensor(&ca, 2048),
    };
    let mut v = Video::of(
        num("width"),
        num("height"),
        num("frames"),
        m["fps"].as_f64().unwrap() as f32,
    );
    v.guides = list("guides").unwrap_or_default().iter().map(|g| *g as usize).collect();
    // (how much of each latent frame is made anew: the video's, the sound's)
    let part = |k: &str| list(k).map(|m| m.iter().map(|v| *v as f32).collect::<Vec<f32>>());
    let (frames, sound) = (part("frame_mask"), part("sound_mask"));
    let mask = (frames.is_some() || sound.is_some()).then(|| Anew {
        video: frames.unwrap_or_else(|| vec![1.0; v.frames + v.guides.len()]),
        sound: sound.unwrap_or_else(|| vec![1.0; v.sound]),
    });
    let run = match a[3..].iter().find_map(|v| v.parse::<usize>().ok()) {
        Some(parts) => dit.run_in(&e, &p, &v, (1000, parts)),
        None => dit.run(&e, &p, &v),
    }
    .unwrap();
    let blocks: Vec<usize> = list("blocks").map_or(vec![0, 1, 23, 47], |b| b.iter().map(|b| *b as usize).collect());
    // (a recording without tensors: the time alone, from noise)
    if !std::path::Path::new(&format!("{dir}/call0_xv.f32")).exists() {
        let x = pixelago_engine::torch_rng::randn(1, v.values());
        let x = Tensor::from_f32(&e.dev, [x.len()], &x).unwrap();
        for _ in 0..6 {
            let t0 = Instant::now();
            run.velocity(&e, &x, 0.9, None).unwrap();
            print!("(queued {:.1}) ", t0.elapsed().as_secs_f64() * 1e3);
            e.dev.synchronize().unwrap();
            print!("{:.1} ms  ", t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("{} rows, {:?}", v.video_values() / 128, dit.attention);
        return;
    }
    let mut calls: Vec<(usize, f32)> = m["calls"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(i, s)| (i.parse().unwrap(), s.as_f64().unwrap() as f32))
        .collect();
    calls.sort_by_key(|c| c.0);
    for (i, sigma) in calls {
        let mut x = get(&format!("call{i}_xv"));
        x.extend(get(&format!("call{i}_xa")));
        let x = Tensor::from_f32(&e.dev, [x.len()], &x).unwrap();
        for _ in 0..3 {
            e.dev.synchronize().unwrap();
            let t0 = Instant::now();
            run.velocity(&e, &x, sigma, mask.as_ref()).unwrap();
            print!("(queued {:.1}) ", t0.elapsed().as_secs_f64() * 1e3);
            e.dev.synchronize().unwrap();
            print!("{:.1} ms  ", t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("a call at sigma {sigma}");
        let mut got = vec![];
        let at: &[usize] = if i == 0 { &blocks } else { &[] };
        let o = run
            .velocity_traced(&e, &x, sigma, mask.as_ref(), Some((at, &mut got)))
            .unwrap()
            .to_f32()
            .unwrap();
        for (b, xv, xa) in &got {
            println!(
                "  after block {b:2}: video {:.2e}, sound {:.2e}",
                rel(&xv.to_f32().unwrap(), &get(&format!("call0_block{b}_v"))),
                rel(&xa.to_f32().unwrap(), &get(&format!("call0_block{b}_a")))
            );
        }
        let (ov, oa) = o.split_at(v.video_values());
        let (want, cell) = (get(&format!("call{i}_outv")), v.h * v.w);
        let frames = ov.len() / 128 / cell;
        // (latents are [128, frames, h, w])
        let frame = |x: &[f32], f: usize| -> Vec<f32> {
            (0..128)
                .flat_map(|c| x[(c * frames + f) * cell..][..cell].to_vec())
                .collect()
        };
        let each: Vec<String> = (0..frames)
            .map(|f| format!("{:.2e}", rel(&frame(ov, f), &frame(&want, f))))
            .collect();
        println!("  a latent frame's velocity: {}", each.join(" "));
        for (b, xv, _) in &got {
            let (g, w) = (xv.to_f32().unwrap(), get(&format!("call0_block{b}_v")));
            let n = g.len() / frames;
            let each: Vec<String> = (0..frames)
                .map(|f| format!("{:.2e}", rel(&g[f * n..][..n], &w[f * n..][..n])))
                .collect();
            println!("  after block {b:2}, a frame: {}", each.join(" "));
        }
        println!(
            "  velocity: video {:.2e}, sound {:.2e}",
            rel(ov, &get(&format!("call{i}_outv"))),
            rel(oa, &get(&format!("call{i}_outa")))
        );
    }
}
