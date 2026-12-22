//! MOSS-Image editing (Moss-Image-Edit format) against the recorded values: the
//! reference image's latent, the first DiT call with the edit LoRA merged and the reference image's keys and values,
//! and a whole Euler run on the recorded noise; writes the engine's PNG.
//! Usage: moss_edit_check <models dir> <ref dir> <reference.png> <out.png> [prefix]
//! The prefix (default "edit_") picks a recorded run; its JSON gives the model and sampling settings.
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::moss::dit::Dit;
use pixelago_engine::models::moss::sampler::{self, Guidance, Slg};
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
    let (models, dir) = (&a[1], &a[2]);
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let pre = a.get(5).cloned().unwrap_or_else(|| "edit_".into());
    let ed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/{}.json", pre.trim_end_matches('_'))).unwrap())
            .unwrap();
    let st = &ed["settings"];
    let dit_file = st["dit"]
        .as_str()
        .unwrap_or("moss_image_base_int8_convrot.safetensors")
        .to_string();
    let steps = st["steps"].as_u64().unwrap_or(m["steps"].as_u64().unwrap()) as usize;
    let cfg = st["cfg"].as_f64().unwrap_or(m["cfg"].as_f64().unwrap()) as f32;
    let sched = if st["scheduler"].as_str() == Some("normal") {
        "normal"
    } else {
        "simple"
    };
    let sigmas = pixelago_engine::sampling::schedule::schedule(sched, &sampler::SAMPLING, steps, 0).unwrap();
    let slg_end = st["slg_end"].as_f64().unwrap_or(0.5);
    if let Some(want) = ed["sigmas"].as_array() {
        let got = &sigmas;
        let d = got
            .iter()
            .zip(want)
            .map(|(g, w)| (*g as f64 - w.as_f64().unwrap()).abs())
            .fold(0.0, f64::max);
        println!(
            "{dit_file}, {steps} steps, cfg {cfg}, {sched}: sigmas within {d:.1e} of the recorded ones ({} values)",
            got.len()
        );
    }
    let dims = |n: &str| -> Vec<usize> {
        ed[n]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, format!("{models}/vae/flux2-vae_small.safetensors"), false).unwrap();
    let (rgb, w, h) = pixelago_engine::png::read_rgb(&std::fs::read(&a[3]).unwrap()).unwrap();
    let rl = vae.encode(&e, &rgb, w as usize, h as usize).unwrap();
    println!(
        "reference latent {:?}: rel L2 {:.2e} against the recorded one",
        rl.shape,
        rel(&rl.to_f32().unwrap(), &read(&format!("{dir}/{pre}ref_lat.f32")))
    );
    let base = Dit::load_as(&e, format!("{models}/diffusion_models/{dit_file}"), Residency::Load).unwrap();
    let dit = base
        .with_lora(
            &e,
            format!("{models}/loras/moss_image_edit_lora_rank_64_bf16.safetensors"),
            1.0,
        )
        .unwrap();
    let _ = dit.reference_kv(&e, std::slice::from_ref(&rl)).unwrap();
    e.dev.synchronize().unwrap();
    let t0 = Instant::now();
    let refs = dit.reference_kv(&e, std::slice::from_ref(&rl)).unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "reference keys and values: {:.0} ms, {} MB",
        t0.elapsed().as_secs_f64() * 1e3,
        refs.mb()
    );
    let ctx = |n: &str| {
        let s = dims(n);
        Tensor::from_f32(&e.dev, [s[0], s[1]], &read(&format!("{dir}/{pre}{n}.f32"))).unwrap()
    };
    let (cond, uncond) = (ctx("cond"), ctx("uncond"));
    let ns: Vec<usize> = m["tensors"]["noise"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let noise = read(&format!("{dir}/noise.f32"));
    let x0 = Tensor::from_f32(&e.dev, [ns[1], ns[2], ns[3]], &noise).unwrap();
    let t1 = Instant::now();
    let v = dit
        .forward(&e, &x0, 1.0, &cond, None, None, Some(&refs))
        .unwrap()
        .to_f32()
        .unwrap();
    let call_ms = t1.elapsed().as_secs_f64() * 1e3;
    let vn = dit
        .forward(&e, &x0, 1.0, &cond, None, None, None)
        .unwrap()
        .to_f32()
        .unwrap();
    let den: Vec<f32> = noise.iter().zip(&v).map(|(x, v)| x - v).collect();
    let den_n: Vec<f32> = noise.iter().zip(&vn).map(|(x, v)| x - v).collect();
    let want = read(&format!("{dir}/{pre}call0_out.f32"));
    println!(
        "first call ({call_ms:.0} ms): rel L2 {:.2e} against the recorded one (without the reference image the engine's would be {:.2e} away)",
        rel(&den, &want),
        rel(&den_n, &want)
    );
    let slg = &m["slg"];
    let g = Guidance {
        inpaint: None,
        cond: &cond,
        uncond: Some(&uncond),
        cfg,
        slg: Some(Slg {
            layer: slg["layer"].as_u64().unwrap() as usize,
            start: slg["start"].as_f64().unwrap(),
            end: slg_end,
        }),
        control: None,
        refs: Some(&refs),
        uncond_refs: Some(&refs),
        preview: false,
    };
    let t2 = Instant::now();
    sampler::sample(
        &e,
        &dit,
        &x0,
        pixelago_engine::sampling::solvers::Sampler::Euler,
        &sigmas,
        &g,
        |_| unreachable!(),
        |_, _, _, _| Ok(()),
    )
    .unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "sampling {:.2} s; final latent rel L2 {:.2e}",
        t2.elapsed().as_secs_f64(),
        rel(&x0.to_f32().unwrap(), &read(&format!("{dir}/{pre}final.f32")))
    );
    let (out, w2, h2) = vae.decode(&e, &x0).unwrap();
    pixelago_engine::png::write_rgb(std::path::Path::new(&a[4]), &out, w2, h2).unwrap();
}
