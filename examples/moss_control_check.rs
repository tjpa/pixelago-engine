//! MOSS-Image colour/depth control against the recorded values: the control
//! latents from the maps, the first DiT call with the control LoRA merged, and a whole Euler run on the recorded
//! prompts and noise; writes the engine's PNG.
//! Usage: moss_control_check <models dir> <ref dir> <color.png> <depth.png> <out.png>
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::moss::dit::Dit;
use pixelago_engine::models::moss::sampler::{self, Control, Guidance, Slg};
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
    let shape = |n: &str| -> Vec<usize> {
        m["tensors"][n]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, format!("{models}/vae/flux2-vae_small.safetensors"), false).unwrap();
    let (cr, cw, ch) = pixelago_engine::png::read_rgb(&std::fs::read(&a[3]).unwrap()).unwrap();
    let (dr, dw, dh) = pixelago_engine::png::read_rgb(&std::fs::read(&a[4]).unwrap()).unwrap();
    let ctl = sampler::control_latents(
        &e,
        &vae,
        Some((&cr, cw as usize, ch as usize)),
        Some((&dr, dw as usize, dh as usize)),
        1.0,
    )
    .unwrap();
    println!(
        "control latents {:?}: rel L2 {:.2e} against the recording's",
        ctl.shape,
        rel(&ctl.to_f32().unwrap(), &read(&format!("{dir}/ctl_latents.f32")))
    );
    let base = Dit::load_as(
        &e,
        format!("{models}/diffusion_models/moss_image_base_int8_convrot.safetensors"),
        Residency::Load,
    )
    .unwrap();
    let dit = base
        .with_lora(
            &e,
            format!("{models}/loras/moss_image_color_depth_control.safetensors"),
            1.0,
        )
        .unwrap();
    println!("control adapter: {} extra channels", dit.control_channels());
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
    let ns = shape("noise");
    let noise = read(&format!("{dir}/noise.f32"));
    // the first call: sigma 1, the positive prompt
    let x0 = Tensor::from_f32(&e.dev, [ns[1], ns[2], ns[3]], &noise).unwrap();
    let v = dit
        .forward(&e, &x0, 1.0, &cond, None, Some(&ctl), None)
        .unwrap()
        .to_f32()
        .unwrap();
    let den: Vec<f32> = noise.iter().zip(&v).map(|(x, v)| x - v).collect();
    let (want, plain) = (
        read(&format!("{dir}/ctl_call0_out.f32")),
        read(&format!("{dir}/call0_out.f32")),
    );
    println!(
        "first call: rel L2 {:.2e} against the recorded controlled call (control moves it by {:.2e})",
        rel(&den, &want),
        rel(&want, &plain)
    );
    let slg = &m["slg"];
    let g = Guidance {
        inpaint: None,
        cond: &cond,
        uncond: Some(&uncond),
        cfg: m["cfg"].as_f64().unwrap() as f32,
        slg: Some(Slg {
            layer: slg["layer"].as_u64().unwrap() as usize,
            start: slg["start"].as_f64().unwrap(),
            end: slg["end"].as_f64().unwrap(),
        }),
        control: Some(Control {
            latents: &ctl,
            start: 0.0,
            end: 1.0,
        }),
        refs: None,
        uncond_refs: None,
        preview: false,
    };
    let t0 = Instant::now();
    let sigmas = pixelago_engine::sampling::schedule::schedule(
        "simple",
        &sampler::SAMPLING,
        m["steps"].as_u64().unwrap() as usize,
        0,
    )
    .unwrap();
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
        t0.elapsed().as_secs_f64(),
        rel(&x0.to_f32().unwrap(), &read(&format!("{dir}/ctl_final.f32")))
    );
    let (rgb, w, h) = vae.decode(&e, &x0).unwrap();
    pixelago_engine::png::write_rgb(std::path::Path::new(&a[5]), &rgb, w, h).unwrap();
}
