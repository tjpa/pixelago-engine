//! Qwen-Image 2.1's editing against the recorded values: the picture's resize,
//! the VAE's encoding of it (the reference latent), the vision tower and the conditioning with the picture's slot, then
//! each DiT call from the recorded inputs with the reference latent in the prefix, and the whole loop.
//! Usage: qi21_edit_check <models dir> <ref dir> <source picture> <tokenizer.json> [calls]
use std::time::Instant;

use pixelago_engine::models::qi21::dit::{CH, Dit};
use pixelago_engine::models::wan::vae::Vae;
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
    assert_eq!(got.len(), want.len(), "sizes differ");
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (models, dir, src) = (&a[1], &a[2], &a[3]);
    let calls: usize = a.get(5).map_or(2, |s| s.parse().unwrap());
    let e = Engine::new(0).unwrap();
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
    // the resize (the node's lanczos to about 1 MP, sides multiples of 32)
    let ps = shape("pic0");
    let (ph, pw) = (ps[0], ps[1]);
    let (rgb, w, h) = pixelago_engine::png::read_rgb(&std::fs::read(src).unwrap()).unwrap();
    let (rw, rh) = pixelago_engine::models::qi21::edit_size(w as usize, h as usize, 1024);
    assert_eq!((rw, rh), (pw, ph), "the resized size");
    let small = pixelago_engine::resize::lanczos_rgb(&rgb, w as usize, h as usize, rw, rh);
    let want_pic = read(&format!("{dir}/pic0.f32"));
    let got_pic: Vec<f32> = small.iter().map(|v| *v as f32 / 255.0).collect();
    let maxd = got_pic
        .iter()
        .zip(&want_pic)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    println!(
        "resize {w} x {h} -> {rw} x {rh}: rel L2 {:.2e}, largest difference {maxd:.4}",
        rel(&got_pic, &want_pic)
    );
    // the VAE's encoding (RGBA, opaque) against the recorded reference latent
    let vae = Vae::load(&e, format!("{models}/vae/qwen_image_2.1_vae_bf16.safetensors"), false).unwrap();
    let t0 = Instant::now();
    let lat = pixelago_engine::models::qi21::encode_picture(&e, &vae, &small, None, rw, rh).unwrap();
    e.dev.synchronize().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let raw = vae
        .encode_f32(
            &e,
            &pixelago_engine::models::qi21::picture_tensor(&e, &small, None, rw, rh).unwrap(),
        )
        .unwrap();
    println!(
        "VAE encode: raw latent rel L2 {:.2e}, the model's {:.2e} ({ms:.0} ms)",
        rel(&raw.to_f32().unwrap(), &read(&format!("{dir}/ref0.f32"))),
        rel(&lat.to_f32().unwrap(), &read(&format!("{dir}/call0_ref0.f32")))
    );
    if std::path::Path::new(&format!("{dir}/ref0_f32.f32")).exists() {
        println!(
            "  against the recorded F32 encode: {:.2e}",
            rel(&raw.to_f32().unwrap(), &read(&format!("{dir}/ref0_f32.f32")))
        );
    }
    // the vision tower on the resized picture, and the conditioning with its slot
    let tok = &a[4];
    let te = pixelago_engine::models::qwen3::te::TextEncoder::load_qi21(
        &e,
        format!("{models}/text_encoders/qwen3vl_8b_int8_convrot.safetensors"),
        tok,
        Residency::Load,
    )
    .unwrap();
    e.weights.ready().unwrap();
    let t0 = Instant::now();
    let tower = te.vision(&e).unwrap();
    let seen = tower.see(&e, &got_pic, rw, rh, &mut |_, _| Ok(())).unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "vision tower: {} tokens in {:.0} ms",
        seen.tokens.shape.0[0],
        t0.elapsed().as_secs_f64() * 1e3
    );
    for (k, name) in ["vis1_merger"].iter().enumerate() {
        let f = format!("{dir}/{name}.f32");
        if std::path::Path::new(&f).exists() {
            println!(
                "  {name:28} rel L2 {:.2e}",
                rel(&seen.tokens.to_f32().unwrap(), &read(&f))
            );
        }
        let _ = k;
    }
    for (k, ds) in seen.deepstack.iter().enumerate() {
        let f = format!("{dir}/vis0_deepstack_merger_list.{k}.f32");
        if std::path::Path::new(&f).exists() {
            println!(
                "  deepstack {k:18} rel L2 {:.2e}",
                rel(&ds.to_f32().unwrap(), &read(&f))
            );
        }
    }
    let prompt = m["prompt"].as_str().unwrap();
    let ids = te.tokens_qi21_pictures(prompt, 1).unwrap();
    println!("{} token ids", ids.len());
    let t0 = Instant::now();
    let (cond, slots) = te
        .encode_qi21_pictures(&e, prompt, std::slice::from_ref(&seen), false, None)
        .unwrap();
    e.dev.synchronize().unwrap();
    let want_slots: Vec<usize> = m["image_slots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    println!(
        "conditioning {:?} (recorded {:?}), slots {slots:?} (recorded {want_slots:?}): rel L2 {:.2e} ({:.0} ms)",
        cond.shape.0,
        shape("cond"),
        rel(&cond.to_f32().unwrap(), &read(&format!("{dir}/cond.f32"))),
        t0.elapsed().as_secs_f64() * 1e3
    );
    drop(te);
    // the diffusion model on the recorded inputs: the conditioning and reference latent as it took them
    let dit = Dit::load_as(&e, format!("{models}/{}", m["dit"].as_str().unwrap()), Residency::Load).unwrap();
    e.weights.ready().unwrap();
    let cs = shape("call0_ctx");
    let ctx = Tensor::from_f32(&e.dev, [cs[1], cs[2]], &read(&format!("{dir}/call0_ctx.f32"))).unwrap();
    let rs = shape("call0_ref0");
    let r0 = Tensor::from_f32(&e.dev, [CH, rs[2], rs[3]], &read(&format!("{dir}/call0_ref0.f32"))).unwrap();
    let ls = shape("call0_x");
    let (h, w) = (ls[2], ls[3]);
    let t0 = Instant::now();
    let prefix = dit
        .prefix_with(&e, &ctx, &[r0], &want_slots, (h, w), &mut |_, _| Ok(()))
        .unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "prefix ({} text rows, a reference of {} x {}) in {:.0} ms",
        cs[1],
        rs[2],
        rs[3],
        t0.elapsed().as_secs_f64() * 1e3
    );
    let n_calls = m["calls"].as_array().unwrap().len();
    for i in 0..calls.min(n_calls) {
        let xv = read(&format!("{dir}/call{i}_x.f32"));
        let x = Tensor::from_f32(&e.dev, [CH, h, w], &xv).unwrap();
        let sigma = read(&format!("{dir}/call{i}_t.f32"))[0];
        let t0 = Instant::now();
        let out = dit.forward(&e, &x, sigma, &prefix).unwrap().to_f32().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let den: Vec<f32> = xv.iter().zip(&out).map(|(x, o)| x - sigma * o).collect();
        println!(
            "call {i} (sigma {sigma:.4}): denoised rel L2 {:.2e} ({ms:.0} ms)",
            rel(&den, &read(&format!("{dir}/call{i}_out.f32")))
        );
    }
    // the whole loop from the recorded noise, euler at the recording's sigmas
    let sigmas: Vec<f32> = m["sigmas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let mut x = Tensor::from_f32(&e.dev, [CH, h, w], &read(&format!("{dir}/noise.f32"))).unwrap();
    for pair in sigmas.windows(2) {
        let xv = x.to_f32().unwrap();
        let v = dit.forward(&e, &x, pair[0], &prefix).unwrap().to_f32().unwrap();
        let next: Vec<f32> = xv.iter().zip(&v).map(|(x, v)| x + (pair[1] - pair[0]) * v).collect();
        x = Tensor::from_f32(&e.dev, [CH, h, w], &next).unwrap();
    }
    // (the recording has the final latent in the VAE's space: times the deviation plus the mean)
    let hw = h * w;
    let fin: Vec<f32> = x
        .to_f32()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v * pixelago_engine::models::qi21::LATENT_STD[i / hw] + pixelago_engine::models::qi21::LATENT_MEAN[i / hw]
        })
        .collect();
    println!(
        "{} steps: final latent rel L2 {:.2e}",
        sigmas.len() - 1,
        rel(&fin, &read(&format!("{dir}/final.f32")))
    );
    let (rgb, _, ow, oh) = vae.decode_rgba(&e, &x).unwrap();
    pixelago_engine::png::write_rgb(std::path::Path::new(&format!("{dir}/ours.png")), &rgb, ow, oh).unwrap();
}
