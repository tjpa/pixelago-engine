//! SeedVR2's whole chain against a recording, as the nodes run it: the recorded
//! scaled picture (as 8-bit RGB) padded to multiples of 16, encoded in tiles, the condition made, the noise drawn for
//! the seed, one step sampled, decoded in tiles, cut back and colour corrected (lab). Each stage against the
//! recording's: relative L2 for the latents, PSNR (8-bit) for the pictures; and the times.
//! Usage: seedvr2_pipeline_check <dit file> <vae file> <recording dir>
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::seedvr2::{Cond, color, dit::Dit, sampler};
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor};

fn read(dir: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape: Vec<usize> = serde_json::from_value(m["tensors"][name].clone()).unwrap();
    let v = std::fs::read(format!("{dir}/{name}.f32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    (v, shape)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn psnr(got: &[f32], want: &[f32]) -> f64 {
    let se: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| ((*g - *w) as f64 * 255.0).powi(2))
        .sum();
    10.0 * (255f64.powi(2) / (se / got.len() as f64)).log10()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[3];
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let (seed, tile, overlap) = (
        m["seed"].as_u64().unwrap() as u32,
        m["tile"].as_u64().unwrap() as usize,
        m["overlap"].as_u64().unwrap() as usize,
    );
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, &a[2], true).unwrap();
    let dit = Dit::load_as(&e, &a[1], Residency::Park).unwrap();
    e.weights.ready().unwrap();

    let (resized, rs) = read(dir, "resized");
    let (rh, rw) = (rs[0], rs[1]);
    let rgb: Vec<u8> = resized
        .iter()
        .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    let (pw, ph) = (rw.next_multiple_of(16), rh.next_multiple_of(16));
    let mut padded = vec![0u8; pw * ph * 3];
    for y in 0..rh {
        padded[y * pw * 3..(y * pw + rw) * 3].copy_from_slice(&rgb[y * rw * 3..(y + 1) * rw * 3]);
    }

    let t = Instant::now();
    let lat = vae.encode_tiled(&e, &padded, pw, ph, tile, &mut |_, _| {}).unwrap();
    let lv = lat.to_f32().unwrap();
    println!(
        "encode (tiled {tile}/{overlap}): rel L2 {:.2e}, {:.0} ms",
        rel_l2(&lv, &read(dir, "latent").0),
        t.elapsed().as_secs_f64() * 1e3
    );

    let whole = vae.encode(&e, &padded, pw, ph).unwrap().to_f32().unwrap();
    let (rw_, _) = read(dir, "latent_whole");
    println!(
        "  (8-bit, whole: {:.2e} from the recording's whole, {:.2e} from its tiled; its tiled from its whole {:.2e})",
        rel_l2(&whole, &rw_),
        rel_l2(&whole, &read(dir, "latent").0),
        rel_l2(&read(dir, "latent").0, &rw_)
    );
    let [c, h, w] = lat.shape.dims3("latent").unwrap();
    let mut cv = lv.clone();
    cv.extend(std::iter::repeat_n(1f32, h * w));
    let cond = Cond {
        cond: Tensor::from_f32(&e.dev, [c + 1, h, w], &cv).unwrap(),
        text: dit.text(false),
    };
    let x = sampler::noise(&e, h, w, seed).unwrap();
    println!(
        "noise: rel L2 {:.2e}",
        rel_l2(&x.to_f32().unwrap(), &read(dir, "noise").0)
    );
    let t = Instant::now();
    let g = sampler::Guidance {
        cond: &cond,
        uncond: None,
        cfg: 1.0,
        inpaint: None,
    };
    sampler::sample(
        &e,
        &dit,
        pixelago_engine::sampling::solvers::Sampler::Euler,
        &g,
        &x,
        &[1.0, 0.0],
        |_| unreachable!(),
        |_, _, _, _| Ok(()),
    )
    .unwrap();
    let sv = x.to_f32().unwrap();
    println!(
        "sampled: rel L2 {:.2e}, {:.0} ms",
        rel_l2(&sv, &read(dir, "sampled").0),
        t.elapsed().as_secs_f64() * 1e3
    );

    let t = Instant::now();
    let (img, dw, dh) = vae.decode_tiled(&e, &x, tile / 8, &mut |_, _| {}).unwrap();
    let dec: Vec<f32> = img.iter().map(|&b| b as f32 / 255.0).collect();
    println!(
        "decode (tiled): {:.1} dB, {:.0} ms",
        psnr(&dec, &read(dir, "decoded").0),
        t.elapsed().as_secs_f64() * 1e3
    );
    for (k, name) in color::METHODS.iter().enumerate() {
        let (out, _, _) = color::post_process(&dec, (dw as usize, dh as usize), &resized, (rw, rh), k);
        println!(
            "post {name:8}: {:.1} dB",
            psnr(&out, &read(dir, &format!("post_{name}")).0)
        );
    }
}
