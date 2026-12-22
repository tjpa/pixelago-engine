//! SeedVR2's tiled VAE against its whole passes: the padded picture of a recording encoded whole and in tiles, and the
//! recording's sampled latent decoded whole and in tiles. Each
//! tiled result against the whole one (relative L2 for latents; PSNR and the largest difference in 8-bit steps for
//! pictures), and against the recording's own tiled and whole results, with the times.
//! Usage: seedvr2_tiled_check <vae file> <recording dir>
//! Runs the nodes' tiling (`encode_tiled_f32`, `decode_tiled_f32` at the recording's tile and overlap), then smaller
//! and larger tiles.
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::{Engine, Tensor};

fn read(dir: &str, name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).ok()?).ok()?;
    let shape: Vec<usize> = serde_json::from_value(m["tensors"].get(name)?.clone()).ok()?;
    let v = std::fs::read(format!("{dir}/{name}.f32"))
        .ok()?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Some((v, shape))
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

/// Two pictures in 0..1: PSNR and the largest difference, in 8-bit steps.
fn psnr(got: &[f32], want: &[f32]) -> String {
    assert_eq!(got.len(), want.len());
    let (mut se, mut big) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = (g.clamp(0.0, 1.0) - w.clamp(0.0, 1.0)) as f64;
        se += d * d;
        big = big.max(d.abs() * 255.0);
    }
    let mse = se / got.len() as f64;
    let p = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    format!("{p:6.1} dB, max {big:5.1}")
}

/// [3][H][W] in about -1..1 to H x W x 3 in 0..1, as the recording keeps pictures.
fn to_hwc(t: &Tensor) -> Vec<f32> {
    let v = t.to_f32().unwrap();
    let [_, h, w] = t.shape.dims3("picture").unwrap();
    let mut o = vec![0f32; h * w * 3];
    for c in 0..3 {
        for i in 0..h * w {
            o[i * 3 + c] = (v[c * h * w + i] + 1.0) / 2.0;
        }
    }
    o
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, &a[1], false).unwrap();
    assert!(vae.is_seedvr2());
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let (tile, overlap) = (
        m["tile"].as_u64().unwrap() as usize,
        m["overlap"].as_u64().unwrap() as usize,
    );
    let k = vae.downscale();
    let mut none = |_: usize, _: usize| {};

    // ---- encode ----
    let (px, s) = read(dir, "padded").unwrap();
    let (h, w) = (s[0], s[1]);
    let px: Vec<f32> = px.iter().map(|v| v * 2.0 - 1.0).collect();
    let mut planes = vec![0f32; px.len()];
    for (i, p) in px.chunks_exact(3).enumerate() {
        for c in 0..3 {
            planes[c * h * w + i] = p[c];
        }
    }
    println!("encode {w} x {h}, tiles of {tile} px (the recording's overlap {overlap})");
    let t = Instant::now();
    let whole = vae.encode_f32(&e, &px, w, h).unwrap().to_f32().unwrap();
    println!("  whole            {:6.2} s", t.elapsed().as_secs_f64());
    let rec_whole = read(dir, "latent_whole").map(|r| r.0);
    let rec_tiled = read(dir, "latent").map(|r| r.0);
    let report = |name: &str, got: &[f32], secs: f64| {
        let vs = |r: &Option<Vec<f32>>| {
            r.as_ref()
                .map(|r| format!("{:.2e}", rel_l2(got, r)))
                .unwrap_or("-".into())
        };
        println!(
            "  {name:16} {secs:6.2} s   vs whole {:.2e}   vs recorded tiled {}   vs recorded whole {}",
            rel_l2(got, &whole),
            vs(&rec_tiled),
            vs(&rec_whole)
        );
    };
    if let Some(r) = &rec_whole {
        println!("  whole vs recorded whole {:.2e}", rel_l2(&whole, r));
    }
    let t = Instant::now();
    let got = vae
        .encode_tiled_f32(&e, &px, w, h, tile, &mut none)
        .unwrap()
        .to_f32()
        .unwrap();
    report("node", &got, t.elapsed().as_secs_f64());
    for t_px in [128, 256, 1024] {
        let t = Instant::now();
        let got = vae
            .encode_staged(&e, &planes, w, h, t_px, &mut none)
            .unwrap()
            .to_f32()
            .unwrap();
        report(&format!("tile {t_px}"), &got, t.elapsed().as_secs_f64());
    }

    // ---- decode ----
    let Some((lat, ls)) = read(dir, "sampled") else {
        return;
    };
    let latt = Tensor::from_f32(&e.dev, [ls[0], ls[1], ls[2]], &lat).unwrap();
    let (lt, lo) = (tile / k, overlap / k);
    println!(
        "decode {} x {}, tiles of {lt} latent cells (the recording's overlap {lo})",
        ls[2], ls[1]
    );
    let t = Instant::now();
    let whole = to_hwc(&vae.decode_f32(&e, &latt).unwrap());
    println!("  whole            {:6.2} s", t.elapsed().as_secs_f64());
    let rec_whole = read(dir, "decoded_whole").map(|r| r.0);
    let rec_tiled = read(dir, "decoded").map(|r| r.0);
    if let Some(r) = &rec_whole {
        println!("  whole vs recorded whole {}", psnr(&whole, r));
    }
    let report = |name: &str, got: &[f32], secs: f64| {
        let vs = |r: &Option<Vec<f32>>| r.as_ref().map(|r| psnr(got, r)).unwrap_or("-".into());
        println!(
            "  {name:16} {secs:6.2} s   vs whole {}   vs recorded tiled {}   vs recorded whole {}",
            psnr(got, &whole),
            vs(&rec_tiled),
            vs(&rec_whole)
        );
    };
    let t = Instant::now();
    let got = to_hwc(&vae.decode_tiled_f32(&e, &latt, lt, &mut none).unwrap());
    report("node", &got, t.elapsed().as_secs_f64());
    for t_lat in [16, 32, 128] {
        let t = Instant::now();
        let got = to_hwc(&vae.decode_staged(&e, &latt, t_lat, &mut none).unwrap());
        report(&format!("tile {t_lat}"), &got, t.elapsed().as_secs_f64());
    }
}
