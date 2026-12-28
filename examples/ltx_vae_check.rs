//! LTX-2.5's video VAE against recorded values, or its times.
//! Usage: ltx_vae_check <vae file> <ref dir> [park] [<slab>,<gpu|host>,<frames at once>]...
//!        ltx_vae_check <vae file> <ref dir> clip <pixels>   (a recording of ref/ltx_dit_ref.py with a clip held)
//!        ltx_vae_check <vae file> <ref dir> cliptime <width>x<height>x<frames>...   (encoding a clip)
//!        ltx_vae_check <vae file> <ref dir> [park] time <width>x<height>x<frames>... [plans]   (the latent repeated to the size)
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::frame_encoder::FrameEncoder;
use pixelago_engine::models::ltx::video_decoder::{Plan, VideoDecoder};
use pixelago_engine::ops;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::tensor::{DType, Tensor};
use pixelago_engine::weights::Residency;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    if a.get(3).is_some_and(|v| v == "cliptime") {
        let t = Instant::now();
        let enc = FrameEncoder::load(&e, &Checkpoint::open(&a[1]).unwrap(), true).unwrap();
        println!("encoder for clips loaded in {:.2} s", t.elapsed().as_secs_f64());
        for size in &a[4..] {
            let d: Vec<usize> = size.split('x').map(|v| v.parse().unwrap()).collect();
            let rgb: Vec<f32> = (0..3 * d[0] * d[1]).map(|i| (i * 7919 % 256) as f32 / 255.0).collect();
            for _ in 0..2 {
                let base = e.dev.free_memory().unwrap();
                let mut least = base;
                let t = Instant::now();
                let mut step = |_, _| {
                    least = least.min(e.dev.free_memory()?);
                    Ok(())
                };
                enc.encode_clip(&e, d[2], false, &mut |_| Ok(rgb.clone()), (d[0], d[1]), &mut step)
                    .unwrap();
                let (s, gb) = (t.elapsed().as_secs_f64(), (base - least) as f64 / 1e9);
                println!("{size}: {s:.2} s, {gb:.2} GB more");
            }
        }
        return;
    }
    if a.get(3).is_some_and(|v| v == "clip") {
        let num = |k: &str| m[k].as_u64().unwrap() as usize;
        let (w, h, px) = (num("width"), num("height"), read(&a[4]));
        let within = m["clip_guides"].is_array();
        let enc = FrameEncoder::load(&e, &Checkpoint::open(&a[1]).unwrap(), true).unwrap();
        let mut frame = |k: usize| Ok(px[k * 3 * w * h..][..3 * w * h].to_vec());
        let n = px.len() / (3 * w * h);
        let got = enc.encode_clip(&e, n, within, &mut frame, (w, h), &mut |_, _| Ok(()));
        let got = got.unwrap();
        let off = rel(&got.to_f32().unwrap(), &read(&format!("{dir}/held_clip.f32")));
        println!("the held clip's latent {:?}: {off:.2e} off", got.shape.0);
        return;
    }
    let dims = |n: &str| -> Vec<usize> {
        let l = m["tensors"][n].as_array().unwrap_or_else(|| panic!("no {n}"));
        l.iter().map(|v| v.as_u64().unwrap() as usize).collect()
    };
    let res = if a.iter().any(|v| v == "park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let t = Instant::now();
    let ck = Checkpoint::open(&a[1]).unwrap();
    let dec = VideoDecoder::load(&e, &ck, res).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());
    let (ld, lat) = (dims("latent"), read(&format!("{dir}/latent.f32")));
    let mut plans = vec![None];
    for v in a[3..].iter().filter(|v| v.contains(',')) {
        let p: Vec<&str> = v.split(',').collect();
        plans.push(Some(Plan {
            slab: p[0].parse().unwrap(),
            host: p[1] == "host",
            frames: p[2].parse().unwrap(),
        }));
    }
    if let Some(at) = a.iter().position(|v| v == "time") {
        for size in a[at + 1..].iter().filter(|v| !v.contains(',')) {
            let s: Vec<usize> = size.split('x').map(|v| v.parse().unwrap()).collect();
            let (f, h, w) = ((s[2] - 1) / 8 + 1, s[1] / 32, s[0] / 32);
            let mut big = Vec::with_capacity(128 * f * h * w);
            for i in 0..128 * f * h * w {
                let (c, t, y, x) = (i / (f * h * w), i / (h * w) % f, i / w % h, i % w);
                big.push(lat[((c * ld[1] + t % ld[1]) * ld[2] + y % ld[2]) * ld[3] + x % ld[3]]);
            }
            let big = Tensor::from_f32(&e.dev, [128, f, h, w], &big).unwrap();
            let mut first: Vec<u8> = Vec::new();
            for plan in std::iter::once(&None).chain(&plans) {
                e.dev.reset_peak_memory().unwrap();
                let (t, mut n, mut most) = (Instant::now(), 0, 0);
                let warm = first.is_empty();
                dec.decode_traced(&e, &big, None, *plan, &mut |_, _| Ok(()), &mut |f| {
                    let b = f(false)?.0.to_bytes()?;
                    if warm {
                        first.extend(&b);
                    } else {
                        let off = b.iter().zip(&first[n..]).map(|(a, b)| a.abs_diff(*b)).max();
                        most = most.max(off.unwrap());
                    }
                    n += b.len();
                    Ok(())
                })
                .unwrap();
                println!(
                    "decode {size} {plan:?}: {:.3} s, {} MB at most, {} frames, {most} of 255 off the first at most",
                    t.elapsed().as_secs_f64(),
                    e.dev.peak_memory().unwrap() >> 20,
                    n / (s[0] * s[1] * 3)
                );
            }
        }
        return;
    }
    if m["tensors"].get("encoded_first").is_some() {
        let d = dims("enc_pixels");
        let (f, h, w) = (d[1], d[2], d[3]);
        let px = read(&format!("{dir}/enc_pixels.f32"));
        let rgb: Vec<f32> = (0..3 * h * w)
            .map(|i| px[i % 3 * f * h * w + i / 3] * 0.5 + 0.5)
            .collect();
        let one = |k: usize| -> Vec<f32> {
            (0..3 * h * w)
                .map(|i| px[(i % 3 * f + k) * h * w + i / 3] * 0.5 + 0.5)
                .collect()
        };
        // (all of them as a clip, and what a picture's latent is by the same convolutions)
        {
            let t = Instant::now();
            let enc = FrameEncoder::load(&e, &ck, true).unwrap();
            println!("encoder for clips loaded in {:.2} s", t.elapsed().as_secs_f64());
            for _ in 0..2 {
                let t = Instant::now();
                let got = enc
                    .encode_clip(&e, f, false, &mut |k| Ok(one(k)), (w, h), &mut |_, _| Ok(()))
                    .unwrap();
                println!(
                    "a clip's latent {:?}: {:.2e} off, {:.3} s",
                    got.shape.0,
                    rel(&got.to_f32().unwrap(), &read(&format!("{dir}/encoded.f32"))),
                    t.elapsed().as_secs_f64()
                );
            }
            let got = enc.encode(&e, &rgb, w, h).unwrap().to_f32().unwrap();
            let want = read(&format!("{dir}/encoded_first.f32"));
            println!(
                "a picture's latent, as a clip's first frame: {:.2e} off",
                rel(&got, &want)
            );
        }
        let t = Instant::now();
        let enc = FrameEncoder::load(&e, &ck, false).unwrap();
        println!("encoder loaded in {:.2} s", t.elapsed().as_secs_f64());
        for _ in 0..2 {
            let t = Instant::now();
            let got = enc.encode(&e, &rgb, w, h).unwrap().to_f32().unwrap();
            println!(
                "a picture's latent: {:.2e} off, {:.3} s",
                rel(&got, &read(&format!("{dir}/encoded_first.f32"))),
                t.elapsed().as_secs_f64()
            );
        }
    }
    // the noise as the decoder's cells: [frame][line][column][channel, across, down]
    let nd = dims("noise");
    let (frames, h, w) = (nd[1], nd[2], nd[3]);
    let px = read(&format!("{dir}/noise.f32"));
    let mut noise = Vec::with_capacity(px.len());
    for i in 0..px.len() {
        let (k, x, y, f) = (
            i % 48,
            i / 48 % (w / 4),
            i / 48 / (w / 4) % (h / 4),
            i / 48 / (w * h / 16),
        );
        noise.push(px[((k / 16 * frames + f) * h + y * 4 + k % 4) * w + x * 4 + k / 4 % 4]);
    }
    let lat = Tensor::from_f32(&e.dev, ld, &lat).unwrap();
    let want = read(&format!("{dir}/pixels.f32"));
    let mut first: Vec<f32> = Vec::new();
    for plan in plans {
        let mut out: Vec<f32> = Vec::new();
        let mut see = |name: &str, x: &Tensor| {
            let file = match name {
                "last" => "diff7".to_string(),
                n => n.to_string(),
            };
            if m["tensors"].get(&file).is_some() {
                let want = read(&format!("{dir}/{file}.f32"));
                let got = ops::cast(&e, x, DType::F32)?.to_f32()?;
                println!(
                    "{name}: {:.2e} off ({} of {} values)",
                    rel(&got, &want),
                    got.len(),
                    want.len()
                );
            }
            Ok(())
        };
        dec.decode_traced(&e, &lat, Some(&noise), plan, &mut see, &mut |f| {
            out.extend(f(true)?.0.to_f32()?);
            Ok(())
        })
        .unwrap();
        let mut got = vec![0f32; want.len()];
        for (i, v) in out.iter().enumerate() {
            got[i % 3 * frames * h * w + i / 3] = *v;
        }
        let mse = got
            .iter()
            .zip(&want)
            .map(|(a, b)| ((a - b) / 2.0).powi(2) as f64)
            .sum::<f64>()
            / want.len() as f64;
        println!("pixels: {:.2e} off, {:.1} dB", rel(&got, &want), -10.0 * mse.log10());
        if plan.is_some() {
            println!("{plan:?}: {:.2e} off the first run", rel(&out, &first));
        } else {
            first = out;
        }
    }
}
