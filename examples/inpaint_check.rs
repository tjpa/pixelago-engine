//! Inpainting checked against a recording: the recording's input.png (a photo with
//! a transparent square) run through the engine's nodes as the recording ran them, and each picture compared with the
//! recorded one, over the whole picture, the part kept (opaque in the input) and the part repainted (transparent):
//!   enc    Load image -> Encode image for inpaint (grow mask by 6) -> Sample (denoise 1)
//!   mask   Load image -> Encode image -> Set latent noise mask -> Sample (denoise 1)
//!   plain  Load image -> Encode image -> Sample (denoise 1): no mask, the baseline
//! Usage: inpaint_check <models dir> <recording dir> <out dir>
use std::path::PathBuf;

use pixelago_engine::exec::{Config, Event, Executor, Graph};

/// PSNR (8-bit scale) between `a` and `b` (0..1) over the pixels `keep` says to count.
fn psnr(a: &[f32], b: &[f32], keep: &dyn Fn(usize) -> bool) -> f64 {
    let (mut se, mut n) = (0f64, 0usize);
    for i in 0..a.len() {
        if keep(i / 3) {
            se += ((a[i] - b[i]) as f64).powi(2);
            n += 1;
        }
    }
    10.0 * (1.0 / (se / n as f64)).log10()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (models, rec, out) = (&a[1], PathBuf::from(&a[2]), PathBuf::from(&a[3]));
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(rec.join("manifest.json")).unwrap()).unwrap();
    let input = std::fs::read(rec.join("input.png")).unwrap();
    let (_, alpha, w, h) = pixelago_engine::picture::read_rgba(&input).unwrap();
    let alpha = alpha.expect("the input has alpha");
    let mut ex = Executor::new(Config {
        models_dir: models.as_str().into(),
        out_dir: out.to_str().unwrap().into(),
        input_dir: rec.to_str().unwrap().into(),
        budget_mb: pixelago_engine::device::budget_mb(pixelago_engine::device::free_memory_mb().unwrap()),
        stream_mb: pixelago_engine::device::stream_mb(pixelago_engine::device::free_memory_mb().unwrap()),
    })
    .unwrap();
    for case in ["enc", "mask", "plain"] {
        let latent = match case {
            "enc" => serde_json::json!([
                {"id": 20, "type": "EncodeImageInpaint", "inputs": {"vae": [3, 0], "image": [10, 0], "mask": [10, 1], "grow_mask_by": m["grow_mask_by"]}}
            ]),
            "mask" => serde_json::json!([
                {"id": 21, "type": "EncodeImage", "inputs": {"vae": [3, 0], "image": [10, 0]}},
                {"id": 20, "type": "SetLatentNoiseMask", "inputs": {"latent": [21, 0], "mask": [10, 1]}}
            ]),
            _ => serde_json::json!([
                {"id": 20, "type": "EncodeImage", "inputs": {"vae": [3, 0], "image": [10, 0]}}
            ]),
        };
        let mut nodes = serde_json::json!([
            {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": m["te"]}},
            {"id": 2, "type": "LoadDiffusionModel", "inputs": {"file": m["dit"]}},
            {"id": 3, "type": "LoadVAE", "inputs": {"file": m["vae"]}},
            {"id": 4, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": m["prompt"]}},
            {"id": 10, "type": "LoadImage", "inputs": {"image": "input.png"}},
            {"id": 5, "type": "Sample", "inputs": {"diffusion_model": [2, 0], "positive": [4, 0], "latent": [20, 0],
                "seed": m["seed"], "steps": m["steps"], "cfg": 100, "sampler": m["sampler"],
                "scheduler": m["scheduler"], "denoise": 100}},
            {"id": 6, "type": "Decode", "inputs": {"vae": [3, 0], "latent": [5, 0]}},
            {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": case}}
        ]);
        nodes
            .as_array_mut()
            .unwrap()
            .extend(latent.as_array().unwrap().iter().cloned());
        let graph: Graph = serde_json::from_value(serde_json::json!({ "nodes": nodes })).unwrap();
        let mut saved = None;
        ex.submit(&graph, &mut |e| match e {
            Event::Rejected(es) => panic!("rejected: {es:?}"),
            Event::Image { path, .. } => saved = Some(path),
            _ => {}
        })
        .unwrap();
        let path = saved.expect("a picture");
        let (rgb, _, sw, sh) = pixelago_engine::picture::read_rgba(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((sw, sh), (w, h), "{case}: the picture's size");
        let ours: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
        let want: Vec<f32> = std::fs::read(rec.join(format!("{case}.f32")))
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        println!(
            "{case:5}: {:.1} dB whole, {:.1} dB kept, {:.1} dB repainted (8-bit PSNR from the recording)",
            psnr(&ours, &want, &|_| true),
            psnr(&ours, &want, &|p| alpha[p] == 255),
            psnr(&ours, &want, &|p| alpha[p] == 0),
        );
    }
}
