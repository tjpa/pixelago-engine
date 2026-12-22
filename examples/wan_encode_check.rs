//! Encode image with Wan 2.1's VAE (Krea 2's) or Qwen-Image 2.1's against a recording: the picture cropped to the
//! centre to multiples of the latent's cell and encoded as Encode image
//! does it, whole and in tiles, each as the model takes its latent; relative L2 from the recording's, and the time.
//! Usage: wan_encode_check <vae file> <image.png> <recording dir>
use std::time::Instant;

use pixelago_engine::models::tiles;
use pixelago_engine::models::wan::vae::Vae;
use pixelago_engine::{Engine, Tensor};

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "the latents' sizes");
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, &a[1], false).unwrap();
    let (rgb, _, w, h) = pixelago_engine::picture::read_rgba(&std::fs::read(&a[2]).unwrap()).unwrap();
    let (rgb, w, h) = tiles::crop_to_cells(&rgb, w as usize, h as usize, vae.downscale()).unwrap();
    let px: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0 * 2.0 - 1.0).collect();
    // the recording, as the VAE makes it, taken to the model's
    let shape: Vec<usize> = serde_json::from_slice(&std::fs::read(format!("{}/enc_lat.json", a[3])).unwrap()).unwrap();
    let (c, lh, lw) = (shape[0], shape[shape.len() - 2], shape[shape.len() - 1]);
    let raw: Vec<f32> = std::fs::read(format!("{}/enc_lat.f32", a[3]))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let want = vae
        .to_model_own(&e, &Tensor::from_f32(&e.dev, [c, lh, lw], &raw).unwrap())
        .unwrap()
        .to_f32()
        .unwrap();
    vae.encode_rgb(&e, &px, w, h).unwrap();
    let t = Instant::now();
    let whole = vae.encode_rgb(&e, &px, w, h).unwrap();
    let whole = whole.to_f32().unwrap();
    println!(
        "{w} x {h} -> [{c}, {lh}, {lw}]: whole, rel L2 {:.2e} from the recording, {:.0} ms",
        rel_l2(&whole, &want),
        t.elapsed().as_secs_f64() * 1e3
    );
    for tile in [512, 256, 128] {
        let t = Instant::now();
        let got = vae
            .encode_tiled_rgb(&e, &px, w, h, tile, &mut |_, _| {})
            .unwrap()
            .to_f32()
            .unwrap();
        println!(
            "  tiles of {tile}: rel L2 {:.2e} from the recording, {:.2e} from the whole, {:.0} ms",
            rel_l2(&got, &want),
            rel_l2(&got, &whole),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
}
