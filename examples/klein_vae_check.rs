//! FLUX.2 Klein's VAE file (full_encoder_small_decoder: flux2-vae_small's weights under the original layout's names)
//! against flux2-vae_small and the benchmark: the same decode bit for bit, and the recorded f32 decode of the recorded
//! latent. Usage: klein_vae_check <models dir> <recording dir>
use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::{Engine, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let lat = read(&format!("{}/final.f32", a[2]));
    let side = ((lat.len() / 128) as f64).sqrt() as usize;
    let lt = Tensor::from_f32(&e.dev, [128, side, side], &lat).unwrap();
    let decode = |file: &str| {
        let vae = Vae::load(&e, format!("{}/vae/{file}", a[1]), false).unwrap();
        vae.decode_f32(&e, &lt).unwrap().to_f32().unwrap()
    };
    let klein = decode("full_encoder_small_decoder.safetensors");
    let small = decode("flux2-vae_small.safetensors");
    println!(
        "full_encoder_small_decoder vs flux2-vae_small: {}",
        if klein == small {
            "identical".to_string()
        } else {
            "DIFFERENT".to_string()
        }
    );
    // the recorded image is [H, W, 3] in 0..1; ours [3, H, W] in -1..1
    let want = read(&format!("{}/image_f32.f32", a[2]));
    let (h, w) = (side * 16, side * 16);
    let (mut num, mut den) = (0f64, 0f64);
    for c in 0..3 {
        for i in 0..h * w {
            let g = ((klein[c * h * w + i] as f64 + 1.0) / 2.0).clamp(0.0, 1.0);
            let r = want[i * 3 + c] as f64;
            num += (g - r).powi(2);
            den += r * r;
        }
    }
    let mse = num / (3 * h * w) as f64;
    println!(
        "vs the recorded f32 decode: rel L2 {:.2e}, PSNR {:.1} dB",
        (num / den).sqrt(),
        -10.0 * mse.log10()
    );
}
