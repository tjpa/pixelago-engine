//! A MOSS-Image LoRA merged into an int8 file (the fused kernels) and into the same model in another format (the
//! shared linear): one step of each on the same inputs, with and without the LoRA. The two formats should agree
//! about as well with the LoRA as without, and the LoRA should move both alike.
//! Usage: moss_lora_paths <int8 dit> <other dit> <lora.safetensors> [strength]
use pixelago_engine::models::moss::dit::Dit;
use pixelago_engine::{Engine, Residency, Tensor};

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let strength: f32 = a.get(4).map_or(1.0, |s| s.parse().unwrap());
    let e = Engine::new(0).unwrap();
    // (a 32 x 32 latent and 20 text tokens: deterministic values)
    let v = |n: usize, seed: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.618 + seed as f32) * 12.9898).sin())
            .collect()
    };
    let lat = Tensor::from_f32(&e.dev, [128, 32, 32], &v(128 * 1024, 1)).unwrap();
    let ctx = Tensor::from_f32(&e.dev, [20, 4096], &v(20 * 4096, 2)).unwrap();
    let step = |path: &str| -> (Vec<f32>, Vec<f32>) {
        let d = Dit::load_as(&e, path, Residency::Park).unwrap();
        let plain = d
            .forward(&e, &lat, 0.7, &ctx, None, None, None)
            .unwrap()
            .to_f32()
            .unwrap();
        let l = d.with_lora(&e, &a[3], strength).unwrap();
        let lora = l
            .forward(&e, &lat, 0.7, &ctx, None, None, None)
            .unwrap()
            .to_f32()
            .unwrap();
        (plain, lora)
    };
    let (i8p, i8l) = step(&a[1]);
    let (op, ol) = step(&a[2]);
    println!("without the LoRA, other format to int8: {:.4e}", rel(&op, &i8p));
    println!("with the LoRA,    other format to int8: {:.4e}", rel(&ol, &i8l));
    println!(
        "the LoRA's change: int8 {:.4e}, other format {:.4e}",
        rel(&i8l, &i8p),
        rel(&ol, &op)
    );
}
