//! MiniMax-H3-Image, prompt to PNG in one process, cold: each stage's weights are loaded, used and freed in turn.
//! Usage: prompt_to_png <models dir> <tokenizer.json> <prompt file> <noise.f32> <out.png> [reference.png]
use std::path::Path;
use std::time::Instant;

use pixelago_engine::models::minimax::{sampler::Sampler, te::TextEncoder, vae::Vae};
use pixelago_engine::{DType, Engine, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let m = Path::new(&a[1]);
    let t0 = Instant::now();
    let lap = |label: &str, t: &mut Instant| {
        println!("{label:<44} {:6.0} ms", t.elapsed().as_secs_f64() * 1e3);
        *t = Instant::now();
    };
    let mut t = Instant::now();
    let e = Engine::new(0).unwrap();
    // the encoder's weights stream in while the prompt is tokenized
    let te = TextEncoder::load(
        &e,
        m.join("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    )
    .unwrap();
    let tok = tokenizers::Tokenizer::from_file(&a[2]).unwrap();
    let text = std::fs::read_to_string(&a[3]).unwrap();
    let ids: Vec<u32> = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    lap(&format!("start, encoder queued, {} tokens", ids.len()), &mut t);
    let states = te.encode(&e, &ids).unwrap();
    e.dev.synchronize().unwrap();
    lap("text encoder (waiting for its weights)", &mut t);
    te.free(&e).unwrap();
    let sm = Sampler::load(
        &e,
        m.join("diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"),
    )
    .unwrap();
    lap("sampler queued and small tensors", &mut t);
    let txt = sm.refine(&e, &states).unwrap();
    e.dev.synchronize().unwrap();
    lap("token refiner (waiting for its weights)", &mut t);
    let noise = std::fs::read(&a[4]).unwrap();
    let l = ((noise.len() / 4 / 24) as f64).sqrt() as usize;
    let lat = Tensor::from_bytes(&e.dev, DType::F32, [24, l, l], &noise).unwrap();
    sm.sample(&e, &txt, &lat, |k, _| {
        e.dev.synchronize()?;
        println!("  step {}{:>38} {:6.0} ms", k + 1, "", t.elapsed().as_secs_f64() * 1e3);
        t = Instant::now();
        Ok(())
    })
    .unwrap();
    drop(txt);
    sm.free(&e).unwrap();
    let vae = Vae::load(&e, m.join("vae/minimax_h3_image_vae_fp16.safetensors")).unwrap();
    lap("decoder queued and small tensors", &mut t);
    let (rgb, w, h) = vae.decode(&e, &lat).unwrap();
    lap("VAE decode", &mut t);
    pixelago_engine::png::write_rgb(Path::new(&a[5]), &rgb, w, h).unwrap();
    lap("PNG", &mut t);
    println!("prompt to PNG: {:.2} s", t0.elapsed().as_secs_f64());
    if let Some(r) = a.get(6) {
        println!(
            "byte-identical to {r}: {}",
            std::fs::read(&a[5]).unwrap() == std::fs::read(r).unwrap()
        );
    }
}
