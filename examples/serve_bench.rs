//! MiniMax-H3-Image kept warm, as a server keeps it: the DiT's weights on the GPU, the text encoder's, the refiner's
//! and the decoder's parked in pinned host memory and fetched for each request under a 5 GiB budget. Runs prompts
//! one after another and times each.
//! Usage: serve_bench <models dir> <tokenizer.json> <noise.f32> <out dir> <prompt file>... [--ref <png>] [--seed N]
use std::path::Path;
use std::time::Instant;

use pixelago_engine::models::minimax::{sampler::Sampler, te::TextEncoder, vae::Vae};
use pixelago_engine::{DType, Engine, Residency, Tensor};

fn main() {
    let mut a: Vec<String> = std::env::args().collect();
    let reference = a.iter().position(|x| x == "--ref").map(|i| {
        let r = a[i + 1].clone();
        a.drain(i..i + 2);
        r
    });
    let seed: Option<u32> = a.iter().position(|x| x == "--seed").map(|i| {
        let v = a[i + 1].parse().unwrap();
        a.drain(i..i + 2);
        v
    });
    let m = Path::new(&a[1]);
    let t0 = Instant::now();
    let e = Engine::new(0).unwrap();
    e.weights.set_budget(5 << 30);
    let te = TextEncoder::load_as(
        &e,
        m.join("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
        Residency::Park,
    )
    .unwrap();
    let sm = Sampler::load_as(
        &e,
        m.join("diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"),
        Residency::Park,
        Residency::Load,
    )
    .unwrap();
    let vae = Vae::load_as(&e, m.join("vae/minimax_h3_image_vae_fp16.safetensors"), Residency::Park).unwrap();
    let tok = tokenizers::Tokenizer::from_file(&a[2]).unwrap();
    e.weights.ready().unwrap();
    println!("ready in {:.1} s", t0.elapsed().as_secs_f64());
    let noise = std::fs::read(&a[3]).unwrap();
    let l = ((noise.len() / 4 / 24) as f64).sqrt() as usize;
    for (i, prompt) in a[5..].iter().enumerate() {
        let t1 = Instant::now();
        let text = std::fs::read_to_string(prompt).unwrap();
        let ids: Vec<u32> = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        let states = te.encode(&e, &ids).unwrap();
        let txt = sm.refine(&e, &states).unwrap();
        let lat = match seed {
            Some(sd) => Sampler::noise(&e, l, sd).unwrap(),
            None => Tensor::from_bytes(&e.dev, DType::F32, [24, l, l], &noise).unwrap(),
        };
        sm.sample(&e, &txt, &lat, |_, _| Ok(())).unwrap();
        let (rgb, w, h) = vae.decode(&e, &lat).unwrap();
        let out = Path::new(&a[4]).join(format!("serve{i}.png"));
        pixelago_engine::png::write_rgb(&out, &rgb, w, h).unwrap();
        let same = reference
            .as_ref()
            .map(|r| std::fs::read(&out).unwrap() == std::fs::read(r).unwrap());
        println!(
            "request {i} ({} tokens): {:.2} s{}",
            ids.len(),
            t1.elapsed().as_secs_f64(),
            same.map(|s| format!(", byte-identical to the expected picture: {s}"))
                .unwrap_or_default()
        );
    }
}
