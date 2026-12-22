//! Checks the text encoder against its recorded output for the same prompt.
//! Usage: te_check <te checkpoint> <tokenizer.json> <prompt file> <recorded te.f32>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::minimax::te::{D, TextEncoder, inv_freq};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let tok = tokenizers::Tokenizer::from_file(&a[2]).unwrap();
    let text = std::fs::read_to_string(&a[3]).unwrap();
    let ids: Vec<u32> = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    println!("{} tokens", ids.len());
    if let Ok(b) = std::fs::read(std::path::Path::new(&a[4]).with_file_name("invf.f32")) {
        let file: Vec<u32> = b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ours: Vec<u32> = inv_freq().iter().map(|x| x.to_bits()).collect();
        println!("RoPE frequencies identical to the recorded ones: {}", file == ours);
    }
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let te = TextEncoder::load(&e, &a[1]).unwrap();
    println!("weights queued in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    e.weights.ready().unwrap();
    println!("weights on the GPU after {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    for run in 0..2 {
        let t1 = Instant::now();
        let x = te.encode(&e, &ids).unwrap();
        let got = x.to_bytes().unwrap();
        println!("run {run}: 50 layers in {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
        let want = std::fs::read(&a[4]).unwrap();
        assert_eq!(want.len(), ids.len() * D * 4, "recorded size");
        let same = got == want;
        let f = |b: &[u8]| {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect::<Vec<_>>()
        };
        let (g, w) = (f(&got), f(&want));
        let num: f64 = g.iter().zip(&w).map(|(a, b)| (a - b).powi(2)).sum();
        let den: f64 = w.iter().map(|b| b * b).sum();
        let diff = got
            .chunks_exact(4)
            .zip(want.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "bit-identical: {same} ({diff} of {} values differ; relative L2 {:.3e})",
            g.len(),
            (num / den).sqrt()
        );
    }
}
