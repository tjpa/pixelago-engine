//! Ideogram 4.6's magic prompt from the command line: Qwen3-VL 8B (the text encoder's file) generating with the magic
//! prompt LoRA, or a plain question without it. Prints the text and the pace.
//! Usage: magic_prompt_check <text encoder file> <tokenizer> <lora | -> <system prompt | -> <user turn> [seed | greedy]
//!   [max tokens]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen3::generate::Lora;
use pixelago_engine::models::qwen3::te::TextEncoder;
use pixelago_engine::models::qwen35::generate::Sampling;
use pixelago_engine::weights::Residency;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let te = TextEncoder::load_qi21(&e, &a[1], &a[2], Residency::Park).unwrap();
    let lora = (a[3] != "-").then(|| Lora::load(&e, &a[3], &te).unwrap());
    let system = if a[4] == "-" {
        "You are a helpful assistant."
    } else {
        a[4].as_str()
    };
    let greedy = a.get(6).is_none_or(|s| s == "greedy");
    let s = Sampling {
        greedy,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        min_p: 0.0,
        presence: 0.0,
        seed: a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0),
    };
    let max = a.get(7).map_or(2048, |s| s.parse().unwrap());
    let mut ids = te.chat_tokens(system, &a[5]).unwrap();
    // FORCE: a start of the answer to run with the prompt; the next token's five most likely, and stop
    if let Ok(f) = std::env::var("FORCE") {
        let tok = tokenizers::Tokenizer::from_file(&a[2]).unwrap();
        ids.extend(tok.encode(f.as_str(), false).unwrap().get_ids());
        let l = te.next_logits(&e, &ids, lora.as_ref()).unwrap();
        let mut top: Vec<(f32, usize)> = l.iter().enumerate().map(|(i, v)| (*v, i)).collect();
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (v, i) in &top[..5] {
            println!("{v:9.4}  {:?}", te.text_of(&[*i as u32]).unwrap());
        }
        return;
    }
    let t0 = Instant::now();
    let mut first = None;
    let g = te
        .generate(&e, &ids, &[], lora.as_ref(), &s, max, |k, _| {
            if k == 1 {
                first = Some(Instant::now());
            }
            true
        })
        .unwrap();
    let total = t0.elapsed().as_secs_f64();
    let after = first.map_or(0.0, |f| f.elapsed().as_secs_f64());
    println!("{}", te.text_of(&g.ids).unwrap());
    println!(
        "-- {} prompt tokens, {} generated ({}), {:.2} s in all, {:.1} tokens/s after the first",
        ids.len(),
        g.ids.len(),
        if g.finished { "finished" } else { "cut off" },
        total,
        (g.ids.len().saturating_sub(1)) as f64 / after.max(1e-9)
    );
}
