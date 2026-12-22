//! How far a way of running Ideogram 4.6's magic prompt moves its next-token distributions, on recorded expansions.
//! `record` runs text to image's two generations (the brief, then the caption) for each request and writes their
//! tokens; `score` runs those tokens back through the generation as it runs now (`PIXELAGO_F32_CACHE` and the
//! like say how), writing each answer position's top 20 log-probabilities and the recorded token's, one file a
//! generation, to compare with a full-precision run of the same tokens.
//! Usage: magic_score record <text encoder> <tokenizer> <lora> <out.json> <name>=<request file>...
//!        magic_score score <text encoder> <tokenizer> <lora> <recorded.json> <out dir>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ideogram::magic;
use pixelago_engine::models::qwen3::generate::{Lora, STOPS};
use pixelago_engine::models::qwen3::te::TextEncoder;
use pixelago_engine::weights::Residency;
use serde_json::json;

const TOP: usize = 20;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let te = TextEncoder::load_qi21(&e, &a[2], &a[3], Residency::Park).unwrap();
    let mut lora = Lora::load(&e, &a[4], &te).unwrap();
    let t0 = Instant::now();
    let merged = lora.merge(&e, &te).unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "the LoRA {} ({:.2} s)",
        if merged { "merged" } else { "as side products" },
        t0.elapsed().as_secs_f64()
    );
    match a[1].as_str() {
        "record" => {
            let (brief_sys, caption_sys) = magic::text_to_image_systems().unwrap();
            let s = magic::sampling(std::env::var("MAGIC_SEED").map_or(42, |v| v.parse().unwrap()));
            let mut out = Vec::new();
            for spec in &a[6..] {
                let (name, file) = spec.split_once('=').expect("<name>=<request file>");
                let request = std::fs::read_to_string(file).unwrap().trim().to_string();
                let mut gen_one = |part: &str, system: &str, user: &str| -> String {
                    let ids = te.chat_tokens(system, user).unwrap();
                    let g = te.generate(&e, &ids, &[], Some(&lora), &s, 2048, |_, _| true).unwrap();
                    if !g.finished && std::env::var_os("MAGIC_RUNAWAY_OK").is_some() {
                        println!("{name}-{part}: cut off at {} tokens", g.ids.len());
                        return String::new();
                    }
                    if !g.finished {
                        let t = te.text_of(&g.ids).unwrap();
                        let tail: String = t
                            .chars()
                            .rev()
                            .take(600)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect();
                        panic!("{name} {part}: cut off; it ends:\n{tail}");
                    }
                    println!(
                        "{name}-{part}: {} prompt tokens, {} answer tokens",
                        ids.len(),
                        g.ids.len()
                    );
                    out.push(json!({"name": format!("{name}-{part}"), "prompt": ids, "answer": g.ids}));
                    te.text_of(&g.ids).unwrap()
                };
                let answer = gen_one("brief", &brief_sys, &magic::text_to_image_turn(&request, None));
                if answer.is_empty() {
                    continue;
                }
                let brief = magic::parse_brief(&answer).unwrap();
                gen_one("caption", &caption_sys, &magic::text_to_image_turn(&brief, None));
            }
            std::fs::write(&a[5], serde_json::to_string(&out).unwrap()).unwrap();
        }
        "score" => {
            let rec: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&a[5]).unwrap()).unwrap();
            let dir = std::path::Path::new(&a[6]);
            std::fs::create_dir_all(dir).unwrap();
            for r in &rec {
                let ids = |k: &str| -> Vec<u32> {
                    r[k].as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as u32)
                        .collect()
                };
                let (prompt, answer) = (ids("prompt"), ids("answer"));
                // (the answer's tokens, then the end of the turn)
                let mut targets = answer.clone();
                targets.push(STOPS[0]);
                let (mut tl, mut top) = (Vec::new(), Vec::new());
                let t0 = Instant::now();
                te.score(&e, &prompt, &answer, Some(&lora), |l| {
                    let mx = l.iter().copied().fold(f32::MIN, f32::max) as f64;
                    let lse = mx + l.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln();
                    let mut ix: Vec<usize> = (0..l.len()).collect();
                    ix.select_nth_unstable_by(TOP, |x, y| l[*y].total_cmp(&l[*x]));
                    let mut best: Vec<usize> = ix[..TOP].to_vec();
                    best.sort_by(|x, y| l[*y].total_cmp(&l[*x]));
                    top.push(best.iter().map(|i| json!([l[*i] as f64 - lse, *i])).collect::<Vec<_>>());
                    tl.push(l[targets[tl.len()] as usize] as f64 - lse);
                })
                .unwrap();
                let name = r["name"].as_str().unwrap();
                println!("{name}: {} positions in {:.1} s", tl.len(), t0.elapsed().as_secs_f64());
                std::fs::write(
                    dir.join(format!("{name}.json")),
                    serde_json::to_string(&json!({"target_logprob": tl, "top": top})).unwrap(),
                )
                .unwrap();
            }
        }
        other => panic!("{other}: record or score"),
    }
}
