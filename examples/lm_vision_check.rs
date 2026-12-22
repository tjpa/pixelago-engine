//! Qwen3.5's vision path against the recorded values: the picture's
//! patches, the tower's stages, the prompt's token ids and RoPE positions, the first step's logits, and a greedy
//! generation. Usage: lm_vision_check <Qwen3.5 file> <tokenizer.json> <ref dir> [--mtp]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen3::vision::{Vision, patches};
use pixelago_engine::models::qwen35::generate::{Chat, Picture, Request, Sampling, generate, mrope_positions};
use pixelago_engine::models::qwen35::lm::Lm;
use pixelago_engine::tensor::Tensor;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "sizes differ");
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn top(v: &[f32], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..v.len()).collect();
    i.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
    i.truncate(k);
    i
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, tok, dir) = (&a[1], &a[2], &a[3]);
    let mtp = a.iter().any(|s| s == "--mtp");
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let e = Engine::new(0).unwrap();
    if !std::path::Path::new(&format!("{dir}/pixels.f32")).exists() {
        // a recording without a picture: the first step's logits alone
        let lm = Lm::load(&e, model).unwrap();
        e.weights.ready().unwrap();
        let chat = Chat::new(tokenizers::Tokenizer::from_file(tok).unwrap(), lm.chat.as_deref()).unwrap();
        let (system, prompt) = (m["system"].as_str().unwrap(), m["prompt"].as_str().unwrap());
        let ids = chat.encode(&chat.template(system, prompt, false)).unwrap();
        let mut st = lm.state(&e, ids.len() + 4).unwrap();
        let h = lm.forward(&e, &mut st, &ids).unwrap();
        let d = lm.cfg.d;
        let hv = h.to_f32().unwrap();
        let last = Tensor::from_f32(&e.dev, [1, d], &hv[(ids.len() - 1) * d..]).unwrap();
        let lg = lm.logits(&e, &last).unwrap().remove(0);
        let wl = read(&format!("{dir}/logits0.f32"));
        println!(
            "text only, {} ids: logits rel L2 {:.2e}; top 5 {:?} (recorded {:?})",
            ids.len(),
            rel(&lg, &wl),
            top(&lg, 5),
            top(&wl, 5)
        );
        return;
    }
    // the picture: its patches and the tower
    let thw: Vec<usize> = m["grid"]["thw"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let px = read(&format!("{dir}/pixels.f32"));
    let (ph, pw) = (thw[1] * 16, thw[2] * 16);
    assert_eq!(
        px.len(),
        ph * pw * 3,
        "the recorded picture is not the grid's size (resized: not checked here)"
    );
    let (p, gh, gw) = patches(&px, pw, ph);
    println!(
        "patches {gh} x {gw}: rel L2 {:.2e}",
        rel(&p, &read(&format!("{dir}/patches.f32")))
    );
    let vis = Vision::load(&e, model).unwrap();
    let t0 = Instant::now();
    let seen = vis
        .see(&e, &px, pw, ph, &mut |name, t| {
            let f = format!("{dir}/vis_{name}.f32");
            if std::path::Path::new(&f).exists() {
                println!("  {name:20} rel L2 {:.2e}", rel(&t.to_f32()?, &read(&f)));
            }
            Ok(())
        })
        .unwrap();
    e.dev.synchronize().unwrap();
    println!(
        "tower: {} tokens, grid {:?}, {:.0} ms (with the checks)",
        seen.tokens.shape.0[0],
        seen.grid,
        t0.elapsed().as_secs_f64() * 1e3
    );
    // the prompt: ids and positions
    let lm = Lm::load(&e, model).unwrap();
    e.weights.ready().unwrap();
    let chat = Chat::new(tokenizers::Tokenizer::from_file(tok).unwrap(), lm.chat.as_deref()).unwrap();
    let (system, prompt) = (m["system"].as_str().unwrap(), m["prompt"].as_str().unwrap());
    let ids = chat.encode(&chat.template_pictures(system, prompt, false, 1)).unwrap();
    let pad = chat.tok.token_to_id("<|image_pad|>").unwrap();
    let want: Vec<u32> = m["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .map(|v| if v < 0 { pad } else { v as u32 })
        .collect();
    println!(
        "template: {} ids (recorded {}): {}",
        ids.len(),
        want.len(),
        if ids == want { "identical" } else { "DIFFERENT" }
    );
    let start = ids.iter().position(|&i| i == pad).unwrap();
    let n = ids.len() - 1 + seen.grid.0 * seen.grid.1;
    let (pos, delta) = mrope_positions(n, &[(start, seen.grid)]);
    let wp = read(&format!("{dir}/positions.f32"));
    let same = (0..n).all(|j| (0..3).all(|ax| pos[j][ax] as f32 == wp[ax * n + j]));
    println!(
        "positions: {n} rows, delta {delta}: {}",
        if same { "identical" } else { "DIFFERENT" }
    );
    // the first step's logits
    let mut full = ids[..start].to_vec();
    full.extend(std::iter::repeat_n(pad, seen.grid.0 * seen.grid.1));
    full.extend(&ids[start + 1..]);
    let mut st = lm.state(&e, n + 4).unwrap();
    st.mpos = Some(pos);
    st.delta = delta;
    let t0 = Instant::now();
    let h = lm
        .forward_pictures(&e, &mut st, &full, &[(start, &seen.tokens)])
        .unwrap();
    let hv = h.to_f32().unwrap();
    let d = lm.cfg.d;
    let last = Tensor::from_f32(&e.dev, [1, d], &hv[(n - 1) * d..]).unwrap();
    let lg = lm.logits(&e, &last).unwrap().remove(0);
    let wl = read(&format!("{dir}/logits0.f32"));
    let (tg, tw) = (top(&lg, 5), top(&wl, 5));
    println!(
        "prefill {:.2} s; logits rel L2 {:.2e}; top 5 {tg:?} (recorded {tw:?})",
        t0.elapsed().as_secs_f64(),
        rel(&lg, &wl)
    );
    // greedy generation
    let gen_want: Vec<u32> = m["generated"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let req = Request {
        system: system.into(),
        prompt: prompt.into(),
        pictures: vec![Picture {
            tokens: seen.tokens.clone(),
            grid: seen.grid,
            key: None,
        }],
        thinking: false,
        max_tokens: gen_want.len(),
        sampling: Sampling {
            greedy: true,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence: 0.0,
            seed: 0,
        },
        json_guard: false,
        speculate: mtp,
    };
    let g = generate(&e, &lm, &chat, &req, |_, _| true).unwrap();
    let agree = g.tokens.iter().zip(&gen_want).take_while(|(a, b)| a == b).count();
    println!(
        "generated {} tokens ({} prompt tokens, prefill {:.2} s, {:.1} tokens/s): the first {agree} as recorded",
        g.tokens.len(),
        g.prompt_tokens,
        g.prefill_s,
        g.tokens.len() as f64 / g.decode_s
    );
    println!("ours: {}", g.answer);
    println!("ref:  {}", m["text"].as_str().unwrap());
}
