//! The engine's language model scored on a recorded conversation:
//! the whole token sequence run at once, and for each position from the answer's start on, the top 20 logits and
//! their ids, the log normalizer and the recorded next token's logit, written in the same format (to
//! compare with the full-precision recording).
//! Usage: lm_score <model.safetensors> <reference dump> <out dir>
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen35::lm::Lm;

const TOP: usize = 20;

fn write(dir: &str, name: &str, v: &[f32]) {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(format!("{dir}/{name}.f32"), b).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, dump, out) = (&a[1], &a[2], &a[3]);
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dump}/manifest.json")).unwrap()).unwrap();
    let ids: Vec<u32> = m["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let n = m["prompt_tokens"].as_u64().unwrap() as usize;
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let lm = Lm::load(&e, model).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.1} s: {:?}", t0.elapsed().as_secs_f64(), lm.cfg.d);
    let mut st = lm.state(&e, ids.len()).unwrap();
    let t0 = Instant::now();
    let h = lm.forward(&e, &mut st, &ids).unwrap();
    e.dev.synchronize().unwrap();
    println!("{} tokens in {:.1} s", ids.len(), t0.elapsed().as_secs_f64());
    // rows n - 1 .. len - 2 predict the answer's tokens
    let d = lm.cfg.d;
    let hv = h.to_f32().unwrap();
    let rows = ids.len() - n;
    let sel = pixelago_engine::Tensor::from_f32(&e.dev, [rows, d], &hv[(n - 1) * d..(n - 1 + rows) * d]).unwrap();
    let t0 = Instant::now();
    let logits = lm.logits(&e, &sel).unwrap();
    println!("logits for {rows} positions in {:.1} s", t0.elapsed().as_secs_f64());
    let (mut tl, mut ti, mut lse, mut tg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut agree = 0;
    for (j, lg) in logits.iter().enumerate() {
        let mut idx: Vec<usize> = (0..lg.len()).collect();
        idx.select_nth_unstable_by(TOP, |x, y| lg[*y].total_cmp(&lg[*x]));
        let mut top: Vec<usize> = idx[..TOP].to_vec();
        top.sort_by(|x, y| lg[*y].total_cmp(&lg[*x]));
        let mx = lg[top[0]] as f64;
        let s: f64 = lg.iter().map(|v| (*v as f64 - mx).exp()).sum();
        let next = ids[n + j] as usize;
        agree += (top[0] == next) as usize;
        tl.extend(top.iter().map(|i| lg[*i]));
        ti.extend(top.iter().map(|i| *i as f32));
        lse.push((mx + s.ln()) as f32);
        tg.push(lg[next]);
    }
    std::fs::create_dir_all(out).unwrap();
    write(out, "top_logits", &tl);
    write(out, "top_ids", &ti);
    write(out, "lse", &lse);
    write(out, "target_logit", &tg);
    let man = serde_json::json!({
        "tool": "lm_score", "model": model, "tokens": ids, "prompt_tokens": n, "top": TOP,
        "tensors": {"top_logits": [rows, TOP], "top_ids": [rows, TOP], "lse": [rows], "target_logit": [rows]},
    });
    std::fs::write(format!("{out}/manifest.json"), serde_json::to_string(&man).unwrap()).unwrap();
    println!(
        "{rows} answer positions: the recorded token is the top one at {:.1}%",
        100.0 * agree as f64 / rows as f64
    );
}
