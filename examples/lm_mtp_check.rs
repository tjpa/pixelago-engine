//! Checks the language model's MTP layer and rewind (models::qwen35::lm):
//! - the MTP layer's drafts against recorded ones (the released weights and the
//!   MTP layer in NVFP4, computed in f32): over a recorded expansion, each answer row's top draft token and its
//!   log-probability;
//! - rewind: a pass of two tokens kept after the first, rewound, then a third token, against the first and the third
//!   run one at a time (the hidden states).
//!
//! Usage: lm_mtp_check <model.safetensors> <recording folder> [--park]
use pixelago_engine::Engine;
use pixelago_engine::Tensor;
use pixelago_engine::models::qwen35::lm::Lm;

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, dump) = (&a[1], &a[2]);
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dump}/manifest.json")).unwrap()).unwrap();
    let ids: Vec<u32> = m["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let lo = m["first_row"].as_u64().unwrap() as usize;
    let n = ids.len();
    let top_ids = read_f32(&format!("{dump}/top_ids.f32"));
    let top_logits = read_f32(&format!("{dump}/top_logits.f32"));
    let lse = read_f32(&format!("{dump}/lse.f32"));
    let k = m["top"].as_u64().unwrap() as usize;
    let rows = lse.len();
    assert_eq!(rows, n - 2 - lo, "the dump's rows");

    let e = Engine::new(0).unwrap();
    // (--park: the weights in host memory, what fits held on the GPU and the rest streamed, as on a small card)
    let lm = if a.iter().any(|s| s == "--park") {
        // (the GPU budget and streaming window as the executor sizes them from what is free)
        use pixelago_engine::device;
        let free = device::free_memory_mb().unwrap();
        let (budget, window) = (device::budget_mb(free) as u64, device::stream_mb(free));
        e.weights.set_budget((budget + window) << 20);
        e.weights.set_window(window << 20);
        Lm::load_as(&e, model, pixelago_engine::weights::Residency::Park).unwrap()
    } else {
        Lm::load(&e, model).unwrap()
    };
    e.weights.ready().unwrap();
    assert!(lm.has_mtp(), "the model has no MTP layer");
    let d = lm.cfg.d;

    // the MTP layer over the whole sequence: row i from hidden state i and token i + 1
    let mut st = lm.state(&e, n).unwrap();
    let h = lm.forward(&e, &mut st, &ids[..n - 1]).unwrap();
    let hv = h.to_f32().unwrap();
    let hin = Tensor::from_f32(&e.dev, [n - 2, d], &hv[..(n - 2) * d]).unwrap();
    let mh = lm.mtp(&e, &mut st, &hin, &ids[1..n - 1]).unwrap().to_f32().unwrap();
    let (mut same, mut dlp, mut worst) = (0usize, 0f64, 0f64);
    for c in (0..rows).step_by(64) {
        let r = (rows - c).min(64);
        let x = Tensor::from_f32(&e.dev, [r, d], &mh[(lo + c) * d..(lo + c + r) * d]).unwrap();
        for (j, l) in lm.logits(&e, &x).unwrap().iter().enumerate() {
            let row = c + j;
            let want = top_ids[row * k] as usize;
            let top = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            same += (top == want) as usize;
            let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
            let z = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            let ours = l[want] as f64 - z;
            let theirs = top_logits[row * k] as f64 - lse[row] as f64;
            dlp += (ours - theirs).abs();
            worst = worst.max((ours - theirs).abs());
        }
    }
    println!(
        "MTP drafts over {rows} rows: the recorded top token {same} times ({:.2} %); |d log p| mean {:.2e}, max {:.2e}",
        100.0 * same as f64 / rows as f64,
        dlp / rows as f64,
        worst
    );

    // rewind: [x, y] kept after x, rewound, then z; against x then z
    let p = &ids[..lo];
    let (x, y, z) = (ids[lo], ids[lo + 1], ids[lo + 2]);
    let mut s1 = lm.state(&e, lo + 3).unwrap();
    lm.forward(&e, &mut s1, p).unwrap();
    lm.forward_keep(&e, &mut s1, &[x, y], 1).unwrap();
    lm.rewind(&mut s1).unwrap();
    let h1 = lm.forward(&e, &mut s1, &[z]).unwrap().to_f32().unwrap();
    let mut s2 = lm.state(&e, lo + 3).unwrap();
    lm.forward(&e, &mut s2, p).unwrap();
    lm.forward(&e, &mut s2, &[x]).unwrap();
    let h2 = lm.forward(&e, &mut s2, &[z]).unwrap().to_f32().unwrap();
    let diff = h1.iter().zip(&h2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = h2.iter().map(|v| v.abs()).fold(0f32, f32::max);
    println!(
        "rewind: the next hidden state within {diff:.2e} (values up to {scale:.2e}); positions {} and {}",
        s1.pos, s2.pos
    );
}
