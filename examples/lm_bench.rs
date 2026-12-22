//! Decoding's cost, a part at a time (no profiler): the linear products of one token alone, and whole decode steps
//! after a prompt. Usage: lm_bench <model.safetensors> [prompt tokens] [steps]
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::qwen35::lm::Lm;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3500);
    let steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
    let e = Engine::new(0).unwrap();
    let lm = Lm::load(&e, &a[1]).unwrap();
    e.weights.ready().unwrap();
    for rows in [1, 2] {
        let (s, bytes) = lm.time_linears(&e, 20, rows).unwrap();
        println!(
            "linears, {rows} row(s): {:.2} ms a call, {:.2} GB read: {:.0} GB/s",
            s * 1e3,
            bytes as f64 / 1e9,
            bytes as f64 / s / 1e9
        );
    }
    let mut st = lm.state(&e, n + 2 * steps + 1).unwrap();
    let ids: Vec<u32> = (0..n as u32).map(|i| 1000 + i % 5000).collect();
    let _ = pixelago_engine::models::qwen35::lm::prof_take();
    let t0 = Instant::now();
    let _ = lm.forward(&e, &mut st, &ids).unwrap();
    e.dev.synchronize().unwrap();
    let p = pixelago_engine::models::qwen35::lm::prof_take();
    println!(
        "prompt of {n} tokens: {:.2} s (with LM_PROF: matrix products {:.2} s, attention {:.2} s, delta rule {:.2} s)",
        t0.elapsed().as_secs_f64(),
        p[0],
        p[1],
        p[2]
    );
    let t0 = Instant::now();
    for i in 0..steps {
        let h = lm.forward(&e, &mut st, &[2000 + i as u32]).unwrap();
        let _ = lm.logits(&e, &h).unwrap();
    }
    e.dev.synchronize().unwrap();
    let dt = t0.elapsed().as_secs_f64() / steps as f64;
    println!(
        "decode step (forward and logits) at {n} tokens: {:.2} ms ({:.1} a second)",
        dt * 1e3,
        1.0 / dt
    );
    // the same steps without reading the logits back: nothing waits for the GPU, so the CPU queues ahead
    let t0 = Instant::now();
    for i in 0..steps {
        let _ = lm.forward(&e, &mut st, &[3000 + i as u32]).unwrap();
    }
    e.dev.synchronize().unwrap();
    let dq = t0.elapsed().as_secs_f64() / steps as f64;
    println!("forward alone, queued ahead: {:.2} ms", dq * 1e3);
    // a draft's check: two tokens a call, the state kept after the first (as speculative decoding runs it)
    let mut st2 = lm.state(&e, n + 2 * steps + 1).unwrap();
    let _ = lm.forward(&e, &mut st2, &ids).unwrap();
    e.dev.synchronize().unwrap();
    let _ = pixelago_engine::models::qwen35::lm::prof_take();
    let t0 = Instant::now();
    for i in 0..steps / 2 {
        let h = lm
            .forward_keep(&e, &mut st2, &[2000 + i as u32, 2500 + i as u32], 1)
            .unwrap();
        let _ = lm.logits(&e, &h).unwrap();
    }
    e.dev.synchronize().unwrap();
    let d2 = t0.elapsed().as_secs_f64() / (steps / 2) as f64;
    let p = pixelago_engine::models::qwen35::lm::prof_take();
    println!(
        "two-token step (forward kept after one, logits): {:.2} ms (with LM_PROF: matrix products {:.2} ms, attention \
         {:.2} ms, delta rule {:.2} ms a step)",
        d2 * 1e3,
        p[0] * 2e3 / steps as f64,
        p[1] * 2e3 / steps as f64,
        p[2] * 2e3 / steps as f64
    );
}
