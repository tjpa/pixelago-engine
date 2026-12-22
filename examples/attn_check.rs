//! The engine's attention on recorded inputs: q [heads, n, 128], k and v [heads, nk, 128] (raw f32 files), through
//! each mode, the outputs ([n, heads * 128] f32) written beside them, for a comparison against exact attention and the
//! recorded outputs.
//! Usage: attn_check <dir with attn.q.f32, attn.k.f32, attn.v.f32> <heads> <n> <nk>
use std::time::Instant;

use pixelago_engine::ops::{self, AttnMode, AttnOpts, OutLayout};
use pixelago_engine::{Engine, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[1];
    let (heads, n, nk): (usize, usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let e = Engine::new(0).unwrap();
    let q = Tensor::from_f32(&e.dev, [heads, n, 128], &read(&format!("{dir}/attn.q.f32"))).unwrap();
    let k = Tensor::from_f32(&e.dev, [heads, nk, 128], &read(&format!("{dir}/attn.k.f32"))).unwrap();
    let v = Tensor::from_f32(&e.dev, [heads, nk, 128], &read(&format!("{dir}/attn.v.f32"))).unwrap();
    let base = AttnOpts {
        scale: 1.0 / (128f32).sqrt(),
        kv_group: 1,
        causal: false,
        int8: false,
        int8_pv: false,
        keys: None,
    };
    for (name, mode) in [("fp16", AttnMode::Fp16), ("int8", AttnMode::Int8)] {
        if nk != n && mode != AttnMode::Int8 {
            continue;
        }
        let o = Tensor::alloc(&e.dev, pixelago_engine::tensor::DType::F32, [n, heads * 128]).unwrap();
        let opts = mode.apply(base);
        for _ in 0..3 {
            ops::attention_into(&e, &q, &k, &v, &o, OutLayout::rows(heads, 128), opts).unwrap();
        }
        e.dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..10 {
            ops::attention_into(&e, &q, &k, &v, &o, OutLayout::rows(heads, 128), opts).unwrap();
        }
        e.dev.synchronize().unwrap();
        println!("{name}: {:.2} ms", t0.elapsed().as_secs_f64() * 100.0);
        let out = o.to_f32().unwrap();
        std::fs::write(
            format!("{dir}/out.{name}.f32"),
            out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
    }
}
