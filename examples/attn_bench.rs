//! The fused attention alone at a model's size: FP16 and the int8 modes timed (warm, the mean of several calls, the
//! preparation of q, k and v included), each int8 mode's output compared with FP16's (relative L2).
//! Usage: attn_bench [heads] [rows] [q sharpness] [head dimension]   (default 30 heads, 4160 rows, 128: Z-Image at
//! 1024 x 1024; the int8 modes run at 128 and 256, other sizes FP16 alone)
use std::time::Instant;

use pixelago_engine::ops::{self, AttnOpts};
use pixelago_engine::{Engine, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let heads: usize = a.get(1).map_or(30, |s| s.parse().unwrap());
    let n: usize = a.get(2).map_or(4160, |s| s.parse().unwrap());
    let sharp: f32 = a.get(3).map_or(2.5, |s| s.parse().unwrap());
    let hd: usize = a.get(4).map_or(128, |s| s.parse().unwrap());
    let e = Engine::new(0).unwrap();
    let len = heads * n * hd;
    let rand = |seed: u64, s: f32| -> Tensor {
        let v: Vec<f32> = pixelago_engine::torch_rng::randn(seed, len)
            .iter()
            .map(|x| x * s)
            .collect();
        Tensor::from_f32(&e.dev, [heads, n, hd], &v).unwrap()
    };
    // keys with a shared offset (as real keys have: what K smoothing removes), values of mixed channel scales
    let (q, k) = (rand(1, sharp), rand(2, 1.0));
    let vv: Vec<f32> = pixelago_engine::torch_rng::randn(3, len)
        .iter()
        .enumerate()
        .map(|(i, x)| x * (1.0 + (i % hd) as f32 / 16.0))
        .collect();
    let v = Tensor::from_f32(&e.dev, [heads, n, hd], &vv).unwrap();
    let base = AttnOpts {
        scale: 1.0 / (hd as f32).sqrt(),
        kv_group: 1,
        causal: false,
        int8: false,
        int8_pv: false,
        keys: None,
    };
    let run = |o: AttnOpts| -> (f64, Vec<f32>) {
        let mut out = ops::attention(&e, &q, &k, &v, o).unwrap();
        e.dev.synchronize().unwrap();
        let reps = 20;
        let t0 = Instant::now();
        for _ in 0..reps {
            out = ops::attention(&e, &q, &k, &v, o).unwrap();
        }
        e.dev.synchronize().unwrap();
        (t0.elapsed().as_secs_f64() * 1e3 / reps as f64, out.to_f32().unwrap())
    };
    let (t16, r16) = run(base);
    println!("{heads} heads x {n} rows, heads of {hd}");
    println!("FP16          {t16:6.3} ms");
    if hd != 128 && hd != 256 {
        return;
    }
    for (name, o) in [
        ("int8 Q.K", AttnOpts { int8: true, ..base }),
        ("int8 Q.K, P.V", AttnOpts { int8_pv: true, ..base }),
    ] {
        let (t, r) = run(o);
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in r.iter().zip(&r16) {
            num += (*x as f64 - *y as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        println!("{name:13} {t:6.3} ms  rel L2 {:.2e}", (num / den).sqrt());
    }
}
