//! The VAEs' layers at a tile's sizes, timed: a 3x3 convolution (im2col and a TF32 GEMM) and a GroupNorm + SiLU, each
//! with what its bytes and FLOPs would take at the card's peak, to show which is far from it.
//! Usage: conv_bench
use std::time::Instant;

use pixelago_engine::ops;
use pixelago_engine::{Engine, Tensor};

fn main() {
    let e = Engine::new(0).unwrap();
    let t = |n: usize, f: &dyn Fn()| {
        f();
        e.dev.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..n {
            f();
        }
        e.dev.synchronize().unwrap();
        t0.elapsed().as_secs_f64() / n as f64 * 1e3
    };
    for (c, s) in [
        (96, 512),
        (128, 512),
        (192, 256),
        (256, 256),
        (384, 128),
        (512, 128),
        (512, 64),
    ] {
        let x = Tensor::from_f32(&e.dev, [c, s, s], &vec![0.1; c * s * s]).unwrap();
        let w = Tensor::from_f32(&e.dev, [c, c, 3, 3], &vec![0.01; c * c * 9]).unwrap();
        let b = Tensor::from_f32(&e.dev, [c], &vec![0.0; c]).unwrap();
        let g = Tensor::from_f32(&e.dev, [c], &vec![1.0; c]).unwrap();
        let conv = t(10, &|| drop(ops::conv2d(&e, &x, &w, Some(&b), true).unwrap()));
        let norm = t(10, &|| drop(ops::group_norm(&e, &x, 32, &g, &b, 1e-6, true).unwrap()));
        let gflop = 2.0 * (c * c * 9 * s * s) as f64 / 1e9;
        let mb = (c * s * s * 4) as f64 / 1e6;
        println!(
            "{c:>4} ch {s:>4}^2: conv 3x3 {conv:>7.2} ms ({:>5.1} TFLOP/s; im2col writes {:>6.0} MB)   group norm {norm:>6.2} ms ({:>5.0} GB/s)",
            gflop / conv,
            mb * 9.0,
            2.0 * mb / norm
        );
    }
}
