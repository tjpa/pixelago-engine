//! LoRA merging into an int8 "convrot" weight, as the MOSS-Image DiT does it, against f64: the merged weight
//! (dequantized, rows rotated back) is the base weight plus B A. Three pieces stacked into one target the way a file's
//! q, k and v are.

mod common;
use common::*;

use pixelago_engine::models::moss::{hadamard, lora::merge_for_test};

#[test]
fn int8_lora_merge_matches_f64() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(41);
    let (k, rows) = (512, 64);
    let n = 3 * rows;
    let w: Vec<i8> = (0..n * k).map(|_| r.i8()).collect();
    let ws: Vec<f32> = (0..n).map(|i| 0.001 + 0.0001 * (i % 7) as f32).collect();
    let mut pieces = Vec::new();
    for (p, &rk) in [5usize, 3, 7].iter().enumerate() {
        let a: Vec<f32> = r.vec_f32(rk * k);
        let b: Vec<f32> = r.vec_f32(rows * rk).iter().map(|v| v * 0.03).collect();
        pieces.push((a, b, rk, p * rows));
    }
    let got = merge_for_test(&e, &w, &ws, n, k, &pieces).unwrap();
    // the merged rows, rotated back to the original basis, against base (rotated back) + B A
    let mut got_u = Vec::with_capacity(n * k);
    let mut want = vec![0f64; n * k];
    for row in 0..n {
        let mut g = got[row * k..(row + 1) * k].to_vec();
        hadamard(&mut g);
        got_u.extend_from_slice(&g);
        let mut base: Vec<f32> = (0..k).map(|c| w[row * k + c] as f32 * ws[row]).collect();
        hadamard(&mut base);
        for c in 0..k {
            want[row * k + c] = base[c] as f64;
        }
    }
    for (a, b, rk, row0) in &pieces {
        for row in 0..rows {
            for c in 0..k {
                want[(row0 + row) * k + c] += (0..*rk)
                    .map(|j| b[row * rk + j] as f64 * a[j * k + c] as f64)
                    .sum::<f64>();
            }
        }
    }
    let err = rel_l2(&got_u, &want);
    let effect = {
        let base_only: Vec<f32> = (0..n * k)
            .map(|i| {
                let row = i / k;
                let mut b: Vec<f32> = (0..k).map(|c| w[row * k + c] as f32 * ws[row]).collect();
                hadamard(&mut b);
                b[i % k]
            })
            .collect();
        rel_l2(&base_only, &want)
    };
    eprintln!("merged weight: relative L2 error {err:.2e} (the LoRA changes the weight by {effect:.2e})");
    assert!(err < 1e-2 && effect > 5e-2, "error {err}, effect {effect}");
}
