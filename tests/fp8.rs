//! The fp8 and NVFP4 ops (ops::fp8) against CPU references: e4m3 quantization rounds to the nearest value (ties to
//! even), the fp8 product matches f64 within F32 accumulation, and weights expand to bf16 rounded at each step (the
//! scale, and the scaled value).

mod common;
use common::*;

use half::bf16;
use pixelago_engine::ops::fp8;
use pixelago_engine::{DType, Tensor};

/// An e4m3fn byte's value.
fn e4m3(b: u8) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
    if e == 0 {
        s * m / 8.0 * 2f64.powi(-6)
    } else {
        s * (1.0 + m / 8.0) * 2f64.powi(e - 7)
    }
}

/// The finite e4m3 bytes (not NaN).
fn finite() -> impl Iterator<Item = u8> {
    (0..=255u8).filter(|b| b & 0x7f != 0x7f)
}

/// The e4m3 byte nearest `v` (clamped to ±448), ties to an even mantissa.
fn nearest(v: f64) -> u8 {
    let v = v.clamp(-448.0, 448.0);
    let mut best = 0u8;
    for b in finite() {
        let (d, db) = ((e4m3(b) - v).abs(), (e4m3(best) - v).abs());
        if d < db || (d == db && b & 1 == 0 && best & 1 == 1) {
            best = b;
        }
    }
    best
}

#[test]
fn activations_round_to_the_nearest_e4m3() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(3);
    let scale = 0.25f32;
    let x: Vec<f32> = (0..4096)
        .map(|i| r.f32() * if i % 7 == 0 { 300.0 } else { 3.0 })
        .collect();
    let q = fp8::quantize_e4m3(&e, &Tensor::from_f32(&e.dev, [64, 64], &x).unwrap(), scale).unwrap();
    let got = q.to_bytes().unwrap();
    for (i, (&b, &v)) in got.iter().zip(&x).enumerate() {
        let want = nearest(v as f64 * (1.0 / scale as f64));
        // (zero's sign may differ: both are zero)
        assert!(
            b == want || e4m3(b) == e4m3(want),
            "x[{i}] = {v}: got {b:#x} ({}), want {want:#x} ({})",
            e4m3(b),
            e4m3(want)
        );
    }
}

#[test]
fn the_fp8_product_matches_f64() {
    let Some(e) = engine() else { return };
    if !sm_at_least(&e, 89, "an fp8 product") {
        return;
    }
    let mut r = Rng::new(5);
    let (n, m, k) = (37, 64, 256);
    let byte = |r: &mut Rng| loop {
        let b = (r.next_u64() >> 56) as u8;
        // (moderate values, as quantized activations and weights are)
        if b & 0x7f != 0x7f && (b >> 3) & 15 < 12 {
            break b;
        }
    };
    let xb: Vec<u8> = (0..n * k).map(|_| byte(&mut r)).collect();
    let wb: Vec<u8> = (0..m * k).map(|_| byte(&mut r)).collect();
    let xt = Tensor::from_bytes(&e.dev, DType::F8E4M3, [n, k], &xb).unwrap();
    let wt = Tensor::from_bytes(&e.dev, DType::F8E4M3, [m, k], &wb).unwrap();
    let alpha = 0.37f32;
    let got = fp8::matmul_fp8(&e, &xt, &wt, alpha).unwrap().to_f32().unwrap();
    let mut want = vec![0f64; n * m];
    for i in 0..n {
        for j in 0..m {
            want[i * m + j] = alpha as f64 * (0..k).map(|t| e4m3(xb[i * k + t]) * e4m3(wb[j * k + t])).sum::<f64>();
        }
    }
    let err = rel_l2(&got, &want);
    // (Ada adds these products up less exactly than Blackwell: 2.6e-4 from f64 on an RTX 4070)
    let sm = e.dev.arch().trim_start_matches("sm_").parse::<u32>().unwrap_or(0);
    let most = if sm >= 100 { 1e-6 } else { 1e-3 };
    assert!(err < most, "relative error {err}");
}

#[test]
fn e4m3_weights_expand_to_bf16_rounded_at_each_step() {
    let Some(e) = engine() else { return };
    let bytes: Vec<u8> = finite().collect();
    let w = Tensor::from_bytes(&e.dev, DType::F8E4M3, [bytes.len()], &bytes).unwrap();
    let scale = 0.0123f32;
    let got = fp8::e4m3_to_bf16(&e, &w, scale).unwrap().to_bytes().unwrap();
    let s = bf16::from_f32(scale).to_f32();
    for (k, &b) in bytes.iter().enumerate() {
        let want = bf16::from_f32(bf16::from_f64(e4m3(b)).to_f32() * s);
        let g = bf16::from_le_bytes([got[2 * k], got[2 * k + 1]]);
        assert_eq!(g.to_bits(), want.to_bits(), "byte {b:#x}");
    }
}

/// Plain block scales [rows, cols / 16] in cuBLAS's blocked layout.
fn to_blocked(s: &[u8], rows: usize, sc: usize) -> Vec<u8> {
    let (rb, cb) = (rows.div_ceil(128), sc.div_ceil(4));
    let mut out = vec![0u8; rb * cb * 512];
    for r in 0..rows {
        for c in 0..sc {
            let tile = (r / 128) * cb + c / 4;
            let (rr, cc) = (r % 128, c % 4);
            out[tile * 512 + (rr % 32) * 16 + (rr / 32) * 4 + cc] = s[r * sc + c];
        }
    }
    out
}

#[test]
fn nvfp4_weights_expand_to_bf16_rounded_at_each_step() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(9);
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let (rows, cols) = (200, 96);
    let sc = cols / 16;
    let packed: Vec<u8> = (0..rows * cols / 2).map(|_| (r.next_u64() >> 56) as u8).collect();
    let scales: Vec<u8> = (0..rows * sc)
        .map(|_| {
            loop {
                let b = (r.next_u64() >> 56) as u8 & 0x7f;
                if b != 0x7f {
                    break b;
                }
            }
        })
        .collect();
    let blocked = to_blocked(&scales, rows, sc);
    let pt = Tensor::from_bytes(&e.dev, DType::U8, [rows, cols / 2], &packed).unwrap();
    let st = Tensor::from_bytes(&e.dev, DType::F8E4M3, [blocked.len()], &blocked).unwrap();
    let global = 0.0071f32;
    let got = fp8::nvfp4_to_bf16(&e, &pt, &st, global).unwrap().to_bytes().unwrap();
    let g = bf16::from_f32(global).to_f32();
    for row in 0..rows {
        for c in 0..cols {
            let byte = packed[(row * cols + c) / 2];
            let nib = if c % 2 == 1 { byte & 15 } else { byte >> 4 };
            let s = bf16::from_f32(g * bf16::from_f64(e4m3(scales[row * sc + c / 16])).to_f32()).to_f32();
            let want = bf16::from_f32(E2M1[nib as usize] * s);
            let k = row * cols + c;
            let gv = bf16::from_le_bytes([got[2 * k], got[2 * k + 1]]);
            assert_eq!(gv.to_bits(), want.to_bits(), "({row}, {c})");
        }
    }
}

const E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The e2m1 code nearest `v` (|v| <= 6), ties to the even code, the sign kept (a negative value that rounds to zero is
/// -0: torch's _f32_to_floatx_unpacked).
fn e2m1_nearest(v: f64) -> u8 {
    let mut best = 0u8;
    for c in 0..8u8 {
        let (d, db) = (
            (E2M1[c as usize] - v.abs()).abs(),
            (E2M1[best as usize] - v.abs()).abs(),
        );
        if d < db || (d == db && c % 2 == 0) {
            best = c;
        }
    }
    if v < 0.0 { best | 8 } else { best }
}

/// NVFP4 quantization on the CPU: the packed values (high nibble first) and the plain block scales.
fn quantize_nvfp4_ref(x: &[f32], rows: usize, cols: usize, g: f32) -> (Vec<u8>, Vec<u8>) {
    let sc = cols / 16;
    let (mut q, mut s) = (vec![0u8; rows * cols / 2], vec![0u8; rows * sc]);
    for r in 0..rows {
        for b in 0..sc {
            let blk = &x[r * cols + b * 16..r * cols + b * 16 + 16];
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s8 = nearest((amax / 6.0 / g).min(448.0) as f64);
            s[r * sc + b] = s8;
            let total = g * e4m3(s8) as f32;
            for (j, v) in blk.iter().enumerate() {
                let d = if total == 0.0 {
                    0.0
                } else {
                    (v / total).clamp(-6.0, 6.0)
                };
                let code = e2m1_nearest(d as f64);
                let at = (r * cols + b * 16 + j) / 2;
                q[at] |= if j % 2 == 0 { code << 4 } else { code };
            }
        }
    }
    (q, s)
}

#[test]
fn nvfp4_activations_quantize_as_the_cpu_does() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(11);
    let (rows, cols) = (150, 96);
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| r.f32() * if i % 37 == 0 { 40.0 } else { 2.0 } * if i / 16 % 9 == 0 { 0.0 } else { 1.0 })
        .collect();
    let g = 0.013f32;
    let (q, s) = fp8::quantize_nvfp4(&e, &Tensor::from_f32(&e.dev, [rows, cols], &x).unwrap(), g).unwrap();
    let (wq, ws) = quantize_nvfp4_ref(&x, rows, cols, g);
    assert_eq!(q.to_bytes().unwrap(), wq, "the values");
    assert_eq!(
        s.to_bytes().unwrap(),
        to_blocked(&ws, rows, cols / 16),
        "the block scales (blocked, padding zero)"
    );
}

#[test]
fn the_nvfp4_product_matches_f64() {
    let Some(e) = engine() else { return };
    if !sm_at_least(&e, 100, "an NVFP4 product") {
        return;
    }
    let mut r = Rng::new(13);
    let (n, m, k) = (37, 128, 256);
    let g = 0.02f32;
    let x: Vec<f32> = r.vec_f32(n * k);
    let w: Vec<f32> = r.vec_f32(m * k).iter().map(|v| v * 3.0).collect();
    let xq = fp8::quantize_nvfp4(&e, &Tensor::from_f32(&e.dev, [n, k], &x).unwrap(), g).unwrap();
    let wq = fp8::quantize_nvfp4(&e, &Tensor::from_f32(&e.dev, [m, k], &w).unwrap(), 2.0 * g).unwrap();
    let alpha = g * 2.0 * g;
    let got = fp8::matmul_nvfp4(&e, &xq, &wq.0, &wq.1, alpha)
        .unwrap()
        .to_f32()
        .unwrap();
    // the operands' values, decoded on the CPU
    let decode = |rows: usize, gs: f32, data: &[f32]| -> Vec<f64> {
        let (q, s) = quantize_nvfp4_ref(data, rows, k, gs);
        (0..rows * k)
            .map(|i| {
                let byte = q[i / 2];
                let nib = if i % 2 == 1 { byte & 15 } else { byte >> 4 };
                E2M1[nib as usize] * e4m3(s[i / 16])
            })
            .collect()
    };
    let (xd, wd) = (decode(n, g, &x), decode(m, 2.0 * g, &w));
    let mut want = vec![0f64; n * m];
    for i in 0..n {
        for j in 0..m {
            want[i * m + j] = alpha as f64 * (0..k).map(|t| xd[i * k + t] * wd[j * k + t]).sum::<f64>();
        }
    }
    let err = rel_l2(&got, &want);
    assert!(err < 1e-6, "relative error {err}");
}

/// NVFP4's block scales are read by the weight's size, wherever cuBLAS's blocked layout puts each: a scale tensor
/// with fewer than the weight has is refused, by the dequantizing kernel and by the product alike.
#[test]
fn nvfp4_block_scales_must_cover_the_weight() {
    let Some(e) = engine() else { return };
    let (m, k) = (130, 256);
    assert_eq!(fp8::nvfp4_scales(m, k), Some(256 * 16));
    assert_eq!(fp8::nvfp4_scales(128, 64), Some(128 * 4));
    assert_eq!(fp8::nvfp4_scales(usize::MAX, 64), None);
    let w = fp8::quantize_nvfp4(&e, &Tensor::zeros(&e.dev, DType::F32, [m, k]).unwrap(), 1.0).unwrap();
    assert!(fp8::nvfp4_to_bf16(&e, &w.0, &w.1, 1.0).is_ok());
    // (the scales of a weight of 128 rows: one tile of rows short)
    let short = Tensor::zeros(&e.dev, DType::F8E4M3, [128, 16]).unwrap();
    assert!(fp8::nvfp4_to_bf16(&e, &w.0, &short, 1.0).is_err());
    let bytes = Tensor::zeros(&e.dev, DType::U8, [256, 16]).unwrap();
    assert!(
        fp8::nvfp4_to_bf16(&e, &w.0, &bytes, 1.0).is_err(),
        "scales of another dtype"
    );
    if !sm_at_least(&e, 100, "an NVFP4 product") {
        return;
    }
    let x = fp8::quantize_nvfp4(&e, &Tensor::zeros(&e.dev, DType::F32, [5, k]).unwrap(), 1.0).unwrap();
    assert!(fp8::matmul_nvfp4(&e, &x, &w.0, &w.1, 1.0).is_ok());
    assert!(fp8::matmul_nvfp4(&e, &x, &w.0, &short, 1.0).is_err());
    let short_x = (x.0.clone(), Tensor::zeros(&e.dev, DType::F8E4M3, [64, 16]).unwrap());
    assert!(fp8::matmul_nvfp4(&e, &short_x, &w.0, &w.1, 1.0).is_err());
}
