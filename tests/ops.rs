//! Each op against a CPU reference in f64 on random inputs, within a stated tolerance.

mod common;
use common::*;

use half::{bf16, f16};
use pixelago_engine::ops::{self, AttnOpts, OutLayout, Precision};
use pixelago_engine::{DType, Error, Tensor};

/// C = X . W^T in f64
fn matmul_ref(x: &[f64], w: &[f64], n: usize, m: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            c[i * m + j] = (0..k).map(|t| x[i * k + t] * w[j * k + t]).sum();
        }
    }
    c
}

#[test]
fn matmul_int8_is_exact() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(1);
    let (n, m, k) = (37, 52, 96);
    let x: Vec<i8> = (0..n * k).map(|_| r.i8()).collect();
    let w: Vec<i8> = (0..m * k).map(|_| r.i8()).collect();
    let xt = Tensor::from_bytes(&e.dev, DType::I8, [n, k], bytemuck(&x)).unwrap();
    let wt = Tensor::from_bytes(&e.dev, DType::I8, [m, k], bytemuck(&w)).unwrap();
    let got = ops::matmul(&e, &xt, &wt, Precision::F32).unwrap().to_i32().unwrap();
    for i in 0..n {
        for j in 0..m {
            let want: i32 = (0..k).map(|t| x[i * k + t] as i32 * w[j * k + t] as i32).sum();
            assert_eq!(got[i * m + j], want, "at ({i}, {j})");
        }
    }
}

#[test]
fn matmul_f32_tf32_bf16_f16() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(2);
    let (n, m, k) = (45, 70, 300);
    let x = r.vec_f32(n * k);
    let w = r.vec_f32(m * k);
    let to64 = |v: &[f32]| v.iter().map(|a| *a as f64).collect::<Vec<_>>();
    let want = matmul_ref(&to64(&x), &to64(&w), n, m, k);
    let xt = Tensor::from_f32(&e.dev, [n, k], &x).unwrap();
    let wt = Tensor::from_f32(&e.dev, [m, k], &w).unwrap();
    let f32r = ops::matmul(&e, &xt, &wt, Precision::F32).unwrap().to_f32().unwrap();
    assert!(rel_l2(&f32r, &want) < 1e-6, "F32: {}", rel_l2(&f32r, &want));
    let tf = ops::matmul(&e, &xt, &wt, Precision::Tf32).unwrap().to_f32().unwrap();
    let err = rel_l2(&tf, &want);
    assert!(
        err < 2e-3 && err > 1e-6,
        "TF32 error {err} (should be TF32-sized, not exact)"
    );

    // BF16 and F16: the reference uses the rounded inputs, so only the accumulation differs
    let xb: Vec<bf16> = x.iter().map(|v| bf16::from_f32(*v)).collect();
    let wb: Vec<bf16> = w.iter().map(|v| bf16::from_f32(*v)).collect();
    let want_b = matmul_ref(
        &xb.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
        &wb.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
        n,
        m,
        k,
    );
    let xbt = Tensor::from_bytes(&e.dev, DType::BF16, [n, k], bytemuck(&xb)).unwrap();
    let wbt = Tensor::from_bytes(&e.dev, DType::BF16, [m, k], bytemuck(&wb)).unwrap();
    let got_b = ops::matmul(&e, &xbt, &wbt, Precision::F32).unwrap().to_f32().unwrap();
    assert!(rel_l2(&got_b, &want_b) < 1e-6, "BF16: {}", rel_l2(&got_b, &want_b));

    let xh: Vec<f16> = x.iter().map(|v| f16::from_f32(*v)).collect();
    let wh: Vec<f16> = w.iter().map(|v| f16::from_f32(*v)).collect();
    let want_h = matmul_ref(
        &xh.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
        &wh.iter().map(|v| v.to_f64()).collect::<Vec<_>>(),
        n,
        m,
        k,
    );
    let xht = Tensor::from_bytes(&e.dev, DType::F16, [n, k], bytemuck(&xh)).unwrap();
    let wht = Tensor::from_bytes(&e.dev, DType::F16, [m, k], bytemuck(&wh)).unwrap();
    let got_h = ops::matmul(&e, &xht, &wht, Precision::F32).unwrap().to_f32().unwrap();
    assert!(rel_l2(&got_h, &want_h) < 1e-6, "F16: {}", rel_l2(&got_h, &want_h));
}

#[test]
fn matmul_refuses_bad_shapes() {
    let Some(e) = engine() else { return };
    let x = Tensor::zeros(&e.dev, DType::F32, [4, 8]).unwrap();
    let w = Tensor::zeros(&e.dev, DType::F32, [5, 9]).unwrap();
    assert!(matches!(ops::matmul(&e, &x, &w, Precision::F32), Err(Error::Shape(_))));
    let wb = Tensor::zeros(&e.dev, DType::BF16, [5, 8]).unwrap();
    assert!(matches!(ops::matmul(&e, &x, &wb, Precision::F32), Err(Error::Shape(_))));
    let xi = Tensor::zeros(&e.dev, DType::I8, [4, 6]).unwrap();
    let wi = Tensor::zeros(&e.dev, DType::I8, [5, 6]).unwrap();
    assert!(
        matches!(ops::matmul(&e, &xi, &wi, Precision::F32), Err(Error::Shape(_))),
        "k not a multiple of 4"
    );
    let xi = Tensor::zeros(&e.dev, DType::I8, [4, 8]).unwrap();
    let wi = Tensor::zeros(&e.dev, DType::I8, [5, 8]).unwrap();
    assert!(
        matches!(ops::matmul(&e, &xi, &wi, Precision::F32), Err(Error::Shape(_))),
        "m not a multiple of 4"
    );
}

#[allow(clippy::too_many_arguments)]
/// attention in f64: q [heads, n, hd], k and v [heads / gq, n, hd]; output [n, heads * hd]
fn attn_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    n: usize,
    hd: usize,
    gq: usize,
    causal: bool,
    scale: f64,
) -> Vec<f64> {
    let mut o = vec![0.0; n * heads * hd];
    for h in 0..heads {
        let kh = h / gq;
        for r in 0..n {
            let last = if causal { r + 1 } else { n };
            let s: Vec<f64> = (0..last)
                .map(|t| {
                    scale
                        * (0..hd)
                            .map(|d| q[(h * n + r) * hd + d] as f64 * k[(kh * n + t) * hd + d] as f64)
                            .sum::<f64>()
                })
                .collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = p.iter().sum();
            for d in 0..hd {
                o[r * heads * hd + h * hd + d] =
                    (0..last).map(|t| p[t] * v[(kh * n + t) * hd + d] as f64).sum::<f64>() / z;
            }
        }
    }
    o
}

#[test]
fn attention_paths_match_reference() {
    let Some(e) = engine() else { return };
    // (heads, n, hd, gq, causal, int8, int8_pv, tolerance): the fast hd-128 path, the int8 S path, the all-int8 path
    // (also grouped), the general kernel with hd 64, causal and grouped-query attention; n is not a multiple of the
    // 64-key or 128-row tiles
    let cases = [
        (4, 300, 128, 1, false, false, false, 3e-3),
        (4, 300, 128, 2, false, false, false, 3e-3),
        (4, 300, 128, 1, false, true, false, 3e-2),
        (4, 300, 128, 1, false, false, true, 4e-2),
        (4, 1000, 128, 2, false, false, true, 4e-2),
        (4, 300, 128, 1, true, false, false, 3e-3),
        (6, 200, 64, 3, false, false, false, 3e-3),
        (2, 129, 64, 1, true, false, false, 3e-3),
    ];
    let mut r = Rng::new(3);
    for (heads, n, hd, gq, causal, int8, int8_pv, tol) in cases {
        let q = r.vec_f32(heads * n * hd);
        let k = r.vec_f32(heads / gq * n * hd);
        let v = r.vec_f32(heads / gq * n * hd);
        let scale = 1.0 / (hd as f32).sqrt() * 4.0; // sharper than random data's default, so the softmax matters
        let want = attn_ref(&q, &k, &v, heads, n, hd, gq, causal, scale as f64);
        let qt = Tensor::from_f32(&e.dev, [heads, n, hd], &q).unwrap();
        let kt = Tensor::from_f32(&e.dev, [heads / gq, n, hd], &k).unwrap();
        let vt = Tensor::from_f32(&e.dev, [heads / gq, n, hd], &v).unwrap();
        let o = ops::attention(
            &e,
            &qt,
            &kt,
            &vt,
            AttnOpts {
                scale,
                kv_group: gq,
                causal,
                int8,
                int8_pv,
                keys: None,
            },
        )
        .unwrap();
        let err = rel_l2(&o.to_f32().unwrap(), &want);
        eprintln!("heads {heads} n {n} gq {gq} int8 {int8} int8_pv {int8_pv}: error {err:.2e}");
        assert!(
            err < tol,
            "heads {heads} n {n} hd {hd} gq {gq} causal {causal} int8 {int8} int8_pv {int8_pv}: error {err}"
        );
    }
}

#[test]
fn attention_grouped_output_layout() {
    // two groups of two heads, each group's [n, 2 * hd] block at its own offset, with padding between groups
    let Some(e) = engine() else { return };
    let mut r = Rng::new(4);
    let (heads, n, hd) = (4, 70, 64);
    let q = r.vec_f32(heads * n * hd);
    let k = r.vec_f32(heads * n * hd);
    let v = r.vec_f32(heads * n * hd);
    let want = attn_ref(&q, &k, &v, heads, n, hd, 1, false, 0.125);
    let layout = OutLayout {
        row_stride: 2 * hd,
        col_offset: 0,
        heads_per_group: 2,
        group_stride: n * 2 * hd + 16,
    };
    let o = Tensor::zeros(&e.dev, DType::F32, [2 * (n * 2 * hd + 16)]).unwrap();
    let qt = Tensor::from_f32(&e.dev, [heads, n, hd], &q).unwrap();
    let kt = Tensor::from_f32(&e.dev, [heads, n, hd], &k).unwrap();
    let vt = Tensor::from_f32(&e.dev, [heads, n, hd], &v).unwrap();
    ops::attention_into(
        &e,
        &qt,
        &kt,
        &vt,
        &o,
        layout,
        AttnOpts {
            scale: 0.125,
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        },
    )
    .unwrap();
    let got = o.to_f32().unwrap();
    let mut got_rows = vec![0f32; n * heads * hd];
    for h in 0..heads {
        for row in 0..n {
            for d in 0..hd {
                got_rows[row * heads * hd + h * hd + d] =
                    got[(h / 2) * layout.group_stride + row * layout.row_stride + (h % 2) * hd + d];
            }
        }
    }
    assert!(rel_l2(&got_rows, &want) < 3e-3);
    // the padding between groups is untouched
    assert!(got[n * 2 * hd..n * 2 * hd + 16].iter().all(|x| *x == 0.0));
}

#[test]
fn elementwise_ops() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(5);
    let (rows, d) = (33, 1000);
    let a = r.vec_f32(rows * d);
    let b = r.vec_f32(rows * d);
    let w = r.vec_f32(d);
    let at = Tensor::from_f32(&e.dev, [rows, d], &a).unwrap();
    let bt = Tensor::from_f32(&e.dev, [rows, d], &b).unwrap();
    let wt = Tensor::from_f32(&e.dev, [d], &w).unwrap();
    let sum = ops::add(&e, &at, &bt).unwrap().to_f32().unwrap();
    let prod = ops::mul(&e, &at, &bt).unwrap().to_f32().unwrap();
    for i in 0..a.len() {
        assert_eq!(sum[i], a[i] + b[i]);
        assert_eq!(prod[i], a[i] * b[i]);
    }
    let s = ops::silu(&e, &at).unwrap().to_f32().unwrap();
    let want: Vec<f64> = a.iter().map(|x| *x as f64 / (1.0 + (-*x as f64).exp())).collect();
    assert!(max_rel(&s, &want, 1e-6) < 1e-5);
    let n = ops::rms_norm(&e, &at, Some(&wt), 1e-6).unwrap().to_f32().unwrap();
    let mut want = vec![0.0; a.len()];
    for row in 0..rows {
        let x = &a[row * d..(row + 1) * d];
        let ms: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / d as f64;
        let rr = 1.0 / (ms + 1e-6).sqrt();
        for i in 0..d {
            want[row * d + i] = x[i] as f64 * rr * w[i] as f64;
        }
    }
    assert!(max_rel(&n, &want, 1e-6) < 1e-5);
    assert!(matches!(ops::add(&e, &at, &wt), Err(Error::Shape(_))));
}

#[test]
fn casts_round_to_nearest_even() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(6);
    let a: Vec<f32> = (0..10_000).map(|_| r.f32() * 1000.0).collect();
    let at = Tensor::from_f32(&e.dev, [a.len()], &a).unwrap();
    let b = ops::cast(&e, &at, DType::BF16).unwrap();
    let want: Vec<u8> = a.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect();
    assert_eq!(b.to_bytes().unwrap(), want);
    let back = ops::cast(&e, &b, DType::F32).unwrap().to_f32().unwrap();
    for (x, y) in a.iter().zip(&back) {
        assert_eq!(bf16::from_f32(*x).to_f32(), *y);
    }
    let h = ops::cast(&e, &at, DType::F16).unwrap();
    let want: Vec<u8> = a.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
    assert_eq!(h.to_bytes().unwrap(), want);
}

fn bytemuck<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// conv2d in f64: [cin, h, w] * [cout, cin, k, k] + b, padding k / 2
#[allow(clippy::too_many_arguments)]
fn conv_ref(x: &[f32], w: &[f32], b: &[f32], cin: usize, cout: usize, h: usize, wd: usize, k: usize) -> Vec<f64> {
    let p = (k / 2) as isize;
    let mut o = vec![0.0f64; cout * h * wd];
    for oc in 0..cout {
        for y in 0..h {
            for xx in 0..wd {
                let mut s = b[oc] as f64;
                for ic in 0..cin {
                    for ky in 0..k {
                        for kx in 0..k {
                            let (yy, xi) = (y as isize + ky as isize - p, xx as isize + kx as isize - p);
                            if yy >= 0 && yy < h as isize && xi >= 0 && xi < wd as isize {
                                s += w[((oc * cin + ic) * k + ky) * k + kx] as f64
                                    * x[(ic * h + yy as usize) * wd + xi as usize] as f64;
                            }
                        }
                    }
                }
                o[(oc * h + y) * wd + xx] = s;
            }
        }
    }
    o
}

#[test]
fn conv2d_1x1_and_3x3() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(31);
    // odd sizes, and a 3x3 large enough to need several im2col chunks would be too slow on the CPU: one chunk here
    for (cin, cout, h, w, k) in [
        (5, 7, 9, 11, 3),
        (16, 12, 13, 6, 1),
        (3, 4, 1, 1, 3),
        (24, 8, 17, 19, 3),
    ] {
        let x = r.vec_f32(cin * h * w);
        let wt = r.vec_f32(cout * cin * k * k);
        let b = r.vec_f32(cout);
        let want = conv_ref(&x, &wt, &b, cin, cout, h, w, k);
        let xt = Tensor::from_f32(&e.dev, [cin, h, w], &x).unwrap();
        let wtt = Tensor::from_f32(&e.dev, [cout, cin, k, k], &wt).unwrap();
        let bt = Tensor::from_f32(&e.dev, [cout], &b).unwrap();
        let got = ops::conv2d(&e, &xt, &wtt, Some(&bt), false).unwrap().to_f32().unwrap();
        assert!(
            rel_l2(&got, &want) < 1e-6,
            "{cin}->{cout} {h}x{w} k{k}: {}",
            rel_l2(&got, &want)
        );
        // the same in many im2col chunks, the last one short
        let k9 = cin * k * k;
        let chunked = ops::conv2d_scratch(&e, &xt, &wtt, Some(&bt), false, k9 * 7)
            .unwrap()
            .to_f32()
            .unwrap();
        assert!(
            rel_l2(&chunked, &want) < 1e-6,
            "chunked {cin}->{cout} {h}x{w} k{k}: {}",
            rel_l2(&chunked, &want)
        );
    }
}

#[test]
fn group_norm_silu_and_upsample() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(32);
    let (c, h, w, g) = (12, 7, 5, 4);
    let x: Vec<f32> = r.vec_f32(c * h * w).iter().map(|v| v * 3.0 + 1.5).collect();
    let gamma = r.vec_f32(c);
    let beta = r.vec_f32(c);
    let xt = Tensor::from_f32(&e.dev, [c, h, w], &x).unwrap();
    let (gt, bt) = (
        Tensor::from_f32(&e.dev, [c], &gamma).unwrap(),
        Tensor::from_f32(&e.dev, [c], &beta).unwrap(),
    );
    for silu in [false, true] {
        let got = ops::group_norm(&e, &xt, g, &gt, &bt, 1e-6, silu)
            .unwrap()
            .to_f32()
            .unwrap();
        let cpg = c / g;
        let mut want = vec![0.0f64; c * h * w];
        for gi in 0..g {
            let s = &x[gi * cpg * h * w..(gi + 1) * cpg * h * w];
            let n = s.len() as f64;
            let mean = s.iter().map(|v| *v as f64).sum::<f64>() / n;
            let var = s.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / n;
            for (i, v) in s.iter().enumerate() {
                let ch = gi * cpg + i / (h * w);
                let mut y = (*v as f64 - mean) / (var + 1e-6).sqrt() * gamma[ch] as f64 + beta[ch] as f64;
                if silu {
                    y /= 1.0 + (-y).exp();
                }
                want[gi * cpg * h * w + i] = y;
            }
        }
        assert!(rel_l2(&got, &want) < 1e-6, "silu {silu}: {}", rel_l2(&got, &want));
    }
    let up = ops::upsample2(&e, &xt).unwrap().to_f32().unwrap();
    for ch in 0..c {
        for y in 0..2 * h {
            for xx in 0..2 * w {
                assert_eq!(up[(ch * 2 * h + y) * 2 * w + xx], x[(ch * h + y / 2) * w + xx / 2]);
            }
        }
    }
}

#[test]
fn upsample2_past_the_grid_cap() {
    // 140M outputs: more than one pass of the capped grid (65,535 * 8 blocks of 256 threads = 134M)
    let Some(e) = engine() else { return };
    let (c, h, w) = (35, 1000, 1000);
    let x: Vec<f32> = (0..c * h * w).map(|i| (i % 9973) as f32).collect();
    let xt = Tensor::from_f32(&e.dev, [c, h, w], &x).unwrap();
    let up = ops::upsample2(&e, &xt).unwrap().to_f32().unwrap();
    let last = up.len() - 1;
    for i in [0, 134_217_728, 138_000_000, last] {
        let (ch, rest) = (i / (4 * h * w), i % (4 * h * w));
        let (y, xx) = (rest / (2 * w), rest % (2 * w));
        assert_eq!(up[i], x[(ch * h + y / 2) * w + xx / 2], "at {i}");
    }
    let wrong = (0..up.len())
        .filter(|&i| {
            let (ch, rest) = (i / (4 * h * w), i % (4 * h * w));
            up[i] != x[(ch * h + rest / (2 * w) / 2) * w + rest % (2 * w) / 2]
        })
        .count();
    assert_eq!(wrong, 0);
}

#[test]
fn conv2d_stride2_and_patch2() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(33);
    let (cin, cout, h, w) = (5, 6, 10, 14);
    let x = r.vec_f32(cin * h * w);
    let wt = r.vec_f32(cout * cin * 9);
    let b = r.vec_f32(cout);
    // stride 2, padding 1 on the right and bottom only
    let (ho, wo) = (h / 2, w / 2);
    let mut want = vec![0f64; cout * ho * wo];
    for oc in 0..cout {
        for oy in 0..ho {
            for ox in 0..wo {
                let mut s = b[oc] as f64;
                for ic in 0..cin {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (y, xx) = (2 * oy + ky, 2 * ox + kx);
                            if y < h && xx < w {
                                s += wt[((oc * cin + ic) * 3 + ky) * 3 + kx] as f64 * x[(ic * h + y) * w + xx] as f64;
                            }
                        }
                    }
                }
                want[(oc * ho + oy) * wo + ox] = s;
            }
        }
    }
    let xt = Tensor::from_f32(&e.dev, [cin, h, w], &x).unwrap();
    let got = ops::conv2d_s2(
        &e,
        &xt,
        &Tensor::from_f32(&e.dev, [cout, cin, 3, 3], &wt).unwrap(),
        Some(&Tensor::from_f32(&e.dev, [cout], &b).unwrap()),
        false,
    )
    .unwrap()
    .to_f32()
    .unwrap();
    assert!(rel_l2(&got, &want) < 1e-6, "stride 2: {}", rel_l2(&got, &want));
    // patch2 then unpatch2 is the identity
    let back = ops::unpatch2(&e, &ops::patch2(&e, &xt).unwrap())
        .unwrap()
        .to_f32()
        .unwrap();
    assert_eq!(back, x);
}

#[test]
fn attention_more_keys_than_queries() {
    // the all-int8 path with references: nq query rows attend over nk >= nq keys
    let Some(e) = engine() else { return };
    let mut r = Rng::new(34);
    let (heads, nq, nk, hd) = (4, 200, 450, 128);
    let q = r.vec_f32(heads * nq * hd);
    let k = r.vec_f32(heads * nk * hd);
    let v = r.vec_f32(heads * nk * hd);
    let scale = 1.0 / (hd as f64).sqrt() * 4.0;
    let mut want = vec![0f64; nq * heads * hd];
    for h in 0..heads {
        for i in 0..nq {
            let s: Vec<f64> = (0..nk)
                .map(|j| {
                    (0..hd)
                        .map(|c| q[(h * nq + i) * hd + c] as f64 * k[(h * nk + j) * hd + c] as f64)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = s.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = p.iter().sum();
            for c in 0..hd {
                want[i * heads * hd + h * hd + c] =
                    (0..nk).map(|j| p[j] * v[(h * nk + j) * hd + c] as f64).sum::<f64>() / z;
            }
        }
    }
    let o = ops::attention(
        &e,
        &Tensor::from_f32(&e.dev, [heads, nq, hd], &q).unwrap(),
        &Tensor::from_f32(&e.dev, [heads, nk, hd], &k).unwrap(),
        &Tensor::from_f32(&e.dev, [heads, nk, hd], &v).unwrap(),
        AttnOpts {
            scale: scale as f32,
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: true,
            keys: None,
        },
    )
    .unwrap();
    let err = rel_l2(&o.to_f32().unwrap(), &want);
    assert!(err < 4e-2, "error {err}");
}

/// MOSS-Image's latent preview: FLUX.2 latents' RGB factors on the denoised estimate, 128 channels unpacked to 32 at
/// twice the size, against a CPU version.
#[test]
#[allow(clippy::needless_range_loop)] // indices as the formula has them
fn moss_preview_matches_the_rgb_factor_formula() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(7);
    let (h, w, cfg, sigma) = (3usize, 5usize, 2.5f32, 0.6f32);
    let n = 128 * h * w;
    let (x, vc, vu) = (r.vec_f32(n), r.vec_f32(n), r.vec_f32(n));
    let t = |v: &[f32]| Tensor::from_f32(&e.dev, [128, h, w], v).unwrap();
    let (xt, ct, ut) = (t(&x), t(&vc), t(&vu));
    let p = pixelago_engine::models::moss::sampler::preview(&e, &xt, &ct, Some(&ut), cfg, sigma).unwrap();
    assert_eq!((p.w as usize, p.h as usize, p.rgb.len()), (2 * w, 2 * h, 12 * h * w));
    let f: serde_json::Value = serde_json::from_str(include_str!("data/flux2_latent_rgb.json")).unwrap();
    let fac: Vec<Vec<f64>> = serde_json::from_value(f["factors"].clone()).unwrap();
    let bias: Vec<f64> = serde_json::from_value(f["bias"].clone()).unwrap();
    for py in 0..2 * h {
        for px in 0..2 * w {
            for k in 0..3 {
                let mut v = bias[k];
                for c in 0..32 {
                    // reshape(32, 2, 2, h, w).permute(0, 3, 1, 4, 2): channel c * 4 + i * 2 + j is pixel (2y + i, 2x + j)
                    let i = ((c * 4 + (py % 2) * 2 + px % 2) * h + py / 2) * w + px / 2;
                    let g = vu[i] as f64 + cfg as f64 * (vc[i] as f64 - vu[i] as f64);
                    v += (x[i] as f64 - sigma as f64 * g) * fac[c][k];
                }
                let want = (((v + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0) as i32;
                let got = p.rgb[(py * 2 * w + px) * 3 + k] as i32;
                assert!(
                    (got - want).abs() <= 1,
                    "pixel ({py}, {px}) channel {k}: {got} vs {want}"
                );
            }
        }
    }
}

/// Attention over only the first `keys` keys (a padded prompt: the padding masked), causal or not: as the reference
/// over those keys, every query row included (a padding row attends to the prompt only).
#[test]
fn attention_masks_keys_past_the_limit() {
    let Some(e) = engine() else { return };
    let mut r = Rng::new(21);
    let (heads, n, hd, gq, keys) = (4, 300, 128, 2, 117);
    let q = r.vec_f32(heads * n * hd);
    let k = r.vec_f32(heads / gq * n * hd);
    let v = r.vec_f32(heads / gq * n * hd);
    let (qt, kt, vt) = (
        Tensor::from_f32(&e.dev, [heads, n, hd], &q).unwrap(),
        Tensor::from_f32(&e.dev, [heads / gq, n, hd], &k).unwrap(),
        Tensor::from_f32(&e.dev, [heads / gq, n, hd], &v).unwrap(),
    );
    let scale = 1.0 / (hd as f64).sqrt();
    for causal in [true, false] {
        let o = ops::attention(
            &e,
            &qt,
            &kt,
            &vt,
            AttnOpts {
                scale: scale as f32,
                kv_group: gq,
                causal,
                int8: false,
                int8_pv: false,
                keys: Some(keys),
            },
        )
        .unwrap()
        .to_f32()
        .unwrap();
        // the reference: each row over keys t < keys (and t <= row when causal)
        let mut want = vec![0f64; n * heads * hd];
        for h in 0..heads {
            let kh = h / gq;
            for row in 0..n {
                let last = if causal { (row + 1).min(keys) } else { keys };
                let s: Vec<f64> = (0..last)
                    .map(|t| {
                        scale
                            * (0..hd)
                                .map(|d| q[(h * n + row) * hd + d] as f64 * k[(kh * n + t) * hd + d] as f64)
                                .sum::<f64>()
                    })
                    .collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = p.iter().sum();
                for d in 0..hd {
                    want[row * heads * hd + h * hd + d] =
                        (0..last).map(|t| p[t] * v[(kh * n + t) * hd + d] as f64).sum::<f64>() / z;
                }
            }
        }
        let err = rel_l2(&o, &want);
        assert!(err < 3e-3, "causal {causal}: error {err:.2e}");
    }
}

#[test]
fn a_slice_along_the_first_dimension_is_a_view() {
    let Some(e) = engine() else { return };
    let x: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let t = Tensor::from_f32(&e.dev, [4, 3, 2], &x).unwrap();
    let s = t.slice0(1, 2).unwrap();
    assert_eq!(s.shape.0, vec![2, 3, 2]);
    assert_eq!(s.to_f32().unwrap(), x[6..18].to_vec());
    // a slice of a slice, and writing through it: the parent sees the write
    let s2 = s.slice0(1, 1).unwrap();
    assert_eq!(s2.to_f32().unwrap(), x[12..18].to_vec());
    pixelago_engine::ops::copy_cols(
        &e,
        &Tensor::from_f32(&e.dev, [3, 2], &[-1.0; 6]).unwrap(),
        &s2.reshape([3, 2]).unwrap(),
        0,
    )
    .unwrap();
    let all = t.to_f32().unwrap();
    assert_eq!(&all[12..18], &[-1.0; 6]);
    assert_eq!(&all[..12], &x[..12]);
    assert_eq!(&all[18..], &x[18..]);
    assert!(t.slice0(3, 2).is_err());
}

/// An op refuses a side tensor that is not the size (or the dtype) its kernel reads it at, before the kernel runs: a
/// bias for other channels, a scale of another dtype, a slice or a column range past the end.
#[test]
fn an_op_refuses_what_its_kernel_would_read_past() {
    let Some(e) = engine() else { return };
    let f32s = |shape: &[usize]| Tensor::zeros(&e.dev, DType::F32, shape.to_vec()).unwrap();
    let (x, w) = (f32s(&[4, 8, 8]), f32s(&[6, 4, 3, 3]));
    assert!(ops::conv2d_s2(&e, &x, &w, Some(&f32s(&[6])), false).is_ok());
    for bias in [f32s(&[5]), f32s(&[7]), Tensor::zeros(&e.dev, DType::BF16, [6]).unwrap()] {
        let r = ops::conv2d_s2(&e, &x, &w, Some(&bias), false);
        assert!(
            matches!(r, Err(Error::Shape(_))),
            "a bias of {:?} {:?}",
            bias.dt,
            bias.shape
        );
    }
    assert!(ops::conv2d_s2(&e, &f32s(&[4, 0, 8]), &w, None, false).is_err());
    assert!(ops::scale_shift_ch(&e, &x, &f32s(&[4]), &f32s(&[4])).is_ok());
    let half = Tensor::zeros(&e.dev, DType::BF16, [4]).unwrap();
    assert!(ops::scale_shift_ch(&e, &x, &half, &f32s(&[4])).is_err());
    assert!(ops::scale_shift_ch(&e, &x, &f32s(&[4]), &half).is_err());
    assert!(ops::scale_shift_ch(&e, &x, &f32s(&[3]), &f32s(&[4])).is_err());
    // sizes that wrap when added or multiplied are past the end, not inside it
    let rows = f32s(&[4, 8]);
    assert!(rows.slice0(1, 3).is_ok());
    assert!(rows.slice0(2, usize::MAX).is_err());
    assert!(ops::softmax_rows(&e, &rows, 4, 8, 1.0).is_ok());
    assert!(ops::softmax_rows(&e, &rows, usize::MAX / 2 + 1, 2, 1.0).is_err());
    assert!(ops::copy_cols(&e, &f32s(&[4, 2]), &rows, 6).is_ok());
    assert!(ops::copy_cols(&e, &f32s(&[4, 2]), &rows, usize::MAX).is_err());
}
