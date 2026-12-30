//! Scaling pictures and latents (Upscale image, Upscale latent): planes of F32 values resampled as PyTorch's
//! `interpolate` does without antialiasing (nearest-exact, bilinear and bicubic sampling at pixel centres, area the
//! mean over each output pixel's span), a horizontal pass then a vertical one; bislerp for latents (each cell's
//! channels blended spherically, along the rows then the columns); and the rules for the size asked for and for
//! cropping to its shape first. Lanczos, for pictures, is `crate::resize`'s (Pillow's, on 8-bit values).

/// How a node scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// the nearest pixel, by its centre
    Nearest,
    Bilinear,
    /// the mean of the pixels each output pixel covers
    Area,
    /// Keys' cubic, a = -0.75, the edge pixels repeated
    Bicubic,
    /// Pillow's Lanczos-3 (pictures only)
    Lanczos,
    /// bilinear positions, each cell's channels blended spherically (latents only)
    Bislerp,
}

/// Upscale image's methods, in its order.
pub const IMAGE_METHODS: [(&str, Method); 5] = [
    ("nearest-exact", Method::Nearest),
    ("bilinear", Method::Bilinear),
    ("area", Method::Area),
    ("bicubic", Method::Bicubic),
    ("lanczos", Method::Lanczos),
];

/// Upscale latent's methods, in its order.
pub const LATENT_METHODS: [(&str, Method); 5] = [
    ("nearest-exact", Method::Nearest),
    ("bilinear", Method::Bilinear),
    ("area", Method::Area),
    ("bicubic", Method::Bicubic),
    ("bislerp", Method::Bislerp),
];

/// Python's round (halves to even) of a non-negative value.
fn round(v: f64) -> usize {
    v.round_ties_even().max(0.0) as usize
}

/// The size a picture of `w` x `h` scaled by `by` takes (each side rounded, halves to even).
pub fn size_by(w: usize, h: usize, by: f64) -> (usize, usize) {
    (round(w as f64 * by), round(h as f64 * by))
}

/// The size asked for as `want_w` x `want_h` for a picture of `w` x `h`: a side of 0 follows the other's scale (at
/// least `min`); None when both are 0 (the picture kept as it is).
pub fn size_to(w: usize, h: usize, want_w: usize, want_h: usize, min: usize) -> Option<(usize, usize)> {
    match (want_w, want_h) {
        (0, 0) => None,
        (0, th) => {
            let th = th.max(min);
            Some((round(w as f64 * th as f64 / h as f64).max(min), th))
        }
        (tw, 0) => {
            let tw = tw.max(min);
            Some((tw, round(h as f64 * tw as f64 / w as f64).max(min)))
        }
        (tw, th) => Some((tw.max(min), th.max(min))),
    }
}

/// The part of a `w` x `h` picture kept to take the shape of `to_w` x `to_h` without stretching: its first column and
/// row and its width and height, the sides cut evenly (each cut rounded, halves to even).
pub fn centre_crop(w: usize, h: usize, to_w: usize, to_h: usize) -> (usize, usize, usize, usize) {
    let (old, new) = (w as f64 / h as f64, to_w as f64 / to_h as f64);
    let (mut x, mut y) = (0, 0);
    if old > new {
        x = round((w as f64 - w as f64 * (new / old)) / 2.0);
    } else if old < new {
        y = round((h as f64 - h as f64 * (old / new)) / 2.0);
    }
    (x, y, w - 2 * x, h - 2 * y)
}

/// One axis's taps: for each output position, (input index, weight) pairs.
type Taps = Vec<Vec<(usize, f32)>>;

/// The taps along an axis of `n` inputs to `m` outputs (PyTorch's, without antialiasing; scale n / m).
fn taps(n: usize, m: usize, method: Method) -> Taps {
    let scale = n as f32 / m as f32;
    let last = n - 1;
    (0..m)
        .map(|d| match method {
            Method::Nearest => {
                let i = (((d as f32 + 0.5) * scale).floor() as usize).min(last);
                vec![(i, 1.0)]
            }
            Method::Bilinear | Method::Bislerp => {
                let src = (scale * (d as f32 + 0.5) - 0.5).max(0.0);
                let i0 = (src as usize).min(last);
                let i1 = if i0 < last { i0 + 1 } else { i0 };
                let l = src - i0 as f32;
                vec![(i0, 1.0 - l), (i1, l)]
            }
            Method::Area => {
                // (adaptive average pooling: floor(d n / m) up to ceil((d + 1) n / m))
                let start = d * n / m;
                let end = ((d + 1) * n).div_ceil(m);
                let k = 1.0 / (end - start) as f32;
                (start..end).map(|i| (i, k)).collect()
            }
            Method::Bicubic => {
                let src = scale * (d as f32 + 0.5) - 0.5;
                let f = src.floor();
                let t = src - f;
                let a = -0.75f32;
                // (Keys' cubic for distances 1 + t, t, 1 - t, 2 - t)
                let near = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
                let far = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
                let w = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
                (0..4)
                    .map(|k| {
                        let i = (f as i64 - 1 + k as i64).clamp(0, last as i64) as usize;
                        (i, w[k])
                    })
                    .collect()
            }
            Method::Lanczos => unreachable!("lanczos is resize's"),
        })
        .collect()
}

/// `c` planes of `h` x `w` values (one after another) resampled to `oh` x `ow` by `method` (not Lanczos; Bislerp's
/// spherical blend is `bislerp`'s): rows first, then columns.
pub fn planes(v: &[f32], c: usize, h: usize, w: usize, oh: usize, ow: usize, method: Method) -> Vec<f32> {
    assert!(
        v.len() == c * h * w && h > 0 && w > 0 && oh > 0 && ow > 0,
        "scale: {c} x {h} x {w}"
    );
    let (tx, ty) = (taps(w, ow, method), taps(h, oh, method));
    let mut rows = vec![0f32; c * h * ow];
    for p in 0..c * h {
        let src = &v[p * w..(p + 1) * w];
        for (x, t) in tx.iter().enumerate() {
            rows[p * ow + x] = t.iter().map(|&(i, k)| src[i] * k).sum();
        }
    }
    let mut out = vec![0f32; c * oh * ow];
    for ch in 0..c {
        for (y, t) in ty.iter().enumerate() {
            let o = &mut out[(ch * oh + y) * ow..(ch * oh + y + 1) * ow];
            for &(i, k) in t {
                let r = &rows[(ch * h + i) * ow..(ch * h + i + 1) * ow];
                for (o, r) in o.iter_mut().zip(r) {
                    *o += r * k;
                }
            }
        }
    }
    out
}

/// An interleaved 8-bit picture (`ch` values a pixel, `w` x `h`) scaled to `ow` x `oh` by `method`, each value
/// rounded and clamped back to 8 bits (Lanczos: Pillow's bytes, one channel at a time when it is not RGB).
pub fn bytes(px: &[u8], ch: usize, w: usize, h: usize, ow: usize, oh: usize, method: Method) -> Vec<u8> {
    if (ow, oh) == (w, h) {
        return px.to_vec();
    }
    if method == Method::Lanczos {
        if ch == 3 {
            return crate::resize::lanczos_rgb(px, w, h, ow, oh);
        }
        // (a channel as a grey picture)
        let mut out = vec![0u8; ow * oh * ch];
        for c in 0..ch {
            let grey: Vec<u8> = px.iter().skip(c).step_by(ch).flat_map(|&v| [v, v, v]).collect();
            for (i, p) in crate::resize::lanczos_rgb(&grey, w, h, ow, oh).chunks(3).enumerate() {
                out[i * ch + c] = p[0];
            }
        }
        return out;
    }
    let mut planar = vec![0f32; px.len()];
    for (i, &v) in px.iter().enumerate() {
        planar[(i % ch) * w * h + i / ch] = v as f32 / 255.0;
    }
    let s = planes(&planar, ch, h, w, oh, ow, method);
    let mut out = vec![0u8; ow * oh * ch];
    for (i, o) in out.iter_mut().enumerate() {
        *o = crate::fma::to_byte(s[(i % ch) * ow * oh + i / ch]);
    }
    out
}

/// Spherical blend of the vectors `a` and `b` (a cell's channels) by `r`: their directions turned toward each other
/// and their lengths blended linearly; nearly the same direction gives `a`, nearly opposite ones a linear blend.
fn slerp(a: &[f32], b: &[f32], r: f32, out: &mut [f32]) {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (na, nb) = (norm(a), norm(b));
    let unit = |v: f32, n: f32| if n == 0.0 { 0.0 } else { v / n };
    let dot: f32 = a.iter().zip(b).map(|(&x, &y)| unit(x, na) * unit(y, nb)).sum();
    if dot > 1.0 - 1e-5 {
        out.copy_from_slice(a);
    } else if dot < 1e-5 - 1.0 {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x * (1.0 - r) + y * r;
        }
    } else {
        use crate::fma::{acosf32, sinf32};
        let omega = acosf32(dot);
        let so = sinf32(omega);
        let (ka, kb) = (sinf32((1.0 - r) * omega) / so, sinf32(r * omega) / so);
        let len = na * (1.0 - r) + nb * r;
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = (ka * unit(x, na) + kb * unit(y, nb)) * len;
        }
    }
}

/// Bislerp's positions along an axis of `n` to `m`: for each output, the two inputs and the blend (the bilinear
/// position of the index, its whole part the first, the next one clamped at the end the second).
fn bislerp_axis(n: usize, m: usize) -> Vec<(usize, usize, f32)> {
    let at = |v: &dyn Fn(usize) -> f32| -> Vec<f32> {
        taps(n, m, Method::Bilinear)
            .iter()
            .map(|t| t[0].1 * v(t[0].0) + t[1].1 * v(t[1].0))
            .collect()
    };
    let p1 = at(&|i| i as f32);
    let p2 = at(&|i| if i + 1 < n { i as f32 + 1.0 } else { i as f32 });
    p1.iter()
        .zip(&p2)
        .map(|(&a, &b)| (a as usize, b as usize, a - a.floor()))
        .collect()
}

/// A latent ([c, h, w], row by row) scaled to `oh` x `ow` by bislerp: along the rows, then the columns.
pub fn bislerp(v: &[f32], c: usize, h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
    assert!(
        v.len() == c * h * w && h > 0 && w > 0 && oh > 0 && ow > 0,
        "bislerp: {c} x {h} x {w}"
    );
    let cell = |t: &[f32], hh: usize, ww: usize, y: usize, x: usize| -> Vec<f32> {
        (0..c).map(|k| t[(k * hh + y) * ww + x]).collect()
    };
    let mut buf = vec![0f32; c];
    let mut rows = vec![0f32; c * h * ow];
    for (x, &(i1, i2, r)) in bislerp_axis(w, ow).iter().enumerate() {
        for y in 0..h {
            slerp(&cell(v, h, w, y, i1), &cell(v, h, w, y, i2), r, &mut buf);
            for k in 0..c {
                rows[(k * h + y) * ow + x] = buf[k];
            }
        }
    }
    let mut out = vec![0f32; c * oh * ow];
    for (y, &(i1, i2, r)) in bislerp_axis(h, oh).iter().enumerate() {
        for x in 0..ow {
            slerp(&cell(&rows, h, ow, i1, x), &cell(&rows, h, ow, i2, x), r, &mut buf);
            for k in 0..c {
                out[(k * oh + y) * ow + x] = buf[k];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_the_rules() {
        assert_eq!(size_by(1000, 750, 1.5), (1500, 1125));
        // (halves to even: 2.5 -> 2)
        assert_eq!(size_by(5, 1, 0.5), (2, 0));
        assert_eq!(size_to(1000, 500, 0, 0, 1), None);
        assert_eq!(size_to(1000, 500, 0, 1000, 1), Some((2000, 1000)));
        assert_eq!(size_to(1000, 500, 300, 0, 64), Some((300, 150)));
        assert_eq!(size_to(100, 100, 10, 0, 64), Some((64, 64)));
        // a wide picture cut to a square: 250 off each side
        assert_eq!(centre_crop(1000, 500, 512, 512), (250, 0, 500, 500));
        assert_eq!(centre_crop(500, 1000, 1024, 512), (0, 375, 500, 250));
        assert_eq!(centre_crop(640, 480, 1280, 960), (0, 0, 640, 480));
    }

    /// Values PyTorch's interpolate gives for a row of 0, 1, 2, 3 (align_corners False, no antialiasing).
    #[test]
    fn rows_resample_as_interpolate() {
        let v = [0.0, 1.0, 2.0, 3.0];
        let row = |m: usize, method: Method| planes(&v, 1, 1, 4, 1, m, method);
        assert_eq!(row(8, Method::Nearest), vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        assert_eq!(row(2, Method::Nearest), vec![1.0, 3.0]);
        assert_eq!(
            row(8, Method::Bilinear),
            vec![0.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.0]
        );
        assert_eq!(row(2, Method::Bilinear), vec![0.5, 2.5]);
        assert_eq!(row(3, Method::Area), vec![0.5, 1.5, 2.5]);
        assert_eq!(row(2, Method::Area), vec![0.5, 2.5]);
        // (a = -0.75 bends even a straight line)
        let b = row(8, Method::Bicubic);
        let want: [f64; 8] = [
            -0.10546875,
            0.19140625,
            0.66796875,
            1.296875,
            1.703125,
            2.33203125,
            2.80859375,
            3.10546875,
        ];
        for (g, w) in b.iter().zip(want) {
            assert!((*g as f64 - w).abs() < 1e-6, "{b:?}");
        }
    }

    #[test]
    fn same_size_bytes_are_unchanged() {
        let px: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        for (_, m) in IMAGE_METHODS {
            assert_eq!(bytes(&px, 3, 4, 3, 4, 3, m), px);
        }
    }

    #[test]
    fn bislerp_turns_between_directions() {
        // two cells of two channels in the same direction, lengths 1 and 3: between them the first is kept
        let v = [1.0, 3.0, 0.0, 0.0];
        let o = bislerp(&v, 2, 1, 2, 1, 4);
        assert_eq!(o, vec![1.0, 1.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0]);
        // perpendicular directions turn through the arc, the length blended linearly
        let v = [1.0, 0.0, 0.0, 1.0];
        let o = bislerp(&v, 2, 1, 2, 1, 4);
        let (x, y) = (o[1], o[5]);
        let a = 0.25f32 * std::f32::consts::FRAC_PI_2;
        assert!((x - a.cos()).abs() < 1e-5 && (y - a.sin()).abs() < 1e-5, "{o:?}");
    }
}
