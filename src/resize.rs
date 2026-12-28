//! Image resizing as PIL does it (Pillow's `Image.resize` with `LANCZOS` on 8-bit RGB, libImaging/Resample.c): a
//! horizontal pass then a vertical one, each with Lanczos-3 weights widened by the scale when shrinking, normalised and
//! turned to fixed point (22 fractional bits), each output rounded and clamped to 8 bits: PIL's bytes exactly. And the
//! rule for scaling to a total pixel count (`scale_to_megapixels`).
//!
//! (An 8-bit image taken to 0..1 floats and back to bytes by truncating `255 * x` keeps every byte unchanged, so the
//! bytes go in as they are.)

/// Pillow's PRECISION_BITS for 8-bit images: 32 - 8 - 2.
const PRECISION_BITS: u32 = 22;
const SUPPORT: f64 = 3.0;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

fn lanczos(x: f64) -> f64 {
    if (-SUPPORT..SUPPORT).contains(&x) {
        sinc(x) * sinc(x / SUPPORT)
    } else {
        0.0
    }
}

/// One pass's weights: for each output position its first input index, its count, and `ksize` fixed-point weights
/// (Pillow's precompute_coeffs then normalize_coeffs_8bpc).
struct Coeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
}

#[allow(clippy::needless_range_loop)] // indices as PIL's loops have them
fn coeffs(in_size: usize, out_size: usize) -> Coeffs {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0i32; out_size * ksize];
    let ss = 1.0 / filterscale;
    let mut w = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        // (C's (int) truncates toward zero)
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).min(in_size as i64) as usize).saturating_sub(xmin);
        let mut ww = 0.0;
        for x in 0..xmax {
            w[x] = lanczos((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += w[x];
        }
        for x in 0..ksize {
            let v = if x < xmax {
                if ww != 0.0 { w[x] / ww } else { w[x] }
            } else {
                0.0
            };
            let f = v * (1i64 << PRECISION_BITS) as f64;
            k[xx * ksize + x] = if v < 0.0 { (-0.5 + f) as i32 } else { (0.5 + f) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    Coeffs { ksize, bounds, k }
}

fn clip8(ss: i32) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Resizes `rgb` (w x h, 3 bytes a pixel) to `ow` x `oh`, as PIL's `resize(..., LANCZOS)` does. A side that keeps its
/// size is not resampled (as PIL skips that pass).
pub fn lanczos_rgb(rgb: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    assert!(
        rgb.len() == w * h * 3 && w > 0 && h > 0 && ow > 0 && oh > 0,
        "lanczos_rgb: {w} x {h} -> {ow} x {oh}"
    );
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    // horizontal: every row, w -> ow
    let horiz = if ow != w {
        let c = coeffs(w, ow);
        let mut out = vec![0u8; ow * h * 3];
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (chunk, dst) in out.chunks_mut(rows_per * ow * 3).enumerate() {
                let c = &c;
                s.spawn(move || {
                    for (r, drow) in dst.chunks_mut(ow * 3).enumerate() {
                        let src = &rgb[(chunk * rows_per + r) * w * 3..][..w * 3];
                        for (xx, &(xmin, xmax)) in c.bounds.iter().enumerate() {
                            let k = &c.k[xx * c.ksize..];
                            for ch in 0..3 {
                                let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                                for x in 0..xmax {
                                    ss = ss.wrapping_add(src[(x + xmin) * 3 + ch] as i32 * k[x]);
                                }
                                drow[xx * 3 + ch] = clip8(ss);
                            }
                        }
                    }
                });
            }
        });
        out
    } else {
        rgb.to_vec()
    };
    if oh == h {
        return horiz;
    }
    // vertical: every column, h -> oh
    let c = coeffs(h, oh);
    let mut out = vec![0u8; ow * oh * 3];
    let rows_per = oh.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (chunk, dst) in out.chunks_mut(rows_per * ow * 3).enumerate() {
            let (c, src) = (&c, &horiz);
            s.spawn(move || {
                for (r, drow) in dst.chunks_mut(ow * 3).enumerate() {
                    let yy = chunk * rows_per + r;
                    let (ymin, ymax) = c.bounds[yy];
                    let k = &c.k[yy * c.ksize..];
                    for i in 0..ow * 3 {
                        let mut ss: i32 = 1 << (PRECISION_BITS - 1);
                        for y in 0..ymax {
                            ss = ss.wrapping_add(src[(y + ymin) * ow * 3 + i] as i32 * k[y]);
                        }
                        drow[i] = clip8(ss);
                    }
                }
            });
        }
    });
    out
}

/// The size for about `mp` megapixels (resolution steps 1): both sides times sqrt(mp * 2^20 / (w h)),
/// rounded (Python's round: halves to even).
pub fn megapixel_size(w: usize, h: usize, mp: f64) -> (usize, usize) {
    let scale = (mp * 1024.0 * 1024.0 / (w * h) as f64).sqrt();
    let round = |v: f64| {
        let r = v.round();
        // Python rounds a half to the even neighbour
        if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
            r - v.signum()
        } else {
            r
        }
    };
    (
        (round(w as f64 * scale) as usize).max(1),
        (round(h as f64 * scale) as usize).max(1),
    )
}

/// `rgb` scaled to about `mp` megapixels with lanczos: its size, and the pixels.
pub fn scale_to_megapixels(rgb: &[u8], w: usize, h: usize, mp: f64) -> (Vec<u8>, usize, usize) {
    let (ow, oh) = megapixel_size(w, h, mp);
    (lanczos_rgb(rgb, w, h, ow, oh), ow, oh)
}

/// A picture (`rgb`, h x w x 3) at a video's size as h x w x 3 floats in 0..1: stretched to it, or with `cut` the
/// middle of it in the video's shape.
pub fn to_canvas(rgb: &[u8], w: usize, h: usize, cw: usize, ch: usize, cut: bool) -> Vec<f32> {
    let (mut x0, mut y0) = (0, 0);
    if cut {
        let (have, want) = (w as f64 / h as f64, cw as f64 / ch as f64);
        if have > want {
            x0 = ((w as f64 - w as f64 * (want / have)) / 2.0).round_ties_even() as usize;
        } else if have < want {
            y0 = ((h as f64 - h as f64 * (have / want)) / 2.0).round_ties_even() as usize;
        }
    }
    let (iw, ih) = (w - 2 * x0, h - 2 * y0);
    let inner: Vec<u8> = (y0..y0 + ih)
        .flat_map(|y| &rgb[(y * w + x0) * 3..(y * w + x0 + iw) * 3])
        .copied()
        .collect();
    let px = if (iw, ih) == (cw, ch) {
        inner
    } else {
        lanczos_rgb(&inner, iw, ih, cw, ch)
    };
    px.iter().map(|v| *v as f32 / 255.0).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 7 x 5 gradient with noise, and PIL 12.3's LANCZOS resizes of it (Image.resize, RGB).
    fn fixture() -> Vec<u8> {
        (0..7 * 5 * 3).map(|i| ((i * 37 + (i * i) % 23) % 256) as u8).collect()
    }

    #[test]
    fn sizes_follow_the_megapixel_rule() {
        // 1344 x 768 at 1 MP: x 1.00790 -> 1354.62, 774.07
        assert_eq!(megapixel_size(1344, 768, 1.0), (1355, 774));
        assert_eq!(megapixel_size(1024, 1024, 1.0), (1024, 1024));
        assert_eq!(megapixel_size(4000, 3000, 1.0), (1182, 887));
    }

    #[test]
    fn same_size_is_the_same_image() {
        let f = fixture();
        assert_eq!(lanczos_rgb(&f, 7, 5, 7, 5), f);
    }

    #[test]
    fn small_resizes_are_pils() {
        let f = fixture();
        for (ow, oh, want) in FIXTURE_OUT {
            assert_eq!(lanczos_rgb(&f, 7, 5, *ow, *oh), *want, "{ow} x {oh}");
        }
    }

    include!("resize_fixture.rs");
}
