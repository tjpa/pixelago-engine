//! SeedVR2's colour correction: the upscaled picture's colours brought back to the picture it was made from (the
//! resized input, the same size), on the CPU in F32. Pictures are planar RGB ([3][h][w]) in -1..1.
//! - `wavelet`: the upscale's detail (what five ever wider blurs take away) over the input's blurred colours.
//! - `adain`: each channel's mean and spread matched to the input's.
//! - `lab`: `wavelet`, then in CIELAB the colour channels (a, b) matched to the input's by their histograms, and the
//!   lightness a fifth of the way there.

use crate::fma::powf32;

/// The colour corrections, in SeedVR2 post-process's order (its choice is the index; the first its default): wavelet,
/// lab, adain, none. Wavelet is the model's authors' correction, and drifts least from the picture's colours
/// (`examples/seedvr2_edges_check`).
pub const METHODS: [&str; 4] = ["wavelet", "lab", "adain", "none"];

const LEVELS: usize = 5;
const DELTA: f32 = 6.0 / 29.0;
const KAPPA: f32 = 24389.0 / 27.0;
const WHITE_X: f32 = 0.95047;
const WHITE_Z: f32 = 1.08883;
const RGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.119192, 0.9503041],
];
const XYZ_TO_RGB: [[f32; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.969266, 1.8760108, 0.041556],
    [0.0556434, -0.2040259, 1.0572252],
];

/// `content` (the upscale) corrected towards `style` (the input), both planar [3][h][w] in -1..1, by `METHODS[method]`
/// (none: unchanged).
pub fn correct(content: &[f32], style: &[f32], w: usize, h: usize, method: usize) -> Vec<f32> {
    match METHODS.get(method).copied() {
        Some("lab") => lab(&wavelet(content, style, w, h), style, w, h),
        Some("wavelet") => wavelet(content, style, w, h),
        Some("adain") => adain(content, style, w, h),
        _ => content.to_vec(),
    }
}

/// SeedVR2 post-process's work on interleaved RGB in 0..1: the decoded picture (`dw` x `dh`, the input padded) cut to
/// the input's size (`reference`, `rw` x `rh`, the picture before padding), corrected towards it by `METHODS[method]`,
/// and cut to even sides. Answers the picture (interleaved RGB in 0..1) and its width and height.
pub fn post_process(
    decoded: &[f32],
    (dw, dh): (usize, usize),
    reference: &[f32],
    (rw, rh): (usize, usize),
    method: usize,
) -> (Vec<f32>, usize, usize) {
    let (w, h) = (dw.min(rw), dh.min(rh));
    let n = w * h;
    let planar = |p: &[f32], pw: usize| {
        let mut out = vec![0f32; 3 * n];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    out[c * n + y * w + x] = p[(y * pw + x) * 3 + c] * 2.0 - 1.0;
                }
            }
        }
        out
    };
    let fixed = if METHODS.get(method) == Some(&"none") {
        None
    } else {
        Some(correct(&planar(decoded, dw), &planar(reference, rw), w, h, method))
    };
    let (ow, oh) = (w - w % 2, h - h % 2);
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..3 {
                out.push(match &fixed {
                    Some(f) => ((f[c * n + y * w + x] + 1.0) * 0.5).clamp(0.0, 1.0),
                    None => decoded[(y * dw + x) * 3 + c],
                });
            }
        }
    }
    (out, ow, oh)
}

/// An interleaved RGB picture (`w` x `h`) padded on the right and at the bottom to `pw` x `ph` by reflection: the
/// pixel past an edge is the one as far before it (the edge not repeated), reflecting again past the far edge of a
/// picture narrower than its padding.
pub fn reflect_pad(rgb: &[u8], w: usize, h: usize, pw: usize, ph: usize) -> Vec<u8> {
    let mirror = |v: usize, n: usize| {
        if n == 1 {
            return 0;
        }
        let r = v % (2 * (n - 1));
        if r < n { r } else { 2 * (n - 1) - r }
    };
    let mut out = vec![0u8; pw * ph * 3];
    for y in 0..ph {
        let row = mirror(y, h) * w;
        for x in 0..pw {
            let s = (row + mirror(x, w)) * 3;
            out[(y * pw + x) * 3..(y * pw + x) * 3 + 3].copy_from_slice(&rgb[s..s + 3]);
        }
    }
    out
}

/// Runs `f(rows, first row)` over `out`'s rows of `w` in a few threads.
fn rows_in_threads(out: &mut [f32], w: usize, f: impl Fn(&mut [f32], usize) + Sync) {
    let n = out.len() / w.max(1);
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).min(16);
    let per = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (k, chunk) in out.chunks_mut(per * w).enumerate() {
            let f = &f;
            s.spawn(move || f(chunk, k * per));
        }
    });
}

/// One plane blurred by the 3x3 binomial kernel spread `radius` apart, its edges extended.
fn blur(p: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    const K: [f32; 3] = [0.25, 0.5, 0.25];
    let mut out = vec![0f32; w * h];
    let r = radius as isize;
    let at = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    rows_in_threads(&mut out, w, |rows, y0| {
        for (dy, row) in rows.chunks_mut(w).enumerate() {
            let y = (y0 + dy) as isize;
            let ys = [at(y - r, h), y as usize, at(y + r, h)];
            for (x, o) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let xs = [at(xi - r, w), x, at(xi + r, w)];
                let mut s = 0f32;
                for (i, &yy) in ys.iter().enumerate() {
                    let line = &p[yy * w..];
                    s += K[i] * (K[0] * line[xs[0]] + K[1] * line[xs[1]] + K[2] * line[xs[2]]);
                }
                *o = s;
            }
        }
    });
    out
}

/// A plane's low frequencies: blurred five times, the spread doubling from 1 (at most an eighth of the shorter side).
fn low(p: &[f32], w: usize, h: usize) -> Vec<f32> {
    let most = (w.min(h) / 8).max(1);
    let mut x = p.to_vec();
    for i in 0..LEVELS {
        x = blur(&x, w, h, (1 << i).min(most));
    }
    x
}

/// The content's detail (itself less its low frequencies) over the style's low frequencies, clamped to -1..1.
pub fn wavelet(content: &[f32], style: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = Vec::with_capacity(3 * n);
    for c in 0..3 {
        let (cp, sp) = (&content[c * n..(c + 1) * n], &style[c * n..(c + 1) * n]);
        let (cl, sl) = (low(cp, w, h), low(sp, w, h));
        out.extend((0..n).map(|i| ((cp[i] - cl[i]) + sl[i]).clamp(-1.0, 1.0)));
    }
    out
}

/// A plane's mean and standard deviation (the population's, with 1e-5 added to the variance).
fn mean_std(p: &[f32]) -> (f32, f32) {
    let n = p.len() as f64;
    let mean = p.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = p.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    (mean as f32, (var + 1e-5).sqrt() as f32)
}

/// Each channel of the content moved to the style's mean and standard deviation, clamped to -1..1.
pub fn adain(content: &[f32], style: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut out = Vec::with_capacity(3 * n);
    for c in 0..3 {
        let (cp, sp) = (&content[c * n..(c + 1) * n], &style[c * n..(c + 1) * n]);
        let ((cm, cs), (sm, ss)) = (mean_std(cp), mean_std(sp));
        out.extend(cp.iter().map(|&v| ((v - cm) / cs * ss + sm).clamp(-1.0, 1.0)));
    }
    out
}

/// sRGB (0..1) to CIELAB (D65).
pub(crate) fn to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let lin = rgb.map(|v| {
        if v > 0.04045 {
            powf32((v + 0.055) / 1.055, 2.4)
        } else {
            v / 12.92
        }
    });
    let m = |r: [f32; 3]| r[0] * lin[0] + r[1] * lin[1] + r[2] * lin[2];
    let xyz = [m(RGB_TO_XYZ[0]) / WHITE_X, m(RGB_TO_XYZ[1]), m(RGB_TO_XYZ[2]) / WHITE_Z];
    let f = xyz.map(|v| {
        if v > DELTA * DELTA * DELTA {
            powf32(v, 1.0 / 3.0)
        } else {
            (v * KAPPA + 16.0) / 116.0
        }
    });
    [116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])]
}

/// CIELAB (D65) to sRGB, clamped to 0..1.
pub(crate) fn from_lab(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let f = [lab[1] / 500.0 + fy, fy, fy - lab[2] / 200.0];
    let v = f.map(|t| {
        if t > DELTA {
            t * t * t
        } else {
            (116.0 * t - 16.0) / KAPPA
        }
    });
    let xyz = [v[0] * WHITE_X, v[1], v[2] * WHITE_Z];
    let m = |r: [f32; 3]| r[0] * xyz[0] + r[1] * xyz[1] + r[2] * xyz[2];
    [m(XYZ_TO_RGB[0]), m(XYZ_TO_RGB[1]), m(XYZ_TO_RGB[2])].map(|l| {
        let s = if l > 0.0031308 {
            1.055 * powf32(l.max(0.0), 1.0 / 2.4) - 0.055
        } else {
            12.92 * l
        };
        s.clamp(0.0, 1.0)
    })
}

/// Planar RGB in -1..1 to planar Lab.
fn planes_to_lab(p: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * n];
    for i in 0..n {
        let rgb = [0, 1, 2].map(|c| ((p[c * n + i] + 1.0) * 0.5).clamp(0.0, 1.0));
        let lab = to_lab(rgb);
        for c in 0..3 {
            out[c * n + i] = lab[c];
        }
    }
    out
}

/// `source`'s values replaced by `reference`'s (the same count) of the same rank: the k-th smallest by the k-th smallest.
fn match_histogram(source: &[f32], reference: &[f32]) -> Vec<f32> {
    let mut order: Vec<u32> = (0..source.len() as u32).collect();
    order.sort_by(|&a, &b| source[a as usize].total_cmp(&source[b as usize]));
    let mut sorted = reference.to_vec();
    sorted.sort_by(f32::total_cmp);
    let mut out = vec![0f32; source.len()];
    for (rank, &i) in order.iter().enumerate() {
        out[i as usize] = sorted[rank];
    }
    out
}

/// The content's a and b matched to the style's by their histograms in CIELAB, and its lightness moved a fifth of the
/// way to the style's matched lightness; back in -1..1.
pub fn lab(content: &[f32], style: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let (cl, sl) = (planes_to_lab(content, n), planes_to_lab(style, n));
    let plane = |p: &[f32], c: usize| p[c * n..(c + 1) * n].to_vec();
    let (l, a, b) = std::thread::scope(|s| {
        let l = s.spawn(|| match_histogram(&plane(&cl, 0), &plane(&sl, 0)));
        let a = s.spawn(|| match_histogram(&plane(&cl, 1), &plane(&sl, 1)));
        let b = match_histogram(&plane(&cl, 2), &plane(&sl, 2));
        (l.join().unwrap(), a.join().unwrap(), b)
    });
    let mut out = vec![0f32; 3 * n];
    for i in 0..n {
        let lum = cl[i] * 0.8 + l[i] * 0.2;
        let rgb = from_lab([lum, a[i], b[i]]);
        for c in 0..3 {
            out[c * n + i] = rgb[c] * 2.0 - 1.0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reflection mirrors about the edge pixel without repeating it, keeps the picture where it was, and reflects
    /// again across a picture narrower than its padding.
    #[test]
    fn reflection_pads_with_the_mirrored_picture() {
        // a 3 x 2 picture, each pixel's red its x and green its y
        let px = |x: u8, y: u8| [x, y, 7];
        let rgb: Vec<u8> = (0..2).flat_map(|y| (0..3).flat_map(move |x| px(x, y))).collect();
        let out = reflect_pad(&rgb, 3, 2, 8, 4);
        let at = |x: usize, y: usize| [out[(y * 8 + x) * 3], out[(y * 8 + x) * 3 + 1], out[(y * 8 + x) * 3 + 2]];
        // x: 0 1 2 | 1 0 1 2 1; y: 0 1 | 0 1
        let xs = [0, 1, 2, 1, 0, 1, 2, 1];
        let ys = [0, 1, 0, 1];
        for (y, &sy) in ys.iter().enumerate() {
            for (x, &sx) in xs.iter().enumerate() {
                assert_eq!(at(x, y), px(sx, sy), "at {x}, {y}");
            }
        }
        // a one-pixel side repeats it
        assert_eq!(
            reflect_pad(&[1, 2, 3], 1, 1, 2, 2),
            vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]
        );
    }

    /// Lab and back gives the colour again, and white is L 100 with no colour.
    #[test]
    fn lab_round_trips() {
        for rgb in [[0.2f32, 0.5, 0.9], [1.0, 1.0, 1.0], [0.01, 0.0, 0.003], [0.7, 0.1, 0.1]] {
            let back = from_lab(to_lab(rgb));
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 1e-4, "{rgb:?} came back {back:?}");
            }
        }
        let white = to_lab([1.0; 3]);
        assert!((white[0] - 100.0).abs() < 1e-3 && white[1].abs() < 1e-2 && white[2].abs() < 1e-2);
    }

    /// Matching takes the reference's values by rank; a flat picture's blur is itself; adain moves the mean and spread.
    #[test]
    fn the_pieces_do_what_they_say() {
        assert_eq!(
            match_histogram(&[3.0, 1.0, 2.0], &[10.0, 30.0, 20.0]),
            vec![30.0, 10.0, 20.0]
        );
        let flat = vec![0.25f32; 40 * 30];
        assert!(low(&flat, 40, 30).iter().all(|&v| (v - 0.25).abs() < 1e-6));
        let content: Vec<f32> = (0..3 * 64).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();
        let style: Vec<f32> = content.iter().map(|v| v * 0.5 + 0.1).collect();
        let out = adain(&content, &style, 8, 8);
        for c in 0..3 {
            let (m, s) = mean_std(&out[c * 64..(c + 1) * 64]);
            let (sm, ss) = mean_std(&style[c * 64..(c + 1) * 64]);
            assert!((m - sm).abs() < 1e-4 && (s - ss).abs() < 1e-3);
        }
    }
}
