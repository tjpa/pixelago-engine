//! Preserve unchanged: after an edit, the pixels the edit did not mean to change are put back from the picture
//! that was edited, so they don't drift (in colour, sharpness or noise) over repeated edits.
//!
//! The changed areas are where the blurred difference between the edit and the reference reaches a threshold (plus an
//! optional mask that always counts as changed). Away from them the result is the reference; at them it is the edit;
//! in between, over `feather` pixels of distance, a smoothstep blend. With `shade_match`, the edit's colours are first
//! shifted in CIELAB by its mean difference from the reference in the band just outside the changed areas, so a
//! changed area that came out a little lighter or warmer meets the restored pixels without a visible edge.
//!
//! All on the CPU, in f32: the pictures are bytes on the host, and the work is a blur, a distance transform and a pass
//! over the pixels.

use crate::models::seedvr2::color::{from_lab, to_lab};

/// How changes are found and blended.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// The mean RGB difference (0..255), after blurring, from which a pixel counts as changed.
    pub threshold: f32,
    /// The Gaussian sigma, in pixels, of the difference's blur (0: none).
    pub blur: f32,
    /// The width, in pixels, of the blend from the changed areas to the reference (0: a hard edge).
    pub feather: f32,
    /// Whether the edit's colours are shifted to the reference's around the changed areas.
    pub shade_match: bool,
}

/// The most a side may be off, in the edit's pixels, for an edit of another size to count as the reference's shape
/// (models round a picture's sides to multiples of 8 to 64, or scale it to a pixel count, keeping its shape).
const SHAPE_SLACK: f64 = 64.0;

/// Whether an edit `iw` x `ih` is the reference `rw` x `rh` at some scale, each side within `SHAPE_SLACK` pixels: one
/// scale k with |rw k - iw| and |rh k - ih| both under the slack.
pub fn same_shape(iw: usize, ih: usize, rw: usize, rh: usize) -> bool {
    let (iw, ih, rw, rh) = (iw as f64, ih as f64, rw as f64, rh as f64);
    let lo = ((iw - SHAPE_SLACK) / rw).max((ih - SHAPE_SLACK) / rh);
    let hi = ((iw + SHAPE_SLACK) / rw).min((ih + SHAPE_SLACK) / rh);
    lo < hi
}

/// `edit` (RGB bytes, `w` x `h`) with its unchanged areas restored from `reference` (the same size); `mask` (`w` x `h`
/// values in 0..1, optional) marks areas that always keep the edit (above 0.5).
pub fn restore(edit: &[u8], reference: &[u8], mask: Option<&[f32]>, w: usize, h: usize, s: Settings) -> Vec<u8> {
    let n = w * h;
    assert!(edit.len() == 3 * n && reference.len() == 3 * n, "restore: {w} x {h}");
    // the difference, 0..255, a pixel
    let mut diff: Vec<f32> = edit
        .chunks_exact(3)
        .zip(reference.chunks_exact(3))
        .map(|(a, b)| (0..3).map(|c| (a[c] as f32 - b[c] as f32).abs()).sum::<f32>() / 3.0)
        .collect();
    if s.blur > 0.0 {
        diff = blurred(&diff, w, h, s.blur);
    }
    let changed: Vec<bool> = (0..n)
        .map(|i| diff[i] >= s.threshold || mask.is_some_and(|m| m[i] > 0.5))
        .collect();
    if !changed.contains(&true) {
        return reference.to_vec();
    }
    let dist = distance_to(&changed, w, h);
    // the edit's share of each pixel
    let share: Vec<f32> = if s.feather > 0.0 {
        dist.iter()
            .map(|&d| {
                let a = (1.0 - d / s.feather).clamp(0.0, 1.0);
                a * a * (3.0 - 2.0 * a)
            })
            .collect()
    } else {
        changed.iter().map(|&c| c as u8 as f32).collect()
    };
    let unit = |p: &[u8]| [p[0], p[1], p[2]].map(|v| v as f32 / 255.0);
    // the Lab shift from the edit to the reference in the band just outside the changed areas (at least 51 pixels)
    let band = s.feather.round_ties_even().max(1.0);
    let shift = s
        .shade_match
        .then(|| {
            let (mut sum, mut count) = ([0f64; 3], 0usize);
            for i in (0..n).filter(|&i| dist[i] > 0.0 && dist[i] <= band) {
                let (e, r) = (to_lab(unit(&edit[3 * i..])), to_lab(unit(&reference[3 * i..])));
                for c in 0..3 {
                    sum[c] += (r[c] - e[c]) as f64;
                }
                count += 1;
            }
            (count > 50).then(|| sum.map(|v| (v / count as f64) as f32))
        })
        .flatten();
    let mut out = reference.to_vec();
    for i in (0..n).filter(|&i| share[i] > 0.0) {
        let mut e = unit(&edit[3 * i..]);
        if let Some(d) = shift {
            let lab = to_lab(e);
            e = from_lab([lab[0] + d[0], lab[1] + d[1], lab[2] + d[2]]);
        }
        let r = unit(&reference[3 * i..]);
        for c in 0..3 {
            let v = r[c] + (e[c] - r[c]) * share[i];
            out[3 * i + c] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// An index `i` (any integer) reflected into 0..n about the edge pixels, which are not repeated.
fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let m = i.rem_euclid(period);
    (if m < n as isize { m } else { period - m }) as usize
}

/// One value a pixel (`w` x `h`) blurred by a Gaussian of `sigma`, its kernel 8 sigma + 1 wide (odd), the picture
/// reflected past its edges: rows, then columns.
fn blurred(v: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let k = ((sigma * 8.0 + 1.0).round() as usize) | 1;
    let r = (k / 2) as isize;
    let mut kernel: Vec<f32> = (-r..=r)
        .map(|x| (-(x * x) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|x| *x /= total);
    let mut rows = vec![0f32; w * h];
    rows_par(&mut rows, w, |y, row| {
        let src = &v[y * w..(y + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            *o = (-r..=r)
                .zip(&kernel)
                .map(|(d, k)| src[reflect(x as isize + d, w)] * k)
                .sum();
        }
    });
    let mut out = vec![0f32; w * h];
    rows_par(&mut out, w, |y, row| {
        for (d, k) in (-r..=r).zip(&kernel) {
            let src = &rows[reflect(y as isize + d, h) * w..][..w];
            for (o, s) in row.iter_mut().zip(src) {
                *o += s * k;
            }
        }
    });
    out
}

/// Each pixel's exact Euclidean distance to the nearest `on` pixel (0 on one): squared distances along columns, then
/// along rows (the lower envelope of parabolas, Felzenszwalb and Huttenlocher's transform), then their roots.
fn distance_to(on: &[bool], w: usize, h: usize) -> Vec<f32> {
    const FAR: f64 = 1e20;
    let mut d: Vec<f64> = on.iter().map(|&o| if o { 0.0 } else { FAR }).collect();
    // columns: through a transposed copy, so both passes run over rows
    let mut t = vec![0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            t[x * h + y] = d[y * w + x];
        }
    }
    rows_par(&mut t, h, |_, col| envelope(col));
    for y in 0..h {
        for x in 0..w {
            d[y * w + x] = t[x * h + y];
        }
    }
    rows_par(&mut d, w, |_, row| envelope(row));
    d.iter().map(|&v| v.sqrt() as f32).collect()
}

/// `f` (squared distances along a line, FAR where nothing is near) replaced by min over q of f(q) + (p - q)^2.
fn envelope(f: &mut [f64]) {
    let n = f.len();
    let src = f.to_vec();
    // (the parabolas of the lower envelope, by their vertices, and where each starts to be lowest)
    let mut vert = vec![0usize; n];
    let mut from = vec![0f64; n + 1];
    let (mut k, mut any) = (0usize, false);
    for q in 0..n {
        if src[q] >= 1e19 {
            continue;
        }
        if !any {
            vert[0] = q;
            from[0] = f64::NEG_INFINITY;
            from[1] = f64::INFINITY;
            any = true;
            continue;
        }
        // (from[0] is -inf, so k never goes below 0)
        let mut s = cross(&src, vert[k], q);
        while s <= from[k] {
            k -= 1;
            s = cross(&src, vert[k], q);
        }
        k += 1;
        vert[k] = q;
        from[k] = s;
        from[k + 1] = f64::INFINITY;
    }
    if !any {
        return;
    }
    let mut j = 0;
    for (p, out) in f.iter_mut().enumerate() {
        while from[j + 1] < p as f64 {
            j += 1;
        }
        let q = vert[j];
        let dq = p as f64 - q as f64;
        *out = dq * dq + src[q];
    }
}

/// Where the parabolas from `p` and `q` (p < q) cross.
fn cross(f: &[f64], p: usize, q: usize) -> f64 {
    ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64))
}

/// `f(y, row)` over `v`'s rows of `w` values, split among the CPU's threads.
fn rows_par<T: Send>(v: &mut [T], w: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = v.len() / w.max(1);
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(rows.max(1));
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (c, chunk) in v.chunks_mut(per * w).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, row) in chunk.chunks_mut(w).enumerate() {
                    f(c * per + i, row);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: Settings = Settings {
        threshold: 15.0,
        blur: 8.0,
        feather: 60.0,
        shade_match: true,
    };

    /// The distance transform is exact: every pixel's distance is the least over the `on` pixels, by brute force.
    #[test]
    fn distances_are_exact() {
        let (w, h) = (37, 23);
        let on: Vec<bool> = (0..w * h).map(|i| (i * 7919) % 53 == 0).collect();
        let d = distance_to(&on, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = (0..w * h)
                    .filter(|&j| on[j])
                    .map(|j| {
                        let (dx, dy) = ((j % w) as f32 - x as f32, (j / w) as f32 - y as f32);
                        (dx * dx + dy * dy).sqrt()
                    })
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    (d[y * w + x] - best).abs() < 1e-4,
                    "({x}, {y}): {} against {best}",
                    d[y * w + x]
                );
            }
        }
    }

    /// Reflection mirrors about the edge pixels without repeating them, and again across a short line.
    #[test]
    fn reflection_skips_the_edge() {
        let got: Vec<usize> = (-4..8).map(|i| reflect(i, 4)).collect();
        assert_eq!(got, [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]);
        assert_eq!(reflect(-5, 1), 0);
    }

    /// A blur keeps a flat picture flat and its total.
    #[test]
    fn blur_keeps_a_flat_picture() {
        let b = blurred(&[7.0; 30 * 20], 30, 20, 3.0);
        assert!(b.iter().all(|v| (v - 7.0).abs() < 1e-4));
    }

    /// Small drift everywhere is undone; a large change in one place is kept there (less the drift, which shade match
    /// measures around it) and the rest is the reference.
    #[test]
    fn drift_goes_and_the_edit_stays() {
        let (w, h) = (200, 160);
        let reference: Vec<u8> = (0..w * h * 3).map(|i| (i * 31 % 200) as u8).collect();
        // drift: every value 4 off
        let mut edit: Vec<u8> = reference.iter().map(|&v| v + 4).collect();
        assert_eq!(restore(&edit, &reference, None, w, h, PLAIN), reference);
        // a white square at (20..60, 30..70)
        for y in 30..70 {
            for x in 20..60 {
                edit[3 * (y * w + x)..][..3].copy_from_slice(&[255, 255, 255]);
            }
        }
        let out = restore(&edit, &reference, None, w, h, PLAIN);
        // (shade match takes the drift, 4, off the edit too)
        assert_eq!(&out[3 * (50 * w + 40)..][..3], &[251, 251, 251]);
        let far = 3 * (150 * w + 190);
        assert_eq!(&out[far..far + 3], &reference[far..far + 3]);
    }

    /// A mask keeps the edit where it is, even where the edit changed nothing visible.
    #[test]
    fn a_mask_keeps_the_edit() {
        let (w, h) = (64, 64);
        let reference = vec![100u8; w * h * 3];
        let edit = vec![104u8; w * h * 3];
        let mut mask = vec![0f32; w * h];
        mask[32 * w + 32] = 1.0;
        let s = Settings {
            feather: 8.0,
            shade_match: false,
            ..PLAIN
        };
        let out = restore(&edit, &reference, Some(&mask), w, h, s);
        assert_eq!(out[3 * (32 * w + 32)], 104);
        assert_eq!(out[0], 100);
    }

    /// The shapes an edit model rounds a picture to count as the reference's; another shape does not.
    #[test]
    fn rounded_sizes_are_the_same_shape() {
        assert!(same_shape(992, 736, 1000, 750));
        assert!(same_shape(1184, 880, 2000, 1500));
        assert!(!same_shape(1024, 1024, 1600, 900));
    }
}
