//! Masks for inpainting: a value a pixel in 0..1, 1 where the picture is to be repainted. A picture's alpha gives one
//! (transparent pixels are repainted); Encode image for inpaint greys out the masked pixels and grows the mask; Set
//! latent noise mask puts one on a latent, and Sample then keeps the latent outside it.

/// A mask: `v` is h x w values in 0..1, row by row; 1 marks a pixel to repaint.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub v: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

impl Mask {
    /// The mask a picture's alpha gives: 1 - alpha / 255, so a transparent pixel is 1 (repainted) and an opaque one 0;
    /// a picture without alpha gives a mask of zeros (nothing repainted).
    pub fn from_alpha(alpha: Option<&[u8]>, w: usize, h: usize) -> Mask {
        let v = match alpha {
            Some(a) => a.iter().map(|&a| 1.0 - a as f32 / 255.0).collect(),
            None => vec![0.0; w * h],
        };
        Mask { v, w, h }
    }

    /// The mask scaled to `w` x `h` bilinearly, sampling at pixel centres without smoothing first (a source position
    /// (dst + 0.5) in / out - 0.5, clamped at 0, between its two nearest rows and columns). At the same size it is
    /// the mask unchanged.
    pub fn resized(&self, w: usize, h: usize) -> Mask {
        if (w, h) == (self.w, self.h) {
            return self.clone();
        }
        let axis = |inn: usize, out: usize| -> Vec<(usize, usize, f32)> {
            let scale = inn as f32 / out as f32;
            (0..out)
                .map(|d| {
                    let src = (scale * (d as f32 + 0.5) - 0.5).max(0.0);
                    let i0 = (src.floor() as usize).min(inn - 1);
                    let i1 = if i0 < inn - 1 { i0 + 1 } else { i0 };
                    (i0, i1, (src - i0 as f32).clamp(0.0, 1.0))
                })
                .collect()
        };
        let (ys, xs) = (axis(self.h, h), axis(self.w, w));
        let at = |y: usize, x: usize| self.v[y * self.w + x];
        let mut v = Vec::with_capacity(w * h);
        for &(y0, y1, ly) in &ys {
            for &(x0, x1, lx) in &xs {
                let top = (1.0 - lx) * at(y0, x0) + lx * at(y0, x1);
                let bottom = (1.0 - lx) * at(y1, x0) + lx * at(y1, x1);
                v.push((1.0 - ly) * top + ly * bottom);
            }
        }
        Mask { v, w, h }
    }

    /// The `w` x `h` part of the mask from (`x`, `y`).
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Mask {
        let mut v = Vec::with_capacity(w * h);
        for r in y..y + h {
            v.extend_from_slice(&self.v[r * self.w + x..r * self.w + x + w]);
        }
        Mask { v, w, h }
    }

    /// The mask rounded to 0 or 1 and grown by `by` pixels, so a repainted area blends in: a pixel is 1 when any pixel
    /// of the `by` x `by` square starting `ceil((by - 1) / 2)` up and left of it is (0 grows nothing).
    pub fn grown(&self, by: usize) -> Mask {
        let r: Vec<bool> = self.v.iter().map(|v| v.round_ties_even() >= 1.0).collect();
        if by == 0 {
            let v = r.iter().map(|&b| b as u8 as f32).collect();
            return Mask {
                v,
                w: self.w,
                h: self.h,
            };
        }
        let pad = (by - 1).div_ceil(2);
        let (w, h) = (self.w, self.h);
        // rows first: a run of `by` columns, then of `by` rows
        let mut rows = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let lo = x.saturating_sub(pad);
                let hi = (x + by).saturating_sub(pad).min(w);
                rows[y * w + x] = (lo..hi).any(|i| r[y * w + i]);
            }
        }
        let mut v = vec![0.0; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(pad);
            let hi = (y + by).saturating_sub(pad).min(h);
            for x in 0..w {
                if (lo..hi).any(|j| rows[j * w + x]) {
                    v[y * w + x] = 1.0;
                }
            }
        }
        Mask { v, w, h }
    }
}

/// An inpainting encode's input: the picture (interleaved 8-bit RGB, `w` x `h`) as the VAE takes it (interleaved F32
/// in -1..1), its pixels under the mask (`mask` rounded to 1) set to middle grey.
pub fn greyed(rgb: &[u8], mask: &Mask) -> Vec<f32> {
    let mut o = Vec::with_capacity(rgb.len());
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        let keep = 1.0 - mask.v[i].round_ties_even();
        for &c in px {
            let p = c as f32 / 255.0;
            let q = (p - 0.5) * keep + 0.5;
            o.push(q * 2.0 - 1.0);
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(w: usize, h: usize, on: &[(usize, usize)]) -> Mask {
        let mut v = vec![0.0; w * h];
        for &(x, y) in on {
            v[y * w + x] = 1.0;
        }
        Mask { v, w, h }
    }

    #[test]
    fn alpha_gives_the_repainted_part() {
        let m = Mask::from_alpha(Some(&[0, 255, 51]), 3, 1);
        assert_eq!(m.v, vec![1.0, 0.0, 1.0 - 51.0 / 255.0]);
        assert_eq!(Mask::from_alpha(None, 2, 2).v, vec![0.0; 4]);
    }

    /// A pixel grows over a square of `by`: 3 grows it one each way; 6 two up and left and three down and right.
    #[test]
    fn growing_spreads_a_pixel_over_a_square() {
        let m = mask(9, 9, &[(4, 4)]);
        let on = |g: &Mask| -> Vec<(usize, usize)> {
            (0..g.h)
                .flat_map(|y| (0..g.w).map(move |x| (x, y)))
                .filter(|&(x, y)| g.v[y * g.w + x] == 1.0)
                .collect()
        };
        let span = |lo: usize, hi: usize| -> Vec<(usize, usize)> {
            (lo..=hi).flat_map(|y| (lo..=hi).map(move |x| (x, y))).collect()
        };
        assert_eq!(on(&m.grown(0)), vec![(4, 4)]);
        assert_eq!(on(&m.grown(1)), vec![(4, 4)]);
        assert_eq!(on(&m.grown(3)), span(3, 5));
        assert_eq!(on(&m.grown(6)), span(2, 7));
        // a value under one half rounds to 0 and grows nothing
        let faint = Mask {
            v: vec![0.49; 4],
            w: 2,
            h: 2,
        };
        assert_eq!(faint.grown(6).v, vec![0.0; 4]);
    }

    #[test]
    fn scaling_samples_between_centres() {
        let m = Mask {
            v: vec![0.0, 1.0, 0.0, 1.0],
            w: 4,
            h: 1,
        };
        // halving: each output pixel midway between two inputs
        assert_eq!(m.resized(2, 1).v, vec![0.5, 0.5]);
        assert_eq!(m.resized(4, 1), m);
        // doubling a single pixel's row: clamped at the edges
        let one = Mask {
            v: vec![0.0, 1.0],
            w: 2,
            h: 1,
        };
        assert_eq!(one.resized(4, 1).v, vec![0.0, 0.25, 0.75, 1.0]);
    }

    #[test]
    fn masked_pixels_turn_grey() {
        let m = Mask {
            v: vec![1.0, 0.0],
            w: 2,
            h: 1,
        };
        let g = greyed(&[0, 255, 10, 255, 0, 128], &m);
        assert_eq!(&g[..3], &[0.0, 0.0, 0.0]);
        assert_eq!(g[3], 1.0);
        assert_eq!(g[4], -1.0);
    }
}
