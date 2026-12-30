//! A fused multiply-add for f32 (a b + c with one rounding) that gives the same bits on every system: Rust's
//! `f32::mul_add` calls the C library's fmaf, and MinGW's (the Windows build's) does not compute it as one rounding,
//! so the starting noise and some schedules differed between Windows and Linux (the same seed, another picture).
//!
//! The product of two f32 is exact in f64 (24 + 24 bits of 53); the sum with c is rounded to odd in f64 (the nearest
//! of the two neighbours whose last bit is 1, when it is not exact), and that, rounded once more to f32, is the
//! correctly rounded result: f64 carries more than the two extra bits round-to-odd needs.

/// x^y for f32, computed in f64 and rounded once: the correctly rounded result on every system (f32's own powf is
/// the C library's, which differs between them).
pub fn powf32(x: f32, y: f32) -> f32 {
    (x as f64).powf(y as f64) as f32
}

/// Sine, cosine, arc cosine, hyperbolic tangent and e^x for f32, computed in f64 and rounded once, for the same reason.
pub fn sinf32(x: f32) -> f32 {
    (x as f64).sin() as f32
}

pub fn cosf32(x: f32) -> f32 {
    (x as f64).cos() as f32
}

pub fn acosf32(x: f32) -> f32 {
    (x as f64).acos() as f32
}

pub fn tanhf32(x: f32) -> f32 {
    (x as f64).tanh() as f32
}

pub fn expf32(x: f32) -> f32 {
    (x as f64).exp() as f32
}

/// A colour of 0 to 1 as a byte: the nearest, halves up, and what is outside 0 to 1 cut to it. `f32::round` calls the C
/// library's roundf, and MinGW's gives 1 for 0.49999997, so a picture could differ between Windows and Linux.
#[inline]
pub fn to_byte(v: f32) -> u8 {
    // (exact in f64, and the cast cuts to 0..=255)
    ((v * 255.0) as f64 + 0.5) as u8
}

/// a b + c, rounded once (as an FMA instruction computes it).
#[inline]
pub fn fma32(a: f32, b: f32, c: f32) -> f32 {
    let p = a as f64 * b as f64;
    let c = c as f64;
    let s = p + c;
    if !s.is_finite() {
        return s as f32;
    }
    // the sum's rounding error (TwoSum: exact)
    let bb = s - p;
    let err = (p - (s - bb)) + (c - bb);
    if err == 0.0 || s.to_bits() & 1 == 1 {
        return s as f32;
    }
    // inexact with an even last bit: the other neighbour, towards the exact sum
    let bits = s.to_bits();
    let odd = if (err > 0.0) == (s > 0.0) { bits + 1 } else { bits - 1 };
    f64::from_bits(odd) as f32
}

#[cfg(test)]
mod tests {
    use super::{fma32, to_byte};

    #[test]
    fn colours_round_to_the_nearest_byte() {
        for b in 0..=255u8 {
            assert_eq!(to_byte(b as f32 / 255.0), b);
        }
        // a colour that comes to just under a half, which MinGW's roundf takes up to 1
        let v = (0..8)
            .map(|k| f32::from_bits((0.5f32 / 255.0).to_bits() - k))
            .find(|v| v * 255.0 == 0.499_999_97)
            .unwrap();
        assert_eq!(to_byte(v), 0);
        assert_eq!([-0.3, 1.2, f32::NAN, f32::INFINITY].map(to_byte), [0, 255, 0, 255]);
        // as rounding to the nearest and clamping, on systems whose roundf is right
        #[cfg(not(windows))]
        for bits in (0..0x4000_0000u32).step_by(997) {
            let v = f32::from_bits(bits);
            assert_eq!(to_byte(v), (v * 255.0).round().clamp(0.0, 255.0) as u8, "{v:e}");
        }
    }

    /// Against the processor's FMA instruction (on Linux, f32::mul_add is glibc's fmaf: one rounding), over random
    /// operands of every size and the cases where the rounding is hardest.
    #[test]
    fn matches_one_rounding() {
        let hw = |a: f32, b: f32, c: f32| a.mul_add(b, c);
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut checked = 0;
        for i in 0..4_000_000 {
            let r = next();
            // random bit patterns (all exponents, signs, subnormals), and values near one another (cancellation)
            let (a, b, c) = if i % 2 == 0 {
                (
                    f32::from_bits(r as u32),
                    f32::from_bits((r >> 32) as u32),
                    f32::from_bits(next() as u32),
                )
            } else {
                let a = f32::from_bits(0x3f80_0000 | (r as u32 & 0x7f_ffff));
                let b = f32::from_bits(0x3f80_0000 | ((r >> 32) as u32 & 0x7f_ffff));
                (a, b, -(a * b) * f32::from_bits(0x3f80_0000 | (next() as u32 & 0xff)))
            };
            let (want, got) = (hw(a, b, c), fma32(a, b, c));
            if want.is_nan() {
                assert!(got.is_nan(), "{a:e} {b:e} {c:e}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{a:e} * {b:e} + {c:e}");
            }
            checked += 1;
        }
        assert_eq!(checked, 4_000_000);
        // exact cases, signed zeros, infinities
        for (a, b, c) in [
            (0.5f32, 2.0, -1.0),
            (-0.0, 1.0, 0.0),
            (1e30, 1e30, -1e30),
            (f32::MAX, 2.0, 0.0),
        ] {
            assert_eq!(fma32(a, b, c).to_bits(), hw(a, b, c).to_bits(), "{a:e} {b:e} {c:e}");
        }
    }
}
