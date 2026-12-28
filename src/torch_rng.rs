//! PyTorch's CPU `torch.randn` for float32, bit for bit, so a seed gives the starting noise `torch.manual_seed(seed)`,
//! then `torch.randn(shape)` on the CPU gives. Ported from torch 2.13's ATen:
//! - the generator: mt19937 (`MT19937RNGEngine.h`), seeded from the seed's low 32 bits;
//! - a float uniform: the low 24 bits of one draw, times 2^-24 (`uniform_real`);
//! - 16 values or more (`normal_fill`): every value drawn as a uniform first, then Box-Muller on each block of 16 (the
//!   first 8 values paired with the next 8: cos to the first, sin to the second), and when the count is not a multiple
//!   of 16 the last 16 values drawn again and transformed. Box-Muller is the AVX2 kernel's (`NormalFill16<float>`):
//!   its log and sin/cos are avx_mathfun's Cephes polynomials, not the C library's, so they are ported here operation
//!   for operation, in f32;
//! - fewer than 16 (`normal_distribution<double>`): Box-Muller in f64 from 53-bit uniforms, the second value of each
//!   pair kept for the next draw.
//!
//! torch picks the AVX2 kernel on a CPU with AVX2 and without AVX-512 (`torch.backends.cpu.get_cpu_capability()` says
//! "AVX2"); on an AVX-512 machine its plain kernel uses the C library's log, sin and cos, whose last bits can differ.
//! This port is the AVX2 kernel's.

// the constants as avx_mathfun and cephes write them (and the fixture as torch printed it)
#![allow(clippy::excessive_precision)]

/// PyTorch's mt19937 (the standard Mersenne Twister, seeded with init_genrand from 32 bits).
pub struct Mt19937 {
    state: [u32; N],
    left: usize,
    next: usize,
}

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UMASK: u32 = 0x80000000;
const LMASK: u32 = 0x7fffffff;

impl Mt19937 {
    /// `torch.manual_seed(seed)`'s generator (the seed's low 32 bits).
    pub fn new(seed: u64) -> Mt19937 {
        let mut state = [0u32; N];
        state[0] = seed as u32;
        for j in 1..N {
            state[j] = 1812433253u32
                .wrapping_mul(state[j - 1] ^ (state[j - 1] >> 30))
                .wrapping_add(j as u32);
        }
        Mt19937 {
            state,
            left: 1,
            next: 0,
        }
    }

    fn twist(u: u32, v: u32) -> u32 {
        (((u & UMASK) | (v & LMASK)) >> 1) ^ if v & 1 != 0 { MATRIX_A } else { 0 }
    }

    fn next_state(&mut self) {
        let s = &mut self.state;
        for j in 0..N - M {
            s[j] = s[j + M] ^ Self::twist(s[j], s[j + 1]);
        }
        for j in N - M..N - 1 {
            s[j] = s[j + M - N] ^ Self::twist(s[j], s[j + 1]);
        }
        s[N - 1] = s[M - 1] ^ Self::twist(s[N - 1], s[0]);
        self.left = N;
        self.next = 0;
    }

    /// The next 32 bits.
    pub fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }

    /// A float uniform in [0, 1): 24 bits.
    fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & 0xffffff) as f32 * (1.0 / 16777216.0)
    }

    /// A double uniform in [0, 1): 53 bits of a 64-bit draw (the first 32 bits high).
    fn uniform_f64(&mut self) -> f64 {
        let hi = self.next_u32() as u64;
        let lo = self.next_u32() as u64;
        ((hi << 32 | lo) & ((1u64 << 53) - 1)) as f64 * (1.0 / 9007199254740992.0)
    }
}

/// Which of the AVX2 kernel's multiplies and adds the compiler fused into one rounding (GCC contracts the intrinsics'
/// `_mm256_mul_ps` and `_mm256_add_ps` into FMAs where it can; where two multiplies feed one add, either may be the
/// fused one). Each field: 0 two roundings, 1 the first fused form noted, 2 the second.
#[derive(Clone, Copy, Debug)]
pub struct Fuse {
    /// log: the polynomial's multiply-adds (y x + p)
    log_poly: u8,
    /// log: y x z + e q1: 1 fma(e, q1, y x z), 2 fma(y x, z, e q1)
    log_q1: u8,
    /// log: y - z / 2: 1 fma(-z, 0.5, y)
    log_half: u8,
    /// log: (x + y) + e q2: 1 fma(e, q2, x + y)
    log_q2: u8,
    /// sincos: x - y DP_i (each of three)
    dp: u8,
    /// cos: the polynomial's multiply-adds
    cos_poly: u8,
    /// cos: c z z - z / 2: 1 fma(-z, 0.5, c z z), 2 fma(c z, z, -(z / 2))
    cos_half: u8,
    /// sin: the polynomial's multiply-adds
    sin_poly: u8,
    /// sin: s z x + x: 1 fma(s z, x, x)
    sin_x: u8,
}

/// The fusing torch 2.13's AVX2 build has: found by trying every fusing against its draws, and held since by the test
/// below on 14 seeds and shapes (`draws_are_torchs_bit_for_bit`). For another torch build, `examples/randn_check`
/// compares the draws value for value, and the fields above are the forms to try.
/// (Where a choice changes no value, because the product is exact (z / 2, the DP and q2 products), it is the fused form, as
/// GCC contracts wherever it can.)
pub const TORCH_FUSE: Fuse = Fuse {
    log_poly: 1,
    log_q1: 2,
    log_half: 1,
    log_q2: 1,
    dp: 1,
    cos_poly: 1,
    cos_half: 2,
    sin_poly: 1,
    sin_x: 1,
};

// (not f32::mul_add: the C library's fmaf, which MinGW does not round once; see crate::fma)
use crate::fma::fma32;

/// a b + c, fused (one rounding) or not.
#[inline(always)]
fn ma(fused: bool, a: f32, b: f32, c: f32) -> f32 {
    if fused { fma32(a, b, c) } else { a * b + c }
}

const SQRTHF: f32 = std::f32::consts::FRAC_1_SQRT_2;
const LOG_P: [f32; 9] = [
    7.0376836292E-2,
    -1.1514610310E-1,
    1.1676998740E-1,
    -1.2420140846E-1,
    1.4249322787E-1,
    -1.6668057665E-1,
    2.0000714765E-1,
    -2.4999993993E-1,
    3.3333331174E-1,
];
const LOG_Q1: f32 = -2.12194440e-4;
const LOG_Q2: f32 = 0.693359375;

/// avx_mathfun's `log256_ps` for one lane (x > 0).
#[inline(always)]
fn log_cephes(f: &Fuse, x: f32) -> f32 {
    let x = x.max(f32::from_bits(0x00800000));
    let bits = x.to_bits();
    let mut e = ((bits >> 23) as i32 - 0x7f) as f32 + 1.0;
    // the mantissa as [0.5, 1)
    let mut x = f32::from_bits((bits & !0x7f800000) | 0.5f32.to_bits());
    let small = x < SQRTHF;
    let tmp = if small { x } else { 0.0 };
    x -= 1.0;
    e -= if small { 1.0 } else { 0.0 };
    x += tmp;
    let z = x * x;
    let mut y = LOG_P[0];
    for p in &LOG_P[1..] {
        y = ma(f.log_poly == 1, y, x, *p);
    }
    y *= x;
    y = match f.log_q1 {
        0 => y * z + e * LOG_Q1,
        1 => fma32(e, LOG_Q1, y * z),
        _ => fma32(y, z, e * LOG_Q1),
    };
    y = ma(f.log_half == 1, -z, 0.5, y);
    if f.log_q2 == 1 {
        fma32(e, LOG_Q2, x + y)
    } else {
        (x + y) + e * LOG_Q2
    }
}

const DP: [f32; 3] = [-0.78515625, -2.4187564849853515625e-4, -3.77489497744594108e-8];
const SINCOF: [f32; 3] = [-1.9515295891E-4, 8.3321608736E-3, -1.6666654611E-1];
const COSCOF: [f32; 3] = [2.443315711809948E-005, -1.388731625493765E-003, 4.166664568298827E-002];
const FOPI: f32 = 1.27323954473516;

/// avx_mathfun's `sincos256_ps` for one lane: (sin, cos).
#[inline(always)]
fn sincos_cephes(f: &Fuse, x: f32) -> (f32, f32) {
    let sign_sin = x.to_bits() & 0x80000000;
    let mut x = x.abs();
    // the octant, rounded up to even
    let mut j = (x * FOPI) as i32;
    j = (j + 1) & !1;
    let y = j as f32;
    let swap_sin = ((j & 4) as u32) << 29;
    let poly2 = (j & 2) == 0;
    // x - y pi/4 in three parts
    for d in DP {
        x = ma(f.dp == 1, y, d, x);
    }
    let sign_cos = ((!(j - 2) & 4) as u32) << 29;
    let sign_sin = sign_sin ^ swap_sin;
    let z = x * x;
    // cos polynomial
    let mut c = COSCOF[0];
    c = ma(f.cos_poly == 1, c, z, COSCOF[1]);
    c = ma(f.cos_poly == 1, c, z, COSCOF[2]);
    c *= z;
    c = match f.cos_half {
        0 => c * z - z * 0.5,
        1 => fma32(-z, 0.5, c * z),
        _ => fma32(c, z, -(z * 0.5)),
    };
    c += 1.0;
    // sin polynomial
    let mut s = SINCOF[0];
    s = ma(f.sin_poly == 1, s, z, SINCOF[1]);
    s = ma(f.sin_poly == 1, s, z, SINCOF[2]);
    s *= z;
    s = ma(f.sin_x == 1, s, x, x);
    // select: the sine is the sin polynomial where poly2, else the cos one (and the cosine the other way)
    let (ysin, ycos) = if poly2 { (s, c) } else { (c, s) };
    (
        f32::from_bits(ysin.to_bits() ^ sign_sin),
        f32::from_bits(ycos.to_bits() ^ sign_cos),
    )
}

/// The AVX2 kernel's Box-Muller on 16 uniforms in place (mean 0, std 1).
fn normal_fill_16(f: &Fuse, d: &mut [f32]) {
    const TWO_PI: f32 = (2.0 * std::f64::consts::PI) as f32;
    for j in 0..8 {
        let u1 = 1.0 - d[j];
        let u2 = d[j + 8];
        let radius = (-2.0 * log_cephes(f, u1)).sqrt();
        let (s, c) = sincos_cephes(f, TWO_PI * u2);
        // (fmadd(n, std 1, mean 0) is n exactly)
        d[j] = radius * c;
        d[j + 8] = radius * s;
    }
}

/// `torch.randn(n)` (float32, CPU) after `torch.manual_seed(seed)`.
pub fn randn(seed: u64, n: usize) -> Vec<f32> {
    randn_with(&TORCH_FUSE, seed, n)
}

/// Several `torch.randn` in a row, of `ns` values each, after one `torch.manual_seed(seed)`.
pub fn randn_parts(seed: u64, ns: &[usize]) -> Vec<Vec<f32>> {
    let mut g = Mt19937::new(seed);
    ns.iter().map(|n| randn_from(&TORCH_FUSE, &mut g, *n)).collect()
}

fn randn_with(f: &Fuse, seed: u64, n: usize) -> Vec<f32> {
    randn_from(f, &mut Mt19937::new(seed), n)
}

fn randn_from(f: &Fuse, g: &mut Mt19937, n: usize) -> Vec<f32> {
    if n < 16 {
        let mut out = Vec::with_capacity(n);
        let mut cached: Option<f64> = None;
        for _ in 0..n {
            let v = match cached.take() {
                Some(v) => v,
                None => {
                    let u1 = g.uniform_f64();
                    let u2 = g.uniform_f64();
                    let r = (-2.0 * (-u2).ln_1p()).sqrt();
                    let theta = 2.0 * std::f64::consts::PI * u1;
                    cached = Some(r * theta.sin());
                    r * theta.cos()
                }
            };
            out.push(v as f32);
        }
        return out;
    }
    let mut d: Vec<f32> = (0..n).map(|_| g.uniform_f32()).collect();
    for i in (0..n - 15).step_by(16) {
        normal_fill_16(f, &mut d[i..i + 16]);
    }
    if !n.is_multiple_of(16) {
        let t = &mut d[n - 16..];
        for v in t.iter_mut() {
            *v = g.uniform_f32();
        }
        normal_fill_16(f, t);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("torch_rng_fixture.rs");

    fn fnv(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf29ce484222325u64, |h, x| {
            (h ^ *x as u64).wrapping_mul(0x100000001b3)
        })
    }

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn the_generator_is_the_reference_mersenne_twister() {
        // init_genrand(5489)'s first outputs (the C++ standard's mt19937 default; its 10000th is 4123659995)
        let mut g = Mt19937::new(5489);
        assert_eq!(g.next_u32(), 3499211612);
        assert_eq!(g.next_u32(), 581869302);
        let mut g = Mt19937::new(5489);
        let v = (0..10000).map(|_| g.next_u32()).last().unwrap();
        assert_eq!(v, 4123659995);
    }

    #[test]
    fn draws_are_torchs_bit_for_bit() {
        for (seed, n, head, tail, first) in FIXTURE {
            let b = bytes(&randn(*seed, *n));
            let k = b.len().min(65536);
            assert_eq!(
                &randn(*seed, *n)[..4.min(*n)],
                &first[..4.min(*n)],
                "seed {seed}, {n} values: the first values"
            );
            assert_eq!(fnv(&b[..k]), *head, "seed {seed}, {n} values: the start");
            assert_eq!(fnv(&b[b.len() - k..]), *tail, "seed {seed}, {n} values: the end");
        }
    }
}
