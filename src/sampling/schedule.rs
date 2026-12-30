//! Noise schedules (the standard schedulers, k-diffusion's `get_sigmas_*`), over a model's sampling table, in f32
//! where torch computes in f32. Plus FLUX.2's own schedule (its empirical mu), which Klein uses.

/// A model's sampling table: how its timesteps map to sigmas (every family here is a flow model).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModelSampling {
    /// A discrete flow: 1000 timesteps, sigma = shift t / (1 + (shift - 1) t) (MOSS-Image: shift 5, multiplier 1).
    DiscreteFlow { shift: f32, multiplier: f32 },
    /// FLUX's: 10000 timesteps, sigma = e^shift / (e^shift + 1/t - 1) (FLUX.2 Klein: shift 2.02).
    Flux { shift: f32 },
}

/// The schedulers a sampler can take: the standard ones, then FLUX.2's own, Qwen-Image 2.1 Turbo's, Ideogram 4.6's and
/// LTX-2.5's three.
pub const SCHEDULERS: [&str; 15] = [
    "simple",
    "sgm_uniform",
    "karras",
    "exponential",
    "ddim_uniform",
    "beta",
    "normal",
    "linear_quadratic",
    "kl_optimal",
    "flux2",
    "turbo",
    "ideogram",
    "distilled",
    "distilled refine",
    "ltx",
];

impl ModelSampling {
    fn timesteps(&self) -> usize {
        match self {
            ModelSampling::DiscreteFlow { .. } => 1000,
            ModelSampling::Flux { .. } => 10000,
        }
    }

    /// The sigma at timestep `t` (torch's f32 arithmetic).
    pub fn sigma(&self, t: f32) -> f32 {
        match *self {
            ModelSampling::DiscreteFlow { shift, multiplier } => {
                let t = t / multiplier;
                if shift == 1.0 {
                    t
                } else {
                    shift * t / (1.0 + (shift - 1.0) * t)
                }
            }
            // (torch computes `scalar / tensor` as the tensor's reciprocal times the scalar)
            ModelSampling::Flux { shift } => {
                let e = (shift as f64).exp() as f32;
                (1.0 / (e + (1.0 / t - 1.0))) * e
            }
        }
    }

    /// The timestep of `sigma`.
    pub fn timestep(&self, sigma: f32) -> f32 {
        match *self {
            ModelSampling::DiscreteFlow { multiplier, .. } => sigma * multiplier,
            ModelSampling::Flux { .. } => sigma,
        }
    }

    /// The table: the sigma at each of the timesteps 1/n .. 1 (times the multiplier), ascending.
    pub fn table(&self) -> Vec<f32> {
        let n = self.timesteps();
        (1..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                match *self {
                    ModelSampling::DiscreteFlow { multiplier, .. } => self.sigma(t * multiplier),
                    ModelSampling::Flux { .. } => self.sigma(t),
                }
            })
            .collect()
    }

    /// The sigma at a fraction of sampling done.
    pub fn percent_to_sigma(&self, p: f64) -> f64 {
        if p <= 0.0 {
            return match self {
                ModelSampling::DiscreteFlow { .. } => 999_999_999.9,
                ModelSampling::Flux { .. } => 1.0,
            };
        }
        if p >= 1.0 {
            return 0.0;
        }
        match *self {
            ModelSampling::DiscreteFlow { shift, .. } => {
                let (s, t) = (shift as f64, 1.0 - p);
                s * t / (1.0 + (s - 1.0) * t)
            }
            ModelSampling::Flux { shift } => {
                let e = (shift as f64).exp();
                e / (e + (1.0 / (1.0 - p) - 1.0))
            }
        }
    }
}

/// torch.linspace(start, end, n) in f32 as torch 2.13 computes it on the CPU: the step in f32, then each value as one
/// fused multiply-add, the first half counted up from start and the rest down from end (checked against torch).
fn linspace(start: f32, end: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f32;
    let half = n / 2;
    (0..n)
        .map(|i| {
            if i < half {
                crate::fma::fma32(step, i as f32, start)
            } else {
                crate::fma::fma32(-step, (n - 1 - i) as f32, end)
            }
        })
        .collect()
}

/// The regularized incomplete beta function I_x(a, b) (Lentz's continued fraction, in f64).
fn beta_inc(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let front = (a * x.ln() + b * (1.0 - x).ln() - ln_beta).exp();
    // the continued fraction converges for x < (a + 1) / (a + b + 2); otherwise by symmetry
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - beta_inc(1.0 - x, b, a);
    }
    let tiny = 1e-300;
    let (mut f, mut c, mut d) = (1.0, 1.0, 0.0);
    for i in 0..400 {
        let m = (i / 2) as f64;
        let num = if i == 0 {
            1.0
        } else if i % 2 == 0 {
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        } else {
            -((a + m) * (a + b + m) * x) / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
        };
        d = 1.0 + num * d;
        if d.abs() < tiny {
            d = tiny;
        }
        d = 1.0 / d;
        c = 1.0 + num / c;
        if c.abs() < tiny {
            c = tiny;
        }
        let cd = c * d;
        f *= cd;
        if (1.0 - cd).abs() < 1e-15 {
            break;
        }
    }
    front * (f - 1.0) / a
}

/// ln Γ(x), Lanczos (g 7, 9 terms), x > 0.
fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The beta distribution's quantile (scipy.stats.beta.ppf), by bisection on beta_inc.
fn beta_ppf(q: f64, a: f64, b: f64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    if q >= 1.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if beta_inc(mid, a, b) < q { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// The schedule `name` for `steps` steps: the sigmas, from the largest down, ending in 0 (`flux2` is FLUX.2's own
/// schedule, for an image of `pixels`; LTX-2.5's is for a latent of that many cells).
pub fn schedule(name: &str, m: &ModelSampling, steps: usize, pixels: usize) -> Option<Vec<f32>> {
    let table = m.table();
    let (smin, smax) = (table[0], *table.last().unwrap());
    let n = table.len();
    Some(match name {
        "simple" => {
            let ss = n as f64 / steps as f64;
            let mut s: Vec<f32> = (0..steps).map(|x| table[n - 1 - (x as f64 * ss) as usize]).collect();
            s.push(0.0);
            s
        }
        "ddim_uniform" => {
            let mut steps = steps;
            let mut s = vec![];
            if (table[1] as f64).abs() <= 0.00001 {
                steps += 1;
            } else {
                s.push(0.0);
            }
            let ss = (n / steps).max(1);
            let mut x = 1;
            while x < n {
                s.push(table[x]);
                x += ss;
            }
            s.reverse();
            s
        }
        "normal" | "sgm_uniform" => {
            let (start, end) = (m.timestep(smax), m.timestep(smin));
            let mut append_zero = true;
            let ts = if name == "sgm_uniform" {
                let mut t = linspace(start, end, steps + 1);
                t.pop();
                t
            } else {
                let mut steps = steps;
                if (m.sigma(end) as f64).abs() <= 0.00001 {
                    steps += 1;
                    append_zero = false;
                }
                linspace(start, end, steps)
            };
            let mut s: Vec<f32> = ts.iter().map(|t| m.sigma(*t)).collect();
            if append_zero {
                s.push(0.0);
            }
            s
        }
        "karras" => {
            let rho = 7.0f64;
            let (min_inv, max_inv) = (
                (smin as f64).powf(1.0 / rho) as f32,
                (smax as f64).powf(1.0 / rho) as f32,
            );
            let mut s: Vec<f32> = linspace(0.0, 1.0, steps)
                .iter()
                .map(|r| crate::fma::powf32(max_inv + r * (min_inv - max_inv), 7.0))
                .collect();
            s.push(0.0);
            s
        }
        "exponential" => {
            let mut s: Vec<f32> = linspace((smax as f64).ln() as f32, (smin as f64).ln() as f32, steps)
                .iter()
                .map(|v| crate::fma::expf32(*v))
                .collect();
            s.push(0.0);
            s
        }
        "beta" => {
            let total = (n - 1) as f64;
            let mut s = vec![];
            let mut last = -1.0;
            for i in 0..steps {
                let q = 1.0 - i as f64 / steps as f64;
                let t = (beta_ppf(q, 0.6, 0.6) * total).round_ties_even();
                if t != last {
                    s.push(table[t as usize]);
                }
                last = t;
            }
            s.push(0.0);
            s
        }
        "linear_quadratic" => {
            let s: Vec<f64> = if steps == 1 {
                vec![1.0, 0.0]
            } else {
                let threshold = 0.025f64;
                let linear_steps = steps / 2;
                let mut sched: Vec<f64> = (0..linear_steps)
                    .map(|i| i as f64 * threshold / linear_steps as f64)
                    .collect();
                let diff = linear_steps as f64 - threshold * steps as f64;
                let quadratic_steps = (steps - linear_steps) as f64;
                let qc = diff / (linear_steps as f64 * quadratic_steps * quadratic_steps);
                let lc = threshold / linear_steps as f64 - 2.0 * diff / (quadratic_steps * quadratic_steps);
                let constant = qc * (linear_steps * linear_steps) as f64;
                sched.extend((linear_steps..steps).map(|i| qc * (i * i) as f64 + lc * i as f64 + constant));
                sched.push(1.0);
                sched.iter().map(|x| 1.0 - x).collect()
            };
            s.iter().map(|v| *v as f32 * smax).collect()
        }
        "kl_optimal" => {
            let (amin, amax) = ((smin as f64).atan() as f32, (smax as f64).atan() as f32);
            let mut s: Vec<f32> = (0..steps)
                .map(|i| {
                    let a = i as f32 / (steps - 1) as f32;
                    // (in f64, rounded once: f32's tan is the C library's, which differs between systems)
                    ((a * amin + (1.0 - a) * amax) as f64).tan() as f32
                })
                .collect();
            s.push(0.0);
            s
        }
        "flux2" => crate::models::flux2::sampler::sigmas(steps, pixels, 1),
        "turbo" => crate::models::qi21::sampler::turbo_sigmas(steps),
        "ideogram" => crate::models::ideogram::sampler::sigmas(steps, pixels),
        "distilled" => crate::models::ltx::sampler::distilled(steps),
        "distilled refine" => crate::models::ltx::sampler::refine(steps),
        "ltx" => crate::models::ltx::sampler::sigmas(steps, pixels),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::fixture::SCHEDULES;

    fn family(name: &str) -> ModelSampling {
        match name {
            "moss" => ModelSampling::DiscreteFlow {
                shift: 5.0,
                multiplier: 1.0,
            },
            _ => ModelSampling::Flux { shift: 2.02 },
        }
    }

    #[test]
    fn schedules_match_the_recorded_sigmas() {
        let mut worst: Vec<(String, usize, f32)> = vec![];
        for (fam, name, steps, want) in SCHEDULES {
            let got = schedule(name, &family(fam), *steps, 0).unwrap();
            assert_eq!(got.len(), want.len(), "{fam} {name} {steps}: {got:?} vs {want:?}");
            let ulps = got
                .iter()
                .zip(*want)
                .map(|(g, w)| {
                    if g.is_nan() && w.is_nan() {
                        0
                    } else {
                        (g.to_bits() as i64 - w.to_bits() as i64).unsigned_abs()
                    }
                })
                .max()
                .unwrap_or(0);
            // exponential and kl_optimal: torch's exp and tan are SLEEF's vector functions, which can round a last bit
            // differently from the C library's; one ulp of a sigma (1e-7) is allowed there, nothing elsewhere
            let allowed = if matches!(*name, "exponential" | "kl_optimal") {
                1
            } else {
                0
            };
            if ulps > allowed {
                worst.push((format!("{fam} {name}"), *steps, ulps as f32));
            }
        }
        assert!(
            worst.is_empty(),
            "sigmas differing from the recorded ones (in f32 ulps): {worst:?}"
        );
    }
}
