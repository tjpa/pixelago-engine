//! The deterministic samplers (Euler, Heun, DPM++ 2M, UniPC with variants bh1 and bh2, res_multistep),
//! ER-SDE-Solver-3 and ancestral Euler, written once over a model's prediction: its velocity for the prompt and the negative prompt and the
//! CFG scale (`Pred`), whose denoised estimate is x - sigma v. Each family's model call (guidance, control, references)
//! stays in its closure. Step coefficients are worked out on the CPU in f64; the tensors are combined on the GPU
//! (kernels/sampling.cu).
//!
//! Euler steps on the velocity (x += dt v, the step k-diffusion takes through the denoised estimate, without its
//! round trip), as the engine's samplers always have; the others use the denoised estimate as k-diffusion writes them.

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::sampling::schedule::ModelSampling;
use crate::tensor::{DType, Tensor};

pub(crate) static SAMPLING: KernelSource = KernelSource {
    name: "sampling",
    src: include_str!("../../kernels/sampling.cu"),
    no_fma: false,
};

/// A model's prediction at one point: its velocity for the prompt (`vc`) and the negative prompt (`vu`, none without
/// guidance), guided as vu + cfg (vc - vu).
pub struct Pred {
    pub vc: Tensor,
    pub vu: Option<Tensor>,
    pub cfg: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    Euler,
    Heun,
    Dpmpp2m,
    UniPc,
    UniPcBh2,
    /// res_multistep (eta 0): Euler at the first and the last step, the exponential second-order multistep
    /// step (arXiv 2308.02157) between
    ResMultistep,
    /// stochastic: it adds noise each step (`noise`), the engine's own
    ErSde,
    /// stochastic, for flow models: an Euler step past the next sigma, and noise back up to it
    EulerAncestral,
}

/// The samplers by name, in the order Sample lists them.
pub const SAMPLERS: [(&str, Sampler); 8] = [
    ("euler", Sampler::Euler),
    ("heun", Sampler::Heun),
    ("dpmpp_2m", Sampler::Dpmpp2m),
    ("uni_pc", Sampler::UniPc),
    ("uni_pc_bh2", Sampler::UniPcBh2),
    ("er_sde", Sampler::ErSde),
    ("res_multistep", Sampler::ResMultistep),
    ("euler_ancestral", Sampler::EulerAncestral),
];

/// The model, at a latent and a sigma.
pub type Model<'a> = dyn FnMut(&Tensor, f32) -> Result<Pred> + 'a;

/// o = sum of c t (up to 6 terms).
pub fn lincomb(e: &Engine, o: &Tensor, terms: &[(f64, &Tensor)]) -> Result<()> {
    ensure!(!terms.is_empty() && terms.len() <= 6, "lincomb: {} terms", terms.len());
    let n = o.numel() as i64;
    let mut p = [0u64; 6];
    let mut c = [0f32; 6];
    for (i, (ci, t)) in terms.iter().enumerate() {
        ensure!(
            t.numel() == o.numel() && t.dt == DType::F32,
            "lincomb: {:?} into {:?}",
            t.shape,
            o.shape
        );
        p[i] = t.ptr();
        c[i] = *ci as f32;
    }
    let op = o.ptr();
    let f = e.dev.function(&SAMPLING, "lincomb")?;
    launch(
        &e.dev,
        &f,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [
            arg(&op),
            arg(&p[0]),
            arg(&p[1]),
            arg(&p[2]),
            arg(&p[3]),
            arg(&p[4]),
            arg(&p[5]),
            arg(&c[0]),
            arg(&c[1]),
            arg(&c[2]),
            arg(&c[3]),
            arg(&c[4]),
            arg(&c[5]),
            arg(&n),
        ],
    )
}

/// A new tensor: the sum of c t.
fn comb(e: &Engine, terms: &[(f64, &Tensor)]) -> Result<Tensor> {
    let o = Tensor::alloc(&e.dev, DType::F32, terms[0].1.shape.clone())?;
    lincomb(e, &o, terms)?;
    Ok(o)
}

/// The denoised estimate x - sigma v of a prediction at x.
fn denoised(e: &Engine, x: &Tensor, p: &Pred, sigma: f32) -> Result<Tensor> {
    let o = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
    let (xp, cp, up, op, n) = (
        x.ptr(),
        p.vc.ptr(),
        p.vu.as_ref().map_or(0, |t| t.ptr()),
        o.ptr(),
        x.numel() as i64,
    );
    let f = e.dev.function(&SAMPLING, "denoised")?;
    launch(
        &e.dev,
        &f,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&cp),
            arg(&up),
            arg(&p.cfg),
            arg(&sigma),
            arg(&op),
            arg(&n),
        ],
    )?;
    Ok(o)
}

/// Inpainting: a latent kept outside a mask while the rest is sampled. `mask` is the latent's size without its
/// channels ([h, w], 1 where sampled, 0 where kept, values between blending the two), `latent` the latent kept, and
/// `noise` the noise sampling started from (before the first sigma mixed in any latent).
pub struct Inpaint {
    pub mask: Tensor,
    pub latent: Tensor,
    pub noise: Tensor,
}

impl Inpaint {
    /// The model as inpainting sees it at `x` and sigma `s`: called where the mask samples on `x`, and elsewhere on the
    /// kept latent noised to `s` (s noise + (1 - s) latent); its denoised estimate is then the kept latent outside the
    /// mask, given back as the velocity from `x` toward that estimate (so a step to sigma 0 lands on the kept latent).
    fn call(&self, e: &Engine, model: &mut Model, x: &Tensor, s: f32) -> Result<Pred> {
        ensure!(
            s.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater),
            "inpainting: the model called at sigma {s}"
        );
        let n = x.numel() as i64;
        let plane = self.mask.numel() as i64;
        ensure!(
            self.latent.shape == x.shape && self.noise.shape == x.shape && n % plane == 0,
            "inpainting: the latent is {:?}, the kept latent {:?}, the noise {:?} and the mask {:?}",
            x.shape,
            self.latent.shape,
            self.noise.shape,
            self.mask.shape
        );
        let xin = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
        let (op, xp, np, lp, mp) = (xin.ptr(), x.ptr(), self.noise.ptr(), self.latent.ptr(), self.mask.ptr());
        launch(
            &e.dev,
            &e.dev.function(&SAMPLING, "inpaint_in")?,
            (blocks_for(x.numel()), 1, 1),
            256,
            0,
            &mut [
                arg(&op),
                arg(&xp),
                arg(&np),
                arg(&lp),
                arg(&mp),
                arg(&s),
                arg(&plane),
                arg(&n),
            ],
        )?;
        let p = model(&xin, s)?;
        let v = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
        let (vp, ip, cp, up) = (v.ptr(), xin.ptr(), p.vc.ptr(), p.vu.as_ref().map_or(0, |t| t.ptr()));
        launch(
            &e.dev,
            &e.dev.function(&SAMPLING, "inpaint_out")?,
            (blocks_for(x.numel()), 1, 1),
            256,
            0,
            &mut [
                arg(&vp),
                arg(&xp),
                arg(&ip),
                arg(&cp),
                arg(&up),
                arg(&p.cfg),
                arg(&lp),
                arg(&mp),
                arg(&s),
                arg(&plane),
                arg(&n),
            ],
        )?;
        Ok(Pred {
            vc: v,
            vu: None,
            cfg: 1.0,
        })
    }
}

/// Samples from `x` (the starting latent, noise times the first sigma), in place, over `sigmas` (from the largest down
/// to 0). `model` is called at each point the sampler needs; `noise(step)` gives the noise a stochastic one adds after a step; `each(step,
/// steps, x)` is called after every step (from 1), and an error from it ends sampling. With `inpaint` the latent is
/// kept outside its mask (`Inpaint::call`).
#[allow(clippy::too_many_arguments)]
pub fn sample(
    e: &Engine,
    kind: Sampler,
    ms: &ModelSampling,
    x: &Tensor,
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    model: &mut Model,
    noise: &mut dyn FnMut(usize) -> Result<Tensor>,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    ensure!(sigmas.len() >= 2, "sampling needs at least one step");
    ensure!(x.dt == DType::F32, "sampling: the latent is {:?}", x.dt);
    let mut masked;
    let model: &mut Model = match inpaint {
        Some(ip) => {
            masked = |x: &Tensor, s: f32| ip.call(e, model, x, s);
            &mut masked
        }
        None => model,
    };
    match kind {
        Sampler::Euler => euler(e, x, sigmas, model, each),
        Sampler::Heun => heun(e, x, sigmas, model, each),
        Sampler::Dpmpp2m => dpmpp_2m(e, x, sigmas, model, each),
        Sampler::UniPc => uni_pc(e, x, sigmas, false, model, each),
        Sampler::UniPcBh2 => uni_pc(e, x, sigmas, true, model, each),
        Sampler::ResMultistep => res_multistep(e, x, sigmas, model, each),
        Sampler::ErSde => er_sde(e, ms, x, sigmas, model, noise, each),
        Sampler::EulerAncestral => euler_ancestral(e, x, sigmas, model, noise, each),
    }
}

fn euler(
    e: &Engine,
    x: &Tensor,
    s: &[f32],
    model: &mut Model,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = s.len() - 1;
    let f = e.dev.function(&SAMPLING, "euler_step")?;
    for k in 0..steps {
        let p = model(x, s[k])?;
        let (xp, cp, up, dt, n) = (
            x.ptr(),
            p.vc.ptr(),
            p.vu.as_ref().map_or(0, |t| t.ptr()),
            s[k + 1] - s[k],
            x.numel() as i64,
        );
        launch(
            &e.dev,
            &f,
            (blocks_for(x.numel()), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&cp), arg(&up), arg(&p.cfg), arg(&dt), arg(&n)],
        )?;
        each(k + 1, steps, x)?;
    }
    Ok(())
}

fn heun(
    e: &Engine,
    x: &Tensor,
    s: &[f32],
    model: &mut Model,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = s.len() - 1;
    for k in 0..steps {
        let (sig, next) = (s[k] as f64, s[k + 1] as f64);
        let d = denoised(e, x, &model(x, s[k])?, s[k])?;
        let dt = next - sig;
        if s[k + 1] == 0.0 {
            // Euler: x + dt (x - D) / sigma
            lincomb(e, x, &[(1.0 + dt / sig, x), (-dt / sig, &d)])?;
        } else {
            // Heun: the Euler point, the model there, and the mean of the two slopes
            let x2 = comb(e, &[(1.0 + dt / sig, x), (-dt / sig, &d)])?;
            let d2 = denoised(e, &x2, &model(&x2, s[k + 1])?, s[k + 1])?;
            lincomb(
                e,
                x,
                &[
                    (1.0 + dt / (2.0 * sig), x),
                    (-dt / (2.0 * sig), &d),
                    (dt / (2.0 * next), &x2),
                    (-dt / (2.0 * next), &d2),
                ],
            )?;
        }
        each(k + 1, steps, x)?;
    }
    Ok(())
}

fn dpmpp_2m(
    e: &Engine,
    x: &Tensor,
    s: &[f32],
    model: &mut Model,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = s.len() - 1;
    let t = |sig: f32| -(sig as f64).ln();
    let mut old: Option<Tensor> = None;
    for k in 0..steps {
        let d = denoised(e, x, &model(x, s[k])?, s[k])?;
        if s[k + 1] == 0.0 {
            lincomb(e, x, &[(1.0, &d)])?;
        } else {
            let (tk, tn) = (t(s[k]), t(s[k + 1]));
            let h = tn - tk;
            let (ratio, c) = (s[k + 1] as f64 / s[k] as f64, -(-h).exp_m1());
            match &old {
                Some(od) => {
                    let r = (tk - t(s[k - 1])) / h;
                    lincomb(
                        e,
                        x,
                        &[(ratio, x), (c * (1.0 + 1.0 / (2.0 * r)), &d), (-c / (2.0 * r), od)],
                    )?;
                }
                None => lincomb(e, x, &[(ratio, x), (c, &d)])?,
            }
        }
        old = Some(d);
        each(k + 1, steps, x)?;
    }
    Ok(())
}

/// k-diffusion's res_multistep at eta 0 (sigma_down the next sigma, no noise). With t = -ln sigma, h = t_next - t and
/// c2 = (t_prev - t) / h (t_prev the previous step's sigma's): x = e^-h x + h (b1 D + b2 D_old), b1 = phi1(-h) -
/// phi2(-h) / c2, b2 = phi2(-h) / c2, phi1(z) = (e^z - 1) / z, phi2(z) = (phi1(z) - 1) / z. The first step (no D_old)
/// and the last (to 0) are Euler's.
fn res_multistep(
    e: &Engine,
    x: &Tensor,
    s: &[f32],
    model: &mut Model,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = s.len() - 1;
    let t = |sig: f32| -(sig as f64).ln();
    let mut old: Option<Tensor> = None;
    for k in 0..steps {
        let d = denoised(e, x, &model(x, s[k])?, s[k])?;
        match &old {
            Some(od) if s[k + 1] != 0.0 => {
                let (tk, tn, tp) = (t(s[k]), t(s[k + 1]), t(s[k - 1]));
                let h = tn - tk;
                let c2 = (tp - tk) / h;
                let phi1 = (-h).exp_m1() / -h;
                let phi2 = (phi1 - 1.0) / -h;
                let (b1, b2) = (phi1 - phi2 / c2, phi2 / c2);
                lincomb(e, x, &[((-h).exp(), x), (h * b1, &d), (h * b2, od)])?;
            }
            _ => {
                let (sig, dt) = (s[k] as f64, (s[k + 1] - s[k]) as f64);
                lincomb(e, x, &[(1.0 + dt / sig, x), (-dt / sig, &d)])?;
            }
        }
        old = Some(d);
        each(k + 1, steps, x)?;
    }
    Ok(())
}

/// UniPC's VP view of a sigma: log alpha, sigma, lambda.
fn vp(t: f64) -> (f64, f64, f64) {
    let log_alpha = 0.5 * (1.0 / (t * t + 1.0)).ln();
    let std = (1.0 - (2.0 * log_alpha).exp()).sqrt();
    let lambda = log_alpha - 0.5 * (1.0 - (2.0 * log_alpha).exp()).ln();
    (log_alpha, std, lambda)
}

/// Solves a x = b (n <= 3), Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)] // indexed loops, as the algorithm is written
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        x[r] = (b[r] - (r + 1..n).map(|k| a[r][k] * x[k]).sum::<f64>()) / a[r][r];
    }
    x
}

/// UniPC (multistep, data prediction, bh1 or bh2): in the VP view of the sigmas (the last 0 taken as 0.001), its data
/// prediction being the model's denoised estimate at x sqrt(1 + t^2).
#[allow(clippy::needless_range_loop)] // indexed loops, as the algorithm is written
fn uni_pc(
    e: &Engine,
    x: &Tensor,
    sigmas: &[f32],
    bh2: bool,
    model: &mut Model,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let mut ts: Vec<f64> = sigmas.iter().map(|v| *v as f64).collect();
    let steps = ts.len() - 1;
    if ts[steps] == 0.0 {
        ts[steps] = 0.001;
    }
    let order = 3.min(ts.len().saturating_sub(2));
    // the model's data prediction at a VP point
    let mut x0 = |xv: &Tensor, t: f64| -> Result<Tensor> {
        let xk = comb(e, &[((t * t + 1.0).sqrt(), xv)])?;
        let p = model(&xk, t as f32)?;
        denoised(e, &xk, &p, t as f32)
    };
    // one multistep update to t from the previous points (ms, tp), predictor then (if `corrector`) corrector
    let update = |xv: &Tensor,
                  ms: &[Tensor],
                  tp: &[f64],
                  t: f64,
                  order: usize,
                  corrector: bool,
                  x0: &mut dyn FnMut(&Tensor, f64) -> Result<Tensor>|
     -> Result<(Tensor, Option<Tensor>)> {
        let n = ms.len();
        let (_, sp0, lam_p0) = vp(tp[n - 1]);
        let (la_t, s_t, lam_t) = vp(t);
        let alpha_t = la_t.exp();
        let h = lam_t - lam_p0;
        let mut rks = vec![];
        for i in 1..order {
            rks.push((vp(tp[n - 1 - i]).2 - lam_p0) / h);
        }
        rks.push(1.0);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut fact = 1.0;
        let b_h = if bh2 { hh.exp_m1() } else { hh };
        let (mut r, mut b) = (vec![], vec![]);
        for i in 1..=order {
            r.push(rks.iter().map(|rk| rk.powi(i as i32 - 1)).collect::<Vec<f64>>());
            b.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        let k = order - 1; // D1 terms
        let rhos_p: Vec<f64> = if k == 0 {
            vec![]
        } else if order == 2 {
            vec![0.5]
        } else {
            solve(r[..k].iter().map(|row| row[..k].to_vec()).collect(), b[..k].to_vec())
        };
        // x_t_ = (s_t / s_p0) x - alpha_t h_phi_1 m0; the D1 terms (m_i - m0) / rk_i
        let m0 = &ms[n - 1];
        let ab = alpha_t * b_h;
        let mut terms: Vec<(f64, &Tensor)> = vec![(s_t / sp0, xv)];
        let mut c0 = -alpha_t * h_phi_1;
        for (j, rho) in rhos_p.iter().enumerate() {
            terms.push((-ab * rho / rks[j], &ms[n - 2 - j]));
            c0 += ab * rho / rks[j];
        }
        terms.push((c0, m0));
        let xt = comb(e, &terms)?;
        if !corrector {
            return Ok((xt, None));
        }
        let rhos_c: Vec<f64> = if order == 1 {
            vec![0.5]
        } else {
            solve(r.clone(), b.clone())
        };
        let mt = x0(&xt, t)?;
        let mut terms: Vec<(f64, &Tensor)> = vec![(s_t / sp0, xv)];
        let mut c0 = -alpha_t * h_phi_1;
        for (j, rho) in rhos_c[..k].iter().enumerate() {
            terms.push((-ab * rho / rks[j], &ms[n - 2 - j]));
            c0 += ab * rho / rks[j];
        }
        let rl = rhos_c[k];
        terms.push((-ab * rl, &mt));
        c0 += ab * rl;
        terms.push((c0, m0));
        let xc = comb(e, &terms)?;
        Ok((xc, Some(mt)))
    };
    let mut xv = comb(e, &[(1.0 / (1.0 + ts[0] * ts[0]).sqrt(), x)])?;
    let mut ms: Vec<Tensor> = vec![];
    let mut tp: Vec<f64> = vec![];
    for step_index in 0..steps {
        if step_index == 0 {
            ms.push(x0(&xv, ts[0])?);
            tp.push(ts[0]);
        } else if step_index < order {
            let t = ts[step_index];
            let (nx, mx) = update(&xv, &ms, &tp, t, step_index, true, &mut x0)?;
            xv = nx;
            let mx = match mx {
                Some(m) => m,
                None => x0(&xv, t)?,
            };
            ms.push(mx);
            tp.push(t);
        } else {
            let extra = (step_index == steps - 1) as usize;
            for step in step_index..=step_index + extra {
                let t = ts[step];
                let step_order = order.min(steps + 1 - step);
                let corrector = step != steps;
                let (nx, mx) = update(&xv, &ms, &tp, t, step_order, corrector, &mut x0)?;
                xv = nx;
                ms.rotate_left(1);
                tp.rotate_left(1);
                let last = tp.len() - 1;
                tp[last] = t;
                if step < steps {
                    ms[last] = match mx {
                        Some(m) => m,
                        None => x0(&xv, t)?,
                    };
                }
            }
        }
        // (the latent in the model's view, for the caller)
        let xk = comb(e, &[((1.0 + ts[(step_index + 1).min(steps)].powi(2)).sqrt(), &xv)])?;
        each(step_index + 1, steps, &xk)?;
    }
    // back from the VP view: x / alpha(t_last)
    lincomb(e, x, &[((1.0 + ts[steps] * ts[steps]).sqrt(), &xv)])
}

/// What one ancestral step keeps of x, takes of the denoised estimate and adds of new noise. At sigma s a flow model's
/// latent is (1 - s) picture + s noise. The step goes to d = s' s' / s, below the next sigma s'; what it finds there is
/// scaled so that its share of the picture is 1 - s', and new noise makes up the rest of s' (variances add).
fn ancestral(s: f64, next: f64) -> [f64; 3] {
    let down = next * next / s;
    let keep = (1.0 - next) / (1.0 - down);
    let old = down * keep;
    [
        down / s * keep,
        (1.0 - down / s) * keep,
        (next * next - old * old).max(0.0).sqrt(),
    ]
}

fn euler_ancestral(
    e: &Engine,
    x: &Tensor,
    s: &[f32],
    model: &mut Model,
    noise: &mut dyn FnMut(usize) -> Result<Tensor>,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = s.len() - 1;
    for k in 0..steps {
        let d = denoised(e, x, &model(x, s[k])?, s[k])?;
        if s[k + 1] == 0.0 {
            lincomb(e, x, &[(1.0, &d)])?;
        } else {
            let [a, b, c] = ancestral(s[k] as f64, s[k + 1] as f64);
            lincomb(e, x, &[(a, x), (b, &d), (c, &noise(k)?)])?;
        }
        each(k + 1, steps, x)?;
    }
    Ok(())
}

/// er_sde's noise scaler: x (e^(x^0.3) + 10).
fn er_scale(x: f64) -> f64 {
    x * (x.powf(0.3).exp() + 10.0)
}

/// ER-SDE-Solver-3 (VP, s_noise 1). `noise(step)` gives the standard normal noise added after step `step` (0-based;
/// none after the last).
fn er_sde(
    e: &Engine,
    m: &ModelSampling,
    x: &Tensor,
    sigmas: &[f32],
    model: &mut Model,
    noise: &mut dyn FnMut(usize) -> Result<Tensor>,
    each: &mut dyn FnMut(usize, usize, &Tensor) -> Result<()>,
) -> Result<()> {
    let steps = sigmas.len() - 1;
    let mut s: Vec<f64> = sigmas.iter().map(|v| *v as f64).collect();
    // offset_first_sigma_for_snr: sigma 1 has no finite log-SNR
    if s[0] >= 1.0 {
        s[0] = m.percent_to_sigma(1e-4);
    }
    // er_lambda = sigma / alpha = sigma / (1 - sigma) for flow models
    let lam: Vec<f64> = s.iter().map(|v| v / (1.0 - v)).collect();
    let dev = &e.dev;
    let n = x.numel();
    let od = Tensor::zeros(dev, DType::F32, x.shape.clone())?;
    let odd = Tensor::zeros(dev, DType::F32, x.shape.clone())?;
    let f = dev.function(&SAMPLING, "er_sde_step")?;
    const POINTS: usize = 200;
    for i in 0..steps {
        let sig = s[i] as f32;
        let p = model(x, sig)?;
        let last = s[i + 1] == 0.0;
        let stage = (i + 1).min(3);
        let mut c = [sig, p.cfg, 0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut nz = None;
        if !last {
            let (ls, lt) = (lam[i], lam[i + 1]);
            let (alpha_s, alpha_t) = (s[i] / ls, s[i + 1] / lt);
            let r = er_scale(lt) / er_scale(ls);
            c[2] = (alpha_t / alpha_s * r) as f32;
            c[3] = (alpha_t * (1.0 - r)) as f32;
            if stage >= 2 {
                let dt = lt - ls;
                let step = -dt / POINTS as f64;
                let pos: Vec<f64> = (0..POINTS).map(|k| lt + k as f64 * step).collect();
                let sum: f64 = pos.iter().map(|p| 1.0 / er_scale(*p)).sum::<f64>() * step;
                c[4] = (alpha_t * (dt + sum * er_scale(lt))) as f32;
                c[5] = (1.0 / (ls - lam[i - 1])) as f32;
                if stage >= 3 {
                    let su: f64 = pos.iter().map(|p| (p - ls) / er_scale(*p)).sum::<f64>() * step;
                    c[6] = (alpha_t * (dt * dt / 2.0 + su * er_scale(lt))) as f32;
                    c[7] = (2.0 / (ls - lam[i - 2])) as f32;
                }
            }
            let var = lt * lt - ls * ls * r * r;
            c[8] = (alpha_t * if var > 0.0 { var.sqrt() } else { 0.0 }) as f32;
            nz = Some(noise(i)?);
        }
        let ct = Tensor::from_f32(dev, [9], &c)?;
        let (xp, cp, up, odp, oddp, np, ctp, st, la, nn) = (
            x.ptr(),
            p.vc.ptr(),
            p.vu.as_ref().map_or(0, |t| t.ptr()),
            od.ptr(),
            odd.ptr(),
            nz.as_ref().map_or(0, |t| t.ptr()),
            ct.ptr(),
            stage as i32,
            last as i32,
            n as i64,
        );
        launch(
            dev,
            &f,
            (blocks_for(n), 1, 1),
            256,
            0,
            &mut [
                arg(&xp),
                arg(&cp),
                arg(&up),
                arg(&odp),
                arg(&oddp),
                arg(&np),
                arg(&ctp),
                arg(&st),
                arg(&la),
                arg(&nn),
            ],
        )?;
        each(i + 1, steps, x)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::fixture::{C, TRAJECTORIES, X0};
    use crate::sampling::schedule::schedule;

    /// An ancestral step leaves a latent as the next sigma has it: 1 - s' of the picture, and noise of deviation s'.
    #[test]
    fn an_ancestral_step_lands_on_the_next_sigma() {
        for (s, next) in [
            (1.0, 0.99375),
            (0.975, 0.909375),
            (0.85, 0.725),
            (0.725, 0.421875),
            (0.4, 0.01),
        ] {
            let [a, b, c] = ancestral(s, next);
            assert!(
                (a * (1.0 - s) + b - (1.0 - next)).abs() < 1e-12,
                "{s} to {next}: the picture"
            );
            assert!((a * s).hypot(c) - next < 1e-12 && c > 0.0, "{s} to {next}: the noise");
            // (a sampler without new noise would keep all of the old)
            assert!(a * s < next, "{s} to {next}: the old noise");
        }
    }

    /// Each sampler on the toy model D(x, sigma) = x / (1 + sigma^2) + C sigma / (1 + sigma) (its velocity
    /// (x - D) / sigma = x sigma / (1 + sigma^2) - C / (1 + sigma)) against a recorded run of it.
    #[test]
    fn samplers_follow_the_recorded_runs_on_a_toy_model() {
        let Some(e) = crate::testing::engine() else { return };
        let c = Tensor::from_f32(&e.dev, [X0.len()], &C).unwrap();
        let mut worst = 0f64;
        for (name, fam, sched, steps, want) in TRAJECTORIES {
            let kind = SAMPLERS.iter().find(|s| s.0 == *name).unwrap().1;
            let ms = if *fam == "moss" {
                ModelSampling::DiscreteFlow {
                    shift: 5.0,
                    multiplier: 1.0,
                }
            } else {
                ModelSampling::Flux { shift: 2.02 }
            };
            let sig = schedule(sched, &ms, *steps, 0).unwrap();
            let x0: Vec<f32> = X0.iter().map(|v| v * sig[0]).collect();
            let x = Tensor::from_f32(&e.dev, [X0.len()], &x0).unwrap();
            let mut model = |x: &Tensor, s: f32| -> Result<Pred> {
                let s = s as f64;
                Ok(Pred {
                    vc: comb(&e, &[(s / (1.0 + s * s), x), (-1.0 / (1.0 + s), &c)])?,
                    vu: None,
                    cfg: 1.0,
                })
            };
            sample(
                &e,
                kind,
                &ms,
                &x,
                &sig,
                None,
                &mut model,
                &mut |_| unreachable!(),
                &mut |_, _, _| Ok(()),
            )
            .unwrap();
            let got = x.to_f32().unwrap();
            let (num, den) = got.iter().zip(*want).fold((0f64, 0f64), |(n, d), (g, w)| {
                (n + (*g as f64 - *w as f64).powi(2), d + (*w as f64).powi(2))
            });
            let rel = (num / den).sqrt();
            worst = worst.max(rel);
            assert!(
                rel < 2e-5,
                "{name} on {fam} {sched} {steps}: relative error {rel:e}\n got  {:?}\n want {:?}",
                &got[..4],
                &want[..4]
            );
        }
        eprintln!("largest relative error {worst:e}");
    }
}
