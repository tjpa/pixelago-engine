//! Launchers for the kernels compiled without fused multiply-adds (kernels/no_fma.cu): one thread an item, each
//! multiply and add rounded on its own.
#![allow(clippy::too_many_arguments)]

use crate::Engine;
use crate::error::Result;
use crate::launch::{arg, launch};
use crate::ops::NO_FMA;
use crate::tensor::Tensor;

fn go(e: &Engine, name: &str, n: u32, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    let f = e.dev.function(&NO_FMA, name)?;
    launch(&e.dev, &f, (n.div_ceil(128), 1, 1), 128, 0, args)
}

/// ENm: h = ((x * inv) * w) * (1 + sc[mb + j]) + sh[mb + j], mb = r < tt ? d : 0; `rows` rows of d.
#[allow(clippy::too_many_arguments)]
pub fn norm(
    e: &Engine,
    x: &Tensor,
    w: &Tensor,
    sc: &Tensor,
    sh: &Tensor,
    h: &Tensor,
    d: u32,
    tt: u32,
    eps: f32,
    rows: u32,
) -> Result<()> {
    let (xp, wp, scp, shp, hp) = (x.ptr(), w.ptr(), sc.ptr(), sh.ptr(), h.ptr());
    go(
        e,
        "b_norm",
        rows,
        &mut [
            arg(&xp),
            arg(&wp),
            arg(&scp),
            arg(&shp),
            arg(&hp),
            arg(&d),
            arg(&tt),
            arg(&eps),
            arg(&rows),
        ],
    )
}

/// EQk (isf): per-head norm and RoPE of q or k into head-major `o`.
#[allow(clippy::too_many_arguments)]
pub fn qk(
    e: &Engine,
    c: &Tensor,
    nw: &Tensor,
    invf: &Tensor,
    o: &Tensor,
    nc: u32,
    coff: u32,
    s: u32,
    tt: u32,
    gw: u32,
    eps: f32,
    pstep: f32,
    heads: u32,
    rows: u32,
) -> Result<()> {
    let (cp, nwp, fp, op) = (c.ptr(), nw.ptr(), invf.ptr(), o.ptr());
    let n = rows * heads;
    go(
        e,
        "b_qk",
        n,
        &mut [
            arg(&cp),
            arg(&nwp),
            arg(&fp),
            arg(&op),
            arg(&nc),
            arg(&coff),
            arg(&s),
            arg(&tt),
            arg(&gw),
            arg(&eps),
            arg(&pstep),
            arg(&heads),
            arg(&n),
        ],
    )
}

/// EV (isf): v into head-major `o`.
pub fn v(e: &Engine, c: &Tensor, o: &Tensor, nc: u32, coff: u32, s: u32, heads: u32, rows: u32) -> Result<()> {
    let (cp, op) = (c.ptr(), o.ptr());
    let n = rows * heads;
    go(
        e,
        "b_v",
        n,
        &mut [arg(&cp), arg(&op), arg(&nc), arg(&coff), arg(&s), arg(&heads), arg(&n)],
    )
}

/// ERs (isf): x += c * g[gb + j].
pub fn res(e: &Engine, x: &Tensor, c: &Tensor, g: &Tensor, d: u32, tt: u32, rows: u32) -> Result<()> {
    let (xp, cp, gp) = (x.ptr(), c.ptr(), g.ptr());
    go(
        e,
        "b_res",
        rows,
        &mut [arg(&xp), arg(&cp), arg(&gp), arg(&d), arg(&tt), arg(&rows)],
    )
}

/// ESw (isf): a = silu(c[:, :f]) * c[:, f:].
pub fn swiglu(e: &Engine, c: &Tensor, a: &Tensor, f: u32, rows: u32) -> Result<()> {
    let (cp, ap) = (c.ptr(), a.ptr());
    go(e, "b_swiglu", rows, &mut [arg(&cp), arg(&ap), arg(&f), arg(&rows)])
}

/// EBc: dst[(doff + r) * m + j] = src[r * m + j] + b[j].
pub fn bias(e: &Engine, src: &Tensor, b: &Tensor, dst: &Tensor, m: u32, doff: u32, rows: u32) -> Result<()> {
    let (sp, bp, dp) = (src.ptr(), b.ptr(), dst.ptr());
    go(
        e,
        "b_bias",
        rows,
        &mut [arg(&sp), arg(&bp), arg(&dp), arg(&m), arg(&doff), arg(&rows)],
    )
}

pub fn patchify(e: &Engine, lat: &Tensor, p: &Tensor, l: u32, gw: u32) -> Result<()> {
    let (lp, pp, n) = (lat.ptr(), p.ptr(), gw * gw);
    go(
        e,
        "b_patchify",
        n,
        &mut [arg(&lp), arg(&pp), arg(&l), arg(&gw), arg(&n)],
    )
}

/// N.ELin{8}: o[i] = sum_k w[i * 8 + k] * x[k] + b[i], for i < n.
pub fn lin8(e: &Engine, w: &Tensor, b: &Tensor, x: &Tensor, o: &Tensor, n: u32) -> Result<()> {
    let (wp, bp, xp, op) = (w.ptr(), b.ptr(), x.ptr(), o.ptr());
    go(e, "b_lin8", n, &mut [arg(&wp), arg(&bp), arg(&xp), arg(&op), arg(&n)])
}

/// EAd: chunk c of the final layer's adaLN.
pub fn adaln(e: &Engine, w: &Tensor, b: &Tensor, te: &Tensor, o: &Tensor, c: u32, d: u32, ex: u32) -> Result<()> {
    let (wp, bp, tp, op, n) = (w.ptr(), b.ptr(), te.ptr(), o.ptr(), d);
    go(
        e,
        "b_adaln",
        n,
        &mut [
            arg(&wp),
            arg(&bp),
            arg(&tp),
            arg(&op),
            arg(&c),
            arg(&d),
            arg(&ex),
            arg(&n),
        ],
    )
}

/// EHd: the step's PDD head weights.
pub fn head(e: &Engine, w: &Tensor, o: &Tensor, off: u32, use_: bool, n: u32) -> Result<()> {
    let (wp, op, u) = (w.ptr(), o.ptr(), use_ as u32);
    go(e, "b_head", n, &mut [arg(&wp), arg(&op), arg(&off), arg(&u), arg(&n)])
}

/// EEu: lat += dt * (-out), unpatchified.
pub fn euler(e: &Engine, lat: &Tensor, out: &Tensor, l: u32, gw: u32, tt: u32, dt: f32) -> Result<()> {
    let (lp, op, n) = (lat.ptr(), out.ptr(), 24 * l * l);
    go(
        e,
        "b_euler",
        n,
        &mut [arg(&lp), arg(&op), arg(&l), arg(&gw), arg(&tt), arg(&dt), arg(&n)],
    )
}

// ---- the VAE decoder's ----

pub fn gather(
    e: &Engine,
    lat: &Tensor,
    st: &Tensor,
    ys: &Tensor,
    xs: &Tensor,
    o: &Tensor,
    lw: u32,
    lh: u32,
    ntx: u32,
    n: u32,
) -> Result<()> {
    let (lp, sp, yp, xp, op) = (lat.ptr(), st.ptr(), ys.ptr(), xs.ptr(), o.ptr());
    go(
        e,
        "b_gather",
        n,
        &mut [
            arg(&lp),
            arg(&sp),
            arg(&yp),
            arg(&xp),
            arg(&op),
            arg(&lw),
            arg(&lh),
            arg(&ntx),
            arg(&n),
        ],
    )
}

pub fn pack(e: &Engine, emb: &Tensor, reg: &Tensor, h: &Tensor, d: u32, rows: u32) -> Result<()> {
    let (ep, rp, hp) = (emb.ptr(), reg.ptr(), h.ptr());
    go(
        e,
        "b_pack",
        rows,
        &mut [arg(&ep), arg(&rp), arg(&hp), arg(&d), arg(&rows)],
    )
}

pub fn layernorm(
    e: &Engine,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    o: &Tensor,
    d: u32,
    eps: f32,
    rows: u32,
) -> Result<()> {
    let (xp, wp, bp, op) = (x.ptr(), w.ptr(), b.ptr(), o.ptr());
    go(
        e,
        "b_layernorm",
        rows,
        &mut [arg(&xp), arg(&wp), arg(&bp), arg(&op), arg(&d), arg(&eps), arg(&rows)],
    )
}

pub fn unpatch(e: &Engine, out: &Tensor, d: &Tensor, n: u32) -> Result<()> {
    let (op, dp) = (out.ptr(), d.ptr());
    go(e, "b_unpatch", n, &mut [arg(&op), arg(&dp), arg(&n)])
}

pub fn finalize(
    e: &Engine,
    b0: &Tensor,
    b1: &Tensor,
    band: &Tensor,
    st: &Tensor,
    o: &Tensor,
    w: u32,
    h: u32,
) -> Result<()> {
    let (p0, p1, bp, sp, op, n) = (b0.ptr(), b1.ptr(), band.ptr(), st.ptr(), o.ptr(), 3 * w * h);
    go(
        e,
        "b_finalize",
        n,
        &mut [
            arg(&p0),
            arg(&p1),
            arg(&bp),
            arg(&sp),
            arg(&op),
            arg(&w),
            arg(&h),
            arg(&n),
        ],
    )
}

pub fn rgb8(e: &Engine, fin: &Tensor, o: &Tensor, w: u32, h: u32) -> Result<()> {
    let (fp, op, n) = (fin.ptr(), o.ptr(), 3 * w * h);
    go(e, "b_rgb8", n, &mut [arg(&fp), arg(&op), arg(&w), arg(&h), arg(&n)])
}
