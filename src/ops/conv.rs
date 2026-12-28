//! Convolution ops for the conv VAEs (kernels/conv.cu): 2-D convolution (1x1, or 3x3 with padding 1), GroupNorm
//! with optional SiLU, and 2x nearest upsampling. Activations are F32 [C, H, W], one image.

use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::ops::{CONV, gemm_f32_strided};
use crate::tensor::{DType, Tensor};

/// im2col scratch is kept under this many floats (256 MiB); a 3x3 convolution runs in pixel chunks that fit.
const COL_FLOATS: usize = 64 << 20;

fn dims(x: &Tensor, name: &str) -> Result<(usize, usize, usize)> {
    ensure!(x.dt == DType::F32, "{name}: takes F32, got {:?}", x.dt);
    let [c, h, w] = x.shape.dims3(name)?;
    Ok((c, h, w))
}

/// out[o] = sum over i, ky, kx of w[o][i][ky][kx] * x[i][y + ky - p][x + kx - p] + b[o]: a 1x1 (p = 0) or 3x3
/// (p = 1) convolution, stride 1, same size out. `w` is F32 [Cout, Cin, k, k]; `b` F32 [Cout] or none. `tf32` runs
/// the products on tensor cores.
pub fn conv2d(e: &Engine, x: &Tensor, w: &Tensor, b: Option<&Tensor>, tf32: bool) -> Result<Tensor> {
    conv2d_scratch(e, x, w, b, tf32, COL_FLOATS)
}

/// `conv2d` with at most `col_floats` floats of im2col scratch (a smaller scratch means more, smaller chunks).
pub fn conv2d_scratch(
    e: &Engine,
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    tf32: bool,
    col_floats: usize,
) -> Result<Tensor> {
    let (cin, h, wd) = dims(x, "conv2d")?;
    ensure!(w.dt == DType::F32, "conv2d: weight is {:?}", w.dt);
    let [cout, wcin, kh, kw] = w.shape.dims4("conv2d weight")?;
    ensure!(wcin == cin, "conv2d: weight takes {wcin} channels, input has {cin}");
    ensure!(
        (kh, kw) == (1, 1) || (kh, kw) == (3, 3),
        "conv2d: kernel {kh}x{kw}; takes 1x1 or 3x3"
    );
    if let Some(b) = b {
        ensure!(
            b.dt == DType::F32 && b.numel() == cout,
            "conv2d: bias is {:?} {:?}, needs F32 [{cout}]",
            b.dt,
            b.shape
        );
    }
    // (the 3x3 kernel's columns are indexed in 32 bits)
    ensure!(
        h > 0 && wd > 0 && cin > 0 && h.checked_mul(wd).is_some_and(|p| p <= i32::MAX as usize),
        "conv2d: an input of {:?}",
        x.shape
    );
    let p = h * wd;
    let o = Tensor::alloc(&e.dev, DType::F32, [cout, h, wd])?;
    // column-major: out (P x Cout, ld P) = A (P x K) . W^T (K x Cout), W row-major [Cout, K] read as K x Cout
    if kh == 1 {
        gemm_f32_strided(
            e,
            false,
            false,
            p,
            cout,
            cin,
            (x, p, 0, 0),
            (w, cin, 0, 0),
            (&o, p, 0, 0),
            1,
            tf32,
        )?;
    } else {
        let k = cin * 9;
        let chunk = (col_floats / k).clamp(1, p);
        let col = Tensor::alloc(&e.dev, DType::F32, [k * chunk])?;
        let f = e.dev.function(&CONV, "im2col3_f32")?;
        let mut p0 = 0usize;
        while p0 < p {
            let pc = chunk.min(p - p0);
            let (xp, cp, ci, hi, wi, p0u, pci) = (
                x.ptr(),
                col.ptr(),
                cin as i32,
                h as i32,
                wd as i32,
                p0 as u64,
                pc as i32,
            );
            launch(
                &e.dev,
                &f,
                ((pc.div_ceil(256)).min(65_535) as u32, k as u32, 1),
                256,
                0,
                &mut [arg(&xp), arg(&cp), arg(&ci), arg(&hi), arg(&wi), arg(&p0u), arg(&pci)],
            )?;
            gemm_f32_strided(
                e,
                false,
                false,
                pc,
                cout,
                k,
                (&col, pc, 0, 0),
                (w, k, 0, 0),
                (&o, p, 0, p0),
                1,
                tf32,
            )?;
            p0 += pc;
        }
    }
    if let Some(b) = b {
        add_channels(e, &o, b)?;
    }
    Ok(o)
}

/// x[c] += b[c], in place, for F32 [C, H, W] and a value a channel.
pub fn add_channels(e: &Engine, x: &Tensor, b: &Tensor) -> Result<()> {
    let (c, h, w) = dims(x, "add_channels")?;
    ensure!(
        b.dt == DType::F32 && b.numel() == c,
        "add_channels: {:?} {:?} for {c} channels",
        b.dt,
        b.shape
    );
    let f = e.dev.function(&CONV, "bias_ch_f32")?;
    let (op, bp, hw, n) = (x.ptr(), b.ptr(), (h * w) as u64, (c * h * w) as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(c * h * w), 1, 1),
        256,
        0,
        &mut [arg(&op), arg(&bp), arg(&hw), arg(&n)],
    )
}

/// GroupNorm over `groups` groups of channels, with per-channel scale and shift, then SiLU if `silu`.
pub fn group_norm(
    e: &Engine,
    x: &Tensor,
    groups: usize,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f32,
    silu: bool,
) -> Result<Tensor> {
    let (c, h, w) = dims(x, "group_norm")?;
    ensure!(
        groups > 0 && c % groups == 0,
        "group_norm: {c} channels do not split into {groups} groups"
    );
    for (t, name) in [(gamma, "gamma"), (beta, "beta")] {
        ensure!(
            t.dt == DType::F32 && t.numel() == c,
            "group_norm: {name} is {:?} {:?}, needs F32 [{c}]",
            t.dt,
            t.shape
        );
    }
    let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
    // each group cut into slices of whole blocks, enough for every SM (about 1024 blocks a pass), at least 64 K values
    // a slice
    let (cpg, hw) = (c / groups, (h * w) as u64);
    let n = cpg as u64 * hw;
    let sl = ((1024 / groups) as u64).clamp(1, (n / 65_536).max(1)) as i32;
    let dev = &e.dev;
    let part = Tensor::alloc(dev, DType::F32, [groups * sl as usize])?;
    let (mean, rstd) = (
        Tensor::alloc(dev, DType::F32, [groups])?,
        Tensor::alloc(dev, DType::F32, [groups])?,
    );
    let (k_part, k_stat) = (dev.function(&CONV, "gn_part")?, dev.function(&CONV, "gn_stat")?);
    let (xp, pp, mp, rp, cpgi, gi) = (x.ptr(), part.ptr(), mean.ptr(), rstd.ptr(), cpg as i32, groups as i32);
    let (none, zero, one) = (0u64, 0i32, 1i32);
    let stat_blocks = (groups as u32).div_ceil(128);
    // the mean, then the variance about it
    launch(
        dev,
        &k_part,
        (sl as u32, groups as u32, 1),
        256,
        0,
        &mut [arg(&xp), arg(&none), arg(&pp), arg(&cpgi), arg(&hw), arg(&sl)],
    )?;
    launch(
        dev,
        &k_stat,
        (stat_blocks, 1, 1),
        128,
        0,
        &mut [arg(&pp), arg(&mp), arg(&gi), arg(&sl), arg(&n), arg(&eps), arg(&zero)],
    )?;
    launch(
        dev,
        &k_part,
        (sl as u32, groups as u32, 1),
        256,
        0,
        &mut [arg(&xp), arg(&mp), arg(&pp), arg(&cpgi), arg(&hw), arg(&sl)],
    )?;
    launch(
        dev,
        &k_stat,
        (stat_blocks, 1, 1),
        128,
        0,
        &mut [arg(&pp), arg(&rp), arg(&gi), arg(&sl), arg(&n), arg(&eps), arg(&one)],
    )?;
    gn_apply(e, x, &o, gamma, beta, &mean, &rstd, cpg, silu)?;
    Ok(o)
}

/// o = (x - mean[group]) * rstd[group] * gamma + beta, then SiLU if `silu` (`cpg` channels a group).
#[allow(clippy::too_many_arguments)]
fn gn_apply(
    e: &Engine,
    x: &Tensor,
    o: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &Tensor,
    rstd: &Tensor,
    cpg: usize,
    silu: bool,
) -> Result<()> {
    let (c, h, w) = dims(x, "group_norm")?;
    let hw = (h * w) as u64;
    let (xp, op, gp, bp, mp, rp, cpgi, s) = (
        x.ptr(),
        o.ptr(),
        gamma.ptr(),
        beta.ptr(),
        mean.ptr(),
        rstd.ptr(),
        cpg as i32,
        silu as i32,
    );
    let total = (c as u64) * hw;
    launch(
        &e.dev,
        &e.dev.function(&CONV, "gn_apply")?,
        (blocks_for(total as usize), 1, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&op),
            arg(&gp),
            arg(&bp),
            arg(&mp),
            arg(&rp),
            arg(&cpgi),
            arg(&hw),
            arg(&total),
            arg(&s),
        ],
    )
}

/// GroupNorm as `group_norm`, with the groups' statistics given (`mean`, and `rstd` = 1 / sqrt(var + eps)) rather
/// than taken from `x`: a tile normalized as the whole picture it is part of.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_given(
    e: &Engine,
    x: &Tensor,
    groups: usize,
    gamma: &Tensor,
    beta: &Tensor,
    mean: &[f32],
    rstd: &[f32],
    silu: bool,
) -> Result<Tensor> {
    let (c, h, w) = dims(x, "group_norm")?;
    ensure!(
        groups > 0 && c % groups == 0 && mean.len() == groups && rstd.len() == groups,
        "group_norm: {c} channels, {groups} groups, {} means and {} rstds",
        mean.len(),
        rstd.len()
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
    let (m, r) = (
        Tensor::from_f32(&e.dev, [groups], mean)?,
        Tensor::from_f32(&e.dev, [groups], rstd)?,
    );
    gn_apply(e, x, &o, gamma, beta, &m, &r, c / groups, silu)?;
    Ok(o)
}

/// Per group of `groups` channels, the sum and the sum of squares of `x`'s values inside a window (`y0`, `x0`, its
/// height and width) of every channel: what a GroupNorm's statistics over several tiles are summed from.
pub fn group_moments(
    e: &Engine,
    x: &Tensor,
    groups: usize,
    (y0, x0, wh, ww): (usize, usize, usize, usize),
) -> Result<Vec<(f64, f64)>> {
    let (c, h, w) = dims(x, "group_moments")?;
    ensure!(
        groups > 0 && c % groups == 0 && wh > 0 && ww > 0 && y0 + wh <= h && x0 + ww <= w,
        "group_moments: window {y0},{x0} {wh}x{ww} of {c}x{h}x{w} in {groups} groups"
    );
    let cpg = c / groups;
    let n = (cpg * wh * ww) as u64;
    let sl = ((1024 / groups) as u64).clamp(1, (n / 65_536).max(1)) as i32;
    // f64 pairs, held as twice as many F32 slots
    let part = Tensor::alloc(&e.dev, DType::F32, [groups * sl as usize * 4])?;
    let (xp, pp, cpgi, hi, wi, y0i, x0i, whi, wwi) = (
        x.ptr(),
        part.ptr(),
        cpg as i32,
        h as i32,
        w as i32,
        y0 as i32,
        x0 as i32,
        wh as i32,
        ww as i32,
    );
    launch(
        &e.dev,
        &e.dev.function(&CONV, "gn_moments")?,
        (sl as u32, groups as u32, 1),
        256,
        0,
        &mut [
            arg(&xp),
            arg(&pp),
            arg(&cpgi),
            arg(&hi),
            arg(&wi),
            arg(&y0i),
            arg(&x0i),
            arg(&whi),
            arg(&wwi),
            arg(&sl),
        ],
    )?;
    let v = part.to_f32()?;
    let f64s: Vec<f64> = v
        .chunks_exact(2)
        .map(|p| f64::from_bits(p[0].to_bits() as u64 | (p[1].to_bits() as u64) << 32))
        .collect();
    Ok((0..groups)
        .map(|g| {
            let s = &f64s[g * sl as usize * 2..(g + 1) * sl as usize * 2];
            s.chunks_exact(2).fold((0.0, 0.0), |(a, b), p| (a + p[0], b + p[1]))
        })
        .collect())
}

/// A window of `n` (rows, columns) copied from `src` at `from` (y, x) into `dst` at `to`: both [C, H, W] F32 with the
/// same C.
pub fn copy_window(
    e: &Engine,
    src: &Tensor,
    from: (usize, usize),
    dst: &Tensor,
    to: (usize, usize),
    (ny, nx): (usize, usize),
) -> Result<()> {
    let (c, sh, sw) = dims(src, "copy_window")?;
    let (dc, dh, dw) = dims(dst, "copy_window")?;
    ensure!(
        c == dc && from.0 + ny <= sh && from.1 + nx <= sw && to.0 + ny <= dh && to.1 + nx <= dw,
        "copy_window: {ny}x{nx} from {from:?} of {c}x{sh}x{sw} to {to:?} of {dc}x{dh}x{dw}"
    );
    let n = (c * ny * nx) as u64;
    if n == 0 {
        return Ok(());
    }
    let (sp, dp) = (src.ptr(), dst.ptr());
    let a: [i32; 10] = [
        sh as i32,
        sw as i32,
        from.0 as i32,
        from.1 as i32,
        dh as i32,
        dw as i32,
        to.0 as i32,
        to.1 as i32,
        ny as i32,
        nx as i32,
    ];
    launch(
        &e.dev,
        &e.dev.function(&CONV, "copy_window")?,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [
            arg(&sp),
            arg(&dp),
            arg(&a[0]),
            arg(&a[1]),
            arg(&a[2]),
            arg(&a[3]),
            arg(&a[4]),
            arg(&a[5]),
            arg(&a[6]),
            arg(&a[7]),
            arg(&a[8]),
            arg(&a[9]),
            arg(&n),
        ],
    )
}

/// Each pixel repeated into a 2x2 block: [C, H, W] -> [C, 2H, 2W].
pub fn upsample2(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let (c, h, w) = dims(x, "upsample2")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [c, 2 * h, 2 * w])?;
    let f = e.dev.function(&CONV, "upsample2_f32")?;
    let (xp, op, hi, wi, n) = (x.ptr(), o.ptr(), h as i32, w as i32, o.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&hi), arg(&wi), arg(&n)],
    )?;
    Ok(o)
}

/// o[c] = x[c] * s[c] + m[c], for F32 [C, H, W] and per-channel `s`, `m`.
pub fn scale_shift_ch(e: &Engine, x: &Tensor, s: &Tensor, m: &Tensor) -> Result<Tensor> {
    let (c, h, w) = dims(x, "scale_shift_ch")?;
    ensure!(
        s.dt == DType::F32 && m.dt == DType::F32 && s.numel() == c && m.numel() == c,
        "scale_shift_ch: needs F32 [{c}] scale and shift"
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
    let f = e.dev.function(&CONV, "scale_shift_ch_f32")?;
    let (xp, op, sp, mp, hw, n) = (x.ptr(), o.ptr(), s.ptr(), m.ptr(), (h * w) as u64, o.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&sp), arg(&mp), arg(&hw), arg(&n)],
    )?;
    Ok(o)
}

/// [4C, H, W] -> [C, 2H, 2W]: each channel's 2x2 patch from four consecutive channels (FLUX.2's latent packing).
pub fn unpatch2(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let (c4, h, w) = dims(x, "unpatch2")?;
    ensure!(c4 % 4 == 0, "unpatch2: {c4} channels is not a multiple of 4");
    let o = Tensor::alloc(&e.dev, DType::F32, [c4 / 4, 2 * h, 2 * w])?;
    let f = e.dev.function(&CONV, "unpatch2_f32")?;
    let (xp, op, hi, wi, n) = (x.ptr(), o.ptr(), h as i32, w as i32, o.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&hi), arg(&wi), arg(&n)],
    )?;
    Ok(o)
}

/// Softmax of each row of `rows` x `n` F32 values in `x` (after multiplying by `scale`), in place.
pub fn softmax_rows(e: &Engine, x: &Tensor, rows: usize, n: usize, scale: f32) -> Result<()> {
    ensure!(
        x.dt == DType::F32
            && rows.checked_mul(n).is_some_and(|t| t <= x.numel())
            && n <= i32::MAX as usize
            && rows <= u32::MAX as usize,
        "softmax_rows: needs {rows} x {n} F32"
    );
    let f = e.dev.function(&CONV, "softmax_rows_f32")?;
    let (xp, ni) = (x.ptr(), n as i32);
    launch(
        &e.dev,
        &f,
        (rows as u32, 1, 1),
        1024,
        0,
        &mut [arg(&xp), arg(&ni), arg(&scale)],
    )
}

/// F32 [3, H, W] in -1..1 to interleaved 8-bit RGB (H x W x 3).
pub fn to_rgb8(e: &Engine, x: &Tensor) -> Result<Vec<u8>> {
    let (c, _, _) = dims(x, "to_rgb8")?;
    ensure!(c == 3, "to_rgb8: {c} channels, needs 3");
    to_u8(e, x)
}

/// `to_rgb8` for any number of channels: [C, H, W] F32 in -1..1 to C interleaved bytes a pixel (one channel: a plane).
pub fn to_u8(e: &Engine, x: &Tensor) -> Result<Vec<u8>> {
    let (c, h, w) = dims(x, "to_u8")?;
    let o = Tensor::alloc(&e.dev, DType::I8, [c * h * w])?;
    let f = e.dev.function(&CONV, "to_rgb8_f32")?;
    let (xp, op, hw, ch) = (x.ptr(), o.ptr(), (h * w) as u64, c as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(c * h * w), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&hw), arg(&ch)],
    )?;
    o.to_bytes()
}

/// A 3x3 convolution with stride 2, padded by one on the right and bottom only: [Cin, H, W] -> [Cout, H/2, W/2] (H, W
/// even). The VAE encoder's downsampling.
pub fn conv2d_s2(e: &Engine, x: &Tensor, w: &Tensor, b: Option<&Tensor>, tf32: bool) -> Result<Tensor> {
    let (cin, h, wd) = dims(x, "conv2d_s2")?;
    ensure!(h % 2 == 0 && wd % 2 == 0, "conv2d_s2: {h} x {wd} is not even");
    let [cout, wcin, kh, kw] = w.shape.dims4("conv2d_s2 weight")?;
    ensure!(
        wcin == cin && kh == 3 && kw == 3,
        "conv2d_s2: weight {:?} for {cin} channels",
        w.shape
    );
    if let Some(b) = b {
        ensure!(
            b.dt == DType::F32 && b.numel() == cout,
            "conv2d_s2: bias is {:?} {:?}, needs F32 [{cout}]",
            b.dt,
            b.shape
        );
    }
    ensure!(h > 0 && wd > 0 && cin > 0, "conv2d_s2: an empty input {:?}", x.shape);
    let (ho, wo) = (h / 2, wd / 2);
    let p = ho * wo;
    let o = Tensor::alloc(&e.dev, DType::F32, [cout, ho, wo])?;
    let k = cin * 9;
    let chunk = (COL_FLOATS / k).clamp(1, p);
    let col = Tensor::alloc(&e.dev, DType::F32, [k * chunk])?;
    let f = e.dev.function(&CONV, "im2col3s2_f32")?;
    let mut p0 = 0usize;
    while p0 < p {
        let pc = chunk.min(p - p0);
        let (xp, cp, ci, hi, wi, p0u, pci) = (
            x.ptr(),
            col.ptr(),
            cin as i32,
            h as i32,
            wd as i32,
            p0 as u64,
            pc as i32,
        );
        launch(
            &e.dev,
            &f,
            (blocks_for(k * pc), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&cp), arg(&ci), arg(&hi), arg(&wi), arg(&p0u), arg(&pci)],
        )?;
        gemm_f32_strided(
            e,
            false,
            false,
            pc,
            cout,
            k,
            (&col, pc, 0, 0),
            (w, k, 0, 0),
            (&o, p, 0, p0),
            1,
            tf32,
        )?;
        p0 += pc;
    }
    if let Some(b) = b {
        let f = e.dev.function(&CONV, "bias_ch_f32")?;
        let (op, bp, hw, n) = (o.ptr(), b.ptr(), p as u64, (cout * p) as u64);
        launch(
            &e.dev,
            &f,
            (blocks_for(cout * p), 1, 1),
            256,
            0,
            &mut [arg(&op), arg(&bp), arg(&hw), arg(&n)],
        )?;
    }
    Ok(o)
}

/// [C, 2H, 2W] -> [4C, H, W]: each 2x2 patch into four consecutive channels (unpatch2's inverse).
pub fn patch2(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let (c, h2, w2) = dims(x, "patch2")?;
    ensure!(h2 % 2 == 0 && w2 % 2 == 0, "patch2: {h2} x {w2} is not even");
    let (h, w) = (h2 / 2, w2 / 2);
    let o = Tensor::alloc(&e.dev, DType::F32, [4 * c, h, w])?;
    let f = e.dev.function(&CONV, "patch2_f32")?;
    let (xp, op, hi, wi, n) = (x.ptr(), o.ptr(), h as i32, w as i32, o.numel() as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(o.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&hi), arg(&wi), arg(&n)],
    )?;
    Ok(o)
}

/// Interleaved 8-bit RGB (H x W x 3) to F32 [3, H, W] in -1..1.
pub fn from_rgb8(e: &Engine, rgb: &[u8], w: usize, h: usize) -> Result<Tensor> {
    ensure!(rgb.len() == w * h * 3, "from_rgb8: {} bytes for {w} x {h}", rgb.len());
    let src = Tensor::from_bytes(&e.dev, DType::I8, [w * h * 3], rgb)?;
    let o = Tensor::alloc(&e.dev, DType::F32, [3, h, w])?;
    let f = e.dev.function(&CONV, "rgb8_to_f32")?;
    let (sp, op, hw) = (src.ptr(), o.ptr(), (w * h) as u64);
    launch(
        &e.dev,
        &f,
        (blocks_for(3 * w * h), 1, 1),
        256,
        0,
        &mut [arg(&sp), arg(&op), arg(&hw)],
    )?;
    Ok(o)
}
