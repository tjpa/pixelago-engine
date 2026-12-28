//! A VAE pass in blended tiles: the input is cut into overlapping tiles, each tile is run on its own, and the outputs
//! are blended into the whole, each weighted by a mask that rises over the overlap at a tile's edges. A 2D VAE's
//! decode and encode average three such passes.
//! Peak memory is then a tile's, whatever the picture's size; the picture moves a little at the seams. Tiled passes
//! take these only when the host's memory is too short for exact tiles (`vae_tiles::Tiling`), whose stages hold a
//! picture's activations.
//!
//! Tiles along a side of n cells start every `tile - overlap` cells up to `n - overlap`, the last cut at the side; a
//! side no longer than a tile is one tile, and an input that fits one tile is run whole, unblended.
//!
//! The passes run on the GPU (`pass_gpu`, `decode_2d_gpu`, `encode_2d_gpu`): each tile's output is blended into the
//! whole there (kernels/tiles.cu), with nothing copied back to the host and no wait between tiles but the progress's,
//! two tiles behind. The host forms (`pass`, `decode_2d`, `encode_2d`) are the same blend in the same f32 operations:
//! what the GPU's is checked against, bit for bit.

use std::collections::VecDeque;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::tensor::{DType, Tensor};

pub(crate) static TILES: KernelSource = KernelSource {
    name: "tiles",
    src: include_str!("../../kernels/tiles.cu"),
    no_fma: true,
};

/// What a whole VAE pass takes beyond its activations, in bytes: what the pool keeps apart for any pass (about 256
/// MiB, measured) and the weights a streamed pass fetches (at most 190 MiB, FLUX.1's decoder).
pub const PASS_MARGIN: u64 = 512 << 20;

/// The GPU memory a whole VAE pass over `h` x `w` pixels takes, in bytes: `per_channel` bytes a pixel for each of
/// the `width` channels its widest full-size layer has (`examples/vae_memory` measures it), and `PASS_MARGIN`.
pub fn pass_bytes(h: usize, w: usize, width: usize, per_channel: u64) -> u64 {
    (h * w * width) as u64 * per_channel + PASS_MARGIN
}

/// How a pass's output relates to its input along a side.
#[derive(Clone, Copy, Debug)]
pub enum Scale {
    /// a decoder's: an input cell gives `k` output cells
    Up(usize),
    /// an encoder's: `k` input cells give an output cell
    Down(usize),
}

impl Scale {
    /// The output cells for `n` input cells (also a tile's place in the output, and its feather).
    fn of(self, n: usize) -> usize {
        match self {
            Scale::Up(k) => n * k,
            // (Python's round: a half to even)
            Scale::Down(k) => (n as f64 / k as f64).round_ties_even() as usize,
        }
    }
}

/// A tile: its first row and column and its height and width, in input cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub y: usize,
    pub x: usize,
    pub h: usize,
    pub w: usize,
}

/// The tiles along a side of `n` cells: each one's start and length.
pub fn spans(n: usize, tile: usize, overlap: usize) -> Result<Vec<(usize, usize)>> {
    if n <= tile {
        return Ok(vec![(0, n)]);
    }
    ensure!(
        tile > overlap,
        "tiles of {tile} cells overlapping by {overlap}: a tile must be larger than the overlap"
    );
    Ok((0..n - overlap)
        .step_by(tile - overlap)
        .map(|p| (p, tile.min(n - p)))
        .collect())
}

/// The tiles a pass over `h` x `w` cells runs, in its order (row by row).
pub fn tiles(h: usize, w: usize, tile_h: usize, tile_w: usize, overlap: usize) -> Result<Vec<Tile>> {
    let (ys, xs) = (spans(h, tile_h, overlap)?, spans(w, tile_w, overlap)?);
    Ok(ys
        .iter()
        .flat_map(|&(y, th)| xs.iter().map(move |&(x, tw)| Tile { y, x, h: th, w: tw }))
        .collect())
}

/// A tile's weights along a side of `len` output cells: rising over the first `feather` cells and falling over the
/// last (all ones when the side is no longer than the feather).
fn feather(len: usize, feather: usize) -> Vec<f32> {
    let mut m = vec![1f32; len];
    if feather >= len {
        return m;
    }
    for t in 0..feather {
        let a = ((t + 1) as f64 / feather as f64) as f32;
        m[t] *= a;
        m[len - 1 - t] *= a;
    }
    m
}

/// One tiled pass over an input of `h` x `w` cells, in tiles of `tile_h` x `tile_w` overlapping by `overlap`: `run`
/// gives a tile's output, `c` channels of its height and width scaled by `scale`, row-major. The whole output,
/// [c, h', w'] row-major.
pub fn pass(
    h: usize,
    w: usize,
    (tile_h, tile_w): (usize, usize),
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let (oh, ow) = (scale.of(h), scale.of(w));
    let shape = |v: &Vec<f32>, th: usize, tw: usize| {
        ensure!(
            v.len() == c * th * tw,
            "a tile's output has {} values, expected {c} x {th} x {tw}",
            v.len()
        );
        Ok(())
    };
    if h <= tile_h && w <= tile_w {
        let v = run(Tile { y: 0, x: 0, h, w })?;
        shape(&v, oh, ow)?;
        return Ok(v);
    }
    let mut out = vec![0f32; c * oh * ow];
    let mut div = vec![0f32; oh * ow];
    let fe = scale.of(overlap);
    for t in tiles(h, w, tile_h, tile_w, overlap)? {
        let ps = run(t)?;
        let (th, tw) = (scale.of(t.h), scale.of(t.w));
        shape(&ps, th, tw)?;
        let (oy, ox) = (scale.of(t.y), scale.of(t.x));
        let (my, mx) = (feather(th, fe), feather(tw, fe));
        let (ly, lx) = (th.min(oh - oy), tw.min(ow - ox));
        for yy in 0..ly {
            let row = (oy + yy) * ow + ox;
            for xx in 0..lx {
                div[row + xx] += my[yy] * mx[xx];
            }
            for ch in 0..c {
                let o = &mut out[ch * oh * ow + row..ch * oh * ow + row + lx];
                let p = &ps[(ch * th + yy) * tw..(ch * th + yy) * tw + lx];
                for xx in 0..lx {
                    o[xx] += p[xx] * (my[yy] * mx[xx]);
                }
            }
        }
    }
    for ch in 0..c {
        for (o, d) in out[ch * oh * ow..(ch + 1) * oh * ow].iter_mut().zip(&div) {
            *o /= d;
        }
    }
    Ok(out)
}

/// A 2D VAE's decode in tiles of `tile` cells: three passes, with tiles `tile / 2` wide and `tile * 2` tall, `tile * 2`
/// wide and `tile / 2` tall, and `tile` square, averaged.
pub fn decode_2d(
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    averaged(h, w, &shapes_2d(tile, true), overlap, scale, c, run)
}

/// A 2D VAE's encode in tiles of `tile` pixels: `decode_2d`'s three passes, in the other order.
pub fn encode_2d(
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    averaged(h, w, &shapes_2d(tile, false), overlap, scale, c, run)
}

/// The three passes' tiles (height, width), in the order they are summed.
fn shapes_2d(tile: usize, decode: bool) -> [(usize, usize); 3] {
    let (tall, wide, square) = ((tile * 2, tile / 2), (tile / 2, tile * 2), (tile, tile));
    if decode {
        [tall, wide, square]
    } else {
        [square, wide, tall]
    }
}

/// The tiles all the passes of a 2D decode (`decode`) or encode run, for its progress.
pub fn count_2d(h: usize, w: usize, tile: usize, overlap: usize, decode: bool) -> Result<usize> {
    let mut n = 0;
    for (th, tw) in shapes_2d(tile, decode) {
        n += count(h, w, (th, tw), overlap)?;
    }
    Ok(n)
}

/// The tiles one pass runs (one when the input fits a tile).
pub fn count(h: usize, w: usize, (tile_h, tile_w): (usize, usize), overlap: usize) -> Result<usize> {
    if h <= tile_h && w <= tile_w {
        return Ok(1);
    }
    Ok(tiles(h, w, tile_h, tile_w, overlap)?.len())
}

/// The passes' outputs summed in order and divided by their count.
fn averaged(
    h: usize,
    w: usize,
    shapes: &[(usize, usize)],
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let mut sum: Option<Vec<f32>> = None;
    for &s in shapes {
        let o = pass(h, w, s, overlap, scale, c, run)?;
        match &mut sum {
            None => sum = Some(o),
            Some(acc) => acc.iter_mut().zip(&o).for_each(|(a, b)| *a += b),
        }
    }
    let mut v = sum.unwrap_or_default();
    let n = shapes.len() as f32;
    v.iter_mut().for_each(|a| *a /= n);
    Ok(v)
}

/// What a GPU pass reports its progress by: each tile done, and how many there are.
pub type Progress<'a> = &'a mut dyn FnMut(usize, usize);

/// A GPU pass's tiles in flight: each tile's mark in the stream, waited for two tiles behind (so the GPU always has
/// the next tile queued) and told to `progress` as it finishes.
struct InFlight<'a> {
    marks: VecDeque<crate::device::Mark>,
    done: usize,
    of: usize,
    progress: Progress<'a>,
}

impl InFlight<'_> {
    /// A tile queued: waits for the one two before it.
    fn queued(&mut self, e: &Engine) -> Result<()> {
        self.marks.push_back(e.dev.mark()?);
        while self.marks.len() > 2 {
            self.finish_one()?;
        }
        Ok(())
    }

    fn finish_one(&mut self) -> Result<()> {
        if let Some(m) = self.marks.pop_front() {
            m.wait()?;
            self.done += 1;
            (self.progress)(self.done, self.of);
        }
        Ok(())
    }

    /// Waits for every tile.
    fn finish(&mut self) -> Result<()> {
        while !self.marks.is_empty() {
            self.finish_one()?;
        }
        Ok(())
    }
}

/// `pass` on the GPU: `run` gives a tile's output as a [c, h', w'] F32 tensor; the whole output, [c, H', W'] (`first`
/// None), or added to `first`'s sum of earlier passes (which it then is).
#[allow(clippy::too_many_arguments)]
fn pass_into(
    e: &Engine,
    h: usize,
    w: usize,
    (tile_h, tile_w): (usize, usize),
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Tensor>,
    acc: Option<Tensor>,
    fl: &mut InFlight,
) -> Result<Tensor> {
    let (oh, ow) = (scale.of(h), scale.of(w));
    let shape = |t: &Tensor, th: usize, tw: usize| {
        ensure!(
            t.dt == DType::F32 && t.shape.0 == [c, th, tw],
            "a tile's output is {:?} {:?}, expected F32 [{c}, {th}, {tw}]",
            t.dt,
            t.shape
        );
        Ok(())
    };
    let n = (c * oh * ow) as u64;
    let plane = (oh * ow) as u64;
    let first = acc.is_none() as i32;
    let acc = match acc {
        Some(a) => a,
        None => Tensor::alloc(&e.dev, DType::F32, [c, oh, ow])?,
    };
    if h <= tile_h && w <= tile_w {
        let v = run(Tile { y: 0, x: 0, h, w })?;
        shape(&v, oh, ow)?;
        let f = e.dev.function(&TILES, "tile_add")?;
        let (ap, vp) = (acc.ptr(), v.ptr());
        launch(
            &e.dev,
            &f,
            (blocks_for(n as usize), 1, 1),
            256,
            0,
            &mut [arg(&ap), arg(&vp), arg(&n), arg(&first)],
        )?;
        fl.queued(e)?;
        return Ok(acc);
    }
    let out = Tensor::zeros(&e.dev, DType::F32, [c, oh, ow])?;
    let div = Tensor::zeros(&e.dev, DType::F32, [oh, ow])?;
    let blend = e.dev.function(&TILES, "tile_blend")?;
    let fe = scale.of(overlap) as i32;
    for t in tiles(h, w, tile_h, tile_w, overlap)? {
        let ps = run(t)?;
        let (th, tw) = (scale.of(t.h), scale.of(t.w));
        shape(&ps, th, tw)?;
        let (oy, ox) = (scale.of(t.y), scale.of(t.x));
        let (ly, lx) = (th.min(oh - oy), tw.min(ow - ox));
        let (op, dp, pp) = (out.ptr(), div.ptr(), ps.ptr());
        let ints = [c, ow, oy, ox, th, tw, ly, lx].map(|v| v as i32);
        launch(
            &e.dev,
            &blend,
            (blocks_for(c * ly * lx), 1, 1),
            256,
            0,
            &mut [
                arg(&op),
                arg(&dp),
                arg(&pp),
                arg(&ints[0]),
                arg(&ints[1]),
                arg(&plane),
                arg(&ints[2]),
                arg(&ints[3]),
                arg(&ints[4]),
                arg(&ints[5]),
                arg(&ints[6]),
                arg(&ints[7]),
                arg(&fe),
            ],
        )?;
        fl.queued(e)?;
    }
    let f = e.dev.function(&TILES, "tile_norm")?;
    let (ap, op, dp) = (acc.ptr(), out.ptr(), div.ptr());
    launch(
        &e.dev,
        &f,
        (blocks_for(n as usize), 1, 1),
        256,
        0,
        &mut [arg(&ap), arg(&op), arg(&dp), arg(&plane), arg(&n), arg(&first)],
    )?;
    Ok(acc)
}

/// `pass` on the GPU: `run` gives each tile's output as a [c, h', w'] F32 tensor on the GPU, and the whole output is
/// a [c, H', W'] tensor. `progress` is told each tile done.
#[allow(clippy::too_many_arguments)]
pub fn pass_gpu(
    e: &Engine,
    h: usize,
    w: usize,
    tile: (usize, usize),
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Tensor>,
    progress: Progress,
) -> Result<Tensor> {
    let of = count(h, w, tile, overlap)?;
    let mut fl = InFlight {
        marks: VecDeque::new(),
        done: 0,
        of,
        progress,
    };
    let v = pass_into(e, h, w, tile, overlap, scale, c, run, None, &mut fl)?;
    fl.finish()?;
    Ok(v)
}

/// `decode_2d` on the GPU (`pass_gpu`'s tiles).
#[allow(clippy::too_many_arguments)]
pub fn decode_2d_gpu(
    e: &Engine,
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Tensor>,
    progress: Progress,
) -> Result<Tensor> {
    averaged_gpu(e, h, w, &shapes_2d(tile, true), overlap, scale, c, run, progress)
}

/// `encode_2d` on the GPU (`pass_gpu`'s tiles).
#[allow(clippy::too_many_arguments)]
pub fn encode_2d_gpu(
    e: &Engine,
    h: usize,
    w: usize,
    tile: usize,
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Tensor>,
    progress: Progress,
) -> Result<Tensor> {
    averaged_gpu(e, h, w, &shapes_2d(tile, false), overlap, scale, c, run, progress)
}

/// `averaged` on the GPU.
#[allow(clippy::too_many_arguments)]
fn averaged_gpu(
    e: &Engine,
    h: usize,
    w: usize,
    shapes: &[(usize, usize)],
    overlap: usize,
    scale: Scale,
    c: usize,
    run: &mut dyn FnMut(Tile) -> Result<Tensor>,
    progress: Progress,
) -> Result<Tensor> {
    let mut of = 0;
    for &s in shapes {
        of += count(h, w, s, overlap)?;
    }
    let mut fl = InFlight {
        marks: VecDeque::new(),
        done: 0,
        of,
        progress,
    };
    let mut acc = None;
    for &s in shapes {
        acc = Some(pass_into(e, h, w, s, overlap, scale, c, run, acc, &mut fl)?);
    }
    let acc = acc.ok_or_else(|| crate::Error::Core("a tiled pass of no passes".into()))?;
    let f = e.dev.function(&TILES, "tile_mean")?;
    let (ap, n, k) = (acc.ptr(), acc.numel() as u64, shapes.len() as f32);
    launch(
        &e.dev,
        &f,
        (blocks_for(acc.numel()), 1, 1),
        256,
        0,
        &mut [arg(&ap), arg(&n), arg(&k)],
    )?;
    fl.finish()?;
    Ok(acc)
}

/// An interleaved RGB picture (`w` x `h`) cropped to the centre to multiples of `cell` pixels (a side's leftover
/// split, the extra one at the end), with its new width and height.
pub fn crop_to_cells<T: Copy>(rgb: &[T], w: usize, h: usize, cell: usize) -> Result<(Vec<T>, usize, usize)> {
    let (cw, ch) = (w / cell * cell, h / cell * cell);
    crate::error::ensure!(
        cw > 0 && ch > 0,
        "VAE encode: {w} x {h} is smaller than {cell} x {cell}"
    );
    if (cw, ch) == (w, h) {
        return Ok((rgb.to_vec(), w, h));
    }
    let t = Tile {
        y: (h % cell) / 2,
        x: (w % cell) / 2,
        h: ch,
        w: cw,
    };
    Ok((crop_rgb(rgb, w, t), cw, ch))
}

/// A latent ([c, h, w]) padded at the end to whole `patch` x `patch` patches circularly (an added row or column is
/// the first one, as `torch.nn.functional.pad`'s circular mode); itself when its sides are whole patches.
pub fn pad_to_patches(e: &Engine, t: &Tensor, patch: usize) -> Result<Tensor> {
    let [c, h, w] = t.shape.dims3("latent")?;
    let (ph, pw) = (h.div_ceil(patch) * patch, w.div_ceil(patch) * patch);
    if (ph, pw) == (h, w) {
        return Ok(t.clone());
    }
    let v = t.to_f32()?;
    let mut o = vec![0f32; c * ph * pw];
    for ch in 0..c {
        for y in 0..ph {
            for x in 0..pw {
                o[(ch * ph + y) * pw + x] = v[(ch * h + y % h) * w + x % w];
            }
        }
    }
    Tensor::from_f32(&e.dev, [c, ph, pw], &o)
}

/// A model's output for a padded latent (`pad_to_patches`) cut back to the latent's `h` x `w` (its top-left part).
pub fn cut_to(e: &Engine, t: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let [c, ph, pw] = t.shape.dims3("output")?;
    if (ph, pw) == (h, w) {
        return Ok(t.clone());
    }
    Tensor::from_f32(
        &e.dev,
        [c, h, w],
        &crop(&t.to_f32()?, c, ph, pw, Tile { y: 0, x: 0, h, w }),
    )
}

/// A crop of a [c, h, w] row-major array.
pub fn crop(v: &[f32], c: usize, h: usize, w: usize, t: Tile) -> Vec<f32> {
    debug_assert_eq!(v.len(), c * h * w);
    let mut o = Vec::with_capacity(c * t.h * t.w);
    for ch in 0..c {
        for y in t.y..t.y + t.h {
            let r = (ch * h + y) * w + t.x;
            o.extend_from_slice(&v[r..r + t.w]);
        }
    }
    o
}

/// A crop of an interleaved RGB picture (8-bit, or F32 as a VAE takes it) `w` pixels wide.
pub fn crop_rgb<T: Copy>(rgb: &[T], w: usize, t: Tile) -> Vec<T> {
    let mut o = Vec::with_capacity(t.h * t.w * 3);
    for y in t.y..t.y + t.h {
        let r = (y * w + t.x) * 3;
        o.extend_from_slice(&rgb[r..r + t.w * 3]);
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiles' starts are range(0, n - overlap, tile - overlap), the last cut at the side.
    #[test]
    fn spans_start_every_tile_less_overlap() {
        assert_eq!(spans(64, 64, 16).unwrap(), vec![(0, 64)]);
        assert_eq!(spans(100, 64, 16).unwrap(), vec![(0, 64), (48, 52)]);
        assert_eq!(spans(128, 32, 4).unwrap().len(), 5);
        assert_eq!(spans(128, 32, 4).unwrap()[4], (112, 16));
        assert!(spans(100, 16, 16).is_err());
    }

    /// A pass whose tiles each give their own input back (scaled up) gives the input back: the weights sum to one.
    #[test]
    fn identity_tiles_give_the_input_back() {
        let (c, h, w, k) = (2, 37, 53, 4);
        let v: Vec<f32> = (0..c * h * w).map(|i| (i as f32 * 0.37).sin()).collect();
        let up: Vec<f32> = {
            let mut o = vec![0f32; c * h * k * w * k];
            for ch in 0..c {
                for y in 0..h * k {
                    for x in 0..w * k {
                        o[(ch * h * k + y) * w * k + x] = v[(ch * h + y / k) * w + x / k];
                    }
                }
            }
            o
        };
        let mut run = |t: Tile| -> Result<Vec<f32>> {
            let p = crop(&v, c, h, w, t);
            let mut o = vec![0f32; c * t.h * k * t.w * k];
            for ch in 0..c {
                for y in 0..t.h * k {
                    for x in 0..t.w * k {
                        o[(ch * t.h * k + y) * t.w * k + x] = p[(ch * t.h + y / k) * t.w + x / k];
                    }
                }
            }
            Ok(o)
        };
        let out = decode_2d(h, w, 16, 4, Scale::Up(k), c, &mut run).unwrap();
        let worst = out.iter().zip(&up).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "{worst}");
    }

    /// An encoder's tiles land at their input's place divided by the scale, and a pass of identity tiles (scaled
    /// down) gives the input back.
    #[test]
    fn down_scaled_tiles_land_in_place() {
        let (h, w, k) = (96, 160, 16);
        let mut run = |t: Tile| -> Result<Vec<f32>> {
            let (th, tw) = (t.h / k, t.w / k);
            Ok((0..th * tw)
                .map(|i| ((t.y / k + i / tw) * 100 + t.x / k + i % tw) as f32)
                .collect())
        };
        let out = encode_2d(h, w, 64, 16, Scale::Down(k), 1, &mut run).unwrap();
        for (i, v) in out.iter().enumerate() {
            let want = ((i / (w / k)) * 100 + i % (w / k)) as f32;
            assert!((v - want).abs() < 1e-3, "{i}: {v} {want}");
        }
    }

    /// A tile's weights rise over the feather at both ends.
    #[test]
    fn feather_rises_and_falls() {
        assert_eq!(feather(6, 2), vec![0.5, 1.0, 1.0, 1.0, 1.0, 0.5]);
        assert_eq!(feather(2, 4), vec![1.0, 1.0]);
        assert_eq!(feather(3, 2), vec![0.5, 1.0, 0.5]);
    }
}
