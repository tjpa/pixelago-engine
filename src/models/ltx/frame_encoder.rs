//! LTX-2.5's video encoder: a picture or a clip held in a video, to its latent.
//!
//! The encoder is a stack of causal 3D convolutions that see the first frame repeated before a video. All the frames
//! they see of a lone picture are then the same, at every depth (halving the frames first doubles the first one), so
//! each comes to a 2D convolution by the sum of its kernel over time, which is all that is kept for one.
//!
//! A clip goes through a frame at a time: a convolution keeps the two frames before the one it is at, and a halving of
//! the frames the first of each two. So a clip of any length takes the memory of a few frames, and nothing is cut. Its
//! products read F16 values and are summed in F32.
use crate::Engine;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

use super::video_decoder::LTX_VAE;

const EPS: f32 = 1e-8;
/// Pixels a side of the cells the encoder starts from, and of a latent cell.
const PATCH: usize = 4;
const PIXELS: usize = super::dit::PIXELS;
const CH: usize = super::dit::CH;
const FRAMES: usize = super::dit::FRAMES;
/// How far each halving reduces frames and sides, in order: one after each run of blocks but the last.
const HALVINGS: [(usize, usize); 4] = [(1, 2), (2, 1), (2, 2), (2, 2)];

/// Values of a product's scratch, and what its rows of places are a multiple of: another stride runs at half the rate.
const SCRATCH: usize = 128 << 20;
const STRIDE: usize = 64;
/// The frames a convolution sees at once.
const TAPS: usize = 3;

struct Conv {
    /// F32 [out, in, 3, 3], or for clips F16 [out, 3 in, 3, 3]: the kernel for the earliest frame first
    w: Tensor,
    b: Tensor,
}

impl Conv {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, clips: bool) -> Result<Conv> {
        let name = format!("encoder.{pre}.conv.weight");
        let shape = ck.get(&name)?.shape.clone();
        ensure!(
            shape.len() == 5 && shape[2..] == [3, 3, 3],
            "{name} is {shape:?}, expected a 3 x 3 x 3 convolution"
        );
        let all = ck.read_f32(&name)?;
        let (taps, w): (usize, Vec<f32>) = if clips {
            let mut w = vec![0.0; all.len()];
            for (w, o) in w.chunks_exact_mut(shape[1] * 27).zip(all.chunks_exact(shape[1] * 27)) {
                for (t, w) in w.chunks_exact_mut(shape[1] * 9).enumerate() {
                    for (w, k) in w.chunks_exact_mut(9).zip(o.chunks_exact(27)) {
                        w.copy_from_slice(&k[9 * t..][..9]);
                    }
                }
            }
            (TAPS, w)
        } else {
            let sum = all.chunks_exact(27);
            (
                1,
                sum.flat_map(|k| (0..9).map(|i| k[i] + k[9 + i] + k[18 + i])).collect(),
            )
        };
        let b = ck.read_f32(&format!("encoder.{pre}.conv.bias"))?;
        ensure!(b.len() == shape[0], "{name}: {} biases", b.len());
        let w = Tensor::from_f32(&e.dev, [shape[0], taps * shape[1], 3, 3], &w)?;
        Ok(Conv {
            w: if clips { ops::cast(e, &w, DType::F16)? } else { w },
            b: Tensor::from_f32(&e.dev, [shape[0]], &b)?,
        })
    }

    /// The next frame's output; `before` holds what a clip's frames before it leave (None: a picture's).
    fn apply(&self, e: &Engine, x: &Tensor, before: Option<&mut Before>) -> Result<Tensor> {
        let Some(before) = before else {
            return ops::conv2d(e, x, &self.w, Some(&self.b), false);
        };
        let [c, h, w] = x.shape.dims3("the encoder's values")?;
        let [one, two] = before.take().unwrap_or_else(|| [x.clone(), x.clone()]);
        // (a chunk of places at a time, their inputs as columns)
        let (o, k, places) = (self.w.shape.0[0], TAPS * c * 9, h * w);
        let chunk = (SCRATCH / k / STRIDE).max(1) * STRIDE;
        let chunk = chunk.min(places.next_multiple_of(STRIDE));
        let col = Tensor::alloc(&e.dev, DType::F16, [k * chunk])?;
        let y = Tensor::alloc(&e.dev, DType::F32, [o, h, w])?;
        let columns = e.dev.function(&LTX_VAE, "ve_columns")?;
        for p0 in (0..places).step_by(chunk) {
            let n = chunk.min(places - p0);
            let ld = n.next_multiple_of(STRIDE);
            let (seen, cp) = ([one.ptr(), two.ptr(), x.ptr()], col.ptr());
            let (is, at, ends) = ([c, h, w].map(|v| v as i32), p0 as i64, [n, ld].map(|v| v as i32));
            let mut args: Vec<_> = seen.iter().map(arg).collect();
            args.push(arg(&cp));
            args.extend(is.iter().map(arg));
            args.push(arg(&at));
            args.extend(ends.iter().map(arg));
            let grid = (n.div_ceil(256) as u32, (TAPS * c.div_ceil(32) * 9) as u32, 1);
            launch(&e.dev, &columns, grid, 256, 0, &mut args)?;
            ops::gemm_half(e, [n, o, k], (&col, ld), &self.w, (&y, places, p0))?;
        }
        ops::add_channels(e, &y, &self.b)?;
        *before = Some([two, x.clone()]);
        Ok(y)
    }
}

/// The two frames a convolution saw last (None before a clip's first).
type Before = Option<[Tensor; TAPS - 1]>;

/// What a clip's frames leave for those after them.
#[derive(Default)]
struct Past {
    /// each convolution's, in the order they are run
    convs: Vec<Before>,
    /// each level's first frame of two, where its halving takes two: the convolution's output and its input
    firsts: Vec<Option<[Tensor; 2]>>,
    begun: bool,
}

/// Residual blocks of two convolutions, and the halving after them.
struct Level {
    blocks: Vec<[Conv; 2]>,
    halve: Option<(Conv, (usize, usize))>,
}

pub struct FrameEncoder {
    conv_in: Conv,
    levels: Vec<Level>,
    conv_out: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
    clips: bool,
}

impl FrameEncoder {
    /// Reads the encoder of a video VAE's file onto the GPU (0.4 GB, or for `clips` 0.6), where it stays until it is
    /// dropped.
    pub fn load(e: &Engine, ck: &Checkpoint, clips: bool) -> Result<FrameEncoder> {
        let conv = |pre: &str| Conv::load(e, ck, pre, clips);
        let mut levels = Vec::new();
        for i in 0..=HALVINGS.len() {
            let at = |b: usize| format!("down_blocks.{}.res_blocks.{b}", 2 * i);
            let blocks = (0..)
                .take_while(|b| {
                    ck.tensors
                        .contains_key(&format!("encoder.{}.conv1.conv.weight", at(*b)))
                })
                .map(|b| Ok([conv(&format!("{}.conv1", at(b)))?, conv(&format!("{}.conv2", at(b)))?]))
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                !blocks.is_empty(),
                "the video VAE's file has no encoder, or another one"
            );
            let halve = match HALVINGS.get(i) {
                Some(by) => Some((conv(&format!("down_blocks.{}.conv", 2 * i + 1))?, *by)),
                None => None,
            };
            levels.push(Level { blocks, halve });
        }
        let stat = |n: &str| -> Result<Vec<f32>> {
            let v = ck.read_f32(&format!("per_channel_statistics.{n}"))?;
            ensure!(v.len() == CH, "{n}: {} values, expected {CH}", v.len());
            Ok(v)
        };
        Ok(FrameEncoder {
            conv_in: conv("conv_in")?,
            levels,
            conv_out: conv("conv_out")?,
            mean: stat("mean-of-means")?,
            std: stat("std-of-means")?,
            clips,
        })
    }

    /// The latent of a picture (`rgb`: h x w x 3 in 0..1, the sides multiples of 32), [128, 1, h / 32, w / 32].
    pub fn encode(&self, e: &Engine, rgb: &[f32], w: usize, h: usize) -> Result<Tensor> {
        let mut past = Past::default();
        let z = self.next(e, rgb, w, h, self.clips.then_some(&mut past))?;
        let z = z.expect("a first frame has a latent of its own");
        Tensor::from_f32(&e.dev, [CH, 1, h / PIXELS, w / PIXELS], &z)
    }

    /// The latent of a clip's `n` frames, `frame(i)` as `encode` takes one, [128, k, h / 32, w / 32]. One that begins a
    /// video has 8 k + 1 frames, and k + 1 latent frames; one from `within` a video 8 k, and k: its first frame is seen
    /// once more before it, in the place of the frame that is a latent frame alone. `step` is called after each frame.
    pub fn encode_clip(
        &self,
        e: &Engine,
        n: usize,
        within: bool,
        frame: &mut dyn FnMut(usize) -> Result<Vec<f32>>,
        (w, h): (usize, usize),
        step: &mut dyn FnMut(usize, usize) -> Result<()>,
    ) -> Result<Tensor> {
        ensure!(self.clips, "an encoder loaded for pictures");
        ensure!(
            n > 0 && (n - 1 + within as usize).is_multiple_of(FRAMES),
            "a clip of {n} frames"
        );
        let mut past = Past::default();
        let mut latents = Vec::new();
        for i in 0..n {
            let rgb = frame(i)?;
            if i == 0 && within {
                self.next(e, &rgb, w, h, Some(&mut past))?;
            }
            latents.extend(self.next(e, &rgb, w, h, Some(&mut past))?);
            step(i + 1, n)?;
        }
        let plane = h / PIXELS * (w / PIXELS);
        let z: Vec<f32> = (0..CH)
            .flat_map(|c| {
                latents
                    .iter()
                    .flat_map(move |z| z[c * plane..][..plane].iter().copied())
            })
            .collect();
        Tensor::from_f32(&e.dev, [CH, latents.len(), h / PIXELS, w / PIXELS], &z)
    }

    /// The latent frame that ends with the next frame `rgb`: a picture's, or of a clip whose frames before it left `past`
    /// its first one's and every 8th's after it.
    fn next(
        &self,
        e: &Engine,
        rgb: &[f32],
        w: usize,
        h: usize,
        mut past: Option<&mut Past>,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(
            w > 0 && h > 0 && w.is_multiple_of(PIXELS) && h.is_multiple_of(PIXELS) && rgb.len() == 3 * w * h,
            "a frame of {w} x {h}"
        );
        // cells of 4 x 4 pixels: a channel for each colour, place across and place down
        let (ch, cw) = (h / PATCH, w / PATCH);
        let mut x = vec![0.0; rgb.len()];
        // (a thread for each place down in the cells, whose planes are its own)
        let mut planes: [Vec<&mut [f32]>; PATCH] = Default::default();
        for (k, plane) in x.chunks_exact_mut(ch * cw).enumerate() {
            planes[k % PATCH].push(plane);
        }
        std::thread::scope(|s| {
            for (down, mut planes) in planes.into_iter().enumerate() {
                s.spawn(move || {
                    let rows = rgb.chunks_exact(3 * w).skip(down).step_by(PATCH);
                    for (line, row) in rows.enumerate() {
                        for (at, cell) in row.as_chunks::<{ 3 * PATCH }>().0.iter().enumerate() {
                            for (i, v) in cell.iter().enumerate() {
                                planes[i % 3 * PATCH + i / 3][line * cw + at] = v * 2.0 - 1.0;
                            }
                        }
                    }
                });
            }
        });
        let x = Tensor::from_f32(&e.dev, [3 * PATCH * PATCH, ch, cw], &x)?;
        let begun = past.as_mut().is_some_and(|p| std::mem::replace(&mut p.begun, true));
        let mut at = 0;
        let mut conv = |c: &Conv, x: &Tensor, past: &mut Option<&mut Past>| {
            let before = past.as_mut().map(|p| {
                if p.convs.len() == at {
                    p.convs.push(None);
                }
                &mut p.convs[at]
            });
            at += 1;
            c.apply(e, x, before)
        };
        let mut x = conv(&self.conv_in, &x, &mut past)?;
        for (i, l) in self.levels.iter().enumerate() {
            for [a, b] in &l.blocks {
                let y = conv(a, &norm(e, &x)?, &mut past)?;
                x = ops::add(e, &x, &conv(b, &norm(e, &y)?, &mut past)?)?;
            }
            let Some((c, by)) = &l.halve else { continue };
            let y = conv(c, &x, &mut past)?;
            let mut first = None;
            if let Some(p) = past.as_mut().filter(|_| by.0 == 2 && begun) {
                p.firsts.resize_with(self.levels.len(), || None);
                first = p.firsts[i].take();
                if first.is_none() {
                    p.firsts[i] = Some([y, x]);
                    return Ok(None);
                }
            }
            // (a video's first frame is halved with itself)
            let [y0, x0] = first.as_ref().map_or([&y, &x], |[y0, x0]| [y0, x0]);
            x = halve(e, [y0, &y], [x0, &x], *by)?;
        }
        let x = conv(&self.conv_out, &norm(e, &x)?, &mut past)?;
        let [c, h, w] = x.shape.dims3("the encoder's output")?;
        ensure!(c >= CH, "the video VAE's encoder gives {c} channels");
        let mut z = x.slice0(0, CH)?.to_f32()?;
        for (c, plane) in z.chunks_exact_mut(h * w).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v - self.mean[c]) / self.std[c]);
        }
        Ok(Some(z))
    }
}

/// Each place's channels over their root mean square, then SiLU.
fn norm(e: &Engine, x: &Tensor) -> Result<Tensor> {
    let [c, h, w] = x.shape.dims3("the encoder's values")?;
    let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
    let (xp, op, ci, n) = (x.ptr(), o.ptr(), c as i32, (h * w) as i64);
    launch(
        &e.dev,
        &e.dev.function(&LTX_VAE, "ve_norm")?,
        ((h * w).div_ceil(256) as u32, 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&op), arg(&ci), arg(&n), arg(&EPS)],
    )?;
    Ok(o)
}

/// Fewer places of more channels: the convolution's y, plus x averaged to as many channels. Each is of two frames, the same
/// one twice or not looked at where only the sides are halved.
fn halve(e: &Engine, [y, y1]: [&Tensor; 2], [x, x1]: [&Tensor; 2], (st, s): (usize, usize)) -> Result<Tensor> {
    let ([yc, h, w], [c, _, _]) = (y.shape.dims3("a halving")?, x.shape.dims3("a halving")?);
    let oc = yc * st * s * s;
    ensure!(
        h.is_multiple_of(s) && w.is_multiple_of(s) && (c * st * s * s).is_multiple_of(oc),
        "a halving of {c} channels of {h} x {w} to {oc}"
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [oc, h / s, w / s])?;
    let (yp, y1p, xp, x1p, op) = (y.ptr(), y1.ptr(), x.ptr(), x1.ptr(), o.ptr());
    let is = [c, oc, h, w, st, s].map(|v| v as i32);
    let mut args = vec![arg(&yp), arg(&y1p), arg(&xp), arg(&x1p), arg(&op)];
    args.extend(is.iter().map(arg));
    launch(
        &e.dev,
        &e.dev.function(&LTX_VAE, "ve_halve")?,
        (o.numel().div_ceil(256) as u32, 1, 1),
        256,
        0,
        &mut args,
    )?;
    Ok(o)
}
