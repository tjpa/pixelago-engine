//! LTX-2.5's video encoder, on one picture: a frame held in a video, or a guide, to its latent.
//!
//! The encoder is a stack of causal 3D convolutions that see the first frame repeated before a video. All the frames
//! they see of a lone picture are then the same, at every depth (halving the frames first doubles the first one), so
//! each comes to a 2D convolution by the sum of its kernel over time, which is all that is kept.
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
/// How far each halving reduces frames and sides, in order: one after each run of blocks but the last.
const HALVINGS: [(usize, usize); 4] = [(1, 2), (2, 1), (2, 2), (2, 2)];

struct Conv {
    w: Tensor,
    b: Tensor,
}

impl Conv {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str) -> Result<Conv> {
        let name = format!("encoder.{pre}.conv.weight");
        let shape = ck.get(&name)?.shape.clone();
        ensure!(
            shape.len() == 5 && shape[2..] == [3, 3, 3],
            "{name} is {shape:?}, expected a 3 x 3 x 3 convolution"
        );
        let all = ck.read_f32(&name)?;
        let sum = all.chunks_exact(27);
        let sum: Vec<f32> = sum.flat_map(|k| (0..9).map(|i| k[i] + k[9 + i] + k[18 + i])).collect();
        let b = ck.read_f32(&format!("encoder.{pre}.conv.bias"))?;
        ensure!(b.len() == shape[0], "{name}: {} biases", b.len());
        Ok(Conv {
            w: Tensor::from_f32(&e.dev, [shape[0], shape[1], 3, 3], &sum)?,
            b: Tensor::from_f32(&e.dev, [shape[0]], &b)?,
        })
    }

    fn apply(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        ops::conv2d(e, x, &self.w, Some(&self.b), false)
    }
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
}

impl FrameEncoder {
    /// Reads the encoder of a video VAE's file onto the GPU (0.4 GB), where it stays until it is dropped.
    pub fn load(e: &Engine, ck: &Checkpoint) -> Result<FrameEncoder> {
        let conv = |pre: &str| Conv::load(e, ck, pre);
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
        })
    }

    /// The latent of a picture (`rgb`: h x w x 3 in 0..1, the sides multiples of 32), [128, 1, h / 32, w / 32].
    pub fn encode(&self, e: &Engine, rgb: &[f32], w: usize, h: usize) -> Result<Tensor> {
        ensure!(
            w > 0 && h > 0 && w.is_multiple_of(PIXELS) && h.is_multiple_of(PIXELS) && rgb.len() == 3 * w * h,
            "a frame of {w} x {h}"
        );
        // cells of 4 x 4 pixels: a channel for each colour, place across and place down
        let (ch, cw) = (h / PATCH, w / PATCH);
        let mut x = Vec::with_capacity(rgb.len());
        for k in 0..3 * PATCH * PATCH {
            let (c, across, down) = (k / 16, k / 4 % 4, k % 4);
            for i in 0..ch * cw {
                let (y, x0) = (i / cw * PATCH + down, i % cw * PATCH + across);
                x.push(rgb[(y * w + x0) * 3 + c] * 2.0 - 1.0);
            }
        }
        let x = Tensor::from_f32(&e.dev, [3 * PATCH * PATCH, ch, cw], &x)?;
        let mut x = self.conv_in.apply(e, &x)?;
        for l in &self.levels {
            for [a, b] in &l.blocks {
                let y = a.apply(e, &norm(e, &x)?)?;
                x = ops::add(e, &x, &b.apply(e, &norm(e, &y)?)?)?;
            }
            if let Some((c, by)) = &l.halve {
                x = halve(e, &c.apply(e, &x)?, &x, *by)?;
            }
        }
        let x = self.conv_out.apply(e, &norm(e, &x)?)?;
        let [c, h, w] = x.shape.dims3("the encoder's output")?;
        ensure!(c >= CH, "the video VAE's encoder gives {c} channels");
        let mut z = x.slice0(0, CH)?.to_f32()?;
        for (c, plane) in z.chunks_exact_mut(h * w).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v - self.mean[c]) / self.std[c]);
        }
        Tensor::from_f32(&e.dev, [CH, 1, h, w], &z)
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

/// Fewer places of more channels: the convolution's y, plus x averaged to as many channels.
fn halve(e: &Engine, y: &Tensor, x: &Tensor, (st, s): (usize, usize)) -> Result<Tensor> {
    let ([yc, h, w], [c, _, _]) = (y.shape.dims3("a halving")?, x.shape.dims3("a halving")?);
    let oc = yc * st * s * s;
    ensure!(
        h.is_multiple_of(s) && w.is_multiple_of(s) && (c * st * s * s).is_multiple_of(oc),
        "a halving of {c} channels of {h} x {w} to {oc}"
    );
    let o = Tensor::alloc(&e.dev, DType::F32, [oc, h / s, w / s])?;
    let (yp, xp, op) = (y.ptr(), x.ptr(), o.ptr());
    let is = [c, oc, h, w, st, s].map(|v| v as i32);
    let mut args = vec![arg(&yp), arg(&xp), arg(&op)];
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
