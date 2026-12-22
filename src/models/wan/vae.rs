//! The Wan 2.1 VAE's decoder for one picture (its decode run on a single frame). It is a video VAE: its convolutions
//! are causal in time, but on one frame with nothing before it each sees zeros in its earlier taps, so only a kernel's
//! last time slice counts, and the upsamplers' time convolutions do not run. What is left is a 2D decoder:
//! `conv2` (1x1), `decoder.conv1` (3x3 to 384), a middle of residual, attention, residual, then `decoder.upsamples`
//! (residual blocks and 2x nearest upsamples each with a 3x3 convolution, read from the file's names), and the head
//! (norm, SiLU, 3x3 to RGB). Norms are RMS over the channels (x / |x| * sqrt(C) * gamma); a residual block is norm,
//! SiLU, conv, norm, SiLU, conv plus its input (a 1x1 shortcut when the width changes); attention is single-headed over
//! the pixels. The latent comes as the model takes it and is first taken to the VAE's (times each channel's standard
//! deviation, plus its mean). F32 throughout; the weights (about 70 million) stay on the GPU.
//!
//! It also reads the Wan 2.2 layout as Qwen-Image 2.1's VAE has it (with a time kernel of 1 and no patches: 64 latent
//! channels, 16x down, RGBA out): `decoder.upsamples.<i>` are blocks of three residual blocks and a 2x upsample, each
//! block's input also added through its DupUp shortcut (each channel's 2 x 2 pixels from the input's channels,
//! repeated); the head gives four channels, of which the picture keeps RGB.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::tiles;
use crate::models::vae_tiles::{self, Act, Cut, Tiling};
use crate::ops::{self, gemm_f32_strided};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

pub(crate) static WAN: KernelSource = KernelSource {
    name: "wan",
    src: include_str!("../../../kernels/wan.cu"),
    no_fma: false,
};

/// latent channels
pub const Z: usize = 16;
/// pixels a latent cell covers along a side
pub const DOWNSCALE: usize = 8;
/// Wan 2.1's per-channel latent statistics
const MEAN: [f32; Z] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922,
    -0.9497, 0.2503, -0.2921,
];
const STD: [f32; Z] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253,
    2.8251, 1.9160,
];
/// Qwen-Image 2.1's latent statistics (models::qi21's)
const LATENT22: ([f32; Z22], [f32; Z22]) = (crate::models::qi21::LATENT_MEAN, crate::models::qi21::LATENT_STD);
/// queries a chunk of the middle's attention
const ATTN_CHUNK: usize = 2048;

/// Qwen-Image 2.1's VAE (the Wan 2.2 layout): 64 latent channels, 16x down.
pub const Z22: usize = 64;

/// A decoder or encoder layer, as the file's `decoder.upsamples.<i>` or `encoder.downsamples.<i>` names it.
enum Up {
    Residual(String),
    Attention(String),
    /// 2x nearest, then the 3x3 convolution `<pre>.resample.1`
    Upsample(String),
    /// padded by one on the right and bottom, the 3x3 convolution `<pre>.resample.1` with stride 2
    Downsample(String),
    /// a Wan 2.2 layout block: its layers, then its input added through the DupUp shortcut (`dup`: its time factor and
    /// repeats) when it upsamples
    Block(Vec<Up>, Option<(usize, usize)>),
    /// a Wan 2.2 layout encoder block: its layers, then its input added through the AvgDown shortcut (its time factor,
    /// space factor and group: each output channel the mean of a group of the input's values)
    DownBlock(Vec<Up>, (usize, usize, usize)),
}

pub struct Vae {
    ck: Checkpoint,
    w: std::collections::HashMap<String, Tensor>,
    ups: Vec<Up>,
    /// the encoder's layers (none in a file without an encoder)
    downs: Vec<Up>,
    tf32: bool,
    /// latent channels, and their mean and deviation
    z: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// what a tiled pass's stages share (its norms are each pixel's own: nothing)
    shared: vae_tiles::Shared,
    /// a tiled pass tiles the layers at the latent's resolution too, as when they do not fit whole (for tests)
    tile_latent_layers: std::sync::atomic::AtomicBool,
}

impl Vae {
    /// Loads the decoder of a Wan 2.1 VAE checkpoint, its weights on the GPU in F32.
    pub fn load(e: &Engine, path: impl AsRef<Path>, tf32: bool) -> Result<Vae> {
        let ck = Checkpoint::open(path)?;
        let mut w = std::collections::HashMap::new();
        for (name, info) in &ck.tensors {
            if !["decoder.", "conv2.", "encoder.", "conv1."]
                .iter()
                .any(|p| name.starts_with(p))
            {
                continue;
            }
            let v = ck.read_f32(name)?;
            let s = &info.shape;
            // a 3D kernel [o][i][t][kh][kw]: its last time slice; a norm's gamma [C, 1, 1(, 1)]: C values
            let (v, shape): (Vec<f32>, Vec<usize>) = if s.len() == 5 {
                let (o, i, t, kh, kw) = (s[0], s[1], s[2], s[3], s[4]);
                let mut out = Vec::with_capacity(o * i * kh * kw);
                for oi in 0..o * i {
                    let at = (oi * t + t - 1) * kh * kw;
                    out.extend_from_slice(&v[at..at + kh * kw]);
                }
                (out, vec![o, i, kh, kw])
            } else if name.ends_with(".gamma") {
                (v, vec![s[0]])
            } else {
                (v, s.clone())
            };
            w.insert(name.clone(), Tensor::from_f32(&e.dev, shape, &v)?);
        }
        let z = w.get("conv2.weight").map_or(0, |t| t.shape.0[0]);
        ensure!(
            w.get("conv2.weight").is_some_and(|t| t.shape.0 == [z, z, 1, 1]) && (z == Z || z == Z22),
            "Wan VAE: no conv2 of {Z} or {Z22} channels (not a Wan 2.1 VAE or Qwen-Image 2.1's)"
        );
        let layers = |group: &str, resample: fn(String) -> Up| {
            let mut v = Vec::new();
            for i in 0.. {
                let pre = format!("{group}.{i}");
                let has = |n: &str| w.contains_key(&format!("{pre}.{n}"));
                v.push(if has("residual.0.gamma") {
                    Up::Residual(pre)
                } else if has("to_qkv.weight") {
                    Up::Attention(pre)
                } else if has("resample.1.weight") {
                    resample(pre)
                } else {
                    break;
                });
            }
            v
        };
        let v22 = w.contains_key("decoder.upsamples.0.upsamples.0.residual.0.gamma");
        let (ups, downs) = if v22 {
            // blocks of layers; one that upsamples adds its input through DupUp (in time too when it has a time
            // convolution)
            let mut blocks = Vec::new();
            for i in 0.. {
                let pre = format!("decoder.upsamples.{i}.upsamples");
                let inner = layers(&pre, Up::Upsample);
                if inner.is_empty() {
                    break;
                }
                let dup = match inner.last() {
                    Some(Up::Upsample(up)) => {
                        let first = format!("{pre}.0.residual.2.weight");
                        let cin = w.get(&first).map_or(0, |t| t.shape.0[1]);
                        let cout = w.get(&format!("{up}.resample.1.weight")).map_or(0, |t| t.shape.0[0]);
                        let ft = if w.contains_key(&format!("{up}.time_conv.weight")) {
                            2
                        } else {
                            1
                        };
                        ensure!(
                            cin > 0 && (cout * ft * 4) % cin == 0,
                            "Wan VAE: {pre}'s shortcut from {cin} to {cout} channels"
                        );
                        Some((ft, cout * ft * 4 / cin))
                    }
                    _ => None,
                };
                blocks.push(Up::Block(inner, dup));
            }
            // the encoder's blocks: each adds its input through AvgDown (2x in space when it downsamples, in time too
            // when its downsample has a time convolution)
            let mut downs = Vec::new();
            for i in 0.. {
                let pre = format!("encoder.downsamples.{i}.downsamples");
                let inner = layers(&pre, Up::Downsample);
                if inner.is_empty() {
                    break;
                }
                let cin = w.get(&format!("{pre}.0.residual.2.weight")).map_or(0, |t| t.shape.0[1]);
                let cout = w.get(&format!("{pre}.0.residual.2.weight")).map_or(0, |t| t.shape.0[0]);
                let (ft, fs) = match inner.last() {
                    Some(Up::Downsample(d)) => (
                        if w.contains_key(&format!("{d}.time_conv.weight")) {
                            2
                        } else {
                            1
                        },
                        2,
                    ),
                    _ => (1, 1),
                };
                ensure!(
                    cin > 0 && (cin * ft * fs * fs) % cout == 0,
                    "Wan VAE: {pre}'s shortcut from {cin} to {cout} channels"
                );
                downs.push(Up::DownBlock(inner, (ft, fs, cin * ft * fs * fs / cout)));
            }
            (blocks, downs)
        } else {
            (
                layers("decoder.upsamples", Up::Upsample),
                layers("encoder.downsamples", Up::Downsample),
            )
        };
        ensure!(!ups.is_empty(), "Wan VAE: no decoder.upsamples");
        Ok(Vae {
            ck,
            w,
            ups,
            downs,
            tf32,
            z,
            mean: if v22 { LATENT22.0.to_vec() } else { MEAN.to_vec() },
            std: if v22 { LATENT22.1.to_vec() } else { STD.to_vec() },
            shared: vae_tiles::Shared::new(1),
            tile_latent_layers: Default::default(),
        })
    }

    /// Latent channels: 16 (Wan 2.1) or 64 (Qwen-Image 2.1's).
    pub fn channels(&self) -> usize {
        self.z
    }

    /// Pixels a latent cell covers along a side: 8 (Wan 2.1) or 16 (Qwen-Image 2.1's).
    pub fn downscale(&self) -> usize {
        if self.z == Z22 { 16 } else { DOWNSCALE }
    }

    /// The weights stay on the GPU: nothing to fetch or let go.
    pub fn make_resident(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    pub fn evict(&self, _: &Engine) -> Result<()> {
        Ok(())
    }

    /// The file it was read from.
    pub fn path(&self) -> &Path {
        &self.ck.path
    }

    fn t(&self, name: &str) -> Result<&Tensor> {
        self.w
            .get(name)
            .ok_or_else(|| Error::Checkpoint(format!("Wan VAE: no tensor {name}")))
    }

    fn conv(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        ops::conv2d(
            e,
            x,
            self.t(&format!("{pre}.weight"))?,
            Some(self.t(&format!("{pre}.bias"))?),
            self.tf32,
        )
    }

    fn norm(&self, e: &Engine, x: &Tensor, gamma: &str, silu: bool) -> Result<Tensor> {
        let [c, h, w] = x.shape.dims3("Wan VAE norm")?;
        let g = self.t(gamma)?;
        ensure!(
            g.numel() == c,
            "Wan VAE: {gamma} has {} values for {c} channels",
            g.numel()
        );
        let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
        let p = (h * w) as u64;
        let (xp, gp, op, ci, si) = (x.ptr(), g.ptr(), o.ptr(), c as i32, silu as i32);
        launch(
            &e.dev,
            &e.dev.function(&WAN, "wan_rms_ch")?,
            (blocks_for(h * w), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&gp), arg(&op), arg(&ci), arg(&p), arg(&si)],
        )?;
        Ok(o)
    }

    fn residual(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let h = self.conv(
            e,
            &self.norm(e, x, &format!("{pre}.residual.0.gamma"), true)?,
            &format!("{pre}.residual.2"),
        )?;
        let h = self.conv(
            e,
            &self.norm(e, &h, &format!("{pre}.residual.3.gamma"), true)?,
            &format!("{pre}.residual.6"),
        )?;
        let skip = if self.w.contains_key(&format!("{pre}.shortcut.weight")) {
            self.conv(e, x, &format!("{pre}.shortcut"))?
        } else {
            x.clone()
        };
        ops::add(e, &skip, &h)
    }

    /// Single-head self-attention over the pixels, with a residual.
    fn attention(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let [c, h, w] = x.shape.dims3("Wan VAE attention")?;
        let p = h * w;
        let hn = self.norm(e, x, &format!("{pre}.norm.gamma"), false)?;
        let qkv = self.conv(e, &hn, &format!("{pre}.to_qkv"))?;
        let (q, k, v) = (qkv.slice0(0, c)?, qkv.slice0(c, c)?, qkv.slice0(2 * c, c)?);
        let o = Tensor::alloc(&e.dev, DType::F32, [c, h, w])?;
        let chunk = ATTN_CHUNK.min(p);
        let s = Tensor::alloc(&e.dev, DType::F32, [chunk * p])?;
        let scale = 1.0 / (c as f32).sqrt();
        let mut q0 = 0;
        while q0 < p {
            let n = chunk.min(p - q0);
            // S (row-major n x P) as column-major P x n: K^T (P x C) . Q[:, q0..q0+n] (C x n)
            gemm_f32_strided(
                e,
                false,
                true,
                p,
                n,
                c,
                (&k, p, 0, 0),
                (&q, p, 0, q0),
                (&s, p, 0, 0),
                1,
                self.tf32,
            )?;
            ops::softmax_rows(e, &s, n, p, scale)?;
            // O[:, q0..q0+n] as column-major n x C: S (n x P) . V^T (P x C)
            gemm_f32_strided(
                e,
                true,
                false,
                n,
                c,
                p,
                (&s, p, 0, 0),
                (&v, p, 0, 0),
                (&o, p, 0, q0),
                1,
                self.tf32,
            )?;
            q0 += n;
        }
        ops::add(e, x, &self.conv(e, &o, &format!("{pre}.proj"))?)
    }

    /// One decoder layer on x.
    fn up(&self, e: &Engine, x: Tensor, up: &Up) -> Result<Tensor> {
        Ok(match up {
            Up::Residual(pre) => self.residual(e, &x, pre)?,
            Up::Attention(pre) => self.attention(e, &x, pre)?,
            Up::Upsample(pre) => self.conv(e, &ops::upsample2(e, &x)?, &format!("{pre}.resample.1"))?,
            Up::Downsample(_) | Up::DownBlock(..) => unreachable!("a decoder has no downsamples"),
            Up::Block(layers, dup) => {
                let mut h = x.clone();
                for l in layers {
                    h = self.up(e, h, l)?;
                }
                if let Some((ft, rep)) = *dup {
                    let [_, xh, xw] = x.shape.dims3("Wan VAE shortcut")?;
                    let [oc, _, _] = h.shape.dims3("Wan VAE block")?;
                    let (xp, hp, oci, hi, wi, fti, repi) =
                        (x.ptr(), h.ptr(), oc as i32, xh as i32, xw as i32, ft as i32, rep as i32);
                    launch(
                        &e.dev,
                        &e.dev.function(&WAN, "wan_dupup_add")?,
                        (blocks_for(h.numel()), 1, 1),
                        256,
                        0,
                        &mut [arg(&xp), arg(&hp), arg(&oci), arg(&hi), arg(&wi), arg(&fti), arg(&repi)],
                    )?;
                }
                h
            }
        })
    }

    /// Decodes a latent as the model takes it ([16, H/8, W/8] or [64, H/16, W/16] F32) to [3, H, W] F32 in about
    /// -1..1 (of Qwen-Image 2.1's RGBA: RGB).
    pub fn decode_f32(&self, e: &Engine, lat: &Tensor) -> Result<Tensor> {
        let x = self.decode_all(e, lat)?;
        let [c, _, _] = x.shape.dims3("picture")?;
        if c == 3 { Ok(x) } else { x.slice0(0, 3) }
    }

    /// `decode_f32` with every channel the head makes (Qwen-Image 2.1's: RGBA).
    pub fn decode_all(&self, e: &Engine, lat: &Tensor) -> Result<Tensor> {
        let [c, _, _] = lat.shape.dims3("latent")?;
        let zc = self.z;
        ensure!(
            c == zc && lat.dt == DType::F32,
            "Wan VAE: latent is {:?} {:?}, expected F32 [{zc}, h, w]",
            lat.dt,
            lat.shape
        );
        let z = ops::scale_shift_ch(
            e,
            lat,
            &Tensor::from_f32(&e.dev, [zc], &self.std)?,
            &Tensor::from_f32(&e.dev, [zc], &self.mean)?,
        )?;
        let mut x = self.decode_head(e, &z)?;
        for up in &self.ups {
            x = self.up(e, x, up)?;
        }
        let x = self.norm(e, &x, "decoder.head.0.gamma", true)?;
        self.conv(e, &x, "decoder.head.2")
    }

    /// A decode's layers at the latent's resolution, from the VAE's latent (z) to the middle's output.
    fn decode_head(&self, e: &Engine, z: &Tensor) -> Result<Tensor> {
        let z = self.conv(e, z, "conv2")?;
        let mut x = self.conv(e, &z, "decoder.conv1")?;
        x = self.residual(e, &x, "decoder.middle.0")?;
        x = self.attention(e, &x, "decoder.middle.1")?;
        self.residual(e, &x, "decoder.middle.2")
    }

    /// Encodes a picture ([3, H, W] F32 in -1..1, H and W multiples of 8; Qwen-Image 2.1's: [4, H, W], RGBA, multiples
    /// of 16) to its latent as the VAE makes it ([16, H/8, W/8] or [64, H/16, W/16]: the mean, not yet taken to the
    /// model's).
    pub fn encode_f32(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        ensure!(!self.downs.is_empty(), "Wan VAE: this file has no encoder");
        let [c, h, w] = x.shape.dims3("picture")?;
        let cin = self.t("encoder.conv1.weight")?.shape.0[1];
        let f = self.downscale();
        ensure!(
            c == cin && h % f == 0 && w % f == 0 && x.dt == DType::F32,
            "Wan VAE: a picture of {:?} {:?}, expected F32 [{cin}, H, W], sides multiples of {f}",
            x.dt,
            x.shape
        );
        let mut x = self.conv(e, x, "encoder.conv1")?;
        for down in &self.downs {
            x = self.down(e, x, down)?;
        }
        self.encode_tail(e, x)
    }

    /// An encode's layers at the latent's resolution: the last down layer's output to the latent as the VAE makes it.
    fn encode_tail(&self, e: &Engine, mut x: Tensor) -> Result<Tensor> {
        x = self.residual(e, &x, "encoder.middle.0")?;
        x = self.attention(e, &x, "encoder.middle.1")?;
        x = self.residual(e, &x, "encoder.middle.2")?;
        let x = self.norm(e, &x, "encoder.head.0.gamma", true)?;
        let x = self.conv(e, &x, "encoder.head.2")?;
        // conv1 gives the mean and the log-variance, z channels each: the mean
        let x = self.conv(e, &x, "conv1")?;
        x.slice0(0, self.z)
    }

    /// One encoder layer on x.
    fn down(&self, e: &Engine, x: Tensor, down: &Up) -> Result<Tensor> {
        Ok(match down {
            Up::Residual(pre) => self.residual(e, &x, pre)?,
            Up::Attention(pre) => self.attention(e, &x, pre)?,
            Up::Downsample(pre) => ops::conv2d_s2(
                e,
                &x,
                self.t(&format!("{pre}.resample.1.weight"))?,
                Some(self.t(&format!("{pre}.resample.1.bias"))?),
                self.tf32,
            )?,
            Up::DownBlock(layers, (ft, fs, g)) => {
                let mut h = x.clone();
                for l in layers {
                    h = self.down(e, h, l)?;
                }
                let [_, xh, xw] = x.shape.dims3("Wan VAE shortcut")?;
                let [oc, _, _] = h.shape.dims3("Wan VAE block")?;
                let (xp, hp, oci, hi, wi, fti, fsi, gi) = (
                    x.ptr(),
                    h.ptr(),
                    oc as i32,
                    xh as i32,
                    xw as i32,
                    *ft as i32,
                    *fs as i32,
                    *g as i32,
                );
                launch(
                    &e.dev,
                    &e.dev.function(&WAN, "wan_avgdown_add")?,
                    (blocks_for(h.numel()), 1, 1),
                    256,
                    0,
                    &mut [
                        arg(&xp),
                        arg(&hp),
                        arg(&oci),
                        arg(&hi),
                        arg(&wi),
                        arg(&fti),
                        arg(&fsi),
                        arg(&gi),
                    ],
                )?;
                h
            }
            Up::Upsample(_) | Up::Block(..) => unreachable!("an encoder has no upsamples"),
        })
    }

    /// The GPU memory a whole encode of `h` x `w` pixels takes, in bytes (`tiles::pass_bytes`): for each channel of
    /// the encoder's first layer (96 for both), 16 bytes a pixel (Wan 2.1's) or 22 (Qwen-Image 2.1's, whose blocks
    /// also add their input through a shortcut).
    pub fn encode_bytes(&self, h: usize, w: usize) -> u64 {
        let width = self.t("encoder.conv1.weight").map(|t| t.shape.0[0]).unwrap_or(96);
        tiles::pass_bytes(h, w, width, if self.z == Z22 { 22 } else { 16 })
    }

    /// Encodes a picture given as interleaved F32 RGB in -1..1 (`w` x `h`, sides multiples of `downscale`) to its
    /// latent as the model takes it ([16, h/8, w/8] or [64, h/16, w/16]); Qwen-Image 2.1's VAE, which takes RGBA,
    /// gets it opaque.
    pub fn encode_rgb(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Result<Tensor> {
        let hw = w * h;
        ensure!(px.len() == hw * 3, "Wan VAE: {} values for {w} x {h}", px.len());
        let cin = self.t("encoder.conv1.weight")?.shape.0[1];
        let mut v = vec![1f32; cin * hw];
        for (p, c) in px.chunks_exact(3).enumerate() {
            for (ch, &x) in c.iter().enumerate() {
                v[ch * hw + p] = x;
            }
        }
        let z = self.encode_f32(e, &Tensor::from_f32(&e.dev, [cin, h, w], &v)?)?;
        self.to_model_own(e, &z)
    }

    /// `encode_rgb` in tiles as large as `tile` pixels' are at the first layer (a multiple of twice `downscale`), tiled
    /// as the host's memory allows (`vae_tiles::Tiling`: exact, `encode_staged`; or blended, overlapping by an eighth
    /// of a tile, as this VAE's kind is: `tiles_2d`). `progress` is told each tile done and how many there are.
    pub fn encode_tiled_rgb(
        &self,
        e: &Engine,
        px: &[f32],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let k = self.downscale();
        ensure!(
            tile.is_multiple_of(2 * k) && w.is_multiple_of(k) && h.is_multiple_of(k),
            "a tiled encode with this VAE takes tiles a multiple of {} pixels and sides multiples of {k}",
            2 * k
        );
        let hw = w * h;
        ensure!(px.len() == hw * 3, "Wan VAE: {} values for {w} x {h}", px.len());
        if self.encode_tiling(h, w, tile)? == Tiling::Blended {
            let mut run = |t: tiles::Tile| self.encode_rgb(e, &tiles::crop_rgb(px, w, t), t.w, t.h);
            let (down, overlap) = (tiles::Scale::Down(k), tile / 8 / k * k);
            return if self.tiles_2d() {
                tiles::encode_2d_gpu(e, h, w, tile, overlap, down, self.z, &mut run, progress)
            } else {
                tiles::pass_gpu(e, h, w, (tile, tile), overlap, down, self.z, &mut run, progress)
            };
        }
        let cin = self.t("encoder.conv1.weight")?.shape.0[1];
        let mut v = vec![1f32; cin * hw];
        for (p, c) in px.chunks_exact(3).enumerate() {
            for (ch, &x) in c.iter().enumerate() {
                v[ch * hw + p] = x;
            }
        }
        let z = self.encode_staged(e, &Tensor::from_f32(&e.dev, [cin, h, w], &v)?, tile, progress)?;
        self.to_model_own(e, &z)
    }

    /// Makes tiled passes tile the layers at the latent's resolution too, as they do when those do not fit whole
    /// (their attention then seeing a tile): for testing that path.
    #[doc(hidden)]
    pub fn tile_latent_layers(&self, on: bool) {
        self.tile_latent_layers.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// `f`'s result, or (testing the tiled path) as if it ran out of memory.
    fn whole_or_full<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.tile_latent_layers.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(Error::OutOfMemory(
                "the layers at the latent's resolution, tiled for a test".into(),
            ));
        }
        f()
    }

    /// `encode_f32` in tiles that give what a whole encode does (`vae_tiles`; its norms are each pixel's own, so a
    /// stage is one sweep): the layers above the latent's resolution a resolution at a time (the first convolution
    /// with the first), in tiles as large as `tile` pixels' are at the first layer, each with a halo as wide as its
    /// stage reaches; then the layers at the latent's resolution whole (in tiles too when the card cannot hold them
    /// whole, the middle's attention then seeing a tile).
    fn encode_staged(
        &self,
        e: &Engine,
        x: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let c0 = self.t("encoder.conv1.weight")?.shape.0[0];
        let budget = vae_tiles::TILE_WORK * c0 * tile * tile;
        let side = |work: f64| ((budget as f64 / work.max(1.0)).sqrt() as usize).max(1);
        let stages = self.encode_stages(tile)?;
        let [_, h, w] = x.shape.dims3("picture")?;
        let (mut sh, mut sw, mut total) = (h, w, 0);
        for (_, _, c) in &stages {
            total += c.runs(sh, sw);
            (sh, sw) = (sh / c.down, sw / c.down);
        }
        let mut done = 0;
        let mut a = Act::Gpu(x.clone());
        for (first, g, c) in &stages {
            let mut tick = || {
                done += 1;
                progress(done, total);
            };
            a = vae_tiles::stage(e, &self.shared, &a, *c, 0.0, &mut tick, &mut |t, _| {
                let mut x = if *first {
                    self.conv(e, t, "encoder.conv1")?
                } else {
                    t.clone()
                };
                for l in g.iter() {
                    x = self.down(e, x, l)?;
                }
                Ok(Some(x))
            })?;
        }
        let body = a.tensor(e)?;
        match self.whole_or_full(|| self.encode_tail(e, body.clone())) {
            Err(Error::OutOfMemory(_)) => {
                // the tail's reach: its convolutions' (five cells); its attention sees the tile
                let [bc, _, _] = body.shape.dims3("encoder body")?;
                let c = Cut {
                    tile: side(bc as f64),
                    halo: 8,
                    align: 1,
                    norms: 0,
                    up: 1,
                    down: 1,
                    out_c: self.z,
                    input_norm: false,
                };
                vae_tiles::stage(e, &self.shared, &Act::Gpu(body), c, 0.0, &mut || {}, &mut |t, _| {
                    self.encode_tail(e, t.clone()).map(Some)
                })?
                .tensor(e)
            }
            r => r,
        }
    }

    /// How a tiled encode of an `h` x `w` picture in tiles of `tile` pixels is tiled (`vae_tiles::Shared::choose`).
    pub fn encode_tiling(&self, h: usize, w: usize, tile: usize) -> Result<Tiling> {
        let cin = self.t("encoder.conv1.weight")?.shape.0[1];
        let cuts: Vec<_> = self.encode_stages(tile)?.into_iter().map(|(_, _, c)| c).collect();
        Ok(self.shared.choose(cin, h, w, &cuts))
    }

    /// The tiling the last tiled pass took.
    pub fn tiling(&self) -> Option<Tiling> {
        self.shared.tiling()
    }

    /// Makes every tiled pass take `t` (None: as the host's memory allows): for testing each tiling.
    #[doc(hidden)]
    pub fn force_tiling(&self, t: Option<Tiling>) {
        self.shared.force(t)
    }

    /// A tiled encode's stages above the latent's resolution (`encode_staged`), in tiles of `tile` pixels: whether
    /// it is the first (which runs the first convolution), its layers, and its cut.
    #[allow(clippy::type_complexity)]
    fn encode_stages(&self, tile: usize) -> Result<Vec<(bool, Vec<&Up>, Cut)>> {
        ensure!(!self.downs.is_empty(), "Wan VAE: this file has no encoder");
        let c0 = self.t("encoder.conv1.weight")?.shape.0[0];
        let budget = vae_tiles::TILE_WORK * c0 * tile * tile;
        let side = |work: f64| ((budget as f64 / work.max(1.0)).sqrt() as usize).max(1);
        // the stages: the layers down to and including each downsample (a 2.2 layout block each), the first convolution
        // with the first; each with its reach and its down factor
        let mut groups: Vec<Vec<&Up>> = vec![vec![]];
        for d in &self.downs {
            groups.last_mut().unwrap().push(d);
            if matches!(d, Up::Downsample(_) | Up::DownBlock(..)) {
                groups.push(vec![]);
            }
        }
        groups.retain(|g| !g.is_empty());
        let mut stages = Vec::new();
        let mut cin = self.t("encoder.conv1.weight")?.shape.0[1];
        for (i, g) in groups.iter().enumerate() {
            // (reach in the stage's input pixels; d: input pixels a cell of the current layer spans; work: elements a
            // layer holds per input pixel, at most)
            let (mut reach, mut d, mut c, mut work) = (0.0f64, 1usize, cin, 0f64);
            if i == 0 {
                reach += 1.0;
                c = c0;
                work = c0 as f64;
            }
            self.down_reach(g, &mut reach, &mut d, &mut c, &mut work)?;
            let cut = Cut {
                tile: side(work).max(d),
                halo: reach.ceil() as usize,
                align: d,
                norms: 0,
                up: 1,
                down: d,
                out_c: c,
                input_norm: false,
            };
            stages.push((i == 0, g.clone(), cut));
            cin = c;
        }
        Ok(stages)
    }

    /// The reach of encoder layers `g` in their input's pixels, added to `reach` (`d`: the input pixels a cell of the
    /// current layer spans, doubled by each downsample; `c`: the current channels; `work`: the most elements a layer
    /// holds per input pixel).
    fn down_reach(&self, g: &[&Up], reach: &mut f64, d: &mut usize, c: &mut usize, work: &mut f64) -> Result<()> {
        for l in g {
            match l {
                Up::Residual(pre) => {
                    *reach += 2.0 * *d as f64;
                    *c = self.t(&format!("{pre}.residual.6.weight"))?.shape.0[0];
                }
                Up::Downsample(pre) => {
                    // (padded on the right and bottom: it reads two pixels of its input past its own)
                    *reach += 2.0 * *d as f64;
                    *d *= 2;
                    *c = self.t(&format!("{pre}.resample.1.weight"))?.shape.0[0];
                }
                Up::DownBlock(inner, _) => {
                    let inner: Vec<&Up> = inner.iter().collect();
                    self.down_reach(&inner, reach, d, c, work)?;
                }
                Up::Attention(_) | Up::Upsample(_) | Up::Block(..) => {
                    return Err(Error::Internal(
                        "Wan VAE: a tiled encode with attention above the latent's resolution".into(),
                    ));
                }
            }
            *work = work.max(*c as f64 / (*d * *d) as f64);
        }
        Ok(())
    }

    /// A latent as this VAE makes it, taken to the model's: (z - mean) / deviation, a channel at a time (its own
    /// statistics: Wan 2.1's or Qwen-Image 2.1's).
    pub fn to_model_own(&self, e: &Engine, z: &Tensor) -> Result<Tensor> {
        let inv: Vec<f32> = self.std.iter().map(|s| 1.0 / s).collect();
        let shift: Vec<f32> = self.mean.iter().zip(&self.std).map(|(m, s)| -m / s).collect();
        ops::scale_shift_ch(
            e,
            z,
            &Tensor::from_f32(&e.dev, [self.z], &inv)?,
            &Tensor::from_f32(&e.dev, [self.z], &shift)?,
        )
    }

    /// A latent as the VAE makes it, taken to the model's: (z - mean) / deviation, a channel at a time.
    pub fn to_model(e: &Engine, z: &Tensor) -> Result<Tensor> {
        let inv: Vec<f32> = STD.iter().map(|s| 1.0 / s).collect();
        let shift: Vec<f32> = MEAN.iter().zip(&STD).map(|(m, s)| -m / s).collect();
        ops::scale_shift_ch(
            e,
            z,
            &Tensor::from_f32(&e.dev, [Z], &inv)?,
            &Tensor::from_f32(&e.dev, [Z], &shift)?,
        )
    }

    /// The GPU memory a whole decode to `h` x `w` pixels takes, in bytes (`tiles::pass_bytes`): for each channel of
    /// the head (96 for Wan 2.1's, 144 for Qwen-Image 2.1's), 16 bytes a pixel (Wan 2.1's) or 24 (Qwen-Image 2.1's,
    /// whose blocks also add their input through a shortcut).
    pub fn decode_bytes(&self, h: usize, w: usize) -> u64 {
        let width = self.t("decoder.head.2.weight").map(|t| t.shape.0[1]).unwrap_or(144);
        tiles::pass_bytes(h, w, width, if self.z == Z22 { 24 } else { 16 })
    }

    /// Decodes to 8-bit RGB (H x W x 3) and the picture's size.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<(Vec<u8>, u32, u32)> {
        let x = self.decode_f32(e, lat)?;
        let [_, h, w] = x.shape.dims3("picture")?;
        Ok((ops::to_rgb8(e, &x)?, w as u32, h as u32))
    }

    /// `decode` with the alpha a four-channel head makes (Qwen-Image 2.1's), as a plane of bytes, when it is not opaque
    /// everywhere; the colours are the same bytes either way.
    pub fn decode_rgba(&self, e: &Engine, lat: &Tensor) -> Result<crate::png::Rgba> {
        Self::rgba(e, &self.decode_all(e, lat)?)
    }

    /// The channels the head makes (3, RGB; Qwen-Image 2.1's 4, RGBA).
    fn head_channels(&self) -> Result<usize> {
        Ok(self.t("decoder.head.2.weight")?.shape.0[0])
    }

    /// `decode_all` in tiles as large as `tile` latent cells' are at the head, tiled as the host's memory allows
    /// (`vae_tiles::Tiling`: exact, `decode_staged`; or blended, overlapping by a quarter of a tile, as this VAE's
    /// kind is: `tiles_2d`). `progress` is told each tile done and how many there are.
    pub fn decode_tiled_all(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let [c, h, w] = lat.shape.dims3("latent")?;
        let (tiling, fused) = self.decode_plan(h, w, tile)?;
        if tiling != Tiling::Blended {
            return self.decode_staged(e, lat, tile, fused, progress);
        }
        let host = lat.to_f32()?;
        let (k, oc) = (self.downscale(), self.head_channels()?);
        let mut run = |t: tiles::Tile| {
            self.decode_all(
                e,
                &Tensor::from_f32(&e.dev, [c, t.h, t.w], &tiles::crop(&host, c, h, w, t))?,
            )
        };
        let (up, overlap) = (tiles::Scale::Up(k), tile / 4);
        if self.tiles_2d() {
            tiles::decode_2d_gpu(e, h, w, tile, overlap, up, oc, &mut run, progress)
        } else {
            tiles::pass_gpu(e, h, w, (tile, tile), overlap, up, oc, &mut run, progress)
        }
    }

    /// Whether this VAE's blended tiles are a 2D VAE's: Qwen-Image 2.1's, whose latents have no time axis there
    /// (three passes of differently shaped tiles, `tiles::decode_2d`); Wan 2.1's are a video VAE's (one pass of
    /// square tiles).
    pub fn tiles_2d(&self) -> bool {
        self.z == Z22
    }

    /// How a tiled decode of an `h` x `w` latent in tiles of `tile` cells is tiled (`vae_tiles::Shared::choose`).
    pub fn decode_tiling(&self, h: usize, w: usize, tile: usize) -> Result<Tiling> {
        Ok(self.decode_plan(h, w, tile)?.0)
    }

    /// A tiled decode's tiling, and how many of its last stages run fused into the last
    /// (`vae_tiles::Shared::choose_plan`): none, then one more at a time. The last stages hold the largest
    /// activations (Qwen-Image 2.1's at 4096 x 4096 pixels: 576 channels at 2048 x 2048 into its last upsample, 288 at
    /// 4096 x 4096 out of it, 29 GB in F32 and 14.5 in BF16), and fused, those are only ever a tile's (its last two
    /// fused: 7.3 GB in BF16, near-exact rather than blended on a 16 GB machine).
    fn decode_plan(&self, h: usize, w: usize, tile: usize) -> Result<(Tiling, usize)> {
        let head_c = self.t("decoder.conv1.weight")?.shape.0[0];
        let n = self.decode_stages(tile, 0)?.len();
        let plans = (0..n)
            .map(|f| Ok(self.decode_stages(tile, f)?.into_iter().map(|(_, _, c)| c).collect()))
            .collect::<Result<Vec<Vec<Cut>>>>()?;
        Ok(self.shared.choose_plan(head_c, h, w, &plans))
    }

    /// Makes every tiled decode fuse its last `fused` stages into the last (None: as the host's memory needs): for
    /// testing each plan.
    #[doc(hidden)]
    pub fn force_fused(&self, fused: Option<usize>) {
        self.shared.force_plan(fused)
    }

    /// The elements of one activation at the head of a tiled decode's tile of `tile` latent cells, which bounds
    /// every stage's tiles.
    fn decode_budget(&self, tile: usize) -> Result<usize> {
        let c_top = self.t("decoder.head.2.weight")?.shape.0[1];
        Ok(vae_tiles::TILE_WORK * c_top * (tile * self.downscale()).pow(2))
    }

    /// A tiled decode's stages above the latent's resolution (`decode_staged`), in tiles of `tile` latent cells, its
    /// last `fused` stages run as one with the last: whether it is the last (which runs the head), its layers, and its
    /// cut.
    #[allow(clippy::type_complexity)]
    fn decode_stages(&self, tile: usize, fused: usize) -> Result<Vec<(bool, Vec<&Up>, Cut)>> {
        let budget = self.decode_budget(tile)?;
        let side = |work: f64| ((budget as f64 / work.max(1.0)).sqrt() as usize).max(1);
        let head_c = self.t("decoder.conv1.weight")?.shape.0[0];
        // the stages: the layers up to and including each upsample (a 2.2 layout block each), the head with the last
        let mut groups: Vec<Vec<&Up>> = vec![vec![]];
        for u in &self.ups {
            groups.last_mut().unwrap().push(u);
            let ups = match u {
                Up::Upsample(_) => true,
                Up::Block(_, dup) => dup.is_some(),
                _ => false,
            };
            if ups {
                groups.push(vec![]);
            }
        }
        for _ in 0..fused.min(groups.len() - 1) {
            let tail = groups.pop().unwrap();
            groups.last_mut().unwrap().extend(tail);
        }
        let last = groups.len() - 1;
        let mut stages = Vec::new();
        let mut cin = head_c;
        for (i, g) in groups.into_iter().enumerate() {
            // (reach in the stage's input cells; s: the current layer's cells per input cell; work: elements a layer
            // holds per input cell, at most)
            let (mut reach, mut s, mut c, mut work) = (0.0f64, 1usize, cin, cin as f64);
            self.up_reach(&g, &mut reach, &mut s, &mut c, &mut work)?;
            if i == last {
                reach += 1.0 / s as f64;
                c = self.head_channels()?;
            }
            let cut = Cut {
                tile: side(work),
                halo: reach.ceil() as usize,
                align: 1,
                norms: 0,
                up: s,
                down: 1,
                out_c: c,
                input_norm: false,
            };
            stages.push((i == last, g, cut));
            cin = c;
        }
        Ok(stages)
    }

    /// `decode_all` in tiles that give what a whole decode does (`vae_tiles`; its norms are each pixel's own, so a
    /// stage is one sweep; its activations kept in BF16 when the pass chose `Tiling::NearExact`): the layers at the latent's resolution whole (in tiles too when the card cannot hold them
    /// whole, the middle's attention then seeing a tile), then the layers above a resolution at a time (the head with
    /// the last), in tiles as large as `tile` latent cells' are at the head, each with a halo as wide as its stage
    /// reaches. `progress` is told each tile done and how many there are.
    fn decode_staged(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        fused: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let [c, _, _] = lat.shape.dims3("latent")?;
        let zc = self.z;
        ensure!(
            c == zc && lat.dt == DType::F32,
            "Wan VAE: latent is {:?} {:?}, expected F32 [{zc}, h, w]",
            lat.dt,
            lat.shape
        );
        let budget = self.decode_budget(tile)?;
        let side = |work: f64| ((budget as f64 / work.max(1.0)).sqrt() as usize).max(1);
        let z = ops::scale_shift_ch(
            e,
            lat,
            &Tensor::from_f32(&e.dev, [zc], &self.std)?,
            &Tensor::from_f32(&e.dev, [zc], &self.mean)?,
        )?;
        let head_c = self.t("decoder.conv1.weight")?.shape.0[0];
        let mut x = match self.whole_or_full(|| self.decode_head(e, &z)) {
            Ok(x) => Act::Gpu(x),
            Err(Error::OutOfMemory(_)) => {
                // the head's reach: its convolutions' (five cells); its attention sees the tile
                let c = Cut {
                    tile: side(head_c as f64),
                    halo: 8,
                    align: 1,
                    norms: 0,
                    up: 1,
                    down: 1,
                    out_c: head_c,
                    input_norm: false,
                };
                vae_tiles::stage(e, &self.shared, &Act::Gpu(z), c, 0.0, &mut || {}, &mut |t, _| {
                    self.decode_head(e, t).map(Some)
                })?
            }
            Err(err) => return Err(err),
        };
        let stages = self.decode_stages(tile, fused)?;
        let [_, mut sh, mut sw] = lat.shape.dims3("latent")?;
        let mut total = 0;
        for (_, _, c) in &stages {
            total += c.runs(sh, sw);
            (sh, sw) = (sh * c.up, sw * c.up);
        }
        let mut done = 0;
        for (head, g, c) in &stages {
            let mut tick = || {
                done += 1;
                progress(done, total);
            };
            x = vae_tiles::stage(e, &self.shared, &x, *c, 0.0, &mut tick, &mut |t, _| {
                let mut x = t.clone();
                for l in g.iter() {
                    x = self.up(e, x, l)?;
                }
                if *head {
                    let n = self.norm(e, &x, "decoder.head.0.gamma", true)?;
                    x = self.conv(e, &n, "decoder.head.2")?;
                }
                Ok(Some(x))
            })?;
        }
        x.tensor(e)
    }

    /// The reach of decoder layers `g` in their input's cells, added to `reach` (`s`: the current layer's cells per
    /// input cell, doubled by each upsample; `c`: the current channels; `work`: the most elements a layer holds per
    /// input cell).
    fn up_reach(&self, g: &[&Up], reach: &mut f64, s: &mut usize, c: &mut usize, work: &mut f64) -> Result<()> {
        for l in g {
            match l {
                Up::Residual(pre) => {
                    *reach += 2.0 / *s as f64;
                    *c = self.t(&format!("{pre}.residual.6.weight"))?.shape.0[0];
                }
                Up::Upsample(pre) => {
                    *s *= 2;
                    *reach += 1.0 / *s as f64;
                    *c = self.t(&format!("{pre}.resample.1.weight"))?.shape.0[0];
                }
                Up::Block(inner, _) => {
                    let inner: Vec<&Up> = inner.iter().collect();
                    self.up_reach(&inner, reach, s, c, work)?;
                }
                Up::Attention(_) | Up::Downsample(_) | Up::DownBlock(..) => {
                    return Err(Error::Internal(
                        "Wan VAE: a tiled decode with attention above the latent's resolution".into(),
                    ));
                }
            }
            *work = work.max((*c * *s * *s) as f64);
        }
        Ok(())
    }

    /// `decode_rgba` in tiles (`decode_tiled_all`).
    pub fn decode_tiled_rgba(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<crate::png::Rgba> {
        Self::rgba(e, &self.decode_tiled_all(e, lat, tile, progress)?)
    }

    /// A decoded picture ([3 or 4, H, W] F32 in -1..1) as 8-bit RGB, its alpha when it has one that is not opaque
    /// everywhere, and its size.
    fn rgba(e: &Engine, x: &Tensor) -> Result<crate::png::Rgba> {
        let [c, h, w] = x.shape.dims3("picture")?;
        let rgb = if c == 3 {
            ops::to_rgb8(e, x)?
        } else {
            ops::to_rgb8(e, &x.slice0(0, 3)?)?
        };
        let alpha = if c == 4 {
            Some(ops::to_u8(e, &x.slice0(3, 1)?)?)
        } else {
            None
        };
        Ok((rgb, alpha.filter(|a| a.iter().any(|&v| v != 255)), w as u32, h as u32))
    }
}
