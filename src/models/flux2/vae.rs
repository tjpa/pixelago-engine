//! The FLUX.2 VAE (diffusers AutoencoderKL layout, as in Comfy-Org's flux2-vae_small; their full flux2-vae file has no
//! post_quant_conv, which this decoder reads), and the FLUX.1 VAE (ae.safetensors, Z-Image's: the same design with 16
//! latent channels at /8, no packing and no batch norm: its latents as the model takes them are (z - 0.1159) x 0.3611,
//! FLUX.1's latent format, and it has no quant_conv or post_quant_conv).
//!
//! Decoder: the
//! 128-channel latent is de-normalized with the checkpoint's batch-norm statistics and unpacked to 32 channels at
//! twice the size, then post_quant_conv, conv_in, a middle block (resnet, single-head attention, resnet), four up
//! blocks of three resnets (the first three end in a 2x nearest upsample and a 3x3 convolution), GroupNorm + SiLU and
//! conv_out. Encoder (`encode`): the mirror: conv_in, four down blocks of two resnets (the first three end in a
//! stride-2 convolution), a middle block, GroupNorm + SiLU, conv_out to 64 channels and quant_conv; the mean half (32
//! channels) is packed 2x2 into 128 and normalized with the batch-norm statistics; the image is first cropped to the
//! centre to a multiple of the latent's cell and its pixels taken to -1..1. Runs in F32.
//!
//! SeedVR2's VAE (seedvr2_ema_vae) is the FLUX.1 design with 3D kernels, causal in time, and a 4x temporal
//! compression; a picture is one frame. A causal convolution over a single frame sees that frame three times (the
//! frame and its two-frame head, which repeats the first frame), so each 3x3x3 kernel acts as the 3x3 sum of its three
//! time slices, and the temporal down- and upsamplers keep one frame: each kernel is summed over time once, at load,
//! and the VAE runs in 2D. Its upsampler is a 1x1 expansion to 4 (or 8, with time) times the channels, a 2x2 pixel
//! shuffle (the first time phase's channels) and a 3x3 convolution, where FLUX.1's repeats each pixel; its latents as
//! the model takes them are z x 0.9152.
//!
//! Its weights are the weight store's, as every model's are. Loaded (`load`) they stay on the GPU; parked
//! (`load_as` with `Residency::Park`, as the executor loads it) a pass fetches the stages it runs and drops each
//! stage's weights after the stage, unless `make_resident` holds the decoder on the GPU (about 100 MB for the small
//! FLUX.2 VAE, 190 MB for FLUX.1's: `decoder_bytes`, what the memory plan counts). The encoder, used once a job for
//! reference images, always streams.

use std::collections::HashMap;
use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::models::tiles;
use crate::ops::{self, gemm_f32_strided};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Shape, Tensor};
use crate::weights::{Convert, Pass, Residence, Residency, Weight};

use crate::models::vae_tiles::{self, Norm, Tiling};

const GROUPS: usize = 32;
const EPS: f32 = 1e-6;
const BN_EPS: f32 = 1e-4;
const UP_BLOCKS: usize = 4;
const RESNETS: usize = 3;
/// Attention queries a chunk: bounds the score matrix (chunk x pixels F32).
const ATTN_CHUNK: usize = 2048;

/// A tensor's name in the diffusers layout this decoder reads, from the original (LDM/BFL) layout's: up blocks counted
/// from the other end, `block`/`attn_1`/`nin_shortcut` named as resnets, attentions and shortcuts, quant_conv and
/// post_quant_conv at the top. A diffusers name is kept.
fn diffusers_name(n: &str) -> String {
    let mut p: Vec<String> = n.split('.').map(str::to_string).collect();
    fn s(p: &[String], i: usize) -> &str {
        p.get(i).map(String::as_str).unwrap_or("")
    }
    match (s(&p, 0), s(&p, 1)) {
        ("encoder", "quant_conv") | ("decoder", "post_quant_conv") => return p[1..].join("."),
        ("encoder" | "decoder", "norm_out") => p[1] = "conv_norm_out".into(),
        ("decoder", "up") => {
            let i: usize = s(&p, 2).parse().unwrap_or(0);
            p[1] = "up_blocks".into();
            p[2] = (UP_BLOCKS - 1 - i).to_string();
            match s(&p, 3) {
                "block" => p[3] = "resnets".into(),
                "upsample" => p
                    .splice(3..4, ["upsamplers".to_string(), "0".to_string()])
                    .for_each(drop),
                _ => {}
            }
        }
        ("encoder", "down") => {
            p[1] = "down_blocks".into();
            match s(&p, 3) {
                "block" => p[3] = "resnets".into(),
                "downsample" => p
                    .splice(3..4, ["downsamplers".to_string(), "0".to_string()])
                    .for_each(drop),
                _ => {}
            }
        }
        ("encoder" | "decoder", "mid") => {
            p[1] = "mid_block".into();
            match s(&p, 2) {
                "block_1" => p.splice(2..3, ["resnets".to_string(), "0".to_string()]).for_each(drop),
                "block_2" => p.splice(2..3, ["resnets".to_string(), "1".to_string()]).for_each(drop),
                "attn_1" => {
                    p.splice(2..3, ["attentions".to_string(), "0".to_string()])
                        .for_each(drop);
                    let k = match s(&p, 4) {
                        "norm" => "group_norm",
                        "q" => "to_q",
                        "k" => "to_k",
                        "v" => "to_v",
                        "proj_out" => "to_out.0",
                        o => o,
                    }
                    .to_string();
                    p[4] = k;
                }
                _ => {}
            }
        }
        _ => {}
    }
    p.iter()
        .map(|x| {
            if x == "nin_shortcut" {
                "conv_shortcut".to_string()
            } else {
                x.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// FLUX.1's latent format: a latent as the model takes it is (z - SHIFT) x SCALE.
const FLUX1_SCALE: f32 = 0.3611;
const FLUX1_SHIFT: f32 = 0.1159;

/// SeedVR2's latent scale: a latent as the model takes it is z x SCALE.
const SEEDVR2_SCALE: f32 = 0.9152;

/// The tensor only SeedVR2's VAE has (its upsamplers' 1x1 expansion).
pub const SEEDVR2_KEY: &str = "decoder.up_blocks.2.upsamplers.0.upscale_conv.weight";

/// SeedVR2's 1x1 expansion's rows for the first time phase, as `ops::unpatch2` takes them: row c * 4 + i * 2 + j (the
/// output pixel (i, j) of each 2x2 patch) from the file's ((i * 2 + j) * phases + 0) * c + ch, `phases` 2 for the
/// temporal upsamplers (each input frame becomes two), 1 for the spatial one.
fn seedvr2_expand_rows(rows: usize, c: usize) -> Vec<usize> {
    let phases = rows / (4 * c);
    let mut v = Vec::with_capacity(4 * c);
    for ch in 0..c {
        for ij in 0..4 {
            v.push(ij * phases * c + ch);
        }
    }
    v
}

/// A SeedVR2 VAE tensor as this VAE runs it, with its shape: a 3D kernel [o, i, t, kh, kw] summed over time to [o, i,
/// kh, kw]; an upsampler's expansion (its weight [rows, c, 1, 1, 1] and bias [rows], `c` the channels it expands) to
/// its first phase's rows in `ops::unpatch2`'s order, the weight as [4c, c, 1, 1].
fn seedvr2_tensor(name: &str, shape: &[usize], v: Vec<f32>, c: usize) -> (Vec<usize>, Vec<f32>) {
    if name.contains(".upscale_conv.") {
        let rows = shape[0];
        let per = v.len() / rows;
        let out: Vec<f32> = seedvr2_expand_rows(rows, c)
            .into_iter()
            .flat_map(|r| v[r * per..(r + 1) * per].to_vec())
            .collect();
        let shape = if per == 1 { vec![4 * c] } else { vec![4 * c, c, 1, 1] };
        return (shape, out);
    }
    if shape.len() == 5 {
        let [o, i, t, kh, kw] = [shape[0], shape[1], shape[2], shape[3], shape[4]];
        let mut out = vec![0f32; o * i * kh * kw];
        for oi in 0..o * i {
            for tt in 0..t {
                for k in 0..kh * kw {
                    out[oi * kh * kw + k] += v[(oi * t + tt) * kh * kw + k];
                }
            }
        }
        return (vec![o, i, kh, kw], out);
    }
    (shape.to_vec(), v)
}

/// Whether a weight (by its diffusers name) is the decoder's: what a resident VAE holds on the GPU.
fn in_decoder(name: &str) -> bool {
    name.starts_with("decoder.") || name.starts_with("post_quant_conv.")
}

/// The GPU bytes of a VAE checkpoint's decoder weights (F32 there): what the VAE holds when resident, and what the
/// memory plan counts for it.
pub fn decoder_bytes(ck: &Checkpoint) -> u64 {
    ck.tensors
        .iter()
        .filter(|(n, _)| !n.starts_with("bn.") && in_decoder(&diffusers_name(n)))
        .map(|(n, t)| {
            let all = t.shape.iter().product::<usize>() as u64;
            // (SeedVR2's 3D kernels are held summed over time, its expansions' first phase)
            let kept = if t.shape.len() == 5 {
                all / t.shape[2] as u64
            } else {
                all
            };
            let kept = if n.contains(".upscale_conv.") && t.shape.len() == 5 {
                kept * (4 * t.shape[1]) as u64 / t.shape[0] as u64
            } else {
                kept
            };
            4 * kept
        })
        .sum()
}

/// The decoder's stages in the order it runs them, each the prefix of its weights' names (a stage the file lacks, as
/// FLUX.1's post_quant_conv or the last up block's upsampler, has none).
fn decoder_stages() -> Vec<String> {
    let mut s: Vec<String> = [
        "post_quant_conv",
        "decoder.conv_in",
        "decoder.mid_block.resnets.0",
        "decoder.mid_block.attentions.0",
        "decoder.mid_block.resnets.1",
    ]
    .map(String::from)
    .into();
    for b in 0..UP_BLOCKS {
        for r in 0..RESNETS {
            s.push(format!("decoder.up_blocks.{b}.resnets.{r}"));
        }
        s.push(format!("decoder.up_blocks.{b}.upsamplers.0"));
    }
    s.extend(["decoder.conv_norm_out", "decoder.conv_out"].map(String::from));
    s
}

/// The encoder's stages in the order it runs them (as `decoder_stages`).
fn encoder_stages() -> Vec<String> {
    let mut s = vec!["encoder.conv_in".to_string()];
    for b in 0..4 {
        for r in 0..2 {
            s.push(format!("encoder.down_blocks.{b}.resnets.{r}"));
        }
        s.push(format!("encoder.down_blocks.{b}.downsamplers.0"));
    }
    s.extend(
        [
            "encoder.mid_block.resnets.0",
            "encoder.mid_block.attentions.0",
            "encoder.mid_block.resnets.1",
            "encoder.conv_norm_out",
            "encoder.conv_out",
            "quant_conv",
        ]
        .map(String::from),
    );
    s
}

/// Whether a weight's name is in a stage (its prefix ends at a dot: resnets.1 is not resnets.10).
fn in_stage(stage: &str, name: &str) -> bool {
    name.strip_prefix(stage).is_some_and(|r| r.starts_with('.'))
}

/// The stages (of `stages`) a weight's name is in: exactly one for every weight a pass reads.
#[cfg(test)]
fn stages_of<'a>(stages: &'a [String], name: &str) -> Vec<&'a str> {
    stages
        .iter()
        .filter(|p| in_stage(p, name))
        .map(String::as_str)
        .collect()
}

/// A pass over some of the VAE's stages: when its weights stream, they were fetched in stage order as it began, and
/// `done` drops a stage's after the stage (so a pass never needs more of the store's budget than it can free).
struct Run<'a> {
    e: &'a Engine,
    vae: &'a Vae,
    pass: Option<Pass<'a>>,
}

impl Run<'_> {
    fn done(&self, stage: &str) -> Result<()> {
        if self.pass.is_some() {
            for w in self.vae.stage(stage) {
                self.e.weights.drop_gpu(&w)?;
            }
        }
        Ok(())
    }
}

pub struct Vae {
    /// loaded, or parked and then streamed or (the decoder) resident
    res: Residence,
    /// the weights, by their diffusers names
    w: HashMap<String, Weight>,
    /// FLUX.2: sqrt(running_var + eps) and running_mean, per packed latent channel (FLUX.1: none)
    bn: Option<(Tensor, Tensor)>,
    /// the latent's channels at the VAE (32 for FLUX.2 before packing, 16 for FLUX.1 and SeedVR2)
    z: usize,
    tf32: bool,
    /// SeedVR2's VAE: its kernels summed over time (weights of its own, parked), its pixel-shuffle upsamplers
    seedvr2: bool,
    /// the weights it computed at load (SeedVR2's), held while it is
    _owned: crate::models::lora::Owned,
    /// the norms' statistics shared across a tiled pass's tiles
    shared: crate::models::vae_tiles::Shared,
    /// a tiled pass tiles the layers at the latent's resolution too, as when they do not fit whole (for tests)
    tile_latent_layers: std::sync::atomic::AtomicBool,
}

/// An encode of a picture of `T`s (8-bit RGB, or F32 as the VAE takes it), `w` x `h`: a blended tiled encode's for
/// each tile.
type Encoder<'a, T> = dyn Fn(&Engine, &[T], usize, usize) -> Result<Tensor> + 'a;

impl Vae {
    /// Loads a FLUX.2 or FLUX.1 VAE checkpoint, its weights on the GPU. `tf32` runs its convolutions on tensor cores
    /// in TF32.
    pub fn load(e: &Engine, path: impl AsRef<Path>, tf32: bool) -> Result<Vae> {
        Vae::load_as(e, path, tf32, Residency::Load)
    }

    /// `load`, or with `Residency::Park` the weights parked: then each pass streams the weights it reads unless
    /// `make_resident` put the decoder's on the GPU.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, tf32: bool, res: Residency) -> Result<Vae> {
        let ck = Checkpoint::open(path)?;
        if ck.tensors.contains_key(SEEDVR2_KEY) {
            return Vae::load_seedvr2(e, &ck, tf32);
        }
        let mut w = HashMap::new();
        for (name, info) in &ck.tensors {
            if name.starts_with("bn.") {
                continue;
            }
            let convert = match info.dtype {
                FileDType::F32 => Convert::None,
                FileDType::BF16 => Convert::Bf16ToF32,
                FileDType::F16 => Convert::F16ToF32,
                ref d => {
                    return Err(crate::Error::Checkpoint(format!(
                        "VAE: {name} is {d:?}, not a float tensor"
                    )));
                }
            };
            let mut wt = e.weights.add(res, &ck, name, convert)?;
            // (a checkpoint in the original layout, as full_encoder_small_decoder is: the same weights under its names,
            // the attention's projections as 1x1 convolutions)
            let name = diffusers_name(name);
            if name.contains(".attentions.0.to_") && wt.shape.rank() == 4 {
                wt.shape = Shape(wt.shape.0[..2].to_vec());
            }
            w.insert(name, wt);
        }
        let z = ck.get("decoder.conv_in.weight")?.shape[1];
        let bn = if ck.tensors.contains_key("bn.running_mean") {
            let mean = ck.read_f32("bn.running_mean")?;
            let var = ck.read_f32("bn.running_var")?;
            ensure!(
                mean.len() == 128 && var.len() == 128,
                "VAE: batch-norm statistics for {} channels, expected 128",
                mean.len()
            );
            let scale: Vec<f32> = var.iter().map(|v| (v + BN_EPS).sqrt()).collect();
            Some((
                Tensor::from_f32(&e.dev, [128], &scale)?,
                Tensor::from_f32(&e.dev, [128], &mean)?,
            ))
        } else {
            ensure!(
                z == 16,
                "VAE: {z} latent channels without batch-norm statistics (FLUX.1's has 16)"
            );
            None
        };
        Ok(Vae {
            res: Residence::new(res),
            w,
            bn,
            z,
            tf32,
            seedvr2: false,
            _owned: vec![],
            shared: vae_tiles::Shared::new(GROUPS),
            tile_latent_layers: Default::default(),
        })
    }

    /// SeedVR2's VAE: each tensor read and made 2D (`seedvr2_tensor`), in F32, and parked (whatever the residency
    /// asked: a pass streams it unless `make_resident` holds its decoder).
    fn load_seedvr2(e: &Engine, ck: &Checkpoint, tf32: bool) -> Result<Vae> {
        let mut w = HashMap::new();
        let mut owned = vec![];
        let mut names: Vec<&String> = ck.tensors.keys().collect();
        names.sort();
        for name in names {
            let info = &ck.tensors[name];
            ensure!(
                matches!(info.dtype, FileDType::F32 | FileDType::BF16 | FileDType::F16),
                "VAE: {name} is {:?}, not a float tensor",
                info.dtype
            );
            // (an upsampler's expansion: the channels it expands, from its weight)
            let c = if name.contains(".upscale_conv.") {
                ck.get(&name.replace(".bias", ".weight"))?.shape[1]
            } else {
                0
            };
            let (shape, v) = seedvr2_tensor(name, &info.shape, ck.read_f32(name)?, c);
            let t = Tensor::from_f32(&e.dev, Shape(shape), &v)?;
            w.insert(name.clone(), crate::models::lora::park(e, &t, &mut owned)?);
        }
        let z = ck.get("decoder.conv_in.weight")?.shape[1];
        ensure!(z == 16, "VAE: SeedVR2's with {z} latent channels, expected 16");
        Ok(Vae {
            res: Residence::new(Residency::Park),
            w,
            bn: None,
            z,
            tf32,
            seedvr2: true,
            _owned: owned,
            shared: vae_tiles::Shared::new(GROUPS),
            tile_latent_layers: Default::default(),
        })
    }

    /// A stage's weights (of `decoder_stages` or `encoder_stages`), in a fixed order.
    fn stage(&self, stage: &str) -> Vec<Weight> {
        let mut ws: Vec<(&String, &Weight)> = self.w.iter().filter(|(n, _)| in_stage(stage, n)).collect();
        ws.sort_by_key(|(n, _)| *n);
        ws.into_iter().map(|(_, w)| w.clone()).collect()
    }

    /// Some stages' weights, in stage order.
    fn weights_of(&self, stages: &[String]) -> Vec<Weight> {
        stages.iter().flat_map(|s| self.stage(s)).collect()
    }

    /// The decoder's weights, in the order a decode reads them.
    fn decoder(&self) -> Vec<Weight> {
        self.weights_of(&decoder_stages())
    }

    /// Starts a decode: its weights streamed unless they are on the GPU.
    fn decode_run<'a>(&'a self, e: &'a Engine) -> Result<Run<'a>> {
        let pass = self.res.stream(&e.weights, self.decoder())?;
        Ok(Run { e, vae: self, pass })
    }

    /// Starts an encode: the encoder's weights streamed whenever they are parked (a resident VAE holds its decoder only).
    fn encode_run<'a>(&'a self, e: &'a Engine) -> Result<Run<'a>> {
        let pass = if self.res.parked() {
            let ws = self.weights_of(&encoder_stages());
            for w in &ws {
                e.weights.ensure_fetched(w)?;
            }
            Some(e.weights.pass(ws))
        } else {
            None
        };
        Ok(Run { e, vae: self, pass })
    }

    /// Puts a parked VAE's decoder on the GPU until `evict` (a no-op if it is there, or the VAE is loaded).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.decoder()).map(|_| ())
    }

    /// Takes a resident parked VAE's decoder off the GPU (a no-op if it is not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// Whether this is the FLUX.1 VAE (Z-Image's): 16 channels at /8.
    pub fn is_flux1(&self) -> bool {
        self.bn.is_none() && !self.seedvr2
    }

    /// Makes tiled passes tile the layers at the latent's resolution too, as they do when those do not fit whole
    /// (their attention then sees a tile): for testing that path.
    #[doc(hidden)]
    pub fn tile_latent_layers(&self, on: bool) {
        self.tile_latent_layers.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the layers at the latent's resolution are to run whole: `f`'s result, or as if it ran out of memory.
    fn whole_or_full<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.tile_latent_layers.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(crate::Error::OutOfMemory(
                "the layers at the latent's resolution, tiled for a test".into(),
            ));
        }
        f()
    }

    /// Whether this is SeedVR2's VAE.
    pub fn is_seedvr2(&self) -> bool {
        self.seedvr2
    }

    /// The pixels a latent cell covers along a side: 16 for FLUX.2 (packed 2x2 at /8), 8 for FLUX.1.
    pub fn downscale(&self) -> usize {
        if self.bn.is_some() { 16 } else { 8 }
    }

    /// The latent's channels as the model takes them: 128 for FLUX.2, 16 for FLUX.1.
    pub fn latent_channels(&self) -> usize {
        if self.bn.is_some() { 128 } else { self.z }
    }

    /// A latent as the model takes it, to the VAE's z (FLUX.2: de-normalized and unpacked; FLUX.1: / 0.3611 + 0.1159).
    fn to_z(&self, e: &Engine, lat: &Tensor) -> Result<Tensor> {
        let c = self.latent_channels();
        match &self.bn {
            Some((scale, mean)) => ops::unpatch2(e, &ops::scale_shift_ch(e, lat, scale, mean)?),
            None if self.seedvr2 => ops::scale_shift_ch(
                e,
                lat,
                &Tensor::from_f32(&e.dev, [c], &vec![1.0 / SEEDVR2_SCALE; c])?,
                &Tensor::from_f32(&e.dev, [c], &vec![0.0; c])?,
            ),
            None => ops::scale_shift_ch(
                e,
                lat,
                &Tensor::from_f32(&e.dev, [c], &vec![1.0 / FLUX1_SCALE; c])?,
                &Tensor::from_f32(&e.dev, [c], &vec![FLUX1_SHIFT; c])?,
            ),
        }
    }

    /// The post_quant_conv, where the file has one (FLUX.1's has none).
    fn post_quant(&self, e: &Engine, z: Tensor) -> Result<Tensor> {
        if self.w.contains_key("post_quant_conv.weight") {
            self.conv(e, &z, "post_quant_conv")
        } else {
            Ok(z)
        }
    }

    /// A weight on the GPU, as a tensor (for the ops queued while its stage runs).
    fn t(&self, e: &Engine, name: &str) -> Result<Tensor> {
        let w = self
            .w
            .get(name)
            .ok_or_else(|| crate::Error::Checkpoint(format!("VAE: no tensor {name}")))?;
        e.weights.view(w)
    }

    fn conv(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        ops::conv2d(
            e,
            x,
            &self.t(e, &format!("{pre}.weight"))?,
            Some(&self.t(e, &format!("{pre}.bias"))?),
            self.tf32,
        )
    }

    /// GroupNorm (then SiLU if `silu`): by `x`'s own statistics, or in a tiled pass by the whole picture's
    /// (`vae_tiles`).
    fn norm(&self, e: &Engine, x: &Tensor, pre: &str, silu: bool) -> Result<Tensor> {
        let (gamma, beta) = (self.t(e, &format!("{pre}.weight"))?, self.t(e, &format!("{pre}.bias"))?);
        let [c, h, w] = x.shape.dims3("norm input")?;
        match self
            .shared
            .norm((c, h, w), GROUPS, |win| ops::group_moments(e, x, GROUPS, win))?
        {
            Norm::Own => ops::group_norm(e, x, GROUPS, &gamma, &beta, EPS, silu),
            Norm::Given(mean, rstd) => ops::group_norm_given(e, x, GROUPS, &gamma, &beta, &mean, &rstd, silu),
        }
    }

    fn resnet(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let h = self.conv(
            e,
            &self.norm(e, x, &format!("{pre}.norm1"), true)?,
            &format!("{pre}.conv1"),
        )?;
        let h = self.conv(
            e,
            &self.norm(e, &h, &format!("{pre}.norm2"), true)?,
            &format!("{pre}.conv2"),
        )?;
        let skip = if self.w.contains_key(&format!("{pre}.conv_shortcut.weight")) {
            self.conv(e, x, &format!("{pre}.conv_shortcut"))?
        } else {
            x.clone()
        };
        ops::add(e, &skip, &h)
    }

    /// A linear layer over channels: a 1x1 convolution with the [C, C] weight.
    fn lin(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let wt = self.t(e, &format!("{pre}.weight"))?;
        let [o, i] = wt.shape.dims2(pre)?;
        ops::conv2d(
            e,
            x,
            &wt.reshape([o, i, 1, 1])?,
            Some(&self.t(e, &format!("{pre}.bias"))?),
            self.tf32,
        )
    }

    /// An upsampler's 2x: FLUX's repeats each pixel; SeedVR2's expands each pixel to a 2x2 patch (`pre`.upscale_conv,
    /// 1x1) and shuffles it out.
    fn upsample(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let expand = format!("{pre}.upscale_conv");
        if self.w.contains_key(&format!("{expand}.weight")) {
            return ops::unpatch2(e, &self.conv(e, x, &expand)?);
        }
        ops::upsample2(e, x)
    }

    /// Single-head self-attention over the pixels, with a residual.
    fn attention(&self, e: &Engine, x: &Tensor, pre: &str) -> Result<Tensor> {
        let [c, h, w] = x.shape.dims3("attention input")?;
        let p = h * w;
        let hn = self.norm(e, x, &format!("{pre}.group_norm"), false)?;
        let (q, k, v) = (
            self.lin(e, &hn, &format!("{pre}.to_q"))?,
            self.lin(e, &hn, &format!("{pre}.to_k"))?,
            self.lin(e, &hn, &format!("{pre}.to_v"))?,
        );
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
        ops::add(e, x, &self.lin(e, &o, &format!("{pre}.to_out.0"))?)
    }

    /// Decodes a latent as the model takes it ([128, H/16, W/16] FLUX.2, [16, H/8, W/8] FLUX.1, F32) to [3, H, W] F32
    /// in about -1..1.
    pub fn decode_f32(&self, e: &Engine, lat: &Tensor) -> Result<Tensor> {
        let [c, _, _] = lat.shape.dims3("latent")?;
        let want = self.latent_channels();
        ensure!(
            c == want && lat.dt == DType::F32,
            "VAE: latent is {:?} {:?}, expected F32 [{want}, h, w]",
            lat.dt,
            lat.shape
        );
        let run = self.decode_run(e)?;
        let x = self.decode_head(e, &run, lat)?;
        self.decode_tail(e, &run, x)
    }

    /// A decode's layers at the latent's resolution (to the middle block's end): [512, h, w].
    fn decode_head(&self, e: &Engine, run: &Run<'_>, lat: &Tensor) -> Result<Tensor> {
        let z = self.post_quant(e, self.to_z(e, lat)?)?;
        run.done("post_quant_conv")?;
        let mut x = self.conv(e, &z, "decoder.conv_in")?;
        run.done("decoder.conv_in")?;
        for (stage, attn) in [
            ("decoder.mid_block.resnets.0", false),
            ("decoder.mid_block.attentions.0", true),
            ("decoder.mid_block.resnets.1", false),
        ] {
            x = if attn {
                self.attention(e, &x, stage)?
            } else {
                self.resnet(e, &x, stage)?
            };
            run.done(stage)?;
        }
        Ok(x)
    }

    /// A decode's layers above the latent's resolution (the upsampling blocks, the last norm and convolution): the
    /// middle block's output to the picture, [3, H, W].
    fn decode_tail(&self, e: &Engine, run: &Run<'_>, mut x: Tensor) -> Result<Tensor> {
        for b in 0..UP_BLOCKS {
            for r in 0..RESNETS {
                let stage = format!("decoder.up_blocks.{b}.resnets.{r}");
                x = self.resnet(e, &x, &stage)?;
                run.done(&stage)?;
            }
            let up = format!("decoder.up_blocks.{b}.upsamplers.0");
            if self.w.contains_key(&format!("{up}.conv.weight")) {
                x = self.conv(e, &self.upsample(e, &x, &up)?, &format!("{up}.conv"))?;
                run.done(&up)?;
            }
        }
        let x = self.norm(e, &x, "decoder.conv_norm_out", true)?;
        run.done("decoder.conv_norm_out")?;
        let x = self.conv(e, &x, "decoder.conv_out")?;
        run.done("decoder.conv_out")?;
        Ok(x)
    }

    /// The first stages' outputs, named as the original (LDM) layout's modules are (for checking a port stage by
    /// stage).
    pub fn stages(&self, e: &Engine, lat: &Tensor) -> Result<Vec<(String, Tensor)>> {
        // (streamed: every decoder weight fetched for the call, all dropped as it ends)
        let _run = self.decode_run(e)?;
        let pq = self.post_quant(e, self.to_z(e, lat)?)?;
        let ci = self.conv(e, &pq, "decoder.conv_in")?;
        let b1 = self.resnet(e, &ci, "decoder.mid_block.resnets.0")?;
        let a1 = self.attention(e, &b1, "decoder.mid_block.attentions.0")?;
        let b2 = self.resnet(e, &a1, "decoder.mid_block.resnets.1")?;
        let mut out = vec![
            ("post_quant_conv", pq),
            ("decoder.conv_in", ci),
            ("decoder.mid.block_1", b1),
            ("decoder.mid.attn_1", a1),
            ("decoder.mid.block_2", b2.clone()),
        ]
        .into_iter()
        .map(|(n, t)| (n.to_string(), t))
        .collect::<Vec<_>>();
        let mut x = b2;
        for b in 0..UP_BLOCKS {
            for r in 0..RESNETS {
                x = self.resnet(e, &x, &format!("decoder.up_blocks.{b}.resnets.{r}"))?;
                out.push((format!("decoder.up.{}.block.{r}", UP_BLOCKS - 1 - b), x.clone()));
            }
            let up = format!("decoder.up_blocks.{b}.upsamplers.0.conv");
            if self.w.contains_key(&format!("{up}.weight")) {
                x = self.conv(e, &self.upsample(e, &x, up.trim_end_matches(".conv"))?, &up)?;
                out.push((format!("decoder.up.{}.upsample", UP_BLOCKS - 1 - b), x.clone()));
            }
        }
        out.push((
            "decoder.norm_out".into(),
            self.norm(e, &x, "decoder.conv_norm_out", false)?,
        ));
        Ok(out)
    }

    /// An image (interleaved 8-bit RGB, h x w x 3) cropped to the centre to multiples of the latent's cell (before it
    /// is encoded), with its width and height.
    fn crop_to_cells<T: Copy>(&self, rgb: &[T], w: usize, h: usize) -> Result<(Vec<T>, usize, usize)> {
        tiles::crop_to_cells(rgb, w, h, self.downscale())
    }

    /// Encodes an image (interleaved 8-bit RGB, h x w x 3) to its latent as the model takes it ([128, H/16, W/16]
    /// FLUX.2, [16, H/8, W/8] FLUX.1), the image first cropped to the centre to multiples of the latent's cell.
    pub fn encode(&self, e: &Engine, rgb: &[u8], w: usize, h: usize) -> Result<Tensor> {
        let (crop, cw, ch) = self.crop_to_cells(rgb, w, h)?;
        self.encode_planes(e, &ops::from_rgb8(e, &crop, cw, ch)?)
    }

    /// Encodes an image given as the VAE takes it (interleaved F32 RGB in -1..1, h x w x 3), as `encode` does.
    pub fn encode_f32(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Result<Tensor> {
        ensure!(px.len() == w * h * 3, "VAE encode: {} values for {w} x {h}", px.len());
        let (crop, cw, ch) = self.crop_to_cells(px, w, h)?;
        let mut planes = vec![0f32; crop.len()];
        for (i, rgb) in crop.chunks_exact(3).enumerate() {
            for c in 0..3 {
                planes[c * cw * ch + i] = rgb[c];
            }
        }
        self.encode_planes(e, &Tensor::from_f32(&e.dev, [3, ch, cw], &planes)?)
    }

    /// Encodes an image's planes ([3, H, W] F32 in -1..1, sides multiples of the latent's cell).
    fn encode_planes(&self, e: &Engine, planes: &Tensor) -> Result<Tensor> {
        let run = self.encode_run(e)?;
        let x = self.encode_body(e, &run, planes)?;
        self.encode_tail(e, &run, x)
    }

    /// An encode's layers above the latent's resolution (to the last down block's end): [512, H/8, W/8].
    fn encode_body(&self, e: &Engine, run: &Run<'_>, planes: &Tensor) -> Result<Tensor> {
        let mut x = self.conv(e, planes, "encoder.conv_in")?;
        run.done("encoder.conv_in")?;
        for b in 0..4 {
            for r in 0..2 {
                let stage = format!("encoder.down_blocks.{b}.resnets.{r}");
                x = self.resnet(e, &x, &stage)?;
                run.done(&stage)?;
            }
            let down = format!("encoder.down_blocks.{b}.downsamplers.0");
            if self.w.contains_key(&format!("{down}.conv.weight")) {
                x = ops::conv2d_s2(
                    e,
                    &x,
                    &self.t(e, &format!("{down}.conv.weight"))?,
                    Some(&self.t(e, &format!("{down}.conv.bias"))?),
                    self.tf32,
                )?;
                run.done(&down)?;
            }
        }
        Ok(x)
    }

    /// An encode's layers at the latent's resolution: the middle block, the last norm and convolution, the
    /// distribution's mean and the latent's scaling.
    fn encode_tail(&self, e: &Engine, run: &Run<'_>, mut x: Tensor) -> Result<Tensor> {
        for (stage, attn) in [
            ("encoder.mid_block.resnets.0", false),
            ("encoder.mid_block.attentions.0", true),
            ("encoder.mid_block.resnets.1", false),
        ] {
            x = if attn {
                self.attention(e, &x, stage)?
            } else {
                self.resnet(e, &x, stage)?
            };
            run.done(stage)?;
        }
        let x = self.norm(e, &x, "encoder.conv_norm_out", true)?;
        run.done("encoder.conv_norm_out")?;
        let z = self.conv(e, &x, "encoder.conv_out")?;
        run.done("encoder.conv_out")?;
        let z = if self.w.contains_key("quant_conv.weight") {
            self.conv(e, &z, "quant_conv")?
        } else {
            z
        };
        run.done("quant_conv")?;
        // the distribution's mean (its mode): the first half of the channels
        let [c2, lh, lw] = z.shape.dims3("moments")?;
        let mean = z.prefix([c2 / 2, lh, lw])?;
        if self.seedvr2 {
            // SeedVR2: z x scale
            let c = c2 / 2;
            return ops::scale_shift_ch(
                e,
                &mean,
                &Tensor::from_f32(&e.dev, [c], &vec![SEEDVR2_SCALE; c])?,
                &Tensor::from_f32(&e.dev, [c], &vec![0.0; c])?,
            );
        }
        let Some((bn_scale, bn_mean)) = &self.bn else {
            // FLUX.1: (z - shift) x scale
            let c = c2 / 2;
            return ops::scale_shift_ch(
                e,
                &mean,
                &Tensor::from_f32(&e.dev, [c], &vec![FLUX1_SCALE; c])?,
                &Tensor::from_f32(&e.dev, [c], &vec![-FLUX1_SHIFT * FLUX1_SCALE; c])?,
            );
        };
        // pack 2x2 and normalize: (z - running_mean) / sqrt(running_var + eps)
        let packed = ops::patch2(e, &mean)?;
        let (s, m) = (bn_scale.to_f32()?, bn_mean.to_f32()?);
        let inv: Vec<f32> = s.iter().map(|v| 1.0 / v).collect();
        let shift: Vec<f32> = m.iter().zip(&s).map(|(mi, si)| -mi / si).collect();
        ops::scale_shift_ch(
            e,
            &packed,
            &Tensor::from_f32(&e.dev, [128], &inv)?,
            &Tensor::from_f32(&e.dev, [128], &shift)?,
        )
    }

    /// The GPU memory a whole decode to `h` x `w` pixels takes, in bytes (`tiles::pass_bytes`): 24 bytes a pixel for
    /// each channel of the last up block (96 for the small FLUX.2 decoder, 128 for FLUX.1's and the full FLUX.2 one).
    pub fn decode_bytes(&self, h: usize, w: usize) -> u64 {
        tiles::pass_bytes(h, w, self.width("decoder.conv_out.weight", 1), 24)
    }

    /// The GPU memory a tiled decode (`decode_tiled_f32`) to `h` x `w` pixels in tiles of `tile` pixels takes, in
    /// bytes, for each channel of the last up block: 9 bytes a pixel of the picture (each stage's whole output stays on
    /// the GPU for the next), 15 a pixel of a tile (its work), and 352 MiB (`examples/vae_memory` measures it; at
    /// 832 x 1216 in tiles of 768 pixels, 1740 MiB, where the tile alone would suggest 1808 and tiles of 512 1088).
    pub fn decode_tiled_bytes(&self, h: usize, w: usize, tile: usize) -> u64 {
        let c = self.width("decoder.conv_out.weight", 1) as u64;
        (h * w) as u64 * c * 9 + (tile * tile) as u64 * c * 15 + (352 << 20)
    }

    /// The GPU memory a whole encode of `h` x `w` pixels takes, in bytes (`tiles::pass_bytes`): 16 bytes a pixel for
    /// each channel of the first down block (128).
    pub fn encode_bytes(&self, h: usize, w: usize) -> u64 {
        tiles::pass_bytes(h, w, self.width("encoder.conv_in.weight", 0), 16)
    }

    /// Dimension `d` of weight `name` (128 if the file has no such weight).
    fn width(&self, name: &str, d: usize) -> usize {
        self.w.get(name).and_then(|w| w.shape.0.get(d).copied()).unwrap_or(128)
    }

    /// Decodes a latent to interleaved 8-bit RGB, with its width and height.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<(Vec<u8>, u32, u32)> {
        let img = self.decode_f32(e, lat)?;
        let [_, h, w] = img.shape.dims3("image")?;
        Ok((ops::to_rgb8(e, &img)?, w as u32, h as u32))
    }

    /// `decode_f32` in tiles as large as `tile` latent cells' are at the last stage, tiled as the host's memory allows
    /// (`vae_tiles::Tiling`: exact, `decode_staged`; or blended, `decode_blended`), with the decoder held on the GPU
    /// while they run. `progress` is told each tile done and how many there are.
    pub fn decode_tiled_f32(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let [_, h, w] = lat.shape.dims3("latent")?;
        let held = self.hold_decoder(e)?;
        let r = match self.decode_tiling(h, w, tile) {
            Tiling::Blended => self.decode_blended(e, lat, tile, progress),
            _ => self.decode_staged(e, lat, tile, progress),
        };
        if held {
            self.evict(e)?;
        }
        r
    }

    /// How a tiled decode of an `h` x `w` latent in tiles of `tile` cells is tiled (`vae_tiles::Shared::choose`).
    pub fn decode_tiling(&self, h: usize, w: usize, tile: usize) -> Tiling {
        self.decode_plan(h, w, tile).0
    }

    /// A tiled decode's tiling, and how many of its last stages run fused into the last
    /// (`vae_tiles::Shared::choose_plan`): none, then one more at a time. Its last stages hold the largest
    /// activations (FLUX.1's at 4096 x 4096 pixels: 128 channels at full size into and out of each resnet, 17 GB in
    /// F32, 8.6 in BF16); fused, those are only ever a tile's, for a sweep over the tiles for each of the fused stages'
    /// norms. Fused only when that avoids blended tiles: at 4096 x 4096 on a 16 GB machine none are, the pass
    /// near-exact.
    fn decode_plan(&self, h: usize, w: usize, tile: usize) -> (Tiling, usize) {
        let up = self.downscale() / 8;
        let head_c = self.width("decoder.conv_in.weight", 0);
        let n = self.decode_stages(tile).len();
        let plans: Vec<Vec<vae_tiles::Cut>> = (0..n)
            .map(|k| {
                vae_tiles::fuse_tail(self.decode_stages(tile), k)
                    .into_iter()
                    .map(|(_, c)| c)
                    .collect()
            })
            .collect();
        self.shared.choose_plan(head_c, h * up, w * up, &plans)
    }

    /// Makes every tiled pass fuse `k` of its stages (None: as the host's memory needs): the last `k` into the last
    /// for a decode, the first `k` into the first for an encode; for testing each plan.
    #[doc(hidden)]
    pub fn force_fused(&self, k: Option<usize>) {
        self.shared.force_plan(k)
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

    /// `decode_f32` in blended tiles (`tiles::decode_2d_gpu`) of `tile` latent cells overlapping by a quarter of
    /// that: a tile's memory whatever the picture's size.
    pub fn decode_blended(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        let [c, h, w] = lat.shape.dims3("latent")?;
        let host = lat.to_f32()?;
        tiles::decode_2d_gpu(
            e,
            h,
            w,
            tile,
            tile / 4,
            tiles::Scale::Up(self.downscale()),
            3,
            &mut |t| {
                self.decode_f32(
                    e,
                    &Tensor::from_f32(&e.dev, [c, t.h, t.w], &tiles::crop(&host, c, h, w, t))?,
                )
            },
            progress,
        )
    }

    /// The elements of one activation at the last stage of a tiled decode's tile of `tile` latent cells, which
    /// bounds every stage's tiles.
    fn decode_budget(&self, tile: usize) -> usize {
        vae_tiles::TILE_WORK * self.width("decoder.conv_out.weight", 1) * (tile * self.downscale()).pow(2)
    }

    /// A tiled decode's stages above the latent's resolution (`decode_staged`), in tiles of `tile` latent cells.
    fn decode_stages(&self, tile: usize) -> Vec<(DecodeStage, vae_tiles::Cut)> {
        let budget = self.decode_budget(tile);
        let side = |c_work: usize| ((budget / c_work.max(1)) as f64).sqrt() as usize;
        let cut = |tile, halo, norms, up, out_c, input_norm| vae_tiles::Cut {
            tile,
            halo,
            align: 1,
            norms,
            up,
            down: 1,
            out_c,
            input_norm,
        };
        let mut stages = Vec::new();
        let mut cin = self.width("decoder.conv_in.weight", 0);
        for b in 0..UP_BLOCKS {
            for r in 0..RESNETS {
                let pre = format!("decoder.up_blocks.{b}.resnets.{r}");
                let cout = self.width(&format!("{pre}.conv2.weight"), 0);
                let up = format!("decoder.up_blocks.{}.upsamplers.0", b.wrapping_sub(1));
                // an upsampler's reach (one pixel after it) and its resnet's (two): two input cells
                stages.push(
                    if r == 0 && b > 0 && self.w.contains_key(&format!("{up}.conv.weight")) {
                        (
                            DecodeStage::UpResnet(up, pre),
                            cut(side(4 * cin.max(cout)), 2, 2, 2, cout, false),
                        )
                    } else {
                        (DecodeStage::Resnet(pre), cut(side(cin.max(cout)), 2, 2, 1, cout, true))
                    },
                );
                cin = cout;
            }
        }
        let rgb = self.width("decoder.conv_out.weight", 0);
        stages.push((DecodeStage::Out, cut(side(cin), 1, 1, 1, rgb, true)));
        stages
    }

    /// `decode_tiled_f32` to interleaved 8-bit RGB, with its width and height.
    pub fn decode_tiled(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<(Vec<u8>, u32, u32)> {
        let img = self.decode_tiled_f32(e, lat, tile, progress)?;
        let [_, h, w] = img.shape.dims3("image")?;
        Ok((ops::to_rgb8(e, &img)?, w as u32, h as u32))
    }

    /// A tiled decode that gives what a whole one does (`vae_tiles`; its activations kept in BF16 when the pass chose
    /// `Tiling::NearExact`): the layers at the latent's resolution whole (in tiles too when the card
    /// cannot hold them whole, the middle block's attention then seeing a tile), the layers above a stage at a time
    /// in tiles as large as `tile` latent cells' are at the last stage.
    pub fn decode_staged(
        &self,
        e: &Engine,
        lat: &Tensor,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        use vae_tiles::{Act, Cut};
        let [_, h, w] = lat.shape.dims3("latent")?;
        // a streaming decoder's weights, fetched once for every tile
        let _stream = self.decode_run(e)?;
        let run = Run {
            e,
            vae: self,
            pass: None,
        };
        let budget = self.decode_budget(tile);
        let side = |c_work: usize| ((budget / c_work.max(1)) as f64).sqrt() as usize;
        let head_c = self.width("decoder.conv_in.weight", 0);
        let fused = self.decode_plan(h, w, tile).1;
        let stages = vae_tiles::fuse_tail(self.decode_stages(tile), fused);
        let (mut sh, mut sw, mut total) = (h, w, 0);
        for (_, c) in &stages {
            total += c.runs(sh, sw);
            (sh, sw) = (sh * c.up, sw * c.up);
        }
        let eps = EPS as f64;
        let mut x = match self.whole_or_full(|| self.decode_head(e, &run, lat)) {
            Ok(x) => Act::Gpu(x),
            Err(crate::Error::OutOfMemory(_)) => {
                // the head's reach: its convolutions' (five cells of z; FLUX.2's latent cells are 2 x 2 of z's, and
                // the head unpacks them); its attention sees the tile
                let up = self.downscale() / 8;
                let c = Cut {
                    tile: side(head_c) / up,
                    halo: 8 / up,
                    align: 1,
                    norms: 5,
                    up,
                    down: 1,
                    out_c: head_c,
                    input_norm: false,
                };
                vae_tiles::stage(
                    e,
                    &self.shared,
                    &Act::Gpu(lat.clone()),
                    c,
                    eps,
                    &mut || {},
                    &mut |t, upto| {
                        let x = self.decode_head(e, &run, t)?;
                        Ok(upto.is_none().then_some(x))
                    },
                )?
            }
            Err(err) => return Err(err),
        };
        let mut done = 0;
        for (st, c) in &stages {
            let mut tick = || {
                done += 1;
                progress(done, total);
            };
            x = vae_tiles::stage(e, &self.shared, &x, *c, eps, &mut tick, &mut |t, upto| {
                vae_tiles::run_fused(st, t, upto, &mut |st, t, upto| match st {
                    DecodeStage::Resnet(pre) => self.resnet_upto(e, t, pre, upto),
                    DecodeStage::UpResnet(up, pre) => {
                        let x = self.conv(e, &self.upsample(e, t, up)?, &format!("{up}.conv"))?;
                        self.resnet_upto(e, &x, pre, upto)
                    }
                    DecodeStage::Out => {
                        let n = self.norm(e, t, "decoder.conv_norm_out", true)?;
                        if upto.is_some() {
                            return Ok(None);
                        }
                        self.conv(e, &n, "decoder.conv_out").map(Some)
                    }
                })
            })?;
        }
        x.tensor(e)
    }

    /// A tiled encode that gives what a whole one does (`vae_tiles`; its activations kept in BF16 when the pass chose
    /// `Tiling::NearExact`), of a picture's planes ([3][h][w] in -1..1, sides multiples of the cell):
    /// the layers above the latent's resolution a stage at a time in tiles as large as `tile` pixels' are at the first
    /// stage, then the layers at the latent's resolution whole (in tiles too when the card cannot hold them whole,
    /// the middle block's attention then seeing a tile).
    pub fn encode_staged(
        &self,
        e: &Engine,
        planes: &[f32],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        use vae_tiles::{Act, Cut};
        let _stream = self.encode_run(e)?;
        let run = Run {
            e,
            vae: self,
            pass: None,
        };
        let budget = self.encode_budget(tile);
        let side = |c_work: usize| ((budget / c_work.max(1)) as f64).sqrt() as usize;
        let fused = self.encode_plan(h, w, tile).1;
        let stages = vae_tiles::fuse_head(self.encode_stages(tile), fused);
        let (mut sh, mut sw, mut total) = (h, w, 0);
        for (_, c) in &stages {
            total += c.runs(sh, sw);
            (sh, sw) = (sh / c.down, sw / c.down);
        }
        let eps = EPS as f64;
        let mut x = Act::Gpu(Tensor::from_f32(&e.dev, [3, h, w], planes)?);
        let mut done = 0;
        for (st, c) in &stages {
            let mut tick = || {
                done += 1;
                progress(done, total);
            };
            x = vae_tiles::stage(e, &self.shared, &x, *c, eps, &mut tick, &mut |t, upto| {
                vae_tiles::run_fused(st, t, upto, &mut |st, t, upto| match st {
                    EncodeStage::InResnet(pre) => {
                        let x = self.conv(e, t, "encoder.conv_in")?;
                        self.resnet_upto(e, &x, pre, upto)
                    }
                    EncodeStage::Resnet(pre) => self.resnet_upto(e, t, pre, upto),
                    EncodeStage::DownResnet(down, pre) => {
                        let x = ops::conv2d_s2(
                            e,
                            t,
                            &self.t(e, &format!("{down}.conv.weight"))?,
                            Some(&self.t(e, &format!("{down}.conv.bias"))?),
                            self.tf32,
                        )?;
                        self.resnet_upto(e, &x, pre, upto)
                    }
                })
            })?;
        }
        let body = x.tensor(e)?;
        match self.whole_or_full(|| self.encode_tail(e, &run, body.clone())) {
            Err(crate::Error::OutOfMemory(_)) => {
                // the tail's reach: its convolutions' (five cells); its attention sees the tile
                let [bc, _, _] = body.shape.dims3("encoder body")?;
                // (FLUX.2's latent packs 2 x 2 cells of the body's: its tiles on even cells, so they halve)
                let down = self.downscale() / 8;
                let c = Cut {
                    tile: side(bc),
                    halo: 8,
                    align: down,
                    norms: 6,
                    up: 1,
                    down,
                    out_c: self.latent_channels(),
                    input_norm: false,
                };
                vae_tiles::stage(e, &self.shared, &Act::Gpu(body), c, eps, &mut || {}, &mut |t, upto| {
                    let z = self.encode_tail(e, &run, t.clone())?;
                    Ok(upto.is_none().then_some(z))
                })?
                .tensor(e)
            }
            r => r,
        }
    }

    /// The elements of one activation at the first stage of a tiled encode's tile of `tile` pixels, which bounds
    /// every stage's tiles.
    fn encode_budget(&self, tile: usize) -> usize {
        vae_tiles::TILE_WORK * self.width("encoder.conv_in.weight", 0) * tile * tile
    }

    /// A tiled encode's stages above the latent's resolution (`encode_staged`), in tiles of `tile` pixels.
    fn encode_stages(&self, tile: usize) -> Vec<(EncodeStage, vae_tiles::Cut)> {
        let c0 = self.width("encoder.conv_in.weight", 0);
        let budget = self.encode_budget(tile);
        let side = |c_work: usize| ((budget / c_work.max(1)) as f64).sqrt() as usize;
        let cut = |tile, halo, align, down, out_c, input_norm| vae_tiles::Cut {
            tile,
            halo,
            align,
            norms: 2,
            up: 1,
            down,
            out_c,
            input_norm,
        };
        let mut stages = Vec::new();
        let mut cin = c0;
        for b in 0..4usize {
            for r in 0..2 {
                let pre = format!("encoder.down_blocks.{b}.resnets.{r}");
                let cout = self.width(&format!("{pre}.conv2.weight"), 0);
                let down = format!("encoder.down_blocks.{}.downsamplers.0", b.wrapping_sub(1));
                stages.push(if b == 0 && r == 0 {
                    // the first convolution's reach (one pixel) and the resnet's (two)
                    (
                        EncodeStage::InResnet(pre),
                        cut(side(c0.max(cout)), 3, 1, 1, cout, false),
                    )
                } else if r == 0 && self.w.contains_key(&format!("{down}.conv.weight")) {
                    // the downsampler's reach (two pixels on its right and bottom) and the resnet's after it (two
                    // of its cells, four pixels), its tiles on even pixels so they halve as the picture does
                    (
                        EncodeStage::DownResnet(down, pre),
                        cut(side(cin.max(cout / 4)), 6, 2, 2, cout, false),
                    )
                } else {
                    (EncodeStage::Resnet(pre), cut(side(cin.max(cout)), 2, 1, 1, cout, true))
                });
                cin = cout;
            }
        }
        stages
    }

    /// How a tiled encode of an `h` x `w` picture in tiles of `tile` pixels is tiled (`vae_tiles::Shared::choose`).
    pub fn encode_tiling(&self, h: usize, w: usize, tile: usize) -> Tiling {
        self.encode_plan(h, w, tile).0
    }

    /// A tiled encode's tiling, and how many of its first stages run fused into the first
    /// (`vae_tiles::Shared::choose_plan`), as `decode_plan`: its first stages hold the largest activations.
    fn encode_plan(&self, h: usize, w: usize, tile: usize) -> (Tiling, usize) {
        let n = self.encode_stages(tile).len();
        let plans: Vec<Vec<vae_tiles::Cut>> = (0..n)
            .map(|k| {
                vae_tiles::fuse_head(self.encode_stages(tile), k)
                    .into_iter()
                    .map(|(_, c)| c)
                    .collect()
            })
            .collect();
        self.shared.choose_plan(3, h, w, &plans)
    }

    /// A resnet run as far as norm `upto` (0: its first, 1: its second; None: all of it, giving its output).
    fn resnet_upto(&self, e: &Engine, x: &Tensor, pre: &str, upto: Option<usize>) -> Result<Option<Tensor>> {
        let n1 = self.norm(e, x, &format!("{pre}.norm1"), true)?;
        if upto == Some(0) {
            return Ok(None);
        }
        let h = self.conv(e, &n1, &format!("{pre}.conv1"))?;
        drop(n1);
        let n2 = self.norm(e, &h, &format!("{pre}.norm2"), true)?;
        if upto == Some(1) {
            return Ok(None);
        }
        let h = self.conv(e, &n2, &format!("{pre}.conv2"))?;
        let skip = if self.w.contains_key(&format!("{pre}.conv_shortcut.weight")) {
            self.conv(e, x, &format!("{pre}.conv_shortcut"))?
        } else {
            x.clone()
        };
        ops::add(e, &skip, &h).map(Some)
    }

    /// A streamed decoder held on the GPU for a tiled decode, so its weights are fetched once rather than once a tile:
    /// whether it was held here (and is to be let go after). A card too full to hold it streams it instead.
    fn hold_decoder(&self, e: &Engine) -> Result<bool> {
        match self.res.make_resident(&e.weights, self.decoder()) {
            Err(crate::Error::OutOfMemory(_)) => Ok(false),
            r => r,
        }
    }

    /// A parked encoder held on the GPU for a tiled encode, so its weights are fetched once rather than once a tile:
    /// the weights held here (to let go after). A card too full to hold it streams it instead.
    fn hold_encoder(&self, e: &Engine) -> Result<Vec<Weight>> {
        let mut held = Vec::new();
        if !self.res.parked() {
            return Ok(held);
        }
        for w in self.weights_of(&encoder_stages()) {
            match e.weights.hold(&w) {
                Ok(()) => held.push(w),
                Err(err) => {
                    for h in &held {
                        e.weights.unhold(h)?;
                    }
                    return match err {
                        crate::Error::OutOfMemory(_) => Ok(Vec::new()),
                        err => Err(err),
                    };
                }
            }
        }
        Ok(held)
    }

    /// `encode` in tiles as large as `tile` pixels' are at the first layer (a multiple of twice the latent's cell),
    /// tiled as the host's memory allows (`vae_tiles::Tiling`: exact, `encode_staged`; or blended, overlapping by an
    /// eighth of a tile), the image first cropped to the centre to multiples of the cell. `progress` is told each
    /// tile done and how many there are.
    pub fn encode_tiled(
        &self,
        e: &Engine,
        rgb: &[u8],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        self.encode_tiled_with(e, rgb, w, h, tile, progress, &rgb8_to_f32, &|e, px, w, h| {
            self.encode(e, px, w, h)
        })
    }

    /// `encode_tiled` for an image given as the VAE takes it (interleaved F32 RGB in -1..1), as `encode_f32` takes it.
    pub fn encode_tiled_f32(
        &self,
        e: &Engine,
        px: &[f32],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        self.encode_tiled_with(e, px, w, h, tile, progress, &|v| v, &|e, px, w, h| {
            self.encode_f32(e, px, w, h)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tiled_with<T: Copy>(
        &self,
        e: &Engine,
        rgb: &[T],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
        to_f32: &dyn Fn(T) -> f32,
        encode: &Encoder<'_, T>,
    ) -> Result<Tensor> {
        let cell = self.downscale();
        ensure!(
            tile.is_multiple_of(2 * cell),
            "a tiled encode with this VAE takes tiles a multiple of {} pixels",
            2 * cell
        );
        let (crop, cw, ch) = self.crop_to_cells(rgb, w, h)?;
        let held = self.hold_encoder(e)?;
        if self.encode_tiling(ch, cw, tile) == Tiling::Blended {
            let r = tiles::encode_2d_gpu(
                e,
                ch,
                cw,
                tile,
                tile / 8 / cell * cell,
                tiles::Scale::Down(cell),
                self.latent_channels(),
                &mut |t| encode(e, &tiles::crop_rgb(&crop, cw, t), t.w, t.h),
                progress,
            );
            for w in &held {
                e.weights.unhold(w)?;
            }
            return r;
        }
        let mut planes = vec![0f32; crop.len()];
        for (i, px) in crop.chunks_exact(3).enumerate() {
            for c in 0..3 {
                planes[c * cw * ch + i] = to_f32(px[c]);
            }
        }
        let r = self.encode_staged(e, &planes, cw, ch, tile, progress);
        for w in &held {
            e.weights.unhold(w)?;
        }
        r
    }
}

/// A stage of a tiled decode above the latent's resolution (`Vae::decode_staged`).
enum DecodeStage {
    /// a resnet
    Resnet(String),
    /// an upsampler (its name), then a resnet
    UpResnet(String, String),
    /// the last norm and convolution, to the picture
    Out,
}

/// A stage of a tiled encode above the latent's resolution (`Vae::encode_staged`).
enum EncodeStage {
    /// the first convolution, then a resnet
    InResnet(String),
    /// a resnet
    Resnet(String),
    /// a downsampler (its name), then a resnet
    DownResnet(String, String),
}

/// An 8-bit channel value as the VAE takes it, in -1..1.
fn rgb8_to_f32(v: u8) -> f32 {
    v as f32 / 255.0 * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::{decoder_stages, diffusers_name, encoder_stages, in_decoder, stages_of};

    /// Every weight of the VAE files (in either layout) is in exactly one stage of the pass that reads it, so a
    /// streamed pass fetches and drops each once.
    fn in_one_stage(name: &str) {
        let (dec, enc) = (decoder_stages(), encoder_stages());
        let n = diffusers_name(name);
        let (mine, other) = if in_decoder(&n) { (&dec, &enc) } else { (&enc, &dec) };
        assert_eq!(
            stages_of(mine, &n).len(),
            1,
            "{name} ({n}): stages {:?}",
            stages_of(mine, &n)
        );
        assert!(
            stages_of(other, &n).is_empty(),
            "{name} ({n}) is in the other pass's stages"
        );
    }

    #[test]
    fn every_weight_is_in_one_stage_of_its_pass() {
        let dec = decoder_stages();
        let one = in_one_stage;
        for n in [
            "decoder.up.0.block.2.norm1.weight",
            "decoder.up.1.block.0.nin_shortcut.bias",
            "decoder.up.3.upsample.conv.weight",
            "decoder.mid.attn_1.proj_out.bias",
            "decoder.post_quant_conv.weight",
            "decoder.norm_out.bias",
            "decoder.conv_out.weight",
            "encoder.quant_conv.bias",
            "encoder.down.2.downsample.conv.weight",
            "encoder.down.1.block.0.nin_shortcut.weight",
            "encoder.mid.block_1.conv2.weight",
            "encoder.mid.attn_1.q.weight",
            "decoder.up_blocks.1.resnets.10.conv1.weight",
        ] {
            if n.contains("resnets.10") {
                // (a stage's prefix ends at a dot: resnets.1 is not resnets.10)
                assert!(stages_of(&dec, n).is_empty());
            } else {
                one(n);
            }
        }
    }

    /// The same of every weight of the real VAE files (those in PIXELAGO_MODELS/vae, and one at least).
    #[test]
    #[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
    fn every_weight_of_the_real_files_is_in_one_stage_of_its_pass() {
        let models = crate::testing::models();
        let mut checked = 0;
        for f in [
            "flux2-vae_small.safetensors",
            "ae.safetensors",
            "full_encoder_small_decoder.safetensors",
        ] {
            let Ok(ck) = crate::safetensors::Checkpoint::open(models.join("vae").join(f)) else {
                continue;
            };
            checked += 1;
            for n in ck.tensors.keys().filter(|n| !n.starts_with("bn.")) {
                in_one_stage(n);
            }
        }
        assert!(checked > 0, "none of the VAE files is in {}", models.display());
    }

    #[test]
    fn original_names_map_to_diffusers() {
        for (ldm, diffusers) in [
            ("decoder.post_quant_conv.weight", "post_quant_conv.weight"),
            ("encoder.quant_conv.bias", "quant_conv.bias"),
            (
                "decoder.up.0.block.2.norm1.weight",
                "decoder.up_blocks.3.resnets.2.norm1.weight",
            ),
            (
                "decoder.up.3.upsample.conv.weight",
                "decoder.up_blocks.0.upsamplers.0.conv.weight",
            ),
            (
                "decoder.up.1.block.0.nin_shortcut.bias",
                "decoder.up_blocks.2.resnets.0.conv_shortcut.bias",
            ),
            (
                "decoder.mid.attn_1.q.weight",
                "decoder.mid_block.attentions.0.to_q.weight",
            ),
            (
                "decoder.mid.attn_1.proj_out.bias",
                "decoder.mid_block.attentions.0.to_out.0.bias",
            ),
            (
                "decoder.mid.attn_1.norm.weight",
                "decoder.mid_block.attentions.0.group_norm.weight",
            ),
            (
                "decoder.mid.block_2.conv1.weight",
                "decoder.mid_block.resnets.1.conv1.weight",
            ),
            ("decoder.norm_out.weight", "decoder.conv_norm_out.weight"),
            (
                "encoder.down.2.downsample.conv.weight",
                "encoder.down_blocks.2.downsamplers.0.conv.weight",
            ),
            (
                "encoder.down.0.block.1.conv2.weight",
                "encoder.down_blocks.0.resnets.1.conv2.weight",
            ),
            (
                "decoder.up_blocks.0.resnets.0.conv1.weight",
                "decoder.up_blocks.0.resnets.0.conv1.weight",
            ),
        ] {
            assert_eq!(diffusers_name(ldm), diffusers, "{ldm}");
        }
    }
}
