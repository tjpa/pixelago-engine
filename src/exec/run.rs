//! What the executor does for each node: one function per `Op`, reading the node's inputs by name (`Ins`).
//!
//! Every input an `Op` reads is named here as a string literal in an `Ins` call (`wire`, `text`, `text_or`, `num`,
//! `choice`, `arg`) inside the `Op`'s own function; a test (`exec::tests::ops_read_inputs_their_types_have`) reads this
//! file and checks each name against every catalog type that runs as that `Op`, with the kind of input the call reads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    Config, Event, Graph, IdeogramCond, KleinCond, LanguageModel, Latent, MossCond, Op, SLOW_TOKEN_S, TYPICAL_TOKENS,
    Value, VideoFile, bad, inpaint_for, preview, same_latents, sampler_and_schedule, start_latent,
};
use crate::Engine;
use crate::Residency;
use crate::error::{Error, Result};
use crate::graph::{Arg, Spec};
use crate::mask::Mask;
use crate::models::Tiling;
use crate::models::flux2::vae::Vae as Flux2Vae;
use crate::models::minimax::{sampler::Sampler, te::TextEncoder, vae::Vae};
use crate::models::{ltx, moss};
use crate::nodes::Kind;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::tokenizer::Source;

/// A running node's inputs, by the names its type in the catalog gives them: the values wired in and the literal
/// settings. Asking for a name the type does not have is an error naming it.
pub(super) struct Ins<'a> {
    pub id: u32,
    pub kind: &'a Kind,
    pub args: &'a [Arg],
    /// the wired inputs' values, by position (None where an input is not a wire, or not wired)
    pub wired: &'a [Option<Value>],
    pub texts: &'a [String],
}

impl<'a> Ins<'a> {
    /// The position of input `name` in the node's type.
    fn at(&self, name: &str) -> Result<usize> {
        self.kind.input(name).ok_or_else(|| {
            bad(format!(
                "node {}: its type {} has no input {name}",
                self.id, self.kind.name
            ))
        })
    }

    /// The value wired to input `name`, if one is.
    pub fn wire(&self, name: &str) -> Result<Option<&'a Value>> {
        let k = self.at(name)?;
        Ok(self.wired.get(k).and_then(|v| v.as_ref()))
    }

    /// The text of input `name`.
    pub fn text(&self, name: &str) -> Result<String> {
        match self.args.get(self.at(name)?) {
            Some(Arg::Text(t)) => Ok(self.texts[*t as usize].clone()),
            _ => Err(bad(format!("node {}: input {name} is not a text", self.id))),
        }
    }

    /// The text of input `name`, or the text wired to its twin (`<name>_text`) while one is.
    pub fn text_or(&self, name: &str) -> Result<String> {
        match self.wire(&format!("{name}_text"))? {
            Some(Value::Text(t)) => Ok(t.as_ref().clone()),
            _ => self.text(name),
        }
    }

    /// The number of input `name`, back from the core's unsigned range to its own.
    pub fn num(&self, name: &str) -> Result<i64> {
        let k = self.at(name)?;
        match (self.args.get(k), &self.kind.inputs[k].1) {
            (Some(Arg::Num(v)), Spec::Num { lo, .. }) => Ok(*v as i64 + lo),
            _ => Err(bad(format!("node {}: input {name} is not a number", self.id))),
        }
    }

    /// The choice of input `name` (its first if it has none).
    pub fn choice(&self, name: &str) -> Result<u32> {
        Ok(match self.args.get(self.at(name)?) {
            Some(Arg::Enum(c)) => *c,
            _ => 0,
        })
    }

    /// Input `name` as the core sent it.
    pub fn arg(&self, name: &str) -> Result<&'a Arg> {
        let k = self.at(name)?;
        self.args
            .get(k)
            .ok_or_else(|| bad(format!("node {}: input {name} is missing", self.id)))
    }
}

/// A node running: its inputs, the engine and the settings it runs with, and where its events go.
pub(super) struct Node<'a> {
    pub id: u32,
    pub e: &'a Engine,
    pub cfg: &'a Config,
    /// MiniMax-H3's tokenizer (Qwen3's)
    pub tok: &'a tokenizers::Tokenizer,
    /// the catalog as frontends see it (a saved image's graph is written against it)
    pub specs: &'a [pixelago_protocol::NodeTypeSpec],
    pub g: &'a Graph,
    pub a: Ins<'a>,
    pub ev: &'a mut dyn FnMut(Event),
    pub stop: &'a AtomicBool,
}

/// The GPU memory a node's VAE pass is to fit in.
trait Memory {
    /// What an allocation could have now, in bytes (u64::MAX when that cannot be told).
    fn available(&self) -> u64;
    /// Gives what a failed pass allocated back to the driver.
    fn free(&self);
}

impl Memory for Engine {
    fn available(&self) -> u64 {
        self.dev.available_memory().unwrap_or(u64::MAX)
    }

    fn free(&self) {
        let _ = self.dev.synchronize();
        crate::device::trim_pool(&self.dev.ctx);
    }
}

/// Runs `untiled`, a VAE pass over the whole picture, or when it would not fit the GPU's memory, `tiled` with the
/// first of `tiles` (tile sizes, largest first) that would, and each smaller one after it that finds the memory full.
/// `need` estimates what the pass takes, whole (None) or in a tile, so a pass that cannot fit is not tried; one the
/// estimate lets through that finds the memory full anyway is tiled all the same. Models kept on the GPU stay there:
/// tiles give what a whole pass does, while a model sent off would be loaded again by the next job (a 12 GB card's
/// decode tiles beside the 9.4 GB diffusion model it samples with). Only a pass whose smallest tiles find the memory
/// full is the executor's to answer (it sends them off and runs the node again). The result, and the tiles it took if
/// it tiled.
fn untiled_or_tiled<T>(
    mem: &dyn Memory,
    need: impl Fn(Option<usize>) -> u64,
    untiled: impl FnOnce() -> Result<T>,
    tiles: &[usize],
    mut tiled: impl FnMut(usize) -> Result<T>,
) -> Result<(T, Option<usize>)> {
    let mb = |b: u64| b >> 20;
    let (whole, available) = (need(None), mem.available());
    let mut full = if whole > available {
        format!(
            "a whole pass needs about {} MB, {} MB are free",
            mb(whole),
            mb(available)
        )
    } else {
        let t0 = std::time::Instant::now();
        match untiled() {
            Err(Error::OutOfMemory(m)) => format!("{m}, {} ms in", t0.elapsed().as_millis()),
            r => return r.map(|v| (v, None)),
        }
    };
    mem.free();
    let available = mem.available();
    let first = tiles
        .iter()
        .position(|&t| need(Some(t)) <= available)
        .unwrap_or(tiles.len().saturating_sub(1));
    for &t in &tiles[first..] {
        crate::elog!("pixelago-server: the GPU's memory is too full for a whole VAE pass ({full}): in tiles of {t}");
        match tiled(t) {
            Err(Error::OutOfMemory(m)) => {
                full = m;
                mem.free();
            }
            r => return r.map(|v| (v, Some(t))),
        }
    }
    Err(Error::OutOfMemory(full))
}

/// The tiles a Decode falls back to when the whole pass does not fit, in latent cells, largest first (smaller ones for
/// a card too full for the larger); and an Encode image's, in pixels. Tiled passes give what whole ones do.
const DECODE_TILES: [usize; 4] = [64, 48, 32, 16];
const ENCODE_TILES: [usize; 3] = [512, 256, 128];

/// Decode (tiled)'s tile size in latent cells of `k` pixels, from its input in pixels.
fn decode_tile(tile: i64, k: usize) -> usize {
    tile.max(0) as usize / k
}

/// A tiled pass's progress, a tile a step, as node `id`'s.
fn tile_progress(ev: &mut dyn FnMut(Event), id: u32) -> impl FnMut(usize, usize) + '_ {
    move |done, of| {
        ev(Event::Progress {
            node: id,
            step: done as u32,
            of: of as u32,
        })
    }
}

/// Tells the person how a Decode or Encode image (`what`) was tiled, where that matters to them (`tile_notice`), and
/// logs tiles that were not exact for want of the computer's memory.
fn tiled_notice(
    ev: &mut dyn FnMut(Event),
    id: u32,
    what: &str,
    tiled: Option<usize>,
    k: usize,
    tiling: Option<Tiling>,
) {
    if tiling == Some(Tiling::NearExact) {
        crate::elog!(
            "pixelago-server: node {id}: free memory (RAM) was short, so the tiles' working data was kept at half \
             precision (no visible difference)"
        );
    }
    if let Some(text) = tile_notice(what, tiled.map(|t| t * k), tiling) {
        ev(Event::Notice { node: id, text });
    }
}

/// What a node says of its tiles: that it ran in tiles (of `tiled` pixels) because the whole did not fit the GPU's
/// memory, and that seams may show (`tiling`, as the VAE's last tiled pass took it) when the computer's memory was too
/// short for any but blended ones. Nothing of a tiled node's exact tiles, nor of near-exact ones: a step of 255 at
/// most from exact is nothing to act on.
fn tile_notice(what: &str, tiled: Option<usize>, tiling: Option<Tiling>) -> Option<String> {
    const SEAMS: &str = "Not enough free RAM, so faint seams may show in the image. Closing other programs may help.";
    let seams = tiling == Some(Tiling::Blended);
    match tiled {
        Some(px) => {
            let done =
                format!("Too large to {what} whole in the GPU's memory, so it was done in tiles of {px} pixels.");
            Some(if seams { format!("{done} {SEAMS}") } else { done })
        }
        None => seams.then(|| SEAMS.to_string()),
    }
}

/// A VAE that Encode image's nodes encode with: FLUX.1's or FLUX.2's, or Wan 2.1's or Qwen-Image 2.1's.
enum ImageVae {
    Flux(Arc<Flux2Vae>),
    Wan(Arc<crate::models::wan::vae::Vae>),
}

impl ImageVae {
    /// The VAE on a wire, if it has an encoder's nodes.
    fn of(v: Option<&Value>) -> Option<ImageVae> {
        match v {
            Some(Value::Flux2Vae(m) | Value::Flux1Vae(m)) => Some(ImageVae::Flux(m.clone())),
            Some(Value::WanVae(m)) => Some(ImageVae::Wan(m.clone())),
            _ => None,
        }
    }

    /// Pixels a latent cell covers along a side.
    fn downscale(&self) -> usize {
        match self {
            ImageVae::Flux(v) => v.downscale(),
            ImageVae::Wan(v) => v.downscale(),
        }
    }

    /// The GPU memory a whole encode of `h` x `w` pixels takes, in bytes.
    fn encode_bytes(&self, h: usize, w: usize) -> u64 {
        match self {
            ImageVae::Flux(v) => v.encode_bytes(h, w),
            ImageVae::Wan(v) => v.encode_bytes(h, w),
        }
    }

    /// A picture (interleaved F32 RGB in -1..1, sides multiples of `downscale`) to its latent as the model takes it.
    fn encode(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Result<Tensor> {
        match self {
            ImageVae::Flux(v) => v.encode_f32(e, px, w, h),
            ImageVae::Wan(v) => v.encode_rgb(e, px, w, h),
        }
    }

    /// The tiling the VAE's last tiled pass took.
    fn tiling(&self) -> Option<Tiling> {
        match self {
            ImageVae::Flux(v) => v.tiling(),
            ImageVae::Wan(v) => v.tiling(),
        }
    }

    /// `encode` in tiles of `tile` pixels.
    fn encode_tiled(
        &self,
        e: &Engine,
        px: &[f32],
        w: usize,
        h: usize,
        tile: usize,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Tensor> {
        match self {
            ImageVae::Flux(v) => v.encode_tiled_f32(e, px, w, h, tile, progress),
            ImageVae::Wan(v) => v.encode_tiled_rgb(e, px, w, h, tile, progress),
        }
    }
}

/// A picture (interleaved 8-bit RGB, `w` x `h`) cropped to the centre to multiples of `cell` pixels, as a VAE takes
/// it (interleaved F32 in -1..1), with its new width and height.
fn vae_pixels(rgb: &[u8], w: usize, h: usize, cell: usize) -> Result<(Vec<f32>, usize, usize)> {
    let (rgb, w, h) = crate::models::tiles::crop_to_cells(rgb, w, h, cell)?;
    Ok((rgb.iter().map(|&v| v as f32 / 255.0 * 2.0 - 1.0).collect(), w, h))
}

/// Upscale image's method `i`.
fn image_method(i: u32) -> crate::scale::Method {
    crate::scale::IMAGE_METHODS[(i as usize).min(crate::scale::IMAGE_METHODS.len() - 1)].1
}

/// Upscale latent's method `i`.
fn latent_method(i: u32) -> crate::scale::Method {
    crate::scale::LATENT_METHODS[(i as usize).min(crate::scale::LATENT_METHODS.len() - 1)].1
}

/// The pixels a cell of the latent node `kind`'s family covers along a side (16 for FLUX.2's latents and Qwen-Image
/// 2.1's, 8 for FLUX.1's and Wan 2.1's).
fn latent_cell(kind: &str) -> usize {
    match crate::nodes::family(kind) {
        Some(crate::formats::FLUX2 | crate::formats::QI21) => 16,
        _ => 8,
    }
}

/// A picture (and its alpha) scaled to `ow` x `oh` by `method`, cut to that shape first with `crop`.
#[allow(clippy::too_many_arguments)]
fn scaled_image(
    rgb: &[u8],
    alpha: Option<&[u8]>,
    w: usize,
    h: usize,
    ow: usize,
    oh: usize,
    method: crate::scale::Method,
    crop: bool,
) -> Value {
    let (mut rgb, mut alpha, mut w, mut h) = (rgb.to_vec(), alpha.map(<[u8]>::to_vec), w, h);
    if crop {
        let (x, y, cw, ch) = crate::scale::centre_crop(w, h, ow, oh);
        let t = crate::models::tiles::Tile { y, x, h: ch, w: cw };
        rgb = crate::models::tiles::crop_rgb(&rgb, w, t);
        alpha = alpha.map(|a| {
            crate::models::tiles::crop(&a.iter().map(|&v| v as f32).collect::<Vec<_>>(), 1, h, w, t)
                .iter()
                .map(|&v| v as u8)
                .collect()
        });
        (w, h) = (cw, ch);
    }
    let rgb = crate::scale::bytes(&rgb, 3, w, h, ow, oh, method);
    let alpha = alpha.map(|a| crate::scale::bytes(&a, 1, w, h, ow, oh, method));
    image_alpha(rgb, alpha, ow as u32, oh as u32)
}

/// A picture on a wire.
/// A latent without a mask, as a value.
fn latent(t: Tensor) -> Value {
    Value::Latent(t.into())
}

fn image(rgb: Vec<u8>, w: u32, h: u32) -> Value {
    image_alpha(rgb, None, w, h)
}

/// A picture on a wire, with its alpha if it has one.
fn image_alpha(rgb: Vec<u8>, alpha: Option<Vec<u8>>, w: u32, h: u32) -> Value {
    Value::Image {
        rgb: Arc::new(rgb),
        alpha: alpha.map(Arc::new),
        w,
        h,
    }
}

/// A sampler's step `k` of `of`: its progress and its preview (if any) told, and an interruption if the job is stopped.
fn step(
    ev: &mut dyn FnMut(Event),
    id: u32,
    stop: &AtomicBool,
    k: usize,
    of: usize,
    p: Option<moss::sampler::Preview>,
) -> Result<()> {
    ev(Event::Progress {
        node: id,
        step: k as u32,
        of: of as u32,
    });
    if let Some(p) = p {
        ev(Event::Preview {
            node: id,
            step: k as u32,
            w: p.w,
            h: p.h,
            rgb: p.rgb,
        });
    }
    if stop.load(Ordering::Relaxed) {
        Err(Error::Interrupted)
    } else {
        Ok(())
    }
}

impl Node<'_> {
    /// Runs the node as `op`. `saved`: the count Save image numbers its files by.
    pub fn run(&mut self, op: Op, saved: &mut u32) -> Result<Vec<Value>> {
        match op {
            // the loaders, resolved by their files' families (graph_core::resolve)
            Op::LoadTextEncoderQwen35 => self.load_language_model(),
            Op::GenerateText => self.generate_text(),
            Op::ReplaceText => self.replace_text(),
            Op::JsonField => self.json_field(),
            Op::ShowText => self.show_text(),
            Op::LoadTextEncoderMinimax => self.load_minimax_text_encoder(),
            Op::LoadDiffusionModelMinimax => self.load_minimax_diffusion(),
            Op::LoadVAEMinimax => self.load_minimax_vae(),
            Op::LoadTextEncoderMoss => self.load_moss_text_encoder(),
            Op::LoadDiffusionModelMoss => self.load_moss_diffusion(),
            Op::LoadVAEFLUX2 => self.load_flux2_vae(),
            Op::LoadTextEncoderFLUX2Klein => self.load_qwen3_text_encoder(),
            Op::LoadDiffusionModelZimage => self.load_zimage_diffusion(),
            Op::LoadVAEFLUX1 => self.load_flux1_vae(),
            Op::EncodeTextZimage => self.encode_text_zimage(),
            Op::EmptyLatentZimage => self.empty_latent_zimage(),
            Op::SampleZimage => self.sample_zimage(),
            Op::EncodeImageFLUX1 => self.encode_image_flux1(),
            Op::DecodeFLUX1 => self.decode_flux1(),
            Op::LoadDiffusionModelFLUX2Klein => self.load_klein_diffusion(),
            Op::EncodeTextFLUX2Klein => self.encode_text_klein(),
            Op::EncodeEditFLUX2Klein => self.encode_edit_klein(),
            Op::EmptyLatentFLUX2Klein => self.empty_latent_klein(),
            Op::SampleFLUX2Klein => self.sample_klein(),
            Op::EncodeTextMinimax => self.encode_text_minimax(),
            Op::LoraMinimaxVideo => self.lora_minimax_video(),
            Op::EncodeVideoMinimax => self.encode_video_minimax(),
            Op::EncodeH3References => self.encode_h3_references(),
            Op::EmptyLatentMinimax => self.empty_latent_minimax(),
            Op::SampleMinimax => self.sample_minimax(),
            Op::DecodeMinimax => self.decode_minimax(),
            Op::LoadVAEMinimaxVideo => self.load_minimax_video_vae(),
            Op::LoadVAEMinimaxAudio => self.load_minimax_audio_vae(),
            Op::EmptyVideoLatentMinimax => self.empty_video_latent_minimax(),
            Op::SampleMinimaxVideo => self.sample_minimax_video(),
            Op::DecodeVideoMinimax => self.decode_video_minimax(),
            Op::LoadDiffusionModelLtx => self.load_ltx(),
            Op::LoadTextEncoderLtx => self.load_ltx_text_encoder(),
            Op::LoadVAELtx => self.load_ltx_video_vae(),
            Op::LoadVAELtxAudio => self.load_ltx_audio_vae(),
            Op::LoadLatentUpscalerLtx => self.load_ltx_latent_upscaler(),
            Op::LoadLatentUpscalerMinimax => self.load_minimax_latent_upscaler(),
            Op::LoraLtx => self.lora_ltx(),
            Op::EmptyVideoLatentLtx => self.empty_video_latent_ltx(),
            Op::SuggestLength => self.suggest_length(),
            Op::EncodeVideoLtx => self.encode_video_ltx(),
            Op::FrameGuideLtx => self.frame_guide_ltx(),
            Op::FrameGuideMinimax => self.frame_guide_minimax(),
            Op::SampleLtx => self.sample_ltx(),
            Op::UpscaleVideoLatentLtx => self.upscale_video_latent_ltx(),
            Op::UpscaleVideoLatentMinimax => self.upscale_video_latent_minimax(),
            Op::DecodeVideoLtx => self.decode_video_ltx(),
            Op::SaveImage => self.save_image(saved),
            Op::CompareImages => self.compare_images(),
            Op::GetVideoFrame => self.get_video_frame(),
            Op::SaveVideo => self.save_video(saved),
            Op::CropImage => self.crop_image(),
            Op::PadImage => self.pad_image(),
            Op::GetVideoAudio => self.get_video_audio(),
            Op::SaveAudio => self.save_audio(saved),
            Op::SaveText => self.save_text(saved),
            Op::EncodeTextMoss => self.encode_text_moss(),
            Op::EmptyLatentMoss => self.empty_latent_moss(),
            Op::SampleMoss => self.sample_moss(),
            Op::EncodeEditMoss => self.encode_edit_moss(),
            Op::LoadImage => self.load_image(),
            Op::LoadAudio => self.load_audio(),
            Op::LoadVideo => self.load_video(),
            Op::ControlMOSS => self.control_moss(),
            Op::LoraFLUX2Klein => self.lora_klein(),
            Op::LoraZimage => self.lora_zimage(),
            Op::Attention => self.attention(),
            Op::LoraMoss => self.lora_moss(),
            Op::EncodeImageFLUX2 => self.encode_image_flux2(),
            Op::DecodeFLUX2 => self.decode_flux2(),
            Op::LoadTextEncoderKrea2 => self.load_krea2_text_encoder(),
            Op::LoadDiffusionModelKrea2 => self.load_krea2_diffusion(),
            Op::EncodeTextKrea2 => self.encode_text_krea2(),
            Op::EmptyLatentKrea2 => self.empty_latent_krea2(),
            Op::SampleKrea2 => self.sample_krea2(),
            Op::LoadVAEWan21 => self.load_wan_vae(),
            Op::DecodeWan21 => self.decode_wan(),
            Op::LoraKrea2 => self.lora_krea2(),
            Op::EncodeEditKrea2 => self.encode_edit_krea2(),
            Op::LoadTextEncoderQi21 => self.load_qi21_text_encoder(),
            Op::LoadDiffusionModelQi21 => self.load_qi21_diffusion(),
            Op::EncodeTextQi21 => self.encode_text_qi21(),
            Op::EmptyLatentQi21 => self.empty_latent_qi21(),
            Op::SampleQi21 => self.sample_qi21(),
            Op::LoadVAEQi21 => self.load_wan_vae(),
            Op::DecodeQi21 => self.decode_wan(),
            Op::EncodeEditQi21 => self.encode_edit_qi21(),
            Op::LoraQi21 => self.lora_qi21(),
            Op::LoraIdeogram => self.lora_ideogram(),
            Op::DecodeTiledFLUX2 => self.decode_tiled_flux2(),
            Op::DecodeTiledFLUX1 => self.decode_tiled_flux1(),
            Op::DecodeTiledWan => self.decode_tiled_wan(),
            Op::EncodeImageTiledFLUX2 => self.encode_image_tiled_flux2(),
            Op::EncodeImageTiledFLUX1 => self.encode_image_tiled_flux1(),
            Op::SetLatentNoiseMask => self.set_latent_noise_mask(),
            Op::EncodeImageInpaint => self.encode_image_inpaint(),
            Op::UpscaleImage => self.upscale_image(),
            Op::UpscaleImageBy => self.upscale_image_by(),
            Op::UpscaleLatent => self.upscale_latent(),
            Op::UpscaleLatentBy => self.upscale_latent_by(),
            Op::EncodeImageWan => self.encode_image_wan(),
            Op::EncodeImageTiledWan => self.encode_image_tiled_wan(),
            Op::LoadDiffusionModelSeedVR2 => self.load_seedvr2_diffusion(),
            Op::LoadVAESeedVR2 => self.load_seedvr2_vae(),
            Op::DecodeSeedVR2 => self.decode_seedvr2(),
            Op::DecodeTiledSeedVR2 => self.decode_tiled_seedvr2(),
            Op::EncodeImageSeedVR2 => self.encode_image_seedvr2(),
            Op::EncodeImageTiledSeedVR2 => self.encode_image_tiled_seedvr2(),
            Op::SampleSeedVR2 => self.sample_seedvr2(),
            Op::SeedVR2Conditioning => self.seedvr2_conditioning(),
            Op::SeedVR2Preprocess => self.seedvr2_preprocess(),
            Op::IdeogramMagicPrompt => self.ideogram_magic_prompt(),
            Op::SeedVR2PostProcess => self.seedvr2_post_process(),
            Op::PreserveUnchanged => self.preserve_unchanged(),
            Op::LoadTextEncoderIdeogram => self.load_qi21_text_encoder(),
            Op::LoadDiffusionModelIdeogram => self.load_ideogram_diffusion(),
            Op::EncodeTextIdeogram => self.encode_text_ideogram(),
            Op::EncodeEditIdeogram => self.encode_edit_ideogram(),
            Op::EmptyLatentIdeogram => self.empty_latent_ideogram(),
            Op::SampleIdeogram => self.sample_ideogram(),
        }
    }

    /// The file input `name` names in the models folder.
    fn model_file(&self, name: &str) -> Result<std::path::PathBuf> {
        self.cfg.models_dir.stamped_file(&self.a.text(name)?)
    }

    // ---- text ----

    fn load_language_model(&mut self) -> Result<Vec<Value>> {
        let path = self.model_file("file")?;
        Ok(vec![Value::LanguageModel(Arc::new(LanguageModel::load(
            self.e, &path,
        )?))])
    }

    fn generate_text(&mut self) -> Result<Vec<Value>> {
        /// Restarts at most (the restart option).
        const RESTARTS: usize = 3;
        let a = &self.a;
        let Some(Value::LanguageModel(m)) = a.wire("language_model")? else {
            return Err(bad("Generate text: no language model".into()));
        };
        let max = a.num("max_tokens")? as usize;
        // the pictures, through the model's vision tower at their own size (the colours only)
        let mut pictures = Vec::new();
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                let px: Vec<f32> = rgb.iter().map(|v| *v as f32 / 255.0).collect();
                let seen = m
                    .vision(self.e)?
                    .see(self.e, &px, *w as usize, *h as usize, &mut |_, _| Ok(()))?;
                pictures.push(crate::models::qwen35::generate::Picture {
                    tokens: seen.tokens,
                    grid: seen.grid,
                    key: Some(crate::models::qwen35::generate::picture_key(*w, *h, rgb)),
                });
            }
        }
        let mut req = crate::models::qwen35::generate::Request {
            system: a.text_or("system")?,
            prompt: a.text_or("prompt")?,
            pictures,
            thinking: a.choice("thinking")? == 1,
            max_tokens: max,
            sampling: crate::models::qwen35::generate::Sampling {
                greedy: a.choice("sampling")? == 0,
                temperature: a.num("temperature")? as f32 / 100.0,
                top_k: a.num("top_k")? as usize,
                top_p: a.num("top_p")? as f32 / 100.0,
                min_p: a.num("min_p")? as f32 / 100.0,
                presence: a.num("presence_penalty")? as f32 / 100.0,
                seed: a.num("seed")? as u64,
            },
            json_guard: a.choice("answer")? == 1,
            speculate: true,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        // (a generation that crawls, as one on a machine that must read the model from its disk each token, is said to
        // be slow once, from its first tokens' pace: a person waiting would otherwise think it hung)
        // (restart: an answer that breaks its line, which a prompt expander's must not, starts again with the next
        // seed, at most RESTARTS times; the last runs as it goes. Without thinking: a thinking model's reasoning
        // breaks lines)
        let restart = a.choice("restart")? == 1 && !req.thinking;
        let mut t4 = None;
        let mut warned = false;
        let seed = req.sampling.seed;
        let mut attempt = 0;
        let g = loop {
            let last = !restart || attempt == RESTARTS;
            req.sampling.seed = seed.wrapping_add(attempt as u64);
            let (mut begun, mut broke) = (false, false);
            let g = crate::models::qwen35::generate::generate(self.e, &m.lm, &m.chat, &req, |k, out| {
                // (a line break after the answer's first text, or in the token that starts it)
                if !last {
                    let s = m.chat.token_text(out[k - 1]);
                    if let Some(i) = s.find('\n')
                        && (begun || !s[..i].trim().is_empty())
                    {
                        broke = true;
                        return false;
                    }
                    begun |= !s.trim().is_empty();
                }
                if k == 4 {
                    t4 = Some(std::time::Instant::now());
                }
                if k == 12
                    && !warned
                    && let Some(t) = t4
                {
                    let each = t.elapsed().as_secs_f64() / 8.0;
                    if each > SLOW_TOKEN_S {
                        warned = true;
                        let minutes = (each * TYPICAL_TOKENS as f64 / 60.0).ceil();
                        ev(Event::Notice {
                            node: id,
                            text: format!(
                                "Generating slowly: {each:.1} s a token. The language model does not fit this machine's GPU and free memory together, so each token reads much of it again (from the disk when memory is short). An expansion of about 1,000 tokens takes about {minutes:.0} minutes."
                            ),
                        });
                    }
                }
                // (a progress event every 16 tokens)
                if k % 16 == 0 {
                    ev(Event::Progress {
                        node: id,
                        step: k as u32,
                        of: max as u32,
                    });
                }
                !stop.load(Ordering::Relaxed)
            })?;
            if stop.load(Ordering::Relaxed) {
                return Err(Error::Interrupted);
            }
            if !broke {
                break g;
            }
            attempt += 1;
            ev(Event::Notice {
                node: id,
                text: format!(
                    "Generating again with seed {}: the answer broke its line, as one that second-guesses itself does (attempt {} of {}).",
                    seed.wrapping_add(attempt as u64),
                    attempt + 1,
                    RESTARTS + 1
                ),
            });
        };
        Ok(vec![Value::Text(Arc::new(g.answer)), Value::Text(Arc::new(g.thinking))])
    }

    /// Ideogram 4.6's magic prompt (models::ideogram::magic): its caption and the brief it wrote first.
    fn ideogram_magic_prompt(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let Some(Value::KleinTextEncoder(te)) = a.wire("text_encoder")? else {
            return Err(bad("Magic prompt: no text encoder".into()));
        };
        let request = a.text_or("prompt")?;
        if request.trim().is_empty() {
            return Err(bad("Magic prompt: no request".into()));
        }
        let size = match a.wire("latent")? {
            Some(Value::Latent(l)) => {
                let d = &l.t.shape.0;
                (d.len() >= 2).then(|| (d[d.len() - 1], d[d.len() - 2]))
            }
            _ => None,
        };
        let max = a.num("max_tokens")? as usize;
        let s = crate::models::ideogram::magic::sampling(a.num("seed")? as u64);
        // an edit's references, in 0..1 (the colours only)
        let mut pics: Vec<(Vec<f32>, usize, usize)> = Vec::new();
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                pics.push((
                    rgb.iter().map(|v| *v as f32 / 255.0).collect(),
                    *w as usize,
                    *h as usize,
                ));
            }
        }
        let resident = te.resident();
        // (PIXELAGO_GEN_PROFILE: the node's own parts timed, each waiting for the GPU and the weight store)
        let prof = std::env::var_os("PIXELAGO_GEN_PROFILE").is_some();
        let mut t = std::time::Instant::now();
        let mut lap = |what: &str| {
            if prof {
                let _ = self.e.weights.ready();
                let _ = self.e.dev.synchronize();
                crate::elog!(
                    "magic prompt profile: {what} {:.0} ms ({})",
                    t.elapsed().as_secs_f64() * 1e3,
                    crate::weights::fetch_times()
                );
                t = std::time::Instant::now();
            }
        };
        lap("before the LoRA (the encoder's own fetches)");
        let mut lora = crate::models::qwen3::generate::Lora::load(self.e, self.model_file("lora")?, te)?;
        lap("LoRA loaded");
        lora.merge(self.e, te)?;
        let kept = lora.hold(self.e, te)?;
        lap("head and LoRA held");
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        let mut progress = |k: usize, n: usize, answers: usize| {
            // (progress through the answers, each counted against its most)
            if n.is_multiple_of(16) {
                ev(Event::Progress {
                    node: id,
                    step: (k * max + n) as u32,
                    of: (answers * max) as u32,
                });
            }
            !stop.load(Ordering::Relaxed)
        };
        let out = if pics.is_empty() {
            crate::models::ideogram::magic::expand(self.e, te, &lora, &request, size, &s, max, |k, n| progress(k, n, 2))
        } else {
            let refs: Vec<(&[f32], usize, usize)> = pics.iter().map(|(p, w, h)| (p.as_slice(), *w, *h)).collect();
            crate::models::ideogram::magic::edit(self.e, te, &lora, &request, &refs, &s, max, |n| progress(0, n, 1))
                .map(|c| (String::new(), c))
        };
        lap("generations");
        drop(kept);
        lora.free(self.e)?;
        drop(pics);
        // (a generation with no room beside the resident encoder let go of its residency: it goes back on the GPU
        // now that the LoRA and the generation's memory are freed, or streams if it no longer fits)
        if resident && !te.resident() {
            crate::device::trim_pool(&self.e.dev.ctx);
            if let Err(err) = te.make_resident(self.e) {
                crate::elog!("pixelago-server: the text encoder streams from now on ({err})");
            }
        }
        lap("LoRA freed (and the encoder resident again)");
        if stop.load(Ordering::Relaxed) {
            return Err(Error::Interrupted);
        }
        let (brief, caption) = out?;
        Ok(vec![Value::Text(Arc::new(caption)), Value::Text(Arc::new(brief))])
    }

    fn replace_text(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (t, find, rep) = (a.text_or("text")?, a.text("find")?, a.text_or("replace")?);
        let out = if find.is_empty() { t } else { t.replace(&find, &rep) };
        Ok(vec![Value::Text(Arc::new(out))])
    }

    fn json_field(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Text(t)) = self.a.wire("json")? else {
            return Err(bad("Read JSON field: no text".into()));
        };
        let key = self.a.text("key")?;
        let v: serde_json::Value = serde_json::from_str(t.trim())
            .map_err(|err| bad(format!("Read JSON field: the text is not JSON ({err}): {}", preview(t))))?;
        let f = v
            .get(&key)
            .ok_or_else(|| bad(format!("Read JSON field: no field {key} in {}", preview(t))))?;
        let out = match f {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        Ok(vec![Value::Text(Arc::new(out))])
    }

    fn show_text(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Text(t)) = self.a.wire("text")? else {
            return Err(bad("Show text: no text".into()));
        };
        (self.ev)(Event::Text {
            node: self.id,
            text: t.as_ref().clone(),
        });
        Ok(vec![])
    }

    fn save_text(&mut self, saved: &mut u32) -> Result<Vec<Value>> {
        let Some(Value::Text(t)) = self.a.wire("text")? else {
            return Err(bad("Save text: no text".into()));
        };
        let t = t.clone();
        let prefix = self.a.text("filename_prefix")?;
        let path = self.next_file("Save text", &prefix, "txt", saved)?;
        std::fs::write(&path, t.as_bytes())?;
        (self.ev)(Event::Text {
            node: self.id,
            text: t.as_ref().clone(),
        });
        (self.ev)(Event::File {
            node: self.id,
            path,
            size: t.len() as u64,
        });
        Ok(vec![])
    }

    // ---- loaders ----

    fn load_minimax_text_encoder(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::TextEncoder(Arc::new(TextEncoder::load_as(
            self.e,
            self.model_file("file")?,
            Residency::Park,
        )?))])
    }

    fn load_minimax_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::Diffusion(Arc::new(Sampler::load_as(
            self.e,
            self.model_file("file")?,
            Residency::Park,
            Residency::Park,
        )?))])
    }

    fn load_minimax_vae(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::Vae(Arc::new(Vae::load_as(
            self.e,
            self.model_file("file")?,
            Residency::Park,
        )?))])
    }

    fn load_moss_text_encoder(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::MossTextEncoder(Arc::new(moss::te::TextEncoder::load_as(
            self.e,
            self.model_file("file")?,
            Source::Qwen35,
            Residency::Park,
        )?))])
    }

    fn load_moss_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::MossDiffusion(Arc::new(moss::dit::Dit::load_as(
            self.e,
            self.model_file("file")?,
            Residency::Park,
        )?))])
    }

    fn load_flux2_vae(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::Flux2Vae(Arc::new(Flux2Vae::load_as(
            self.e,
            self.model_file("file")?,
            false,
            Residency::Park,
        )?))])
    }

    /// FLUX.2 Klein's text encoder (Qwen3 8B), or Qwen3 4B (Klein 4B's and Z-Image's)
    fn load_qwen3_text_encoder(&mut self) -> Result<Vec<Value>> {
        use crate::models::qwen3::te::{TextEncoder as Qwen3, Use};
        // Qwen3 4B serves Klein 4B and Z-Image: the layers both read
        let layers = if self.a.kind.name == "LoadTextEncoder·Qwen3 4B" {
            Use::Klein.layers().max(Use::ZImage.layers())
        } else {
            Use::Klein.layers()
        };
        Ok(vec![Value::KleinTextEncoder(Arc::new(Qwen3::load_as(
            self.e,
            self.model_file("file")?,
            Source::Qwen3,
            Residency::Park,
            layers,
        )?))])
    }

    fn load_zimage_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::ZImageDiffusion(Arc::new(
            crate::models::zimage::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn load_flux1_vae(&mut self) -> Result<Vec<Value>> {
        // (its convolutions in TF32: faster than F32)
        let vae = Flux2Vae::load_as(self.e, self.model_file("file")?, true, Residency::Park)?;
        if !vae.is_flux1() {
            return Err(bad("Load VAE: not the FLUX.1 VAE".into()));
        }
        Ok(vec![Value::Flux1Vae(Arc::new(vae))])
    }

    fn load_klein_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::KleinDiffusion(Arc::new(
            crate::models::flux2::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn load_image(&mut self) -> Result<Vec<Value>> {
        let name = self.a.text("image")?;
        let path = self.cfg.input_dir.stamped_file(&name)?;
        let bytes = std::fs::read(&path).map_err(|err| bad(format!("LoadImage: {}: {err}", path.display())))?;
        let (rgb, alpha, w, h) = crate::picture::read_named(&name, &bytes)?;
        let mask = Mask::from_alpha(alpha.as_deref(), w as usize, h as usize);
        Ok(vec![image_alpha(rgb, alpha, w, h), Value::Mask(Arc::new(mask))])
    }

    fn load_audio(&mut self) -> Result<Vec<Value>> {
        let name = self.a.text("sound")?;
        let path = self.cfg.input_dir.stamped_file(&name)?;
        let bad = |why: String| bad(format!("Load audio: {}: {why}", path.display()));
        let sound = crate::sound::read(&path).map_err(|err| bad(err.why()))?;
        self.show_sound(&sound);
        Ok(vec![Value::Audio(Arc::new(sound))])
    }

    /// Says on the node what a sound is.
    fn show_sound(&mut self, sound: &crate::video::Audio) {
        (self.ev)(Event::Text {
            node: self.id,
            text: format!(
                "{:.1} seconds, {} Hz, {}",
                sound.channels[0].len() as f64 / sound.rate as f64,
                sound.rate,
                match sound.channels.len() {
                    1 => "one channel".to_string(),
                    n => format!("{n} channels"),
                }
            ),
        });
    }

    fn load_video(&mut self) -> Result<Vec<Value>> {
        let name = self.a.text("video")?;
        let path = self.cfg.input_dir.stamped_file(&name)?;
        let start = self.a.num("start")? as f64 / 10.0;
        let length = Some(self.a.num("length")? as f64 / 10.0).filter(|l| *l > 0.0);
        let sound = self.a.choice("sound")? == 0;
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        let l = crate::video::load(self.e, &path, start, length, sound, &mut |k, of| {
            step(ev, id, stop, k, of, None)
        })?;
        let v = &l.video;
        let (w, h) = v.frames.size();
        let fps = format!("{:.3}", v.fps());
        (self.ev)(Event::Text {
            node: self.id,
            text: format!(
                "{w} x {h}, {} frames, {:.1} seconds at {} a second{}",
                v.frames.len(),
                v.frames.len() as f64 / v.fps(),
                fps.trim_end_matches('0').trim_end_matches('.'),
                if v.audio.is_some() { ", with sound" } else { "" }
            ),
        });
        let mut notes = Vec::new();
        if l.damaged > 0 {
            notes.push(format!(
                "{} of the video's frames are damaged. The frame before is shown in the place of each.",
                l.damaged
            ));
        }
        if let Some(why) = &l.no_sound {
            notes.push(format!("The video's sound is left out: {why}."));
        }
        for text in notes {
            (self.ev)(Event::Notice { node: self.id, text });
        }
        Ok(vec![Value::Video(l.video)])
    }

    // ---- inpainting ----

    fn set_latent_noise_mask(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Latent(lat)), Some(Value::Mask(m))) = (self.a.wire("latent")?, self.a.wire("mask")?) else {
            return Err(bad("Set latent noise mask: missing inputs".into()));
        };
        Ok(vec![Value::Latent(Latent {
            t: lat.t.clone(),
            mask: Some(m.clone()),
        })])
    }

    /// Encode image for inpaint: the picture and its mask cropped to the centre to multiples of the latent's cell,
    /// the pixels under the mask greyed out and encoded, and the mask grown and given to the latent.
    fn encode_image_inpaint(&mut self) -> Result<Vec<Value>> {
        let (Some(vae), Some(Value::Image { rgb, w, h, .. }), Some(Value::Mask(m))) = (
            ImageVae::of(self.a.wire("vae")?),
            self.a.wire("image")?,
            self.a.wire("mask")?,
        ) else {
            return Err(bad("Encode image for inpaint: missing inputs".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        let cell = vae.downscale();
        let (cw, ch) = (w / cell * cell, h / cell * cell);
        if cw == 0 || ch == 0 {
            return Err(bad(format!(
                "Encode image for inpaint: the image is {w} x {h}, smaller than {cell} x {cell}"
            )));
        }
        let t = crate::models::tiles::Tile {
            y: (h % cell) / 2,
            x: (w % cell) / 2,
            h: ch,
            w: cw,
        };
        let m = m.resized(w, h).crop(t.x, t.y, cw, ch);
        let px = crate::mask::greyed(&crate::models::tiles::crop_rgb(rgb, w, t), &m);
        let grown = m.grown(self.a.num("grow_mask_by")? as usize);
        Ok(vec![Value::Latent(Latent {
            t: self.encode_px(&vae, &px, cw, ch)?,
            mask: Some(Arc::new(grown)),
        })])
    }

    /// Encode image with a Wan 2.1 or Qwen-Image 2.1 VAE: the picture cropped to the centre to multiples of the
    /// latent's cell and encoded, whole or (when the GPU's memory is short) in tiles.
    fn encode_image_wan(&mut self) -> Result<Vec<Value>> {
        let (Some(vae), Some(Value::Image { rgb, w, h, .. })) =
            (ImageVae::of(self.a.wire("vae")?), self.a.wire("image")?)
        else {
            return Err(bad("Encode image: missing inputs".into()));
        };
        let (px, w, h) = vae_pixels(rgb, *w as usize, *h as usize, vae.downscale())?;
        Ok(vec![latent(self.encode_px(&vae, &px, w, h)?)])
    }

    fn encode_image_tiled_wan(&mut self) -> Result<Vec<Value>> {
        let (Some(vae), Some(Value::Image { rgb, w, h, .. })) =
            (ImageVae::of(self.a.wire("vae")?), self.a.wire("image")?)
        else {
            return Err(bad("Encode image (tiled): missing inputs".into()));
        };
        let (px, w, h) = vae_pixels(rgb, *w as usize, *h as usize, vae.downscale())?;
        let tile = self.a.num("tile_size")? as usize;
        let lat = vae.encode_tiled(self.e, &px, w, h, tile, &mut tile_progress(self.ev, self.id))?;
        tiled_notice(self.ev, self.id, "encode", None, 1, vae.tiling());
        Ok(vec![latent(lat)])
    }

    /// A picture given as the VAE takes it (interleaved F32 RGB in -1..1, sides multiples of its cell) encoded to its
    /// latent, whole or, when that would not fit the GPU's memory, in tiles of 512 pixels (smaller ones on a card too
    /// full for those).
    fn encode_px(&mut self, vae: &ImageVae, px: &[f32], w: usize, h: usize) -> Result<Tensor> {
        let (e, id) = (self.e, self.id);
        let ev = &mut *self.ev;
        let (lat, tiled) = untiled_or_tiled(
            e,
            |t| match t {
                None => vae.encode_bytes(h, w),
                Some(tile) => vae.encode_bytes(tile, tile),
            },
            || vae.encode(e, px, w, h),
            &ENCODE_TILES,
            |tile| vae.encode_tiled(e, px, w, h, tile, &mut tile_progress(ev, id)),
        )?;
        tiled_notice(self.ev, id, "encode", tiled, 1, vae.tiling());
        Ok(lat)
    }

    // ---- scaling ----

    /// Upscale image: to a width and height (a side of 0 following the other's scale), cut to that shape first or
    /// stretched to it.
    /// The mask wired in at the image's size, or one of nothing.
    fn mask_of(&self, w: usize, h: usize) -> Result<Mask> {
        Ok(match self.a.wire("mask")? {
            Some(Value::Mask(m)) => m.resized(w, h),
            _ => Mask::from_alpha(None, w, h),
        })
    }

    fn crop_image(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Image { rgb, alpha, w, h }) = self.a.wire("image")? else {
            return Err(bad("Crop image: no image".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        let num = |name| self.a.num(name).map(|v| v as usize);
        let (x, y) = (num("x")?, num("y")?);
        let Some(part) = crate::edges::part_in(w, h, x, y, num("width")?, num("height")?) else {
            return Err(bad(format!(
                "Crop image: x {x}, y {y} is outside the image, which is {w} x {h}"
            )));
        };
        let [x, y, pw, ph] = part;
        let mask = self.mask_of(w, h)?.crop(x, y, pw, ph);
        let cut = |px: &[u8], n| crate::edges::crop(px, w, n, part);
        let img = image_alpha(cut(rgb, 3), alpha.as_ref().map(|a| cut(a, 1)), pw as u32, ph as u32);
        Ok(vec![img, Value::Mask(Arc::new(mask))])
    }

    fn pad_image(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Image { rgb, alpha, w, h }) = self.a.wire("image")? else {
            return Err(bad("Pad image: no image".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        let num = |name| self.a.num(name).map(|v| v as usize);
        let room = crate::edges::Room {
            left: num("left")?,
            top: num("top")?,
            right: num("right")?,
            bottom: num("bottom")?,
        };
        let (ow, oh) = room.size(w, h);
        let most = crate::edges::MOST_SIDE;
        if ow > most || oh > most {
            return Err(bad(format!(
                "Pad image: the image would be {ow} x {oh}, and a side is at most {most}"
            )));
        }
        let mask = room.mask(&self.mask_of(w, h)?, num("feather")?);
        let img = image_alpha(
            room.around(rgb, w, h, 3, 128),
            alpha.as_ref().map(|a| room.around(a, w, h, 1, 255)),
            ow as u32,
            oh as u32,
        );
        Ok(vec![img, Value::Mask(Arc::new(mask))])
    }

    fn upscale_image(&mut self) -> Result<Vec<Value>> {
        let Some(img @ Value::Image { rgb, alpha, w, h }) = self.a.wire("image")? else {
            return Err(bad("Upscale image: no image".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        let want = (self.a.num("width")? as usize, self.a.num("height")? as usize);
        let Some((ow, oh)) = crate::scale::size_to(w, h, want.0, want.1, 1) else {
            return Ok(vec![img.clone()]);
        };
        let crop = self.a.choice("crop")? == 1;
        let method = image_method(self.a.choice("upscale_method")?);
        Ok(vec![scaled_image(
            rgb,
            alpha.as_deref().map(|a| a.as_slice()),
            w,
            h,
            ow,
            oh,
            method,
            crop,
        )])
    }

    /// Upscale image by: each side times a factor.
    fn upscale_image_by(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Image { rgb, alpha, w, h }) = self.a.wire("image")? else {
            return Err(bad("Upscale image by: no image".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        let (ow, oh) = crate::scale::size_by(w, h, self.a.num("scale_by")? as f64 / 100.0);
        if ow == 0 || oh == 0 {
            return Err(bad(format!("Upscale image by: {w} x {h} scaled to {ow} x {oh}")));
        }
        let method = image_method(self.a.choice("upscale_method")?);
        Ok(vec![scaled_image(
            rgb,
            alpha.as_deref().map(|a| a.as_slice()),
            w,
            h,
            ow,
            oh,
            method,
            false,
        )])
    }

    /// Upscale latent: to a width and height in pixels (a side of 0 following the other's scale; at least 64),
    /// each divided by the pixels a latent cell covers, cut to that shape first or stretched to it. The latent's mask
    /// goes with it (Sample scales it to the latent).
    fn upscale_latent(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Latent(lat)) = self.a.wire("latent")? else {
            return Err(bad("Upscale latent: no latent".into()));
        };
        let k = latent_cell(self.a.kind.name);
        let [_, lh, lw] = lat.shape.dims3("latent")?;
        let want = (self.a.num("width")? as usize, self.a.num("height")? as usize);
        let Some((pw, ph)) = crate::scale::size_to(lw * k, lh * k, want.0, want.1, 64) else {
            return Ok(vec![Value::Latent(lat.clone())]);
        };
        let crop = self.a.choice("crop")? == 1;
        let method = latent_method(self.a.choice("upscale_method")?);
        self.scaled_latent(lat, pw / k, ph / k, method, crop)
    }

    /// Upscale latent by: each side of the latent times a factor.
    fn upscale_latent_by(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Latent(lat)) = self.a.wire("latent")? else {
            return Err(bad("Upscale latent by: no latent".into()));
        };
        let [_, lh, lw] = lat.shape.dims3("latent")?;
        let (ow, oh) = crate::scale::size_by(lw, lh, self.a.num("scale_by")? as f64 / 100.0);
        let method = latent_method(self.a.choice("upscale_method")?);
        self.scaled_latent(lat, ow, oh, method, false)
    }

    /// `lat` scaled to `ow` x `oh` cells by `method` (cut to that shape first with `crop`), its mask kept.
    fn scaled_latent(
        &self,
        lat: &Latent,
        ow: usize,
        oh: usize,
        method: crate::scale::Method,
        crop: bool,
    ) -> Result<Vec<Value>> {
        let [c, h, w] = lat.shape.dims3("latent")?;
        if ow == 0 || oh == 0 {
            return Err(bad(format!("Upscale latent: {w} x {h} cells scaled to {ow} x {oh}")));
        }
        let mut v = lat.to_f32()?;
        let (mut w, mut h) = (w, h);
        if crop {
            let (x, y, cw, ch) = crate::scale::centre_crop(w, h, ow, oh);
            v = crate::models::tiles::crop(&v, c, h, w, crate::models::tiles::Tile { y, x, h: ch, w: cw });
            (w, h) = (cw, ch);
        }
        let out = match method {
            crate::scale::Method::Bislerp => crate::scale::bislerp(&v, c, h, w, oh, ow),
            m => crate::scale::planes(&v, c, h, w, oh, ow, m),
        };
        Ok(vec![Value::Latent(Latent {
            t: Tensor::from_f32(&self.e.dev, [c, oh, ow], &out)?,
            mask: lat.mask.clone(),
        })])
    }

    // ---- Z-Image ----

    fn encode_text_zimage(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        Ok(vec![Value::ZImageConditioning(te.encode_for(
            self.e,
            &self.a.text_or("prompt")?,
            crate::models::qwen3::te::Use::ZImage,
        )?)])
    }

    fn empty_latent_zimage(&mut self) -> Result<Vec<Value>> {
        // an image wired: its size, in multiples of 16
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => (*w as usize / 16 * 16, *h as usize / 16 * 16),
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % 16 != 0 || h % 16 != 0 || w == 0 || h == 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; Z-Image takes sides that are multiples of 16"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [crate::models::zimage::dit::CH, h / 8, w / 8],
        )?)])
    }

    fn sample_zimage(&mut self) -> Result<Vec<Value>> {
        use crate::models::zimage::sampler as zs;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::ZImageDiffusion(dit)), Some(Value::ZImageConditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::ZImageConditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let seed = a.num("seed")? as u32;
        let x = zs::noise(e, lh, lw, seed)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &zs::SAMPLING,
            Some(crate::formats::ZIMAGE),
            a.num("steps")? as usize,
            lw * 8 * lh * 8,
        )?;
        if !start_latent(e, &x, lat0, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let g = zs::Guidance {
            inpaint: inpaint.as_ref(),
            cond: pos,
            uncond: neg,
            cfg: a.num("cfg")? as f32 / 100.0,
            preview: true,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        zs::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| zs::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    fn lora_zimage(&mut self) -> Result<Vec<Value>> {
        let Some(Value::ZImageDiffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        // (merged in the model's format: an fp8 or int8 model keeps its speed and memory)
        let keep = true;
        Ok(vec![Value::ZImageDiffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
            keep,
        )?))])
    }

    // ---- Krea 2 ----

    /// Krea 2's text encoder (Qwen3-VL 4B's language model), with the Qwen3 tokenizer (Qwen3-VL's is the same)
    fn load_krea2_text_encoder(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::KleinTextEncoder(Arc::new(
            crate::models::qwen3::te::TextEncoder::load_krea2(
                self.e,
                self.model_file("file")?,
                Source::Qwen3,
                Residency::Park,
            )?,
        ))])
    }

    fn load_krea2_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::Krea2Diffusion(Arc::new(
            crate::models::krea2::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn encode_text_krea2(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        Ok(vec![Value::Krea2Conditioning(Arc::new(crate::exec::Krea2Cond {
            ctx: te.encode_for(self.e, &self.a.text_or("prompt")?, crate::models::qwen3::te::Use::Krea2)?,
            refs: vec![],
        }))])
    }

    fn empty_latent_krea2(&mut self) -> Result<Vec<Value>> {
        // an image wired: its shape at about 1 MP (Krea 2's size; a large photo would otherwise ask for a picture
        // many times that), in multiples of 16
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => {
                let (sw, sh) = crate::resize::megapixel_size(*w as usize, *h as usize, 1.0);
                (sw / 16 * 16, sh / 16 * 16)
            }
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % 16 != 0 || h % 16 != 0 || w == 0 || h == 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; Krea 2 takes sides that are multiples of 16"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [crate::models::krea2::dit::CH, h / 8, w / 8],
        )?)])
    }

    fn sample_krea2(&mut self) -> Result<Vec<Value>> {
        use crate::models::krea2::sampler as ks;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::Krea2Diffusion(dit)), Some(Value::Krea2Conditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::Krea2Conditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let seed = a.num("seed")? as u32;
        let x = ks::noise(e, lh, lw, seed)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let no_refs: &[Tensor] = &[];
        // the shift: the model's own, or with style pictures worked out from the image's size
        let sampling = ks::sampling_for(lw * 8, lh * 8, !pos.refs.is_empty());
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &sampling,
            Some(crate::formats::KREA2),
            a.num("steps")? as usize,
            lw * 8 * lh * 8,
        )?;
        if !start_latent(e, &x, lat0, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let g = ks::Guidance {
            inpaint: inpaint.as_ref(),
            cond: &pos.ctx,
            refs: &pos.refs,
            uncond: neg.map(|c| &c.ctx),
            uncond_refs: neg.map_or(no_refs, |c| &c.refs),
            sampling,
            cfg: a.num("cfg")? as f32 / 100.0,
            preview: true,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        ks::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| ks::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    /// Krea 2's encode with pictures: each picture seen by the text encoder's vision tower (scaled to about 384 x 384)
    /// beside the prompt, and encoded by the VAE (scaled to about 1024 x 1024, sides multiples of 8) as a reference
    /// latent.
    fn encode_edit_krea2(&mut self) -> Result<Vec<Value>> {
        use crate::models::qwen3::vision;
        let a = &self.a;
        let (Some(Value::KleinTextEncoder(te)), Some(Value::WanVae(vae))) = (a.wire("text_encoder")?, a.wire("vae")?)
        else {
            return Err(bad("Encode edit: missing inputs".into()));
        };
        let tower = te.vision(self.e)?;
        let (mut seen, mut refs) = (vec![], vec![]);
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                let (w, h) = (*w as usize, *h as usize);
                let px: Vec<f32> = rgb.iter().map(|v| *v as f32 / 255.0).collect();
                let (vw, vh) = vision::scaled_size(w, h, vision::PIXELS, 1);
                seen.push(
                    tower.see(self.e, &vision::area_scale(&px, w, h, vw, vh), vw, vh, &mut |_, _| {
                        Ok(())
                    })?,
                );
                let (pw, ph) = vision::scaled_size(w, h, 1024 * 1024, 8);
                let s = vision::area_scale(&px, w, h, pw, ph);
                let mut chw = vec![0f32; 3 * pw * ph];
                for c in 0..3 {
                    for q in 0..pw * ph {
                        chw[c * pw * ph + q] = s[q * 3 + c] * 2.0 - 1.0;
                    }
                }
                let z = vae.encode_f32(self.e, &Tensor::from_f32(&self.e.dev, [3, ph, pw], &chw)?)?;
                refs.push(crate::models::wan::vae::Vae::to_model(self.e, &z)?);
            }
        }
        let ctx = te.encode_krea2_pictures(self.e, &a.text_or("prompt")?, &seen, None)?;
        Ok(vec![Value::Krea2Conditioning(Arc::new(crate::exec::Krea2Cond {
            ctx,
            refs,
        }))])
    }

    fn lora_krea2(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Krea2Diffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        // (merged in the model's format: an fp8 or int8 model keeps its speed and memory)
        let keep = true;
        Ok(vec![Value::Krea2Diffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
            keep,
        )?))])
    }

    // ---- Qwen-Image 2.1 ----

    /// Qwen-Image 2.1's text encoder (Qwen3-VL 8B's language model), with the Qwen3 tokenizer (Qwen3-VL's is the same)
    fn load_qi21_text_encoder(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::KleinTextEncoder(Arc::new(
            crate::models::qwen3::te::TextEncoder::load_qi21(
                self.e,
                self.model_file("file")?,
                Source::Qwen3,
                Residency::Park,
            )?,
        ))])
    }

    fn load_qi21_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::Qi21Diffusion(Arc::new(
            crate::models::qi21::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn lora_qi21(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Qi21Diffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        // (merged into bf16: its 8-step LoRA changes each weight by about 0.1 %, less than
        // an int8 step, so kept int8 it would round away)
        let keep = false;
        Ok(vec![Value::Qi21Diffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
            keep,
        )?))])
    }

    fn encode_text_qi21(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        // (an empty prompt a space)
        let prompt = self.a.text_or("prompt")?;
        let prompt = if prompt.is_empty() { " ".to_string() } else { prompt };
        Ok(vec![Value::Qi21Conditioning(Arc::new(
            crate::models::qi21::Cond::text(te.encode_for(
                self.e,
                &prompt,
                crate::models::qwen3::te::Use::QwenImage21,
            )?),
        ))])
    }

    fn empty_latent_qi21(&mut self) -> Result<Vec<Value>> {
        use crate::models::qi21::sampler::DOWNSCALE;
        // an image wired: its size as Encode edit scales it (about 1 MP, sides multiples of 32), the edit's latent
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => crate::models::qi21::edit_size(*w as usize, *h as usize, 1024),
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % DOWNSCALE != 0 || h % DOWNSCALE != 0 || w == 0 || h == 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; Qwen-Image 2.1 takes sides that are multiples of {DOWNSCALE}"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [crate::models::qi21::dit::CH, h / DOWNSCALE, w / DOWNSCALE],
        )?)])
    }

    fn sample_qi21(&mut self) -> Result<Vec<Value>> {
        use crate::models::qi21::sampler as qs;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::Qi21Diffusion(dit)), Some(Value::Qi21Conditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::Qi21Conditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let seed = a.num("seed")? as u32;
        let x = qs::noise(e, lh, lw, seed)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &qs::SAMPLING,
            Some(crate::formats::QI21),
            a.num("steps")? as usize,
            lw * qs::DOWNSCALE * lh * qs::DOWNSCALE,
        )?;
        if !start_latent(e, &x, lat0, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let g = qs::Guidance {
            inpaint: inpaint.as_ref(),
            cond: pos,
            uncond: neg.map(|v| &**v),
            sampling: qs::SAMPLING,
            cfg: a.num("cfg")? as f32 / 100.0,
            preview: true,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        qs::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| qs::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    /// Qwen-Image 2.1's encode with pictures, with its VAE: each picture scaled to about 1 MP (sides multiples of 32,
    /// lanczos), seen by the text encoder's vision tower (alpha over white) and encoded by the VAE (RGBA) as a
    /// reference latent; the vision tokens dropped from the conditioning, each latent spliced in at its slot.
    fn encode_edit_qi21(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::KleinTextEncoder(te)), Some(Value::WanVae(vae))) = (a.wire("text_encoder")?, a.wire("vae")?)
        else {
            return Err(bad("Encode edit: missing inputs".into()));
        };
        let tower = te.vision(self.e)?;
        let (mut seen, mut refs) = (vec![], vec![]);
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, alpha, w, h }) = v {
                let (w, h) = (*w as usize, *h as usize);
                let (rw, rh) = crate::models::qi21::edit_size(w, h, 1024);
                let scale = |px: &[u8]| {
                    if (rw, rh) == (w, h) {
                        px.to_vec()
                    } else {
                        crate::resize::lanczos_rgb(px, w, h, rw, rh)
                    }
                };
                let rgb = scale(rgb);
                // (the alpha scaled as the colours are: as a grey picture, one channel kept)
                let alpha: Option<Vec<u8>> = alpha.as_ref().map(|al| {
                    let grey: Vec<u8> = al.iter().flat_map(|&v| [v, v, v]).collect();
                    scale(&grey).chunks(3).map(|p| p[0]).collect()
                });
                let px: Vec<f32> = match &alpha {
                    Some(al) => rgb
                        .chunks(3)
                        .zip(al)
                        .flat_map(|(c, &al)| {
                            let k = al as f32 / 255.0;
                            c.iter()
                                .map(move |&v| v as f32 / 255.0 * k + (1.0 - k))
                                .collect::<Vec<f32>>()
                        })
                        .collect(),
                    None => rgb.iter().map(|v| *v as f32 / 255.0).collect(),
                };
                seen.push(tower.see(self.e, &px, rw, rh, &mut |_, _| Ok(()))?);
                refs.push(crate::models::qi21::encode_picture(
                    self.e,
                    vae,
                    &rgb,
                    alpha.as_deref(),
                    rw,
                    rh,
                )?);
            }
        }
        let (ctx, slots) = te.encode_qi21_pictures(self.e, &a.text_or("prompt")?, &seen, false, None)?;
        Ok(vec![Value::Qi21Conditioning(Arc::new(crate::models::qi21::Cond {
            ctx,
            refs,
            slots,
        }))])
    }

    // ---- Wan 2.1's latents (Krea 2's), and Qwen-Image 2.1's (the Wan 2.2 layout) ----

    fn load_wan_vae(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::WanVae(Arc::new(crate::models::wan::vae::Vae::load(
            self.e,
            self.model_file("file")?,
            false,
        )?))])
    }

    fn decode_wan(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::WanVae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?) else {
            return Err(bad("Decode: missing inputs".into()));
        };
        let [_, h, w] = lat.shape.dims3("latent")?;
        let k = vae.downscale();
        let (e, id) = (self.e, self.id);
        let ev = &mut *self.ev;
        let ((rgb, alpha, w, h), tiled) = untiled_or_tiled(
            e,
            |t| match t {
                None => vae.decode_bytes(h * k, w * k),
                Some(tile) => vae.decode_bytes(tile * k, tile * k),
            },
            || vae.decode_rgba(e, lat),
            &DECODE_TILES,
            |tile| vae.decode_tiled_rgba(e, lat, tile, &mut tile_progress(ev, id)),
        )?;
        tiled_notice(self.ev, id, "decode", tiled, k, vae.tiling());
        Ok(vec![image_alpha(rgb, alpha, w, h)])
    }

    fn decode_tiled_wan(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::WanVae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?) else {
            return Err(bad("Decode (tiled): missing inputs".into()));
        };
        let tile = decode_tile(self.a.num("tile_size")?, vae.downscale());
        let (rgb, alpha, w, h) = vae.decode_tiled_rgba(self.e, lat, tile, &mut tile_progress(self.ev, self.id))?;
        tiled_notice(self.ev, self.id, "decode", None, 1, vae.tiling());
        Ok(vec![image_alpha(rgb, alpha, w, h)])
    }

    // ---- SeedVR2 ----

    fn load_seedvr2_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::SeedVR2Diffusion(Arc::new(
            crate::models::seedvr2::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn load_seedvr2_vae(&mut self) -> Result<Vec<Value>> {
        let vae = Flux2Vae::load_as(self.e, self.model_file("file")?, true, Residency::Park)?;
        if !vae.is_seedvr2() {
            return Err(bad("Load VAE: not SeedVR2's VAE".into()));
        }
        Ok(vec![Value::SeedVR2Vae(Arc::new(vae))])
    }

    fn decode_seedvr2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::SeedVR2Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode: missing inputs".into()));
        };
        self.decode_flux(vae, lat)
    }

    fn decode_tiled_seedvr2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::SeedVR2Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode (tiled): missing inputs".into()));
        };
        let tile = decode_tile(self.a.num("tile_size")?, vae.downscale());
        let (rgb, w, h) = vae.decode_tiled(self.e, lat, tile, &mut tile_progress(self.ev, self.id))?;
        tiled_notice(self.ev, self.id, "decode", None, 1, vae.tiling());
        Ok(vec![image(rgb, w, h)])
    }

    fn encode_image_seedvr2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::SeedVR2Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image: missing inputs".into()));
        };
        self.encode_flux(vae, rgb, *w as usize, *h as usize)
    }

    fn encode_image_tiled_seedvr2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::SeedVR2Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image (tiled): missing inputs".into()));
        };
        let tile = self.a.num("tile_size")? as usize;
        let lat = vae.encode_tiled(
            self.e,
            rgb,
            *w as usize,
            *h as usize,
            tile,
            &mut tile_progress(self.ev, self.id),
        )?;
        tiled_notice(self.ev, self.id, "encode", None, 1, vae.tiling());
        Ok(vec![latent(lat)])
    }

    /// The encoded picture as the model's condition (the latent and a channel of ones), with the checkpoint's
    /// positive and negative texts.
    fn seedvr2_conditioning(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::SeedVR2Diffusion(dit)), Some(Value::Latent(lat))) =
            (self.a.wire("diffusion_model")?, self.a.wire("latent")?)
        else {
            return Err(bad("SeedVR2 conditioning: missing inputs".into()));
        };
        let [c, h, w] = lat.shape.dims3("latent")?;
        if c != crate::models::seedvr2::sampler::CH {
            return Err(bad(format!(
                "SeedVR2 conditioning: a latent of {c} channels; SeedVR2's VAE gives 16"
            )));
        }
        let mut v = lat.to_f32()?;
        v.extend(std::iter::repeat_n(1f32, h * w));
        let cond = Tensor::from_f32(&self.e.dev, [c + 1, h, w], &v)?;
        let make = |negative| {
            Value::SeedVR2Conditioning(Arc::new(crate::models::seedvr2::Cond {
                cond: cond.clone(),
                text: dit.text(negative),
            }))
        };
        Ok(vec![make(false), make(true)])
    }

    fn sample_seedvr2(&mut self) -> Result<Vec<Value>> {
        use crate::models::seedvr2::sampler as ss;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::SeedVR2Diffusion(dit)), Some(Value::SeedVR2Conditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::SeedVR2Conditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        if pos.cond.shape.0[1..] != [lh, lw] {
            return Err(bad(format!(
                "Sample: the latent is {} x {} cells and the conditioning's image {} x {}: wire the same encoded image to both",
                lw, lh, pos.cond.shape.0[2], pos.cond.shape.0[1]
            )));
        }
        let seed = a.num("seed")? as u32;
        let x = ss::noise(e, lh, lw, seed)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &ss::SAMPLING,
            Some(crate::formats::SEEDVR2),
            a.num("steps")? as usize,
            lw * ss::DOWNSCALE * lh * ss::DOWNSCALE,
        )?;
        if !start_latent(e, &x, lat0, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let g = ss::Guidance {
            cond: pos,
            uncond: neg.map(|v| &**v),
            cfg: a.num("cfg")? as f32 / 100.0,
            inpaint: inpaint.as_ref(),
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        ss::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| ss::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    /// The picture padded on the right and at the bottom to multiples of 16 by reflection (its edge mirrored, so the
    /// model sees picture there rather than a black border it would carry into the picture's edge), its alpha left
    /// out.
    fn seedvr2_preprocess(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Image { rgb, w, h, .. }) = self.a.wire("image")? else {
            return Err(bad("SeedVR2 pre-process: no image".into()));
        };
        let (w, h) = (*w as usize, *h as usize);
        if w.min(h) < 2 {
            return Err(bad(format!(
                "SeedVR2 pre-process: an image of {w} x {h}; its sides must be at least 2 pixels"
            )));
        }
        let (pw, ph) = (w.next_multiple_of(16), h.next_multiple_of(16));
        let out = crate::models::seedvr2::color::reflect_pad(rgb, w, h, pw, ph);
        Ok(vec![image(out, pw as u32, ph as u32)])
    }

    /// SeedVR2's decoded picture cut to the picture before padding, its colours corrected towards it, the original's
    /// alpha put back, cut to even sides.
    fn seedvr2_post_process(&mut self) -> Result<Vec<Value>> {
        let (
            Some(Value::Image { rgb, w, h, .. }),
            Some(Value::Image {
                rgb: orig,
                alpha,
                w: ow,
                h: oh,
            }),
        ) = (self.a.wire("image")?, self.a.wire("original_image")?)
        else {
            return Err(bad("SeedVR2 post-process: missing inputs".into()));
        };
        if (*w).min(*ow) < 2 || (*h).min(*oh) < 2 {
            return Err(bad(
                "SeedVR2 post-process: the picture is 1 pixel wide or high, and it makes even sides".into(),
            ));
        }
        let unit = |v: &[u8]| v.iter().map(|&b| b as f32 / 255.0).collect::<Vec<f32>>();
        let (px, w2, h2) = crate::models::seedvr2::color::post_process(
            &unit(rgb),
            (*w as usize, *h as usize),
            &unit(orig),
            (*ow as usize, *oh as usize),
            self.a.choice("color_correction")? as usize,
        );
        let out: Vec<u8> = px.iter().map(|&v| crate::fma::to_byte(v)).collect();
        let alpha = alpha.as_ref().map(|a| {
            (0..h2)
                .flat_map(|y| a[y * *ow as usize..y * *ow as usize + w2].iter().copied())
                .collect::<Vec<u8>>()
        });
        Ok(vec![image_alpha(out, alpha, w2 as u32, h2 as u32)])
    }

    /// Preserve unchanged: the edit, scaled back to the reference's size when it is that shape at another size,
    /// with the pixels it did not change put back from the reference. Opaque: a reference's alpha is most often a mask
    /// painted on it, not a transparency the edit keeps. An edit of another shape passes through.
    fn preserve_unchanged(&mut self) -> Result<Vec<Value>> {
        let (
            Some(edit @ Value::Image { rgb, w, h, .. }),
            Some(Value::Image {
                rgb: reference,
                w: rw,
                h: rh,
                ..
            }),
        ) = (self.a.wire("image")?, self.a.wire("reference")?)
        else {
            return Err(bad("Preserve unchanged: missing inputs".into()));
        };
        let (w, h, rw, rh) = (*w as usize, *h as usize, *rw as usize, *rh as usize);
        if !crate::unchanged::same_shape(w, h, rw, rh) {
            return Ok(vec![edit.clone()]);
        }
        let scaled;
        let rgb: &[u8] = if (w, h) == (rw, rh) {
            rgb
        } else {
            scaled = crate::scale::bytes(rgb, 3, w, h, rw, rh, crate::scale::Method::Bicubic);
            &scaled
        };
        let mask = match self.a.wire("mask")? {
            Some(Value::Mask(m)) => Some(m.resized(rw, rh).v),
            _ => None,
        };
        let s = crate::unchanged::Settings {
            threshold: self.a.num("change_threshold")? as f32 / 100.0,
            blur: self.a.num("blur")? as f32 / 100.0,
            feather: self.a.num("feather")? as f32,
            shade_match: self.a.choice("shade_match")? == 0,
        };
        let out = crate::unchanged::restore(rgb, reference, mask.as_deref(), rw, rh, s);
        Ok(vec![image(out, rw as u32, rh as u32)])
    }

    // ---- FLUX.1's latents (Z-Image's) ----

    fn encode_image_flux1(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux1Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image: missing inputs".into()));
        };
        self.encode_flux(vae, rgb, *w as usize, *h as usize)
    }

    fn decode_flux1(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux1Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode: missing inputs".into()));
        };
        self.decode_flux(vae, lat)
    }

    fn decode_tiled_flux1(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux1Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode (tiled): missing inputs".into()));
        };
        let tile = decode_tile(self.a.num("tile_size")?, vae.downscale());
        let (rgb, w, h) = vae.decode_tiled(self.e, lat, tile, &mut tile_progress(self.ev, self.id))?;
        tiled_notice(self.ev, self.id, "decode", None, 1, vae.tiling());
        Ok(vec![image(rgb, w, h)])
    }

    fn encode_image_tiled_flux1(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux1Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image (tiled): missing inputs".into()));
        };
        let tile = self.a.num("tile_size")? as usize;
        let lat = vae.encode_tiled(
            self.e,
            rgb,
            *w as usize,
            *h as usize,
            tile,
            &mut tile_progress(self.ev, self.id),
        )?;
        tiled_notice(self.ev, self.id, "encode", None, 1, vae.tiling());
        Ok(vec![latent(lat)])
    }

    // ---- Ideogram 4.6 ----

    fn load_ideogram_diffusion(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::IdeogramDiffusion(Arc::new(
            crate::models::ideogram::dit::Dit::load_as(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    /// Ideogram 4.6 with a LoRA, as side products beside its linears (models::ideogram::dit::Dit::with_lora).
    fn lora_ideogram(&mut self) -> Result<Vec<Value>> {
        let Some(Value::IdeogramDiffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        Ok(vec![Value::IdeogramDiffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
        )?))])
    }

    /// A prompt's text states as Ideogram 4.6 reads them (`refs`: an edit's, its template's user turn left open).
    fn ideogram_text(&self, te: &crate::models::qwen3::te::TextEncoder, refs: bool) -> Result<Tensor> {
        use crate::models::ideogram::dit::MAX_TEXT;
        let prompt = self.a.text_or("prompt")?;
        let ids = te.tokens_ideogram(&prompt, refs)?;
        if ids.len() > MAX_TEXT {
            return Err(bad(format!(
                "Encode text: the prompt is {} tokens; Ideogram 4.6 takes at most {MAX_TEXT}",
                ids.len()
            )));
        }
        te.encode_ids_for(self.e, &ids, crate::models::qwen3::te::Use::Ideogram, None)
    }

    fn encode_text_ideogram(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        let te = te.clone();
        Ok(vec![Value::IdeogramConditioning(Arc::new(IdeogramCond {
            ctx: self.ideogram_text(&te, false)?,
            refs: vec![],
        }))])
    }

    /// Ideogram 4.6's encode with pictures: each picture scaled to sides that are multiples of 32 (at most 4096 x 4096
    /// pixels; lanczos), encoded by the FLUX.2 VAE; the prompt in the edit's template.
    fn encode_edit_ideogram(&mut self) -> Result<Vec<Value>> {
        use crate::models::ideogram::dit::MAX_REF_TOKENS;
        let a = &self.a;
        let (Some(Value::KleinTextEncoder(te)), Some(Value::Flux2Vae(vae))) = (a.wire("text_encoder")?, a.wire("vae")?)
        else {
            return Err(bad("Encode edit: missing inputs".into()));
        };
        let (te, vae) = (te.clone(), vae.clone());
        let mut pics = Vec::new();
        let mut tokens = 0;
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                let (w, h) = (*w as usize, *h as usize);
                let (rw, rh) = ideogram_ref_size(w, h);
                let px = if (rw, rh) == (w, h) {
                    rgb.to_vec()
                } else {
                    crate::resize::lanczos_rgb(rgb, w, h, rw, rh)
                };
                tokens += (rw / 32) * (rh / 32);
                pics.push((px, rw, rh));
            }
        }
        if tokens > MAX_REF_TOKENS {
            return Err(bad(format!(
                "Encode edit: the images make {tokens} reference tokens (one per 32 x 32 pixels); Ideogram 4.6 takes at most {MAX_REF_TOKENS}"
            )));
        }
        let mut refs = Vec::new();
        for (px, rw, rh) in pics {
            refs.push(self.encode_flux_latent(&vae, &px, rw, rh)?);
        }
        let ctx = self.ideogram_text(&te, !refs.is_empty())?;
        Ok(vec![Value::IdeogramConditioning(Arc::new(IdeogramCond { ctx, refs }))])
    }

    fn empty_latent_ideogram(&mut self) -> Result<Vec<Value>> {
        // an image wired (an edit's picture): its own size, as Encode edit takes it (each side cut to a multiple of
        // 32, a picture past 4096 x 4096 pixels scaled down first), so the edit is made at the picture's detail
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => ideogram_ref_size(*w as usize, *h as usize),
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % 16 != 0 || h % 16 != 0 || w < 256 || h < 256 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; Ideogram 4.6 takes sides of at least 256 that are multiples of 16"
            )));
        }
        if w.max(h) > 6 * w.min(h) || w * h > 4096 * 4096 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; Ideogram 4.6 takes up to 4096 x 4096 pixels, at most 6:1"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [crate::models::ideogram::dit::CH, h / 16, w / 16],
        )?)])
    }

    fn sample_ideogram(&mut self) -> Result<Vec<Value>> {
        use crate::models::ideogram::{dit as idit, sampler as isam};
        let (a, e) = (&self.a, self.e);
        let (Some(Value::IdeogramDiffusion(dit)), Some(Value::IdeogramConditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::IdeogramConditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let seed = a.num("seed")? as u32;
        let x = moss::sampler::noise(e, lh, lw, seed)?;
        // (the latent in the model's own normalization; sampled there, and taken back to FLUX.2's after)
        let lat = Latent {
            t: idit::to_model(e, lat0)?,
            mask: lat0.mask.clone(),
        };
        let inpaint = inpaint_for(e, &lat, &x)?;
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &isam::SAMPLING,
            Some(crate::formats::IDEOGRAM),
            a.num("steps")? as usize,
            lw * 16 * lh * 16,
        )?;
        if !start_latent(e, &x, &lat, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let cond = |c: &IdeogramCond| -> Result<idit::Cond> {
            let refs = c
                .refs
                .iter()
                .map(|r| idit::to_model(e, r))
                .collect::<Result<Vec<_>>>()?;
            dit.condition(e, &c.ctx, &refs)
        };
        let pc = cond(pos)?;
        let nc = neg.map(|c| cond(c)).transpose()?;
        let g = isam::Guidance {
            cond: &pc,
            uncond: nc.as_ref(),
            cfg: a.num("cfg")? as f32 / 100.0,
            preview: true,
            inpaint: inpaint.as_ref(),
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        isam::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| moss::sampler::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: idit::from_model(e, &x)?,
            mask: lat0.mask.clone(),
        })])
    }

    // ---- FLUX.2 Klein (both sizes) ----

    fn encode_text_klein(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        Ok(vec![Value::KleinConditioning(Arc::new(KleinCond {
            ctx: te.encode(self.e, &self.a.text_or("prompt")?)?,
            refs: vec![],
        }))])
    }

    fn encode_edit_klein(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::KleinTextEncoder(te)), Some(Value::Flux2Vae(vae))) = (a.wire("text_encoder")?, a.wire("vae")?)
        else {
            return Err(bad("Encode edit: missing inputs".into()));
        };
        let (te, vae) = (te.clone(), vae.clone());
        // each reference scaled to 1 MP (as FLUX.2 Klein's edit takes it), then encoded
        let mut pics = Vec::new();
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                pics.push(crate::resize::scale_to_megapixels(rgb, *w as usize, *h as usize, 1.0));
            }
        }
        let prompt = a.text_or("prompt")?;
        let mut refs = Vec::new();
        for (s, sw, sh) in pics {
            refs.push(self.encode_flux_latent(&vae, &s, sw, sh)?);
        }
        Ok(vec![Value::KleinConditioning(Arc::new(KleinCond {
            ctx: te.encode(self.e, &prompt)?,
            refs,
        }))])
    }

    fn empty_latent_klein(&mut self) -> Result<Vec<Value>> {
        // an image wired: its size scaled to 1 MP, as Encode edit scales a reference, in multiples of 16
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => {
                let (sw, sh) = crate::resize::megapixel_size(*w as usize, *h as usize, 1.0);
                (sw / 16 * 16, sh / 16 * 16)
            }
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % 16 != 0 || h % 16 != 0 || w == 0 || h == 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; FLUX.2 Klein takes sides that are multiples of 16"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [moss::dit::CH, h / 16, w / 16],
        )?)])
    }

    fn sample_klein(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let (Some(Value::KleinDiffusion(dit)), Some(Value::KleinConditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let neg = match a.wire("negative")? {
            Some(Value::KleinConditioning(c)) => Some(c),
            _ => None,
        };
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let seed = a.num("seed")? as u32;
        let x = moss::sampler::noise(e, lh, lw, seed)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &crate::models::flux2::sampler::SAMPLING,
            Some(crate::formats::KLEIN),
            a.num("steps")? as usize,
            lw * 16 * lh * 16,
        )?;
        if !start_latent(e, &x, lat0, &sig)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        use crate::models::flux2::dit::Cond;
        let g = crate::models::flux2::sampler::Guidance {
            inpaint: inpaint.as_ref(),
            cond: Cond {
                ctx: &pos.ctx,
                refs: &pos.refs,
            },
            uncond: neg.map(|c| Cond {
                ctx: &c.ctx,
                refs: &c.refs,
            }),
            cfg: a.num("cfg")? as f32 / 100.0,
            preview: true,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        crate::models::flux2::sampler::sample(
            e,
            dit,
            kind,
            &g,
            &x,
            &sig,
            |i| moss::sampler::step_noise(e, &x, seed, i),
            |k, of, _, p| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    fn lora_klein(&mut self) -> Result<Vec<Value>> {
        let Some(Value::KleinDiffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        // (merged in the model's format: an fp8 or int8 model keeps its speed and memory)
        let keep = true;
        Ok(vec![Value::KleinDiffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
            keep,
        )?))])
    }

    // ---- MiniMax-H3 ----

    fn encode_text_minimax(&mut self) -> Result<Vec<Value>> {
        let Some(Value::TextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        let ids = crate::models::minimax::video::prompt_ids(self.tok, &self.a.text_or("prompt")?, &[])?;
        Ok(vec![Value::Conditioning(te.encode(self.e, &ids)?)])
    }

    fn empty_latent_minimax(&mut self) -> Result<Vec<Value>> {
        let (w, h) = (self.a.num("width")? as usize, self.a.num("height")? as usize);
        if w != h || w % 256 != 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; MiniMax-H3 takes square sides that are multiples of 256 (such as 1024 x 1024)"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [24, h / 16, w / 16],
        )?)])
    }

    fn sample_minimax(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let (Some(Value::Diffusion(dit)), Some(Value::Conditioning(cond)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let l = lat0.shape.0[1];
        let txt = dit.refine(e, cond)?;
        let lat = Sampler::noise(e, l, a.num("seed")? as u32)?;
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        // each step's preview from the latents before and after it, on the host (24 x L x L: 400 KB at 1024 x 1024)
        let mut before = lat.to_f32()?;
        dit.sample(e, &txt, &lat, |k, x| {
            let after = x.to_f32()?;
            let p = crate::models::minimax::sampler::preview(&before, &after, l, k);
            before = after;
            step(ev, id, stop, k + 1, 6, Some(p))
        })?;
        Ok(vec![latent(lat)])
    }

    fn decode_minimax(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?) else {
            return Err(bad("Decode: missing inputs".into()));
        };
        let (rgb, w, h) = vae.decode(self.e, lat)?;
        Ok(vec![image(rgb, w, h)])
    }

    // ---- MiniMax-H3's video ----

    fn lora_minimax_video(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Diffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let strength = self.a.num("strength")? as f32 / 100.0;
        let dit = dit.with_lora(self.e, self.model_file("lora")?, strength)?;
        Ok(vec![Value::Diffusion(Arc::new(dit))])
    }

    fn load_minimax_video_vae(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::VideoVae(Arc::new(
            crate::models::minimax::video_vae::VideoVae::load(self.e, self.model_file("file")?, Residency::Park)?,
        ))])
    }

    fn load_minimax_audio_vae(&mut self) -> Result<Vec<Value>> {
        Ok(vec![Value::AudioVae(Arc::new(
            crate::models::minimax::audio_vae::AudioVae::load(self.model_file("file")?)?,
        ))])
    }

    /// The prompt with the frames held: each picture scaled to the video's size, seen by the text encoder's vision
    /// tower and encoded by the video VAE.
    fn encode_video_minimax(&mut self) -> Result<Vec<Value>> {
        use crate::models::minimax::{frame_encoder::FrameEncoder, video};
        let (a, e) = (&self.a, self.e);
        let Some(Value::TextEncoder(te)) = a.wire("text_encoder")? else {
            return Err(bad("Encode video prompt: no text encoder".into()));
        };
        let prompt = a.text_or("prompt")?;
        let (first, last) = (a.wire("first_frame")?, a.wire("last_frame")?);
        let cond = if first.is_none() && last.is_none() {
            video::Cond::text(te.encode(e, &video::prompt_ids(self.tok, &prompt, &[])?)?)
        } else {
            let (Some(Value::VideoLatent(lat)), Some(Value::VideoVae(vae))) = (a.wire("latent")?, a.wire("vae")?)
            else {
                return Err(bad(
                    "Encode video prompt: a first or last frame needs the latent and the VAE".into(),
                ));
            };
            let s = video::VideoShape::of_latent(&lat.video, &lat.audio)?;
            let (w, h) = (s.w * 16, s.h * 16);
            let mut pictures = Vec::new();
            for (v, frame, cut) in [(first, 0, false), (last, lat.frames - 1, true)] {
                if let Some(Value::Image { rgb, w: pw, h: ph, .. }) = v {
                    pictures.push((
                        frame,
                        crate::resize::to_canvas(rgb, *pw as usize, *ph as usize, w, h, cut),
                    ));
                }
            }
            // (one after the other, so only one of the tower and the encoder is on the GPU at a time)
            let mut held = Vec::new();
            {
                let enc = FrameEncoder::load(e, &vae.path, false)?;
                for (frame, px) in &pictures {
                    held.push(video::Held {
                        frame: *frame,
                        latent: enc.encode(e, px, w, h)?,
                    });
                }
            }
            let seen = {
                let tower = te.vision(e)?;
                let see = |(_, px): &(usize, Vec<f32>)| tower.see(e, px, w, h, &mut |_, _| Ok(()));
                pictures.iter().map(see).collect::<Result<Vec<_>>>()?
            };
            let ids = video::prompt_ids(self.tok, &prompt, &vec![video::Label::Picture; seen.len()])?;
            let (text, spans) = te.encode_pictures(e, &ids, &seen)?;
            video::Cond::with_frames(text, &spans, held)
        };
        Ok(vec![Value::VideoConditioning(Arc::new(cond))])
    }

    /// The prompt with the pictures, clips and sounds it refers to, each picture and clip at a size of its own: seen by
    /// the text encoder's vision tower and encoded by the video VAE, the sounds by the audio VAE.
    fn encode_h3_references(&mut self) -> Result<Vec<Value>> {
        use crate::models::minimax::{audio_encoder::AudioEncoder, audio_vae, frame_encoder::FrameEncoder, video};
        let (a, e) = (&self.a, self.e);
        let (Some(Value::TextEncoder(te)), Some(Value::VideoLatent(lat)), Some(Value::VideoVae(vae))) =
            (a.wire("text_encoder")?, a.wire("latent")?, a.wire("vae")?)
        else {
            return Err(bad("Encode H3 references: missing inputs".into()));
        };
        let prompt = a.text_or("prompt")?;
        let s = video::VideoShape::of_latent(&lat.video, &lat.audio)?;
        let size = match a.choice("image_size")? {
            0 => video::RefSize::Video,
            _ => video::RefSize::Large,
        };
        let audio_vae = match a.wire("audio_vae")? {
            Some(Value::AudioVae(vae)) => Some(vae),
            _ => None,
        };
        let mut pictures = Vec::new();
        for name in crate::nodes::H3_REFERENCES {
            if let Some(Value::Image { rgb, w, h, .. }) = a.wire(name)? {
                let (pw, ph) = (*w as usize, *h as usize);
                let (w, h) = video::reference_size(pw, ph, size, s.w * s.h * 256);
                pictures.push((crate::resize::to_canvas(rgb, pw, ph, w, h, false), w, h));
            }
        }
        /// A clip as it is taken: these of its frames at this size, and its sound for as long as they last.
        struct Clip<'a> {
            frames: &'a crate::video::Frames,
            taken: Vec<usize>,
            size: (usize, usize),
            sound: Option<Arc<crate::video::Audio>>,
        }
        impl Clip<'_> {
            fn frame(&self, i: usize) -> Result<Vec<f32>> {
                let ((w, h), (cw, ch)) = (self.frames.size(), self.size);
                let rgb = self.frames.get(self.taken[i])?;
                Ok(crate::resize::to_canvas(&rgb, w as usize, h as usize, cw, ch, false))
            }
        }
        let mut clips = Vec::new();
        let (mut said, mut silent) = (vec![], vec![]);
        for name in crate::nodes::H3_VIDEOS {
            let Some(Value::Video(v)) = a.wire(name)? else {
                continue;
            };
            let n = clips.len() + 1;
            let Some(taken) = video::clip_frames(v.frames.len(), v.fps(), s.video_frames()) else {
                return Err(bad(format!(
                    "Encode H3 references: clip {n} is too short. It has to last 5 frames at {} a second.",
                    video::FPS
                )));
            };
            let (w, h) = v.frames.size();
            let size = video::clip_size(w as usize, h as usize, size, s.w * s.h * 256);
            let seconds = taken.len() as f64 / video::FPS as f64;
            let sound = v.audio.as_ref().filter(|_| audio_vae.is_some()).map(|a| {
                let most = (seconds * a.rate as f64).round() as usize;
                Arc::new(crate::video::Audio {
                    rate: a.rate,
                    channels: a.channels.iter().map(|c| c[..c.len().min(most)].to_vec()).collect(),
                })
            });
            let sound = sound.filter(|s| s.channels.first().is_some_and(|c| !c.is_empty()));
            if v.audio.is_some() && audio_vae.is_none() {
                silent.push(n);
            }
            said.push(format!(
                "clip {n}: {seconds:.1} of {:.1} seconds at {} x {}{}",
                v.frames.len() as f64 / v.fps(),
                size.0,
                size.1,
                if sound.is_some() { ", with its sound" } else { "" }
            ));
            clips.push(Clip {
                frames: &v.frames,
                taken,
                size,
                sound,
            });
        }
        let mut sounds = Vec::new();
        for name in crate::nodes::H3_SOUNDS {
            if let Some(Value::Audio(s)) = a.wire(name)? {
                sounds.push(s.clone());
            }
        }
        if !sounds.is_empty() && audio_vae.is_none() {
            return Err(bad("Encode H3 references: a sound needs the audio VAE".into()));
        }
        if !said.is_empty() {
            (self.ev)(Event::Text {
                node: self.id,
                text: said.join("\n"),
            });
        }
        for n in silent {
            (self.ev)(Event::Notice {
                node: self.id,
                text: format!("Clip {n}'s sound is left out. Wire in the audio VAE to use it."),
            });
        }
        // (the clips' sounds are counted before the others)
        let heard = clips.iter().filter(|c| c.sound.is_some()).count() + sounds.len();
        for (kind, what, count) in [
            ("Picture", "picture", pictures.len()),
            ("Video", "clip", clips.len()),
            ("Audio", "sound", heard),
        ] {
            if let Some(n) = video::unknown_reference(&prompt, kind, count) {
                (self.ev)(Event::Notice {
                    node: self.id,
                    text: format!(
                        "The prompt names <{kind} {n}>, but {} wired in. They are counted as they are wired.",
                        match count {
                            0 => format!("no {what} is"),
                            1 => format!("only one {what} is"),
                            k => format!("only {k} {what}s are"),
                        }
                    ),
                });
            }
        }
        let mut labels = vec![video::Label::Picture; pictures.len()];
        labels.extend(clips.iter().map(|c| video::Label::Clip {
            frames: c.taken.len(),
            sound: c.sound.is_some(),
        }));
        labels.extend(sounds.iter().map(|_| video::Label::Sound));
        // (one after the other, so only one of the encoders and the tower is on the GPU at a time)
        let (mut clip_sounds, mut own_sounds) = (vec![], vec![]);
        if let Some(vae) = audio_vae.filter(|_| heard > 0) {
            let enc = AudioEncoder::load(&vae.path)?;
            let encode = |s: &Arc<crate::video::Audio>| {
                let [left, right] = s.ears(audio_vae::RATE);
                enc.encode(e, [&left, &right])
            };
            for c in &clips {
                clip_sounds.push(c.sound.as_ref().map(encode).transpose()?);
            }
            own_sounds = sounds.iter().map(encode).collect::<Result<Vec<_>>>()?;
        }
        clip_sounds.resize_with(clips.len(), || None);
        let mut refs = Vec::new();
        if !pictures.is_empty() || !clips.is_empty() {
            let enc = FrameEncoder::load(e, &vae.path, !clips.is_empty())?;
            for (px, w, h) in &pictures {
                refs.push(video::Ref::Picture(enc.encode(e, px, *w, *h)?));
            }
            for (c, sound) in clips.iter().zip(clip_sounds) {
                let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
                let video = enc.encode_clip(e, c.taken.len(), &mut |i| c.frame(i), c.size, &mut |k, of| {
                    step(ev, id, stop, k, of, None)
                })?;
                refs.push(video::Ref::Clip { video, sound });
            }
        }
        refs.extend(own_sounds.into_iter().map(video::Ref::Sound));
        let mut seen = Vec::new();
        if !pictures.is_empty() || !clips.is_empty() {
            let tower = te.vision(e)?;
            for (px, w, h) in &pictures {
                seen.push(tower.see(e, px, *w, *h, &mut |_, _| Ok(()))?);
            }
            for c in &clips {
                let frames: Vec<usize> = video::seen_frames(c.taken.len()).collect();
                for pair in frames.chunks(2) {
                    let first = c.frame(pair[0])?;
                    let second = pair.get(1).map(|i| c.frame(*i)).transpose()?;
                    let second = second.as_ref().unwrap_or(&first);
                    seen.push(tower.see_pair(e, [&first, second], c.size.0, c.size.1)?);
                }
            }
        }
        let ids = video::prompt_ids(self.tok, &prompt, &labels)?;
        let (text, spans) = te.encode_pictures(e, &ids, &seen)?;
        let cond = video::Cond::with_references(text, &spans, refs);
        Ok(vec![Value::VideoConditioning(Arc::new(cond))])
    }

    fn load_minimax_latent_upscaler(&mut self) -> Result<Vec<Value>> {
        let ck = Checkpoint::open(self.model_file("file")?)?;
        let up = crate::models::minimax::latent_upscaler::LatentUpscaler::load(self.e, &ck, Residency::Park)?;
        Ok(vec![Value::H3LatentUpscaler(Arc::new(up))])
    }

    fn upscale_video_latent_minimax(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::H3LatentUpscaler(up)), Some(Value::VideoLatent(lat))) =
            (a.wire("latent_upscaler")?, a.wire("latent")?)
        else {
            return Err(bad("Upscale video latent: missing inputs".into()));
        };
        let (w, h) = (a.num("width")? as usize, a.num("height")? as usize);
        if w % 32 != 0 || h % 32 != 0 {
            return Err(bad(format!(
                "Upscale video latent: {w} x {h}; MiniMax-H3 takes sides that are multiples of 32"
            )));
        }
        let [_, _, from_h, from_w] = lat.video.shape.dims4("video latent")?;
        (self.ev)(Event::Text {
            node: self.id,
            text: format!("{} x {} to {w} x {h}", from_w * 16, from_h * 16),
        });
        if (from_w * 16, from_h * 16) == (w, h) {
            return Ok(vec![Value::VideoLatent(lat.clone())]);
        }
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        let video = up.upscale(self.e, &lat.video, [h / 16, w / 16], &mut |k, of| {
            step(ev, id, stop, k, of, None)
        })?;
        Ok(vec![Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video,
            audio: lat.audio.clone(),
            frames: lat.frames,
            fps: lat.fps,
        }))])
    }

    fn empty_video_latent_minimax(&mut self) -> Result<Vec<Value>> {
        use crate::models::minimax::video;
        let (w, h) = (self.a.num("width")? as usize, self.a.num("height")? as usize);
        if w % 32 != 0 || h % 32 != 0 {
            return Err(bad(format!(
                "Empty video latent: {w} x {h}; MiniMax-H3 takes sides that are multiples of 32"
            )));
        }
        let frames = video::frames_for(self.a.num("seconds")? as usize);
        let seconds = |n: usize| n as f64 / video::FPS as f64;
        if !video::TRAINED.contains(&frames) {
            (self.ev)(Event::Notice {
                node: self.id,
                text: format!(
                    "MiniMax-H3 is trained on videos of about {:.0} to {:.0} seconds. This one is {:.2} seconds \
                     ({frames} frames), so it may come out worse.",
                    seconds(*video::TRAINED.start()),
                    seconds(*video::TRAINED.end()),
                    seconds(frames)
                ),
            });
        }
        (self.ev)(Event::Text {
            node: self.id,
            text: format!("{frames} frames, {:.2} seconds", seconds(frames)),
        });
        let s = video::VideoShape::of(w, h, frames);
        Ok(vec![Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video: Tensor::zeros(&self.e.dev, DType::F32, [24, s.frames, s.h, s.w])?,
            audio: Tensor::zeros(&self.e.dev, DType::F32, [32, 2, s.audio])?,
            frames,
            fps: (video::FPS, 1),
        }))])
    }

    fn sample_minimax_video(&mut self) -> Result<Vec<Value>> {
        use crate::models::minimax::video;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::Diffusion(dit)), Some(Value::VideoConditioning(pos)), Some(Value::VideoLatent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let cfg = a.num("cfg")? as f32 / 100.0;
        let shape = video::VideoShape::of_latent(&lat0.video, &lat0.audio)?;
        let seed = a.num("seed")? as u64;
        for c in [Some(pos), wired_video_cond(a.wire("negative")?)].into_iter().flatten() {
            if let Some(why) = c.misfit(&shape) {
                return Err(bad(format!("Sample: {why}")));
            }
        }
        let neg = match wired_video_cond(a.wire("negative")?) {
            Some(c) if cfg != 1.0 => Some(dit.video_prompt(e, c, &shape, seed)?),
            _ => None,
        };
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &video::SAMPLING,
            Some(crate::formats::MINIMAX_VIDEO),
            a.num("steps")? as usize,
            0,
        )?;
        let x = video::noise(e, &shape, seed)?;
        if !start_latent(e, &x, &video::join(e, &lat0.video, &lat0.audio, &shape)?, &sig)? {
            return Ok(vec![Value::VideoLatent(lat0.clone())]);
        }
        let g = video::Guidance {
            cond: &dit.video_prompt(e, pos, &shape, seed)?,
            uncond: neg.as_ref(),
            cfg,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        video::sample(e, dit, kind, &g, &shape, &x, &sig, seed, |k, of, p| {
            step(ev, id, stop, k, of, p)
        })?;
        let (video, audio) = video::split(e, &x, &shape)?;
        Ok(vec![Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video,
            audio,
            frames: lat0.frames,
            fps: lat0.fps,
        }))])
    }

    fn decode_video_minimax(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let (Some(Value::VideoVae(vae)), Some(Value::VideoLatent(lat))) = (a.wire("vae")?, a.wire("latent")?) else {
            return Err(bad("Decode video: missing inputs".into()));
        };
        // (the sound first: it takes seconds, so a GPU found too full for it has cost no frames)
        let audio = match a.wire("audio_vae")? {
            Some(Value::AudioVae(v)) => Some(Arc::new(crate::video::Audio {
                rate: crate::models::minimax::audio_vae::RATE,
                channels: v.decode(e, &lat.audio)?,
            })),
            _ => None,
        };
        let [_, _, h, w] = lat.video.shape.dims4("video latent")?;
        let mut frames = crate::video::Frames::new(w as u32 * 16, h as u32 * 16);
        let (id, stop, ev, of) = (self.id, self.stop, &mut *self.ev, lat.frames);
        vae.decode(e, &lat.video, &mut |rgb| {
            frames.push(rgb)?;
            step(ev, id, stop, frames.len(), of, None)
        })?;
        Ok(vec![Value::Video(crate::video::Video {
            frames: Arc::new(frames),
            fps: lat.fps,
            audio,
        })])
    }

    // ---- LTX-2.5 ----

    fn load_ltx(&mut self) -> Result<Vec<Value>> {
        let dit = ltx::dit::Dit::load(self.e, self.model_file("file")?, Residency::Park)?;
        Ok(vec![Value::LtxDiffusion(Arc::new(dit))])
    }

    fn load_ltx_text_encoder(&mut self) -> Result<Vec<Value>> {
        let te = ltx::te::TextEncoder::load(self.e, self.model_file("file")?, Residency::Park)?;
        Ok(vec![Value::LtxTextEncoder(Arc::new(te))])
    }

    fn load_ltx_video_vae(&mut self) -> Result<Vec<Value>> {
        let ck = Checkpoint::open(self.model_file("file")?)?;
        let vae = ltx::video_decoder::VideoDecoder::load(self.e, &ck, Residency::Park)?;
        Ok(vec![Value::LtxVideoVae(Arc::new(vae))])
    }

    fn load_ltx_audio_vae(&mut self) -> Result<Vec<Value>> {
        let ck = Checkpoint::open(self.model_file("file")?)?;
        Ok(vec![Value::LtxAudioVae(Arc::new(ltx::sound_vae::SoundVae::load(&ck)?))])
    }

    fn load_ltx_latent_upscaler(&mut self) -> Result<Vec<Value>> {
        let ck = Checkpoint::open(self.model_file("file")?)?;
        let up = ltx::latent_upscaler::LatentUpscaler::load(self.e, &ck, Residency::Park)?;
        Ok(vec![Value::LtxLatentUpscaler(Arc::new(up))])
    }

    fn lora_ltx(&mut self) -> Result<Vec<Value>> {
        let Some(Value::LtxDiffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let strength = self.a.num("strength")? as f32 / 100.0;
        let dit = dit.with_lora(self.e, self.model_file("lora")?, strength)?;
        Ok(vec![Value::LtxDiffusion(Arc::new(dit))])
    }

    fn empty_video_latent_ltx(&mut self) -> Result<Vec<Value>> {
        let (w, h) = (self.a.num("width")? as usize, self.a.num("height")? as usize);
        if w % ltx::dit::PIXELS != 0 || h % ltx::dit::PIXELS != 0 {
            return Err(bad(format!(
                "Empty video latent: {w} x {h}; LTX-2.5 takes sides that are multiples of 32"
            )));
        }
        let fps = self.a.num("fps")? as usize;
        let frames = ltx::sampler::frames_for(self.a.num("seconds")? as usize, fps);
        let seconds = frames as f64 / fps as f64;
        // (past it the model's sense of time runs out: `dit::REACH`)
        if (frames - 1) as f64 / fps as f64 > 20.0 {
            (self.ev)(Event::Notice {
                node: self.id,
                text: format!(
                    "LTX-2.5 makes videos of up to 20 seconds. This one is {seconds:.2} seconds ({frames} frames), so \
                     it may come out worse."
                ),
            });
        }
        (self.ev)(Event::Text {
            node: self.id,
            text: format!("{frames} frames, {seconds:.2} seconds"),
        });
        Ok(vec![self.empty_ltx(w, h, frames, (fps as u32, 1))?])
    }

    /// A latent video with nothing in it yet.
    fn empty_ltx(&self, w: usize, h: usize, frames: usize, fps: (u32, u32)) -> Result<Value> {
        let v = ltx::dit::Video::of(w, h, frames, fps.0 as f32 / fps.1 as f32);
        Ok(Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video: Tensor::zeros(&self.e.dev, DType::F32, [ltx::dit::CH, v.frames, v.h, v.w])?,
            audio: Tensor::zeros(
                &self.e.dev,
                DType::F32,
                [ltx::dit::SOUND_CH, v.sound, ltx::dit::SOUND_BINS],
            )?,
            frames,
            fps,
        })))
    }

    /// The latent's size and frame rate at the length the duration model gives the prompt.
    fn suggest_length(&mut self) -> Result<Vec<Value>> {
        use ltx::duration::{Duration, frames_within};
        let a = &self.a;
        let (Some(Value::LtxDiffusion(dit)), Some(Value::LtxConditioning(cond)), Some(Value::VideoLatent(lat))) =
            (a.wire("diffusion_model")?, a.wire("conditioning")?, a.wire("latent")?)
        else {
            return Err(bad("Suggest video length: missing inputs".into()));
        };
        let (least, most) = (a.num("shortest")? as f64 / 100.0, a.num("longest")? as f64 / 100.0);
        if least > most {
            return Err(bad(format!(
                "Suggest video length: the shortest, {least} seconds, is over the longest, {most}"
            )));
        }
        let model = Duration::load(&Checkpoint::open(self.model_file("file")?)?)?;
        let prompt = dit.prompt(self.e, &cond.text)?;
        let seconds = model.seconds(&prompt.video.to_f32()?, &prompt.sound.to_f32()?)?;
        let fps = lat.fps.0 as f64 / lat.fps.1 as f64;
        let frames = frames_within(seconds, fps, least, most);
        (self.ev)(Event::Text {
            node: self.id,
            text: format!(
                "{seconds:.2} seconds suggested\n{frames} frames, {:.2} seconds",
                frames as f64 / fps
            ),
        });
        let v = ltx_video(lat)?;
        let size = |n: usize| n * ltx::dit::PIXELS;
        Ok(vec![self.empty_ltx(size(v.w), size(v.h), frames, lat.fps)?])
    }

    /// The prompt, and the frames held, which the text encoder does not see.
    fn encode_video_ltx(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let Some(Value::LtxTextEncoder(te)) = a.wire("text_encoder")? else {
            return Err(bad("Encode video prompt: no text encoder".into()));
        };
        let mut cond = ltx::sampler::Cond {
            text: te.encode(e, &a.text_or("prompt")?)?,
            held: vec![],
            heard: vec![],
        };
        let frames = [(a.wire("first_frame")?, 0), (a.wire("last_frame")?, -1)];
        if frames.iter().any(|f| f.0.is_some()) {
            let (Some(Value::VideoLatent(lat)), Some(Value::LtxVideoVae(vae))) = (a.wire("latent")?, a.wire("vae")?)
            else {
                return Err(bad(
                    "Encode video prompt: a first or last frame needs the latent and the VAE".into(),
                ));
            };
            let strength = a.num("strength")? as f32 / 100.0;
            let enc = ltx::frame_encoder::FrameEncoder::load(e, &Checkpoint::open(&vae.path)?, false)?;
            for (image, frame) in frames {
                if let Some(image) = image {
                    let held = held_frame(e, &enc, lat, image, frame, strength)?;
                    cond = cond.hold(held).0;
                }
            }
        }
        Ok(vec![Value::LtxConditioning(Arc::new(cond))])
    }

    /// An image, a clip or a sound held from a frame of the video on, beside what the conditioning holds already.
    fn frame_guide_ltx(&mut self) -> Result<Vec<Value>> {
        use ltx::sampler as ls;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::LtxConditioning(cond)), Some(Value::VideoLatent(lat)), Some(Value::LtxVideoVae(vae))) =
            (a.wire("conditioning")?, a.wire("latent")?, a.wire("vae")?)
        else {
            return Err(bad("Frame guide: missing inputs".into()));
        };
        let (image, clip, sound) = (a.wire("image")?, a.wire("video")?, a.wire("audio")?);
        if image.is_some() && clip.is_some() {
            return Err(bad(ONE_OF_THEM.into()));
        }
        if image.is_none() && clip.is_none() && sound.is_none() {
            return Err(bad("Frame guide: wire in an image, a clip or a sound to hold".into()));
        }
        let audio_vae = match a.wire("audio_vae")? {
            Some(Value::LtxAudioVae(vae)) => Some(vae),
            _ => None,
        };
        let v = ltx_video(lat)?;
        let fps = v.fps as f64;
        let mut cond = (**cond).clone();
        let (mut said, mut silent) = (vec![], false);
        // (the sound to hold, the frame it begins at and how many it lasts at most)
        let mut to_hear = match sound {
            Some(Value::Audio(sound)) => {
                let at = frame_of(a.num("frame")?, lat.frames)?;
                Some((sound.clone(), at, lat.frames - at))
            }
            _ => None,
        };
        if to_hear.is_some() && audio_vae.is_none() {
            return Err(bad("Frame guide: a sound needs the audio VAE".into()));
        }
        if let Some(image) = image {
            let enc = ltx::frame_encoder::FrameEncoder::load(e, &Checkpoint::open(&vae.path)?, false)?;
            let strength = a.num("strength")? as f32 / 100.0;
            let gone;
            (cond, gone) = cond.hold(held_frame(e, &enc, lat, image, a.num("frame")?, strength)?);
            said.extend(gave_way(["what was"; 2], &gone));
        }
        if let Some(Value::Video(clip)) = clip {
            let asked = frame_of(a.num("frame")?, lat.frames)?;
            let Some((at, taken)) = ls::clip_frames(clip.frames.len(), clip.fps(), asked, lat.frames, fps) else {
                return Err(bad(format!(
                    "Frame guide: the clip is too short. It has to last 9 frames at the video's {fps} a second, or 8 where \
                     it does not begin the video."
                )));
            };
            let n = taken.len();
            match (&clip.audio, audio_vae) {
                (Some(own), Some(_)) if to_hear.is_none() => to_hear = Some((own.clone(), at, n)),
                (Some(_), None) => silent = true,
                _ => {}
            }
            said.push(format!(
                "{:.1} of the clip's {:.1} seconds held, frames {at} to {}",
                n as f64 / fps,
                clip.frames.len() as f64 / clip.fps(),
                at + n - 1
            ));
            if at != asked {
                said.push(format!(
                    "A clip begins at frame 0, 1, 9, 17... (8 apart): {at}, not {asked}"
                ));
            }
            let (w, h) = (v.w * ltx::dit::PIXELS, v.h * ltx::dit::PIXELS);
            let (pw, ph) = clip.frames.size();
            let mut frame = |i: usize| {
                let rgb = clip.frames.get(taken[i])?;
                Ok(crate::resize::to_canvas(&rgb, pw as usize, ph as usize, w, h, true))
            };
            let strength = a.num("strength")? as f32 / 100.0;
            let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
            let enc = ltx::frame_encoder::FrameEncoder::load(e, &Checkpoint::open(&vae.path)?, true)?;
            let latent = enc.encode_clip(e, n, at > 0, &mut frame, (w, h), &mut |k, of| {
                step(ev, id, stop, k, of, None)
            })?;
            let gone;
            (cond, gone) = cond.hold(ls::Held {
                frame: at,
                frames: n,
                latent,
                strength,
            });
            said.extend(gave_way(["what was"; 2], &gone));
        }
        // (a track may be empty)
        let to_hear = to_hear.filter(|(s, ..)| s.channels.first().is_some_and(|c| !c.is_empty()));
        if let (Some((sound, at, n)), Some(vae)) = (to_hear, audio_vae) {
            use ltx::sound_encoder::{RATE, SoundEncoder};
            let start = (at as f64 / fps * RATE as f64).round() as usize;
            // (as much of it as is held, and a second more for what the encoder hears ahead)
            let sound = beginning(&sound, n as f64 / fps + 1.0);
            let ears = sound.ears(RATE);
            let enc = SoundEncoder::load(&Checkpoint::open(&vae.path)?)?;
            let end = ((at + n) as f64 / fps * ltx::dit::SOUND_RATE as f64).round() as usize;
            let Some((at, latent)) = enc.encode_at(e, [&ears[0], &ears[1]], start, end.min(v.sound))? else {
                return Err(bad(format!("Frame guide: no sound is left from frame {at} on")));
            };
            said.push(format!(
                "{:.1} seconds of sound held",
                latent.shape.0[1] as f64 / ltx::dit::SOUND_RATE as f64
            ));
            let gone;
            (cond, gone) = cond.hold_sound(ls::HeldSound { at, latent });
            for k in gone {
                said.push(format!("In place of the sound held before at {:.1} seconds", k.from()));
            }
        }
        if !said.is_empty() {
            (self.ev)(Event::Text {
                node: self.id,
                text: said.join("\n"),
            });
        }
        if silent {
            (self.ev)(Event::Notice {
                node: self.id,
                text: SILENT_CLIP.into(),
            });
        }
        Ok(vec![Value::LtxConditioning(Arc::new(cond))])
    }

    /// An image, a clip or a sound held from a frame of the video on, beside what the conditioning holds already.
    fn frame_guide_minimax(&mut self) -> Result<Vec<Value>> {
        use crate::models::minimax::{audio_encoder::AudioEncoder, audio_vae, frame_encoder::FrameEncoder, video};
        let (a, e) = (&self.a, self.e);
        let (Some(Value::VideoConditioning(cond)), Some(Value::VideoLatent(lat)), Some(Value::VideoVae(vae))) =
            (a.wire("conditioning")?, a.wire("latent")?, a.wire("vae")?)
        else {
            return Err(bad("Frame guide: missing inputs".into()));
        };
        let audio_vae = match a.wire("audio_vae")? {
            Some(Value::AudioVae(vae)) => Some(vae),
            _ => None,
        };
        let (image, sound) = (a.wire("image")?, a.wire("audio")?);
        let clip = match a.wire("video")? {
            Some(Value::Video(v)) => Some(v),
            _ => None,
        };
        if image.is_some() && clip.is_some() {
            return Err(bad(ONE_OF_THEM.into()));
        }
        if image.is_none() && clip.is_none() && sound.is_none() {
            return Err(bad("Frame guide: wire in an image, a clip or a sound to hold".into()));
        }
        let s = video::VideoShape::of_latent(&lat.video, &lat.audio)?;
        let (w, h) = (s.w * 16, s.h * 16);
        let at = frame_of(a.num("frame")?, lat.frames)?;
        let mut cond = (**cond).clone();
        let (mut said, mut silent) = (vec![], false);
        // (the sound to hold and the latent frames of it there is room for)
        let mut to_hear = match sound {
            Some(Value::Audio(s0)) => Some((s0.clone(), (3 * s.audio).saturating_sub(5 * at) / 3)),
            _ => None,
        };
        if to_hear.is_some() && audio_vae.is_none() {
            return Err(bad("Frame guide: a sound needs the audio VAE".into()));
        }
        let mut gone = vec![];
        if let Some(image) = image {
            let px = cut_to(image, (w, h))?;
            let latent = FrameEncoder::load(e, &vae.path, false)?.encode(e, &px, w, h)?;
            (cond, gone) = cond.hold(video::Held { frame: at, latent });
        }
        if let Some(v) = clip {
            let room = lat.frames - at;
            let Some(taken) = video::clip_frames(v.frames.len(), v.fps(), room) else {
                return Err(bad(if room < 5 {
                    format!("Frame guide: a clip is at least 5 frames, and {room} are left from frame {at} on")
                } else {
                    format!(
                        "Frame guide: the clip is too short. It has to last 5 frames at {} a second.",
                        video::FPS
                    )
                }));
            };
            let n = taken.len();
            match (&v.audio, audio_vae) {
                (Some(own), Some(_)) if to_hear.is_none() => {
                    to_hear = Some((own.clone(), video::sound_within(n)));
                }
                (Some(_), None) => silent = true,
                _ => {}
            }
            said.push(format!(
                "{:.1} of the clip's {:.1} seconds held, frames {at} to {}",
                n as f64 / video::FPS as f64,
                v.frames.len() as f64 / v.fps(),
                at + n - 1
            ));
            let (pw, ph) = v.frames.size();
            let mut frame = |i: usize| {
                let rgb = v.frames.get(taken[i])?;
                Ok(crate::resize::to_canvas(&rgb, pw as usize, ph as usize, w, h, true))
            };
            let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
            let enc = FrameEncoder::load(e, &vae.path, true)?;
            let latent = enc.encode_clip(e, n, &mut frame, (w, h), &mut |k, of| step(ev, id, stop, k, of, None))?;
            (cond, gone) = cond.hold(video::Held { frame: at, latent });
        }
        said.extend(gave_way(["what was"; 2], &gone));
        // (a track may be empty)
        let to_hear = to_hear.filter(|(s, _)| s.channels.first().is_some_and(|c| !c.is_empty()));
        if let (Some((sound, room)), Some(vae)) = (to_hear, audio_vae) {
            if room == 0 {
                return Err(bad(format!("Frame guide: no sound is left from frame {at} on")));
            }
            // (some more than there is room for, so that what is cut off ends nothing that is heard)
            let sound = beginning(&sound, (room + SOUND_PAST) as f64 / video::AUDIO_RATE as f64);
            let [left, right] = sound.ears(audio_vae::RATE);
            let latent = AudioEncoder::load(&vae.path)?.encode(e, [&left, &right])?;
            let held = video::HeldSound::cut(e, at, &latent, room)?;
            said.push(format!(
                "{:.1} seconds of sound held",
                held.latent.shape.0[2] as f64 / video::AUDIO_RATE as f64
            ));
            let gone;
            (cond, gone) = cond.hold_sound(held);
            said.extend(gave_way(["the sound", "the sounds"], &gone));
        }
        if clip.is_some() || sound.is_some() || !said.is_empty() {
            (self.ev)(Event::Text {
                node: self.id,
                text: said.join("\n"),
            });
        }
        if silent {
            (self.ev)(Event::Notice {
                node: self.id,
                text: SILENT_CLIP.into(),
            });
        }
        Ok(vec![Value::VideoConditioning(Arc::new(cond))])
    }

    fn sample_ltx(&mut self) -> Result<Vec<Value>> {
        use ltx::sampler as ls;
        let (a, e) = (&self.a, self.e);
        let (Some(Value::LtxDiffusion(dit)), Some(Value::LtxConditioning(pos)), Some(Value::VideoLatent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let v = ltx_video(lat0)?;
        if let Some(why) = pos.misfit(&v) {
            return Err(bad(format!("Sample: {why}")));
        }
        let (cfg, sound_cfg) = (a.num("cfg")? as f32 / 100.0, a.num("audio_cfg")? as f32 / 100.0);
        let (kind, sig) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &ls::SAMPLING,
            Some(crate::formats::LTX),
            a.num("steps")? as usize,
            v.frames * v.h * v.w,
        )?;
        let seed = a.num("seed")? as u64;
        let start = ls::Start::new(e, &v, (&lat0.video, &lat0.audio), &pos.held, &pos.heard)?;
        let x = ls::noise(e, &start.v, seed)?;
        if !start_latent(e, &x, &start.latents, &sig)? {
            return Ok(vec![Value::VideoLatent(lat0.clone())]);
        }
        // (the frames held are the video's, whichever prompt: a negative one's own are not used)
        let uncond = match a.wire("negative")? {
            Some(Value::LtxConditioning(c)) if cfg != 1.0 || sound_cfg != 1.0 => Some(dit.prompt(e, &c.text)?),
            _ => None,
        };
        let g = ls::Guidance {
            cond: &dit.prompt(e, &pos.text)?,
            uncond: uncond.as_ref(),
            cfg,
            sound_cfg,
        };
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        ls::sample(e, dit, &g, &start, kind, &x, &sig, seed, &mut |k, of, p| {
            step(ev, id, stop, k, of, p)
        })?;
        let (video, audio) = start.split(e, &x)?;
        Ok(vec![Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video,
            audio,
            frames: lat0.frames,
            fps: lat0.fps,
        }))])
    }

    fn upscale_video_latent_ltx(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::LtxLatentUpscaler(up)), Some(Value::VideoLatent(lat)), Some(Value::LtxVideoVae(vae))) =
            (a.wire("latent_upscaler")?, a.wire("latent")?, a.wire("vae")?)
        else {
            return Err(bad("Upscale video latent: missing inputs".into()));
        };
        let video = up.upscale(self.e, &lat.video, &vae.mean, &vae.std)?;
        let [_, _, h, w] = video.shape.dims4("video latent")?;
        (self.ev)(Event::Text {
            node: self.id,
            text: format!("{} x {}", w * ltx::dit::PIXELS, h * ltx::dit::PIXELS),
        });
        Ok(vec![Value::VideoLatent(Arc::new(crate::exec::VideoLatent {
            video,
            audio: lat.audio.clone(),
            frames: lat.frames,
            fps: lat.fps,
        }))])
    }

    fn decode_video_ltx(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let (Some(Value::LtxVideoVae(vae)), Some(Value::VideoLatent(lat))) = (a.wire("vae")?, a.wire("latent")?) else {
            return Err(bad("Decode video: missing inputs".into()));
        };
        // (the sound first: it takes little, so a GPU found too full for it has cost no frames)
        let audio = match a.wire("audio_vae")? {
            Some(Value::LtxAudioVae(v)) => Some(Arc::new(crate::video::Audio {
                rate: ltx::sound_vae::RATE,
                channels: v.decode(e, &lat.audio)?,
            })),
            _ => None,
        };
        let [_, _, h, w] = lat.video.shape.dims4("video latent")?;
        let side = |n: usize| (n * ltx::dit::PIXELS) as u32;
        let mut frames = crate::video::Frames::new(side(w), side(h));
        let (id, stop, ev, of) = (self.id, self.stop, &mut *self.ev, lat.frames);
        vae.decode(e, &lat.video, &mut |rgb| {
            frames.push(rgb)?;
            step(ev, id, stop, frames.len(), of, None)
        })?;
        Ok(vec![Value::Video(crate::video::Video {
            frames: Arc::new(frames),
            fps: lat.fps,
            audio,
        })])
    }

    // ---- MOSS-Image ----

    fn encode_text_moss(&mut self) -> Result<Vec<Value>> {
        let Some(Value::MossTextEncoder(te)) = self.a.wire("text_encoder")? else {
            return Err(bad("Encode text: no text encoder".into()));
        };
        Ok(vec![Value::MossConditioning(Arc::new(MossCond {
            ctx: te.encode(self.e, &self.a.text_or("prompt")?)?,
            control: None,
            refs: vec![],
        }))])
    }

    fn empty_latent_moss(&mut self) -> Result<Vec<Value>> {
        // an image wired: its size (as Encode edit takes it: multiples of 16 kept)
        let (w, h) = match self.a.wire("image")? {
            Some(Value::Image { w, h, .. }) => (*w as usize / 16 * 16, *h as usize / 16 * 16),
            _ => (self.a.num("width")? as usize, self.a.num("height")? as usize),
        };
        if w % 16 != 0 || h % 16 != 0 || w == 0 || h == 0 {
            return Err(bad(format!(
                "Empty latent: {w} x {h}; MOSS-Image takes sides that are multiples of 16"
            )));
        }
        Ok(vec![latent(Tensor::zeros(
            &self.e.dev,
            DType::F32,
            [moss::dit::CH, h / 16, w / 16],
        )?)])
    }

    fn sample_moss(&mut self) -> Result<Vec<Value>> {
        let (a, e) = (&self.a, self.e);
        let (Some(Value::MossDiffusion(dit)), Some(Value::MossConditioning(pos)), Some(Value::Latent(lat0))) =
            (a.wire("diffusion_model")?, a.wire("positive")?, a.wire("latent")?)
        else {
            return Err(bad("Sample: missing inputs".into()));
        };
        let cfg = a.num("cfg")? as f32 / 100.0;
        // (at 1 the guided prediction is the prompt's own: the negative one is not asked for)
        let neg_c = match a.wire("negative")? {
            Some(Value::MossConditioning(c)) if cfg != 1.0 => Some(c.clone()),
            _ => None,
        };
        let neg = neg_c.as_ref().map(|c| &c.ctx);
        // the control comes with the positive prompt (ControlMOSS adds it to both)
        let control = pos.control.as_ref().map(|(t, start, end)| moss::sampler::Control {
            latents: t,
            start: *start,
            end: *end,
        });
        if control.is_some() && dit.control_channels() == 0 {
            return Err(bad("Sample: the conditioning has control maps, but the model has no control adapter (add the colour/depth control LoRA)".into()));
        }
        let [_, lh, lw] = lat0.shape.dims3("latent")?;
        let x = moss::sampler::noise(e, lh, lw, a.num("seed")? as u32)?;
        let inpaint = inpaint_for(e, lat0, &x)?;
        let steps = a.num("steps")? as usize;
        let slg = match a.choice("skip_layer_guidance")? {
            1 => Some(moss::sampler::Slg {
                layer: 22,
                start: 0.0,
                end: 0.5,
            }),
            _ => None,
        };
        // reference images: their keys and values from this model, once (shared when both prompts have the same)
        let pos_refs = if pos.refs.is_empty() {
            None
        } else {
            Some(dit.reference_kv(e, &pos.refs)?)
        };
        let neg_refs = match &neg_c {
            Some(c) if !c.refs.is_empty() => {
                if same_latents(&c.refs, &pos.refs)? {
                    None
                } else {
                    Some(dit.reference_kv(e, &c.refs)?)
                }
            }
            _ => None,
        };
        let shared = neg_c.as_ref().is_some_and(|c| !c.refs.is_empty()) && neg_refs.is_none();
        let uncond_refs = if shared { pos_refs.as_ref() } else { neg_refs.as_ref() };
        let g = moss::sampler::Guidance {
            inpaint: inpaint.as_ref(),
            cond: &pos.ctx,
            uncond: neg,
            cfg,
            slg,
            control,
            refs: pos_refs.as_ref(),
            uncond_refs,
            preview: true,
        };
        let seed = a.num("seed")? as u32;
        let (kind, sigmas) = sampler_and_schedule(
            a.choice("sampler")?,
            a.choice("scheduler")?,
            a.arg("denoise")?,
            &moss::sampler::SAMPLING,
            Some(crate::formats::MOSS),
            steps,
            0,
        )?;
        if !start_latent(e, &x, lat0, &sigmas)? {
            return Ok(vec![Value::Latent(lat0.clone())]);
        }
        let (id, stop, ev) = (self.id, self.stop, &mut *self.ev);
        moss::sampler::sample(
            e,
            dit,
            &x,
            kind,
            &sigmas,
            &g,
            |i| moss::sampler::step_noise(e, &x, seed, i),
            &mut |k: usize, of: usize, _: &Tensor, p: Option<moss::sampler::Preview>| step(ev, id, stop, k, of, p),
        )?;
        Ok(vec![Value::Latent(Latent {
            t: x,
            mask: lat0.mask.clone(),
        })])
    }

    fn encode_edit_moss(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::MossTextEncoder(te)), Some(Value::Flux2Vae(vae))) = (a.wire("text_encoder")?, a.wire("vae")?)
        else {
            return Err(bad("Encode edit: missing inputs".into()));
        };
        let mut refs = Vec::new();
        for v in [a.wire("image")?, a.wire("image_2")?, a.wire("image_3")?] {
            if let Some(Value::Image { rgb, w, h, .. }) = v {
                refs.push(vae.encode(self.e, rgb, *w as usize, *h as usize)?);
            }
        }
        Ok(vec![Value::MossConditioning(Arc::new(MossCond {
            ctx: te.encode(self.e, &a.text_or("prompt")?)?,
            control: None,
            refs,
        }))])
    }

    fn control_moss(&mut self) -> Result<Vec<Value>> {
        let a = &self.a;
        let (Some(Value::MossConditioning(pos)), Some(Value::MossConditioning(neg)), Some(Value::Flux2Vae(vae))) =
            (a.wire("positive")?, a.wire("negative")?, a.wire("vae")?)
        else {
            return Err(bad("ControlMOSS: missing inputs".into()));
        };
        let map = |v: Option<&Value>| match v {
            Some(Value::Image { rgb, w, h, .. }) => Some((rgb.clone(), *w as usize, *h as usize)),
            _ => None,
        };
        let (cm, dm) = (map(a.wire("color_map")?), map(a.wire("depth_map")?));
        let lat = moss::sampler::control_latents(
            self.e,
            vae,
            cm.as_ref().map(|(r, w, h)| (r.as_slice(), *w, *h)),
            dm.as_ref().map(|(r, w, h)| (r.as_slice(), *w, *h)),
            a.num("strength")? as f32 / 100.0,
        )?;
        let (start, end) = (a.num("start")? as f64 / 1000.0, a.num("end")? as f64 / 1000.0);
        if start > end {
            return Err(bad(format!("ControlMOSS: start {start} is after end {end}")));
        }
        let with = |c: &MossCond| {
            Value::MossConditioning(Arc::new(MossCond {
                ctx: c.ctx.clone(),
                control: Some((lat.clone(), start, end)),
                refs: c.refs.clone(),
            }))
        };
        Ok(vec![with(pos), with(neg)])
    }

    fn lora_moss(&mut self) -> Result<Vec<Value>> {
        let Some(Value::MossDiffusion(dit)) = self.a.wire("diffusion_model")? else {
            return Err(bad("LoRA: no diffusion model".into()));
        };
        let path = self.model_file("lora")?;
        Ok(vec![Value::MossDiffusion(Arc::new(dit.with_lora(
            self.e,
            &path,
            self.a.num("strength")? as f32 / 100.0,
        )?))])
    }

    // ---- FLUX.2's latents (MOSS-Image's and FLUX.2 Klein's) ----

    fn encode_image_flux2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux2Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image: missing inputs".into()));
        };
        self.encode_flux(vae, rgb, *w as usize, *h as usize)
    }

    fn decode_flux2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux2Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode: missing inputs".into()));
        };
        self.decode_flux(vae, lat)
    }

    fn decode_tiled_flux2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux2Vae(vae)), Some(Value::Latent(lat))) = (self.a.wire("vae")?, self.a.wire("latent")?)
        else {
            return Err(bad("Decode (tiled): missing inputs".into()));
        };
        let tile = decode_tile(self.a.num("tile_size")?, vae.downscale());
        let (rgb, w, h) = vae.decode_tiled(self.e, lat, tile, &mut tile_progress(self.ev, self.id))?;
        tiled_notice(self.ev, self.id, "decode", None, 1, vae.tiling());
        Ok(vec![image(rgb, w, h)])
    }

    fn encode_image_tiled_flux2(&mut self) -> Result<Vec<Value>> {
        let (Some(Value::Flux2Vae(vae)), Some(Value::Image { rgb, w, h, .. })) =
            (self.a.wire("vae")?, self.a.wire("image")?)
        else {
            return Err(bad("Encode image (tiled): missing inputs".into()));
        };
        let tile = self.a.num("tile_size")? as usize;
        let lat = vae.encode_tiled(
            self.e,
            rgb,
            *w as usize,
            *h as usize,
            tile,
            &mut tile_progress(self.ev, self.id),
        )?;
        tiled_notice(self.ev, self.id, "encode", None, 1, vae.tiling());
        Ok(vec![latent(lat)])
    }

    // ---- the FLUX VAEs' Decode and Encode image, whole or (when the GPU's memory is short) in tiles ----

    /// A FLUX.1 or FLUX.2 VAE's decode, tiled (tiles of 64 latent cells, then smaller ones on a card too full for
    /// those) when the whole is too large.
    fn decode_flux(&mut self, vae: &Flux2Vae, lat: &Tensor) -> Result<Vec<Value>> {
        let (e, id) = (self.e, self.id);
        let ev = &mut *self.ev;
        let [_, lh, lw] = lat.shape.dims3("latent")?;
        let k = vae.downscale();
        let ((rgb, w, h), tiled) = untiled_or_tiled(
            e,
            |t| match t {
                None => vae.decode_bytes(lh * k, lw * k),
                Some(tile) => vae.decode_tiled_bytes(lh * k, lw * k, tile * k),
            },
            || vae.decode(e, lat),
            &DECODE_TILES,
            |tile| vae.decode_tiled(e, lat, tile, &mut tile_progress(ev, id)),
        )?;
        tiled_notice(self.ev, id, "decode", tiled, vae.downscale(), vae.tiling());
        Ok(vec![image(rgb, w, h)])
    }

    /// A FLUX.1 or FLUX.2 VAE's encode, tiled (tiles of 512 pixels, then smaller ones on a card too full for those)
    /// when the whole is too large.
    fn encode_flux(&mut self, vae: &Flux2Vae, rgb: &[u8], w: usize, h: usize) -> Result<Vec<Value>> {
        Ok(vec![latent(self.encode_flux_latent(vae, rgb, w, h)?)])
    }

    /// `encode_flux`'s latent (an edit's reference's too: tiled beside the models kept on the GPU rather than sending
    /// them off).
    fn encode_flux_latent(&mut self, vae: &Flux2Vae, rgb: &[u8], w: usize, h: usize) -> Result<Tensor> {
        let (e, id) = (self.e, self.id);
        let ev = &mut *self.ev;
        let (lat, tiled) = untiled_or_tiled(
            e,
            |t| match t {
                None => vae.encode_bytes(h, w),
                Some(tile) => vae.encode_bytes(tile, tile),
            },
            || vae.encode(e, rgb, w, h),
            &ENCODE_TILES,
            |tile| vae.encode_tiled(e, rgb, w, h, tile, &mut tile_progress(ev, id)),
        )?;
        tiled_notice(self.ev, id, "encode", tiled, 1, vae.tiling());
        Ok(lat)
    }

    // ---- every family's ----

    fn attention(&mut self) -> Result<Vec<Value>> {
        let mode = match self.a.arg("attention")? {
            Arg::Enum(i) => crate::nodes::attention_mode(*i),
            _ => None,
        }
        .ok_or_else(|| bad("Attention: no choice of attention".into()))?;
        Ok(match self.a.wire("diffusion_model")? {
            Some(Value::Diffusion(m)) => vec![Value::Diffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::MossDiffusion(m)) => vec![Value::MossDiffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::KleinDiffusion(m)) => vec![Value::KleinDiffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::ZImageDiffusion(m)) => vec![Value::ZImageDiffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::Krea2Diffusion(m)) => vec![Value::Krea2Diffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::Qi21Diffusion(m)) => vec![Value::Qi21Diffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::IdeogramDiffusion(m)) => vec![Value::IdeogramDiffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::SeedVR2Diffusion(m)) => vec![Value::SeedVR2Diffusion(Arc::new(m.with_attention(mode)))],
            Some(Value::LtxDiffusion(m)) => vec![Value::LtxDiffusion(Arc::new(m.with_attention(mode)))],
            _ => return Err(bad("Attention: no diffusion model".into())),
        })
    }

    /// Both images shown on the node, each at its own size; nothing is written to the output folder.
    fn compare_images(&mut self) -> Result<Vec<Value>> {
        // (both made before either is sent, so the node never shows a new image against an old one for long)
        let mut both = Vec::new();
        for (input, image) in [
            ("image_a", self.a.wire("image_a")?),
            ("image_b", self.a.wire("image_b")?),
        ] {
            let Some(Value::Image { rgb, alpha, w, h }) = image else {
                return Err(bad(format!("Compare images: no {}", input.replace('_', " "))));
            };
            let png = match alpha {
                Some(a) => crate::png::encode_text(&with_alpha(rgb, a), 4, *w, *h, &[])?,
                None => crate::png::encode_rgb_text(rgb, *w, *h, &[])?,
            };
            both.push((input, png));
        }
        for (input, png) in both {
            (self.ev)(Event::Shown {
                node: self.id,
                input,
                png: Arc::new(png),
            });
        }
        Ok(vec![])
    }

    fn save_image(&mut self, saved: &mut u32) -> Result<Vec<Value>> {
        let Some(Value::Image { rgb, alpha, w, h }) = self.a.wire("image")? else {
            return Err(bad("SaveImage: no image".into()));
        };
        let prefix = self.a.text("filename_prefix")?;
        // png, webp, tiff, qoi (all lossless)
        let format = self.a.choice("format")?;
        let ext = match format {
            1 => "webp",
            2 => "tif",
            3 => "qoi",
            _ => "png",
        };
        let path = self.next_file("SaveImage", &prefix, ext, saved)?;
        let graph = self.graph_text();
        // (with its alpha, RGBA, when the picture has one)
        let rgba = |a: &[u8]| with_alpha(rgb, a);
        let file = match (format, alpha) {
            (1, Some(a)) => crate::picture::encode_webp(&rgba(a), 4, *w, *h, &graph)?,
            (1, None) => crate::picture::encode_webp(rgb, 3, *w, *h, &graph)?,
            (2, Some(a)) => crate::picture::encode_tiff(&rgba(a), 4, *w, *h, &graph)?,
            (2, None) => crate::picture::encode_tiff(rgb, 3, *w, *h, &graph)?,
            (3, Some(a)) => crate::picture::encode_qoi(&rgba(a), 4, *w, *h)?,
            (3, None) => crate::picture::encode_qoi(rgb, 3, *w, *h)?,
            (_, Some(a)) => crate::png::encode_text(&rgba(a), 4, *w, *h, &[("pixelago", &graph)])?,
            (_, None) => crate::png::encode_rgb_text(rgb, *w, *h, &[("pixelago", &graph)])?,
        };
        std::fs::write(&path, file)?;
        (self.ev)(Event::Image {
            node: self.id,
            path: path.clone(),
            png: Arc::new(std::fs::read(&path)?),
        });
        Ok(vec![])
    }

    /// The next numbered file of `prefix` in the output folder that is not there yet (the count starts again when the
    /// engine does: nothing is overwritten). The prefix comes from the graph: it may name a folder inside the output
    /// folder, which is made if it is not there, and nothing outside it.
    fn next_file(&self, node: &str, prefix: &str, ext: &str, saved: &mut u32) -> Result<std::path::PathBuf> {
        loop {
            *saved += 1;
            let p = self
                .cfg
                .out_dir
                .file(&format!("{prefix}_{:05}.{ext}", *saved))
                .map_err(|_| {
                    bad(format!(
                        "{node}: the filename prefix {prefix:?} must stay inside the output folder ({})",
                        pixelago_protocol::NAME_RULE
                    ))
                })?;
            if !p.exists() {
                if let Some(dir) = p.parent() {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| bad(format!("{node}: cannot make the folder of {prefix:?}: {e}")))?;
                }
                return Ok(p);
            }
        }
    }

    /// The graph running (with the frontend's layout, its loaders generic as it was written), for a saved file to
    /// reopen it from.
    fn graph_text(&self) -> String {
        serde_json::to_string(&pixelago_protocol::graph_core::unresolve(self.specs, self.g)).unwrap_or_default()
    }

    // ---- video ----

    fn get_video_frame(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Video(v)) = self.a.wire("video")? else {
            return Err(bad("Get video frame: no video".into()));
        };
        let (k, n) = (self.a.num("frame")?, v.frames.len());
        let at = if k < 0 { k + n as i64 } else { k };
        if !(0..n as i64).contains(&at) {
            return Err(bad(format!(
                "Get video frame: there is no frame {k}: the video has {n} (0 to {}, or -1 to -{n} from the end)",
                n as i64 - 1
            )));
        }
        let (w, h) = v.frames.size();
        Ok(vec![image(v.frames.get(at as usize)?.into_owned(), w, h)])
    }

    fn get_video_audio(&mut self) -> Result<Vec<Value>> {
        let Some(Value::Video(v)) = self.a.wire("video")? else {
            return Err(bad("Get video audio: no video".into()));
        };
        match &v.audio {
            Some(a) => Ok(vec![Value::Audio(a.clone())]),
            None => Err(bad("Get video audio: the video has no sound".into())),
        }
    }

    fn save_audio(&mut self, saved: &mut u32) -> Result<Vec<Value>> {
        let Some(Value::Audio(sound)) = self.a.wire("audio")? else {
            return Err(bad("Save audio: no sound".into()));
        };
        let sound = sound.clone();
        let prefix = self.a.text("filename_prefix")?;
        let wav = self.a.choice("format")? == 1;
        let graph = self.graph_text();
        let file = if wav {
            crate::sound::write_wav(&sound, &graph).ok_or_else(|| {
                bad("Save audio: the sound is too long for a wav, which holds 4 GB: save it as flac".into())
            })?
        } else {
            let (n, rate) = (sound.channels.len(), sound.rate);
            if n > crate::flac::MOST_CHANNELS {
                return Err(bad(format!(
                    "Save audio: the sound has {n} channels, and a flac holds 8: save it as wav"
                )));
            }
            crate::flac::encode(&sound.channels, rate, &graph)
        };
        let path = self.next_file("Save audio", &prefix, if wav { "wav" } else { "flac" }, saved)?;
        std::fs::write(&path, &file)?;
        self.show_sound(&sound);
        (self.ev)(Event::File {
            node: self.id,
            path,
            size: file.len() as u64,
        });
        Ok(vec![])
    }

    fn save_video(&mut self, saved: &mut u32) -> Result<Vec<Value>> {
        let Some(Value::Video(v)) = self.a.wire("video")? else {
            return Err(bad("SaveVideo: no video".into()));
        };
        let prefix = self.a.text("filename_prefix")?;
        let quality = crate::video::QUALITIES
            .get(self.a.choice("quality")? as usize)
            .ok_or_else(|| bad("SaveVideo: no such quality".into()))?
            .1;
        let path = self.next_file("SaveVideo", &prefix, "mp4", saved)?;
        let graph = self.graph_text();
        let frames = v.frames.len();
        let (id, ev, stop) = (self.id, &mut *self.ev, self.stop);
        let size = crate::video::save(self.e, v, quality, &graph, &path, &mut |k| {
            step(ev, id, stop, k, frames, None)
        })?;
        let (w, h) = v.frames.size();
        (self.ev)(Event::Video {
            node: self.id,
            path,
            about: VideoFile {
                size,
                // (as saved: H.264's colours take even sides)
                w: w & !1,
                h: h & !1,
                frames: frames as u32,
                fps: v.fps(),
                sound: v.audio.is_some(),
            },
            poster: Arc::new(crate::video::poster(&v.frames, 0)?),
        });
        Ok(vec![])
    }
}

/// RGB bytes with an alpha channel put beside them: RGBA.
fn with_alpha(rgb: &[u8], alpha: &[u8]) -> Vec<u8> {
    rgb.chunks(3)
        .zip(alpha)
        .flat_map(|(c, &a)| [c[0], c[1], c[2], a])
        .collect()
}

/// A reference picture's size as Ideogram 4.6 takes it: scaled down to at most 4096 x 4096 pixels, each side then cut
/// to a multiple of 32 (at least 32).
fn ideogram_ref_size(w: usize, h: usize) -> (usize, usize) {
    let s = (4096.0 * 4096.0 / (w * h) as f64).sqrt().min(1.0);
    (
        ((w as f64 * s) as usize / 32 * 32).max(32),
        ((h as f64 * s) as usize / 32 * 32).max(32),
    )
}

#[cfg(test)]
mod video_tests {
    use super::*;
    use crate::folder::Folder;
    use crate::video::{Audio, Frames, Video};
    use pixelago_protocol::{GraphNode, Input};

    /// Runs a node as the executor does: its wires' values, its other inputs (all in the catalogue's order), and its
    /// texts. The file it saves goes to `dir`.
    fn run_node(
        e: &crate::Engine,
        dir: &std::path::Path,
        (name, op): (&str, Op),
        wired: &[Option<Value>],
        args: &[Arg],
        texts: &[String],
    ) -> (Result<Vec<Value>>, Vec<Event>) {
        let cfg = Config {
            models_dir: Folder::new(dir),
            out_dir: Folder::new(dir),
            budget_mb: 0,
            stream_mb: 0,
            input_dir: Folder::new(dir),
        };
        let kinds = crate::nodes::catalog();
        let mut events = Vec::new();
        let r = Node {
            id: 5,
            e,
            cfg: &cfg,
            tok: &Source::Qwen3.load().unwrap(),
            specs: &crate::server::catalog(&kinds),
            g: &Graph::new(vec![]),
            a: Ins {
                id: 5,
                kind: kinds.iter().find(|k| k.name == name).unwrap(),
                args,
                wired,
                texts,
            },
            ev: &mut |e| events.push(e),
            stop: &AtomicBool::new(false),
        }
        .run(op, &mut 0);
        (r, events)
    }

    /// Crop image and Pad image, with and without a mask and alpha.
    #[test]
    fn pictures_are_cropped_and_padded_with_their_masks() {
        let Some(e) = crate::testing::engine() else { return };
        let dir = std::env::temp_dir();
        let rgb: Vec<u8> = (0..4 * 3 * 3).collect();
        let alpha: Vec<u8> = (100..112).collect();
        let picture = image_alpha(rgb.clone(), Some(alpha), 4, 3);
        let wire = || Arg::Wire { node: 1, slot: 0 };
        // (a mask of half its size: 1 on the left)
        let mask = Value::Mask(Arc::new(Mask {
            v: vec![1.0, 0.0],
            w: 2,
            h: 1,
        }));
        let run = |kind, mask: Option<Value>, n: &[u32]| {
            let args: Vec<Arg> = [wire(), wire()]
                .into_iter()
                .chain(n.iter().map(|v| Arg::Num(*v)))
                .collect();
            let wired: Vec<Option<Value>> = [Some(picture.clone()), mask]
                .into_iter()
                .chain(n.iter().map(|_| None))
                .collect();
            run_node(&e, &dir, kind, &wired, &args, &[]).0
        };
        let (crop, pad) = (("CropImage", Op::CropImage), ("PadImage", Op::PadImage));
        let r = run(crop, Some(mask), &[1, 1, 2, 0]).unwrap();
        let [
            Value::Image {
                rgb: px,
                alpha: Some(a),
                w: 2,
                h: 2,
            },
            Value::Mask(m),
        ] = &r[..]
        else {
            panic!("not cropped")
        };
        assert_eq!(px[..], [15, 16, 17, 18, 19, 20, 27, 28, 29, 30, 31, 32]);
        assert_eq!(a[..], [105, 106, 109, 110]);
        assert_eq!(m.v, [0.75, 0.25, 0.75, 0.25]);
        assert!(run(crop, None, &[4, 0, 1, 1]).is_err_and(|e| e.to_string().contains("which is 4 x 3")));

        let r = run(pad, None, &[1, 0, 0, 2, 0]).unwrap();
        let [
            Value::Image {
                rgb: px,
                alpha: Some(a),
                w: 5,
                h: 5,
            },
            Value::Mask(m),
        ] = &r[..]
        else {
            panic!("not padded")
        };
        assert_eq!(
            (&px[..3], &px[3..15], &px[45..]),
            (&[128; 3][..], &rgb[..12], &[128; 30][..])
        );
        assert_eq!((a[0], a[1], a[24]), (255, 100, 255));
        assert_eq!(m.v.iter().sum::<f32>(), 25.0 - 12.0);
        assert!(run(pad, None, &[16384, 0, 0, 0, 0]).is_err_and(|e| e.to_string().contains("16388 x 3")));
    }

    /// A video's sound taken out and saved both ways, and a text saved: each file told of, and read back.
    #[test]
    fn sounds_and_texts_are_saved() {
        let Some(e) = crate::testing::engine() else { return };
        let dir = std::env::temp_dir().join(format!("pixelago-save-nodes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tone = |f: f32| -> Vec<f32> { (0..9000).map(|i| (i as f32 * f).sin() * 0.5).collect() };
        let audio = Some(Arc::new(Audio {
            rate: 32000,
            channels: vec![tone(0.1), tone(0.11)],
        }));
        let video = |audio| {
            Value::Video(Video {
                frames: Arc::new(Frames::new(2, 2)),
                fps: (24, 1),
                audio,
            })
        };
        let wire = || Arg::Wire { node: 1, slot: 0 };
        let get = |v| {
            run_node(
                &e,
                &dir,
                ("GetVideoAudio", Op::GetVideoAudio),
                &[Some(v)],
                &[wire()],
                &[],
            )
            .0
        };
        assert!(get(video(None)).is_err_and(|e| e.to_string().contains("no sound")));
        let sound = get(video(audio.clone())).unwrap().remove(0);
        let texts = ["b/a".to_string()];
        let save = |kind, v: &Value, format: Option<u32>| {
            let args: Vec<Arg> = [wire(), Arg::Text(0)]
                .into_iter()
                .chain(format.map(Arg::Enum))
                .collect();
            let wired = [Some(v.clone()), None, None];
            let (r, events) = run_node(&e, &dir, kind, &wired[..args.len()], &args, &texts);
            assert!(r.unwrap().is_empty());
            match events.last() {
                Some(Event::File { node: 5, path, size }) => {
                    assert_eq!(*size, std::fs::metadata(path).unwrap().len());
                    (path.clone(), events)
                }
                _ => panic!("{events:?}"),
            }
        };
        for (format, ext) in [(0, "flac"), (1, "wav")] {
            let (path, events) = save(("SaveAudio", Op::SaveAudio), &sound, Some(format));
            assert!(path.ends_with(format!("b/a_00001.{ext}")), "{}", path.display());
            assert!(matches!(&events[0], Event::Text { text, .. } if text == "0.3 seconds, 32000 Hz, 2 channels"));
            let got = crate::sound::read(&path).unwrap();
            assert_eq!(got.rate, 32000);
            let off = got
                .channels
                .iter()
                .flatten()
                .zip(audio.as_ref().unwrap().channels.iter().flatten());
            let most = off.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(
                most <= if format == 1 { 0.0 } else { 0.5 / 8_388_608.0 },
                "{ext}: {most}"
            );
            let text = pixelago_protocol::sound_text::read(&mut std::fs::File::open(&path).unwrap()).unwrap();
            assert_eq!(serde_json::from_str::<Graph>(&text).unwrap(), Graph::new(vec![]));
        }
        let said = Value::Text(Arc::new("A fox,\nby the sea \u{1f30a}".into()));
        let (path, _) = save(("SaveText", Op::SaveText), &said, None);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "A fox,\nby the sea \u{1f30a}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Get video frame and Save video, run as the executor runs them, on a video of 8 frames of one colour each.
    #[test]
    fn the_video_nodes_run() {
        let Some(e) = crate::testing::engine() else { return };
        let (w, h) = (256, 192);
        let mut frames = Frames::new(w, h);
        for k in 0..8u8 {
            frames.push(&vec![k * 30; (w * h * 3) as usize]).unwrap();
        }
        let video = Value::Video(Video {
            frames: Arc::new(frames),
            fps: (24, 1),
            audio: Some(Arc::new(Audio {
                rate: 32000,
                channels: vec![vec![0.0; 10667]; 2],
            })),
        });
        let dir = std::env::temp_dir().join(format!("pixelago-video-nodes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = Config {
            models_dir: Folder::new(&dir),
            out_dir: Folder::new(&dir),
            budget_mb: 0,
            stream_mb: 0,
            input_dir: Folder::new(&dir),
        };
        let kinds = crate::nodes::catalog();
        let specs = crate::server::catalog(&kinds);
        let tok = Source::Qwen3.load().unwrap();
        let texts = vec!["clips/a".to_string(), "../a".to_string()];
        let mut g = Graph::new(vec![GraphNode {
            id: 5,
            kind: "SaveVideo".into(),
            inputs: [("filename_prefix".to_string(), Input::Text("clips/a".into()))].into(),
        }]);
        g.extra.insert("layout".into(), serde_json::json!({"5": [1, 2]}));
        let run = |name: &str, op: Op, args: &[Arg]| {
            let mut events = Vec::new();
            let wired: Vec<Option<Value>> = std::iter::once(Some(video.clone()))
                .chain(args[1..].iter().map(|_| None))
                .collect();
            let r = Node {
                id: 5,
                e: &e,
                cfg: &cfg,
                tok: &tok,
                specs: &specs,
                g: &g,
                a: Ins {
                    id: 5,
                    kind: kinds.iter().find(|k| k.name == name).unwrap(),
                    args,
                    wired: &wired,
                    texts: &texts,
                },
                ev: &mut |e| events.push(e),
                stop: &AtomicBool::new(false),
            }
            .run(op, &mut 0);
            (r, events)
        };
        let video_wire = || Arg::Wire { node: 1, slot: 0 };

        // (a number is sent as its distance from the range's low end)
        let frame = |k: i64| {
            run(
                "GetVideoFrame",
                Op::GetVideoFrame,
                &[video_wire(), Arg::Num((k + 100_000) as u32)],
            )
            .0
        };
        for (k, want) in [(0, 0), (3, 90), (7, 210), (-1, 210), (-8, 0)] {
            match &frame(k).unwrap()[..] {
                [
                    Value::Image {
                        rgb, w: 256, h: 192, ..
                    },
                ] => assert!(rgb.iter().all(|v| *v == want), "frame {k}"),
                _ => panic!("frame {k}: not an image"),
            }
        }
        for k in [8, -9] {
            assert!(frame(k).is_err_and(|e| e.to_string().contains("the video has 8")));
        }

        let save = |prefix: u32| [video_wire(), Arg::Text(prefix), Arg::Enum(0)];
        for n in 1..=2 {
            let (r, events) = run("SaveVideo", Op::SaveVideo, &save(0));
            assert!(r.unwrap().is_empty());
            let Some(Event::Video {
                node: 5,
                path,
                about,
                poster,
            }) = events.last()
            else {
                panic!("{events:?}")
            };
            // (the second does not take the first's name)
            assert!(path.ends_with(format!("clips/a_{n:05}.mp4")), "{}", path.display());
            assert_eq!(about.size, std::fs::metadata(path).unwrap().len());
            assert_eq!((about.w, about.h, about.frames), (w, h, 8));
            assert_eq!((about.fps, about.sound), (24.0, true));
            assert_eq!(poster[..2], [0xff, 0xd8]);
            let text = crate::video::read_text(&mut std::fs::File::open(path).unwrap()).unwrap();
            assert_eq!(serde_json::from_str::<Graph>(&text).unwrap(), g);
        }
        let (r, _) = run("SaveVideo", Op::SaveVideo, &save(1));
        assert!(r.is_err_and(|e| e.to_string().contains("must stay inside")));
        // (the folder the prefix names was made by the first)
        for f in ["clips/a_00001.mp4", "clips/a_00002.mp4"] {
            std::fs::remove_file(dir.join(f)).unwrap();
        }
        std::fs::remove_dir(dir.join("clips")).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::{Memory, Tiling, decode_tile, tile_notice, untiled_or_tiled};
    use crate::error::{Error, Result};

    /// Tiles are spoken of where the person can see them or do something about them, and only there.
    #[test]
    fn a_node_speaks_of_its_tiles_only_when_it_matters() {
        for t in [None, Some(Tiling::Exact), Some(Tiling::NearExact)] {
            assert_eq!(tile_notice("decode", None, t), None);
            let auto = tile_notice("decode", Some(512), t).unwrap();
            assert!(auto.contains("tiles of 512 pixels") && !auto.contains("RAM"), "{auto}");
        }
        for tiled in [None, Some(512)] {
            let seams = tile_notice("decode", tiled, Some(Tiling::Blended)).unwrap();
            assert!(seams.contains("seams"), "{seams}");
        }
    }

    fn full<T>() -> Result<T> {
        Err(Error::OutOfMemory("full".into()))
    }

    /// GPU memory of a size, in MB.
    struct Mem(u64);

    impl Memory for Mem {
        fn available(&self) -> u64 {
            self.0 << 20
        }
        fn free(&self) {}
    }

    /// A pass's estimate in MB: whole 1000, a tile of side t t MB.
    fn need(t: Option<usize>) -> u64 {
        t.map_or(1000, |t| t as u64) << 20
    }

    const TILES: [usize; 3] = [64, 32, 16];

    /// A pass that fits runs whole; one that finds the memory full runs in the first tiles that fit, largest first;
    /// only one whose tiles all find it full goes to the executor; other errors are not taken for a full memory.
    #[test]
    fn a_pass_tiles_only_when_the_memory_is_full() {
        let m = Mem(2000);
        let r = untiled_or_tiled(&m, need, || Ok(1), &TILES, |_| Ok(2)).unwrap();
        assert_eq!(r, (1, None));
        let r = untiled_or_tiled(&m, need, full, &TILES, |t| if t > 32 { full() } else { Ok(t) }).unwrap();
        assert_eq!(r, (32, Some(32)));
        assert!(matches!(
            untiled_or_tiled(&m, need, full::<u32>, &TILES, |_| full()),
            Err(Error::OutOfMemory(_))
        ));
        assert!(matches!(
            untiled_or_tiled(&m, need, || Err::<u32, _>(Error::Core("no".into())), &TILES, |_| Ok(2)),
            Err(Error::Core(_))
        ));
    }

    /// A pass the estimate says cannot fit is not tried: it starts at the largest tile that fits (the smallest when
    /// none does).
    #[test]
    fn a_pass_that_cannot_fit_is_not_tried() {
        let tried = |r: Result<u32>| -> Result<u32> { panic!("tried whole: {:?}", r.is_ok()) };
        let r = untiled_or_tiled(&Mem(40), need, || tried(Ok(1)), &TILES, |t| Ok(t as u32)).unwrap();
        assert_eq!(r, (32, Some(32)));
        let r = untiled_or_tiled(&Mem(10), need, || tried(Ok(1)), &TILES, |t| Ok(t as u32)).unwrap();
        assert_eq!(r, (16, Some(16)));
    }

    /// Decode (tiled) takes its pixels to latent cells.
    #[test]
    fn decode_tiles_take_pixels_to_cells() {
        assert_eq!(decode_tile(512, 16), 32);
        assert_eq!(decode_tile(512, 8), 64);
        assert_eq!(decode_tile(-1, 8), 0);
    }
}

/// The video conditioning on a wire.
fn wired_video_cond(v: Option<&Value>) -> Option<&Arc<crate::models::minimax::video::Cond>> {
    match v {
        Some(Value::VideoConditioning(c)) => Some(c),
        _ => None,
    }
}

/// The shape of an LTX-2.5 video on a wire.
fn ltx_video(lat: &crate::exec::VideoLatent) -> Result<ltx::dit::Video> {
    let [_, _, h, w] = lat.video.shape.dims4("video latent")?;
    let (side, fps) = (ltx::dit::PIXELS, lat.fps.0 as f32 / lat.fps.1 as f32);
    Ok(ltx::dit::Video::of(w * side, h * side, lat.frames, fps))
}

/// `image` as LTX-2.5 holds it at `frame` of the video `lat` (negative: from the end): cut to the video's shape and
/// encoded.
fn held_frame(
    e: &Engine,
    enc: &ltx::frame_encoder::FrameEncoder,
    lat: &crate::exec::VideoLatent,
    image: &Value,
    frame: i64,
    strength: f32,
) -> Result<ltx::sampler::Held> {
    let v = ltx_video(lat)?;
    let (w, h) = (v.w * ltx::dit::PIXELS, v.h * ltx::dit::PIXELS);
    let (frame, px) = (frame_of(frame, lat.frames)?, cut_to(image, (w, h))?);
    Ok(ltx::sampler::Held {
        frame,
        frames: 1,
        latent: enc.encode(e, &px, w, h)?,
        strength,
    })
}

/// What a Frame guide says to an image and a clip at once, and of a clip whose sound it cannot encode.
const ONE_OF_THEM: &str = "Frame guide: it holds an image or a clip, not both. Use one Frame guide for each.";
const SILENT_CLIP: &str = "The clip's sound is left out. Wire in the audio VAE to hold it.";

/// The latent frames of a held sound that are encoded past those there is room for: more than its encoder sees ahead.
const SOUND_PAST: usize = 16;

/// The frame that `frame` names (a negative one counted from the end) of a video of `frames`.
fn frame_of(frame: i64, frames: usize) -> Result<usize> {
    let of = frames as i64;
    let at = if frame < 0 { of + frame } else { frame };
    if !(0..of).contains(&at) {
        return Err(bad(format!(
            "frame {frame} of a video of {of} frames (0 to {})",
            of - 1
        )));
    }
    Ok(at as usize)
}

/// The first `seconds` of a sound, or all of a shorter one.
fn beginning(sound: &crate::video::Audio, seconds: f64) -> crate::video::Audio {
    let most = (seconds * sound.rate as f64) as usize;
    crate::video::Audio {
        rate: sound.rate,
        channels: (sound.channels.iter())
            .map(|c| c[..c.len().min(most)].to_vec())
            .collect(),
    }
}

/// The picture `image` cut to the shape of `w` x `h`, at that size.
fn cut_to(image: &Value, (w, h): (usize, usize)) -> Result<Vec<f32>> {
    let Value::Image { rgb, w: pw, h: ph, .. } = image else {
        return Err(bad("a frame to hold must be an image".into()));
    };
    Ok(crate::resize::to_canvas(rgb, *pw as usize, *ph as usize, w, h, true))
}

/// What a Frame guide says of what it held before (named as one and as several) at the frames `gone`, which gave way.
fn gave_way([one, several]: [&str; 2], gone: &[usize]) -> Option<String> {
    match gone {
        [] => None,
        [at] => Some(format!("In place of {one} held before at frame {at}")),
        [most @ .., last] => {
            let most: Vec<String> = most.iter().map(|f| f.to_string()).collect();
            Some(format!(
                "In place of {several} held before at frames {} and {last}",
                most.join(", ")
            ))
        }
    }
}
