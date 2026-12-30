//! The engine loop's core: a graph in, the graph core's plan, the plan carried out.
//!
//! The executor keeps what lives between jobs: the cache of node outputs (by the core's keys), the models the plan
//! left resident, and the interned texts. For each graph it builds the core's request, and either reports the
//! errors or runs the plan: drop the cache entries and models the plan drops, then each step in order (its memory
//! actions first, then the node, or its output taken from the cache). A node that fails ends the job; what finished
//! stays cached (decision 7).

use std::collections::HashMap;
use std::path::PathBuf;

use crate::folder::{Folder, file_name};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::Engine;
use crate::error::{Error, Result};
use crate::graph::{Answer, Arg, Key, ModelName, Plan, Request, Step};
use crate::models::flux2::vae::Vae as Flux2Vae;
use crate::models::minimax::{audio_vae::AudioVae, sampler::Sampler, te::TextEncoder, vae::Vae, video_vae::VideoVae};
use crate::models::{Model, ltx, moss};
use crate::nodes::{Kind, catalog};
use crate::tensor::Tensor;

mod chat;
mod run;

pub use chat::{ChatAnswer, ChatEvent, ChatRequest};

// ---- the graph as the frontend sends it (the protocol crate's types) ----

pub use pixelago_protocol::{Graph, GraphNode, Input, Problem};

// ---- values that flow along wires ----

#[derive(Clone)]
pub enum Value {
    TextEncoder(Arc<TextEncoder>),
    Diffusion(Arc<Sampler>),
    Vae(Arc<Vae>),
    Conditioning(Tensor),
    Latent(Latent),
    /// a mask, 1 where a picture is to be repainted (Load image's, from its alpha)
    Mask(Arc<crate::mask::Mask>),
    Image {
        rgb: Arc<Vec<u8>>,
        /// its alpha, a byte a pixel, when it has one that is not opaque everywhere (Qwen-Image 2.1's VAE makes one;
        /// a loaded PNG may have one); a node that does not read it passes the colours on alone
        alpha: Option<Arc<Vec<u8>>>,
        w: u32,
        h: u32,
    },
    Video(crate::video::Video),
    Audio(Arc<crate::video::Audio>),
    MossTextEncoder(Arc<moss::te::TextEncoder>),
    MossDiffusion(Arc<moss::dit::Dit>),
    Flux2Vae(Arc<Flux2Vae>),
    MossConditioning(Arc<MossCond>),
    /// a Qwen3 text encoder: FLUX.2 Klein's (Qwen3 8B), or Qwen3 4B (Klein 4B's and Z-Image's)
    KleinTextEncoder(Arc<crate::models::qwen3::te::TextEncoder>),
    KleinDiffusion(Arc<crate::models::flux2::dit::Dit>),
    KleinConditioning(Arc<KleinCond>),
    ZImageDiffusion(Arc<crate::models::zimage::dit::Dit>),
    /// Z-Image's text states (Qwen3 4B's hidden state after layer 34)
    ZImageConditioning(Tensor),
    /// the FLUX.1 VAE (ae.safetensors)
    Flux1Vae(Arc<Flux2Vae>),
    Krea2Diffusion(Arc<crate::models::krea2::dit::Dit>),
    /// Krea 2's text states (Qwen3-VL 4B's 12 tapped layers side by side), and its pictures' reference latents
    Krea2Conditioning(Arc<Krea2Cond>),
    /// the Wan 2.1 VAE (Krea 2's), or Qwen-Image 2.1's (the Wan 2.2 layout)
    WanVae(Arc<crate::models::wan::vae::Vae>),
    Qi21Diffusion(Arc<crate::models::qi21::dit::Dit>),
    /// Qwen-Image 2.1's text states (Qwen3-VL 8B's last hidden state)
    Qi21Conditioning(Arc<crate::models::qi21::Cond>),
    SeedVR2Diffusion(Arc<crate::models::seedvr2::dit::Dit>),
    /// SeedVR2's VAE (a causal 3D VAE run on one frame, in the FLUX VAEs' code)
    SeedVR2Vae(Arc<Flux2Vae>),
    /// SeedVR2's conditioning: the encoded picture, and the fixed text
    SeedVR2Conditioning(Arc<crate::models::seedvr2::Cond>),
    IdeogramDiffusion(Arc<crate::models::ideogram::dit::Dit>),
    /// Ideogram 4.6's text states (Qwen3-VL 8B's 13 tapped layers side by side), and its reference pictures' latents
    IdeogramConditioning(Arc<IdeogramCond>),
    /// MiniMax-H3's video conditioning: its text states and the frames held
    VideoConditioning(Arc<crate::models::minimax::video::Cond>),
    /// a video's latent and its sound's
    VideoLatent(Arc<VideoLatent>),
    /// MiniMax-H3's video VAE, and its sound's
    VideoVae(Arc<VideoVae>),
    AudioVae(Arc<AudioVae>),
    H3LatentUpscaler(Arc<crate::models::minimax::latent_upscaler::LatentUpscaler>),
    LtxTextEncoder(Arc<ltx::te::TextEncoder>),
    LtxDiffusion(Arc<ltx::dit::Dit>),
    /// LTX-2.5's prompt and the frames it holds
    LtxConditioning(Arc<ltx::sampler::Cond>),
    LtxVideoVae(Arc<ltx::video_decoder::VideoDecoder>),
    LtxAudioVae(Arc<ltx::sound_vae::SoundVae>),
    LtxLatentUpscaler(Arc<ltx::latent_upscaler::LatentUpscaler>),
    /// text on a wire (Generate text's answer)
    Text(Arc<String>),
    /// a language model that generates text, with its tokenizer
    LanguageModel(Arc<LanguageModel>),
}

/// A latent, and the mask Sample keeps it outside of when it has one (inpainting: Set latent noise mask's, Encode image
/// for inpaint's). It is its tensor wherever a tensor is taken.
#[derive(Clone)]
pub struct Latent {
    pub t: Tensor,
    pub mask: Option<Arc<crate::mask::Mask>>,
}

/// A video's latent: the picture's and the sound's, denoised together, and the frames it decodes to with their rate.
pub struct VideoLatent {
    pub video: Tensor,
    pub audio: Tensor,
    pub frames: usize,
    /// frames a second, as a fraction
    pub fps: (u32, u32),
}

impl std::ops::Deref for Latent {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.t
    }
}

impl From<Tensor> for Latent {
    fn from(t: Tensor) -> Latent {
        Latent { t, mask: None }
    }
}

impl Value {
    /// The model a value is, if it is one: what the memory plan makes resident and evicts, and what unloading lets
    /// go. Every kind of value is named here, so a new kind is decided here once, for all of those.
    fn model(&self) -> Option<&dyn Model> {
        Some(match self {
            Value::TextEncoder(m) => m.as_ref(),
            Value::Diffusion(m) => m.as_ref(),
            Value::Vae(m) => m.as_ref(),
            Value::MossTextEncoder(m) => m.as_ref(),
            Value::MossDiffusion(m) => m.as_ref(),
            Value::Flux2Vae(m) | Value::Flux1Vae(m) | Value::SeedVR2Vae(m) => m.as_ref(),
            Value::SeedVR2Diffusion(m) => m.as_ref(),
            Value::KleinTextEncoder(m) => m.as_ref(),
            Value::KleinDiffusion(m) => m.as_ref(),
            Value::ZImageDiffusion(m) => m.as_ref(),
            Value::Krea2Diffusion(m) => m.as_ref(),
            Value::WanVae(m) => m.as_ref(),
            Value::Qi21Diffusion(m) => m.as_ref(),
            Value::IdeogramDiffusion(m) => m.as_ref(),
            Value::LanguageModel(m) => &m.lm,
            Value::VideoVae(m) => m.as_ref(),
            Value::AudioVae(m) => m.as_ref(),
            Value::H3LatentUpscaler(m) => m.as_ref(),
            Value::LtxTextEncoder(m) => m.as_ref(),
            Value::LtxDiffusion(m) => m.as_ref(),
            Value::LtxVideoVae(m) => m.as_ref(),
            Value::LtxAudioVae(m) => m.as_ref(),
            Value::LtxLatentUpscaler(m) => m.as_ref(),
            Value::Conditioning(_)
            | Value::Latent(_)
            | Value::Mask(_)
            | Value::Image { .. }
            | Value::Video(_)
            | Value::Audio(_)
            | Value::VideoLatent(_)
            | Value::VideoConditioning(_)
            | Value::LtxConditioning(_)
            | Value::MossConditioning(_)
            | Value::KleinConditioning(_)
            | Value::ZImageConditioning(_)
            | Value::Krea2Conditioning(_)
            | Value::Qi21Conditioning(_)
            | Value::IdeogramConditioning(_)
            | Value::SeedVR2Conditioning(_)
            | Value::Text(_) => return None,
        })
    }
}

/// A language model and its chat (tokenizer, template), for Generate text.
pub struct LanguageModel {
    pub lm: crate::models::qwen35::lm::Lm,
    pub chat: crate::models::qwen35::generate::Chat,
    /// its file, and its vision tower, loaded when it is first given a picture
    pub path: std::path::PathBuf,
    pub vision: crate::models::qwen3::vision::Tower,
}

/// The texts a cache key names (its own text arguments and its sources'). A key is `[type, n, args...]`, each
/// argument `1 v` (number), `2 id` (text), `3 e` (choice), `4` (none) or `5 slot` and its source's key.
fn key_texts(k: &[u32]) -> Vec<u32> {
    fn walk(k: &[u32], at: &mut usize, out: &mut Vec<u32>) -> Option<()> {
        let n = *k.get(*at + 1)?;
        *at += 2;
        for _ in 0..n {
            match *k.get(*at)? {
                1 | 3 => *at += 2,
                2 => {
                    out.push(*k.get(*at + 1)?);
                    *at += 2;
                }
                4 => *at += 1,
                5 => {
                    *at += 2;
                    walk(k, at, out)?;
                }
                _ => return None,
            }
        }
        Some(())
    }
    let mut out = Vec::new();
    let _ = walk(k, &mut 0, &mut out);
    out
}

impl LanguageModel {
    /// A language model's file (parked: held on the GPU while it generates), with the Qwen3.5 tokenizer.
    pub fn load(e: &crate::Engine, path: &std::path::Path) -> Result<LanguageModel> {
        let lm = crate::models::qwen35::lm::Lm::load_as(e, path, crate::Residency::Park)?;
        let tk = crate::tokenizer::Source::Qwen35.load()?;
        let chat = crate::models::qwen35::generate::Chat::new(tk, lm.chat.as_deref())?;
        Ok(LanguageModel {
            lm,
            chat,
            path: path.to_path_buf(),
            vision: Default::default(),
        })
    }

    /// The file's vision tower (Qwen3.5's), loaded on first use and kept with the model until it is let go of.
    pub fn vision(&self, e: &crate::Engine) -> Result<Arc<crate::models::qwen3::vision::Vision>> {
        if let Some(v) = self.vision.loaded() {
            return Ok(v);
        }
        let ck = crate::safetensors::Checkpoint::open(&self.path)?;
        if !ck.tensors.contains_key("model.visual.patch_embed.proj.weight") {
            return Err(Error::Node(
                "Generate text: this language model has no vision tower, so it cannot see an image".into(),
            ));
        }
        self.vision.get(e, &self.path)
    }
}

/// FLUX.2 Klein conditioning: the text states, and an edit's reference images' latents (none for text to image).
pub struct KleinCond {
    pub ctx: Tensor,
    pub refs: Vec<Tensor>,
}

/// Krea 2 conditioning: the text states, and the reference latents of the pictures an Encode edit saw (none for text
/// alone), the model's own.
pub struct Krea2Cond {
    pub ctx: Tensor,
    pub refs: Vec<Tensor>,
}

/// Ideogram 4.6 conditioning: the text states, and the reference pictures' latents (FLUX.2's, as the VAE encodes
/// them; none for text to image).
pub struct IdeogramCond {
    pub ctx: Tensor,
    pub refs: Vec<Tensor>,
}

/// MOSS-Image conditioning: the text states, and colour/depth control (latents, start and end fractions) if any.
pub struct MossCond {
    pub ctx: Tensor,
    pub control: Option<(Tensor, f64, f64)>,
    /// Reference images' latents (Moss-Image-Edit); their keys and values are made by the sampling node's model.
    pub refs: Vec<Tensor>,
}

/// What a job tells its caller as it goes.
#[derive(Clone, Debug)]
pub enum Event {
    /// The plan: the node ids that will run, and those whose output comes from the cache.
    Accepted {
        run: Vec<u32>,
        reused: Vec<u32>,
    },
    /// The graph's problems, each naming a node id and an input name where they apply.
    Rejected(Vec<Problem>),
    NodeStart {
        node: u32,
    },
    Progress {
        node: u32,
        step: u32,
        of: u32,
    },
    /// The image so far, w x h 8-bit RGB (a sampling node's, after a step).
    Preview {
        node: u32,
        step: u32,
        w: u32,
        h: u32,
        rgb: Vec<u8>,
    },
    /// Something about a node's run the person should know while it runs.
    Notice {
        node: u32,
        text: String,
    },
    /// A text a node shows (Show text).
    Text {
        node: u32,
        text: String,
    },
    Image {
        node: u32,
        path: PathBuf,
        png: Arc<Vec<u8>>,
    },
    /// An image a node shows and does not save, by the input it came in by (Compare images).
    Shown {
        node: u32,
        input: &'static str,
        png: Arc<Vec<u8>>,
    },
    /// A video saved: its file, what it holds, and a picture (JPEG) to show in its place.
    Video {
        node: u32,
        path: PathBuf,
        about: VideoFile,
        poster: Arc<Vec<u8>>,
    },
    /// A sound or a text saved: its file and how many bytes it is.
    File {
        node: u32,
        path: PathBuf,
        size: u64,
    },
    NodeDone {
        node: u32,
        ms: u64,
    },
}

/// What a saved video holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoFile {
    /// the file's, in bytes
    pub size: u64,
    pub w: u32,
    pub h: u32,
    pub frames: u32,
    /// frames a second
    pub fps: f64,
    pub sound: bool,
}

#[derive(Clone)]
pub struct Config {
    pub models_dir: Folder,
    pub out_dir: Folder,
    /// MB of GPU memory models may stay resident in.
    pub budget_mb: u32,
    /// MB more that streamed models' layers pass through (device::stream_mb).
    pub stream_mb: u64,
    /// Where LoadImage finds its images.
    pub input_dir: Folder,
}

pub struct Executor {
    pub e: Engine,
    cfg: Config,
    kinds: Vec<Kind>,
    /// the catalog as frontends see it (inputs' defaults and choices), which graphs are read against
    specs: Vec<pixelago_protocol::NodeTypeSpec>,
    tok: tokenizers::Tokenizer,
    cache: HashMap<Key, Vec<Value>>,
    resident: Vec<ModelName>,
    /// the residents held in part, and the MB of each held (the plan's `parts`)
    parts: Vec<(ModelName, u32)>,
    /// the models held in part this job let go of when it was done with them, whatever its plan says of its end
    let_go: Vec<ModelName>,
    /// The least a model is held in part (MiB); 0 holds none in part.
    part_floor_mb: u32,
    /// a node of the job running sent the resident models off the GPU to find memory
    shed: bool,
    /// release each text encoder after its last use in a job (protocol 11's `release_text_encoders`)
    release_te: bool,
    /// the loaders' keys of the text encoders released during the job running (their models are not resident after
    /// it, whatever the plan said)
    released: Vec<Key>,
    /// the GPU's free memory (MiB) as the engine started, when the models' budget came from it: each job's budget is
    /// then what that leaves past the streaming window and what the job's graph was measured to need (`needs`)
    free_mb: Option<u64>,
    /// MiB more the GPU really had free than `free_mb` (a dev tool planning for a smaller card), for the measure
    free_shift_mb: u64,
    /// the most the job running has needed beside its models' weights so far (bytes), measured after each node
    job_need: u64,
    /// what each node (by id) of the job running needed beside the weights, measured after it ran (bytes)
    node_needs: HashMap<u32, u64>,
    /// what each node (by id) of each graph's shape (`shape`) needed on the GPU beside the weights, as measured when
    /// it last ran (the most seen), in bytes: each step's budget for models is what that leaves
    needs: HashMap<u64, HashMap<u32, u64>>,
    texts: Vec<String>,
    text_ids: HashMap<String, u32>,
    saved: u32,
    /// the language model conversations use when no graph's cache holds it, and the pictures of its last
    /// conversation as its vision tower saw them (by their keys)
    chat_model: Option<Arc<LanguageModel>>,
    chat_pictures: HashMap<u64, crate::models::qwen35::generate::Picture>,
}

/// The latent sampling starts from, made in `x` (the seed's noise): sigma0 noise + (1 - sigma0) latent (a flow model's
/// noise scaling), so a denoise below 1 keeps part of the latent's picture; at sigma0 1 the noise alone.
/// False when there is nothing to sample (denoise 0: the latent is the result).
fn start_latent(e: &crate::Engine, x: &Tensor, latent: &Tensor, sigmas: &[f32]) -> Result<bool> {
    let Some(&s0) = sigmas.first() else { return Ok(false) };
    if latent.shape != x.shape {
        return Err(bad(format!(
            "Sample: the latent is {:?}, the noise {:?}",
            latent.shape, x.shape
        )));
    }
    if s0 < 1.0 {
        crate::sampling::solvers::lincomb(e, x, &[(s0 as f64, x), (1.0 - s0 as f64, latent)])?;
    }
    Ok(true)
}

/// A Sample's inpainting when its latent has a mask (none without): the mask scaled to the latent's size, the latent
/// kept, and a copy of `x`, the noise sampling starts from (taken before `start_latent` mixes the latent in).
fn inpaint_for(e: &crate::Engine, lat: &Latent, x: &Tensor) -> Result<Option<crate::sampling::solvers::Inpaint>> {
    let Some(m) = &lat.mask else { return Ok(None) };
    let [_, lh, lw] = lat.shape.dims3("latent")?;
    let noise = Tensor::alloc(&e.dev, crate::tensor::DType::F32, x.shape.clone())?;
    crate::sampling::solvers::lincomb(e, &noise, &[(1.0, x)])?;
    Ok(Some(crate::sampling::solvers::Inpaint {
        mask: Tensor::from_f32(&e.dev, [lh, lw], &m.resized(lw, lh).v)?,
        latent: lat.t.clone(),
        noise,
    }))
}

/// A Sample node's sampler and its schedule: its `sampler` and `scheduler` choices (indexes into solvers::SAMPLERS and
/// nodes::scheduler_names), the schedule over the family's sampling table for `steps` (`pixels`: the image's, for
/// FLUX.2's own schedule), cut by its `denoise` (hundredths): below 1, the schedule for steps / denoise steps and its
/// last steps + 1 sigmas; at 0, no sigmas (nothing to run).
fn sampler_and_schedule(
    sampler: u32,
    scheduler: u32,
    denoise: &Arg,
    ms: &crate::sampling::schedule::ModelSampling,
    family: Option<&str>,
    steps: usize,
    pixels: usize,
) -> Result<(crate::sampling::solvers::Sampler, Vec<f32>)> {
    let kind = crate::sampling::solvers::SAMPLERS
        .get(sampler as usize)
        .ok_or_else(|| bad(format!("Sample: no sampler {sampler}")))?
        .1;
    let names = crate::nodes::scheduler_names(family);
    let name = names
        .get(scheduler as usize)
        .ok_or_else(|| bad(format!("Sample: no scheduler {scheduler}")))?;
    // (a denoise value is sent as an offset from its range's low end, 0: hundredths)
    let denoise = match denoise {
        Arg::Num(v) => *v as f64 / 100.0,
        _ => 1.0,
    };
    if denoise <= 0.0 {
        return Ok((kind, vec![]));
    }
    let full = if denoise > 0.9999 {
        steps
    } else {
        (steps as f64 / denoise) as usize
    };
    let mut sigmas = crate::sampling::schedule::schedule(name, ms, full, pixels)
        .ok_or_else(|| bad(format!("Sample: no scheduler {name}")))?;
    if full != steps {
        sigmas = sigmas.split_off(sigmas.len().saturating_sub(steps + 1));
    }
    if sigmas.len() < 2 || sigmas.iter().any(|v| !v.is_finite()) {
        return Err(bad(format!(
            "Sample: the {name} schedule has no usable sigmas at {steps} steps (kl_optimal needs at least 2)"
        )));
    }
    Ok((kind, sigmas))
}

/// Whether two lists of reference latents hold the same values.
fn same_latents(a: &[Tensor], b: &[Tensor]) -> Result<bool> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.shape != y.shape) {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b) {
        if x.to_f32()? != y.to_f32()? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn bad(msg: String) -> Error {
    Error::Node(msg)
}

/// What the executor does for a node, one arm each in `exec`: the match there is exhaustive, so every `Op` has its code.
/// `OPS` (and `op`) map the node types onto them; a test checks that every type the catalog can send here has an `Op`
/// and that every name in `OPS` is in the catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    LoadTextEncoderQwen35,
    GenerateText,
    ReplaceText,
    JsonField,
    ShowText,
    LoadTextEncoderMinimax,
    LoadDiffusionModelMinimax,
    LoadVAEMinimax,
    LoadTextEncoderMoss,
    LoadDiffusionModelMoss,
    LoadVAEFLUX2,
    LoadTextEncoderFLUX2Klein,
    LoadDiffusionModelZimage,
    LoadVAEFLUX1,
    EncodeTextZimage,
    EmptyLatentZimage,
    SampleZimage,
    EncodeImageFLUX1,
    DecodeFLUX1,
    LoadDiffusionModelFLUX2Klein,
    EncodeTextFLUX2Klein,
    EncodeEditFLUX2Klein,
    EmptyLatentFLUX2Klein,
    SampleFLUX2Klein,
    EncodeTextMinimax,
    EncodeVideoMinimax,
    EncodeH3References,
    LoraMinimaxVideo,
    EmptyLatentMinimax,
    SampleMinimax,
    DecodeMinimax,
    SaveImage,
    CompareImages,
    GetVideoFrame,
    SaveVideo,
    CropImage,
    PadImage,
    GetVideoAudio,
    SaveAudio,
    SaveText,
    EncodeTextMoss,
    EmptyLatentMoss,
    SampleMoss,
    EncodeEditMoss,
    LoadImage,
    LoadAudio,
    LoadVideo,
    ControlMOSS,
    LoraFLUX2Klein,
    LoraZimage,
    LoraMoss,
    EncodeImageFLUX2,
    DecodeFLUX2,
    /// every family's `Attention·<family>` (its model with the chosen attention)
    Attention,
    LoadTextEncoderKrea2,
    LoadDiffusionModelKrea2,
    EncodeTextKrea2,
    EmptyLatentKrea2,
    SampleKrea2,
    LoadVAEWan21,
    DecodeWan21,
    LoraKrea2,
    EncodeEditKrea2,
    LoadTextEncoderQi21,
    LoadDiffusionModelQi21,
    EncodeTextQi21,
    EmptyLatentQi21,
    SampleQi21,
    LoadVAEQi21,
    DecodeQi21,
    EncodeEditQi21,
    LoraQi21,
    LoraIdeogram,
    DecodeTiledFLUX2,
    DecodeTiledFLUX1,
    /// Wan 2.1's and Qwen-Image 2.1's
    DecodeTiledWan,
    EncodeImageTiledFLUX2,
    EncodeImageTiledFLUX1,
    /// FLUX.2's and FLUX.1's latents
    SetLatentNoiseMask,
    /// FLUX.2's, FLUX.1's, Wan 2.1's and Qwen-Image 2.1's
    EncodeImageInpaint,
    UpscaleImage,
    UpscaleImageBy,
    /// every family's with a VAE encoder (the cell's size from the type's family)
    UpscaleLatent,
    UpscaleLatentBy,
    /// Wan 2.1's and Qwen-Image 2.1's
    EncodeImageWan,
    EncodeImageTiledWan,
    LoadDiffusionModelSeedVR2,
    LoadVAESeedVR2,
    DecodeSeedVR2,
    DecodeTiledSeedVR2,
    EncodeImageSeedVR2,
    EncodeImageTiledSeedVR2,
    SampleSeedVR2,
    SeedVR2Conditioning,
    SeedVR2Preprocess,
    IdeogramMagicPrompt,
    SeedVR2PostProcess,
    PreserveUnchanged,
    LoadTextEncoderIdeogram,
    LoadDiffusionModelIdeogram,
    EncodeTextIdeogram,
    EncodeEditIdeogram,
    EmptyLatentIdeogram,
    SampleIdeogram,
    LoadVAEMinimaxVideo,
    LoadVAEMinimaxAudio,
    EmptyVideoLatentMinimax,
    SampleMinimaxVideo,
    DecodeVideoMinimax,
    LoadDiffusionModelLtx,
    LoadTextEncoderLtx,
    LoadVAELtx,
    LoadVAELtxAudio,
    LoadLatentUpscalerLtx,
    LoadLatentUpscalerMinimax,
    LoraLtx,
    EmptyVideoLatentLtx,
    SuggestLength,
    EncodeVideoLtx,
    FrameGuideLtx,
    FrameGuideMinimax,
    SampleLtx,
    UpscaleVideoLatentLtx,
    UpscaleVideoLatentMinimax,
    DecodeVideoLtx,
}

/// The node types the executor runs, by name (a family's types that run alike share an `Op`). Attention·<family>
/// types are `op`'s own rule.
const OPS: &[(&str, Op)] = &[
    ("LoadTextEncoder·Qwen3.5", Op::LoadTextEncoderQwen35),
    ("GenerateText", Op::GenerateText),
    ("ReplaceText", Op::ReplaceText),
    ("JsonField", Op::JsonField),
    ("ShowText", Op::ShowText),
    ("LoadTextEncoder·MiniMax-H3", Op::LoadTextEncoderMinimax),
    ("LoadDiffusionModel·MiniMax-H3", Op::LoadDiffusionModelMinimax),
    ("LoadVAE·MiniMax-H3", Op::LoadVAEMinimax),
    ("LoadTextEncoder·MOSS-Image", Op::LoadTextEncoderMoss),
    ("LoadDiffusionModel·MOSS-Image", Op::LoadDiffusionModelMoss),
    ("LoadVAE·FLUX.2", Op::LoadVAEFLUX2),
    ("LoadTextEncoder·FLUX.2 Klein", Op::LoadTextEncoderFLUX2Klein),
    ("LoadTextEncoder·Qwen3 4B", Op::LoadTextEncoderFLUX2Klein),
    ("LoadDiffusionModel·Z-Image", Op::LoadDiffusionModelZimage),
    ("LoadVAE·FLUX.1", Op::LoadVAEFLUX1),
    ("EncodeText·Z-Image", Op::EncodeTextZimage),
    ("EmptyLatent·Z-Image", Op::EmptyLatentZimage),
    ("Sample·Z-Image", Op::SampleZimage),
    ("EncodeImage·FLUX.1", Op::EncodeImageFLUX1),
    ("Decode·FLUX.1", Op::DecodeFLUX1),
    ("LoadDiffusionModel·FLUX.2 Klein", Op::LoadDiffusionModelFLUX2Klein),
    ("LoadDiffusionModel·FLUX.2 Klein 4B", Op::LoadDiffusionModelFLUX2Klein),
    ("EncodeText·FLUX.2 Klein", Op::EncodeTextFLUX2Klein),
    ("EncodeText·FLUX.2 Klein 4B", Op::EncodeTextFLUX2Klein),
    ("EncodeEdit·FLUX.2 Klein", Op::EncodeEditFLUX2Klein),
    ("EncodeEdit·FLUX.2 Klein 4B", Op::EncodeEditFLUX2Klein),
    ("EmptyLatent·FLUX.2 Klein", Op::EmptyLatentFLUX2Klein),
    ("EmptyLatent·FLUX.2 Klein 4B", Op::EmptyLatentFLUX2Klein),
    ("Sample·FLUX.2 Klein", Op::SampleFLUX2Klein),
    ("Sample·FLUX.2 Klein 4B", Op::SampleFLUX2Klein),
    ("EncodeText·MiniMax-H3", Op::EncodeTextMinimax),
    ("EmptyLatent·MiniMax-H3", Op::EmptyLatentMinimax),
    ("Sample·MiniMax-H3", Op::SampleMinimax),
    ("Decode·MiniMax-H3", Op::DecodeMinimax),
    ("SaveImage", Op::SaveImage),
    ("CompareImages", Op::CompareImages),
    ("GetVideoFrame", Op::GetVideoFrame),
    ("SaveVideo", Op::SaveVideo),
    ("CropImage", Op::CropImage),
    ("PadImage", Op::PadImage),
    ("GetVideoAudio", Op::GetVideoAudio),
    ("SaveAudio", Op::SaveAudio),
    ("SaveText", Op::SaveText),
    ("EncodeText·MOSS-Image", Op::EncodeTextMoss),
    ("EmptyLatent·MOSS-Image", Op::EmptyLatentMoss),
    ("Sample·MOSS-Image", Op::SampleMoss),
    ("EncodeEdit·MOSS-Image", Op::EncodeEditMoss),
    ("LoadImage", Op::LoadImage),
    ("LoadAudio", Op::LoadAudio),
    ("LoadVideo", Op::LoadVideo),
    ("ControlMOSS", Op::ControlMOSS),
    ("Lora·FLUX.2 Klein", Op::LoraFLUX2Klein),
    ("Lora·FLUX.2 Klein 4B", Op::LoraFLUX2Klein),
    ("Lora·Z-Image", Op::LoraZimage),
    ("Lora·MOSS-Image", Op::LoraMoss),
    ("EncodeImage·FLUX.2", Op::EncodeImageFLUX2),
    ("Decode·FLUX.2", Op::DecodeFLUX2),
    ("LoadTextEncoder·Krea 2", Op::LoadTextEncoderKrea2),
    ("LoadDiffusionModel·Krea 2", Op::LoadDiffusionModelKrea2),
    ("EncodeText·Krea 2", Op::EncodeTextKrea2),
    ("EmptyLatent·Krea 2", Op::EmptyLatentKrea2),
    ("Sample·Krea 2", Op::SampleKrea2),
    ("LoadVAE·Wan 2.1", Op::LoadVAEWan21),
    ("Decode·Wan 2.1", Op::DecodeWan21),
    ("Lora·Krea 2", Op::LoraKrea2),
    ("EncodeEdit·Krea 2", Op::EncodeEditKrea2),
    ("LoadTextEncoder·Qwen-Image 2.1", Op::LoadTextEncoderQi21),
    ("LoadDiffusionModel·Qwen-Image 2.1", Op::LoadDiffusionModelQi21),
    ("EncodeText·Qwen-Image 2.1", Op::EncodeTextQi21),
    ("EmptyLatent·Qwen-Image 2.1", Op::EmptyLatentQi21),
    ("Sample·Qwen-Image 2.1", Op::SampleQi21),
    ("LoadVAE·Qwen-Image 2.1", Op::LoadVAEQi21),
    ("Decode·Qwen-Image 2.1", Op::DecodeQi21),
    ("EncodeEdit·Qwen-Image 2.1", Op::EncodeEditQi21),
    ("Lora·Qwen-Image 2.1", Op::LoraQi21),
    ("Lora·Ideogram 4.6", Op::LoraIdeogram),
    // (MiniMax-H3's decoder always tiles: its Decode (tiled) is its Decode)
    ("DecodeTiled·MiniMax-H3", Op::DecodeMinimax),
    ("DecodeTiled·FLUX.2", Op::DecodeTiledFLUX2),
    ("DecodeTiled·FLUX.1", Op::DecodeTiledFLUX1),
    ("DecodeTiled·Wan 2.1", Op::DecodeTiledWan),
    ("DecodeTiled·Qwen-Image 2.1", Op::DecodeTiledWan),
    ("EncodeImageTiled·FLUX.2", Op::EncodeImageTiledFLUX2),
    ("EncodeImageTiled·FLUX.1", Op::EncodeImageTiledFLUX1),
    ("SetLatentNoiseMask·FLUX.2", Op::SetLatentNoiseMask),
    ("SetLatentNoiseMask·FLUX.1", Op::SetLatentNoiseMask),
    ("EncodeImageInpaint·FLUX.2", Op::EncodeImageInpaint),
    ("EncodeImageInpaint·FLUX.1", Op::EncodeImageInpaint),
    ("EncodeImage·Wan 2.1", Op::EncodeImageWan),
    ("EncodeImage·Qwen-Image 2.1", Op::EncodeImageWan),
    ("EncodeImageTiled·Wan 2.1", Op::EncodeImageTiledWan),
    ("EncodeImageTiled·Qwen-Image 2.1", Op::EncodeImageTiledWan),
    ("SetLatentNoiseMask·Wan 2.1", Op::SetLatentNoiseMask),
    ("SetLatentNoiseMask·Qwen-Image 2.1", Op::SetLatentNoiseMask),
    ("EncodeImageInpaint·Wan 2.1", Op::EncodeImageInpaint),
    ("EncodeImageInpaint·Qwen-Image 2.1", Op::EncodeImageInpaint),
    ("UpscaleImage", Op::UpscaleImage),
    ("UpscaleImageBy", Op::UpscaleImageBy),
    ("UpscaleLatent·FLUX.2", Op::UpscaleLatent),
    ("UpscaleLatent·FLUX.1", Op::UpscaleLatent),
    ("UpscaleLatent·Wan 2.1", Op::UpscaleLatent),
    ("UpscaleLatent·Qwen-Image 2.1", Op::UpscaleLatent),
    ("UpscaleLatentBy·FLUX.2", Op::UpscaleLatentBy),
    ("UpscaleLatentBy·FLUX.1", Op::UpscaleLatentBy),
    ("UpscaleLatentBy·Wan 2.1", Op::UpscaleLatentBy),
    ("UpscaleLatentBy·Qwen-Image 2.1", Op::UpscaleLatentBy),
    ("LoadDiffusionModel·SeedVR2", Op::LoadDiffusionModelSeedVR2),
    ("LoadVAE·SeedVR2", Op::LoadVAESeedVR2),
    ("Decode·SeedVR2", Op::DecodeSeedVR2),
    ("DecodeTiled·SeedVR2", Op::DecodeTiledSeedVR2),
    ("EncodeImage·SeedVR2", Op::EncodeImageSeedVR2),
    ("EncodeImageTiled·SeedVR2", Op::EncodeImageTiledSeedVR2),
    ("Sample·SeedVR2", Op::SampleSeedVR2),
    ("SeedVR2Conditioning", Op::SeedVR2Conditioning),
    ("SeedVR2Preprocess", Op::SeedVR2Preprocess),
    ("IdeogramMagicPrompt", Op::IdeogramMagicPrompt),
    ("SeedVR2PostProcess", Op::SeedVR2PostProcess),
    ("LoadTextEncoder·Ideogram 4.6", Op::LoadTextEncoderIdeogram),
    ("LoadDiffusionModel·Ideogram 4.6", Op::LoadDiffusionModelIdeogram),
    ("EncodeText·Ideogram 4.6", Op::EncodeTextIdeogram),
    ("EncodeEdit·Ideogram 4.6", Op::EncodeEditIdeogram),
    ("EmptyLatent·Ideogram 4.6", Op::EmptyLatentIdeogram),
    ("Sample·Ideogram 4.6", Op::SampleIdeogram),
    ("PreserveUnchanged", Op::PreserveUnchanged),
    // (MiniMax-H3's video: its model loads as the image model does)
    ("LoadDiffusionModel·MiniMax-H3 Video", Op::LoadDiffusionModelMinimax),
    ("EncodeVideo·MiniMax-H3 Video", Op::EncodeVideoMinimax),
    ("EncodeH3References", Op::EncodeH3References),
    ("Lora·MiniMax-H3 Video", Op::LoraMinimaxVideo),
    ("LoadVAE·MiniMax-H3 Video", Op::LoadVAEMinimaxVideo),
    ("LoadVAE·MiniMax-H3 Audio", Op::LoadVAEMinimaxAudio),
    ("EmptyVideoLatent·MiniMax-H3 Video", Op::EmptyVideoLatentMinimax),
    ("Sample·MiniMax-H3 Video", Op::SampleMinimaxVideo),
    ("DecodeVideo·MiniMax-H3 Video", Op::DecodeVideoMinimax),
    ("LoadDiffusionModel·LTX-2.5", Op::LoadDiffusionModelLtx),
    ("LoadTextEncoder·LTX-2.5", Op::LoadTextEncoderLtx),
    ("LoadVAE·LTX-2.5", Op::LoadVAELtx),
    ("LoadVAE·LTX-2.5 Audio", Op::LoadVAELtxAudio),
    ("LoadLatentUpscaler·LTX-2.5", Op::LoadLatentUpscalerLtx),
    ("LoadLatentUpscaler·MiniMax-H3 Video", Op::LoadLatentUpscalerMinimax),
    ("Lora·LTX-2.5", Op::LoraLtx),
    ("EmptyVideoLatent·LTX-2.5", Op::EmptyVideoLatentLtx),
    ("SuggestLength", Op::SuggestLength),
    ("EncodeVideo·LTX-2.5", Op::EncodeVideoLtx),
    ("FrameGuide·LTX-2.5", Op::FrameGuideLtx),
    ("FrameGuide·MiniMax-H3 Video", Op::FrameGuideMinimax),
    ("Sample·LTX-2.5", Op::SampleLtx),
    ("UpscaleVideoLatent·LTX-2.5", Op::UpscaleVideoLatentLtx),
    ("UpscaleVideoLatent·MiniMax-H3 Video", Op::UpscaleVideoLatentMinimax),
    ("DecodeVideo·LTX-2.5", Op::DecodeVideoLtx),
];

/// The least MB worth holding a model in part (the plan's `part_floor_mb`): less saves too little of each pass's
/// streaming to be worth evicting another model for.
const PART_FLOOR_MB: u32 = 1024;

/// The families whose steps compute faster than a slow disk gives their weights, as measured on a 12 GB card with 16 GB
/// of RAM (docs/partial-residency.md). MiniMax-H3's do not: it reads while it computes, and a part of it on the GPU takes
/// the room its attention runs fastest in.
const WAITS_FOR_DISK: [&str; 1] = [crate::formats::LTX];

/// MB a job's room on the GPU keeps past what its nodes were measured to need (`Executor::job_room`).
const NEED_MARGIN_MB: u64 = 512;

/// What a node of a measured graph that has not run yet is taken to need beside the weights (MB): as much as a graph
/// not yet measured keeps (`device::budget_mb`).
const UNMEASURED_NEED_MB: u32 = 3584;

/// The most a VAE pass over a whole picture is taken to need beside the weights (MB): it tiles to fit what the models
/// leave (`run::untiled_or_tiled`, the same picture), so the models need not leave for it.
const TILING_NEED_MB: u32 = 1024;

/// Whether a node of this kind runs a VAE or a latent upscaler, which goes through its weights once a tile or chunk.
fn goes_by_tiles(kind: &str) -> bool {
    let kind = crate::nodes::generic(kind);
    ["Decode", "EncodeImage", "FrameGuide", "UpscaleVideoLatent"]
        .iter()
        .any(|k| kind.starts_with(k))
}

/// Whether a node of this op passes a whole picture through a VAE (an edit's references too) in tiles when the GPU is
/// too full for it whole.
fn tiles_to_fit(op: Op) -> bool {
    matches!(
        op,
        Op::DecodeFLUX1
            | Op::DecodeFLUX2
            | Op::DecodeWan21
            | Op::DecodeQi21
            | Op::EncodeImageFLUX1
            | Op::EncodeImageFLUX2
            | Op::EncodeImageWan
            | Op::EncodeEditFLUX2Klein
            | Op::EncodeEditIdeogram
    )
}

/// The `Op` for a node type, or None for one the executor does not run (a generic type, which checking replaces with
/// its family's).
fn op(kind: &str) -> Option<Op> {
    match OPS.iter().find(|o| o.0 == kind) {
        Some(o) => Some(o.1),
        None if crate::nodes::generic(kind) == "Attention" && kind != "Attention" => Some(Op::Attention),
        None => None,
    }
}

impl Executor {
    pub fn new(cfg: Config) -> Result<Executor> {
        let e = Engine::new(0)?;
        // fetched copies: the resident models (the core keeps them within budget_mb) plus a window (stream_mb) that
        // streamed models' layers pass through
        e.weights
            .set_budget(((cfg.budget_mb as u64) << 20) + (cfg.stream_mb << 20));
        e.weights.set_window(cfg.stream_mb << 20);
        let tok = crate::tokenizer::Source::Qwen3.load()?;
        std::fs::create_dir_all(cfg.out_dir.path())?;
        Ok(Executor {
            e,
            cfg,
            kinds: catalog(),
            specs: crate::server::catalog(&catalog()),
            tok,
            cache: HashMap::new(),
            resident: Vec::new(),
            parts: Vec::new(),
            let_go: vec![],
            part_floor_mb: 0,
            shed: false,
            release_te: false,
            released: Vec::new(),
            free_mb: None,
            free_shift_mb: 0,
            job_need: 0,
            node_needs: HashMap::new(),
            needs: HashMap::new(),
            texts: Vec::new(),
            text_ids: HashMap::new(),
            saved: 0,
            chat_model: None,
            chat_pictures: HashMap::new(),
        })
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(i) = self.text_ids.get(s) {
            return *i;
        }
        let i = self.texts.len() as u32;
        self.texts.push(s.to_string());
        self.text_ids.insert(s.to_string(), i);
        i
    }

    fn text(&self, id: u32) -> &str {
        &self.texts[id as usize]
    }

    /// Unloads the models the cache holds (protocol 11's `FreeMemory`, and unloading when idle): the resident ones taken
    /// off the GPU, then every model dropped from the cache, so its weights leave GPU and host memory with their last
    /// handle; the GPU memory pool's cache goes back to the driver. What the models made (conditionings, latents,
    /// images) stays: the next run loads only the models. Answers how many models went and the weights' (host, GPU)
    /// bytes before and after.
    pub fn unload(&mut self) -> (u32, (u64, u64), (u64, u64)) {
        let before = self.e.weights.held();
        for k in std::mem::take(&mut self.resident) {
            if let Err(err) = self.evict(&k) {
                crate::elog_error!("pixelago-server: unloading: {err}");
            }
        }
        let is_model = |v: &Value| v.model().is_some();
        let chat = self.chat_model.take().is_some() as u32;
        self.chat_pictures.clear();
        let models = self.cache.values().filter(|v| v.iter().any(is_model)).count() as u32 + chat;
        self.cache.retain(|_, v| !v.iter().any(is_model));
        // (freed in compute-stream order: once the GPU is idle, the pool can give it all back)
        let _ = self.e.dev.synchronize();
        crate::device::trim_pool(&self.e.dev.ctx);
        // (glibc keeps freed heap for reuse: given back to the system, as the models' tokenizers and tables were)
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        {
            unsafe extern "C" {
                fn malloc_trim(pad: usize) -> i32;
            }
            unsafe { malloc_trim(0) };
        }
        (models, before, self.e.weights.held())
    }

    /// Forgets what was loaded from the model files at or under `paths` (paths in the models folder, moved or
    /// deleted), and what was made from it: the cache's entries whose keys name such a file, the residents among them,
    /// and the conversations' model. A file put in their place is read afresh. Answers how many entries went.
    pub fn forget_files(&mut self, paths: &[String]) -> usize {
        let named = |t: &str| paths.iter().any(|p| crate::files::within(t, p));
        let ids: std::collections::HashSet<u32> = self
            .texts
            .iter()
            .enumerate()
            .filter(|(_, t)| named(t))
            .map(|(i, _)| i as u32)
            .collect();
        if let Some(m) = &self.chat_model {
            let p = m.path.to_string_lossy().replace('\\', "/");
            if paths
                .iter()
                .any(|f| p.ends_with(&format!("/{f}")) || p.contains(&format!("/{f}/")))
            {
                self.chat_model = None;
                self.chat_pictures.clear();
            }
        }
        if ids.is_empty() {
            return 0;
        }
        let gone: Vec<Key> = self
            .cache
            .keys()
            .filter(|k| key_texts(k).iter().any(|t| ids.contains(t)))
            .cloned()
            .collect();
        for k in &gone {
            for n in self.resident.iter().filter(|n| n.is_of(k)) {
                if let Err(err) = self.evict(n) {
                    crate::elog_error!("pixelago-server: forgetting a moved model: {err}");
                }
            }
            self.resident.retain(|n| !n.is_of(k));
            self.parts.retain(|(n, _)| !n.is_of(k));
            self.cache.remove(k);
        }
        gone.len()
    }

    /// The keys of the outputs the cache holds, with their texts by content (protocol 6), so a frontend can build the
    /// same keys and see which nodes a run would reuse.
    pub fn shared_cache(&self) -> pixelago_protocol::CacheKeys {
        pixelago_protocol::graph_core::share_cache(self.cache.keys(), &|id| {
            self.texts.get(id as usize).cloned().unwrap_or_default()
        })
    }

    /// MB of weights a loader node's output stands for, from its file (a resolved loader; any other node: 0), by its
    /// family's rule (formats::Weight).
    fn weight_mb(&self, kind: &Kind, args: &[Arg]) -> Vec<u32> {
        let rule = crate::nodes::resolved(kind.name)
            .zip(crate::nodes::loader_part(kind.name))
            .map(|((_, family), part)| crate::formats::weight(family, part));
        let (Some(rule), Some(Arg::Text(id))) = (rule, args.first()) else {
            return vec![0; kind.outputs.len()];
        };
        let Ok(file) = self.cfg.models_dir.stamped_file(self.text(*id)) else {
            return vec![0; kind.outputs.len()];
        };
        use crate::formats::Weight;
        vec![match rule.unwrap_or(Weight::File { num: 1, den: 1 }) {
            Weight::File { num, den } => {
                std::fs::metadata(&file)
                    .map(|m| (m.len() * num / (1 << 20)) as u32)
                    .unwrap_or(1)
                    / den as u32
            }
            Weight::Widened { prefix, stored } => crate::safetensors::Checkpoint::open(&file)
                .map(|ck| {
                    let bytes: u64 = ck
                        .tensors
                        .iter()
                        .filter(|(n, _)| n.starts_with(prefix))
                        .map(|(n, t)| {
                            let kept = !stored.is_empty() && n.starts_with(stored);
                            if matches!(t.dtype, crate::safetensors::FileDType::BF16) && !kept {
                                2 * t.bytes
                            } else {
                                t.bytes
                            }
                        })
                        .sum();
                    (bytes >> 20).max(1) as u32
                })
                .unwrap_or(1),
            Weight::VaeDecoder => crate::safetensors::Checkpoint::open(&file)
                .map(|ck| (crate::models::flux2::vae::decoder_bytes(&ck) >> 20).max(1) as u32)
                .unwrap_or(1),
        }]
    }

    /// The size in MB of the diffusion model a LoRA node `id` patches once its int8 and fp8 weights are bf16 (a LoRA
    /// merged into bf16): from the header of the file its chain of LoRA and Attention nodes starts at.
    fn widened_mb(
        &self,
        nodes: &[crate::graph::Node],
        lora_tys: &[(u32, Option<usize>, bool)],
        id: u32,
    ) -> Option<u32> {
        let mut at = nodes.iter().find(|m| m.id == id)?;
        // (a chain is at most as long as the graph)
        for _ in 0..nodes.len() {
            let Some(&(_, model, _)) = lora_tys.iter().find(|l| l.0 == at.ty) else {
                let Some(Arg::Text(file)) = at.args.first() else {
                    return None;
                };
                let path = self.cfg.models_dir.stamped_file(self.text(*file)).ok()?;
                let ck = crate::safetensors::Checkpoint::open(&path).ok()?;
                use crate::safetensors::FileDType;
                let bytes: u64 = ck
                    .tensors
                    .iter()
                    .map(|(n, t)| match t.dtype {
                        FileDType::I8 | FileDType::F8E4M3 if n.ends_with(".weight") => 2 * t.bytes,
                        _ => t.bytes,
                    })
                    .sum();
                return Some((bytes >> 20).max(1) as u32);
            };
            let Some(&Arg::Wire { node, .. }) = model.and_then(|k| at.args.get(k)) else {
                return None;
            };
            at = nodes.iter().find(|m| m.id == node)?;
        }
        None
    }

    /// The core's request for a graph, and the problems the host finds itself: input names the node's type does not
    /// have (the core sees inputs by position, never by name). Graph format version 1 (docs/graph-format.md) is read
    /// here: a number is shifted into the core's unsigned range, a choice may be its name, and a value input left out
    /// takes the catalog's default.
    fn request(&mut self, g: &Graph) -> Result<(Request, Vec<Problem>)> {
        // the frontends read graphs with the same code (graph_core::read_nodes), so they see the same problems
        let specs = std::mem::take(&mut self.specs);
        let input_dir = self.cfg.input_dir.clone();
        let models_dir = self.cfg.models_dir.clone();
        let (mut nodes, problems) = crate::graph::read_nodes(&specs, g, &mut |_, inp, s: &str| {
            // a file's name (an input image's, a model's, a LoRA's) carries its modification time and size, so a
            // changed file is a new argument and nothing made from the old one is reused
            match inp.ui.folder.as_deref() {
                Some(f) if pixelago_protocol::in_input(f) => self.intern(&input_dir.stamp(s)),
                Some(_) => self.intern(&models_dir.stamp(s)),
                None => self.intern(s),
            }
        });
        self.specs = specs;
        for node in nodes.iter_mut().filter(|n| (n.ty as usize) < self.kinds.len()) {
            node.weight_mb = self.weight_mb(&self.kinds[node.ty as usize], &node.args);
        }
        // a LoRA'd DiT stands for its base model's size (its merged layers are copies of the base's in its format, the
        // rest shared), resolved from the source through chains of LoRA nodes. An Attention node's model shares every
        // weight of the one wired in: its size.
        // (each such type: its index and where its model is among its inputs)
        // (Qwen-Image 2.1's LoRA merges into bf16, not the model's format: its int8 and fp8 layers count twice)
        let lora_tys: Vec<(u32, Option<usize>, bool)> = self
            .kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| {
                matches!(crate::nodes::generic(k.name), "Lora" | "Attention")
                    && crate::nodes::resolved(k.name).is_some()
            })
            .map(|(i, k)| {
                let widens = k.name == "Lora·Qwen-Image 2.1";
                (i as u32, k.input("diffusion_model"), widens)
            })
            .collect();
        for _ in 0..nodes.len() {
            let mut changed = false;
            for i in 0..nodes.len() {
                let Some(&(_, model, widens)) = lora_tys.iter().find(|l| l.0 == nodes[i].ty) else {
                    continue;
                };
                if nodes[i].args.len() < 2 {
                    continue;
                }
                let src = match model.and_then(|k| nodes[i].args.get(k)) {
                    Some(&Arg::Wire { node, slot }) => nodes
                        .iter()
                        .find(|m| m.id == node)
                        .and_then(|m| m.weight_mb.get(slot as usize))
                        .copied(),
                    _ => None,
                };
                let wide = if widens {
                    self.widened_mb(&nodes, &lora_tys, nodes[i].id)
                } else {
                    None
                };
                // (a LoRA kept beside MiniMax-H3's weights adds its file's size)
                let beside = match nodes[i].args.get(1) {
                    Some(Arg::Text(f)) if self.kinds[nodes[i].ty as usize].name == "Lora·MiniMax-H3 Video" => {
                        let file = self.cfg.models_dir.stamped_file(self.text(*f)).ok();
                        file.and_then(|f| std::fs::metadata(f).ok())
                            .map_or(0, |m| (m.len() >> 20) as u32)
                    }
                    _ => 0,
                };
                let mb = vec![(src.unwrap_or(0) + beside).max(wide.unwrap_or(0)).max(1)];
                if nodes[i].weight_mb != mb {
                    nodes[i].weight_mb = mb;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let types: Vec<_> = self.kinds.iter().map(|k| k.node_type()).collect();
        // a run up to some nodes (protocol 8): the graph names them in "targets", and each counts as an output node
        // for this run. (The node, not its type: another node of a target's type, as the first of two samplers when
        // the run is up to the second, is reused from the cache like any other. The cache's keys do not depend on it,
        // so what the run makes is reused by later runs.)
        if let Some(ts) = g.extra.get("targets").and_then(|v| v.as_array()) {
            let ids: Vec<u32> = ts.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect();
            for n in nodes.iter_mut().filter(|n| ids.contains(&n.id)) {
                n.output = true;
            }
        }
        // (a diffusion model that host memory cannot hold is read from disk again at every step. Of one whose steps
        // wait for that, as much as fits stays on the GPU: `WAITS_FOR_DISK`)
        let host_mb = self.e.weights.host_room() >> 20;
        let outgrows = nodes.iter().any(|n| {
            let kind = self.kinds.get(n.ty as usize);
            kind.is_some_and(|k| crate::nodes::loader_part(k.name) == Some(crate::formats::Part::DiffusionModel))
                && kind.is_some_and(|k| crate::nodes::family(k.name).is_some_and(|f| WAITS_FOR_DISK.contains(&f)))
                && n.weight_mb.iter().any(|mb| *mb as u64 > host_mb)
        });
        let part_floor_mb = if outgrows { PART_FLOOR_MB } else { self.part_floor_mb };
        let req = Request {
            types,
            nodes,
            cache: self.cache.keys().cloned().collect(),
            resident: self.resident.clone(),
            parts: self.parts.clone(),
            budget_mb: self.cfg.budget_mb,
            part_floor_mb,
            need_mb: vec![],
            stream_mb: 0,
            passes: vec![],
            host_mb: u32::MAX,
        };
        Ok((req, problems))
    }

    /// The value a model's name refers to: the output, in the cache, of its source.
    fn model(&self, name: &ModelName) -> Option<&Value> {
        let (key, slot) = name.source()?;
        self.cache.get(key).and_then(|vs| vs.get(slot))
    }

    /// Takes the model `name` off the GPU (a name that is no model's in the cache: nothing to do).
    fn evict(&self, name: &ModelName) -> Result<()> {
        match self.model(name).and_then(Value::model) {
            Some(m) => m.evict(&self.e),
            None => Ok(()),
        }
    }

    /// Lets go of the vision towers the text encoders and language models keep on the GPU, up to 3 GB with two of them:
    /// the next picture loads its own again.
    fn forget_towers(&self) {
        for v in self.cache.values().flatten() {
            match v {
                Value::KleinTextEncoder(m) => m.forget_vision(),
                Value::LanguageModel(m) => m.vision.forget(),
                _ => {}
            }
        }
        if let Some(m) = &self.chat_model {
            m.vision.forget();
        }
    }

    /// Holds the model `name` on the GPU.
    fn make_resident(&self, name: &ModelName) -> Result<()> {
        match self.model(name).and_then(Value::model) {
            Some(m) => m.make_resident(&self.e),
            None => Ok(()),
        }
    }

    /// Runs a graph. Answers Ok after the job (whether it was rejected or ran); Err when a node failed.
    pub fn submit(&mut self, g: &Graph, ev: &mut dyn FnMut(Event)) -> Result<()> {
        self.submit_until(g, ev, &AtomicBool::new(false))
    }

    /// `submit`, stopping with `Error::Interrupted` once `stop` is set: before the next node, or after the sampler's
    /// current step. A node in progress otherwise finishes (a model load cannot be cut short). What finished stays
    /// cached, as after a failure.
    pub fn submit_until(&mut self, g: &Graph, ev: &mut dyn FnMut(Event), stop: &AtomicBool) -> Result<()> {
        if let Some(p) = crate::graph::version_problem(g) {
            ev(Event::Rejected(vec![p]));
            return Ok(());
        }
        // each generic loader becomes its file's family's loader (its outputs that family's ports)
        let models = self.cfg.models_dir.clone();
        let (resolved, mut problems) = pixelago_protocol::graph_core::resolve(&self.specs, g, &|folder, file| {
            crate::formats::Part::from_folder(folder).map(|part| crate::formats::family_of(&models, part, file))
        });
        let g = &resolved;
        let (mut req, read) = self.request(g)?;
        let shape = self.shape(g, &req);
        req.passes = self.passes(g, &req);
        if self.job_room(shape, &mut req) {
            crate::elog!(
                "pixelago-server: models may use {} MB for this graph, less what each node needs beside them (measured when it last ran)",
                req.budget_mb
            );
        }
        self.e
            .weights
            .set_budget(((req.budget_mb as u64) << 20) + (self.cfg.stream_mb << 20));
        problems.extend(read);
        // (a problem on a node nothing that runs reads stops nothing, as the core's own check of it would not)
        let mut problems = pixelago_protocol::graph_core::on_checked(&req, problems);
        let plan = match crate::graph::plan(&req) {
            Answer::Errors(es) => {
                problems.extend(pixelago_protocol::graph_core::error_problems(&self.specs, g, &es));
                ev(Event::Rejected(problems));
                return Ok(());
            }
            Answer::Plan(_) if !problems.is_empty() => {
                ev(Event::Rejected(problems));
                return Ok(());
            }
            Answer::Plan(p) => p,
        };
        let missing = self.missing_files(g, &req, &plan);
        if !missing.is_empty() {
            ev(Event::Rejected(missing));
            return Ok(());
        }
        let _ = self.e.dev.reset_peak_memory();
        self.e.weights.reset_peak();
        self.job_need = 0;
        self.node_needs.clear();
        let r = self.run(g, &req, plan, ev, stop);
        self.measure(shape);
        r
    }

    /// Takes each job's budget for models from what the GPU had free as the engine started (`free_mb` MiB): what is
    /// left past the streaming window and what the job's graph was measured to need when it last ran. A graph not yet
    /// measured has the budget the engine started with (`Config::budget_mb`, which keeps 3.5 GiB for a run's
    /// temporaries: see `device::budget_mb`). A measure that falls short costs a node a slower run, not a failed one:
    /// a node that finds the card full runs again with its models streamed.
    pub fn budget_from_free(&mut self, free_mb: u64) {
        self.free_mb = Some(free_mb);
    }

    /// Plans for `budget_from_free`'s free memory on a card that really had `real_free_mb` free as the engine
    /// started (a dev tool's look at a smaller card's plans), the measure still taken against the real card.
    pub fn pretend_free(&mut self, real_free_mb: u64) {
        if let Some(f) = self.free_mb {
            self.free_shift_mb = real_free_mb.saturating_sub(f);
        }
    }

    /// Whether any model too big for the room left may be held in part, the rest streamed. One of
    /// `WAITS_FOR_DISK` that host memory cannot hold always may be; for the others it is off by default (on a
    /// 12 GB card it saved about 10 % of sampling, which is mostly compute there, and evicting the text encoder for
    /// the part cost a disk read of it every job where RAM had no room to copy it back; see
    /// docs/partial-residency.md).
    pub fn hold_in_part(&mut self, on: bool) {
        self.part_floor_mb = if on { PART_FLOOR_MB } else { 0 };
    }

    /// Sets a job's room on the GPU (`req`, of graph shape `shape`): when the graph was measured before (the engine
    /// knowing what the GPU had free as it started), the models' budget is what was free less a margin, each node's
    /// need beside the weights is the most it was measured to take (a node never measured: as much as an unmeasured
    /// graph keeps, 3.5 GiB; a VAE pass that tiles to fit, at most 1 GiB), and a step that streams keeps the streaming
    /// window too; so each step's models get what its own node leaves them, not what the job's hungriest node does (a
    /// 12 GB card holds the 9.4 GB diffusion model through sampling, its decode tiling beside it). Answers whether it
    /// did; else the job has the budget the engine started with (`Config::budget_mb`, which keeps 3.5 GiB for a run's
    /// temporaries and the window: see `device::budget_mb`). A measure that falls short costs a node a slower run, not
    /// a failed one: a node that finds the card full runs again with its models streamed. With either budget, the host
    /// memory free for the copies of the models the job evicts goes with it (`Request::host_mb`).
    fn job_room(&self, shape: u64, req: &mut Request) -> bool {
        // (the host memory the evicted models' copies may take: one with no room comes back from its file)
        req.host_mb = (self.e.weights.host_free() >> 20).min(u32::MAX as u64 - 1) as u32;
        let (Some(free), Some(needs)) = (self.free_mb, self.needs.get(&shape)) else {
            req.budget_mb = self.cfg.budget_mb;
            return false;
        };
        // (a margin for what the measure does not see: a prompt longer than the last, the pool's fragmentation)
        req.budget_mb = free.saturating_sub(NEED_MARGIN_MB).clamp(1024, u32::MAX as u64) as u32;
        req.need_mb = req
            .nodes
            .iter()
            .map(|n| {
                let need = needs.get(&n.id).map_or(UNMEASURED_NEED_MB, |b| (b >> 20) as u32);
                let tiles = self
                    .kinds
                    .get(n.ty as usize)
                    .and_then(|k| op(k.name))
                    .is_some_and(tiles_to_fit);
                if tiles { need.min(TILING_NEED_MB) } else { need }
            })
            .collect();
        req.stream_mb = self.cfg.stream_mb as u32;
        true
    }

    /// Records what the job just run (of graph shape `shape`) needed on the GPU beside its models' budgeted weights:
    /// all the engine holds there now but the parked weights on it (the CUDA context, kernels, libraries' workspaces,
    /// the memory pool, weights loaded for good), and how far the pool's use went past what it holds now.
    fn measure(&mut self, shape: u64) {
        let _ = self.note_need();
        if self.free_mb.is_none() || self.job_need == 0 {
            return;
        }
        let m = self.needs.entry(shape).or_default();
        for (&id, &need) in &self.node_needs {
            let n = m.entry(id).or_insert(0);
            *n = (*n).max(need);
        }
        crate::elog!(
            "pixelago-server: the graph needed up to {} MB of the GPU beside its models' weights",
            m.values().max().copied().unwrap_or(0) >> 20
        );
    }

    /// Takes what the node just run needed on the GPU beside its models' weights into the job's need (`job_need`):
    /// the most the GPU's memory pool held in the node less the most the weights' fetched copies held (resident or
    /// streamed: the plan gives a step that streams its window), with what the engine holds outside the pool.
    fn note_need(&mut self) -> u64 {
        let Some(free_mb) = self.free_mb else { return 0 };
        let dev = &self.e.dev;
        let (Ok(free), Ok(reserved), Ok(peak)) = (dev.free_memory(), dev.reserved_memory(), dev.peak_memory()) else {
            return 0;
        };
        // (what the engine holds outside its pool: its context, libraries' workspaces, loaded weights; then the
        // most the pool had in use in the node, less the models' weights held through it. Not the pool's reserve,
        // which keeps what streamed layers and evicted models freed until it is trimmed.)
        let outside = ((free_mb + self.free_shift_mb) << 20).saturating_sub(free + reserved);
        let need = outside + peak.saturating_sub(self.e.weights.peak_fetched());
        self.job_need = self.job_need.max(need);
        need
    }

    /// Each node's passes through its models when it runs (the plan's `passes`): a sampler's steps, a text
    /// generator's most tokens, else one, which is a text encoder's. What streaming a model costs a node, against the
    /// reload an eviction costs. Some have more than their inputs say: MiniMax-H3's image sampler its six steps,
    /// SeedVR2's as many as the image has tiles, which are not known yet (taken as eight), and a VAE's go by its tiles or
    /// chunks (taken as two).
    fn passes(&self, g: &Graph, req: &Request) -> Vec<u32> {
        g.nodes
            .iter()
            .zip(&req.nodes)
            .map(|(gn, rn)| {
                let Some(spec) = self.specs.iter().find(|t| t.name == gn.kind) else {
                    return 1;
                };
                let steps = spec
                    .inputs
                    .iter()
                    .zip(&rn.args)
                    .find_map(|(i, a)| match (&i.kind, a) {
                        (pixelago_protocol::InputKind::Num { lo, .. }, Arg::Num(v))
                            if i.name == "steps" || i.name == "max_tokens" =>
                        {
                            Some((*v as i64 + lo).clamp(1, u32::MAX as i64) as u32)
                        }
                        _ => None,
                    })
                    .unwrap_or(1);
                match op(&gn.kind) {
                    Some(Op::SampleMinimax) => 6,
                    Some(Op::SampleSeedVR2) => steps.saturating_mul(8),
                    _ if goes_by_tiles(&gn.kind) => 2,
                    _ => steps,
                }
            })
            .collect()
    }

    /// A graph's shape for `needs`: its nodes' types, wires and settings, without what changes from run to run and
    /// barely changes the memory a run needs (seeds, prompts).
    fn shape(&self, g: &Graph, req: &Request) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (gn, rn) in g.nodes.iter().zip(&req.nodes) {
            gn.kind.hash(&mut h);
            gn.id.hash(&mut h);
            let spec = self.specs.iter().find(|t| t.name == gn.kind);
            for (k, a) in rn.args.iter().enumerate() {
                let name = spec.and_then(|s| s.inputs.get(k)).map_or("", |i| i.name.as_str());
                match a {
                    Arg::Wire { node, slot } => (0u8, node, slot).hash(&mut h),
                    Arg::Num(_) if name.contains("seed") => {}
                    Arg::Num(v) => (1u8, v).hash(&mut h),
                    Arg::Text(_) if name.contains("prompt") || name == "text" => {}
                    Arg::Text(t) => (2u8, self.text(*t)).hash(&mut h),
                    Arg::Enum(v) => (3u8, v).hash(&mut h),
                    Arg::None => 4u8.hash(&mut h),
                }
            }
        }
        h.finish()
    }

    /// The files the plan's running nodes would read that are not there (a model not downloaded, an image deleted),
    /// or are models in a format the engine does not run, as problems on the inputs that name them, so the job is refused before anything runs instead of failing
    /// part-way. A node taken from the cache reads nothing, so its files are not needed.
    fn missing_files(&self, g: &Graph, req: &Request, plan: &Plan) -> Vec<Problem> {
        let mut out = vec![];
        for s in &plan.steps {
            let Step::Run { node, .. } = s else { continue };
            let (gn, rn) = (&g.nodes[*node], &req.nodes[*node]);
            let Some(spec) = self.specs.iter().find(|t| t.name == gn.kind) else {
                continue;
            };
            for (k, inp) in spec.inputs.iter().enumerate() {
                let (Some(folder), Some(Arg::Text(t))) = (&inp.ui.folder, rn.args.get(k)) else {
                    continue;
                };
                let name = file_name(self.text(*t)).to_string();
                let (dir, which) = if pixelago_protocol::in_input(folder) {
                    (&self.cfg.input_dir, "input")
                } else {
                    (&self.cfg.models_dir, "models")
                };
                if name.is_empty() {
                    continue;
                }
                match dir.file(&name) {
                    Ok(p) if p.is_file() => {
                        // a LoRA put there by hand that is not one is refused now, with the reason (a loader's file was
                        // judged as its family was read: graph_core::resolve)
                        if let Some(why) = (folder == "loras").then(|| crate::formats::lora_problem(&p)).flatten() {
                            out.push(Problem {
                                node: Some(gn.id),
                                input: Some(inp.name.clone()),
                                message: format!("{name} {why}"),
                                code: Some(pixelago_protocol::code::MODEL_FILE.into()),
                            });
                        }
                    }
                    _ => out.push(Problem {
                        node: Some(gn.id),
                        input: Some(inp.name.clone()),
                        message: format!("{name} is not in the {which} folder"),
                        code: Some(pixelago_protocol::code::MISSING_FILE.into()),
                    }),
                }
            }
        }
        out
    }

    fn run(
        &mut self,
        g: &Graph,
        req: &Request,
        plan: Plan,
        ev: &mut dyn FnMut(Event),
        stop: &AtomicBool,
    ) -> Result<()> {
        let id_of = |i: usize| g.nodes[i].id;
        let (mut run, mut reused) = (vec![], vec![]);
        for s in &plan.steps {
            match s {
                Step::Run { node, .. } => run.push(id_of(*node)),
                Step::Reuse { node, .. } => reused.push(id_of(*node)),
            }
        }
        ev(Event::Accepted { run, reused });
        // the models on the GPU as the job goes, so a job that ends early leaves the next request the truth
        let mut live = self.resident.clone();
        self.shed = false;
        self.released.clear();
        self.let_go.clear();
        let r = self.steps(g, req, &plan, ev, stop, &mut live);
        if r.is_err() {
            // a node cut short may have kernels still queued: the job is over only when the GPU is free
            let _ = self.e.dev.synchronize();
        }
        // (models a node shed for memory are not where the plan left them: the next request sees what is)
        if r.is_ok() && !self.shed {
            self.parts = plan.parts;
            self.resident = plan.resident;
        } else {
            self.resident = live;
        }
        let released = std::mem::take(&mut self.released);
        let let_go = std::mem::take(&mut self.let_go);
        self.resident
            .retain(|n| !released.iter().any(|k| n.is_of(k)) && !let_go.contains(n));
        let resident = &self.resident;
        self.parts.retain(|(k, _)| resident.contains(k));
        r
    }

    fn steps(
        &mut self,
        g: &Graph,
        req: &Request,
        plan: &Plan,
        ev: &mut dyn FnMut(Event),
        stop: &AtomicBool,
        live: &mut Vec<ModelName>,
    ) -> Result<()> {
        let id_of = |i: usize| g.nodes[i].id;
        // the cache keeps the latest job's outputs only; models no longer used, or over the budget, leave the GPU
        for name in &plan.drop_models {
            self.evict(name)?;
            live.retain(|k| k != name);
            self.parts.retain(|(k, _)| k != name);
        }
        for k in &plan.drop_cache {
            self.cache.remove(k);
        }
        let mut outs: HashMap<usize, Vec<Value>> = HashMap::new();
        // (released text encoders: each text encoder loader's node, its key, and the last step that runs a node wired to
        // it; after that step it leaves the cache, the GPU and host memory, the prompts it encoded staying cached. With
        // release_te always; otherwise when host memory cannot hold it beside the models the rest of the job streams,
        // which would then be read from their files at every pass: `crowds_streaming`)
        let mut last_use: HashMap<usize, (Option<Key>, usize)> = HashMap::new();
        {
            let index = |id: u32| req.nodes.iter().position(|m| m.id == id);
            for (si, step) in plan.steps.iter().enumerate() {
                let Step::Run { node, .. } = step else { continue };
                for a in &req.nodes[*node].args {
                    let Arg::Wire { node: src, .. } = a else { continue };
                    let Some(j) = index(*src) else { continue };
                    let ty = req.nodes[j].ty as usize;
                    if self
                        .kinds
                        .get(ty)
                        .is_some_and(|k| crate::nodes::generic(k.name) == "LoadTextEncoder")
                    {
                        let key = plan.steps.iter().find_map(|s| match s {
                            Step::Run { node, key, .. } | Step::Reuse { node, key } if *node == j => Some(key.clone()),
                            _ => None,
                        });
                        last_use.insert(j, (key.flatten(), si));
                    }
                }
            }
        }
        for (si, step) in plan.steps.iter().enumerate() {
            match step {
                Step::Reuse { node, key } => {
                    let k = key
                        .as_ref()
                        .ok_or_else(|| Error::Core("a reused step without a key".into()))?;
                    let v = self
                        .cache
                        .get(k)
                        .ok_or_else(|| Error::Core("a reused output is not cached".into()))?;
                    outs.insert(*node, v.clone());
                }
                Step::Run { node, key, mem } => {
                    if stop.load(Ordering::Relaxed) {
                        return Err(Error::Interrupted);
                    }
                    if std::env::var_os("PIXELAGO_NEED_LOG").is_some() {
                        crate::elog!(
                            "pixelago-server: node {}'s plan: budget {} MB, need {} MB, passes {}: {mem:?}",
                            id_of(*node),
                            req.budget_mb,
                            req.need_mb.get(*node).copied().unwrap_or(0),
                            req.passes.get(*node).copied().unwrap_or(1)
                        );
                    }
                    // (the window's evictions too: on the GPU it is all one, and their memory is free before the loads)
                    for name in mem.evict.iter().chain(&mem.window) {
                        self.evict(name)?;
                        live.retain(|k| k != name);
                        self.parts.retain(|(k, _)| k != name);
                    }
                    // (a small card: what the evictions freed goes back to the driver before the loads fetch, see below)
                    let small = self.cfg.budget_mb < 16 << 10;
                    if small && !mem.evict.is_empty() {
                        crate::device::trim_pool(&self.e.dev.ctx);
                    }
                    if !mem.load.is_empty() || !mem.evict.is_empty() || !mem.part.is_empty() || !mem.window.is_empty() {
                        crate::elog!(
                            "pixelago-server: node {}: {} model(s) made resident, {} in part, {} evicted",
                            id_of(*node),
                            mem.load.len(),
                            mem.part.len(),
                            mem.evict.len() + mem.window.len()
                        );
                    }
                    // (each step's room for weights, with a room per node: its budget less its node's need, and never
                    // less than what is resident and a window more, so streamed layers always find room)
                    if req.stream_mb > 0 {
                        let base = (req.budget_mb as u64)
                            .saturating_sub(req.need_mb.get(*node).copied().unwrap_or(0) as u64)
                            << 20;
                        let held = self.e.weights.parked_on_gpu() + ((req.stream_mb as u64) << 20);
                        self.e.weights.set_budget(base.max(held));
                    }
                    for name in &mem.load {
                        self.make_resident(name)?;
                        live.retain(|k| k != name);
                        live.push(name.clone());
                        self.parts.retain(|(k, _)| k != name);
                    }
                    // (a model too big for the room left: as much of it as fits held, its first blocks, the rest
                    // streamed)
                    for (name, mb) in &mem.part {
                        self.e.weights.limit_next_hold(Some((*mb as u64) << 20));
                        let r = self.make_resident(name);
                        self.e.weights.limit_next_hold(None);
                        r?;
                        live.retain(|k| k != name);
                        live.push(name.clone());
                        self.parts.retain(|(k, _)| k != name);
                        self.parts.push((name.clone(), *mb));
                    }
                    if small {
                        crate::device::trim_pool(&self.e.dev.ctx);
                    }
                    let inputs = self.inputs(req, &outs, *node)?;
                    let stays = self.stay(g, req, *node, mem, live);
                    let _ = self.e.dev.reset_peak_memory();
                    self.e.weights.reset_peak();
                    let t0 = Instant::now();
                    let id = id_of(*node);
                    ev(Event::NodeStart { node: id });
                    let v = match self.exec(g, req, *node, inputs.clone(), ev, stop) {
                        // out of GPU memory with models resident (a card too small for the plan's 3.5 GB of a node's
                        // temporaries, as a 1024 px image's encoding needs more), or with as many streamed layers ahead
                        // of their use as the budget lets: the models leave the GPU, to stream their layers instead,
                        // those no further ahead than the window, and the node runs again (the same result, slower)
                        Err(Error::OutOfMemory(why))
                            if !live.is_empty() || stays.is_some() || !mem.stream.is_empty() =>
                        {
                            let _ = self.e.dev.synchronize();
                            crate::elog!(
                                "pixelago-server: node {id}: the GPU's memory was full ({why}); the {} model(s) kept on it leave it (to stream instead), and the node runs again with fewer layers on it",
                                live.len() + stays.iter().len()
                            );
                            for name in std::mem::take(live).iter().chain(&stays) {
                                self.evict(name)?;
                            }
                            self.forget_towers();
                            self.shed = true;
                            crate::device::trim_pool(&self.e.dev.ctx);
                            let budget = self.e.weights.budget();
                            self.e.weights.set_budget(self.cfg.stream_mb << 20);
                            let again = self.exec(g, req, *node, inputs, ev, stop);
                            self.e.weights.set_budget(budget);
                            again?
                        }
                        Err(e) => {
                            if let Some(name) = &stays {
                                let _ = self.e.dev.synchronize();
                                self.evict(name)?;
                            }
                            return Err(e);
                        }
                        Ok(v) => v,
                    };
                    self.e.dev.synchronize()?;
                    let need = self.note_need();
                    if let Some(name) = &stays {
                        self.evict(name)?;
                    }
                    // (on a small card the towers' room is worth more than the moment their loading takes)
                    if small {
                        self.forget_towers();
                    }
                    let n = self.node_needs.entry(id).or_insert(0);
                    *n = (*n).max(need);
                    // (PIXELAGO_NEED_LOG: each node's need, to find which one sets a graph's)
                    if std::env::var_os("PIXELAGO_NEED_LOG").is_some() {
                        crate::elog!(
                            "pixelago-server: node {id} needed {} MB beside its models' weights",
                            need >> 20
                        );
                    }
                    // (a small card: the memory pool's cache goes back to the driver between nodes; the weight store's
                    // copies and the compute stream cannot share what the other freed until then, so the pool would
                    // keep growing until a node finds the card full)
                    if small {
                        crate::device::trim_pool(&self.e.dev.ctx);
                    }
                    ev(Event::NodeDone {
                        node: id,
                        ms: t0.elapsed().as_millis() as u64,
                    });
                    if let Some(k) = key {
                        self.cache.insert(k.clone(), v.clone());
                    }
                    outs.insert(*node, v);
                    // a model held in part that no later step passes through, when later ones have models of their own:
                    // it leaves the GPU to them (a video's decoder, in what a part left it, had to work out of host
                    // memory, which a model held in part has filled already)
                    let later = |f: &dyn Fn(&ModelName) -> bool| {
                        plan.steps[si + 1..].iter().any(|s| match s {
                            Step::Run { mem, .. } => (mem.keep.iter().chain(&mem.load).chain(&mem.stream))
                                .chain(mem.part.iter().map(|p| &p.0))
                                .any(f),
                            _ => false,
                        })
                    };
                    let done: Vec<ModelName> = (self.parts.iter().map(|p| &p.0))
                        .filter(|k| live.contains(k) && !later(&|n| n == *k) && later(&|_| true))
                        .cloned()
                        .collect();
                    for name in done {
                        self.evict(&name)?;
                        live.retain(|k| *k != name);
                        self.parts.retain(|(k, _)| *k != name);
                        self.let_go.push(name);
                        self.e.dev.synchronize()?;
                        crate::device::trim_pool(&self.e.dev.ctx);
                    }
                    // text encoders this step was the last to use: released
                    let done: Vec<usize> = last_use
                        .iter()
                        .filter(|(_, (_, s))| *s == si)
                        .map(|(j, _)| *j)
                        .collect();
                    for j in done {
                        let (k, _) = last_use.remove(&j).unwrap();
                        let te_mb = req.nodes[j].weight_mb.first().copied().unwrap_or(0);
                        // (one still on the GPU keeps no host copy: releasing it would free none)
                        let on_gpu = k.as_ref().is_some_and(|k| live.iter().any(|n| n.is_of(k)));
                        if !self.release_te && (on_gpu || !self.crowds_streaming(req, plan, si, live, te_mb)) {
                            continue;
                        }
                        outs.remove(&j);
                        if let Some(k) = k {
                            // (the resident list holds models by name, not by their loader's key)
                            let names: Vec<ModelName> = live.iter().filter(|n| n.is_of(&k)).cloned().collect();
                            for name in &names {
                                self.evict(name)?;
                            }
                            live.retain(|n| !n.is_of(&k));
                            self.cache.remove(&k);
                            crate::elog!("pixelago-server: node {}: its text encoder released", id_of(*node));
                            // (resident or not as the job began: not after it, whatever the plan says)
                            self.released.push(k);
                        }
                        // (its weights went with their last handle: the GPU's pool gives the memory back)
                        self.e.dev.synchronize()?;
                        crate::device::trim_pool(&self.e.dev.ctx);
                    }
                }
            }
        }
        Ok(())
    }

    /// Holds the first layers of the model a step streams on the GPU, as many as the room nothing else has takes, for a
    /// step of many passes (a sampler's, a text generator's): they then stream at none of them. Answers the model, which
    /// is to leave the GPU after the step (`evict`). No other model leaves for it, which is what a part of the plan's does
    /// (`hold_in_part`), and the plan knows nothing of it.
    fn stay(
        &mut self,
        g: &Graph,
        req: &Request,
        node: usize,
        mem: &pixelago_protocol::graph_core::MemActions,
        live: &[ModelName],
    ) -> Option<ModelName> {
        let passes = req.passes.get(node).copied().unwrap_or(1);
        let name = mem.stream.first().filter(|n| !live.contains(n))?;
        // (a VAE's tiles are as large as the room it finds; the others hold what fits themselves)
        let kind = &g.nodes[node].kind;
        let itself = matches!(
            op(kind),
            Some(Op::SampleMinimaxVideo | Op::GenerateText | Op::IdeogramMagicPrompt)
        );
        if passes < 2 || goes_by_tiles(kind) || !mem.part.is_empty() || itself {
            return None;
        }
        // (what the step's node was measured to need left out, and the window the other layers stream through)
        let need = req.need_mb.get(node).copied().unwrap_or(0) as u64;
        let room = (req.budget_mb as u64).saturating_sub(need + req.stream_mb as u64) << 20;
        let room = room.saturating_sub(self.e.weights.parked_on_gpu());
        if room < (PART_FLOOR_MB as u64) << 20 {
            return None;
        }
        self.e.weights.stay_next_hold(room);
        let r = self.make_resident(name);
        self.e.weights.limit_next_hold(None);
        // (it can still stream: a file it cannot read is then said by the node)
        if let Err(e) = r {
            crate::elog!(
                "pixelago-server: node {}: its model's layers could not stay on the GPU: {e}",
                g.nodes[node].id
            );
            return None;
        }
        crate::elog!(
            "pixelago-server: node {}: up to {} MB of its model's first layers stay on the GPU while it runs",
            g.nodes[node].id,
            room >> 20
        );
        Some(name.clone())
    }

    /// Whether a text encoder of `te_mb` MB in host memory (sent off the GPU), whose last use in the job was step `si`, takes host memory the rest of the
    /// job's streamed models need: those streamed (or held in part) in a later step and not on the GPU now (`live`),
    /// with it, more than the store can keep in host memory. Such a model's weights without room for a host copy are
    /// read from their file at every pass: a 2048 x 2048 Ideogram edit on a 16 GB machine read 9 GB a step from disk
    /// with the text encoder's copy kept, and its steps took about twice as long.
    fn crowds_streaming(&self, req: &Request, plan: &Plan, si: usize, live: &[ModelName], te_mb: u32) -> bool {
        // (each model's MB, by name: a loader's output as the core names it)
        let key_of = |n: usize| {
            plan.steps.iter().find_map(|s| match s {
                Step::Run { node, key, .. } | Step::Reuse { node, key } if *node == n => key.clone(),
                _ => None,
            })
        };
        let mb_of = |name: &ModelName| {
            req.nodes.iter().enumerate().find_map(|(n, node)| {
                let k = key_of(n)?;
                node.weight_mb
                    .iter()
                    .enumerate()
                    .find(|&(slot, &mb)| mb > 0 && ModelName::of(&k, slot as u32) == *name)
                    .map(|(_, &mb)| mb as u64)
            })
        };
        let mut later: Vec<&ModelName> = vec![];
        for step in &plan.steps[si + 1..] {
            let Step::Run { mem, .. } = step else { continue };
            for name in mem.stream.iter().chain(mem.part.iter().map(|(n, _)| n)) {
                if !live.contains(name) && !later.contains(&name) {
                    later.push(name);
                }
            }
        }
        if later.is_empty() {
            return false;
        }
        let need_mb = te_mb as u64 + later.iter().filter_map(|n| mb_of(n)).sum::<u64>();
        need_mb << 20 > self.e.weights.host_room()
    }

    /// Whether to release each text encoder after its last use in a job (protocol 11).
    pub fn set_release_text_encoders(&mut self, on: bool) {
        self.release_te = on;
    }

    /// A running node's arguments: wires resolved to their sources' outputs (sources come earlier in the plan).
    fn inputs(&self, req: &Request, outs: &HashMap<usize, Vec<Value>>, i: usize) -> Result<Vec<Option<Value>>> {
        let n = &req.nodes[i];
        n.args
            .iter()
            .map(|a| match a {
                Arg::Wire { node, slot } => {
                    let j = req
                        .nodes
                        .iter()
                        .position(|m| m.id == *node)
                        .ok_or_else(|| bad("dangling wire".into()))?;
                    let v = outs.get(&j).and_then(|vs| vs.get(*slot as usize)).cloned();
                    v.map(Some)
                        .ok_or_else(|| Error::Core(format!("node {}: a source's output is missing", n.id)))
                }
                _ => Ok(None),
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn exec(
        &mut self,
        g: &Graph,
        req: &Request,
        i: usize,
        ins: Vec<Option<Value>>,
        ev: &mut dyn FnMut(Event),
        stop: &AtomicBool,
    ) -> Result<Vec<Value>> {
        let n = &req.nodes[i];
        let kind = g.nodes[i].kind.as_str();
        let Some(op) = op(kind) else {
            return Err(bad(format!("no implementation for node type {kind}")));
        };
        let mut node = run::Node {
            id: n.id,
            e: &self.e,
            cfg: &self.cfg,
            tok: &self.tok,
            specs: &self.specs,
            g,
            a: run::Ins {
                id: n.id,
                kind: &self.kinds[n.ty as usize],
                args: &n.args,
                wired: &ins,
                texts: &self.texts,
            },
            ev,
            stop,
        };
        node.run(op, &mut self.saved)
    }
}

/// Generate text's pace past which it says it is slow (seconds a token: 5 minutes or more for an expansion; a 16 GB
/// card streaming from memory does 0.13, 12 GB 0.22), and the length it estimates a run by (an
/// expansion's thinking and answer: MiniMax-H3-Image-PE's are 600 to 1,500 tokens).
const SLOW_TOKEN_S: f64 = 0.3;
const TYPICAL_TOKENS: usize = 1000;

/// The start of a text, for a message.
fn preview(t: &str) -> String {
    let t = t.trim();
    match t.char_indices().nth(120) {
        Some((i, _)) => format!("{}...", &t[..i]),
        None if t.is_empty() => "(empty)".into(),
        None => t.to_string(),
    }
}

#[cfg(test)]
mod tests {
    /// A cache key's texts are found through its sources: a sampler's key holds its loader's file.
    #[test]
    fn a_keys_texts_include_its_sources() {
        // loader: type 7, one text (id 3); sampler: type 9, a number, the loader's slot 0, a choice, nothing
        let loader = vec![7, 1, 2, 3];
        let mut sampler = vec![9, 4, 1, 42, 5, 0];
        sampler.extend(&loader);
        sampler.extend([3, 1, 4]);
        assert_eq!(super::key_texts(&loader), [3]);
        assert_eq!(super::key_texts(&sampler), [3]);
        // (a key cut short names what it reached)
        assert_eq!(super::key_texts(&sampler[..6]), Vec::<u32>::new());
    }

    /// What is not a model is not one to the memory plan: nothing is evicted or unloaded for a text or an image.
    #[test]
    fn a_value_that_is_not_a_model_has_no_model() {
        use super::Value;
        use std::sync::Arc;
        assert!(Value::Text(Arc::new("a fox".into())).model().is_none());
        let image = Value::Image {
            rgb: Arc::new(vec![0; 3]),
            alpha: None,
            w: 1,
            h: 1,
        };
        assert!(image.model().is_none());
    }

    /// The specs a graph is read against list the types in the core's order: a node's type is its position in both,
    /// so a spec at another position than its kind would run every node as some other type.
    #[test]
    fn the_specs_list_the_kinds_in_the_cores_order() {
        let kinds = crate::nodes::catalog();
        let specs = crate::server::catalog(&kinds);
        assert_eq!(kinds.len(), specs.len());
        for (i, (k, s)) in kinds.iter().zip(&specs).enumerate() {
            assert_eq!(k.name, s.name, "position {i}");
        }
    }

    /// Every input that names a file (a loader's, a LoRA's, Load image's) is one the executor stamps (Folder::stamp):
    /// it goes by the input's folder.
    #[test]
    fn every_file_input_has_its_folder() {
        // every file input has its folder
        let cat = crate::server::catalog(&crate::nodes::catalog());
        let mut files = 0;
        for t in &cat {
            for i in &t.inputs {
                let file = matches!(i.kind, pixelago_protocol::InputKind::Text)
                    && matches!(i.name.as_str(), "file" | "lora" | "image" | "sound" | "video");
                assert_eq!(file, i.ui.folder.is_some(), "{}: {}", t.name, i.name);
                files += file as usize;
            }
        }
        assert!(files > 8, "{files}");
    }

    /// The catalog and the executor agree: every type a checked graph can bring to `exec` has its `Op` (a generic type
    /// never comes, as checking puts its family's in its place), and every name `OPS` runs is in the catalog. And each
    /// resolved type is built as the node it stands for (the catalog picks them from `RESOLVED` by key): its outputs
    /// are the generic node's, and it has the generic node's inputs (a family's may add settings; MiniMax-H3's Empty
    /// latent alone takes no image: its images are square).
    #[test]
    fn the_executor_runs_every_type_in_the_catalog() {
        use super::{OPS, op};
        use crate::nodes::{RESOLVED, catalog};
        let cat = catalog();
        let generic = |n: &str| RESOLVED.iter().any(|r| r.generic == n);
        let mut missing = vec![];
        for k in &cat {
            assert!(!k.name.is_empty(), "a catalog entry with no name");
            match (generic(k.name), op(k.name)) {
                (true, Some(o)) => panic!("{}: a generic type, which never runs, has {o:?}", k.name),
                (false, None) => missing.push(k.name),
                _ => {}
            }
        }
        assert!(missing.is_empty(), "no implementation in exec for {missing:?}");
        for (n, _) in OPS {
            assert!(
                cat.iter().any(|k| k.name == *n),
                "{n}: exec runs it, the catalog has no such type"
            );
        }
        let kind = |n: &str| {
            cat.iter()
                .find(|k| k.name == n)
                .unwrap_or_else(|| panic!("{n}: not in the catalog"))
        };
        fn names<T>(v: &[(&'static str, T)]) -> Vec<&'static str> {
            v.iter().map(|p| p.0).collect()
        }
        let mut wrong = vec![];
        for r in RESOLVED {
            let (t, g) = (kind(r.name), kind(r.generic));
            let lacks = names(&g.inputs)
                .into_iter()
                .filter(|i| {
                    let allowed = t.name == "EmptyLatent·MiniMax-H3" && *i == "image";
                    !names(&t.inputs).contains(i) && !allowed
                })
                .count();
            if names(&t.outputs) != names(&g.outputs) || lacks > 0 {
                wrong.push(format!(
                    "{}: {:?} -> {:?}, but {}: {:?} -> {:?}",
                    t.name,
                    names(&t.inputs),
                    names(&t.outputs),
                    g.name,
                    names(&g.inputs),
                    names(&g.outputs)
                ));
            }
        }
        assert!(
            wrong.is_empty(),
            "resolved types unlike their generic node:\n{}",
            wrong.join("\n")
        );
    }

    /// The catalog's families are keyed, not placed: each resolved type is named `<generic>·<family>` and is the only
    /// one for its generic node and family; each loader's family has its part among the formats (which recognise its
    /// files and say what it weighs), and each part the formats know has its loader. The plan's LoRA chains read a
    /// chain node's model first and a loader's file first.
    #[test]
    fn families_are_keyed_alike_in_nodes_and_formats() {
        use crate::nodes::{RESOLVED, catalog, loader_part};
        let cat = catalog();
        let mut keys = std::collections::HashSet::new();
        for r in RESOLVED {
            assert_eq!(r.name, format!("{}·{}", r.generic, r.family), "a resolved type's name");
            assert!(keys.insert((r.generic, r.family)), "{}: twice in RESOLVED", r.name);
            assert!(cat.iter().any(|k| k.name == r.name), "{}: not in the catalog", r.name);
        }
        let parts = crate::formats::parts();
        let mut loaders = vec![];
        for r in RESOLVED {
            if let Some(part) = loader_part(r.name) {
                assert!(
                    parts.contains(&(r.family, part)),
                    "{}: formats.rs knows no {} {part:?} (its files would not resolve, nor be weighed)",
                    r.name,
                    r.family
                );
                loaders.push((r.family, part));
            }
        }
        for p in &parts {
            assert!(
                loaders.contains(p),
                "formats.rs knows {p:?}, which no loader in RESOLVED loads"
            );
        }
        for k in &cat {
            let first = k.inputs.first().map(|i| i.0);
            match crate::nodes::generic(k.name) {
                "Lora" | "Attention" => assert_eq!(first, Some("diffusion_model"), "{}", k.name),
                _ if loader_part(k.name).is_some() => assert_eq!(first, Some("file"), "{}", k.name),
                _ => {}
            }
        }
    }

    /// Every input an `Op` reads by name (exec/run.rs: an `Ins` call with a literal name in the `Op`'s function) is
    /// an input of every catalog type that runs as that `Op`, of the kind the call reads: a wire for `wire`, a text for
    /// `text` (and for `text_or`, with its wired twin `<name>_text`), a number for `num`, a choice for `choice`. And
    /// each `Op` reads at least one input, so a function the scan cannot find fails here.
    #[test]
    fn ops_read_inputs_their_types_have() {
        use crate::graph::Spec;
        let src = include_str!("exec/run.rs");
        let cat = catalog();
        // the function each Op runs: `Op::X => self.f(` in the dispatch
        let fn_of = |op: &str| -> &str {
            let at = src
                .find(&format!("Op::{op} => self."))
                .unwrap_or_else(|| panic!("run.rs: no dispatch for Op::{op}"));
            let rest = &src[at + format!("Op::{op} => self.").len()..];
            &rest[..rest.find('(').unwrap()]
        };
        let body_of = |f: &str| -> &str {
            let at = src
                .find(&format!("    fn {f}("))
                .unwrap_or_else(|| panic!("run.rs: no fn {f}"));
            let rest = &src[at + 4..];
            let end = ["\n    fn ", "\n    pub fn ", "\n}"]
                .iter()
                .filter_map(|e| rest.find(e))
                .min()
                .unwrap();
            &rest[..end]
        };
        let mut wrong = vec![];
        let mut ops = 0;
        for (name, _) in OPS.iter().copied().chain(
            cat.iter()
                .filter(|k| op(k.name) == Some(Op::Attention))
                .map(|k| (k.name, Op::Attention)),
        ) {
            let o = op(name).unwrap();
            let kind = cat.iter().find(|k| k.name == name).unwrap();
            let body = body_of(fn_of(&format!("{o:?}")));
            let mut reads = 0;
            for call in ["wire", "text_or", "text", "num", "choice", "arg", "model_file"] {
                let pat = format!(".{call}(\"");
                let mut rest = body;
                while let Some(at) = rest.find(&pat) {
                    rest = &rest[at + pat.len()..];
                    let input = &rest[..rest.find('"').unwrap()];
                    reads += 1;
                    let spec = kind.inputs.iter().find(|i| i.0 == input).map(|i| &i.1);
                    let fits = match (call, spec) {
                        (_, None) => false,
                        ("wire", Some(s)) => matches!(s, Spec::Wire { .. }),
                        ("text" | "model_file", Some(s)) => matches!(s, Spec::Text),
                        ("text_or", Some(s)) => {
                            matches!(s, Spec::Text)
                                && kind
                                    .inputs
                                    .iter()
                                    .any(|i| i.0 == format!("{input}_text") && matches!(i.1, Spec::Wire { .. }))
                        }
                        ("num", Some(s)) => matches!(s, Spec::Num { .. }),
                        ("choice", Some(s)) => matches!(s, Spec::Enum { .. }),
                        _ => true,
                    };
                    if !fits {
                        wrong.push(format!(
                            "{name} ({o:?}): {call}(\"{input}\"), but its inputs are {:?}",
                            kind.inputs.iter().map(|i| i.0).collect::<Vec<_>>()
                        ));
                    }
                }
            }
            assert!(
                reads > 0,
                "{name} ({o:?}): its function in run.rs reads no input by name"
            );
            ops += 1;
        }
        assert!(ops >= OPS.len());
        assert!(
            wrong.is_empty(),
            "inputs read that the types lack:\n{}",
            wrong.join("\n")
        );
    }

    /// Sample's schedule with a denoise below 1 is the longer schedule's tail, as recorded; at 1 it is
    /// the whole schedule, at 0 none.
    #[test]
    fn denoise_cuts_the_schedule_to_its_tail() {
        use crate::sampling::fixture::DENOISED;
        use crate::sampling::schedule::ModelSampling;
        let ms = |f: &str| {
            if f == "moss" {
                ModelSampling::DiscreteFlow {
                    shift: 5.0,
                    multiplier: 1.0,
                }
            } else {
                ModelSampling::Flux { shift: 2.02 }
            }
        };
        for (fam, name, steps, d, want) in DENOISED {
            let family = (*fam == "klein").then_some(crate::formats::KLEIN);
            let idx = crate::nodes::scheduler_names(family)
                .iter()
                .position(|n| n == name)
                .unwrap() as u32;
            let (_, got) = sampler_and_schedule(0, idx, &Arg::Num(*d), &ms(fam), family, *steps, 0).unwrap();
            assert_eq!(&got, want, "{fam} {name} {steps} at denoise {d}");
        }
        let full = |d: u32| {
            sampler_and_schedule(0, 0, &Arg::Num(d), &ms("moss"), None, 25, 0)
                .unwrap()
                .1
        };
        assert_eq!(
            full(100),
            crate::sampling::schedule::schedule("simple", &ms("moss"), 25, 0).unwrap(),
            "denoise 1: the whole schedule"
        );
        assert!(full(0).is_empty(), "denoise 0: nothing to run");
    }
    use super::*;

    fn kind(name: &str) -> pixelago_protocol::NodeTypeSpec {
        crate::server::catalog(&catalog())
            .into_iter()
            .find(|k| k.name == name)
            .unwrap()
    }

    fn args(name: &str, json: serde_json::Value) -> (Vec<Arg>, Vec<String>) {
        let inputs: HashMap<String, Input> = serde_json::from_value(json).unwrap();
        let mut texts: Vec<String> = vec![];
        crate::graph::node_args(&kind(name), &inputs, &mut |_, s| {
            texts.push(s.to_string());
            texts.len() as u32 - 1
        })
    }

    #[test]
    fn format_v1_inputs() {
        // Sample·MOSS-Image: diffusion_model, positive, negative, latent, seed, steps, cfg, skip_layer_guidance, sampler, scheduler
        let (a, unknown) = args(
            "Sample·MOSS-Image",
            serde_json::json!({"diffusion_model": [1, 1], "positive": [2, 0], "latent": [3, 0], "seed": 7, "steps": 20,
                               "sampler": "er_sde", "scheduler": 1, "sed": 3}),
        );
        assert_eq!(
            unknown,
            vec!["sed".to_string()],
            "an input the type does not have is reported"
        );
        assert_eq!(a[2], Arg::None, "a wire left out stays out");
        assert_eq!(a[5], Arg::Num(19), "steps 1..=200: 20 reaches the core as 19");
        assert_eq!(a[6], Arg::Num(250), "cfg left out takes the default, 250");
        assert_eq!(a[7], Arg::Enum(1), "skip-layer guidance left out takes its default, on");
        // (er_sde is the sixth sampler; scheduler 1 is sgm_uniform)
        assert_eq!(
            (a[8].clone(), a[9].clone()),
            (Arg::Enum(5), Arg::Enum(1)),
            "a choice by name or by index"
        );
        let (a, _) = args(
            "Sample·MOSS-Image",
            serde_json::json!({"sampler": "dpm", "scheduler": 99, "steps": 0, "seed": -1}),
        );
        assert_eq!(
            (a[8].clone(), a[9].clone()),
            (Arg::Enum(crate::sampling::solvers::SAMPLERS.len() as u32), Arg::Enum(9)),
            "an unknown choice is past the last"
        );
        assert_eq!(a[5], Arg::Num(200), "steps 0 is out of 1..=200: sent as span + 1");
        assert_eq!(a[4], Arg::Num(u32::MAX), "a negative seed is out of range");
        let (a, _) = args("Sample·MOSS-Image", serde_json::json!({}));
        assert_eq!(
            (a[8].clone(), a[9].clone()),
            (Arg::Enum(0), Arg::Enum(0)),
            "a choice left out takes its first"
        );
        // a signed range: LoRA strength -1000..=1000
        let (a, _) = args(
            "Lora·MOSS-Image",
            serde_json::json!({"lora": "x.safetensors", "strength": -50}),
        );
        assert_eq!(a[2], Arg::Num(950));
        // a text with no default stays missing; a number where a text goes is refused by the core (kind)
        let (a, _) = args("EncodeText·MOSS-Image", serde_json::json!({"text_encoder": [1, 0]}));
        assert_eq!(a[1], Arg::None);
        let (a, _) = args("EncodeText·MOSS-Image", serde_json::json!({"prompt": 3}));
        assert_eq!(a[1], Arg::Num(0));
    }
}
