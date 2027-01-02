//! What a model file is, from its header alone (tensor names, dtypes and shapes): which model family it belongs to
//! and which part it is (diffusion model, text encoder, VAE), and whether it is in a format the engine runs. The
//! generic loaders (LoadDiffusionModel, LoadTextEncoder, LoadVAE) take their outputs' types from this
//! (graph_core::resolve), and the file lists carry it, so a frontend can tell a file's family before it is chosen.
//! A file put in the models folder by hand (another size, another quantization, another model) is refused with a
//! reason before a run, instead of failing part-way through loading it.
//!
//! The families are recognised by the keys their files carry (the common checkpoint layouts' key names); the formats
//! are the ones this engine's kernels take.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::folder::Folder;
use crate::safetensors::{Checkpoint, FileDType};

pub const MOSS: &str = "MOSS-Image";
pub const MINIMAX: &str = "MiniMax-H3";
/// MiniMax-H3's video model (with sound) and its video VAE; its text encoder is the image model's (`MINIMAX`).
pub const MINIMAX_VIDEO: &str = "MiniMax-H3 Video";
/// The VAE of MiniMax-H3's sound.
pub const MINIMAX_AUDIO: &str = "MiniMax-H3 Audio";
/// LTX-2.5: a video model with sound, its text encoder (Gemma 4 12B), its video VAE and its latent upscaler.
pub const LTX: &str = "LTX-2.5";
/// The VAE of its sound.
pub const LTX_AUDIO: &str = "LTX-2.5 Audio";
pub const KLEIN: &str = "FLUX.2 Klein";
/// FLUX.2 Klein 4B: the same design as Klein 9B, smaller, with Qwen3 4B as its text encoder (a family of its own, so the
/// two sizes' files are not wired together).
pub const KLEIN4: &str = "FLUX.2 Klein 4B";
/// FLUX.2's latents (and its VAE): MOSS-Image's and FLUX.2 Klein's.
pub const FLUX2: &str = "FLUX.2";
/// Qwen3 4B, a text encoder two models read (FLUX.2 Klein 4B and Z-Image, each its own way): a family of its own, so
/// the file serves both; Encode text takes the family of the Sample it feeds.
pub const QWEN3_4B: &str = "Qwen3 4B";
pub const ZIMAGE: &str = "Z-Image";
/// FLUX.1's latents (and its VAE, ae.safetensors): Z-Image's.
pub const FLUX1: &str = "FLUX.1";
pub const KREA2: &str = "Krea 2";
/// Wan 2.1's latents (and its VAE, qwen_image_vae.safetensors): Krea 2's.
pub const WAN21: &str = "Wan 2.1";
/// Qwen-Image 2.1 (and its Turbo): its diffusion model, Qwen3-VL 8B as its text encoder, and its VAE (the Wan 2.2
/// layout, 64 latent channels).
pub const QI21: &str = "Qwen-Image 2.1";
/// Ideogram 4.6: its diffusion model (on FLUX.2's latents, so FLUX.2's VAE), with Qwen3-VL 8B as its text encoder (the
/// file Qwen-Image 2.1 reads: `QI21_OR_IDEOGRAM`).
pub const IDEOGRAM: &str = "Ideogram 4.6";
/// Qwen3-VL 8B: Qwen-Image 2.1's text encoder and Ideogram 4.6's (the graph core takes the one its loader feeds).
pub const QI21_OR_IDEOGRAM: &str = "Qwen-Image 2.1|Ideogram 4.6";
/// SeedVR2 (3B and 7B): a one-step restoring upscaler, its diffusion model and its VAE (a causal 3D VAE run on one
/// frame, 16 latent channels).
pub const SEEDVR2: &str = "SeedVR2";
/// A Qwen3.5-family language model that generates text (MiniMax-H3-Image-PE, a Qwen3.8 27B), for Generate text.
pub const QWEN35_LM: &str = "Qwen3.5";
/// Qwen3.5 9B in int8 convrot (`comfy_quant` tags), with its head: MOSS-Image's text encoder, and a language model for
/// Generate text (the graph core takes the one what its loader feeds takes).
pub const MOSS_OR_QWEN35: &str = "MOSS-Image|Qwen3.5";

/// A part of a model, which one generic loader loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    DiffusionModel,
    TextEncoder,
    Vae,
    LatentUpscaler,
}

impl Part {
    /// The models folder files of this part are listed from.
    pub fn folder(self) -> &'static str {
        match self {
            Part::DiffusionModel => "diffusion_models",
            Part::TextEncoder => "text_encoders",
            Part::Vae => "vae",
            Part::LatentUpscaler => "latent_upscale_models",
        }
    }

    pub fn from_folder(f: &str) -> Option<Part> {
        [Part::DiffusionModel, Part::TextEncoder, Part::Vae, Part::LatentUpscaler]
            .into_iter()
            .find(|p| p.folder() == f)
    }

    fn what(self) -> &'static str {
        match self {
            Part::DiffusionModel => "diffusion model",
            Part::TextEncoder => "text encoder",
            Part::Vae => "VAE",
            Part::LatentUpscaler => "latent upscaler",
        }
    }

    /// The loader that takes it, as the frontends title it.
    fn loader(self) -> &'static str {
        match self {
            Part::DiffusionModel => "Load diffusion model",
            Part::TextEncoder => "Load text encoder",
            Part::Vae => "Load VAE",
            Part::LatentUpscaler => "Load latent upscaler",
        }
    }
}

/// A model part the engine knows: the keys that say a file is it (all present), and the format it must be in to run.
struct Model {
    family: &'static str,
    part: Part,
    is: &'static [&'static str],
    /// the format this engine runs, as said when a file of this model is in another
    runs: &'static str,
    /// tensors that must be there for it to run, with their dtypes (None: any)
    has: &'static [(&'static str, Option<FileDType>)],
    /// tensors whose presence means another variant (that does not run here)
    not: &'static [&'static str],
    /// a tensor whose size on one axis says which size of the model it is: (tensor, axis, the size that runs here)
    width: Option<(&'static str, usize, usize)>,
    /// a linear whose format tag (`<name>.comfy_quant`, JSON) must say it is rotated (convrot) or not: int8
    /// Qwen3.5 files are MOSS-Image's text encoder rotated, a language model for Generate text not
    rotated: Option<(&'static str, bool)>,
    /// what it puts on the GPU (its loader's weight in the plan)
    weight: Weight,
    /// where its linears are, for a model on the shared linear (models::linear), which reads them in any format it
    /// knows: every quantized weight under these prefixes must be one (`bad_linear`). Empty: a model whose format
    /// `has` and `rotated` say.
    linears: &'static [&'static str],
}

/// What a model part puts on the GPU, from its file: the plan's weight for the loader that loads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    /// the file's size times `num`, in MB, over `den`: a model held as stored is 1/1; MiniMax-H3's VAE 2/1 (its fp16
    /// weights widened to F32); a text encoder whose last layers are left out, the share it runs (FLUX.2 Klein's its
    /// first 27 of 36 layers; Qwen3 4B its first 35: Z-Image reads the 35th's output, Klein 4B the 27th's)
    File { num: u64, den: u64 },
    /// the tensors whose names start with `prefix`, bf16 ones counted twice (widened to F32) but those that start with
    /// `stored` (when not empty: kept as stored): MOSS-Image's text encoder its int8 language layers, its DiT the whole
    /// file, its blocks' linears (int8, or bf16 ones on the shared linear) as they are
    Widened { prefix: &'static str, stored: &'static str },
    /// a FLUX.2 or FLUX.1 VAE's decoder, what it holds when resident (its encoder streams)
    VaeDecoder,
}

/// The model parts the engine knows, by family (a part with several formats once each).
pub fn parts() -> Vec<(&'static str, Part)> {
    let mut v: Vec<(&'static str, Part)> = MODELS.iter().map(|m| (m.family, m.part)).collect();
    v.sort_by_key(|(f, p)| (*f, *p as u8));
    v.dedup();
    v
}

/// The weight rule of `family`'s `part`, or None for a part the engine does not know.
pub fn weight(family: &str, part: Part) -> Option<Weight> {
    MODELS
        .iter()
        .find(|m| m.family == family && m.part == part)
        .map(|m| m.weight)
}

const MODELS: [Model; 41] = {
    use FileDType::{F16, F32, I8, U8};
    [
        Model {
            family: MOSS,
            part: Part::DiffusionModel,
            is: &["shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight"],
            runs: "the DiT",
            has: &[("layers.0.proj.qkv.weight", None)],
            not: &[],
            width: None,
            rotated: None,
            weight: Weight::Widened {
                prefix: "",
                stored: "layers.",
            },
            linears: &["layers."],
        },
        Model {
            family: MINIMAX,
            part: Part::DiffusionModel,
            is: &["video_patch_proj.weight", "condition_proj.weight"],
            runs: "the image model",
            has: &[("blocks.0.attn.qkv_proj.weight", None)],
            not: &["audio_patch_proj.weight"],
            width: None,
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["blocks."],
        },
        Model {
            family: MINIMAX_VIDEO,
            part: Part::DiffusionModel,
            // (the image model's tensors, and the sound's)
            is: &[
                "video_patch_proj.weight",
                "condition_proj.weight",
                "audio_patch_proj.weight",
            ],
            runs: "the video model",
            has: &[("blocks.0.attn.qkv_proj.weight", None)],
            not: &[],
            width: None,
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["blocks."],
        },
        Model {
            family: MOSS,
            part: Part::TextEncoder,
            is: &[
                "model.language_model.layers.0.linear_attn.A_log",
                "model.language_model.layers.0.input_layernorm.weight",
            ],
            runs: "Qwen3.5 9B with int8 convrot weights",
            has: &[
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", Some(I8)),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale",
                    None,
                ),
            ],
            not: &[],
            width: None,
            rotated: Some(("model.language_model.layers.0.linear_attn.in_proj_qkv", true)),
            weight: Weight::Widened {
                stored: "",
                prefix: "model.language_model.layers.",
            },
            linears: &[],
        },
        Model {
            family: QWEN35_LM,
            part: Part::TextEncoder,
            // a Qwen3.5 language model with its head (one that generates text)
            is: &[
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            ],
            runs: "a Qwen3.5 language model in NVFP4 (such as a converted MiniMax-H3-Image-PE)",
            has: &[
                ("lm_head.weight", Some(U8)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", Some(U8)),
            ],
            not: &[],
            width: None,
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: QWEN35_LM,
            part: Part::TextEncoder,
            // a Qwen3.5 language model with its head (one that generates text)
            is: &[
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            ],
            runs: "a Qwen3.5 language model in int8 (such as a converted Qwen3.5-9B)",
            has: &[
                ("lm_head.weight", Some(I8)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", Some(I8)),
            ],
            not: &[],
            width: None,
            rotated: Some(("model.language_model.layers.0.linear_attn.in_proj_qkv", false)),
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: QWEN35_LM,
            part: Part::TextEncoder,
            // a Qwen3.5 language model with its head (one that generates text)
            is: &[
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            ],
            runs: "a Qwen3.5 language model in W4A8 (such as a converted Qwen3.5-9B or MiniMax-H3-Image-PE)",
            has: &[
                ("lm_head.weight", None),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", Some(I8)),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_s_rel",
                    None,
                ),
            ],
            not: &[],
            width: None,
            rotated: Some(("model.language_model.layers.0.linear_attn.in_proj_qkv", true)),
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: QWEN35_LM,
            part: Part::TextEncoder,
            // Qwen3.5 in int8 convrot with its head (Qwen3.5 9B, Qwen-Image 2.1's prompt expanders): MOSS-Image's
            // text encoder's layout, its int8 convrot embedding table and head too
            is: &[
                "lm_head.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            ],
            runs: "a Qwen3.5 language model in int8 convrot",
            has: &[
                ("lm_head.weight", Some(I8)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", Some(I8)),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale",
                    None,
                ),
            ],
            not: &[],
            width: None,
            rotated: Some(("model.language_model.layers.0.linear_attn.in_proj_qkv", true)),
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: MINIMAX,
            part: Part::TextEncoder,
            is: &[
                "visual.deepstack_merger_list.0.norm.weight",
                "model.layers.49.self_attn.q_proj.weight",
            ],
            runs: "Qwen3-VL 32B",
            has: &[("model.layers.0.mlp.down_proj.weight", None)],
            not: &[],
            width: None,
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["model.layers."],
        },
        Model {
            family: FLUX2,
            part: Part::Vae,
            // the FLUX.2 VAE (its batch-norm statistics set it apart from FLUX.1's), in the diffusers layout
            is: &["decoder.conv_in.weight", "bn.running_mean", "post_quant_conv.weight"],
            runs: "the FLUX.2 VAE laid out as flux2-vae_small is (with post_quant_conv at the top)",
            has: &[("decoder.conv_in.weight", Some(F32))],
            not: &[],
            width: None,
            rotated: None,
            weight: Weight::VaeDecoder,
            linears: &[],
        },
        Model {
            family: MINIMAX,
            part: Part::Vae,
            is: &["decoder.transformer_blocks.0.scale1", "decoder.proj_out.weight"],
            runs: "the image VAE in fp16",
            has: &[("decoder.transformer_blocks.0.attn.to_qkv.weight", Some(F16))],
            not: &[],
            // (the video VAE has the same names, 2048 wide)
            width: Some(("decoder.norm_out.weight", 0, 1024)),
            rotated: None,
            weight: Weight::File { num: 2, den: 1 },
            linears: &[],
        },
        Model {
            family: MINIMAX_VIDEO,
            part: Part::Vae,
            is: &["decoder.transformer_blocks.0.scale1", "decoder.proj_out.weight"],
            runs: "the video VAE",
            has: &[("decoder.transformer_blocks.0.attn.to_qkv.weight", None)],
            not: &[],
            width: Some(("decoder.norm_out.weight", 0, 2048)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["decoder.transformer_blocks."],
        },
        Model {
            family: MINIMAX_AUDIO,
            part: Part::Vae,
            is: &["dec_in_proj.weight", "decoder.conv_post.weight"],
            runs: "the audio VAE in fp32",
            has: &[("decoder.conv_pre.weight", Some(F32))],
            not: &[],
            width: None,
            rotated: None,
            // (kept in host memory, a layer at a time on the GPU)
            weight: Weight::File { num: 0, den: 1 },
            linears: &[],
        },
        Model {
            family: FLUX2,
            part: Part::Vae,
            // the same VAE in the original (LDM/BFL) layout, as full_encoder_small_decoder is
            is: &[
                "decoder.conv_in.weight",
                "bn.running_mean",
                "decoder.post_quant_conv.weight",
            ],
            runs: "the FLUX.2 VAE with the small decoder (384 wide), as full_encoder_small_decoder has",
            has: &[("decoder.conv_in.weight", Some(F32))],
            not: &[],
            width: Some(("decoder.conv_in.weight", 0, 384)),
            rotated: None,
            weight: Weight::VaeDecoder,
            linears: &[],
        },
        Model {
            family: FLUX2,
            part: Part::Vae,
            // the full flux2-vae: the same encoder and latent statistics, a wider decoder (checked against the
            // recorded f32 decode and encode: examples/flux2_vae_check)
            is: &[
                "decoder.conv_in.weight",
                "bn.running_mean",
                "decoder.post_quant_conv.weight",
            ],
            runs: "the FLUX.2 VAE with the full decoder (512 wide)",
            has: &[("decoder.conv_in.weight", Some(F32))],
            not: &[],
            width: Some(("decoder.conv_in.weight", 0, 512)),
            rotated: None,
            weight: Weight::VaeDecoder,
            linears: &[],
        },
        Model {
            family: KLEIN,
            part: Part::DiffusionModel,
            is: &[
                "double_stream_modulation_img.lin.weight",
                "single_stream_modulation.lin.weight",
            ],
            runs: "the 9B model (4096 wide)",
            has: &[("img_in.weight", Some(FileDType::BF16))],
            not: &["guidance_in.in_layer.weight"],
            width: Some(("img_in.weight", 0, 4096)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["double_blocks.", "single_blocks."],
        },
        Model {
            family: KLEIN,
            part: Part::TextEncoder,
            // Qwen3 (its q/k norms, no vision tower): FLUX.2 Klein 9B's is the 8B
            is: &["model.layers.0.self_attn.q_norm.weight", "model.embed_tokens.weight"],
            runs: "Qwen3 8B (4096 wide), as Klein 9B takes",
            has: &[],
            // a vision tower (Qwen3-VL in either layout: its language half is Qwen3's) or Gemma's layers: another
            // model, which `OTHERS` names; the guard keeps it from running here if that table misses it
            not: &[
                "visual.deepstack_merger_list.0.norm.weight",
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.language_model.layers.0.linear_attn.A_log",
                "model.layers.0.pre_feedforward_layernorm.weight",
            ],
            width: Some(("model.embed_tokens.weight", 1, 4096)),
            rotated: None,
            weight: Weight::File { num: 3, den: 4 },
            linears: &["model.layers."],
        },
        Model {
            family: KLEIN4,
            part: Part::DiffusionModel,
            is: &[
                "double_stream_modulation_img.lin.weight",
                "single_stream_modulation.lin.weight",
            ],
            runs: "the 4B model (3072 wide)",
            has: &[("img_in.weight", Some(FileDType::BF16))],
            not: &["guidance_in.in_layer.weight"],
            width: Some(("img_in.weight", 0, 3072)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["double_blocks.", "single_blocks."],
        },
        Model {
            family: QWEN3_4B,
            part: Part::TextEncoder,
            // Klein 4B's and Z-Image's
            is: &["model.layers.0.self_attn.q_norm.weight", "model.embed_tokens.weight"],
            runs: "Qwen3 4B (2560 wide), as Klein 4B and Z-Image take",
            has: &[],
            // a vision tower (Qwen3-VL in either layout: its language half is Qwen3's) or Gemma's layers: another
            // model, which `OTHERS` names; the guard keeps it from running here if that table misses it
            not: &[
                "visual.deepstack_merger_list.0.norm.weight",
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.language_model.layers.0.linear_attn.A_log",
                "model.layers.0.pre_feedforward_layernorm.weight",
            ],
            width: Some(("model.embed_tokens.weight", 1, 2560)),
            rotated: None,
            weight: Weight::File { num: 35, den: 36 },
            linears: &["model.layers."],
        },
        Model {
            family: ZIMAGE,
            part: Part::DiffusionModel,
            // NextDiT with Z-Image's pad tokens, Turbo or base
            is: &[
                "cap_pad_token",
                "x_pad_token",
                "layers.0.attention.qkv.weight",
                "context_refiner.0.attention.qkv.weight",
            ],
            runs: "the 6B model (3840 wide)",
            has: &[],
            not: &[],
            width: Some(("x_embedder.weight", 0, 3840)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["layers.", "noise_refiner.", "context_refiner."],
        },
        Model {
            family: FLUX1,
            part: Part::Vae,
            // the FLUX.1 VAE (ae.safetensors): 16 latent channels, no batch-norm statistics
            is: &["decoder.conv_in.weight", "encoder.conv_out.weight"],
            runs: "the FLUX.1 VAE (16 latent channels) in F32, as ae.safetensors is",
            has: &[("decoder.conv_in.weight", Some(F32))],
            not: &["bn.running_mean", crate::models::flux2::vae::SEEDVR2_KEY],
            width: Some(("decoder.conv_in.weight", 1, 16)),
            rotated: None,
            weight: Weight::VaeDecoder,
            linears: &[],
        },
        Model {
            family: KREA2,
            part: Part::DiffusionModel,
            // the single-stream model with its text adapter over 12 of the text encoder's layers
            is: &["txtfusion.projector.weight", "blocks.0.mod.lin", "first.weight"],
            runs: "Krea 2 (6144 wide)",
            has: &[],
            not: &[],
            width: Some(("first.weight", 0, 6144)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["blocks.", "txtfusion."],
        },
        Model {
            family: KREA2,
            part: Part::TextEncoder,
            // Qwen3-VL 4B as its authors lay it out (the language model under model.language_model.); Krea 2 reads its
            // first 35 of 36 layers
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 4B (2560 wide), as Krea 2 takes",
            has: &[],
            not: &[],
            width: Some(("model.language_model.embed_tokens.weight", 1, 2560)),
            rotated: None,
            weight: Weight::File { num: 35, den: 36 },
            linears: &["model.language_model.layers."],
        },
        Model {
            family: KREA2,
            part: Part::TextEncoder,
            // the same in the repackaged layout (the language model under model.)
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 4B (2560 wide), as Krea 2 takes",
            has: &[],
            not: &[],
            width: Some(("model.embed_tokens.weight", 1, 2560)),
            rotated: None,
            weight: Weight::File { num: 35, den: 36 },
            linears: &["model.layers."],
        },
        Model {
            family: WAN21,
            part: Part::Vae,
            // the Wan 2.1 VAE (16 latent channels, 3D kernels), as Krea 2's and Qwen-Image's qwen_image_vae is; Qwen-Image
            // 2.1's (64 channels, the Wan 2.2 layout) is another
            is: &["conv2.weight", "decoder.middle.1.to_qkv.weight", "decoder.head.0.gamma"],
            runs: "the Wan 2.1 VAE (16 latent channels)",
            has: &[],
            not: &[],
            width: Some(("conv2.weight", 0, 16)),
            rotated: None,
            // (its decoder held in F32: about its whole bf16 file's size)
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: QI21,
            part: Part::DiffusionModel,
            // the single-stream model with its text projection and one shared modulation
            is: &[
                "txt_in.text_norm.weight",
                "modulation.1.weight",
                "transformer_blocks.0.attn.norm_q.weight",
                "img_in.weight",
            ],
            runs: "Qwen-Image 2.1 (4096 wide)",
            has: &[],
            not: &[],
            width: Some(("img_in.weight", 0, 4096)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["transformer_blocks."],
        },
        Model {
            family: QI21,
            part: Part::TextEncoder,
            // Qwen3-VL 8B in the repackaged layout (the language model under model.); Qwen-Image 2.1 reads all 36
            // layers (the vision tower and the output layer stay in the file)
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 8B (4096 wide), as Qwen-Image 2.1 takes",
            has: &[],
            not: &[],
            width: Some(("model.embed_tokens.weight", 1, 4096)),
            rotated: None,
            weight: Weight::File { num: 3, den: 4 },
            linears: &["model.layers."],
        },
        Model {
            family: QI21,
            part: Part::TextEncoder,
            // the same as its authors lay it out (the language model under model.language_model.)
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 8B (4096 wide), as Qwen-Image 2.1 takes",
            has: &[],
            not: &[],
            width: Some(("model.language_model.embed_tokens.weight", 1, 4096)),
            rotated: None,
            weight: Weight::File { num: 3, den: 4 },
            linears: &["model.language_model.layers."],
        },
        Model {
            family: QI21,
            part: Part::Vae,
            // the Wan 2.2 layout with 64 latent channels and an RGBA head (Qwen-Image 2.1's)
            is: &[
                "conv2.weight",
                "decoder.head.2.weight",
                "decoder.upsamples.0.upsamples.0.residual.0.gamma",
            ],
            runs: "Qwen-Image 2.1's VAE (64 latent channels)",
            has: &[],
            not: &[],
            width: Some(("conv2.weight", 0, 64)),
            rotated: None,
            // (its decoder held in F32: about twice its bf16 file)
            weight: Weight::File { num: 2, den: 1 },
            linears: &[],
        },
        Model {
            family: IDEOGRAM,
            part: Part::DiffusionModel,
            // the single-stream model with its text norm and its reference latents' projection (Ideogram 4 has none);
            // attention's q, k and v joined (`attention.qkv`) or apart (`attention.to_q`, ...)
            is: &[
                "llm_cond_norm.weight",
                "ref_latent_proj.weight",
                "layers.0.attention_norm2.weight",
            ],
            runs: "Ideogram 4.6 (4608 wide)",
            has: &[],
            not: &[],
            width: Some(("input_proj.weight", 0, 4608)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["layers.", "llm_cond_proj."],
        },
        Model {
            family: IDEOGRAM,
            part: Part::TextEncoder,
            // Qwen3-VL 8B, as Qwen-Image 2.1's entry: Ideogram 4.6 reads all 36 layers too
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 8B (4096 wide), as Ideogram 4.6 takes",
            has: &[],
            not: &[],
            width: Some(("model.embed_tokens.weight", 1, 4096)),
            rotated: None,
            weight: Weight::File { num: 3, den: 4 },
            linears: &["model.layers."],
        },
        Model {
            family: IDEOGRAM,
            part: Part::TextEncoder,
            is: &[
                "model.visual.deepstack_merger_list.0.norm.weight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
            ],
            runs: "Qwen3-VL 8B (4096 wide), as Ideogram 4.6 takes",
            has: &[],
            not: &[],
            width: Some(("model.language_model.embed_tokens.weight", 1, 4096)),
            rotated: None,
            weight: Weight::File { num: 3, den: 4 },
            linears: &["model.language_model.layers."],
        },
        Model {
            family: SEEDVR2,
            part: Part::DiffusionModel,
            // the windowed model with its fixed text embeddings (3B)
            is: &["positive_conditioning", "negative_conditioning", "vid_in.proj.weight"],
            runs: "SeedVR2 3B (2560 wide)",
            has: &[],
            not: &[],
            width: Some(("vid_in.proj.weight", 0, 2560)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["blocks."],
        },
        Model {
            family: SEEDVR2,
            part: Part::DiffusionModel,
            // the windowed model with its fixed text embeddings (7B)
            is: &["positive_conditioning", "negative_conditioning", "vid_in.proj.weight"],
            runs: "SeedVR2 7B (3072 wide)",
            has: &[],
            not: &[],
            width: Some(("vid_in.proj.weight", 0, 3072)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["blocks."],
        },
        Model {
            family: SEEDVR2,
            part: Part::Vae,
            // the causal 3D VAE (16 latent channels) with its learned upsamplers, run on one frame
            is: &["decoder.conv_in.weight", crate::models::flux2::vae::SEEDVR2_KEY],
            runs: "SeedVR2's VAE (16 latent channels)",
            has: &[],
            not: &[],
            width: Some(("decoder.conv_in.weight", 1, 16)),
            rotated: None,
            weight: Weight::VaeDecoder,
            linears: &[],
        },
        Model {
            family: LTX,
            part: Part::DiffusionModel,
            // (LTX-2.3's tensors, and the first frame's embedding)
            is: &[
                "model.diffusion_model.audio_patchify_proj.weight",
                "model.diffusion_model.keyframes_abs_pos_embedding",
            ],
            runs: "LTX-2.5 (4096 wide)",
            has: &[(
                "model.diffusion_model.transformer_blocks.0.prompt_scale_shift_table",
                None,
            )],
            not: &[],
            width: Some(("model.diffusion_model.patchify_proj.weight", 0, 4096)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["model.diffusion_model.transformer_blocks."],
        },
        Model {
            family: LTX,
            part: Part::TextEncoder,
            // Gemma 4 12B with the projections of its features
            is: &[
                "model.layers.0.pre_feedforward_layernorm.weight",
                "model.layers.0.layer_scalar",
                "text_embedding_projection.video_aggregate_embed.weight",
            ],
            runs: "Gemma 4 12B with LTX-2.5's projections and its tokenizer",
            has: &[("tokenizer_json", None)],
            not: &[],
            width: Some(("model.norm.weight", 0, 3840)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &["model.layers."],
        },
        Model {
            family: LTX,
            part: Part::Vae,
            is: &["decoder.det_stages.0.0.attn.qkv.weight", "decoder.conv_in_x_t.weight"],
            runs: "the video VAE",
            has: &[("encoder.conv_in.conv.weight", None)],
            not: &[],
            width: Some(("decoder.conv_in.weight", 1, 128)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: LTX_AUDIO,
            part: Part::Vae,
            is: &["audio_vae.decoder.conv_in.conv.weight", "vocoder.vocoder.ups.0.weight"],
            runs: "the audio VAE",
            has: &[],
            not: &[],
            width: None,
            rotated: None,
            // (kept in host memory, a layer at a time on the GPU)
            weight: Weight::File { num: 0, den: 1 },
            linears: &[],
        },
        Model {
            family: MINIMAX_VIDEO,
            part: Part::LatentUpscaler,
            is: &[
                "conv_in.weight",
                "in_blocks.0.emb_layers.1.weight",
                "in_blocks.1.dwconv.weight",
            ],
            runs: "the video upscaler to any size",
            has: &[],
            not: &[],
            width: Some(("conv_in.weight", 1, 24)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
        Model {
            family: LTX,
            part: Part::LatentUpscaler,
            is: &[
                "initial_conv.weight",
                "upsampler.0.weight",
                "post_upsample_res_blocks.0.conv1.weight",
            ],
            runs: "the spatial upscaler to twice the size",
            has: &[],
            not: &[],
            width: Some(("initial_conv.weight", 1, 128)),
            rotated: None,
            weight: Weight::File { num: 1, den: 1 },
            linears: &[],
        },
    ]
};

/// A model the engine knows by its header but does not run: the key sets that say a file is it (one set fully present),
/// the width that tells its size (the first of `width`'s tensors present, its first axis), and what it is, said as a
/// sentence ("Gemma 4 E4B is not used by any model Pixelago runs").
/// Checked before the models it runs, which share layer names with some of these (Qwen3-VL's language half is Qwen3's
/// layout; Gemma 4 E4B is as wide as Qwen3 4B).
struct Other {
    part: Part,
    is: &'static [&'static [&'static str]],
    width: Option<(&'static [&'static str], usize)>,
    what: &'static str,
}

const QWEN_NORM: &[&str] = &["model.norm.weight", "model.language_model.norm.weight"];
const GEMMA4: &[&str] = &[
    "model.layers.0.pre_feedforward_layernorm.weight",
    "model.embed_tokens_per_layer.weight",
];

/// The first that fits a file is what it is: a size before its family's catch-all.
const OTHERS: [Other; 9] = [
    // any other size, in the layout the repackaged Qwen3-VL files have (MiniMax-H3's 32B has its tower outside
    // `model.`, and runs: it is not caught here)
    Other {
        part: Part::TextEncoder,
        is: &[&["model.visual.deepstack_merger_list.0.norm.weight"]],
        width: None,
        what: "this Qwen3-VL model is not used by any model Pixelago runs",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["visual.merger.mlp.0.weight", "model.norm.weight"]],
        width: Some((QWEN_NORM, 3584)),
        what: "Qwen2.5-VL 7B is the text encoder of Qwen-Image and HunyuanImage 2.1 (and others), which Pixelago does \
               not run yet",
    },
    Other {
        part: Part::TextEncoder,
        is: &[GEMMA4],
        width: Some((&["model.norm.weight"], 2560)),
        what: "Gemma 4 E4B is not used by any model Pixelago runs",
    },
    Other {
        part: Part::TextEncoder,
        is: &[GEMMA4],
        width: None,
        what: "this Gemma 4 model is not used by any model Pixelago runs",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["model.layers.0.pre_feedforward_layernorm.weight"]],
        width: Some((&["model.norm.weight"], 3840)),
        what: "Gemma 3 12B is the text encoder of the LTX-2 video models, which Pixelago does not run",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["model.layers.0.pre_feedforward_layernorm.weight"]],
        width: None,
        what: "this Gemma model is not used by any model Pixelago runs",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["text_embedding_projection.video_aggregate_embed.weight"]],
        width: None,
        what: "LTX-2's text projection is part of the LTX-2 video models' text encoder, which Pixelago does not run",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["model.audio_decoder.norm.weight"]],
        width: None,
        what: "MiniMax Music 3's text encoder is part of an audio model Pixelago does not run",
    },
    Other {
        part: Part::TextEncoder,
        is: &[&["model.layers.0.self_attn.q_norm.weight", "model.norm.weight"]],
        width: Some((QWEN_NORM, 1024)),
        what: "Qwen3 0.6B is not used by any model Pixelago runs",
    },
];

/// The model a file is among those the engine knows but does not run, if any.
fn other(ck: &Checkpoint) -> Option<&'static Other> {
    OTHERS.iter().find(|o| {
        o.is.iter().any(|set| set.iter().all(|k| ck.tensors.contains_key(*k)))
            && o.width.is_none_or(|(names, size)| {
                names
                    .iter()
                    .find_map(|n| ck.tensors.get(*n))
                    .is_some_and(|t| t.shape.first() == Some(&size))
            })
    })
}

fn is(ck: &Checkpoint, m: &Model) -> bool {
    m.is.iter().all(|k| ck.tensors.contains_key(*k))
}

/// The first quantized weight, by name, under a shared-linear model's prefixes (`Model::linears`) that the shared linear
/// does not read, said as "<linear> is <what>".
fn bad_linear(ck: &Checkpoint, m: &Model) -> Option<String> {
    use crate::safetensors::FileDType::{F8E4M3, I8, U8};
    let bad = ck.tensors.iter().filter_map(|(name, t)| {
        let pre = name.strip_suffix(".weight")?;
        let under = m.linears.iter().any(|p| name.starts_with(p));
        if !under || t.shape.len() != 2 || !matches!(t.dtype, I8 | U8 | F8E4M3) {
            return None;
        }
        crate::models::linear::format_of(ck, pre).err().map(|what| (pre, what))
    });
    bad.min().map(|(pre, what)| format!("{pre} is {what}"))
}

fn runs(ck: &Checkpoint, m: &Model) -> bool {
    fits(ck, m) && bad_linear(ck, m).is_none()
}

/// Everything `runs` checks but the linears' formats.
fn fits(ck: &Checkpoint, m: &Model) -> bool {
    m.has.iter().all(|(name, dtype)| {
        ck.tensors
            .get(*name)
            .is_some_and(|t| dtype.as_ref().is_none_or(|d| &t.dtype == d))
    }) && !m.not.iter().any(|n| ck.tensors.contains_key(*n))
        && m.width
            .is_none_or(|(name, axis, size)| ck.tensors.get(name).is_some_and(|t| t.shape.get(axis) == Some(&size)))
        && m.rotated.is_none_or(|(name, want)| rotated(ck, name) == want)
}

/// Whether a linear's format tag (`<name>.comfy_quant`) says it is rotated (no tag: not).
fn rotated(ck: &Checkpoint, linear: &str) -> bool {
    ck.read_bytes(&format!("{linear}.comfy_quant"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["convrot"].as_bool() == Some(true))
}

fn is_lora(ck: &Checkpoint) -> bool {
    ck.tensors
        .keys()
        .any(|n| n.contains("lora_A") || n.contains("lora_down") || n.contains("lora_B") || n.contains("lora_up"))
}

/// The family of a file of `part`, or why it is not one this engine runs (said of the file, to show under its input).
pub fn recognise(part: Part, ck: &Checkpoint) -> Result<&'static str, String> {
    // a model it is not (one sharing layer names with those it runs, or another family's), said as what it is; unless
    // it is one the engine runs whose own signature names the tensors that table keys on (Krea 2's Qwen3-VL 4B, vision
    // tower and all), which is the more particular match
    let particular = MODELS.iter().find(|m| {
        is(ck, m)
            && runs(ck, m)
            && OTHERS
                .iter()
                .any(|o| o.is.iter().any(|set| set.iter().any(|k| m.is.contains(k))))
    });
    // (one it runs as another part, chosen on this loader: said as what it is)
    if let Some(m) = particular
        && m.part != part
        && !MODELS.iter().any(|n| n.part == part && is(ck, n) && runs(ck, n))
    {
        return Err(format!("not a {}: a {} {}", part.what(), m.family, m.part.what()));
    }
    if particular.is_none()
        && let Some(o) = other(ck)
    {
        return Err(if o.part == part {
            o.what.to_string()
        } else {
            format!("not a {}: {}", part.what(), o.what)
        });
    }
    // the models this file has the tensors of: the one it fits (FLUX.2 Klein's two sizes share their names and differ
    // in width), or, when it fits none, what each would take
    let candidates: Vec<&Model> = MODELS.iter().filter(|m| m.part == part && is(ck, m)).collect();
    if let Some(m) = candidates.iter().find(|m| runs(ck, m)) {
        // (a file two families run: both, its usual one first)
        let both = |a: &str, b: &str| m.family == a && candidates.iter().any(|n| n.family == b && runs(ck, n));
        if both(MOSS, QWEN35_LM) {
            return Ok(MOSS_OR_QWEN35);
        }
        if both(QI21, IDEOGRAM) {
            return Ok(QI21_OR_IDEOGRAM);
        }
        return Ok(m.family);
    }
    // those it is not another model of (a vision tower in a file with Qwen3's layer names is Qwen3-VL's: not one of
    // the Qwen3 text encoders, in another format), when any is left
    let own: Vec<&Model> = candidates
        .iter()
        .filter(|m| !m.not.iter().any(|n| ck.tensors.contains_key(*n)))
        .copied()
        .collect();
    let candidates = if own.is_empty() { candidates } else { own };
    // a model it fits but for a linear the shared linear does not read: that linear named
    if let Some((m, why)) = candidates
        .iter()
        .filter(|m| fits(ck, m))
        .find_map(|m| bad_linear(ck, m).map(|w| (m, w)))
    {
        return Err(format!(
            "a {} {}, but {why}: Pixelago reads its linears in {}",
            m.family,
            part.what(),
            crate::models::linear::READS
        ));
    }
    if !candidates.is_empty() {
        let mut families: Vec<&str> = candidates.iter().map(|m| m.family).collect();
        families.dedup();
        let takes: Vec<String> = candidates
            .iter()
            .map(|m| {
                if m.linears.is_empty() {
                    m.runs.to_string()
                } else {
                    format!("{}, its linears in {}", m.runs, crate::models::linear::READS)
                }
            })
            .collect();
        return Err(format!(
            "a {} {}, but not in a format Pixelago runs here: it takes {}",
            families.join(" or "),
            part.what(),
            takes.join("; or ")
        ));
    }
    let known = || MODELS.iter().filter(|m| is(ck, m));
    if let Some(m) = known().find(|m| runs(ck, m)).or_else(|| known().next()) {
        return Err(format!(
            "not a {}: this file is a {} {} (choose it on {})",
            part.what(),
            m.family,
            m.part.what(),
            m.part.loader()
        ));
    }
    if is_lora(ck) {
        return Err(format!(
            "not a {}: this file is a LoRA (use it on a LoRA node)",
            part.what()
        ));
    }
    Err(format!(
        "not a {} Pixelago knows ({})",
        part.what(),
        families_of(part).join(", ")
    ))
}

/// The families that have a `part`, in the table's order.
fn families_of(part: Part) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    for m in MODELS.iter().filter(|m| m.part == part) {
        if !v.contains(&m.family) {
            v.push(m.family);
        }
    }
    v
}

/// Answers by file and the part it was asked as, kept while the file's size and modification time stay the same.
type Known = HashMap<(PathBuf, Part), (u64, Option<std::time::SystemTime>, Result<String, String>)>;
static KNOWN: Mutex<Option<Known>> = Mutex::new(None);

/// The family of the file `name` (inside `models`), a model of `part`, or why it has none: what `recognise` says,
/// from the header alone, remembered until the file changes. A file that is not there says so as the missing-models
/// window looks for it ("<name> is not in the models folder").
pub fn family_of(models: &Folder, part: Part, name: &str) -> Result<String, String> {
    let Ok(path) = models.file(name) else {
        return Err(format!(
            "not a file name inside its folder ({})",
            pixelago_protocol::NAME_RULE
        ));
    };
    let Ok(meta) = std::fs::metadata(&path).and_then(|m| {
        if m.is_file() {
            Ok(m)
        } else {
            Err(std::io::ErrorKind::NotFound.into())
        }
    }) else {
        return Err(format!("{name} is not in the models folder"));
    };
    let stamp = (meta.len(), meta.modified().ok());
    let key = (path, part);
    if let Some((l, t, r)) = KNOWN.lock().unwrap().get_or_insert_with(HashMap::new).get(&key)
        && (*l, *t) == stamp
    {
        return r.clone();
    }
    let r = match Checkpoint::open(&key.0) {
        Ok(ck) => recognise(part, &ck).map(str::to_string),
        Err(e) => Err(format!("cannot be read as a .safetensors file ({e})")),
    };
    KNOWN
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(key, (stamp.0, stamp.1, r.clone()));
    r
}

/// Why the file at `path` cannot be a LoRA node's file, if it cannot.
pub fn lora_problem(path: &Path) -> Option<String> {
    let ck = match Checkpoint::open(path) {
        Ok(ck) => ck,
        Err(e) => return Some(format!("cannot be read as a .safetensors file ({e})")),
    };
    (!is_lora(&ck)).then(|| "is not a LoRA (it has no lora_A or lora_down tensors)".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::FileDType::F16;

    /// A .safetensors file holding `tensors` (name, dtype), each eight bytes long (a few values of its dtype).
    fn file(name: &str, tensors: &[(&str, &str)]) -> std::path::PathBuf {
        let mut h = serde_json::Map::new();
        for (k, (n, d)) in tensors.iter().enumerate() {
            h.insert(
                n.to_string(),
                serde_json::json!({"dtype": d, "shape": [8 / width(d)], "data_offsets": [8 * k, 8 * k + 8]}),
            );
        }
        let mut head = serde_json::to_vec(&h).unwrap();
        while !head.len().is_multiple_of(8) {
            head.push(b' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend(head);
        bytes.extend(vec![0u8; 8 * tensors.len()]);
        let p = std::env::temp_dir().join(format!("pixelago-formats-{}-{name}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    /// Bytes a value of a dtype takes, by the name a header gives it.
    fn width(dtype: &str) -> usize {
        match dtype {
            "I64" => 8,
            "F32" | "I32" => 4,
            "F16" | "BF16" => 2,
            _ => 1,
        }
    }

    fn says(part: Part, p: &Path) -> Result<&'static str, String> {
        recognise(part, &Checkpoint::open(p).unwrap())
    }

    /// The formats of one part (FLUX.2's two VAE layouts, Qwen3.5's three) put the same on the GPU: `weight` reads the
    /// first.
    #[test]
    fn a_parts_formats_weigh_alike() {
        for (f, p) in parts() {
            let w: Vec<Weight> = MODELS
                .iter()
                .filter(|m| m.family == f && m.part == p)
                .map(|m| m.weight)
                .collect();
            assert!(w.iter().all(|x| *x == w[0]), "{f} {p:?}: {w:?}");
        }
    }

    /// Qwen3.5 in int8 convrot (its head too) is MOSS-Image's text encoder and a language model; without its
    /// head, only the encoder.
    #[test]
    fn int8_convrot_qwen35_is_both_an_encoder_and_a_language_model() {
        let write = |name: &str, head: bool| {
            let tag = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.to_vec();
            let qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv";
            let mut ts: Vec<(String, &str, Vec<u8>)> = vec![
                (
                    "model.language_model.layers.0.linear_attn.A_log".into(),
                    "F32",
                    vec![0; 8],
                ),
                (
                    "model.language_model.layers.0.input_layernorm.weight".into(),
                    "BF16",
                    vec![0; 8],
                ),
                (format!("{qkv}.weight"), "I8", vec![0; 8]),
                (format!("{qkv}.weight_scale"), "F32", vec![0; 8]),
                (format!("{qkv}.comfy_quant"), "U8", tag),
            ];
            if head {
                ts.push(("lm_head.weight".into(), "I8", vec![0; 8]));
            }
            let mut h = serde_json::Map::new();
            let mut data: Vec<u8> = Vec::new();
            for (n, d, b) in &ts {
                h.insert(
                    n.clone(),
                    serde_json::json!({"dtype": d, "shape": [b.len() / width(d)], "data_offsets": [data.len(), data.len() + b.len()]}),
                );
                data.extend(b);
            }
            let mut hd = serde_json::to_vec(&h).unwrap();
            while !hd.len().is_multiple_of(8) {
                hd.push(b' ');
            }
            let mut bytes = (hd.len() as u64).to_le_bytes().to_vec();
            bytes.extend(hd);
            bytes.extend(data);
            let p = std::env::temp_dir().join(format!("pixelago-formats-{}-{name}", std::process::id()));
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let (with, without) = (write("q35-head", true), write("q35-te", false));
        assert_eq!(says(Part::TextEncoder, &with), Ok(MOSS_OR_QWEN35));
        assert_eq!(says(Part::TextEncoder, &without), Ok(MOSS));
        let _ = (std::fs::remove_file(with), std::fs::remove_file(without));
    }

    #[test]
    fn files_are_judged_by_their_headers() {
        let moss_dit = [
            ("shared_block_modulation.weight", "BF16"),
            ("layers.0.proj.ffn_up_gate.weight", "I8"),
        ];
        let int8 = file(
            "dit",
            &[
                moss_dit[0],
                moss_dit[1],
                ("layers.0.proj.qkv.weight", "I8"),
                ("layers.0.proj.qkv.weight_scale", "F32"),
            ],
        );
        assert_eq!(says(Part::DiffusionModel, &int8), Ok(MOSS));
        let bf16 = file(
            "dit16",
            &[
                moss_dit[0],
                ("layers.0.proj.ffn_up_gate.weight", "BF16"),
                ("layers.0.proj.qkv.weight", "BF16"),
            ],
        );
        // (in bf16: the shared linear's)
        assert_eq!(says(Part::DiffusionModel, &bf16), Ok(MOSS));
        // a diffusion model chosen as a text encoder says what it is and where it goes
        assert!(
            says(Part::TextEncoder, &int8)
                .is_err_and(|m| m.contains("MOSS-Image diffusion model") && m.contains("Load diffusion model"))
        );
        let flux1 = file("ae", &[("decoder.conv_in.weight", "F32")]);
        assert!(says(Part::Vae, &flux1).is_err_and(|m| m.contains("knows")));
        // (every family with such a part is named, and none without)
        assert!(says(Part::Vae, &flux1).is_err_and(|m| m.contains("LTX-2.5 Audio") && !m.contains("Ideogram")));
        let full = file("full", &[("decoder.conv_in.weight", "F32"), ("bn.running_mean", "F32")]);
        assert!(
            says(Part::Vae, &full).is_err_and(|m| m.contains("knows")),
            "no post_quant_conv anywhere: not the FLUX.2 VAE"
        );
        let small = file(
            "small",
            &[
                ("decoder.conv_in.weight", "F32"),
                ("bn.running_mean", "F32"),
                ("post_quant_conv.weight", "F32"),
            ],
        );
        assert_eq!(says(Part::Vae, &small), Ok(FLUX2));
        let video = file(
            "video",
            &[
                ("video_patch_proj.weight", "BF16"),
                ("condition_proj.weight", "BF16"),
                ("blocks.0.attn.qkv_proj.weight", "I8"),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32"),
                ("audio_patch_proj.weight", "BF16"),
            ],
        );
        assert_eq!(says(Part::DiffusionModel, &video), Ok(MINIMAX_VIDEO));
        let lora = file("lora", &[("layers.0.proj.qkv.lora_A", "BF16")]);
        assert!(says(Part::DiffusionModel, &lora).is_err_and(|m| m.contains("LoRA")));
        assert_eq!(lora_problem(&lora), None);
        assert!(lora_problem(&int8).is_some());
        let junk = std::env::temp_dir().join(format!("pixelago-formats-{}-junk", std::process::id()));
        std::fs::write(&junk, b"not a model").unwrap();
        let dir = junk.parent().unwrap();
        let name = junk.file_name().unwrap().to_str().unwrap();
        assert!(family_of(&Folder::new(dir), Part::Vae, name).is_err_and(|m| m.contains("cannot be read")));
        assert_eq!(
            family_of(&Folder::new(dir), Part::Vae, "no-such-file.safetensors"),
            Err("no-such-file.safetensors is not in the models folder".into())
        );
        for p in [int8, bf16, flux1, full, small, video, lora, junk] {
            let _ = std::fs::remove_file(p);
        }
    }

    /// A header alone (no file): tensors by name, dtype and shape, as the real files' headers have them.
    fn header(tensors: &[(&str, FileDType, &[usize])]) -> Checkpoint {
        Checkpoint {
            path: PathBuf::new(),
            tensors: tensors
                .iter()
                .map(|(n, d, sh)| {
                    let info = crate::safetensors::TensorInfo {
                        dtype: d.clone(),
                        shape: sh.to_vec(),
                        offset: 0,
                        bytes: 0,
                    };
                    (n.to_string(), info)
                })
                .collect(),
            metadata: Default::default(),
        }
    }

    /// MiniMax-H3's image and video VAEs name their tensors alike and differ in width.
    #[test]
    fn minimax_h3s_two_vaes_are_told_apart() {
        let vae = |wide: &'static [usize]| {
            header(&[
                ("decoder.transformer_blocks.0.scale1", F16, wide),
                ("decoder.transformer_blocks.0.attn.to_qkv.weight", F16, &[1, 1]),
                ("decoder.proj_out.weight", F16, &[1, 1]),
                ("decoder.norm_out.weight", F16, wide),
            ])
        };
        assert_eq!(recognise(Part::Vae, &vae(&[1024])), Ok(MINIMAX));
        assert_eq!(recognise(Part::Vae, &vae(&[2048])), Ok(MINIMAX_VIDEO));
        assert!(
            recognise(Part::DiffusionModel, &vae(&[2048]))
                .is_err_and(|m| m.contains("not a diffusion model") && m.contains("MiniMax-H3 Video VAE"))
        );
        let sound = header(&[
            ("dec_in_proj.weight", FileDType::F32, &[2048, 32, 1]),
            ("decoder.conv_pre.weight", FileDType::F32, &[1024, 2048, 7]),
            ("decoder.conv_post.weight", FileDType::F32, &[1, 8, 7]),
        ]);
        assert_eq!(recognise(Part::Vae, &sound), Ok(MINIMAX_AUDIO));
    }

    /// LTX-2.5's files are told from LTX-2.3's, whose tensors they share, and its video VAE from its audio VAE.
    #[test]
    fn ltx_25_is_told_from_the_ltx_before_it() {
        let dit = [
            (
                "model.diffusion_model.audio_patchify_proj.weight",
                F16,
                &[2048, 128][..],
            ),
            ("model.diffusion_model.patchify_proj.weight", F16, &[4096, 128]),
            (
                "model.diffusion_model.transformer_blocks.0.prompt_scale_shift_table",
                F16,
                &[2, 4096],
            ),
            ("model.diffusion_model.keyframes_abs_pos_embedding", F16, &[1, 4096]),
        ];
        assert_eq!(recognise(Part::DiffusionModel, &header(&dit)), Ok(LTX));
        assert!(recognise(Part::DiffusionModel, &header(&dit[..3])).is_err());
        let video = header(&[
            ("decoder.det_stages.0.0.attn.qkv.weight", F16, &[1, 1]),
            ("decoder.conv_in_x_t.weight", F16, &[1, 1]),
            ("decoder.conv_in.weight", F16, &[1, 128]),
            ("encoder.conv_in.conv.weight", F16, &[1, 1]),
        ]);
        assert_eq!(recognise(Part::Vae, &video), Ok(LTX));
        let sound = header(&[
            ("audio_vae.decoder.conv_in.conv.weight", F16, &[1, 1]),
            ("vocoder.vocoder.ups.0.weight", F16, &[1, 1]),
        ]);
        assert_eq!(recognise(Part::Vae, &sound), Ok(LTX_AUDIO));
        assert!(recognise(Part::LatentUpscaler, &video).is_err());
        let h3 = header(&[
            ("conv_in.weight", F16, &[512, 24]),
            ("in_blocks.0.emb_layers.1.weight", F16, &[1024, 64]),
            ("in_blocks.1.dwconv.weight", F16, &[512, 1]),
        ]);
        assert_eq!(recognise(Part::LatentUpscaler, &h3), Ok(MINIMAX_VIDEO));
    }

    /// Qwen3's text layers in the repackaged files' layout, `w` wide, with the norm the sizes are told by.
    fn qwen3(w: usize) -> Vec<(&'static str, FileDType, &'static [usize])> {
        let w: &'static [usize] = Vec::leak(vec![w]);
        let e: &'static [usize] = Vec::leak(vec![151936, w[0]]);
        vec![
            ("model.layers.0.self_attn.q_norm.weight", FileDType::BF16, &[128]),
            ("model.embed_tokens.weight", FileDType::BF16, e),
            ("model.norm.weight", FileDType::BF16, w),
        ]
    }

    /// Models with the layer names of those the engine runs, or of no family it runs, are named for what they are and
    /// never taken for a text encoder it runs: Qwen3-VL's language half is Qwen3's layout and as wide as Qwen3 4B or
    /// 8B; Gemma 4 E4B is 2560 wide; the plain Qwen3 sizes and MiniMax-H3's Qwen3-VL 32B still run.
    #[test]
    fn text_encoders_of_other_models_are_named_not_taken() {
        use FileDType::*;
        let te = |t: &[(&str, FileDType, &[usize])]| recognise(Part::TextEncoder, &header(t));
        let deep = (
            "model.visual.deepstack_merger_list.0.norm.weight",
            BF16,
            &[4096usize] as &[usize],
        );
        let with = |w: usize, extra: &[(&'static str, FileDType, &'static [usize])]| {
            let mut v = qwen3(w);
            v.extend(extra.iter().cloned());
            v
        };

        assert_eq!(te(&qwen3(4096)), Ok(KLEIN));
        assert_eq!(te(&qwen3(2560)), Ok(QWEN3_4B));
        // Qwen3-VL 4B is Krea 2's text encoder, in either layout; Qwen3-VL 8B Qwen-Image 2.1's and Ideogram 4.6's
        assert_eq!(te(&with(2560, std::slice::from_ref(&deep))), Ok(KREA2));
        assert_eq!(te(&with(4096, std::slice::from_ref(&deep))), Ok(QI21_OR_IDEOGRAM));
        // the other layout (its language half under model.language_model)
        let hf = [
            ("model.language_model.norm.weight", BF16, &[2560usize] as &[usize]),
            ("model.language_model.embed_tokens.weight", BF16, &[151936, 2560]),
            ("model.language_model.layers.0.self_attn.q_norm.weight", BF16, &[128]),
            deep.clone(),
        ];
        assert_eq!(te(&hf), Ok(KREA2));
        // a Qwen3-VL of a size the table does not name is still not a Qwen3 text encoder
        assert!(
            te(&with(3072, std::slice::from_ref(&deep)))
                .is_err_and(|m| m == "this Qwen3-VL model is not used by any model Pixelago runs")
        );

        let gemma4 = with(
            2560,
            &[
                ("model.layers.0.pre_feedforward_layernorm.weight", BF16, &[2560]),
                ("model.embed_tokens_per_layer.weight", F8E4M3, &[262144, 10752]),
            ],
        );
        assert_eq!(
            te(&gemma4),
            Err("Gemma 4 E4B is not used by any model Pixelago runs".into())
        );
        let gemma3 = with(
            3840,
            &[("model.layers.0.pre_feedforward_layernorm.weight", BF16, &[3840])],
        );
        assert!(te(&gemma3).is_err_and(|m| m.contains("Gemma 3 12B") && m.contains("LTX-2")));
        assert!(te(&with(1024, &[])).is_err_and(|m| m.contains("Qwen3 0.6B")));
        let qwen25 = with(3584, &[("visual.merger.mlp.0.weight", F8E4M3, &[5120, 5120])]);
        assert!(te(&qwen25).is_err_and(|m| m.contains("Qwen2.5-VL 7B")));
        let ltx = [(
            "text_embedding_projection.video_aggregate_embed.weight",
            BF16,
            &[4096usize, 188160] as &[usize],
        )];
        assert!(te(&ltx).is_err_and(|m| m.contains("LTX-2's text projection")));
        let music = [("model.audio_decoder.norm.weight", BF16, &[4096usize] as &[usize])];
        assert!(te(&music).is_err_and(|m| m.contains("Music 3")));
        // and chosen on another loader, said as not that part
        assert_eq!(
            recognise(Part::DiffusionModel, &header(&with(4096, std::slice::from_ref(&deep)))),
            Err("not a diffusion model: a Qwen-Image 2.1 text encoder".into())
        );
        assert_eq!(
            recognise(Part::Vae, &header(&with(2560, std::slice::from_ref(&deep)))),
            Err("not a VAE: a Krea 2 text encoder".into())
        );
        // one the engine does not run keeps its sentence
        assert!(
            recognise(Part::DiffusionModel, &header(&with(3072, std::slice::from_ref(&deep)))).is_err_and(
                |m| m == "not a diffusion model: this Qwen3-VL model is not used by any model Pixelago runs"
            )
        );

        // MiniMax-H3's Qwen3-VL 32B: int8 runs fused, NVFP4 (and the other formats) shared
        let mm = |dt: FileDType| {
            vec![
                (
                    "visual.deepstack_merger_list.0.norm.weight",
                    BF16,
                    &[4608usize] as &[usize],
                ),
                ("model.layers.49.self_attn.q_proj.weight", dt.clone(), &[8192, 5120]),
                ("model.layers.0.self_attn.q_norm.weight", BF16, &[128]),
                ("model.embed_tokens.weight", BF16, &[151936, 5120]),
                ("model.layers.0.mlp.down_proj.weight", dt, &[5120, 25600]),
                ("model.layers.0.mlp.down_proj.weight_scale", F32, &[5120, 1]),
            ]
        };
        assert_eq!(te(&mm(U8)), Ok(MINIMAX), "NVFP4: the shared linear's");
        // int8 with no format tag: whether it is rotated is not known, so it is not read (the released and converted
        // int8 files all carry their tags; the tagged case is the synthetic models' tests')
        let i8 = te(&mm(I8));
        assert!(
            i8.as_ref().is_err_and(|m| m
                .starts_with("a MiniMax-H3 text encoder, but model.layers.0.mlp.down_proj is I8")
                && m.contains("Pixelago reads its linears in bf16, fp8, int8 convrot or NVFP4")),
            "{i8:?}"
        );
        // a header whose note of what is quantized is broken says so; one that says nothing does not matter
        let mut fp4 = header(&mm(U8));
        let mut noted = |note: &str| {
            fp4.metadata.insert("_quantization_metadata".into(), note.into());
            recognise(Part::TextEncoder, &fp4)
        };
        assert_eq!(noted(r#"{"layers": null}"#), Ok(MINIMAX));
        assert!(noted("{").is_err_and(|m| m.contains("_quantization_metadata is not the JSON it should be")));
    }

    /// The real files the engine was checked with are recognised as the family and part they are listed for (where
    /// they are on this machine: PIXELAGO_MODELS, with one of them at least).
    #[test]
    #[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
    fn listed_files_are_recognised_where_present() {
        let dir = crate::testing::models();
        let dir = dir.as_path();
        let mut checked = 0;
        // files not on the download list, or by the names of their formats and sizes
        for (part, file, family) in [
            (
                Part::DiffusionModel,
                "diffusion_models/flux-2-klein-9b-fp8.safetensors",
                KLEIN,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/flux-2-klein-base-9b-fp8.safetensors",
                KLEIN,
            ),
            (Part::TextEncoder, "text_encoders/qwen_3_8b_fp8mixed.safetensors", KLEIN),
            (
                Part::DiffusionModel,
                "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
                LTX,
            ),
            (
                Part::TextEncoder,
                "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
                LTX,
            ),
            (Part::Vae, "vae/ltx-2.5-video-vae-bf16.safetensors", LTX),
            (Part::Vae, "vae/ltx-2.5-audio-vae-bf16.safetensors", LTX_AUDIO),
            (
                Part::LatentUpscaler,
                "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
                LTX,
            ),
            // MiniMax-H3's in NVFP4 (AWQ), on the shared linear
            (
                Part::TextEncoder,
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                MINIMAX,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/flux-2-klein-4b-fp8.safetensors",
                KLEIN4,
            ),
            (Part::TextEncoder, "text_encoders/qwen_3_4b.safetensors", QWEN3_4B),
            (Part::Vae, "vae/full_encoder_small_decoder.safetensors", FLUX2),
            (
                Part::DiffusionModel,
                "diffusion_models/z_image_turbo_bf16.safetensors",
                ZIMAGE,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/z_image_turbo_int8_convrot.safetensors",
                ZIMAGE,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/z_image_turbo_nvfp4.safetensors",
                ZIMAGE,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/z_image_bf16.safetensors",
                ZIMAGE,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/z_image_int8_convrot.safetensors",
                ZIMAGE,
            ),
            (Part::Vae, "vae/ae.safetensors", FLUX1),
            (
                Part::DiffusionModel,
                "diffusion_models/krea2_turbo_bf16.safetensors",
                KREA2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/krea2_turbo_int8_convrot.safetensors",
                KREA2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/krea2_turbo_nvfp4.safetensors",
                KREA2,
            ),
            (Part::TextEncoder, "text_encoders/qwen3vl_4b_bf16.safetensors", KREA2),
            (
                Part::TextEncoder,
                "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                KREA2,
            ),
            (Part::Vae, "vae/qwen_image_vae.safetensors", WAN21),
            (
                Part::DiffusionModel,
                "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                QI21,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                QI21,
            ),
            (
                Part::TextEncoder,
                "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                QI21_OR_IDEOGRAM,
            ),
            (
                Part::TextEncoder,
                "text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
                QI21_OR_IDEOGRAM,
            ),
            (Part::Vae, "vae/qwen_image_2.1_vae_bf16.safetensors", QI21),
            (
                Part::DiffusionModel,
                "diffusion_models/seedvr2_3b_fp16.safetensors",
                SEEDVR2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
                SEEDVR2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/seedvr2_3b_nvfp4.safetensors",
                SEEDVR2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/seedvr2_7b_fp16.safetensors",
                SEEDVR2,
            ),
            (
                Part::DiffusionModel,
                "diffusion_models/seedvr2_7b_int8_convrot.safetensors",
                SEEDVR2,
            ),
            (Part::Vae, "vae/seedvr2_ema_vae_fp16.safetensors", SEEDVR2),
        ] {
            if dir.join(file).is_file() {
                checked += 1;
                assert_eq!(
                    family_of(&Folder::new(dir), part, file).as_deref(),
                    Ok(family),
                    "{file}"
                );
            }
        }
        for (kind, family, files) in pixelago_protocol::models::FILES {
            let part = match *kind {
                "LoadDiffusionModel" => Part::DiffusionModel,
                "LoadTextEncoder" => Part::TextEncoder,
                "LoadVAE" => Part::Vae,
                "LoadLatentUpscaler" => Part::LatentUpscaler,
                // (read whole as its node runs)
                "SuggestLength" => continue,
                _ => {
                    for d in *files {
                        let p = dir.join(d.file);
                        if p.is_file() {
                            assert_eq!(lora_problem(&p), None, "{}", d.file);
                        }
                    }
                    continue;
                }
            };
            for d in *files {
                if dir.join(d.file).is_file() {
                    checked += 1;
                    assert_eq!(
                        family_of(&Folder::new(dir), part, d.file).as_deref(),
                        Ok(*family),
                        "{}",
                        d.file
                    );
                }
            }
        }
        // models that are not these, refused with what they are
        let refused = [
            // models sharing the layer names of the text encoders it runs, or of none: named for what they are
            (
                Part::TextEncoder,
                "text_encoders/qwen_3_06b_base.safetensors",
                "Qwen3 0.6B",
            ),
            (
                Part::TextEncoder,
                "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                "Qwen2.5-VL 7B",
            ),
            (
                Part::TextEncoder,
                "text_encoders/gemma4_e4b_it_fp8_scaled.safetensors",
                "Gemma 4 E4B",
            ),
            (
                Part::TextEncoder,
                "text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
                "Gemma 3 12B",
            ),
            (
                Part::TextEncoder,
                "text_encoders/ltx-2.3_text_projection_bf16.safetensors",
                "LTX-2's text projection",
            ),
            (
                Part::TextEncoder,
                "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors",
                "Music 3",
            ),
            (
                Part::DiffusionModel,
                "loras/moss_image_edit_lora_rank_64_bf16.safetensors",
                "LoRA",
            ),
            (
                Part::TextEncoder,
                "diffusion_models/moss_image_base_int8_convrot.safetensors",
                "MOSS-Image diffusion model",
            ),
        ];
        for (part, file, says) in refused {
            if dir.join(file).is_file() {
                let r = family_of(&Folder::new(dir), part, file);
                assert!(r.as_ref().is_err_and(|m| m.contains(says)), "{file}: {r:?}");
            }
        }
        assert!(checked > 0, "none of the listed files is in {}", dir.display());
    }
}
