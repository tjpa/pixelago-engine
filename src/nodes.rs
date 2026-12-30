//! The node types the engine offers (the catalog the core is sent with each graph) and what each does: generic nodes
//! (the loaders, Encode text, Encode edit, Empty latent, Sample, Decode) that a graph names, the types they resolve to
//! for each family (MiniMax-H3, MOSS-Image, FLUX.2 Klein in two sizes, Z-Image; the latent families FLUX.2 and FLUX.1;
//! the text encoder family Qwen3 4B), and the nodes of one family only.
//! Port types: what a wire carries. Node types: their named inputs and outputs, and whether they are output nodes.

use crate::graph::{NodeType, Spec};

pub const PORT_TEXT_ENCODER: u32 = 0;
pub const PORT_DIFFUSION: u32 = 1;
pub const PORT_VAE: u32 = 2;
pub const PORT_CONDITIONING: u32 = 3;
pub const PORT_LATENT: u32 = 4;
pub const PORT_IMAGE: u32 = 5;
pub const PORT_MOSS_TEXT_ENCODER: u32 = 6;
pub const PORT_MOSS_DIFFUSION: u32 = 7;
pub const PORT_FLUX2_VAE: u32 = 8;
pub const PORT_MOSS_CONDITIONING: u32 = 9;
pub const PORT_MOSS_LATENT: u32 = 10;
/// A generic node's wires before its family is known (a loader's file not read yet, a sampler with no model wired):
/// "any" ports, one per carrier, which only the editor's fitting and graph_core::resolve know to cover the families'
/// own ports. Resolving gives the node its family's type, whose wires carry that family's ports.
pub const PORT_ANY_DIFFUSION: u32 = 11;
pub const PORT_ANY_TEXT_ENCODER: u32 = 12;
pub const PORT_ANY_VAE: u32 = 13;
pub const PORT_ANY_CONDITIONING: u32 = 14;
pub const PORT_ANY_LATENT: u32 = 15;
pub const PORT_KLEIN_TEXT_ENCODER: u32 = 16;
pub const PORT_KLEIN_DIFFUSION: u32 = 17;
pub const PORT_KLEIN_CONDITIONING: u32 = 18;
/// Qwen3 4B, the text encoder FLUX.2 Klein 4B and Z-Image share
pub const PORT_QWEN3_4B_TEXT_ENCODER: u32 = 19;
pub const PORT_KLEIN4_DIFFUSION: u32 = 20;
pub const PORT_KLEIN4_CONDITIONING: u32 = 21;
pub const PORT_ZIMAGE_DIFFUSION: u32 = 22;
pub const PORT_ZIMAGE_CONDITIONING: u32 = 23;
pub const PORT_FLUX1_VAE: u32 = 24;
pub const PORT_FLUX1_LATENT: u32 = 25;
/// Text on a wire (Generate text's answer, Replace text's result), which an Encode text can take as its prompt.
pub const PORT_TEXT: u32 = 26;
/// A language model that generates text (every family's: Generate text takes any).
pub const PORT_LANGUAGE_MODEL: u32 = 27;
pub const PORT_KREA2_TEXT_ENCODER: u32 = 28;
pub const PORT_KREA2_DIFFUSION: u32 = 29;
pub const PORT_KREA2_CONDITIONING: u32 = 30;
pub const PORT_WAN21_VAE: u32 = 31;
pub const PORT_WAN21_LATENT: u32 = 32;
pub const PORT_QI21_TEXT_ENCODER: u32 = 33;
pub const PORT_QI21_DIFFUSION: u32 = 34;
pub const PORT_QI21_CONDITIONING: u32 = 35;
pub const PORT_QI21_VAE: u32 = 36;
pub const PORT_QI21_LATENT: u32 = 37;
/// a mask (1 where a picture is repainted): Load image's, from the picture's alpha
pub const PORT_MASK: u32 = 38;
pub const PORT_SEEDVR2_DIFFUSION: u32 = 39;
pub const PORT_SEEDVR2_VAE: u32 = 40;
pub const PORT_SEEDVR2_CONDITIONING: u32 = 41;
pub const PORT_SEEDVR2_LATENT: u32 = 42;
pub const PORT_IDEOGRAM_TEXT_ENCODER: u32 = 43;
pub const PORT_IDEOGRAM_DIFFUSION: u32 = 44;
pub const PORT_IDEOGRAM_CONDITIONING: u32 = 45;
/// a decoded video, its frames and sound: every family's
pub const PORT_VIDEO: u32 = 46;
/// MiniMax-H3's video model (its text encoder is the image model's: PORT_TEXT_ENCODER)
pub const PORT_H3V_DIFFUSION: u32 = 47;
pub const PORT_H3V_CONDITIONING: u32 = 48;
/// a video's latent and its sound's, on one wire
pub const PORT_H3V_LATENT: u32 = 49;
pub const PORT_H3V_VAE: u32 = 50;
/// MiniMax-H3's audio VAE
pub const PORT_H3_AUDIO_VAE: u32 = 51;
pub const PORT_LTX_TEXT_ENCODER: u32 = 52;
pub const PORT_LTX_DIFFUSION: u32 = 53;
pub const PORT_LTX_CONDITIONING: u32 = 54;
/// a video's latent and its sound's, on one wire
pub const PORT_LTX_LATENT: u32 = 55;
pub const PORT_LTX_VAE: u32 = 56;
pub const PORT_LTX_AUDIO_VAE: u32 = 57;
pub const PORT_LTX_LATENT_UPSCALER: u32 = 58;
/// a latent upscaler whose family is not known yet (as the "any" ports above)
pub const PORT_ANY_LATENT_UPSCALER: u32 = 59;
/// a sound's samples: every family's
pub const PORT_AUDIO: u32 = 60;
pub const PORT_H3_LATENT_UPSCALER: u32 = 61;

/// The generic loaders: (type, its file input's part, output name, unresolved port).
pub const LOADERS: [(&str, crate::formats::Part, &str, u32); 4] = [
    (
        "LoadDiffusionModel",
        crate::formats::Part::DiffusionModel,
        "diffusion_model",
        PORT_ANY_DIFFUSION,
    ),
    (
        "LoadTextEncoder",
        crate::formats::Part::TextEncoder,
        "text_encoder",
        PORT_ANY_TEXT_ENCODER,
    ),
    ("LoadVAE", crate::formats::Part::Vae, "vae", PORT_ANY_VAE),
    (
        "LoadLatentUpscaler",
        crate::formats::Part::LatentUpscaler,
        "latent_upscaler",
        PORT_ANY_LATENT_UPSCALER,
    ),
];

/// The resolved types (`Resolved`: the type, the generic node it stands for, its family), keyed by generic node and
/// family (`resolved_as`); their order does not matter. A graph names the generic node; checking or
/// running it puts the type of its family in its place (graph_core::resolve). A VAE's family is its latents' (FLUX.2's
/// serves MOSS-Image and FLUX.2 Klein, whose latents are the same), so Load VAE and Decode come in latent families; a
/// text encoder two models share (Qwen3 4B) is a family of its own, so its Load text encoder serves both, and Encode
/// text takes the family of the Sample it feeds.
pub const RESOLVED: &[Resolved] = &[
    Resolved::new(
        "LoadDiffusionModel·MiniMax-H3",
        "LoadDiffusionModel",
        crate::formats::MINIMAX,
    ),
    Resolved::new("LoadTextEncoder·MiniMax-H3", "LoadTextEncoder", crate::formats::MINIMAX),
    // (a language model: Generate text's)
    Resolved::new("LoadTextEncoder·Qwen3.5", "LoadTextEncoder", crate::formats::QWEN35_LM),
    Resolved::new("EncodeText·MiniMax-H3", "EncodeText", crate::formats::MINIMAX),
    Resolved::new("EmptyLatent·MiniMax-H3", "EmptyLatent", crate::formats::MINIMAX),
    Resolved::new("Sample·MiniMax-H3", "Sample", crate::formats::MINIMAX),
    Resolved::new("LoadVAE·MiniMax-H3", "LoadVAE", crate::formats::MINIMAX),
    Resolved::new("Decode·MiniMax-H3", "Decode", crate::formats::MINIMAX),
    Resolved::new(
        "LoadDiffusionModel·MOSS-Image",
        "LoadDiffusionModel",
        crate::formats::MOSS,
    ),
    Resolved::new("LoadTextEncoder·MOSS-Image", "LoadTextEncoder", crate::formats::MOSS),
    Resolved::new("EncodeText·MOSS-Image", "EncodeText", crate::formats::MOSS),
    Resolved::new("EmptyLatent·MOSS-Image", "EmptyLatent", crate::formats::MOSS),
    Resolved::new("Sample·MOSS-Image", "Sample", crate::formats::MOSS),
    Resolved::new("LoadVAE·FLUX.2", "LoadVAE", crate::formats::FLUX2),
    Resolved::new("Decode·FLUX.2", "Decode", crate::formats::FLUX2),
    Resolved::new(
        "LoadDiffusionModel·FLUX.2 Klein",
        "LoadDiffusionModel",
        crate::formats::KLEIN,
    ),
    Resolved::new("LoadTextEncoder·FLUX.2 Klein", "LoadTextEncoder", crate::formats::KLEIN),
    Resolved::new("EncodeText·FLUX.2 Klein", "EncodeText", crate::formats::KLEIN),
    Resolved::new("EmptyLatent·FLUX.2 Klein", "EmptyLatent", crate::formats::KLEIN),
    Resolved::new("Sample·FLUX.2 Klein", "Sample", crate::formats::KLEIN),
    // (Encode edit: the families that edit)
    Resolved::new("EncodeEdit·MOSS-Image", "EncodeEdit", crate::formats::MOSS),
    Resolved::new("EncodeEdit·FLUX.2 Klein", "EncodeEdit", crate::formats::KLEIN),
    // (Encode image: the latent families with a VAE encoder)
    Resolved::new("EncodeImage·FLUX.2", "EncodeImage", crate::formats::FLUX2),
    Resolved::new(
        "LoadDiffusionModel·FLUX.2 Klein 4B",
        "LoadDiffusionModel",
        crate::formats::KLEIN4,
    ),
    Resolved::new("EncodeText·FLUX.2 Klein 4B", "EncodeText", crate::formats::KLEIN4),
    Resolved::new("EmptyLatent·FLUX.2 Klein 4B", "EmptyLatent", crate::formats::KLEIN4),
    Resolved::new("Sample·FLUX.2 Klein 4B", "Sample", crate::formats::KLEIN4),
    Resolved::new("EncodeEdit·FLUX.2 Klein 4B", "EncodeEdit", crate::formats::KLEIN4),
    Resolved::new("LoadTextEncoder·Qwen3 4B", "LoadTextEncoder", crate::formats::QWEN3_4B),
    Resolved::new(
        "LoadDiffusionModel·Z-Image",
        "LoadDiffusionModel",
        crate::formats::ZIMAGE,
    ),
    Resolved::new("EncodeText·Z-Image", "EncodeText", crate::formats::ZIMAGE),
    Resolved::new("EmptyLatent·Z-Image", "EmptyLatent", crate::formats::ZIMAGE),
    Resolved::new("Sample·Z-Image", "Sample", crate::formats::ZIMAGE),
    Resolved::new("LoadVAE·FLUX.1", "LoadVAE", crate::formats::FLUX1),
    Resolved::new("Decode·FLUX.1", "Decode", crate::formats::FLUX1),
    Resolved::new("EncodeImage·FLUX.1", "EncodeImage", crate::formats::FLUX1),
    Resolved::new("Lora·MOSS-Image", "Lora", crate::formats::MOSS),
    Resolved::new("Lora·FLUX.2 Klein", "Lora", crate::formats::KLEIN),
    Resolved::new("Lora·FLUX.2 Klein 4B", "Lora", crate::formats::KLEIN4),
    Resolved::new("Lora·Z-Image", "Lora", crate::formats::ZIMAGE),
    Resolved::new("Attention·MiniMax-H3", "Attention", crate::formats::MINIMAX),
    Resolved::new("Attention·MOSS-Image", "Attention", crate::formats::MOSS),
    Resolved::new("Attention·FLUX.2 Klein", "Attention", crate::formats::KLEIN),
    Resolved::new("Attention·FLUX.2 Klein 4B", "Attention", crate::formats::KLEIN4),
    Resolved::new("Attention·Z-Image", "Attention", crate::formats::ZIMAGE),
    Resolved::new("LoadDiffusionModel·Krea 2", "LoadDiffusionModel", crate::formats::KREA2),
    Resolved::new("LoadTextEncoder·Krea 2", "LoadTextEncoder", crate::formats::KREA2),
    Resolved::new("EncodeText·Krea 2", "EncodeText", crate::formats::KREA2),
    Resolved::new("EmptyLatent·Krea 2", "EmptyLatent", crate::formats::KREA2),
    Resolved::new("Sample·Krea 2", "Sample", crate::formats::KREA2),
    Resolved::new("Attention·Krea 2", "Attention", crate::formats::KREA2),
    Resolved::new("LoadVAE·Wan 2.1", "LoadVAE", crate::formats::WAN21),
    Resolved::new("Decode·Wan 2.1", "Decode", crate::formats::WAN21),
    Resolved::new("Lora·Krea 2", "Lora", crate::formats::KREA2),
    Resolved::new("EncodeEdit·Krea 2", "EncodeEdit", crate::formats::KREA2),
    Resolved::new(
        "LoadDiffusionModel·Qwen-Image 2.1",
        "LoadDiffusionModel",
        crate::formats::QI21,
    ),
    Resolved::new(
        "LoadTextEncoder·Qwen-Image 2.1",
        "LoadTextEncoder",
        crate::formats::QI21,
    ),
    Resolved::new("EncodeText·Qwen-Image 2.1", "EncodeText", crate::formats::QI21),
    Resolved::new("EmptyLatent·Qwen-Image 2.1", "EmptyLatent", crate::formats::QI21),
    Resolved::new("Sample·Qwen-Image 2.1", "Sample", crate::formats::QI21),
    Resolved::new("LoadVAE·Qwen-Image 2.1", "LoadVAE", crate::formats::QI21),
    Resolved::new("Decode·Qwen-Image 2.1", "Decode", crate::formats::QI21),
    Resolved::new("Attention·Qwen-Image 2.1", "Attention", crate::formats::QI21),
    Resolved::new("EncodeEdit·Qwen-Image 2.1", "EncodeEdit", crate::formats::QI21),
    Resolved::new("Lora·Qwen-Image 2.1", "Lora", crate::formats::QI21),
    Resolved::new(
        "LoadDiffusionModel·Ideogram 4.6",
        "LoadDiffusionModel",
        crate::formats::IDEOGRAM,
    ),
    Resolved::new(
        "LoadTextEncoder·Ideogram 4.6",
        "LoadTextEncoder",
        crate::formats::IDEOGRAM,
    ),
    Resolved::new("EncodeText·Ideogram 4.6", "EncodeText", crate::formats::IDEOGRAM),
    Resolved::new("EmptyLatent·Ideogram 4.6", "EmptyLatent", crate::formats::IDEOGRAM),
    Resolved::new("Sample·Ideogram 4.6", "Sample", crate::formats::IDEOGRAM),
    Resolved::new("Attention·Ideogram 4.6", "Attention", crate::formats::IDEOGRAM),
    Resolved::new("EncodeEdit·Ideogram 4.6", "EncodeEdit", crate::formats::IDEOGRAM),
    Resolved::new("Lora·Ideogram 4.6", "Lora", crate::formats::IDEOGRAM),
    // (the tiled Decode and Encode image: the latent families')
    Resolved::new("DecodeTiled·MiniMax-H3", "DecodeTiled", crate::formats::MINIMAX),
    Resolved::new("DecodeTiled·FLUX.2", "DecodeTiled", crate::formats::FLUX2),
    Resolved::new("DecodeTiled·FLUX.1", "DecodeTiled", crate::formats::FLUX1),
    Resolved::new("DecodeTiled·Wan 2.1", "DecodeTiled", crate::formats::WAN21),
    Resolved::new("DecodeTiled·Qwen-Image 2.1", "DecodeTiled", crate::formats::QI21),
    Resolved::new("EncodeImageTiled·FLUX.2", "EncodeImageTiled", crate::formats::FLUX2),
    Resolved::new("EncodeImageTiled·FLUX.1", "EncodeImageTiled", crate::formats::FLUX1),
    // (inpainting: the latent families with a VAE encoder)
    Resolved::new("SetLatentNoiseMask·FLUX.2", "SetLatentNoiseMask", crate::formats::FLUX2),
    Resolved::new("SetLatentNoiseMask·FLUX.1", "SetLatentNoiseMask", crate::formats::FLUX1),
    Resolved::new("EncodeImageInpaint·FLUX.2", "EncodeImageInpaint", crate::formats::FLUX2),
    Resolved::new("EncodeImageInpaint·FLUX.1", "EncodeImageInpaint", crate::formats::FLUX1),
    // (Encode image and inpainting for Krea 2's latents (Wan 2.1's) and Qwen-Image 2.1's)
    Resolved::new("EncodeImage·Wan 2.1", "EncodeImage", crate::formats::WAN21),
    Resolved::new("EncodeImageTiled·Wan 2.1", "EncodeImageTiled", crate::formats::WAN21),
    Resolved::new(
        "SetLatentNoiseMask·Wan 2.1",
        "SetLatentNoiseMask",
        crate::formats::WAN21,
    ),
    Resolved::new(
        "EncodeImageInpaint·Wan 2.1",
        "EncodeImageInpaint",
        crate::formats::WAN21,
    ),
    Resolved::new("EncodeImage·Qwen-Image 2.1", "EncodeImage", crate::formats::QI21),
    Resolved::new(
        "EncodeImageTiled·Qwen-Image 2.1",
        "EncodeImageTiled",
        crate::formats::QI21,
    ),
    Resolved::new(
        "SetLatentNoiseMask·Qwen-Image 2.1",
        "SetLatentNoiseMask",
        crate::formats::QI21,
    ),
    Resolved::new(
        "EncodeImageInpaint·Qwen-Image 2.1",
        "EncodeImageInpaint",
        crate::formats::QI21,
    ),
    // (Upscale latent: the latent families with a VAE encoder)
    Resolved::new("UpscaleLatent·FLUX.2", "UpscaleLatent", crate::formats::FLUX2),
    Resolved::new("UpscaleLatentBy·FLUX.2", "UpscaleLatentBy", crate::formats::FLUX2),
    Resolved::new("UpscaleLatent·FLUX.1", "UpscaleLatent", crate::formats::FLUX1),
    Resolved::new("UpscaleLatentBy·FLUX.1", "UpscaleLatentBy", crate::formats::FLUX1),
    Resolved::new("UpscaleLatent·Wan 2.1", "UpscaleLatent", crate::formats::WAN21),
    Resolved::new("UpscaleLatentBy·Wan 2.1", "UpscaleLatentBy", crate::formats::WAN21),
    Resolved::new("UpscaleLatent·Qwen-Image 2.1", "UpscaleLatent", crate::formats::QI21),
    Resolved::new(
        "UpscaleLatentBy·Qwen-Image 2.1",
        "UpscaleLatentBy",
        crate::formats::QI21,
    ),
    // (SeedVR2: a diffusion model and VAE of its own, with no text encoder)
    Resolved::new(
        "LoadDiffusionModel·SeedVR2",
        "LoadDiffusionModel",
        crate::formats::SEEDVR2,
    ),
    Resolved::new("LoadVAE·SeedVR2", "LoadVAE", crate::formats::SEEDVR2),
    Resolved::new("Decode·SeedVR2", "Decode", crate::formats::SEEDVR2),
    Resolved::new("DecodeTiled·SeedVR2", "DecodeTiled", crate::formats::SEEDVR2),
    Resolved::new("EncodeImage·SeedVR2", "EncodeImage", crate::formats::SEEDVR2),
    Resolved::new("EncodeImageTiled·SeedVR2", "EncodeImageTiled", crate::formats::SEEDVR2),
    Resolved::new("Sample·SeedVR2", "Sample", crate::formats::SEEDVR2),
    Resolved::new("Attention·SeedVR2", "Attention", crate::formats::SEEDVR2),
    // (video: MiniMax-H3's, whose text encoder is the image model's, and the VAE of its sound)
    Resolved::new(
        "LoadDiffusionModel·MiniMax-H3 Video",
        "LoadDiffusionModel",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new("LoadVAE·MiniMax-H3 Video", "LoadVAE", crate::formats::MINIMAX_VIDEO),
    Resolved::new("LoadVAE·MiniMax-H3 Audio", "LoadVAE", crate::formats::MINIMAX_AUDIO),
    Resolved::new("Attention·MiniMax-H3 Video", "Attention", crate::formats::MINIMAX_VIDEO),
    Resolved::new("Sample·MiniMax-H3 Video", "Sample", crate::formats::MINIMAX_VIDEO),
    Resolved::new("Lora·MiniMax-H3 Video", "Lora", crate::formats::MINIMAX_VIDEO),
    Resolved::new(
        "EmptyVideoLatent·MiniMax-H3 Video",
        "EmptyVideoLatent",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new(
        "EncodeVideo·MiniMax-H3 Video",
        "EncodeVideo",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new(
        "DecodeVideo·MiniMax-H3 Video",
        "DecodeVideo",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new(
        "LoadLatentUpscaler·MiniMax-H3 Video",
        "LoadLatentUpscaler",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new(
        "FrameGuide·MiniMax-H3 Video",
        "FrameGuide",
        crate::formats::MINIMAX_VIDEO,
    ),
    Resolved::new(
        "UpscaleVideoLatent·MiniMax-H3 Video",
        "UpscaleVideoLatent",
        crate::formats::MINIMAX_VIDEO,
    ),
    // (LTX-2.5: every part its own, and the VAE of its sound)
    Resolved::new("LoadDiffusionModel·LTX-2.5", "LoadDiffusionModel", crate::formats::LTX),
    Resolved::new("LoadTextEncoder·LTX-2.5", "LoadTextEncoder", crate::formats::LTX),
    Resolved::new("LoadVAE·LTX-2.5", "LoadVAE", crate::formats::LTX),
    Resolved::new("LoadLatentUpscaler·LTX-2.5", "LoadLatentUpscaler", crate::formats::LTX),
    Resolved::new("Attention·LTX-2.5", "Attention", crate::formats::LTX),
    Resolved::new("Lora·LTX-2.5", "Lora", crate::formats::LTX),
    Resolved::new("EmptyVideoLatent·LTX-2.5", "EmptyVideoLatent", crate::formats::LTX),
    Resolved::new("EncodeVideo·LTX-2.5", "EncodeVideo", crate::formats::LTX),
    Resolved::new("FrameGuide·LTX-2.5", "FrameGuide", crate::formats::LTX),
    Resolved::new("Sample·LTX-2.5", "Sample", crate::formats::LTX),
    Resolved::new("UpscaleVideoLatent·LTX-2.5", "UpscaleVideoLatent", crate::formats::LTX),
    Resolved::new("DecodeVideo·LTX-2.5", "DecodeVideo", crate::formats::LTX),
    Resolved::new("LoadVAE·LTX-2.5 Audio", "LoadVAE", crate::formats::LTX_AUDIO),
];

/// The Attention node's choices, in its order (the first its default): what each runs.
pub const ATTENTION_CHOICES: [(&str, crate::ops::AttnMode); 3] = [
    ("int8 (like SageAttention)", crate::ops::AttnMode::Int8),
    ("int8 Q·K only", crate::ops::AttnMode::Int8Qk),
    ("FP16 (standard)", crate::ops::AttnMode::Fp16),
];

/// The Attention node's choice `i`.
pub fn attention_mode(i: u32) -> Option<crate::ops::AttnMode> {
    ATTENTION_CHOICES.get(i as usize).map(|c| c.1)
}

/// A resolved type: its name (`<generic>·<family>`), the generic node it stands for, and its family.
#[derive(Clone, Copy, Debug)]
pub struct Resolved {
    pub name: &'static str,
    pub generic: &'static str,
    pub family: &'static str,
}

impl Resolved {
    const fn new(name: &'static str, generic: &'static str, family: &'static str) -> Resolved {
        Resolved { name, generic, family }
    }
}

/// The generic node a resolved type stands for, and its family.
pub fn resolved(name: &str) -> Option<(&'static str, &'static str)> {
    RESOLVED.iter().find(|r| r.name == name).map(|r| (r.generic, r.family))
}

/// The resolved type that stands for the generic node `generic` in `family`. The catalog builds each family's types
/// by these keys; one missing from `RESOLVED` is a mistake in this file, which building the catalog (and so every
/// test) finds.
pub fn resolved_as(generic: &str, family: &str) -> &'static str {
    RESOLVED
        .iter()
        .find(|r| r.generic == generic && r.family == family)
        .map(|r| r.name)
        .unwrap_or_else(|| panic!("RESOLVED has no {generic} for the family {family}"))
}

/// The family of a type of one family only: a resolved type's, or a family's own node's (its LoRA and control nodes),
/// through which families pass along the wires.
pub fn family(name: &str) -> Option<&'static str> {
    match name {
        "ControlMOSS" => Some(crate::formats::MOSS),
        "SeedVR2Conditioning" => Some(crate::formats::SEEDVR2),
        n => resolved(n).map(|r| r.1),
    }
}

/// The generic node `name` is, or stands for.
pub fn generic(name: &str) -> &str {
    resolved(name).map_or(name, |r| r.0)
}

/// The generic loader `name` is or stands for: its part.
pub fn loader_part(name: &str) -> Option<crate::formats::Part> {
    LOADERS.iter().find(|l| l.0 == generic(name)).map(|l| l.1)
}

/// The largest seed: a number input spans fewer than 2^32 values (the core's numbers are unsigned 32-bit).
pub const SEED_MAX: i64 = u32::MAX as i64 - 1;

pub struct Kind {
    pub name: &'static str,
    pub inputs: Vec<(&'static str, Spec)>,
    pub outputs: Vec<(&'static str, u32)>,
    pub output: bool,
    pub volatile: bool,
}

impl Kind {
    /// The position of input `name`.
    pub fn input(&self, name: &str) -> Option<usize> {
        self.inputs.iter().position(|i| i.0 == name)
    }

    pub fn node_type(&self) -> NodeType {
        NodeType {
            inputs: self.inputs.iter().map(|(_, s)| s.clone()).collect(),
            outputs: self.outputs.iter().map(|(_, p)| *p).collect(),
            output: self.output,
            volatile: self.volatile,
        }
    }
}

fn wire(port: u32) -> Spec {
    Spec::Wire { port, required: true }
}

fn kind(name: &'static str, inputs: Vec<(&'static str, Spec)>, outputs: Vec<(&'static str, u32)>) -> Kind {
    Kind {
        name,
        inputs,
        outputs,
        output: false,
        volatile: false,
    }
}

/// A family's ports, by carrier.
struct Ports {
    text_encoder: u32,
    diffusion: u32,
    vae: u32,
    conditioning: u32,
    latent: u32,
}

const ANY_PORTS: Ports = Ports {
    text_encoder: PORT_ANY_TEXT_ENCODER,
    diffusion: PORT_ANY_DIFFUSION,
    vae: PORT_ANY_VAE,
    conditioning: PORT_ANY_CONDITIONING,
    latent: PORT_ANY_LATENT,
};
const MINIMAX_PORTS: Ports = Ports {
    text_encoder: PORT_TEXT_ENCODER,
    diffusion: PORT_DIFFUSION,
    vae: PORT_VAE,
    conditioning: PORT_CONDITIONING,
    latent: PORT_LATENT,
};
const H3V_PORTS: Ports = Ports {
    text_encoder: PORT_TEXT_ENCODER,
    diffusion: PORT_H3V_DIFFUSION,
    vae: PORT_H3V_VAE,
    conditioning: PORT_H3V_CONDITIONING,
    latent: PORT_H3V_LATENT,
};
const LTX_PORTS: Ports = Ports {
    text_encoder: PORT_LTX_TEXT_ENCODER,
    diffusion: PORT_LTX_DIFFUSION,
    vae: PORT_LTX_VAE,
    conditioning: PORT_LTX_CONDITIONING,
    latent: PORT_LTX_LATENT,
};
const MOSS_PORTS: Ports = Ports {
    text_encoder: PORT_MOSS_TEXT_ENCODER,
    diffusion: PORT_MOSS_DIFFUSION,
    vae: PORT_FLUX2_VAE,
    conditioning: PORT_MOSS_CONDITIONING,
    latent: PORT_MOSS_LATENT,
};
const KLEIN_PORTS: Ports = Ports {
    text_encoder: PORT_KLEIN_TEXT_ENCODER,
    diffusion: PORT_KLEIN_DIFFUSION,
    vae: PORT_FLUX2_VAE,
    conditioning: PORT_KLEIN_CONDITIONING,
    latent: PORT_MOSS_LATENT,
};
const KLEIN4_PORTS: Ports = Ports {
    text_encoder: PORT_QWEN3_4B_TEXT_ENCODER,
    diffusion: PORT_KLEIN4_DIFFUSION,
    vae: PORT_FLUX2_VAE,
    conditioning: PORT_KLEIN4_CONDITIONING,
    latent: PORT_MOSS_LATENT,
};
const KREA2_PORTS: Ports = Ports {
    text_encoder: PORT_KREA2_TEXT_ENCODER,
    diffusion: PORT_KREA2_DIFFUSION,
    vae: PORT_WAN21_VAE,
    conditioning: PORT_KREA2_CONDITIONING,
    latent: PORT_WAN21_LATENT,
};
const QI21_PORTS: Ports = Ports {
    text_encoder: PORT_QI21_TEXT_ENCODER,
    diffusion: PORT_QI21_DIFFUSION,
    vae: PORT_QI21_VAE,
    conditioning: PORT_QI21_CONDITIONING,
    latent: PORT_QI21_LATENT,
};
/// Ideogram 4.6: on FLUX.2's latents, so FLUX.2's VAE and latent ports
const IDEOGRAM_PORTS: Ports = Ports {
    text_encoder: PORT_IDEOGRAM_TEXT_ENCODER,
    diffusion: PORT_IDEOGRAM_DIFFUSION,
    vae: PORT_FLUX2_VAE,
    conditioning: PORT_IDEOGRAM_CONDITIONING,
    latent: PORT_MOSS_LATENT,
};
const SEEDVR2_PORTS: Ports = Ports {
    // (none: its text is in its diffusion model)
    text_encoder: PORT_ANY_TEXT_ENCODER,
    diffusion: PORT_SEEDVR2_DIFFUSION,
    vae: PORT_SEEDVR2_VAE,
    conditioning: PORT_SEEDVR2_CONDITIONING,
    latent: PORT_SEEDVR2_LATENT,
};
const ZIMAGE_PORTS: Ports = Ports {
    text_encoder: PORT_QWEN3_4B_TEXT_ENCODER,
    diffusion: PORT_ZIMAGE_DIFFUSION,
    vae: PORT_FLUX1_VAE,
    conditioning: PORT_ZIMAGE_CONDITIONING,
    latent: PORT_FLUX1_LATENT,
};

/// A sampler's settings past those every family shares (model, positive prompt, latent, seed).
#[derive(PartialEq, Clone, Copy)]
enum Settings {
    /// none (MiniMax-H3: six fixed steps)
    Shared,
    /// a negative prompt, steps, CFG, sampler, scheduler and denoise (the schedulers: `scheduler_names`)
    Guided,
    /// those, skip-layer guidance, sampler and scheduler (MOSS-Image)
    Moss,
    /// Guided's, and a CFG for the sound (LTX-2.5)
    Sound,
}

/// Whether a family is FLUX.2 Klein (either size): its Sample's defaults and schedules are Klein's.
fn is_klein(family: Option<&str>) -> bool {
    matches!(family, Some(crate::formats::KLEIN) | Some(crate::formats::KLEIN4))
}

/// LTX-2.5's own schedulers: the distilled model's, its second pass's, and the full model's.
const LTX_SCHEDULERS: [&str; 3] = ["distilled", "distilled refine", "ltx"];

/// The schedulers a family's Sample offers, in order: the standard ones, FLUX.2 Klein's own (`flux2`) first for Klein,
/// Qwen-Image 2.1 Turbo's (`turbo`, its published eight sigmas) last for Qwen-Image 2.1, Ideogram 4.6's own
/// (`ideogram`) first for Ideogram 4.6, LTX-2.5's three first for LTX-2.5.
pub fn scheduler_names(family: Option<&str>) -> Vec<&'static str> {
    let standard = crate::sampling::schedule::SCHEDULERS
        .iter()
        .copied()
        .filter(|s| !["flux2", "turbo", "ideogram"].contains(s) && !LTX_SCHEDULERS.contains(s));
    if is_klein(family) {
        std::iter::once("flux2").chain(standard).collect()
    } else if family == Some(crate::formats::IDEOGRAM) {
        std::iter::once("ideogram").chain(standard).collect()
    } else if family == Some(crate::formats::QI21) {
        standard.chain(std::iter::once("turbo")).collect()
    } else if family == Some(crate::formats::LTX) {
        LTX_SCHEDULERS.into_iter().chain(standard).collect()
    } else {
        standard.collect()
    }
}

/// A family's model nodes, named `names`: the diffusion model and text encoder loaders, Encode text, Empty latent and
/// Sample, with ports `p` and the sampler's `settings`. A text encoder loader named "" is left out (a family whose text
/// encoder is a family of its own: `text_encoder_loader`).
fn model_nodes(names: [&'static str; 5], p: &Ports, settings: Settings) -> Vec<Kind> {
    let mut sample = vec![
        ("diffusion_model", wire(p.diffusion)),
        ("positive", wire(p.conditioning)),
        ("latent", wire(p.latent)),
        ("seed", Spec::Num { lo: 0, hi: SEED_MAX }),
    ];
    if settings != Settings::Shared {
        // without a negative prompt there is no guidance (cfg is ignored)
        sample.insert(
            2,
            (
                "negative",
                Spec::Wire {
                    port: p.conditioning,
                    required: false,
                },
            ),
        );
        // guidance scale in hundredths: 250 is 2.5
        sample.extend([
            ("steps", Spec::Num { lo: 1, hi: 200 }),
            ("cfg", Spec::Num { lo: 0, hi: 3000 }),
        ]);
    }
    if settings == Settings::Sound {
        sample.push(("audio_cfg", Spec::Num { lo: 0, hi: 3000 }));
    }
    if settings == Settings::Moss {
        // 0 off, 1 on: block 22 left out of the negative prompt's evaluations for the first half of the steps
        sample.push(("skip_layer_guidance", Spec::Enum { n: 2 }));
    }
    if settings != Settings::Shared {
        // the sampler and the scheduler (crate::sampling; names: sampler_names, scheduler_names)
        sample.extend([
            (
                "sampler",
                Spec::Enum {
                    n: crate::sampling::solvers::SAMPLERS.len() as u32,
                },
            ),
            (
                "scheduler",
                Spec::Enum {
                    n: scheduler_names(family(names[4])).len() as u32,
                },
            ),
            // in hundredths: below 100 the latent's picture is kept and only the last part of the schedule is run
            // (image to image with an encoded picture)
            ("denoise", Spec::Num { lo: 0, hi: 100 }),
        ]);
    }
    let mut v = vec![
        kind(
            names[0],
            vec![("file", Spec::Text)],
            vec![("diffusion_model", p.diffusion)],
        ),
        text_encoder_loader(names[1], p.text_encoder),
        kind(
            names[2],
            vec![
                ("text_encoder", wire(p.text_encoder)),
                ("prompt", Spec::Text),
                // (a text wired in is the prompt instead: Generate text's answer, say)
                (
                    "prompt_text",
                    Spec::Wire {
                        port: PORT_TEXT,
                        required: false,
                    },
                ),
            ],
            vec![("conditioning", p.conditioning)],
        ),
        // sides in pixels (multiples of 16, MiniMax-H3's square and multiples of 256; checked when it runs); an image
        // wired gives the size instead (the families that edit: the size of the image as their edits take it)
        kind(
            names[3],
            empty_latent_inputs(settings != Settings::Shared || p.latent == PORT_ANY_LATENT),
            vec![("latent", p.latent)],
        ),
        kind(names[4], sample, vec![("latent", p.latent)]),
    ];
    v.retain(|k| !k.name.is_empty());
    v
}

/// A Load text encoder, named `name`, giving `port`.
fn text_encoder_loader(name: &'static str, port: u32) -> Kind {
    kind(name, vec![("file", Spec::Text)], vec![("text_encoder", port)])
}

/// Empty latent's inputs: width and height, and (`image`) an optional image whose size it takes instead.
fn empty_latent_inputs(image: bool) -> Vec<(&'static str, Spec)> {
    let mut v = vec![
        ("width", Spec::Num { lo: 256, hi: 4096 }),
        ("height", Spec::Num { lo: 256, hi: 4096 }),
    ];
    if image {
        v.push((
            "image",
            Spec::Wire {
                port: PORT_IMAGE,
                required: false,
            },
        ));
    }
    v
}

/// A family's Encode edit, named `name`: an edit instruction with one to three reference images, encoded by the
/// family's VAE (MOSS-Image: at their own size, multiples of 16 kept; FLUX.2 Klein: scaled to 1 MP first). Use it for
/// the negative prompt too, with the same images.
fn edit_node(name: &'static str, p: &Ports) -> Kind {
    kind(
        name,
        vec![
            ("text_encoder", wire(p.text_encoder)),
            ("prompt", Spec::Text),
            ("vae", wire(p.vae)),
            ("image", wire(PORT_IMAGE)),
            (
                "image_2",
                Spec::Wire {
                    port: PORT_IMAGE,
                    required: false,
                },
            ),
            (
                "image_3",
                Spec::Wire {
                    port: PORT_IMAGE,
                    required: false,
                },
            ),
            // (a text wired in is the instruction instead: Generate text's answer, say)
            ("prompt_text", text_wire()),
        ],
        vec![("conditioning", p.conditioning)],
    )
}

/// An Attention node named `name` on the diffusion port `diffusion`: the model wired in, running the attention chosen.
fn attention_node(name: &'static str, diffusion: u32) -> Kind {
    kind(
        name,
        vec![
            ("diffusion_model", wire(diffusion)),
            (
                "attention",
                Spec::Enum {
                    n: ATTENTION_CHOICES.len() as u32,
                },
            ),
        ],
        vec![("diffusion_model", diffusion)],
    )
}

/// A family's LoRA, named `name`: a LoRA file (under the models folder) merged into the diffusion model at a strength
/// in hundredths (100 is 1.0; a negative strength subtracts the LoRA's change). Its merged layers keep the model's
/// format (an fp8 or int8 model's stay fp8 or int8: its speed and memory).
fn lora_node(name: &'static str, diffusion: u32) -> Kind {
    kind(
        name,
        vec![
            ("diffusion_model", wire(diffusion)),
            ("lora", Spec::Text),
            ("strength", Spec::Num { lo: -1000, hi: 1000 }),
        ],
        vec![("diffusion_model", diffusion)],
    )
}

/// A latent family's Encode image, named `name`: a picture to a latent with the VAE (for image to image).
fn encode_image_node(name: &'static str, p: &Ports) -> Kind {
    kind(
        name,
        vec![("vae", wire(p.vae)), ("image", wire(PORT_IMAGE))],
        vec![("latent", p.latent)],
    )
}

/// A tile's side, in pixels (Decode (tiled)'s and Encode image (tiled)'s). The tiles give what a whole pass does, so
/// they need no overlap.
fn tile_inputs() -> [(&'static str, Spec); 1] {
    [("tile_size", Spec::Num { lo: 64, hi: 4096 })]
}

/// A latent family's Decode (tiled), named `name`: Decode a tile at a time.
fn decode_tiled_node(name: &'static str, p: &Ports) -> Kind {
    let mut inputs = vec![("vae", wire(p.vae)), ("latent", wire(p.latent))];
    inputs.extend(tile_inputs());
    kind(name, inputs, vec![("image", PORT_IMAGE)])
}

/// A latent family's Encode image (tiled), named `name`: Encode image a tile at a time.
fn encode_image_tiled_node(name: &'static str, p: &Ports) -> Kind {
    let mut inputs = vec![("vae", wire(p.vae)), ("image", wire(PORT_IMAGE))];
    inputs.extend(tile_inputs());
    kind(name, inputs, vec![("latent", p.latent)])
}

/// A latent family's Set latent noise mask, named `name`: a latent and the mask Sample keeps it outside of.
fn noise_mask_node(name: &'static str, p: &Ports) -> Kind {
    kind(
        name,
        vec![("latent", wire(p.latent)), ("mask", wire(PORT_MASK))],
        vec![("latent", p.latent)],
    )
}

/// A latent family's Encode image for inpaint, named `name`: a picture to a latent with its masked pixels greyed out,
/// and the mask grown by `grow_mask_by` pixels on the latent for Sample.
fn encode_image_inpaint_node(name: &'static str, p: &Ports) -> Kind {
    kind(
        name,
        vec![
            ("vae", wire(p.vae)),
            ("image", wire(PORT_IMAGE)),
            ("mask", wire(PORT_MASK)),
            ("grow_mask_by", Spec::Num { lo: 0, hi: 64 }),
        ],
        vec![("latent", p.latent)],
    )
}

/// Upscale image's and Upscale latent's inputs after the wire: the method (5 choices), a width and height in pixels
/// (0 follows the other side's scale), and whether to cut to that shape first (0 stretch, 1 centre).
fn upscale_to_inputs() -> [(&'static str, Spec); 4] {
    [
        ("upscale_method", Spec::Enum { n: 5 }),
        ("width", Spec::Num { lo: 0, hi: 16384 }),
        ("height", Spec::Num { lo: 0, hi: 16384 }),
        ("crop", Spec::Enum { n: 2 }),
    ]
}

/// Upscale image by's and Upscale latent by's inputs after the wire: the method and the factor in hundredths.
fn upscale_by_inputs() -> [(&'static str, Spec); 2] {
    [
        ("upscale_method", Spec::Enum { n: 5 }),
        ("scale_by", Spec::Num { lo: 1, hi: 800 }),
    ]
}

/// A latent family's Upscale latent (`by`: Upscale latent by), named `name`.
fn upscale_latent_node(name: &'static str, p: &Ports, by: bool) -> Kind {
    let mut inputs = vec![("latent", wire(p.latent))];
    if by {
        inputs.extend(upscale_by_inputs());
    } else {
        inputs.extend(upscale_to_inputs());
    }
    kind(name, inputs, vec![("latent", p.latent)])
}

/// Upscale image (`by`: Upscale image by), every family's.
fn upscale_image_node(name: &'static str, by: bool) -> Kind {
    let mut inputs = vec![("image", wire(PORT_IMAGE))];
    if by {
        inputs.extend(upscale_by_inputs());
    } else {
        inputs.extend(upscale_to_inputs());
    }
    kind(name, inputs, vec![("image", PORT_IMAGE)])
}

/// A latent family's VAE nodes, named `names`: Load VAE and Decode.
fn vae_nodes(names: [&'static str; 2], p: &Ports) -> Vec<Kind> {
    vec![
        kind(names[0], vec![("file", Spec::Text)], vec![("vae", p.vae)]),
        kind(
            names[1],
            vec![("vae", wire(p.vae)), ("latent", wire(p.latent))],
            vec![("image", PORT_IMAGE)],
        ),
    ]
}

/// A video family's own nodes, named `names`: Empty video latent, Encode video prompt and Decode video, whose sound's
/// VAE comes in by `audio_vae`.
fn video_nodes(names: [&'static str; 3], p: &Ports, audio_vae: u32) -> Vec<Kind> {
    let optional = |port| Spec::Wire { port, required: false };
    vec![
        // (sides in pixels; the length in hundredths of a second, taken up to the model's own number of frames)
        kind(
            names[0],
            vec![
                ("width", Spec::Num { lo: 256, hi: 4096 }),
                ("height", Spec::Num { lo: 256, hi: 4096 }),
                ("seconds", Spec::Num { lo: 1, hi: 3000 }),
            ],
            vec![("latent", p.latent)],
        ),
        kind(
            names[1],
            vec![
                ("text_encoder", wire(p.text_encoder)),
                ("prompt", Spec::Text),
                ("prompt_text", text_wire()),
                // (the video's size and length, and its VAE: for the frames held)
                ("latent", optional(p.latent)),
                ("vae", optional(p.vae)),
                ("first_frame", optional(PORT_IMAGE)),
                ("last_frame", optional(PORT_IMAGE)),
            ],
            vec![("conditioning", p.conditioning)],
        ),
        kind(
            names[2],
            vec![
                ("vae", wire(p.vae)),
                ("latent", wire(p.latent)),
                ("audio_vae", optional(audio_vae)),
            ],
            vec![("video", PORT_VIDEO)],
        ),
    ]
}

/// Encode H3 references' pictures, in the order the prompt counts them.
pub const H3_REFERENCES: [&str; 9] = [
    "image", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7", "image_8", "image_9",
];

/// Encode H3 references' sounds, in the order the prompt counts them.
pub const H3_SOUNDS: [&str; 3] = ["audio", "audio_2", "audio_3"];

/// Encode H3 references' clips, in the order the prompt counts them.
pub const H3_VIDEOS: [&str; 3] = ["video", "video_2", "video_3"];

/// Encode H3 references: a video's prompt with the pictures, clips and sounds it names, for MiniMax-H3's ref2va model.
fn h3_references_node() -> Kind {
    let p = &H3V_PORTS;
    let mut inputs = vec![
        ("text_encoder", wire(p.text_encoder)),
        ("prompt", Spec::Text),
        ("prompt_text", text_wire()),
        // (the video's size, which the pictures' follows)
        ("latent", wire(p.latent)),
        ("vae", wire(p.vae)),
        ("image_size", Spec::Enum { n: 2 }),
    ];
    let optional = |port| Spec::Wire { port, required: false };
    inputs.extend(H3_REFERENCES.iter().map(|name| (*name, optional(PORT_IMAGE))));
    inputs.push(("audio_vae", optional(PORT_H3_AUDIO_VAE)));
    inputs.extend(H3_SOUNDS.iter().map(|name| (*name, optional(PORT_AUDIO))));
    inputs.extend(H3_VIDEOS.iter().map(|name| (*name, optional(PORT_VIDEO))));
    kind("EncodeH3References", inputs, vec![("conditioning", p.conditioning)])
}

/// A Load latent upscaler, named `name`, giving `port`.
fn latent_upscaler_loader(name: &'static str, port: u32) -> Kind {
    kind(name, vec![("file", Spec::Text)], vec![("latent_upscaler", port)])
}

/// A video family's Frame guide and Upscale video latent, named `names`; its latent upscaler's port is `upscaler`.
fn guide_nodes(names: [&'static str; 2], p: &Ports, upscaler: u32) -> Vec<Kind> {
    vec![
        // (the frame counted from the first, or with a negative number from the end)
        kind(
            names[0],
            vec![
                ("conditioning", wire(p.conditioning)),
                ("latent", wire(p.latent)),
                ("vae", wire(p.vae)),
                ("image", wire(PORT_IMAGE)),
                ("frame", Spec::Num { lo: -9999, hi: 9999 }),
            ],
            vec![("conditioning", p.conditioning)],
        ),
        kind(
            names[1],
            vec![
                ("latent_upscaler", wire(upscaler)),
                ("latent", wire(p.latent)),
                ("vae", wire(p.vae)),
            ],
            vec![("latent", p.latent)],
        ),
    ]
}

/// Adds what holds a clip to a Frame guide.
fn or_a_clip(guide: &mut Kind) {
    let port = PORT_VIDEO;
    guide.inputs.push(("video", Spec::Wire { port, required: false }));
}

/// Makes the image of a Frame guide optional, and adds what holds a sound: the sound, and the audio VAE of `port`.
fn or_a_sound(guide: &mut Kind, port: u32) {
    let optional = |port| Spec::Wire { port, required: false };
    for (name, spec) in &mut guide.inputs {
        if *name == "image" {
            *spec = optional(PORT_IMAGE);
        }
    }
    guide
        .inputs
        .extend([("audio", optional(PORT_AUDIO)), ("audio_vae", optional(port))]);
}

/// The catalog, in the order the core sees it (a node's type is its position here) and frontends list it: by
/// palette category, in the order a workflow uses them (`palette_rank`), a generic node's resolved types after it.
pub fn catalog() -> Vec<Kind> {
    let mut v = model_nodes(
        [
            "LoadDiffusionModel",
            "LoadTextEncoder",
            "EncodeText",
            "EmptyLatent",
            "Sample",
        ],
        &ANY_PORTS,
        Settings::Shared,
    );
    v.extend(vae_nodes(["LoadVAE", "Decode"], &ANY_PORTS));
    v.push(edit_node("EncodeEdit", &ANY_PORTS));
    v.push(encode_image_node("EncodeImage", &ANY_PORTS));
    v.push(lora_node("Lora", PORT_ANY_DIFFUSION));
    v.extend(own());
    use crate::formats::{FLUX1, FLUX2, KLEIN, KLEIN4, KREA2, MINIMAX, MOSS, QI21, QWEN3_4B, QWEN35_LM, WAN21, ZIMAGE};
    let r = resolved_as;
    // a family's model nodes' names, in model_nodes' order ("" for a text encoder loader of a family of its own)
    let model = |f: &str, own_text_encoder: bool| {
        [
            r("LoadDiffusionModel", f),
            if own_text_encoder { r("LoadTextEncoder", f) } else { "" },
            r("EncodeText", f),
            r("EmptyLatent", f),
            r("Sample", f),
        ]
    };
    let vae = |f: &str| [r("LoadVAE", f), r("Decode", f)];
    v.extend(model_nodes(model(MINIMAX, true), &MINIMAX_PORTS, Settings::Shared));
    v.extend(vae_nodes(vae(MINIMAX), &MINIMAX_PORTS));
    v.extend(model_nodes(model(MOSS, true), &MOSS_PORTS, Settings::Moss));
    v.extend(vae_nodes(vae(FLUX2), &MOSS_PORTS));
    v.extend(model_nodes(model(KLEIN, true), &KLEIN_PORTS, Settings::Guided));
    v.push(edit_node(r("EncodeEdit", MOSS), &MOSS_PORTS));
    v.push(edit_node(r("EncodeEdit", KLEIN), &KLEIN_PORTS));
    v.push(encode_image_node(r("EncodeImage", FLUX2), &MOSS_PORTS));
    v.extend(model_nodes(model(KLEIN4, false), &KLEIN4_PORTS, Settings::Guided));
    v.push(edit_node(r("EncodeEdit", KLEIN4), &KLEIN4_PORTS));
    v.push(text_encoder_loader(
        r("LoadTextEncoder", QWEN3_4B),
        PORT_QWEN3_4B_TEXT_ENCODER,
    ));
    v.extend(model_nodes(model(ZIMAGE, false), &ZIMAGE_PORTS, Settings::Guided));
    v.extend(vae_nodes(vae(FLUX1), &ZIMAGE_PORTS));
    v.push(encode_image_node(r("EncodeImage", FLUX1), &ZIMAGE_PORTS));
    // (LoRA: the families whose diffusion models take one)
    for (f, p) in [
        (MOSS, PORT_MOSS_DIFFUSION),
        (KLEIN, PORT_KLEIN_DIFFUSION),
        (KLEIN4, PORT_KLEIN4_DIFFUSION),
        (ZIMAGE, PORT_ZIMAGE_DIFFUSION),
    ] {
        v.push(lora_node(r("Lora", f), p));
    }
    // (Attention: every family's diffusion model; after the rest, so their types keep their places)
    v.push(attention_node("Attention", PORT_ANY_DIFFUSION));
    for (f, p) in [
        (MINIMAX, PORT_DIFFUSION),
        (MOSS, PORT_MOSS_DIFFUSION),
        (KLEIN, PORT_KLEIN_DIFFUSION),
        (KLEIN4, PORT_KLEIN4_DIFFUSION),
        (ZIMAGE, PORT_ZIMAGE_DIFFUSION),
    ] {
        v.push(attention_node(r("Attention", f), p));
    }
    // (text: a language model's loader and the text nodes; after the rest, so their types keep their places)
    v.push(text_encoder_loader(
        r("LoadTextEncoder", QWEN35_LM),
        PORT_LANGUAGE_MODEL,
    ));
    v.extend(text_nodes());
    // (Krea 2 and Wan 2.1's latents: after the rest, so their types keep their places)
    v.extend(model_nodes(model(KREA2, true), &KREA2_PORTS, Settings::Guided));
    v.extend(vae_nodes(vae(WAN21), &KREA2_PORTS));
    v.push(attention_node(r("Attention", KREA2), PORT_KREA2_DIFFUSION));
    v.push(lora_node(r("Lora", KREA2), PORT_KREA2_DIFFUSION));
    v.push(edit_node(r("EncodeEdit", KREA2), &KREA2_PORTS));
    // (Qwen-Image 2.1 and its latents: after the rest, so their types keep their places)
    v.extend(model_nodes(model(QI21, true), &QI21_PORTS, Settings::Guided));
    v.extend(vae_nodes(vae(QI21), &QI21_PORTS));
    v.push(attention_node(r("Attention", QI21), PORT_QI21_DIFFUSION));
    v.push(edit_node(r("EncodeEdit", QI21), &QI21_PORTS));
    v.push(lora_node(r("Lora", QI21), PORT_QI21_DIFFUSION));
    // (the tiled Decode and Encode image: after the rest, so their types keep their places)
    v.push(decode_tiled_node("DecodeTiled", &ANY_PORTS));
    v.push(encode_image_tiled_node("EncodeImageTiled", &ANY_PORTS));
    for (f, p) in [
        (MINIMAX, &MINIMAX_PORTS),
        (FLUX2, &MOSS_PORTS),
        (FLUX1, &ZIMAGE_PORTS),
        (WAN21, &KREA2_PORTS),
        (QI21, &QI21_PORTS),
    ] {
        v.push(decode_tiled_node(r("DecodeTiled", f), p));
    }
    for (f, p) in [(FLUX2, &MOSS_PORTS), (FLUX1, &ZIMAGE_PORTS)] {
        v.push(encode_image_tiled_node(r("EncodeImageTiled", f), p));
    }
    // (inpainting: after the rest, so their types keep their places)
    v.push(noise_mask_node("SetLatentNoiseMask", &ANY_PORTS));
    v.push(encode_image_inpaint_node("EncodeImageInpaint", &ANY_PORTS));
    for (f, p) in [(FLUX2, &MOSS_PORTS), (FLUX1, &ZIMAGE_PORTS)] {
        v.push(noise_mask_node(r("SetLatentNoiseMask", f), p));
        v.push(encode_image_inpaint_node(r("EncodeImageInpaint", f), p));
    }
    // (Encode image and inpainting for Krea 2's and Qwen-Image 2.1's latents: after the rest, so their types keep
    // their places)
    for (f, p) in [(WAN21, &KREA2_PORTS), (QI21, &QI21_PORTS)] {
        v.push(encode_image_node(r("EncodeImage", f), p));
        v.push(encode_image_tiled_node(r("EncodeImageTiled", f), p));
        v.push(noise_mask_node(r("SetLatentNoiseMask", f), p));
        v.push(encode_image_inpaint_node(r("EncodeImageInpaint", f), p));
    }
    // (scaling: after the rest, so their types keep their places)
    v.push(upscale_image_node("UpscaleImage", false));
    v.push(upscale_image_node("UpscaleImageBy", true));
    v.push(upscale_latent_node("UpscaleLatent", &ANY_PORTS, false));
    v.push(upscale_latent_node("UpscaleLatentBy", &ANY_PORTS, true));
    for (f, p) in [
        (FLUX2, &MOSS_PORTS),
        (FLUX1, &ZIMAGE_PORTS),
        (WAN21, &KREA2_PORTS),
        (QI21, &QI21_PORTS),
    ] {
        v.push(upscale_latent_node(r("UpscaleLatent", f), p, false));
        v.push(upscale_latent_node(r("UpscaleLatentBy", f), p, true));
    }
    // (SeedVR2: after the rest, so their types keep their places)
    v.extend(seedvr2_nodes());
    // (Ideogram 4.6, on FLUX.2's latents: after the rest, so their types keep their places)
    use crate::formats::IDEOGRAM;
    v.extend(model_nodes(model(IDEOGRAM, true), &IDEOGRAM_PORTS, Settings::Guided));
    v.push(attention_node(r("Attention", IDEOGRAM), PORT_IDEOGRAM_DIFFUSION));
    v.push(edit_node(r("EncodeEdit", IDEOGRAM), &IDEOGRAM_PORTS));
    v.push(kind(
        "IdeogramMagicPrompt",
        vec![
            ("text_encoder", wire(PORT_IDEOGRAM_TEXT_ENCODER)),
            ("lora", Spec::Text),
            ("prompt", Spec::Text),
            ("seed", Spec::Num { lo: 0, hi: SEED_MAX }),
            ("max_tokens", Spec::Num { lo: 1, hi: 8192 }),
            ("prompt_text", text_wire()),
            // (its size's aspect ratio: the latent the caption is for)
            (
                "latent",
                Spec::Wire {
                    port: PORT_MOSS_LATENT,
                    required: false,
                },
            ),
            // (an edit's reference pictures, the first the one edited)
            (
                "image",
                Spec::Wire {
                    port: PORT_IMAGE,
                    required: false,
                },
            ),
            (
                "image_2",
                Spec::Wire {
                    port: PORT_IMAGE,
                    required: false,
                },
            ),
            (
                "image_3",
                Spec::Wire {
                    port: PORT_IMAGE,
                    required: false,
                },
            ),
        ],
        vec![("caption", PORT_TEXT), ("brief", PORT_TEXT)],
    ));
    // (its LoRA node: after the rest, so their types keep their places)
    v.push(lora_node(r("Lora", IDEOGRAM), PORT_IDEOGRAM_DIFFUSION));
    // (Preserve unchanged: after the rest, so their types keep their places) an edit with the pixels it did not
    // change put back from the picture edited; the threshold and blur in hundredths, the feather in pixels
    v.push(kind(
        "PreserveUnchanged",
        vec![
            ("image", wire(PORT_IMAGE)),
            ("reference", wire(PORT_IMAGE)),
            (
                "mask",
                Spec::Wire {
                    port: PORT_MASK,
                    required: false,
                },
            ),
            ("change_threshold", Spec::Num { lo: 0, hi: 25500 }),
            ("blur", Spec::Num { lo: 0, hi: 6400 }),
            ("feather", Spec::Num { lo: 0, hi: 512 }),
            ("shade_match", Spec::Enum { n: 2 }),
        ],
        vec![("image", PORT_IMAGE)],
    ));
    // (video: after the rest, so their types keep their places)
    use crate::formats::{MINIMAX_AUDIO, MINIMAX_VIDEO};
    let video = |f: &str| [r("EmptyVideoLatent", f), r("EncodeVideo", f), r("DecodeVideo", f)];
    v.extend(video_nodes(
        ["EmptyVideoLatent", "EncodeVideo", "DecodeVideo"],
        &ANY_PORTS,
        PORT_ANY_VAE,
    ));
    v.extend(model_nodes(
        [
            r("LoadDiffusionModel", MINIMAX_VIDEO),
            "",
            "",
            "",
            r("Sample", MINIMAX_VIDEO),
        ],
        &H3V_PORTS,
        Settings::Guided,
    ));
    v.push(attention_node(r("Attention", MINIMAX_VIDEO), PORT_H3V_DIFFUSION));
    v.push(lora_node(r("Lora", MINIMAX_VIDEO), PORT_H3V_DIFFUSION));
    v.extend(video_nodes(video(MINIMAX_VIDEO), &H3V_PORTS, PORT_H3_AUDIO_VAE));
    for (f, p) in [(MINIMAX_VIDEO, PORT_H3V_VAE), (MINIMAX_AUDIO, PORT_H3_AUDIO_VAE)] {
        v.push(kind(r("LoadVAE", f), vec![("file", Spec::Text)], vec![("vae", p)]));
    }
    // (LTX-2.5, and the nodes it brings: after the rest, so their types keep their places)
    use crate::formats::{LTX, LTX_AUDIO};
    v.extend(guide_nodes(
        ["FrameGuide", "UpscaleVideoLatent"],
        &ANY_PORTS,
        PORT_ANY_LATENT_UPSCALER,
    ));
    v.push(latent_upscaler_loader("LoadLatentUpscaler", PORT_ANY_LATENT_UPSCALER));
    v.extend(model_nodes(
        [
            r("LoadDiffusionModel", LTX),
            r("LoadTextEncoder", LTX),
            "",
            "",
            r("Sample", LTX),
        ],
        &LTX_PORTS,
        Settings::Sound,
    ));
    v.push(attention_node(r("Attention", LTX), PORT_LTX_DIFFUSION));
    v.push(lora_node(r("Lora", LTX), PORT_LTX_DIFFUSION));
    let mut own = video_nodes(video(LTX), &LTX_PORTS, PORT_LTX_AUDIO_VAE);
    // (its frame rate is the workflow's to choose, and how much of the frames held is kept)
    own[0].inputs.push(("fps", Spec::Num { lo: 1, hi: 120 }));
    own[1].inputs.push(("strength", Spec::Num { lo: 0, hi: 100 }));
    let names = [r("FrameGuide", LTX), r("UpscaleVideoLatent", LTX)];
    let mut guides = guide_nodes(names, &LTX_PORTS, PORT_LTX_LATENT_UPSCALER);
    // (in hundredths, as Encode video prompt's)
    guides[0].inputs.push(("strength", Spec::Num { lo: 0, hi: 100 }));
    or_a_clip(&mut guides[0]);
    or_a_sound(&mut guides[0], PORT_LTX_AUDIO_VAE);
    own.extend(guides);
    v.extend(own);
    v.push(latent_upscaler_loader(
        r("LoadLatentUpscaler", LTX),
        PORT_LTX_LATENT_UPSCALER,
    ));
    for (f, p) in [(LTX, PORT_LTX_VAE), (LTX_AUDIO, PORT_LTX_AUDIO_VAE)] {
        v.push(kind(r("LoadVAE", f), vec![("file", Spec::Text)], vec![("vae", p)]));
    }
    // (MiniMax-H3's references: after the rest, so their types keep their places)
    v.push(h3_references_node());
    // (a sound file under the input folder)
    v.push(kind(
        "LoadAudio",
        vec![("sound", Spec::Text)],
        vec![("audio", PORT_AUDIO)],
    ));
    // (a video file under the input folder; the start and length in tenths of a second, 0 its whole length)
    v.push(kind(
        "LoadVideo",
        vec![
            ("video", Spec::Text),
            ("start", Spec::Num { lo: 0, hi: 360_000 }),
            ("length", Spec::Num { lo: 0, hi: 36_000 }),
            ("sound", Spec::Enum { n: 2 }),
        ],
        vec![("video", PORT_VIDEO)],
    ));
    // (LTX-2.5's duration model, its file on the node; the lengths in hundredths of a second)
    v.push(kind(
        "SuggestLength",
        vec![
            ("diffusion_model", wire(PORT_LTX_DIFFUSION)),
            ("conditioning", wire(PORT_LTX_CONDITIONING)),
            ("latent", wire(PORT_LTX_LATENT)),
            ("file", Spec::Text),
            ("shortest", Spec::Num { lo: 10, hi: 12_000 }),
            ("longest", Spec::Num { lo: 10, hi: 12_000 }),
        ],
        vec![("latent", PORT_LTX_LATENT)],
    ));
    // (cropping and padding a picture, in pixels, with a mask of it or without; and saving a sound or a text: after the
    // rest, so their types keep their places)
    let optional = |port| Spec::Wire { port, required: false };
    let masked = |name, sizes: &[(&'static str, i64)]| {
        let mut inputs = vec![("image", wire(PORT_IMAGE)), ("mask", optional(PORT_MASK))];
        inputs.extend(sizes.iter().map(|(n, hi)| (*n, Spec::Num { lo: 0, hi: *hi })));
        kind(name, inputs, vec![("image", PORT_IMAGE), ("mask", PORT_MASK)])
    };
    const MOST: i64 = crate::edges::MOST_SIDE as i64;
    v.push(masked(
        "CropImage",
        &[("x", MOST), ("y", MOST), ("width", MOST), ("height", MOST)],
    ));
    v.push(masked(
        "PadImage",
        &[
            ("left", MOST),
            ("top", MOST),
            ("right", MOST),
            ("bottom", MOST),
            ("feather", 1024),
        ],
    ));
    v.push(kind(
        "GetVideoAudio",
        vec![("video", wire(PORT_VIDEO))],
        vec![("audio", PORT_AUDIO)],
    ));
    let output = |k: Kind| Kind { output: true, ..k };
    v.push(output(kind(
        "SaveAudio",
        vec![
            ("audio", wire(PORT_AUDIO)),
            ("filename_prefix", Spec::Text),
            ("format", Spec::Enum { n: 2 }),
        ],
        vec![],
    )));
    v.push(output(kind(
        "SaveText",
        vec![("text", wire(PORT_TEXT)), ("filename_prefix", Spec::Text)],
        vec![],
    )));
    // (MiniMax-H3's latent upscaler, which takes the size to go to)
    v.push(latent_upscaler_loader(
        r("LoadLatentUpscaler", MINIMAX_VIDEO),
        PORT_H3_LATENT_UPSCALER,
    ));
    v.push(kind(
        r("UpscaleVideoLatent", MINIMAX_VIDEO),
        vec![
            ("latent_upscaler", wire(PORT_H3_LATENT_UPSCALER)),
            ("latent", wire(PORT_H3V_LATENT)),
            // (not read: the generic node's, so that one wired for another model is no mistake)
            (
                "vae",
                Spec::Wire {
                    port: PORT_H3V_VAE,
                    required: false,
                },
            ),
            ("width", Spec::Num { lo: 32, hi: 16384 }),
            ("height", Spec::Num { lo: 32, hi: 16384 }),
        ],
        vec![("latent", PORT_H3V_LATENT)],
    ));
    // (its Frame guide: the other of the two nodes has a kind of its own, above)
    let names = [r("FrameGuide", MINIMAX_VIDEO), ""];
    let mut guide = guide_nodes(names, &H3V_PORTS, PORT_H3_LATENT_UPSCALER).swap_remove(0);
    or_a_clip(&mut guide);
    or_a_sound(&mut guide, PORT_H3_AUDIO_VAE);
    v.push(guide);
    // (the palette's order, as the catalogue lists it: a stable sort, so a generic node's resolved types stay after
    // it, in their own order)
    v.sort_by_key(|k| palette_rank(k.name));
    v
}

/// SeedVR2's nodes: its diffusion model's loader and Sample (no text encoder or Empty latent: the model carries its
/// text, and the latent is the picture's), its VAE's nodes, its conditioning, Attention, and the picture's pre- and
/// post-processing (generic: they take pictures).
fn seedvr2_nodes() -> Vec<Kind> {
    use crate::formats::SEEDVR2;
    let (r, p) = (resolved_as, &SEEDVR2_PORTS);
    let mut v = model_nodes(
        [r("LoadDiffusionModel", SEEDVR2), "", "", "", r("Sample", SEEDVR2)],
        p,
        Settings::Guided,
    );
    v.extend(vae_nodes([r("LoadVAE", SEEDVR2), r("Decode", SEEDVR2)], p));
    v.push(decode_tiled_node(r("DecodeTiled", SEEDVR2), p));
    v.push(encode_image_node(r("EncodeImage", SEEDVR2), p));
    v.push(encode_image_tiled_node(r("EncodeImageTiled", SEEDVR2), p));
    v.push(attention_node(r("Attention", SEEDVR2), p.diffusion));
    v.push(kind(
        "SeedVR2Conditioning",
        vec![("diffusion_model", wire(p.diffusion)), ("latent", wire(p.latent))],
        vec![("positive", p.conditioning), ("negative", p.conditioning)],
    ));
    // the picture padded by reflection to multiples of 16, its alpha left out
    v.push(kind(
        "SeedVR2Preprocess",
        vec![("image", wire(PORT_IMAGE))],
        vec![("image", PORT_IMAGE)],
    ));
    // the decoded picture cut to the picture before padding, its colours corrected towards it (color::METHODS), its
    // alpha put back, cut to even sides
    v.push(kind(
        "SeedVR2PostProcess",
        vec![
            ("image", wire(PORT_IMAGE)),
            ("original_image", wire(PORT_IMAGE)),
            (
                "color_correction",
                Spec::Enum {
                    n: crate::models::seedvr2::color::METHODS.len() as u32,
                },
            ),
        ],
        vec![("image", PORT_IMAGE)],
    ));
    v
}

/// An optional text wire.
fn text_wire() -> Spec {
    Spec::Wire {
        port: PORT_TEXT,
        required: false,
    }
}

/// Generate text, and the nodes that pass text along: Replace text, Read JSON field, Show text. A text input that has
/// a wire twin (`<name>_text`) takes the wired text instead of its own while one is wired.
fn text_nodes() -> Vec<Kind> {
    vec![
        kind(
            "GenerateText",
            vec![
                ("language_model", wire(PORT_LANGUAGE_MODEL)),
                ("prompt", Spec::Text),
                ("system", Spec::Text),
                ("thinking", Spec::Enum { n: 2 }),
                ("max_tokens", Spec::Num { lo: 1, hi: 32768 }),
                ("sampling", Spec::Enum { n: 2 }),
                // temperature and the filters in hundredths
                ("temperature", Spec::Num { lo: 1, hi: 200 }),
                ("top_k", Spec::Num { lo: 0, hi: 1000 }),
                ("top_p", Spec::Num { lo: 0, hi: 100 }),
                ("min_p", Spec::Num { lo: 0, hi: 100 }),
                ("presence_penalty", Spec::Num { lo: 0, hi: 500 }),
                ("seed", Spec::Num { lo: 0, hi: SEED_MAX }),
                ("answer", Spec::Enum { n: 2 }),
                // (an answer that breaks its line starts again with the next seed)
                ("restart", Spec::Enum { n: 2 }),
                ("prompt_text", text_wire()),
                ("system_text", text_wire()),
                // (pictures it sees, before the prompt: a model with a vision tower, Qwen3.5's)
                (
                    "image",
                    Spec::Wire {
                        port: PORT_IMAGE,
                        required: false,
                    },
                ),
                (
                    "image_2",
                    Spec::Wire {
                        port: PORT_IMAGE,
                        required: false,
                    },
                ),
                (
                    "image_3",
                    Spec::Wire {
                        port: PORT_IMAGE,
                        required: false,
                    },
                ),
            ],
            vec![("text", PORT_TEXT), ("thinking", PORT_TEXT)],
        ),
        kind(
            "ReplaceText",
            vec![
                ("text", Spec::Text),
                ("find", Spec::Text),
                ("replace", Spec::Text),
                ("text_text", text_wire()),
                ("replace_text", text_wire()),
            ],
            vec![("text", PORT_TEXT)],
        ),
        kind(
            "JsonField",
            vec![("json", wire(PORT_TEXT)), ("key", Spec::Text)],
            vec![("text", PORT_TEXT)],
        ),
        Kind {
            name: "ShowText",
            inputs: vec![("text", wire(PORT_TEXT))],
            outputs: vec![],
            output: true,
            volatile: false,
        },
    ]
}

/// The nodes of one family only (MOSS-Image's control and LoRA), and the image and video nodes every family shares.
fn own() -> Vec<Kind> {
    vec![
        Kind {
            name: "LoadImage",
            // a PNG file under the input folder
            inputs: vec![("image", Spec::Text)],
            // (its mask: from the picture's alpha, 1 where transparent)
            outputs: vec![("image", PORT_IMAGE), ("mask", PORT_MASK)],
            output: false,
            volatile: false,
        },
        Kind {
            name: "ControlMOSS",
            // colour/depth control for a model with the control LoRA: maps at the output size; strength in hundredths
            // (100 is the trained strength); start and end in thousandths of sampling
            inputs: vec![
                ("positive", wire(PORT_MOSS_CONDITIONING)),
                ("negative", wire(PORT_MOSS_CONDITIONING)),
                ("vae", wire(PORT_FLUX2_VAE)),
                (
                    "color_map",
                    Spec::Wire {
                        port: PORT_IMAGE,
                        required: false,
                    },
                ),
                (
                    "depth_map",
                    Spec::Wire {
                        port: PORT_IMAGE,
                        required: false,
                    },
                ),
                ("strength", Spec::Num { lo: 0, hi: 1000 }),
                ("start", Spec::Num { lo: 0, hi: 1000 }),
                ("end", Spec::Num { lo: 0, hi: 1000 }),
            ],
            outputs: vec![
                ("positive", PORT_MOSS_CONDITIONING),
                ("negative", PORT_MOSS_CONDITIONING),
            ],
            output: false,
            volatile: false,
        },
        Kind {
            name: "SaveImage",
            inputs: vec![
                ("image", wire(PORT_IMAGE)),
                ("filename_prefix", Spec::Text),
                ("format", Spec::Enum { n: 4 }),
            ],
            outputs: vec![],
            output: true,
            volatile: false,
        },
        Kind {
            name: "CompareImages",
            inputs: vec![("image_a", wire(PORT_IMAGE)), ("image_b", wire(PORT_IMAGE))],
            outputs: vec![],
            output: true,
            volatile: false,
        },
        Kind {
            name: "GetVideoFrame",
            // (from the end when negative: -1 is the last)
            inputs: vec![
                ("video", wire(PORT_VIDEO)),
                (
                    "frame",
                    Spec::Num {
                        lo: -100_000,
                        hi: 100_000,
                    },
                ),
            ],
            outputs: vec![("image", PORT_IMAGE)],
            output: false,
            volatile: false,
        },
        Kind {
            name: "SaveVideo",
            inputs: vec![
                ("video", wire(PORT_VIDEO)),
                ("filename_prefix", Spec::Text),
                (
                    "quality",
                    Spec::Enum {
                        n: crate::video::QUALITIES.len() as u32,
                    },
                ),
            ],
            outputs: vec![],
            output: true,
            volatile: false,
        },
    ]
}

// ---- how frontends show the catalog (protocol 1's hints) ----

use pixelago_protocol::{Input, InputUi};

/// A node type's title, palette category and description: a resolved type's are its generic node's, with its
/// family's description where it says more.
pub fn type_ui(name: &str) -> (&'static str, &'static str, &'static str) {
    let (title, category, generic_help) = match generic(name) {
        "LoadDiffusionModel" => (
            "Load diffusion model",
            "Models",
            "The model that turns noise into an image or a video. Wire it into Sample, or through a LoRA or Attention first.",
        ),
        "LoadTextEncoder" => (
            "Load text encoder",
            "Models",
            "A text encoder from the models folder; its family is read from the file.",
        ),
        "LoadVAE" => (
            "Load VAE",
            "Models",
            "A VAE from the models folder; its family is read from the file.",
        ),
        "EncodeText" => (
            "Encode text",
            "Conditioning",
            "A prompt as conditioning, for the text encoder's model.",
        ),
        "EmptyLatent" => (
            "Empty latent",
            "Sampling",
            "The image's size, for the model of the sampler it feeds.",
        ),
        "Sample" => (
            "Sample",
            "Sampling",
            "Noise to a latent image or video, guided by the prompt; its settings follow the model wired in.",
        ),
        "EncodeVideo" => (
            "Encode video prompt",
            "Conditioning",
            "A video's prompt as conditioning, for the text encoder's model. Describe what happens and what is heard. It can take the image the video starts from, the one it ends on, or both.",
        ),
        "EncodeH3References" => (
            "Encode H3 references",
            "Conditioning",
            "A video's prompt with up to nine images, three clips and three sounds it refers to: a person, a thing, a place, a movement or a style to keep, a voice or music. Name each in the prompt by its number, such as <Picture 1>, <Video 1> or <Audio 1>. For MiniMax-H3's ref2va model.",
        ),
        "EmptyVideoLatent" => (
            "Empty video latent",
            "Sampling",
            "The video's size and length, for the model of the sampler it feeds.",
        ),
        "SuggestLength" => (
            "Suggest video length",
            "Sampling",
            "An empty latent video as long as the prompt's video would naturally be (LTX-2.5), at the size and frame rate of the one wired in. It reads the prompt and makes no video. Wire its latent into Sample in place of the one it takes. To hold a last frame, use a Frame guide after this node, as the frame's place depends on the length.",
        ),
        "FrameGuide" => (
            "Frame guide",
            "Conditioning",
            "Holds an image at a frame of the video. Put it before a second pass to hold a frame at the new size: a frame held there before, or at another size, gives way to it.",
        ),
        "UpscaleVideoLatent" => (
            "Upscale video latent",
            "Sampling",
            "A latent video at a larger size, for a second pass of Sample. Its sound goes through unchanged.",
        ),
        "LoadLatentUpscaler" => (
            "Load latent upscaler",
            "Models",
            "A latent upscaler from the models folder; its family is read from the file.",
        ),
        "DecodeVideo" => (
            "Decode video",
            "Video",
            "A latent video to frames, with the video VAE, and its sound with the audio VAE. Without an audio VAE the video is silent.",
        ),
        "Decode" => (
            "Decode",
            "Image",
            "A latent image to pixels, with the VAE. An image too large for the GPU's memory is decoded a tile at a time.",
        ),
        "DecodeTiled" => (
            "Decode (tiled)",
            "Image",
            "Decode a tile at a time, with the tiles chosen here. Smaller tiles need less memory and leave more visible seams. Decode tiles by itself when it has to.",
        ),
        "EncodeImageTiled" => (
            "Encode image (tiled)",
            "Image",
            "Encode image a tile at a time, with the tiles chosen here. Smaller tiles need less memory and leave more visible seams. Encode image tiles by itself when it has to.",
        ),
        "UpscaleImage" => (
            "Upscale image",
            "Upscale",
            "An image scaled to a width and height (0 keeps the aspect ratio from the other side), stretched or cut to the new shape at the centre. Lanczos is sharpest for enlarging, area for shrinking.",
        ),
        "UpscaleImageBy" => (
            "Upscale image by",
            "Upscale",
            "An image scaled by a factor. For a sharper large image, encode the result and sample it again with denoise about 0.5 (hires fix).",
        ),
        "UpscaleLatent" => (
            "Upscale latent",
            "Sampling",
            "A latent scaled to an image's width and height (0 keeps the aspect ratio), stretched or cut to the new shape at the centre; sample it again with denoise about 0.5 to fill in the detail (hires fix).",
        ),
        "UpscaleLatentBy" => (
            "Upscale latent by",
            "Sampling",
            "A latent scaled by a factor; sample it again with denoise about 0.5 to fill in the detail (hires fix). A latent's mask goes with it.",
        ),
        "SetLatentNoiseMask" => (
            "Set latent noise mask",
            "Sampling",
            "Puts a mask on a latent: Sample then repaints only under the mask and keeps the rest of the latent. Use it with Encode image to inpaint while keeping the image's own pixels as the start.",
        ),
        "EncodeImageInpaint" => (
            "Encode image for inpaint",
            "Image",
            "An image to a latent for inpainting: the pixels under the mask are greyed out first, and the mask goes with the latent so Sample repaints only there. Paint the mask on the Load image node. Keep denoise at 1.",
        ),
        "EncodeImage" => (
            "Encode image",
            "Image",
            "An image to a latent with the VAE, for image to image: wire it into Sample's latent and set denoise below 1.",
        ),
        "EncodeEdit" => (
            "Encode edit",
            "Conditioning",
            "An edit instruction with one to three reference images, for the text encoder's model; use it for the negative prompt too, with the same images.",
        ),
        "SeedVR2Conditioning" => (
            "SeedVR2 conditioning",
            "Conditioning",
            "The encoded image as SeedVR2's conditioning, with the text its model carries: positive and negative, for Sample.",
        ),
        "SeedVR2Preprocess" => (
            "SeedVR2 pre-process",
            "Upscale",
            "Pads an image by reflection to multiples of 16 for SeedVR2 (its transparency is left out: SeedVR2 post-process puts it back). Scale the image to the size wanted first.",
        ),
        "SeedVR2PostProcess" => (
            "SeedVR2 post-process",
            "Upscale",
            "Cuts SeedVR2's decoded image back to its size before padding, matches its colours to the original's and puts back its transparency.",
        ),
        "ControlMOSS" => (
            "Colour/depth control",
            "Conditioning",
            "Colour and depth maps that steer the image (for the control LoRA).",
        ),
        "Lora" => (
            "LoRA",
            "Models",
            "A LoRA file applied to the diffusion model wired in, at a strength (MOSS-Image, FLUX.2 Klein, Z-Image, Krea 2, Qwen-Image 2.1, Ideogram 4.6).",
        ),
        "Attention" => (
            "Attention",
            "Models",
            "How the diffusion model wired in computes attention, trading a little exactness for speed. Without this node, each model uses its own default.",
        ),
        "GenerateText" => (
            "Generate text",
            "Text",
            "Text from a language model: its answer to a prompt (with a system prompt, and up to three images it sees, for a model with a vision tower: Qwen3.5's), and its thinking. MiniMax-H3-Image-PE expands a short request into a detailed caption; Qwen-Image 2.1's prompt expanders a request or an edit instruction.",
        ),
        "IdeogramMagicPrompt" => (
            "Magic prompt",
            "Text",
            "Rewrites a short request into the detailed caption Ideogram 4.6 reads, as its magic prompt does: the text encoder generates it with the magic-prompt LoRA (a brief first, then the caption). With images wired in, the request is an edit and the caption an edit instruction (for Encode edit). Wire its caption to the prompt.",
        ),
        "ReplaceText" => (
            "Replace text",
            "Text",
            "A text with every occurrence of one piece replaced by another (a request put into a prompt template).",
        ),
        "JsonField" => (
            "Read JSON field",
            "Text",
            "One field of a JSON object, as text (a generated answer's caption).",
        ),
        "ShowText" => ("Show text", "Text", "Shows a text when the workflow runs."),
        "SaveText" => (
            "Save text",
            "Text",
            "Writes a text to a .txt file in the output folder, and shows it.",
        ),
        "CropImage" => (
            "Crop image",
            "Image",
            "A part of an image, from x and y (its top left corner) on. A part that goes past the image's edge ends there. A mask wired in is cropped with it.",
        ),
        "PadImage" => (
            "Pad image",
            "Image",
            "An image with room around it, to extend the picture: the room is grey, and the mask marks it. Wire the image into Encode edit, with an editing model, and ask for the grey areas to be filled: that joins best. Or wire both into Encode image for inpaint, then Sample with denoise 1, which keeps the original but can leave a visible join.",
        ),
        "GetVideoAudio" => (
            "Get video audio",
            "Video",
            "The sound of a video, as Load audio gives a file's: to save it by itself, or to give it to another video.",
        ),
        "SaveAudio" => (
            "Save audio",
            "Video",
            "Writes a flac or wav to the output folder, with the workflow that made it inside.",
        ),
        "PreserveUnchanged" => (
            "Preserve unchanged",
            "Image",
            "Puts back the pixels an edit did not change, from the image edited, so the rest of the image doesn't drift over repeated edits. Wire the decoded edit and the image it edited. An edit that changes the whole image only slightly, such as a subtle restyle, can be partly undone: raise the threshold or leave this node out. An edit a little smaller or larger than the image, in the same shape, is first scaled back to its size; one of another shape passes through unchanged.",
        ),
        "LoadImage" => (
            "Load image",
            "Image",
            "An image from the input folder: PNG, JPEG, WebP, TIFF, QOI, GIF, BMP, TGA or PNM. Its mask is the image's transparent part, for inpainting: paint one with Paint mask.",
        ),
        "LoadAudio" => (
            "Load audio",
            "Video",
            "A sound from the input folder: a WAV, MP3, FLAC, Ogg Vorbis or M4A file, or the sound of an MP4 or MOV video.",
        ),
        "LoadVideo" => (
            "Load video",
            "Video",
            "A video from the input folder: an MP4 or MOV of H.264, H.265 (HEVC), VP9 or AV1, decoded on the graphics card. A phone's HDR video is brought to ordinary colours.",
        ),
        "SaveImage" => (
            "Save image",
            "Image",
            "Writes a png, webp, tiff or qoi to the output folder and shows it, with the workflow that made it inside (not in a qoi).",
        ),
        "CompareImages" => (
            "Compare images",
            "Image",
            "Shows two images on top of each other, A left of a line and B right of it: move the pointer over them to move the line. Nothing is saved.",
        ),
        "GetVideoFrame" => (
            "Get video frame",
            "Video",
            "One frame of a video as an image: the first is 0, and negative numbers count from the end, so -1 is the last. Wire the last frame into another video as its first to carry on from this one.",
        ),
        "SaveVideo" => (
            "Save video",
            "Video",
            "Writes an MP4 (H.264, with AAC sound if the video has any) to the output folder, with the workflow that made it inside. It is encoded on the graphics card.",
        ),
        _ => return ("", "", ""),
    };
    let help = match name {
        "EmptyLatent·MiniMax-H3" => "The image's size: square, sides a multiple of 256 (MiniMax-H3).",
        "EmptyLatent·MOSS-Image" => {
            "The image's size: sides a multiple of 16 (MOSS-Image); or an image's, wired in (for an edit)."
        }
        "EmptyLatent·FLUX.2 Klein" => {
            "The image's size: sides a multiple of 16 (FLUX.2 Klein); or an image's scaled to 1 megapixel, wired in (for an edit, as Encode edit scales it)."
        }
        "EmptyLatent·FLUX.2 Klein 4B" => {
            "The image's size: sides a multiple of 16 (FLUX.2 Klein 4B); or an image's scaled to 1 megapixel, wired in (for an edit, as Encode edit scales it)."
        }
        "LoadDiffusionModel·MiniMax-H3 Video" => {
            "MiniMax-H3's video model. A video from a prompt takes the fl2va file; Encode H3 references takes the ref2va file."
        }
        "EmptyVideoLatent·MiniMax-H3 Video" => {
            "The video's size and length: sides a multiple of 32, at 24 frames a second (MiniMax-H3). The length goes up to the next one the model makes, 0.7 seconds apart. It is trained on about 5 to 15 seconds."
        }
        "Sample·MiniMax-H3 Video" => {
            "Noise to a latent video and its sound (MiniMax-H3): 20 steps of res_multistep at CFG 1 with the simple scheduler."
        }
        "EmptyVideoLatent·LTX-2.5" => {
            "The video's size, length and frame rate: sides a multiple of 32 (LTX-2.5). The length goes up to the next one the model makes, 8 frames apart. For a second pass, start at half the size you want: Upscale video latent doubles it."
        }
        "EncodeVideo·LTX-2.5" => {
            "A video's prompt as conditioning (LTX-2.5). Describe what happens and what is heard. It can take the image the video starts from, the one it ends on, or both; the text encoder does not see them, so describe them too."
        }
        "FrameGuide·LTX-2.5" => {
            "Holds an image, a clip or a sound in the video from a frame on (LTX-2.5). A clip's last second held at frame 0 carries it on. The video is made to go with a sound, such as a voice that someone in it speaks with. The text encoder does not see or hear them, so describe them in the prompt too. Put it before a second pass to hold an image or a clip at the new size: what was held there before, or at another size, gives way to it. A sound stays held."
        }
        "FrameGuide·MiniMax-H3 Video" => {
            "Holds an image, a clip or a sound in the video from a frame on (MiniMax-H3). A clip's last second held at frame 0 carries it on. The text encoder does not see or hear them, so describe them in the prompt too. Put it before a second pass to hold an image or a clip at the new size: what was held there before, or at another size, gives way to it."
        }
        "UpscaleVideoLatent·MiniMax-H3 Video" => {
            "A latent video at another width and height (MiniMax-H3): sides a multiple of 32, best with the shape the video has. Decode it as it is, or give it a second pass of Sample at a low denoise. Its sound goes through unchanged."
        }
        "UpscaleVideoLatent·LTX-2.5" => {
            "A latent video at twice its width and height (LTX-2.5), for a second pass of Sample with the distilled refine scheduler at 3 steps. Its sound goes through unchanged."
        }
        "Sample·LTX-2.5" => {
            "Noise to a latent video and its sound (LTX-2.5). The distilled model takes 8 steps of euler_ancestral at CFG 1 with the distilled scheduler, then 3 with distilled refine on the upscaled latent."
        }
        "Sample·MiniMax-H3" => "Six steps from noise to a latent image (MiniMax-H3).",
        "Sample·SeedVR2" => {
            "The image restored at its new size (SeedVR2): one step from noise, conditioned on the encoded image (SeedVR2 conditioning). Keep 1 step of euler at CFG 1 and denoise 1."
        }
        "Sample·MOSS-Image" => "Noise to a latent image, guided by the prompts (MOSS-Image).",
        "EncodeEdit·MOSS-Image" => {
            "An edit instruction with one to three reference images, at their own size (MOSS-Image, with the edit LoRA); use it for the negative prompt too, with the same images."
        }
        "EncodeEdit·FLUX.2 Klein" => {
            "An edit instruction with one to three reference images, each scaled to 1 megapixel (FLUX.2 Klein); use it for the negative prompt too, with the same images."
        }
        "EncodeEdit·Qwen-Image 2.1" => {
            "An edit instruction with one to three reference images, each scaled to about 1 megapixel (Qwen-Image 2.1); wire the first image to Empty latent too, for the edit's size, and use this node for the negative prompt too, with the same images."
        }
        "EncodeEdit·FLUX.2 Klein 4B" => {
            "An edit instruction with one to three reference images, each scaled to 1 megapixel (FLUX.2 Klein 4B); use it for the negative prompt too, with the same images."
        }
        "Sample·FLUX.2 Klein" => {
            "Noise to a latent image (FLUX.2 Klein): the distilled model takes 4 steps at CFG 1, the base model about 20 at CFG 5 with a negative prompt."
        }
        "Sample·FLUX.2 Klein 4B" => {
            "Noise to a latent image (FLUX.2 Klein 4B, the smaller Klein): the distilled model takes 4 steps at CFG 1."
        }
        "EmptyLatent·Ideogram 4.6" => {
            "The image's size: sides a multiple of 16, at least 256 (Ideogram 4.6); or, for an edit, the image's own size wired in, each side cut to a multiple of 32 (an image past 4096 x 4096 is scaled down first). A large image takes longer to edit."
        }
        "EmptyLatent·Z-Image" => "The image's size: sides a multiple of 16 (Z-Image); or an image's, wired in.",
        "Sample·Z-Image" => {
            "Noise to a latent image (Z-Image): Turbo takes 8 steps at CFG 1 with res_multistep and the simple scheduler; the base model about 25 at CFG 4 with a negative prompt."
        }
        "LoadTextEncoder·Qwen3.5" => {
            "A Qwen3.5-family language model from the models folder (MiniMax-H3-Image-PE), for Generate text."
        }
        "LoadTextEncoder·Qwen3 4B" => {
            "Qwen3 4B from the models folder: the text encoder of FLUX.2 Klein 4B and of Z-Image (Encode text reads it the way the model of the Sample it feeds needs)."
        }
        _ => generic_help,
    };
    (title, category, help)
}

/// The node types in the order the catalogue lists them: within each palette category, the order a workflow uses
/// them in (what loads first, what saves last), so a frontend can keep it rather than sort by title.
const PALETTE_ORDER: &[&str] = &[
    // Models
    "LoadDiffusionModel",
    "LoadTextEncoder",
    "LoadVAE",
    "LoadLatentUpscaler",
    "Lora",
    "Attention",
    // Conditioning
    "EncodeText",
    "EncodeEdit",
    "EncodeVideo",
    "EncodeH3References",
    "FrameGuide",
    "ControlMOSS",
    "SeedVR2Conditioning",
    // Sampling
    "EmptyLatent",
    "EmptyVideoLatent",
    "SuggestLength",
    "SetLatentNoiseMask",
    "Sample",
    "UpscaleLatent",
    "UpscaleLatentBy",
    "UpscaleVideoLatent",
    // Image
    "LoadImage",
    "EncodeImage",
    "EncodeImageTiled",
    "EncodeImageInpaint",
    "Decode",
    "DecodeTiled",
    "PreserveUnchanged",
    "CropImage",
    "PadImage",
    "SaveImage",
    "CompareImages",
    // Video
    "LoadVideo",
    "LoadAudio",
    "DecodeVideo",
    "GetVideoFrame",
    "GetVideoAudio",
    "SaveVideo",
    "SaveAudio",
    // Upscale
    "UpscaleImage",
    "UpscaleImageBy",
    "SeedVR2Preprocess",
    "SeedVR2PostProcess",
    // Text
    "GenerateText",
    "IdeogramMagicPrompt",
    "ReplaceText",
    "JsonField",
    "ShowText",
    "SaveText",
];

/// A node type's place in the catalogue (a resolved type's is its generic node's; one not listed goes last).
pub fn palette_rank(name: &str) -> usize {
    let g = generic(name);
    PALETTE_ORDER
        .iter()
        .position(|n| *n == g)
        .unwrap_or(PALETTE_ORDER.len())
}

/// A node type's kind (how frontends colour it).
pub fn type_kind(name: &str) -> &'static str {
    match generic(name) {
        n if loader_part(n).is_some() => "loader",
        "EncodeText" | "EncodeEdit" | "EncodeVideo" | "EncodeH3References" | "FrameGuide" => "conditioning",
        "EmptyLatent" | "EmptyVideoLatent" | "SuggestLength" | "Sample" => "sampling",
        "Decode" | "LoadImage" | "EncodeImage" | "DecodeTiled" | "EncodeImageTiled" | "EncodeImageInpaint" => "image",
        "SetLatentNoiseMask" | "UpscaleLatent" | "UpscaleLatentBy" | "UpscaleVideoLatent" => "sampling",
        "UpscaleImage" | "UpscaleImageBy" | "GetVideoFrame" | "DecodeVideo" | "LoadAudio" | "LoadVideo" => "image",
        "CropImage" | "PadImage" | "GetVideoAudio" => "image",
        "Lora" | "ControlMOSS" | "Attention" => "modifier",
        "SeedVR2Conditioning" => "conditioning",
        "SeedVR2Preprocess" | "SeedVR2PostProcess" | "PreserveUnchanged" => "image",
        "SaveImage" | "CompareImages" | "ShowText" | "SaveVideo" | "SaveAudio" | "SaveText" => "output",
        "GenerateText" | "ReplaceText" | "JsonField" | "IdeogramMagicPrompt" => "text",
        _ => "",
    }
}

/// Whether `kind` has a wired twin for its prompt (Encode text does; Encode edit does not).
fn input_is_wired_twin(kind: &str) -> bool {
    matches!(
        generic(kind),
        "EncodeText" | "EncodeEdit" | "EncodeVideo" | "EncodeH3References"
    )
}

/// An input's hints.
pub fn input_ui(kind: &str, input: &str) -> InputUi {
    let mut u = InputUi::default();
    let num = |v: i64| Some(Input::Num(v));
    let text = |s: &str| Some(Input::Text(s.into()));
    let family = family(kind);
    match (generic(kind), input) {
        // a loader's file: the folder it is listed from (no default: a new loader asks for its file)
        (k, "file") if loader_part(k).is_some() => u.folder = loader_part(k).map(|p| p.folder().to_string()),
        ("Lora", "lora") => u.folder = Some("loras".into()),
        ("IdeogramMagicPrompt", "lora") => {
            u.folder = Some("loras".into());
            u.default = text("loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors");
            u.help = Some("The magic-prompt LoRA for Qwen3-VL 8B (Ideogram's).".into());
        }
        ("IdeogramMagicPrompt", "seed") => u.default = num(42),
        ("IdeogramMagicPrompt", "prompt") => {
            u.multiline = true;
            u.unused_when = Some("prompt_text".into());
            u.help = Some("The request: a few words or a sentence.".into());
        }
        ("IdeogramMagicPrompt", "prompt_text") => u.label = Some("prompt (wired)".into()),
        ("IdeogramMagicPrompt", "max_tokens") => {
            u.default = num(8192);
            u.help = Some("The most each of its two answers may take. A long caption runs past 2,000.".into());
        }
        ("IdeogramMagicPrompt", "image") => {
            u.help = Some("For an edit: the image to edit (and up to two more references), as Encode edit takes them. The request then says what to change.".into());
        }
        ("IdeogramMagicPrompt", "latent") => {
            u.help = Some("The latent the caption is for: its aspect ratio frames the caption. Without one, the magic prompt picks the framing.".into());
        }
        ("Attention", "attention") => {
            u.choices = ATTENTION_CHOICES.iter().map(|c| c.0.into()).collect();
            u.help = Some(
                "int8: both products in int8, as SageAttention does; about twice as fast as FP16 at large sizes, and details move a little. int8 Q·K: only the first product in int8. FP16: standard attention, the most exact."
                    .into(),
            );
        }
        ("Lora", "strength") | ("ControlMOSS", "strength") => {
            u.default = num(100);
            u.decimals = 2;
            u.step = Some(5);
        }
        ("ControlMOSS", "start") => {
            u.default = num(0);
            u.decimals = 3;
            u.step = Some(10);
            u.slider = true;
            u.help = Some("When the control starts, as a fraction of sampling.".into());
        }
        ("ControlMOSS", "end") => {
            u.default = num(1000);
            u.decimals = 3;
            u.step = Some(10);
            u.slider = true;
            u.help = Some("When the control ends, as a fraction of sampling.".into());
        }
        ("LoadImage", "image") => {
            u.folder = Some("input".into());
            u.image = true;
        }
        ("LoadAudio", "sound") => u.folder = Some(pixelago_protocol::SOUNDS.into()),
        ("LoadVideo", "video") => u.folder = Some(pixelago_protocol::VIDEOS.into()),
        ("LoadVideo", "start") => {
            u.default = num(0);
            u.decimals = 1;
            u.step = Some(5);
            u.help = Some("Where to start, in seconds.".into());
        }
        ("LoadVideo", "length") => {
            u.default = num(0);
            u.decimals = 1;
            u.step = Some(5);
            u.help = Some("How much to take, in seconds. 0 takes everything after the start.".into());
        }
        ("LoadVideo", "sound") => {
            u.choices = vec!["keep".into(), "leave out".into()];
            u.help = Some("What to do with the video's own sound.".into());
        }
        ("EncodeText" | "EncodeEdit" | "EncodeVideo" | "EncodeH3References", "prompt") => {
            u.multiline = true;
            if input_is_wired_twin(kind) {
                u.unused_when = Some("prompt_text".into());
            }
        }
        ("EncodeText" | "EncodeEdit" | "EncodeVideo" | "EncodeH3References", "prompt_text") => {
            u.label = Some("prompt (wired)".into());
            u.help = Some("Optional: a text wired in (Generate text's, say) is the prompt instead.".into());
        }
        ("EncodeH3References", "latent") => {
            u.help = Some("The latent the sampler takes, for the video's size.".into());
        }
        ("EncodeH3References", "vae") => {
            u.label = Some("video VAE".into());
        }
        ("EncodeH3References", "image_size") => {
            u.label = Some("image size".into());
            u.choices = vec!["as the video".into(), "large".into()];
            u.help = Some("How large the images and clips are taken; none is enlarged. as the video: at most as many pixels as a frame of the video. large: up to 2048 pixels on an image's short side and 768 on a clip's, which keeps more detail and makes every step slower.".into());
        }
        ("EncodeH3References", image) if H3_REFERENCES.contains(&image) => {
            let n = H3_REFERENCES.iter().position(|i| *i == image).unwrap_or(0) + 1;
            u.label = Some(format!("picture {n}"));
            u.help = Some(match n {
                1 => "Optional. Named <Picture 1> in the prompt.".into(),
                _ => format!(
                    "Optional. Named <Picture {n}> in the prompt, when every place before it is wired: pictures are counted as they are wired."
                ),
            });
        }
        ("EncodeH3References", "audio_vae") => {
            u.label = Some("audio VAE".into());
            u.help = Some("Needed with a sound, and for a clip's own sound to be used.".into());
            u.needed_with = H3_SOUNDS.map(String::from).to_vec();
        }
        ("EncodeH3References", sound) if H3_SOUNDS.contains(&sound) => {
            let n = H3_SOUNDS.iter().position(|i| *i == sound).unwrap_or(0) + 1;
            u.label = Some(format!("sound {n}"));
            u.help = Some(match n {
                1 => "Optional. Named <Audio 1> in the prompt. It is taken whole, and a long one makes every step slower.".into(),
                _ => format!(
                    "Optional. Named <Audio {n}> in the prompt, when every place before it is wired: sounds are counted as they are wired."
                ),
            });
        }
        ("EncodeH3References", clip) if H3_VIDEOS.contains(&clip) => {
            let n = H3_VIDEOS.iter().position(|i| *i == clip).unwrap_or(0) + 1;
            u.label = Some(format!("clip {n}"));
            u.help = Some(match n {
                1 => "Optional. Named <Video 1> in the prompt. It is taken from its start, for as long as the video lasts at most, and makes every step slower. Its own sound goes with it when the audio VAE is wired in, and is counted before the other sounds: it is <Audio 1>.".into(),
                _ => format!(
                    "Optional. Named <Video {n}> in the prompt, when every place before it is wired: clips are counted as they are wired."
                ),
            });
        }
        ("EncodeVideo", "first_frame") => {
            u.label = Some("first frame".into());
            u.help = Some(
                if family == Some(crate::formats::LTX) {
                    "Optional: the image the video starts from. It is cut to the video's shape."
                } else {
                    "Optional: the image the video starts from. It is stretched to the video's size."
                }
                .into(),
            );
        }
        ("EncodeVideo", "last_frame") => {
            u.label = Some("last frame".into());
            u.help = Some("Optional: the image the video ends on. It is cut to the video's shape.".into());
        }
        ("EncodeVideo", "latent") => {
            u.needed_with = vec!["first_frame".into(), "last_frame".into()];
            u.help = Some(
                "For a first or last frame: the latent the sampler takes, for the video's size and length.".into(),
            );
        }
        ("EncodeVideo", "vae") => {
            u.needed_with = vec!["first_frame".into(), "last_frame".into()];
            u.help = Some("For a first or last frame: the video VAE, which encodes it.".into());
        }
        ("EncodeVideo", "strength") => {
            u.label = Some("frame strength".into());
            u.default = num(70);
            u.decimals = 2;
            u.step = Some(5);
            u.help = Some("How closely the first and last frames are kept. 1.00 keeps them as they are, which can hold the movement back; a second pass with a Frame guide at 1.00 brings their detail back.".into());
        }
        ("FrameGuide", "strength") => {
            u.default = num(100);
            u.decimals = 2;
            u.step = Some(5);
            u.help = Some("How closely the image or the clip is kept: 1.00 keeps it as it is.".into());
        }
        ("FrameGuide", "frame") if family.is_some() => {
            u.default = num(0);
            let clip = match family {
                Some(crate::formats::LTX) => {
                    " A clip begins at 0, 1, 9, 17... (8 apart), the one at or before this frame."
                }
                _ => "",
            };
            u.help = Some(format!(
                "Where the image is, or where the clip and the sound begin. 0 is the first frame. Negative numbers count from the end: -1 is the last.{clip}"
            ));
        }
        ("FrameGuide", "frame") => {
            u.default = num(0);
            u.help = Some("0 is the first frame. Negative numbers count from the end: -1 is the last.".into());
        }
        ("FrameGuide", "video") => {
            u.label = Some("clip".into());
            u.help = Some("Optional, instead of an image: a clip, cut to the video's shape. As much of its start is held as fits, down to 5, 22, 39... frames (17 more each time) at 24 a second. Load video can take a part from its middle or end. Its own sound goes with it when the audio VAE is wired in.".into());
            if family == Some(crate::formats::LTX) {
                u.help = Some("Optional, instead of an image: a clip, cut to the video's shape. As much of its start is held as fits, at the video's frame rate: 9, 17, 25... frames from frame 0, or 8, 16, 24... from a later one. Load video can take a part from its middle or end. Its own sound goes with it when the audio VAE is wired in.".into());
            }
        }
        ("FrameGuide", "audio") => {
            u.label = Some("sound".into());
            u.help = Some("Optional: a sound that begins at the frame, for as long as the video lasts at most.".into());
            if family.is_some() {
                u.help = Some("Optional: a sound that begins at the frame, for as long as the video lasts at most. It is held instead of the clip's own.".into());
            }
        }
        ("FrameGuide", "audio_vae") => {
            u.label = Some("audio VAE".into());
            u.help = Some("Needed with a sound.".into());
            if family.is_some() {
                u.help = Some("Needed with a sound, and for a clip's own sound to be held.".into());
            }
            u.needed_with = vec!["audio".into()];
        }
        ("FrameGuide", "image") => u.help = Some("The image, cut to the video's shape.".into()),
        ("FrameGuide", "latent") => {
            u.help = Some("The latent the next Sample takes, for the video's size and length.".into());
        }
        ("FrameGuide" | "UpscaleVideoLatent", "vae") => {
            u.label = Some("video VAE".into());
            if generic(kind) == "UpscaleVideoLatent" && family == Some(crate::formats::MINIMAX_VIDEO) {
                u.help = Some("Not needed for MiniMax-H3.".into());
            }
        }
        ("GenerateText", "prompt") => {
            u.multiline = true;
            u.unused_when = Some("prompt_text".into());
        }
        ("GenerateText", "system") => {
            u.label = Some("system prompt".into());
            u.multiline = true;
            u.unused_when = Some("system_text".into());
        }
        ("GenerateText", "prompt_text") => u.label = Some("prompt (wired)".into()),
        ("GenerateText", "system_text") => u.label = Some("system prompt (wired)".into()),
        ("GenerateText", "thinking") => {
            u.choices = vec!["off".into(), "on".into()];
            u.default = num(1);
            u.help = Some("Let the model reason before it answers (its thinking is the second output).".into());
        }
        ("GenerateText", "max_tokens") => {
            u.label = Some("max tokens".into());
            u.default = num(8192);
            u.step = Some(256);
            u.help = Some("The most tokens it writes, thinking and answer together.".into());
        }
        ("GenerateText", "sampling") => {
            u.choices = vec!["greedy".into(), "sample".into()];
            u.default = num(1);
            u.help = Some("Greedy takes the most likely token each time; sample draws one (temperature, top k, top p, min p, seed). The presence penalty applies to both.".into());
        }
        ("GenerateText", "temperature") => {
            u.default = num(100);
            u.decimals = 2;
            u.step = Some(5);
        }
        ("GenerateText", "top_k") => {
            u.label = Some("top k".into());
            u.default = num(20);
            u.help = Some("Keep the k most likely tokens (0: all).".into());
        }
        ("GenerateText", "top_p") => {
            u.label = Some("top p".into());
            u.default = num(95);
            u.decimals = 2;
            u.step = Some(1);
        }
        ("GenerateText", "min_p") => {
            u.label = Some("min p".into());
            u.default = num(0);
            u.decimals = 2;
            u.step = Some(1);
        }
        ("GenerateText", "presence_penalty") => {
            u.label = Some("presence penalty".into());
            u.default = num(0);
            u.decimals = 2;
            u.step = Some(10);
            u.help = Some(
                "Taken off the score of every token it has already written, so it repeats itself less (0: none)."
                    .into(),
            );
        }
        ("GenerateText", "seed") => u.default = num(42),
        ("GenerateText", "image") => {
            u.help = Some(
                "An image it sees with the prompt (Qwen3.5's vision tower; its colours, any transparency left out)."
                    .into(),
            );
        }
        ("GenerateText", "image_2") => u.label = Some("image 2".into()),
        ("GenerateText", "image_3") => u.label = Some("image 3".into()),
        ("GenerateText", "restart") => {
            u.choices = vec!["never".into(), "when the answer breaks its line".into()];
            u.default = num(0);
            u.help = Some("When the answer breaks its line, it starts again with the next seed, up to three times (without thinking). For a prompt expander, whose answer is one line: Qwen-Image 2.1's edit expander sometimes reasons in the open and answers again, ten times longer.".into());
        }
        ("GenerateText", "answer") => {
            u.choices = vec!["any text".into(), "a JSON object".into()];
            u.default = num(0);
            u.help = Some("A JSON object: the answer must open with { (a model asked for JSON sometimes ends with an empty answer after its thinking).".into());
        }
        ("ReplaceText", "text") => {
            u.multiline = true;
            u.unused_when = Some("text_text".into());
        }
        ("ReplaceText", "replace") => {
            u.multiline = true;
            u.unused_when = Some("replace_text".into());
        }
        ("ReplaceText", "text_text") => u.label = Some("text (wired)".into()),
        ("ReplaceText", "replace_text") => u.label = Some("replace (wired)".into()),
        ("ReplaceText", "find") => u.default = text("{input text}"),
        ("UpscaleImage" | "UpscaleImageBy" | "UpscaleLatent" | "UpscaleLatentBy", "upscale_method") => {
            u.label = Some("method".into());
            let latent = matches!(generic(kind), "UpscaleLatent" | "UpscaleLatentBy");
            let methods = if latent {
                &crate::scale::LATENT_METHODS
            } else {
                &crate::scale::IMAGE_METHODS
            };
            u.choices = methods.iter().map(|m| m.0.to_string()).collect();
            // (enlarging: lanczos for a picture, bilinear for a latent)
            u.default = num(if latent { 1 } else { 4 });
        }
        ("UpscaleImage" | "UpscaleLatent", "width" | "height") => {
            u.default = num(if generic(kind) == "UpscaleLatent" { 1536 } else { 2048 });
            u.step = Some(if generic(kind) == "UpscaleLatent" { 16 } else { 8 });
            u.help = Some("In pixels; 0 follows the other side, keeping the aspect ratio.".into());
        }
        ("UpscaleImage" | "UpscaleLatent", "crop") => {
            u.choices = vec!["disabled".into(), "center".into()];
            u.help = Some("For a new shape: disabled stretches, center cuts the sides evenly first.".into());
        }
        ("UpscaleImageBy" | "UpscaleLatentBy", "scale_by") => {
            u.label = Some("scale by".into());
            u.default = num(if generic(kind) == "UpscaleLatentBy" { 150 } else { 200 });
            u.decimals = 2;
            u.step = Some(25);
        }
        ("EncodeImageInpaint", "grow_mask_by") => {
            u.label = Some("grow mask by".into());
            u.default = num(6);
            u.help = Some("Pixels the mask grows by, so the repainted part blends into the rest.".into());
        }
        ("JsonField", "key") => u.default = text("expanded_caption"),
        ("PreserveUnchanged", "image") => u.help = Some("The edit, decoded.".into()),
        ("PreserveUnchanged", "reference") => {
            u.help = Some("The image that was edited (the edit's first reference).".into())
        }
        ("PreserveUnchanged", "mask") => {
            u.help = Some("Optional: areas that always keep the edit (a mask painted on the Load image node).".into())
        }
        ("PreserveUnchanged", "change_threshold") => {
            u.label = Some("change threshold".into());
            u.default = num(1500);
            u.decimals = 2;
            u.step = Some(50);
            u.help = Some("The mean RGB difference (0 to 255), after blurring, from which a pixel counts as changed. Higher keeps more of the image.".into());
        }
        ("PreserveUnchanged", "blur") => {
            u.default = num(800);
            u.decimals = 2;
            u.step = Some(50);
            u.help = Some("How far the difference is blurred (a Gaussian's sigma, in pixels) before the threshold, so noise and fine detail don't count as changes.".into());
        }
        ("PreserveUnchanged", "feather") => {
            u.default = num(60);
            u.step = Some(4);
            u.help = Some("The width, in pixels, of the blend from the changed areas to the restored image.".into());
        }
        ("PreserveUnchanged", "shade_match") => {
            u.label = Some("shade match".into());
            u.choices = vec!["on".into(), "off".into()];
            u.help = Some(
                "Shift the edit's colours to the image's just outside the changed areas, so they meet without an edge."
                    .into(),
            );
        }
        ("SeedVR2PostProcess", "original_image") => {
            u.label = Some("original image".into());
            u.help = Some("The image as it went into SeedVR2 pre-process (scaled, not padded).".into());
        }
        ("SeedVR2PostProcess", "color_correction") => {
            u.label = Some("colour correction".into());
            u.choices = crate::models::seedvr2::color::METHODS
                .iter()
                .map(|m| m.to_string())
                .collect();
            u.help = Some("wavelet: the original's colours under the upscale's detail (the closest colours). lab: colours matched in CIELAB, the detail kept. adain: each channel's mean and spread matched (quickest, a global tint). none: cut back only.".into());
        }
        ("EmptyLatent", "width" | "height") => {
            u.default = num(1024);
            u.step = Some(if family == Some(crate::formats::MINIMAX) {
                256
            } else {
                16
            });
            if family != Some(crate::formats::MINIMAX) {
                u.unused_when = Some("image".into());
            }
        }
        ("EmptyVideoLatent", "width" | "height") => {
            let ltx = family == Some(crate::formats::LTX);
            u.default = num(match input {
                "width" if ltx => 1280,
                "width" => 1344,
                _ if ltx => 704,
                _ => 768,
            });
            u.step = Some(32);
        }
        ("UpscaleVideoLatent", "width" | "height") => {
            u.default = num(if input == "width" { 2560 } else { 1440 });
            u.step = Some(32);
        }
        ("EmptyVideoLatent", "seconds") => {
            u.default = num(500);
            u.decimals = 2;
            u.step = Some(50);
        }
        ("SuggestLength", "latent") => {
            u.help = Some("An Empty video latent, for the size and the frame rate. Its length is not used.".into());
        }
        ("SuggestLength", "file") => {
            u.label = Some("duration model".into());
            u.folder = Some("model_patches".into());
            u.default = text("model_patches/ltx-2.5-duration-head-bf16.safetensors");
        }
        ("SuggestLength", "shortest" | "longest") => {
            u.default = num(if input == "shortest" { 100 } else { 2000 });
            u.decimals = 2;
            u.step = Some(50);
            u.help = Some("In seconds.".into());
        }
        ("EmptyVideoLatent", "fps") => {
            u.label = Some("frames a second".into());
            u.default = num(24);
        }
        ("DecodeVideo", "vae") => u.label = Some("video VAE".into()),
        ("DecodeVideo", "audio_vae") => {
            u.label = Some("audio VAE".into());
            u.help = Some("Optional: the sound's VAE. Without it the video is silent.".into());
        }
        ("EmptyLatent", "image") => {
            u.help = Some(
                "Optional: the size of this image instead of width and height (for an edit, the image being edited)."
                    .into(),
            )
        }
        ("DecodeTiled" | "EncodeImageTiled", "tile_size") => {
            u.label = Some("tile size".into());
            u.default = num(512);
            u.step = Some(if generic(kind) == "DecodeTiled" { 32 } else { 64 });
            u.help =
                Some("A tile's side, in pixels: smaller tiles take less GPU memory, and give the same image.".into());
        }
        ("Sample", "seed") => u.default = num(42),
        // (FLUX.2 Klein's distilled model: 4 steps at CFG 1; Z-Image Turbo and Krea 2 Turbo: 8 at CFG 1)
        ("Sample", "steps") => {
            u.default = num(if family == Some(crate::formats::SEEDVR2) {
                1
            } else if is_klein(family) {
                4
            } else if matches!(
                family,
                Some(crate::formats::ZIMAGE | crate::formats::KREA2 | crate::formats::LTX)
            ) {
                8
            } else if family == Some(crate::formats::IDEOGRAM) {
                12
            } else if family == Some(crate::formats::MINIMAX_VIDEO) {
                20
            } else {
                25
            })
        }
        ("Sample", "cfg") => {
            u.default = num(
                if is_klein(family)
                    || matches!(
                        family,
                        Some(
                            crate::formats::ZIMAGE
                                | crate::formats::KREA2
                                | crate::formats::SEEDVR2
                                | crate::formats::IDEOGRAM
                                | crate::formats::MINIMAX_VIDEO
                                | crate::formats::LTX
                        )
                    )
                {
                    100
                } else {
                    250
                },
            );
            u.decimals = 2;
            u.step = Some(10);
            u.help = Some("Guidance scale; needs a negative prompt.".into());
        }
        ("Sample", "audio_cfg") => {
            u.label = Some("audio CFG".into());
            u.default = num(100);
            u.decimals = 2;
            u.step = Some(10);
            u.help = Some("The sound's guidance scale; needs a negative prompt.".into());
        }
        ("Sample", "denoise") => {
            u.default = num(100);
            u.decimals = 2;
            u.step = Some(5);
            u.help = Some("How much of the latent's image is replaced: 1.00 starts from noise; less keeps the image wired into latent (an Encode image) and changes it that much.".into());
        }
        ("Sample", "skip_layer_guidance") => {
            u.label = Some("skip-layer guidance".into());
            u.default = num(1);
            u.choices = vec!["off".into(), "on".into()];
        }
        ("Sample", "sampler") => {
            u.choices = crate::sampling::solvers::SAMPLERS
                .iter()
                .map(|s| s.0.to_string())
                .collect();
            let usual = match family {
                Some(crate::formats::ZIMAGE | crate::formats::MINIMAX_VIDEO) => "res_multistep",
                Some(crate::formats::LTX) => "euler_ancestral",
                _ => "",
            };
            u.default = (u.choices.iter().position(|c| c == usual)).map(|i| Input::Num(i as i64));
            u.help = Some(
                "The standard samplers; er_sde and euler_ancestral add noise every step, from the engine's own random numbers."
                    .into(),
            );
        }
        ("Sample", "scheduler") => {
            u.choices = scheduler_names(family).iter().map(|s| s.to_string()).collect();
            let own = if is_klein(family) {
                "flux2 is FLUX.2's own schedule; the rest are the standard schedulers. "
            } else if family == Some(crate::formats::IDEOGRAM) {
                "ideogram is Ideogram 4.6's own (logit-normal, shifted with the image's size: 12 steps); the rest are the standard schedulers. "
            } else if family == Some(crate::formats::QI21) {
                "turbo is Qwen-Image 2.1 Turbo's own: its published eight sigmas at 8 steps (read evenly off them at other counts); the rest are the standard schedulers. "
            } else if family == Some(crate::formats::LTX) {
                "distilled is the distilled model's own (8 steps), and distilled refine its second pass's (3 steps): it starts from the latent wired in, with noise mixed in. ltx is the full model's, shifted with the latent's size. The rest are the standard schedulers. "
            } else {
                "The standard schedulers. "
            };
            u.help = Some(format!(
                "{own}karras and exponential spend most steps at the model's smallest sigmas, which leaves these models' images unfinished."
            ));
        }
        ("SaveImage" | "SaveVideo" | "SaveAudio" | "SaveText", "filename_prefix") => {
            u.label = Some("filename prefix".into());
            u.default = text("pixelago");
        }
        ("GetVideoFrame", "frame") => {
            u.default = num(0);
            u.help = Some("0 is the first frame. Negative numbers count from the end: -1 is the last.".into());
        }
        ("SaveVideo", "quality") => {
            u.choices = crate::video::QUALITIES.iter().map(|q| q.0.into()).collect();
            u.help = Some("How closely the file keeps the frames. very high is for editing the video further; small file is for sending it.".into());
        }
        ("CropImage" | "PadImage", "mask") => {
            u.help = Some("Optional: a mask of the image (one painted on the Load image node), to go with it.".into())
        }
        ("CropImage", "x" | "y") => {
            u.default = num(0);
            u.step = Some(8);
        }
        ("CropImage", "width" | "height") => {
            u.default = num(1024);
            u.step = Some(8);
            u.help = Some("In pixels; 0 takes all there is to the image's edge.".into());
        }
        ("PadImage", "left" | "right" | "top" | "bottom") => {
            u.default = num(if matches!(input, "left" | "right") { 256 } else { 0 });
            u.step = Some(8);
            u.help = Some("Pixels to add on this side.".into());
        }
        ("PadImage", "feather") => {
            u.default = num(32);
            u.step = Some(8);
            u.help = Some("How far the mask reaches into the image, in pixels, fading out: that much is made anew to blend the two.".into());
        }
        ("SaveAudio", "format") => {
            u.choices = vec!["flac".into(), "wav".into()];
            u.default = num(0);
            u.help = Some("Both keep the sound's quality. flac is about half the size, at 24 bits. wav keeps the samples exactly as they were made, for editing.".into());
        }
        ("SaveImage", "format") => {
            u.choices = vec!["png".into(), "webp".into(), "tiff".into(), "qoi".into()];
            u.default = num(0);
            u.help = Some("Every format keeps every pixel and a transparent image's alpha. png is the most widely read. webp is about a fifth smaller than png. tiff is for print and photo tools. qoi is quick to write, but has no place for the workflow, so it cannot be opened from the image.".into());
        }
        _ => {}
    }
    // a choice without a default of its own starts at its first
    if u.default.is_none() && !u.choices.is_empty() {
        u.default = num(0);
    }
    if u.label.is_none() && input.contains('_') {
        u.label = Some(input.replace('_', " "));
    }
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_palette_node_has_a_place_and_each_category_is_one_run() {
        for k in catalog() {
            let (_, category, _) = type_ui(k.name);
            if !category.is_empty() {
                assert!(
                    PALETTE_ORDER.contains(&generic(k.name)),
                    "{} is not in PALETTE_ORDER",
                    k.name
                );
            }
        }
        // (a category that came back after another would split in a frontend that keeps the order)
        let mut seen: Vec<&str> = Vec::new();
        for n in PALETTE_ORDER {
            let c = type_ui(n).1;
            assert!(!c.is_empty(), "{n} has no category");
            if seen.last() != Some(&c) {
                assert!(!seen.contains(&c), "{c} is split by {n}");
                seen.push(c);
            }
        }
    }
}
