//! A plain Qwen3 dense language model as a text encoder, read one of two ways (`Use`):
//! - as FLUX.2 Klein reads it: the prompt in Qwen's chat template with an empty
//!   think block, padded to 512 tokens, the output the hidden states before layers 9, 18 and 27 side by side
//!   ([tokens, 3 x hidden]);
//! - as Z-Image reads it: the template without a think block, not padded, the output the
//!   hidden state after layer 34 (hidden_states[-2]) [tokens, hidden].
//!
//! Neither is normalized. Per layer: RMSNorm, grouped-query attention with q/k RMSNorm and rotate-half RoPE (causal, a
//! padding's keys masked), RMSNorm, SwiGLU. Only the layers its uses need are loaded (`load_as`'s `layers`).
//!
//! Its linears come in any mix of formats, a layer at a time (the file's `comfy_quant` tags): bf16, fp8 (e4m3 with a
//! scale) or NVFP4 (e2m1 values with e4m3 scales per 16 and a global scale). Each weight is expanded to bf16 on the GPU
//! as its layer runs (a full-precision text path) and multiplied in bf16 with F32 accumulation; the activations stay
//! F32 between the products. Its size comes from the file (Qwen3 8B: 4096 wide, 32 query and 8
//! key/value heads of 128).

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result, ensure};
use crate::launch::{arg, launch};
use crate::models::linear::{ALL, Format, Linear, Product, Step, small};
use crate::ops::{self, AttnOpts, OutLayout};
use crate::safetensors::{Checkpoint, FileDType};
use crate::tensor::{DType, Tensor};
use crate::tokenizer::Source;
use crate::weights::{Residence, Residency, Weight};

pub(crate) static QWEN3: KernelSource = KernelSource {
    name: "qwen3",
    src: include_str!("../../../kernels/qwen3.cu"),
    no_fma: false,
};

/// The layers whose input is the output, in its order.
pub const TAPS: [usize; 3] = [9, 18, 27];
/// Prompts are padded to this many tokens (with PAD).
pub const MIN_TOKENS: usize = 512;
pub const PAD: u32 = 151_643;
pub(super) const HD: usize = 128;
pub(super) const EPS: f32 = 1e-6;
const THETA: f64 = 1_000_000.0;
const TEMPLATE: (&str, &str) = (
    "<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
);
/// Z-Image's template: no think block.
const TEMPLATE_PLAIN: (&str, &str) = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n");
/// The layer after which Z-Image takes the hidden state.
pub const ZIMAGE_LAYER: usize = 34;
/// The layers whose input Krea 2 takes (hidden_states[k], the last the output of layer 34).
pub const KREA2_TAPS: [usize; 12] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];
/// Krea 2's template (Qwen-Image's system turn); the conditioning starts at the prompt (`krea2_start`).
const TEMPLATE_KREA2: (&str, &str) = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial \
     relationships of the objects and background:<|im_end|>\n<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n",
);
/// Qwen-Image 2.1's template (its authors', with no pictures); the conditioning starts at the user turn's
/// <|im_start|> (`qi21_start`).
const TEMPLATE_QI21: (&str, &str) = (
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n",
);
/// The layers Qwen-Image 2.1 runs: all of Qwen3-VL 8B's, the output the last one's without the final norm.
pub const QI21_LAYERS: usize = 36;
/// The layers after which Ideogram 4.6 takes the hidden state (the last layer's output without the final norm).
pub const IDEOGRAM_TAPS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
/// Ideogram 4.6's template: no system turn; the assistant's turn opened only when there are no reference pictures.
const TEMPLATE_IDEOGRAM: (&str, &str) = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n");
const TEMPLATE_IDEOGRAM_REFS: (&str, &str) = ("<|im_start|>user\n", "<|im_end|>\n");
const IM_START: u32 = 151_644;
pub(crate) const IMAGE_PAD: u32 = 151_655;
/// The tokens that open and close a picture's rows.
pub(crate) const VISION_START: u32 = 151_652;
pub(crate) const VISION_END: u32 = 151_653;
/// Qwen-Image Edit's template, which Krea 2's encode with pictures uses.
const TEMPLATE_EDIT: (&str, &str) = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, \
     background), then explain how the user's text instruction should alter or modify the image. Generate a new image \
     that meets the user's requirements while maintaining consistency with the original input where \
     appropriate.<|im_end|>\n<|im_start|>user\n",
    "<|im_end|>\n<|im_start|>assistant\n",
);

/// A prompt's pictures, where each picture's tokens are (first row, count), and the position offset after them.
pub(crate) type PictureRows = (Pictures, Vec<(usize, usize)>, f32);

/// A prompt's pictures, ready for the language model: the expanded embeddings, each row's RoPE angles, and each
/// picture's first row with its deepstack rows (one a layer).
pub(crate) struct Pictures {
    pub(crate) x: Tensor,
    pub(crate) ang: Tensor,
    pub(crate) spans: Vec<(usize, Vec<Tensor>)>,
}
/// RoPE's base for Qwen3-VL (its text positions all on one axis, so its interleaved MRoPE is plain RoPE).
const THETA_VL: f64 = 5_000_000.0;

/// The layers whose hidden states to keep while encoding (a check's), and where they go.
pub type Trace<'a> = Option<(&'a [usize], &'a mut Vec<(usize, Tensor)>)>;

/// How a model reads the text encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// FLUX.2 Klein: three hidden states (before layers 9, 18, 27), the prompt padded to 512 tokens
    Klein,
    /// Z-Image: the hidden state after layer 34, the prompt as it is
    ZImage,
    /// MiniMax-H3: Qwen3-VL 32B's language model, the hidden state after its last loaded layer (50), token ids as
    /// MiniMax-H3 makes them, no padding (`load_minimax`)
    MiniMax,
    /// Krea 2: Qwen3-VL 4B's language model, the hidden states before layers 2, 5, ... 35 side by side (`KREA2_TAPS`),
    /// the prompt in Krea 2's template, its system turn and the user turn's opening cut off (`load_krea2`)
    Krea2,
    /// Qwen-Image 2.1: Qwen3-VL 8B's language model, the hidden state after its last layer (no final norm), the prompt
    /// in Qwen-Image 2.1's template, its system turn cut off (`load_qi21`)
    QwenImage21,
    /// Ideogram 4.6: Qwen3-VL 8B's language model, the hidden states after layers 0, 3, ... 33, 35 side by side
    /// (`IDEOGRAM_TAPS`), the prompt in Ideogram's template (`tokens_ideogram`; loaded as `load_qi21`)
    Ideogram,
}

impl Use {
    /// The layers it runs (MiniMax-H3: those loaded).
    pub fn layers(self) -> usize {
        match self {
            Use::Klein => TAPS[2],
            Use::ZImage => ZIMAGE_LAYER + 1,
            Use::MiniMax => crate::models::minimax::te::LAYERS,
            Use::Krea2 => KREA2_TAPS[KREA2_TAPS.len() - 1],
            Use::QwenImage21 => QI21_LAYERS,
            Use::Ideogram => IDEOGRAM_TAPS[IDEOGRAM_TAPS.len() - 1] + 1,
        }
    }
}
pub(super) const PROJ: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// A linear layer's weight, as the file stores it (bf16, fp8 or NVFP4), multiplied as a text encoder's quantized layers
/// are: expanded to bf16, the input rounded to bf16 (a full-precision product, never in fp8 or fp4).
type Lin = Linear;

pub(super) struct Layer {
    pub(super) lin: [Lin; 7],
    pub(super) in_norm: Tensor,
    pub(super) post_norm: Tensor,
    pub(super) q_norm: Tensor,
    pub(super) k_norm: Tensor,
}

pub struct TextEncoder {
    pub(super) ck: Checkpoint,
    /// (none for MiniMax-H3's, whose ids its own pipeline makes)
    pub(super) tok: Option<tokenizers::Tokenizer>,
    pub(super) layers: Vec<Layer>,
    /// where its language model's tensors are: `model.`, or `model.language_model.` (Qwen3-VL as its authors store it)
    pub(super) pre: String,
    pub(super) d: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) invf: Tensor,
    /// parked or loaded; streamed or resident
    pub(super) res: Residence,
    /// a Qwen3-VL file's vision tower, loaded the first time a picture needs it (Krea 2's Encode edit)
    pub(super) vision: std::sync::OnceLock<crate::models::qwen3::vision::Vision>,
    /// the final norm and the language-model head, loaded the first time it generates (models::qwen3::generate)
    pub(super) head: std::sync::OnceLock<crate::models::qwen3::generate::Head>,
}

impl TextEncoder {
    /// Opens the checkpoint and the tokenizer, and queues the first `layers` layers' weights (enough for every `Use` it
    /// will serve: `Use::layers`; `Residency::Park`: parked in pinned host memory and streamed by `encode` unless
    /// `make_resident` put them on the GPU).
    pub fn load_as(
        e: &Engine,
        path: impl AsRef<Path>,
        tokenizer: impl Into<Source>,
        res: Residency,
        layers: usize,
    ) -> Result<TextEncoder> {
        let ck = Checkpoint::open(path)?;
        let tok = tokenizer.into().load()?;
        Self::open(e, ck, Some(tok), res, layers, inv_freq(THETA), &ALL)
    }

    /// Krea 2's text encoder (Qwen3-VL 4B's language model, in either layout and any format the shared linear reads):
    /// the layers its taps need, its RoPE base.
    pub fn load_krea2(
        e: &Engine,
        path: impl AsRef<Path>,
        tokenizer: impl Into<Source>,
        res: Residency,
    ) -> Result<TextEncoder> {
        let ck = Checkpoint::open(path)?;
        let tok = tokenizer.into().load()?;
        Self::open_as(
            e,
            ck,
            Some(tok),
            res,
            Use::Krea2.layers(),
            inv_freq(THETA_VL),
            &ALL,
            Product::F32,
        )
    }

    /// Qwen-Image 2.1's text encoder (Qwen3-VL 8B's language model, in either layout and any format the shared linear
    /// reads): all its layers, its RoPE base.
    pub fn load_qi21(
        e: &Engine,
        path: impl AsRef<Path>,
        tokenizer: impl Into<Source>,
        res: Residency,
    ) -> Result<TextEncoder> {
        let ck = Checkpoint::open(path)?;
        let tok = tokenizer.into().load()?;
        Self::open_as(
            e,
            ck,
            Some(tok),
            res,
            Use::QwenImage21.layers(),
            inv_freq(THETA_VL),
            &ALL,
            Product::F32,
        )
    }

    /// MiniMax-H3's text encoder (Qwen3-VL 32B's language model) in any format the shared linear reads: its first
    /// layers (at most `Use::MiniMax.layers()`), its RoPE (theta 5,000,000, computed as MiniMax-H3's own path does).
    pub fn load_minimax(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<TextEncoder> {
        let ck = Checkpoint::open(path)?;
        let pre = prefix(&ck);
        let total = (0..)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("{pre}layers.{l}.input_layernorm.weight"))
            })
            .count();
        let invf = crate::models::minimax::te::inv_freq();
        Self::open(e, ck, None, res, total.min(Use::MiniMax.layers()), invf, &ALL)
    }

    fn open(
        e: &Engine,
        ck: Checkpoint,
        tok: Option<tokenizers::Tokenizer>,
        res: Residency,
        layers: usize,
        invf: Vec<f32>,
        formats: &[Format],
    ) -> Result<TextEncoder> {
        Self::open_as(e, ck, tok, res, layers, invf, formats, Product::Bf16)
    }

    /// `open`, its linears multiplied as `product` says.
    #[allow(clippy::too_many_arguments)]
    fn open_as(
        e: &Engine,
        ck: Checkpoint,
        tok: Option<tokenizers::Tokenizer>,
        res: Residency,
        layers: usize,
        invf: Vec<f32>,
        formats: &[Format],
        product: Product,
    ) -> Result<TextEncoder> {
        let pre = prefix(&ck).to_string();
        let emb = ck.get(&format!("{pre}embed_tokens.weight"))?;
        // (the table is read from the file a row at a time: bf16, or int8 with a scale a row)
        ensure!(
            matches!(emb.dtype, FileDType::BF16 | FileDType::I8) && emb.shape.len() == 2 && emb.shape[1] > 0,
            "text encoder: embed_tokens is {:?} {:?}, not a bf16 or int8 table",
            emb.dtype,
            emb.shape
        );
        if emb.dtype == FileDType::I8 {
            let s = ck.get(&format!("{pre}embed_tokens.weight_scale"))?;
            ensure!(
                s.dtype == FileDType::F32 && s.shape.iter().product::<usize>() == emb.shape[0],
                "text encoder: an int8 embed_tokens needs a scale a row, not {:?} {:?}",
                s.dtype,
                s.shape
            );
        }
        let d = emb.shape[1];
        let rows = |name: &str| -> Result<usize> { Ok(ck.get(name)?.shape.first().copied().unwrap_or(0)) };
        let (heads, kv_heads) = (
            rows(&format!("{pre}layers.0.self_attn.q_proj.weight"))? / HD,
            rows(&format!("{pre}layers.0.self_attn.k_proj.weight"))? / HD,
        );
        ensure!(
            heads > 0 && kv_heads > 0 && heads % kv_heads == 0,
            "text encoder: {heads} query heads and {kv_heads} key/value heads"
        );
        let n = layers;
        let total = (0..)
            .take_while(|l| {
                ck.tensors
                    .contains_key(&format!("{pre}layers.{l}.input_layernorm.weight"))
            })
            .count();
        ensure!(n <= total, "text encoder: {n} layers wanted, the file has {total}");
        let mut layers = Vec::with_capacity(n);
        for l in 0..n {
            let mut lin = Vec::with_capacity(7);
            for p in PROJ {
                let name = format!("{pre}layers.{l}.{p}");
                lin.push(Linear::load(
                    e,
                    &ck,
                    &name,
                    res,
                    formats,
                    product,
                    "the Qwen3 text encoder",
                )?);
            }
            let lin: [Lin; 7] = lin
                .try_into()
                .map_err(|_| Error::Checkpoint("text encoder: seven linears a layer".into()))?;
            // each against the model's sizes (the heads' layouts are read by them, not by the product's own width)
            let ffn = lin[4].dims()[0];
            for (i, (rows, cols)) in [
                (heads * HD, d),
                (kv_heads * HD, d),
                (kv_heads * HD, d),
                (d, heads * HD),
                (ffn, d),
                (ffn, d),
                (d, ffn),
            ]
            .into_iter()
            .enumerate()
            {
                lin[i].expect(rows, cols, &format!("text encoder: {pre}layers.{l}.{}", PROJ[i]))?;
            }
            let s = |name: &str| small(e, &ck, &format!("{pre}layers.{l}.{name}"));
            layers.push(Layer {
                lin,
                in_norm: s("input_layernorm.weight")?,
                post_norm: s("post_attention_layernorm.weight")?,
                q_norm: s("self_attn.q_norm.weight")?,
                k_norm: s("self_attn.k_norm.weight")?,
            });
        }
        Ok(TextEncoder {
            invf: Tensor::from_f32(&e.dev, [HD / 2], &invf)?,
            ck,
            tok,
            layers,
            pre,
            d,
            heads,
            kv_heads,
            res: Residence::new(res),
            vision: std::sync::OnceLock::new(),
            head: std::sync::OnceLock::new(),
        })
    }

    /// Width of the output for Klein: three hidden states.
    pub fn out_dim(&self) -> usize {
        3 * self.d
    }

    /// A prompt's token ids for FLUX.2 Klein: the chat template around it (as written), padded to 512 tokens.
    pub fn tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        self.tokens_for(prompt, Use::Klein)
    }

    /// A prompt's token ids as `u` reads them.
    pub fn tokens_for(&self, prompt: &str, u: Use) -> Result<Vec<u32>> {
        let tpl = match u {
            Use::Klein => TEMPLATE,
            Use::Krea2 => TEMPLATE_KREA2,
            Use::QwenImage21 => TEMPLATE_QI21,
            Use::Ideogram => TEMPLATE_IDEOGRAM,
            _ => TEMPLATE_PLAIN,
        };
        self.tokens_in(prompt, tpl, u)
    }

    /// A prompt's token ids for Ideogram 4.6 (`Use::Ideogram`): with reference pictures (`refs`), the user's turn is
    /// left open-ended, no assistant turn after it.
    pub fn tokens_ideogram(&self, prompt: &str, refs: bool) -> Result<Vec<u32>> {
        let tpl = if refs {
            TEMPLATE_IDEOGRAM_REFS
        } else {
            TEMPLATE_IDEOGRAM
        };
        self.tokens_in(prompt, tpl, Use::Ideogram)
    }

    fn tokens_in(&self, prompt: &str, tpl: (&str, &str), u: Use) -> Result<Vec<u32>> {
        let text = format!("{}{prompt}{}", tpl.0, tpl.1);
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("text encoder: loaded without a tokenizer".into()))?;
        let enc = tok
            .encode(text.as_str(), false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?;
        let mut ids = enc.get_ids().to_vec();
        if u == Use::Klein && ids.len() < MIN_TOKENS {
            ids.resize(MIN_TOKENS, PAD);
        }
        Ok(ids)
    }

    /// The conditioning for a prompt as FLUX.2 Klein reads it: [tokens, 3 x hidden].
    pub fn encode(&self, e: &Engine, prompt: &str) -> Result<Tensor> {
        self.encode_ids(e, &self.tokens(prompt)?, None)
    }

    /// The conditioning for a prompt as `u` reads it.
    pub fn encode_for(&self, e: &Engine, prompt: &str, u: Use) -> Result<Tensor> {
        self.encode_ids_for(e, &self.tokens_for(prompt, u)?, u, None)
    }

    /// The conditioning for token ids as Klein reads them; `trace` receives the hidden state after each layer it lists.
    pub fn encode_ids(&self, e: &Engine, ids: &[u32], trace: Trace) -> Result<Tensor> {
        self.encode_ids_for(e, ids, Use::Klein, trace)
    }

    /// The conditioning for token ids as `u` reads them; `trace` receives the hidden state after each layer it lists.
    pub fn encode_ids_for(&self, e: &Engine, ids: &[u32], u: Use, trace: Trace) -> Result<Tensor> {
        self.encode_with(e, ids, u, trace, None)
    }

    /// The file's vision tower (Qwen3-VL's), loaded on first use and kept with the encoder.
    pub fn vision(&self, e: &Engine) -> Result<&crate::models::qwen3::vision::Vision> {
        if let Some(v) = self.vision.get() {
            return Ok(v);
        }
        let v = crate::models::qwen3::vision::Vision::load(e, &self.ck.path)?;
        Ok(self.vision.get_or_init(|| v))
    }

    /// Its vision tower, if `vision` has loaded it.
    pub fn vision_loaded(&self) -> Option<&crate::models::qwen3::vision::Vision> {
        self.vision.get()
    }

    /// A vision tower of its own for the caller, freed when dropped (the encoder keeps none).
    pub fn vision_apart(&self, e: &Engine) -> Result<crate::models::qwen3::vision::Vision> {
        crate::models::qwen3::vision::Vision::load(e, &self.ck.path)
    }

    /// Krea 2's template with pictures (Qwen-Image Edit's template):
    /// "Picture i: <|vision_start|><|image_pad|><|vision_end|>" for each, then the prompt.
    pub fn tokens_krea2_pictures(&self, prompt: &str, pictures: usize) -> Result<Vec<u32>> {
        let mut text = String::from(TEMPLATE_EDIT.0);
        for i in 0..pictures {
            text += &format!("Picture {}: <|vision_start|><|image_pad|><|vision_end|>", i + 1);
        }
        text += prompt;
        text += TEMPLATE_EDIT.1;
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("text encoder: loaded without a tokenizer".into()))?;
        let enc = tok
            .encode(text.as_str(), false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Krea 2's conditioning for a prompt with pictures the vision tower has seen (models::qwen3::vision): each
    /// `<|image_pad|>` replaced by its picture's tokens, the positions three-axis (Qwen3-VL's interleaved MRoPE: an
    /// image token at (start, start + row, start + column), the text after it from start + its grid's longer side), and
    /// each picture's deepstack rows added at its tokens after layers 0, 1 and 2. [tokens from the prompt's turn on,
    /// 12 x hidden], the image tokens among them.
    pub fn encode_krea2_pictures(
        &self,
        e: &Engine,
        prompt: &str,
        seen: &[crate::models::qwen3::vision::Seen],
        trace: Trace,
    ) -> Result<Tensor> {
        let ids = self.tokens_krea2_pictures(prompt, seen.len())?;
        Ok(self.encode_pictures(e, &ids, seen, Use::Krea2, trace)?.0)
    }

    /// Qwen-Image 2.1's template with pictures: the user turn starts with
    /// "<image1><|vision_start|><|image_pad|><|vision_end|>" for each picture, joined by spaces, then the prompt (an
    /// empty prompt a space).
    pub fn tokens_qi21_pictures(&self, prompt: &str, pictures: usize) -> Result<Vec<u32>> {
        let refs: Vec<String> = (1..=pictures)
            .map(|i| format!("<image{i}><|vision_start|><|image_pad|><|vision_end|>"))
            .collect();
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let text = format!("{}{}{prompt}{}", TEMPLATE_QI21.0, refs.join(" "), TEMPLATE_QI21.1);
        let tok = self
            .tok
            .as_ref()
            .ok_or_else(|| Error::Checkpoint("text encoder: loaded without a tokenizer".into()))?;
        let enc = tok
            .encode(text.as_str(), false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Qwen-Image 2.1's conditioning for a prompt with pictures the vision tower has seen, when there is also a VAE:
    /// the pictures' tokens run through the encoder and are then dropped (the diffusion model takes each picture's
    /// latent in their place), with each picture's slot, the number of the conditioning's rows before it. With
    /// `keep_vision` (no VAE: the pictures condition through the encoder alone) they stay, and there are no slots.
    pub fn encode_qi21_pictures(
        &self,
        e: &Engine,
        prompt: &str,
        seen: &[crate::models::qwen3::vision::Seen],
        keep_vision: bool,
        trace: Trace,
    ) -> Result<(Tensor, Vec<usize>)> {
        let ids = self.tokens_qi21_pictures(prompt, seen.len())?;
        let (x, spans) = self.encode_pictures(e, &ids, seen, Use::QwenImage21, trace)?;
        if keep_vision || spans.is_empty() {
            return Ok((x, vec![]));
        }
        // (the spans are in the whole sequence; the conditioning starts at the user turn, before the pictures)
        let from = qi21_start(&ids);
        let [rows, d] = x.shape.dims2("conditioning")?;
        let mut keep: Vec<(usize, usize)> = Vec::new();
        let (mut at, mut slots, mut dropped) = (0, Vec::with_capacity(spans.len()), 0);
        for (start, n) in &spans {
            let s = start - from;
            if s > at {
                keep.push((at, s - at));
            }
            slots.push(s - dropped);
            dropped += n;
            at = s + n;
        }
        if rows > at {
            keep.push((at, rows - at));
        }
        let out = Tensor::alloc(&e.dev, DType::F32, [rows - dropped, d])?;
        let mut to = 0;
        for (s, n) in keep {
            ops::copy_cols(e, &x.slice0(s, n)?, &out.slice0(to, n)?, 0)?;
            to += n;
        }
        Ok((out, slots))
    }

    /// `picture_rows` of its file.
    pub(super) fn picture_rows(
        &self,
        e: &Engine,
        ids: &[u32],
        seen: &[crate::models::qwen3::vision::Seen],
    ) -> Result<PictureRows> {
        picture_rows(e, &self.ck, &self.pre, self.d, ids, seen)
    }

    /// The conditioning for token ids with pictures the vision tower has seen (`u`'s), and each picture's span (its
    /// first row in the whole sequence and its tokens).
    pub(crate) fn encode_pictures(
        &self,
        e: &Engine,
        ids: &[u32],
        seen: &[crate::models::qwen3::vision::Seen],
        u: Use,
        trace: Trace,
    ) -> Result<(Tensor, Vec<(usize, usize)>)> {
        let (pics, spans, _) = self.picture_rows(e, ids, seen)?;
        let x = self.encode_with(e, ids, u, trace, Some(&pics))?;
        Ok((x, spans))
    }

    /// `encode_ids_for`, or with pictures: their expanded embeddings, angles and deepstack rows in place of the ids'.
    fn encode_with(
        &self,
        e: &Engine,
        ids: &[u32],
        u: Use,
        mut trace: Trace,
        pics: Option<&Pictures>,
    ) -> Result<Tensor> {
        // MiniMax-H3's runs the layers it loaded (the file's, at most its 50)
        let n = if u == Use::MiniMax {
            self.layers.len()
        } else {
            u.layers()
        };
        ensure!(
            n <= self.layers.len(),
            "text encoder: {} layers loaded, {:?} needs {n}",
            self.layers.len(),
            u
        );
        let t = pics.map_or(ids.len(), |p| p.x.shape.0[0]);
        ensure!(t > 0, "text encoder: no tokens");
        // the prompt's own tokens: those before the padding (the padding's keys are masked; MiniMax-H3's ids are not
        // padded, and may end in the padding token's id)
        let real = ids.iter().rposition(|i| *i != PAD).map_or(1, |p| p + 1);
        let keys = if u == Use::MiniMax || pics.is_some() {
            None
        } else {
            Some(real)
        };
        let run = &self.layers[..n];
        let all: Vec<Weight> = run.iter().flat_map(|l| l.lin.iter().flat_map(Lin::weights)).collect();
        let _pass = self.res.stream(&e.weights, all)?;
        let stream = _pass.is_some();
        let dev = &e.dev;
        let (d, heads, kvh) = (self.d, self.heads, self.kv_heads);
        let mut x = match pics {
            Some(p) => p.x.clone(),
            None => embed(e, &self.ck, &self.pre, ids, d)?,
        };
        let attn = AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: heads / kvh,
            causal: true,
            int8: false,
            int8_pv: false,
            keys,
        };
        let rope = dev.function(&QWEN3, "rope_heads")?;
        let rope_tab = dev.function(&crate::models::qwen3::vision::QWEN3VL, "vl_rope_heads")?;
        let heads_layout = |src: &Tensor, h: usize, rotate: bool| -> Result<Tensor> {
            let o = Tensor::alloc(dev, DType::F32, [h, t, HD])?;
            // (with pictures: each row's own angles, the three-axis positions')
            if let Some(p) = pics {
                let (xp, ap, op, ni, hi, di, ri) = (
                    src.ptr(),
                    p.ang.ptr(),
                    o.ptr(),
                    t as i32,
                    h as i32,
                    HD as i32,
                    rotate as i32,
                );
                launch(
                    dev,
                    &rope_tab,
                    (t as u32, h as u32, 1),
                    (HD / 2) as u32,
                    0,
                    &mut [arg(&xp), arg(&ap), arg(&op), arg(&ni), arg(&hi), arg(&di), arg(&ri)],
                )?;
                return Ok(o);
            }
            let (xp, ip, op, ni, hi, di, ri) = (
                src.ptr(),
                self.invf.ptr(),
                o.ptr(),
                t as i32,
                h as i32,
                HD as i32,
                rotate as i32,
            );
            launch(
                dev,
                &rope,
                (t as u32, h as u32, 1),
                (HD / 2) as u32,
                0,
                &mut [arg(&xp), arg(&ip), arg(&op), arg(&ni), arg(&hi), arg(&di), arg(&ri)],
            )?;
            Ok(o)
        };
        let mut out = Vec::with_capacity(3);
        for (l, layer) in run.iter().enumerate() {
            if (u == Use::Klein && TAPS.contains(&l)) || (u == Use::Krea2 && KREA2_TAPS.contains(&l)) {
                out.push(x.clone());
            }
            let h = ops::rms_norm(e, &x, Some(&layer.in_norm), EPS)?;
            let q = ops::rms_norm(
                e,
                &layer.lin[0].mm(e, &h)?.reshape([t * heads, HD])?,
                Some(&layer.q_norm),
                EPS,
            )?;
            let k = ops::rms_norm(
                e,
                &layer.lin[1].mm(e, &h)?.reshape([t * kvh, HD])?,
                Some(&layer.k_norm),
                EPS,
            )?;
            let v = layer.lin[2].mm(e, &h)?;
            let (qh, kh, vh) = (
                heads_layout(&q, heads, true)?,
                heads_layout(&k, kvh, true)?,
                heads_layout(&v, kvh, false)?,
            );
            let a = Tensor::alloc(dev, DType::F32, [t, heads * HD])?;
            ops::attention_into(e, &qh, &kh, &vh, &a, OutLayout::rows(heads, HD), attn)?;
            x = ops::add(e, &x, &layer.lin[3].mm(e, &a)?)?;
            let h = ops::rms_norm(e, &x, Some(&layer.post_norm), EPS)?;
            let up = layer.lin[5].mm(e, &h)?;
            let down = layer.lin[6].mm_step(e, &layer.lin[4].mm(e, &h)?, Step::SwiGlu { up: &up })?;
            x = ops::add(e, &x, &down)?;
            if let Some((at, got)) = trace.as_mut()
                && at.contains(&l)
            {
                got.push((l, x.clone()));
            }
            if u == Use::Ideogram && IDEOGRAM_TAPS.contains(&l) {
                out.push(x.clone());
            }
            // the pictures' deepstack rows, after the first layers, at their tokens (after the trace: as a hook on the
            // layer sees it)
            if let Some(p) = pics {
                for (start, ds) in &p.spans {
                    if let Some(rows) = ds.get(l) {
                        let n = rows.shape.dims2("deepstack rows")?[0];
                        let v = x.slice0(*start, n)?;
                        ops::copy_cols(e, &ops::add(e, &v, rows)?, &v, 0)?;
                    }
                }
            }
            if stream {
                for w in layer.lin.iter().flat_map(Lin::weights) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        if u == Use::QwenImage21 {
            // from the user turn on (its template's system turn cut off)
            let from = qi21_start(ids);
            return x.slice0(from, t - from);
        }
        if !matches!(u, Use::Klein | Use::Krea2 | Use::Ideogram) {
            return Ok(x);
        }
        // (Ideogram's last tap is the last layer's output, already taken)
        if u != Use::Ideogram {
            out.push(x);
        }
        // [t, d] x n side by side: [t, n d]; Krea 2's from the prompt on (its template's prefix cut off)
        let from = if u == Use::Krea2 { krea2_start(ids) } else { 0 };
        let rows = t - from;
        let o = Tensor::alloc(dev, DType::F32, [rows, out.len() * d])?;
        for (i, s) in out.iter().enumerate() {
            let s = s.slice0(from, rows)?;
            ops::copy_cols(e, &s, &o, i * d)?;
        }
        Ok(o)
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        let all = self.layers.iter().flat_map(|l| l.lin.iter().flat_map(Lin::weights));
        self.res.make_resident(&e.weights, all).map(|_| ())
    }

    /// Whether its weights are on the GPU for good: loaded, or parked and made resident.
    pub fn resident(&self) -> bool {
        !self.res.streams()
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    /// Releases the weights.
    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        for w in self.layers.iter().flat_map(|l| l.lin.iter().flat_map(Lin::weights)) {
            e.weights.free(w)?;
        }
        if let Some(h) = self.head.get() {
            for w in h.weights() {
                e.weights.free(w)?;
            }
        }
        Ok(())
    }
}

/// The tokens' embedding rows, F32 [t, d]: from a bf16 table, or an int8 one with a scale a row (each value q * scale,
/// rounded to bf16, the model's dtype), read from the file a row at a time.
/// Where a file's language model is: `model.language_model.` (Qwen3-VL as its authors store it) or `model.`.
fn prefix(ck: &Checkpoint) -> &'static str {
    if ck.tensors.contains_key("model.language_model.embed_tokens.weight") {
        "model.language_model."
    } else {
        "model."
    }
}

/// RoPE's inverse frequencies for base `theta`, 1 / theta^(2i / 128).
fn inv_freq(theta: f64) -> Vec<f32> {
    (0..HD / 2)
        .map(|i| (1.0 / theta.powf((2 * i) as f64 / HD as f64)) as f32)
        .collect()
}

/// Where Krea 2's conditioning starts in its template's ids: at the second <|im_start|> (the user turn's), past its
/// "user" and newline when they follow.
pub fn krea2_start(ids: &[u32]) -> usize {
    let Some(at) = ids
        .iter()
        .enumerate()
        .filter(|(_, i)| **i == IM_START)
        .nth(1)
        .map(|(p, _)| p)
    else {
        return 0;
    };
    if ids.len() > at + 3 && ids[at + 1] == 872 && ids[at + 2] == 198 {
        at + 3
    } else {
        at
    }
}

/// Where Qwen-Image 2.1's conditioning starts in its template's ids: at the second <|im_start|> (the user turn's), or
/// at the start without one.
pub fn qi21_start(ids: &[u32]) -> usize {
    ids.iter()
        .enumerate()
        .filter(|(_, i)| **i == IM_START)
        .nth(1)
        .map_or(0, |(p, _)| p)
}

/// The rows of token ids with pictures the vision tower has seen: the expanded embeddings (each picture's tokens
/// in place of its pad), each row's RoPE angles (Qwen2-VL's three-axis positions, interleaved), and each picture's
/// deepstack rows; each picture's span (its first row and its tokens); and how far the positions after the last
/// picture run from the rows (a row j after it is at position j + that).
pub(crate) fn picture_rows(
    e: &Engine,
    ck: &Checkpoint,
    pre: &str,
    d: usize,
    ids: &[u32],
    seen: &[crate::models::qwen3::vision::Seen],
) -> Result<PictureRows> {
    // where each picture's tokens go in the expanded sequence
    let mut spans = Vec::with_capacity(seen.len());
    let mut t = 0;
    let mut k = 0;
    for id in ids {
        if *id == IMAGE_PAD && k < seen.len() {
            let n = seen[k].tokens.shape.dims2("image tokens")?[0];
            spans.push((t, n));
            t += n;
            k += 1;
        } else {
            t += 1;
        }
    }
    ensure!(
        k == seen.len(),
        "text encoder: {} images for {k} image tokens",
        seen.len()
    );
    // the embeddings, each picture's tokens in place of its pad
    let text = embed(e, ck, pre, ids, d)?;
    let x = Tensor::alloc(&e.dev, DType::F32, [t, d])?;
    let (mut at, mut k) = (0, 0);
    for (i, id) in ids.iter().enumerate() {
        if *id == IMAGE_PAD && k < seen.len() {
            let n = spans[k].1;
            ops::copy_cols(e, &seen[k].tokens, &x.slice0(at, n)?, 0)?;
            at += n;
            k += 1;
        } else {
            ops::copy_cols(e, &text.slice0(i, 1)?, &x.slice0(at, 1)?, 0)?;
            at += 1;
        }
    }
    // three-axis positions (Qwen2-VL's multimodal RoPE), then the interleaved angles
    let mut pos = vec![[0f32; 3]; t];
    for (i, p) in pos.iter_mut().enumerate() {
        *p = [i as f32; 3];
    }
    let mut offset = 0f32;
    for ((start, n), s) in spans.iter().zip(seen) {
        let (gh, gw) = s.grid;
        let len_max = gh.max(gw) as f32;
        let (start_f, end) = (*start as f32, start + n);
        for (j, p) in pos.iter_mut().enumerate().skip(end) {
            *p = [start_f + len_max + offset + (j - end) as f32; 3];
        }
        for j in 0..*n {
            let base = start_f + offset;
            pos[start + j] = [base, base + (j / gw) as f32, base + (j % gw) as f32];
        }
        offset += len_max - *n as f32;
    }
    let invf: Vec<f32> = inv_freq(THETA_VL);
    let mut ang = Vec::with_capacity(t * HD / 2);
    for p in &pos {
        for (j, f) in invf.iter().enumerate() {
            // (T by default; H at 1, 4, .. 58; W at 2, 5, .. 59: rope_dims (24, 20, 20) interleaved)
            let axis = if j < 60 && j % 3 == 1 {
                1
            } else if j < 60 && j % 3 == 2 {
                2
            } else {
                0
            };
            ang.push(p[axis] * f);
        }
    }
    let pics = Pictures {
        x,
        ang: Tensor::from_f32(&e.dev, [t, HD / 2], &ang)?,
        spans: spans
            .iter()
            .zip(seen)
            .map(|(sp, s)| (sp.0, s.deepstack.clone()))
            .collect(),
    };
    Ok((pics, spans, offset))
}

pub(crate) fn embed(e: &Engine, ck: &Checkpoint, pre: &str, ids: &[u32], d: usize) -> Result<Tensor> {
    use crate::fileio::ReadAt;
    let emb = ck.get(&format!("{pre}embed_tokens.weight"))?;
    let f = std::fs::File::open(&ck.path)?;
    let t = ids.len();
    for id in ids {
        ensure!((*id as usize) < emb.shape[0], "token id {id} past the vocabulary");
    }
    if emb.dtype == FileDType::BF16 {
        let mut rows = vec![0u8; t * d * 2];
        for (i, id) in ids.iter().enumerate() {
            f.read_exact_at(
                &mut rows[i * d * 2..(i + 1) * d * 2],
                emb.offset + *id as u64 * (d as u64 * 2),
            )?;
        }
        return ops::cast(e, &Tensor::from_bytes(&e.dev, DType::BF16, [t, d], &rows)?, DType::F32);
    }
    let sc = ck.get(&format!("{pre}embed_tokens.weight_scale"))?;
    // (an int8 convrot table's rows are rotated: rotated back before the rounding)
    let rotated =
        crate::models::linear::format_of(ck, &format!("{pre}embed_tokens")) == Ok(crate::models::linear::Format::Int8);
    ensure!(
        !rotated || d.is_multiple_of(256),
        "text encoder: an int8 convrot embedding {d} wide, not whole groups of 256"
    );
    let mut out = vec![0f32; t * d];
    let (mut row, mut s4) = (vec![0u8; d], [0u8; 4]);
    for (i, id) in ids.iter().enumerate() {
        f.read_exact_at(&mut row, emb.offset + *id as u64 * d as u64)?;
        f.read_exact_at(&mut s4, sc.offset + *id as u64 * 4)?;
        let s = f32::from_le_bytes(s4);
        let o = &mut out[i * d..(i + 1) * d];
        for (o, q) in o.iter_mut().zip(&row) {
            *o = *q as i8 as f32 * s;
        }
        if rotated {
            crate::models::moss::hadamard(o);
        }
        for v in o.iter_mut() {
            *v = crate::models::linear::bf16_round(*v);
        }
    }
    Tensor::from_f32(&e.dev, [t, d], &out)
}
