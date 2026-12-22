//! The Qwen text models' forward passes on small models of the same layouts the test writes (random weights):
//! - the Qwen3 text encoder (Klein's and Z-Image's): 36 layers 128 wide (two query heads of 128, one key/value head),
//!   the layers' linears bf16, fp8 and NVFP4 in turn (each expanded to bf16 for its product), its vocabulary the real
//!   one's size (the padding token is past 151k; the file is sparse), its embedding small. 32 token ids encoded as
//!   Klein reads them (the hidden states before layers 9, 18 and 27, the prompt padded) and as Z-Image reads them
//!   (after layer 34).
//! - the Qwen3.5 language model (Generate text): 1024 wide, three Gated DeltaNet layers and one gated full-attention
//!   layer (head size 256), its linears NVFP4, int8 and W4A8; a prompt of 64 tokens, then 3 tokens decoded greedily,
//!   the logits of each step.
//!
//! Each pinned to a recorded fingerprint; loaded, parked and streamed, and made resident, each gives the same bits.

mod common;
mod synth;
use common::*;
use synth::*;

use pixelago_engine::Residency;
use pixelago_engine::models::qwen3::te::{PAD, TextEncoder, Use};
use pixelago_engine::models::qwen35::lm::Lm;

/// A word-level tokenizer of one token (the encoder is given ids; loading it wants a tokenizer).
const TOKENIZER: &str = r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
  "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
  "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"}}"#;

const TE_D: usize = 128;
const TE_LAYERS: usize = 36;
/// the prompt's tokens (positions far enough from 0 that a change to RoPE's frequencies turns them visibly)
const TE_IDS: usize = 32;

fn small_qwen3(path: &std::path::Path) {
    let mut r = Rng::new(41);
    let mut st = St::default();
    // (the embedding: the first 64 rows and the padding's, the rest zeros, never read; small, RMS about 0.006, so the
    // first layer's norms see a variance of which EPS (1e-6) is a visible part)
    let vocab = PAD as usize + 1;
    let mut emb = vec![0u8; vocab * TE_D * 2];
    for row in (0..64).chain([PAD as usize]) {
        for c in 0..TE_D {
            let b = bf16(0.01 * r.f32()).to_le_bytes();
            emb[(row * TE_D + c) * 2..][..2].copy_from_slice(&b);
        }
    }
    st.raw("model.embed_tokens.weight", "BF16", vec![vocab, TE_D], emb);
    for l in 0..TE_LAYERS {
        let p = format!("model.layers.{l}");
        let f = [Fmt::Bf16, Fmt::Fp8, Fmt::Nvfp4][l % 3];
        for (n, rows, k) in [
            ("self_attn.q_proj", 256, TE_D),
            ("self_attn.k_proj", 128, TE_D),
            ("self_attn.v_proj", 128, TE_D),
            ("self_attn.o_proj", TE_D, 256),
            ("mlp.gate_proj", 256, TE_D),
            ("mlp.up_proj", 256, TE_D),
            ("mlp.down_proj", TE_D, 256),
        ] {
            // (a small residual branch, as a trained model's: 36 layers of it stay of the embedding's order)
            st.linear(&mut r, &format!("{p}.{n}"), rows, k, f, 0.01);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            st.vec(&mut r, format!("{p}.{n}.weight"), vec![TE_D], 0.5, 0.2, false);
        }
        for n in ["q_norm", "k_norm"] {
            st.vec(&mut r, format!("{p}.self_attn.{n}.weight"), vec![128], 1.0, 0.3, false);
        }
    }
    st.vec(&mut r, "model.norm.weight", vec![TE_D], 1.0, 0.2, false);
    st.write(path);
}

#[test]
fn qwen3_text_encoder_pinned_streamed_and_resident_alike() {
    let (file, tok) = (Tmp::new("qwen3", "safetensors"), Tmp::new("qwen3-tokenizer", "json"));
    small_qwen3(&file.0);
    std::fs::write(&tok.0, TOKENIZER).unwrap();
    let Some(e) = engine() else { return };
    let mut r = Rng::new(43);
    let ids: Vec<u32> = (0..TE_IDS).map(|_| (r.next_u64() % 64) as u32).collect();
    // (Klein's: padded, the padding's keys masked)
    let padded: Vec<u32> = ids.iter().copied().chain([PAD; 4]).collect();
    let run = |te: &TextEncoder| -> Vec<f32> {
        let k = te.encode_ids_for(&e, &padded, Use::Klein, None).unwrap();
        assert_eq!(k.shape.0, [TE_IDS + 4, 3 * TE_D]);
        let z = te.encode_ids_for(&e, &ids, Use::ZImage, None).unwrap();
        assert_eq!(z.shape.0, [TE_IDS, TE_D]);
        let mut out = k.to_f32().unwrap();
        out.extend(z.to_f32().unwrap());
        out
    };
    let te = TextEncoder::load_as(&e, &file.0, &tok.0, Residency::Load, Use::ZImage.layers()).unwrap();
    let got = run(&te);
    drop(te);
    let (klein, zimage) = got.split_at((TE_IDS + 4) * 3 * TE_D);
    pin_or_show(
        "Qwen3 as Klein reads it",
        klein,
        &[
            13824.0,
            -0.2934317005009588,
            2.1134975989196527,
            2.6776135978501836,
            -0.7694483995437622,
            3.0296437740325928,
            -0.9128518104553223,
            4.107555866241455,
            -0.8892322778701782,
            3.810533046722412,
            -0.5504393577575684,
            4.001597881317139,
        ],
        2e-3,
    );
    pin_or_show(
        "Qwen3 as Z-Image reads it",
        zimage,
        &[
            4096.0,
            -0.3601874530522764,
            3.1875306115980493,
            3.923947996031727,
            1.8486354351043701,
            0.7520307898521423,
            1.9432661533355713,
            3.149280071258545,
            2.836493968963623,
            1.8041794300079346,
            2.788494110107422,
            2.3010659217834473,
        ],
        2e-3,
    );

    let parked = TextEncoder::load_as(&e, &file.0, &tok.0, Residency::Park, Use::ZImage.layers()).unwrap();
    assert!(bits(&run(&parked)) == bits(&got), "streamed, the states differ");
    parked.make_resident(&e).unwrap();
    assert!(bits(&run(&parked)) == bits(&got), "resident, the states differ");
}

const LM_D: usize = 1024;
const LM_FFN: usize = 1024;
const VOCAB: usize = 512;
/// the prompt's tokens (positions far enough from 0 that a change to RoPE's frequencies turns them visibly)
const PROMPT: usize = 64;

fn small_qwen35(path: &std::path::Path) {
    let mut r = Rng::new(51);
    let mut st = St::default();
    let config = serde_json::json!({
        "hidden_size": LM_D, "num_hidden_layers": 4, "intermediate_size": LM_FFN, "vocab_size": VOCAB,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256, "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000.0, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_num_key_heads": 1, "linear_num_value_heads": 2, "rms_norm_eps": 1e-6, "attn_output_gate": true,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    });
    st.meta.push(("config".into(), config.to_string()));
    let pre = "model.language_model.";
    st.vec(
        &mut r,
        format!("{pre}embed_tokens.weight"),
        vec![VOCAB, LM_D],
        0.0,
        1.0,
        false,
    );
    // layer 0 NVFP4, 1 int8, 2 W4A8 (its 256-column out_proj NVFP4: W4A8 takes whole 1024s), 3 (full attention)
    // NVFP4 attention and an int8 MLP
    let (conv, vd) = (2 * 128 + 2 * 128, 2 * 128);
    for l in 0..4 {
        let p = format!("{pre}layers.{l}.");
        let (mix, mlp) = match l {
            0 => (Fmt::Nvfp4, Fmt::Nvfp4),
            1 => (Fmt::LmInt8, Fmt::LmInt8),
            2 => (Fmt::W4a8, Fmt::W4a8),
            _ => (Fmt::Nvfp4, Fmt::LmInt8),
        };
        if l < 3 {
            let a = format!("{p}linear_attn.");
            st.linear(&mut r, &format!("{a}in_proj_qkv"), conv, LM_D, mix, 0.0);
            st.linear(&mut r, &format!("{a}in_proj_z"), vd, LM_D, mix, 0.0);
            let out = if mix == Fmt::W4a8 { Fmt::Nvfp4 } else { mix };
            st.linear(&mut r, &format!("{a}out_proj"), LM_D, vd, out, 0.0);
            st.linear(&mut r, &format!("{a}in_proj_a"), 2, LM_D, Fmt::Bf16, 0.0);
            st.linear(&mut r, &format!("{a}in_proj_b"), 2, LM_D, Fmt::Bf16, 0.0);
            st.vec(&mut r, format!("{a}conv1d.weight"), vec![conv, 1, 4], 0.0, 0.6, false);
            st.vec(&mut r, format!("{a}A_log"), vec![2], 0.0, 1.0, true);
            st.vec(&mut r, format!("{a}dt_bias"), vec![2], 0.0, 1.0, true);
            st.vec(&mut r, format!("{a}norm.weight"), vec![128], 1.0, 0.2, true);
        } else {
            let a = format!("{p}self_attn.");
            st.linear(&mut r, &format!("{a}q_proj"), 2 * 2 * 256, LM_D, mix, 0.0);
            st.linear(&mut r, &format!("{a}k_proj"), 256, LM_D, mix, 0.0);
            st.linear(&mut r, &format!("{a}v_proj"), 256, LM_D, mix, 0.0);
            st.linear(&mut r, &format!("{a}o_proj"), LM_D, 2 * 256, mix, 0.0);
            st.vec(&mut r, format!("{a}q_norm.weight"), vec![256], 0.0, 0.2, false);
            st.vec(&mut r, format!("{a}k_norm.weight"), vec![256], 0.0, 0.2, false);
        }
        st.linear(&mut r, &format!("{p}mlp.gate_proj"), LM_FFN, LM_D, mlp, 0.0);
        st.linear(&mut r, &format!("{p}mlp.up_proj"), LM_FFN, LM_D, mlp, 0.0);
        st.linear(&mut r, &format!("{p}mlp.down_proj"), LM_D, LM_FFN, mlp, 0.0);
        st.vec(
            &mut r,
            format!("{p}input_layernorm.weight"),
            vec![LM_D],
            0.0,
            0.2,
            false,
        );
        st.vec(
            &mut r,
            format!("{p}post_attention_layernorm.weight"),
            vec![LM_D],
            0.0,
            0.2,
            false,
        );
    }
    st.vec(&mut r, format!("{pre}norm.weight"), vec![LM_D], 0.0, 0.2, false);
    st.linear(&mut r, "lm_head", VOCAB, LM_D, Fmt::Nvfp4, 0.0);
    st.write(path);
}

/// The logits of the prompt's last token and of 3 tokens decoded greedily after it, and those tokens.
fn generate(e: &pixelago_engine::Engine, lm: &Lm, prompt: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut s = lm.state(e, prompt.len() + 4).unwrap();
    let h = lm.forward(e, &mut s, prompt).unwrap();
    assert_eq!(h.shape.0, [prompt.len(), LM_D]);
    let mut logits = lm.logits(e, &h).unwrap().pop().unwrap();
    let (mut all, mut tokens) = (vec![], vec![]);
    for _ in 0..3 {
        let next = (0..VOCAB).max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap() as u32;
        all.extend_from_slice(&logits);
        tokens.push(next);
        let h = lm.forward(e, &mut s, &[next]).unwrap();
        logits = lm.logits(e, &h).unwrap().pop().unwrap();
    }
    all.extend_from_slice(&logits);
    (all, tokens)
}

#[test]
fn qwen35_language_model_pinned_streamed_and_resident_alike() {
    let file = Tmp::new("qwen35", "safetensors");
    small_qwen35(&file.0);
    let Some(e) = engine() else { return };
    let mut r = Rng::new(53);
    let prompt: Vec<u32> = (0..PROMPT).map(|_| (r.next_u64() % VOCAB as u64) as u32).collect();
    let lm = Lm::load_as(&e, &file.0, Residency::Load).unwrap();
    let (got, tokens) = generate(&e, &lm, &prompt);
    drop(lm);
    eprintln!("greedy tokens: {tokens:?}");
    pin_or_show(
        "Qwen3.5 logits",
        &got,
        &[
            2048.0,
            0.03511751176301914,
            0.8933134837952821,
            1.1177125904120337,
            -0.23674188554286957,
            -0.8045094609260559,
            -1.3689855337142944,
            -2.82114839553833,
            -0.9646180272102356,
            -1.4073708057403564,
            1.2879797220230103,
            0.27070558071136475,
        ],
        2e-3,
    );

    let parked = Lm::load_as(&e, &file.0, Residency::Park).unwrap();
    assert!(
        generate(&e, &parked, &prompt) == (got.clone(), tokens.clone()),
        "streamed, the logits differ"
    );
    parked.make_resident(&e).unwrap();
    assert!(
        generate(&e, &parked, &prompt) == (got, tokens),
        "resident, the logits differ"
    );
}

/// A file in which one tensor is not the size the model reads it at is refused as it is loaded: the kernels read each
/// product, scale, norm and bias by the model's sizes, so such a tensor would be read past its end.
#[test]
fn a_tensor_that_is_not_the_models_size_is_refused() {
    let Some(e) = engine() else { return };
    let file = Tmp::new("qwen35-sizes", "safetensors");
    small_qwen35(&file.0);
    let pre = "model.language_model.";
    for (name, shape) in [
        (format!("{pre}norm.weight"), vec![LM_D - 1]),
        (format!("{pre}layers.0.input_layernorm.weight"), vec![LM_D - 1]),
        (format!("{pre}layers.1.post_attention_layernorm.weight"), vec![LM_D + 1]),
        (format!("{pre}layers.0.linear_attn.A_log"), vec![1]),
        (format!("{pre}layers.0.linear_attn.dt_bias"), vec![3]),
        (format!("{pre}layers.0.linear_attn.norm.weight"), vec![64]),
        (format!("{pre}layers.0.linear_attn.in_proj_a.weight"), vec![1, LM_D]),
        // the head (NVFP4: two values a byte): fewer rows than the vocabulary, and too few block scales
        ("lm_head.weight".to_string(), vec![VOCAB - 128, LM_D / 2]),
        ("lm_head.weight_scale".to_string(), vec![128, 16]),
    ] {
        let said = refusal(&file.0, &name, &shape, |p| Lm::load_as(&e, p, Residency::Load));
        assert!(said.is_some(), "{name} as {shape:?} was loaded");
    }
    // every linear of every layer, in whichever format the file has it: one row fewer
    let ck = pixelago_engine::safetensors::Checkpoint::open(&file.0).unwrap();
    let linears: Vec<(String, Vec<usize>)> = ck
        .tensors
        .iter()
        .filter(|(n, t)| n.contains("_proj") && n.ends_with(".weight") && t.shape.len() == 2)
        .map(|(n, t)| (n.clone(), vec![t.shape[0] - 1, t.shape[1]]))
        .collect();
    assert!(linears.len() >= 10, "{}", linears.len());
    for (name, shape) in linears {
        let said = refusal(&file.0, &name, &shape, |p| Lm::load_as(&e, p, Residency::Load));
        assert!(said.is_some(), "{name} as {shape:?} was loaded");
    }
    // the Qwen3 text encoder: a layer's linears, a row fewer
    let (file, tok) = (Tmp::new("qwen3-sizes", "safetensors"), Tmp::new("qwen3-sizes", "json"));
    small_qwen3(&file.0);
    std::fs::write(&tok.0, TOKENIZER).unwrap();
    let ck = pixelago_engine::safetensors::Checkpoint::open(&file.0).unwrap();
    let linears: Vec<(String, Vec<usize>)> = ck
        .tensors
        .iter()
        .filter(|(n, t)| {
            n.starts_with("model.layers.1.") && n.contains("_proj") && n.ends_with(".weight") && t.shape.len() == 2
        })
        .map(|(n, t)| (n.clone(), vec![t.shape[0] - 1, t.shape[1]]))
        .collect();
    assert_eq!(linears.len(), 7);
    for (name, shape) in linears {
        let said = refusal(&file.0, &name, &shape, |p| {
            TextEncoder::load_as(&e, p, &tok.0, Residency::Load, Use::ZImage.layers())
        });
        assert!(said.is_some(), "{name} as {shape:?} was loaded");
    }
}
