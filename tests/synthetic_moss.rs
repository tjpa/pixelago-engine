//! MOSS-Image's DiT and text encoder on tiny checkpoints the test writes (random weights, the real files' layout: int8
//! convrot linears with their F32 row scales and format tags, BF16 norms and small linears), loaded through `load_as`
//! as the real files are: their forward passes pinned to recorded fingerprints, and streamed (parked) and resident
//! giving the same bits. They run on any CUDA GPU without the real checkpoints (a refactor of the model code, the
//! weight store or the linears is checked here before the smoke tests on the real files).

mod common;
use common::*;

use pixelago_engine::formats::{Part, recognise};
use pixelago_engine::models::moss::{dit::Dit, te::TextEncoder};
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::{Engine, Residency, Tensor};

/// A tensor as the file stores it: F32, BF16 (rounded to nearest even), I8 or U8 bytes.
enum Data {
    F32(Vec<f32>),
    Bf16(Vec<f32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
}

impl Data {
    fn dtype(&self) -> &'static str {
        match self {
            Data::F32(_) => "F32",
            Data::Bf16(_) => "BF16",
            Data::I8(_) => "I8",
            Data::U8(_) => "U8",
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Data::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::Bf16(v) => v
                .iter()
                .flat_map(|x| {
                    let b = x.to_bits();
                    (((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes()
                })
                .collect(),
            Data::I8(v) => v.iter().map(|x| *x as u8).collect(),
            Data::U8(v) => v.clone(),
        }
    }
}

/// writes a .safetensors file: (name, shape, data)
fn write_st(path: &std::path::Path, tensors: &[(String, Vec<usize>, Data)]) {
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, shape, d) in tensors {
        let b = d.bytes();
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": d.dtype(), "shape": shape, "data_offsets": [body.len(), body.len() + b.len()]}),
        );
        body.extend(b);
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend(body);
    std::fs::write(path, out).unwrap();
}

/// A checkpoint's tensors as they are made, with random values.
struct Gen {
    r: Rng,
    t: Vec<(String, Vec<usize>, Data)>,
}

impl Gen {
    fn new(seed: u64) -> Gen {
        Gen {
            r: Rng::new(seed),
            t: vec![],
        }
    }

    fn vals(&mut self, n: usize, scale: f32, shift: f32) -> Vec<f32> {
        (0..n).map(|_| self.r.f32() * scale + shift).collect()
    }

    /// a BF16 tensor, uniform in shift +- scale
    fn bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, shift: f32) {
        let v = self.vals(shape.iter().product(), scale, shift);
        self.t.push((name, shape, Data::Bf16(v)));
    }

    fn f32(&mut self, name: String, shape: Vec<usize>, scale: f32, shift: f32) {
        let v = self.vals(shape.iter().product(), scale, shift);
        self.t.push((name, shape, Data::F32(v)));
    }

    /// a BF16 linear [n, k] scaled to keep its outputs about the size of its inputs, with a bias if asked
    fn linear(&mut self, p: &str, n: usize, k: usize, bias: bool) {
        self.bf16(format!("{p}.weight"), vec![n, k], 1.0 / (k as f32).sqrt(), 0.0);
        if bias {
            self.bf16(format!("{p}.bias"), vec![n], 0.05, 0.0);
        }
    }

    /// an int8 convrot linear [n, k] in the `comfy_quant` format: I8 weights, F32 scales [n, 1], the format tag
    fn int8(&mut self, p: &str, n: usize, k: usize) {
        let w: Vec<i8> = (0..n * k).map(|_| self.r.i8().max(-127)).collect();
        // (uniform int8 has an RMS of about 73: the dequantized rows' scale about 1 / sqrt(k))
        let s = self.vals(n, 0.2 / (73.0 * (k as f32).sqrt()), 1.0 / (73.0 * (k as f32).sqrt()));
        self.t.push((format!("{p}.weight"), vec![n, k], Data::I8(w)));
        self.t.push((format!("{p}.weight_scale"), vec![n, 1], Data::F32(s)));
        let tag = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.to_vec();
        self.t
            .push((format!("{p}.comfy_quant"), vec![tag.len()], Data::U8(tag)));
    }
}

// the tiny DiT: width 256 (2 heads of 128), FFN 512, 2 blocks, text states 512 wide
const D: usize = 256;
const FFN: usize = 512;
const LAYERS: usize = 2;
const TEXT_DIM: usize = 512;

fn tiny_dit(path: &std::path::Path) {
    let mut g = Gen::new(21);
    for l in 0..LAYERS {
        let p = format!("layers.{l}");
        for (n, o, i) in [
            ("qkv", 3 * D, D),
            ("o", D, D),
            ("ffn_up_gate", 2 * FFN, D),
            ("ffn_down", D, FFN),
        ] {
            g.int8(&format!("{p}.proj.{n}"), o, i);
        }
        g.bf16(format!("{p}.norm1.weight"), vec![D], 0.1, 1.0);
        g.bf16(format!("{p}.norm2.weight"), vec![D], 0.1, 1.0);
        g.bf16(format!("{p}.q_norm.weight"), vec![128], 0.1, 1.0);
        g.bf16(format!("{p}.k_norm.weight"), vec![128], 0.1, 1.0);
    }
    for b in 0..2 {
        let p = format!("text_embedder.blocks.{b}");
        g.bf16(format!("{p}.norm1.weight"), vec![D], 0.1, 1.0);
        g.bf16(format!("{p}.norm2.weight"), vec![D], 0.1, 1.0);
        g.bf16(format!("{p}.q_norm.weight"), vec![128], 0.1, 1.0);
        g.bf16(format!("{p}.k_norm.weight"), vec![128], 0.1, 1.0);
        g.linear(&format!("{p}.qkv"), 3 * D, D, true);
        g.linear(&format!("{p}.proj"), D, D, true);
        g.linear(&format!("{p}.ffn_up"), FFN, D, true);
        g.linear(&format!("{p}.ffn_gate"), FFN, D, true);
        g.linear(&format!("{p}.ffn_down"), D, FFN, true);
    }
    g.linear("text_embedder.proj", D, TEXT_DIM, true);
    g.linear("video_embedder", D, 128, true);
    g.linear("time_embedding.0", D, 256, true);
    g.linear("time_embedding.2", D, D, true);
    // (the blocks' gates of order 1, so that the blocks weigh in the output; the head's shift and scale small)
    g.linear("shared_block_modulation", 6 * D, D, false);
    g.bf16("shared_block_modulation.bias".into(), vec![6 * D], 0.5, 0.0);
    g.bf16(
        "video_head_modulation.weight".into(),
        vec![2 * D, D],
        0.2 / (D as f32).sqrt(),
        0.0,
    );
    g.bf16("video_head_modulation.bias".into(), vec![2 * D], 0.05, 0.0);
    g.bf16("final_norm_video.weight".into(), vec![D], 0.1, 1.0);
    g.linear("final_linear_video", 128, D, false);
    g.f32("rope.bands".into(), vec![16], 0.5, 0.5);
    write_st(path, &g.t);
}

// the tiny text encoder: width 512, 4 layers (3 DeltaNet, the 4th gated attention), MLP 768; attention 2 query heads
// and 1 key/value head of 256; DeltaNet 2 key and 4 value heads of 128; 64 tokens
const TD: usize = 512;
const TFFN: usize = 768;
const TLAYERS: usize = 4;
const VOCAB: usize = 64;
const PRE: &str = "model.language_model";

fn tiny_te(path: &std::path::Path) {
    let mut g = Gen::new(35);
    let (heads, kv_heads, k_heads, v_heads) = (2, 1, 2, 4);
    let conv = 2 * k_heads * 128 + v_heads * 128;
    // the embedding table: int8 rows (rotated) with their scales
    let emb: Vec<i8> = (0..VOCAB * TD).map(|_| g.r.i8().max(-127)).collect();
    g.t.push((format!("{PRE}.embed_tokens.weight"), vec![VOCAB, TD], Data::I8(emb)));
    let s = g.vals(VOCAB, 0.002, 0.01);
    g.t.push((format!("{PRE}.embed_tokens.weight_scale"), vec![VOCAB, 1], Data::F32(s)));
    for l in 0..TLAYERS {
        let p = format!("{PRE}.layers.{l}");
        // RMSNorm weights are stored as w for (1 + w)
        g.bf16(format!("{p}.input_layernorm.weight"), vec![TD], 0.1, 0.0);
        g.bf16(format!("{p}.post_attention_layernorm.weight"), vec![TD], 0.1, 0.0);
        if (l + 1) % 4 == 0 {
            let a = format!("{p}.self_attn");
            g.int8(&format!("{a}.q_proj"), 2 * heads * 256, TD);
            g.int8(&format!("{a}.k_proj"), kv_heads * 256, TD);
            g.int8(&format!("{a}.v_proj"), kv_heads * 256, TD);
            g.int8(&format!("{a}.o_proj"), TD, heads * 256);
            g.bf16(format!("{a}.q_norm.weight"), vec![256], 0.1, 0.0);
            g.bf16(format!("{a}.k_norm.weight"), vec![256], 0.1, 0.0);
        } else {
            let a = format!("{p}.linear_attn");
            g.int8(&format!("{a}.in_proj_qkv"), conv, TD);
            g.int8(&format!("{a}.in_proj_z"), v_heads * 128, TD);
            g.int8(&format!("{a}.out_proj"), TD, v_heads * 128);
            g.bf16(
                format!("{a}.in_proj_a.weight"),
                vec![v_heads, TD],
                1.0 / (TD as f32).sqrt(),
                0.0,
            );
            g.bf16(
                format!("{a}.in_proj_b.weight"),
                vec![v_heads, TD],
                1.0 / (TD as f32).sqrt(),
                0.0,
            );
            g.bf16(format!("{a}.conv1d.weight"), vec![conv, 1, 4], 0.5, 0.0);
            g.f32(format!("{a}.A_log"), vec![v_heads], 0.5, 0.0);
            g.bf16(format!("{a}.dt_bias"), vec![v_heads], 0.5, 0.5);
            g.f32(format!("{a}.norm.weight"), vec![128], 0.1, 1.0);
        }
        g.int8(&format!("{p}.mlp.gate_proj"), TFFN, TD);
        g.int8(&format!("{p}.mlp.up_proj"), TFFN, TD);
        g.int8(&format!("{p}.mlp.down_proj"), TD, TFFN);
    }
    g.bf16(format!("{PRE}.norm.weight"), vec![TD], 0.1, 0.0);
    write_st(path, &g.t);
}

/// A tokenizer file the encoder loads (it encodes ids here, not text): one word.
fn tiny_tokenizer(path: &std::path::Path) {
    let tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}
    });
    std::fs::write(path, serde_json::to_vec(&tok).unwrap()).unwrap();
}

fn temp(what: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("pixelago-synth-moss-{what}-{}", std::process::id()))
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// One step of the DiT on a 4 x 4 latent with 5 text tokens (at sigma 0.7).
fn dit_step(e: &Engine, dit: &Dit, lat: &Tensor, ctx: &Tensor) -> Tensor {
    dit.forward(e, lat, 0.7, ctx, None, None, None).unwrap()
}

// The recorded fingerprints (`common::pin`). Int8 activations and weights, F32 elsewhere. Inputs moved by 1e-6
// (rounding's size) moved no figure by more than 6e-6 of the RMS; the smallest arithmetic changes tried (RoPE theta
// 1e7 -> 1e6 in the encoder, the DiT's situ cap 25 -> 20) by 0.015 and 0.017 of it, the others by 0.04 to 1.8.
const DIT_PIN: &[f64] = &[
    2048.0,
    -0.0019059303283484041,
    0.4484758712317216,
    0.5582039720182662,
    -0.9329477548599243,
    0.394597589969635,
    0.9574325084686279,
    -0.15180766582489014,
    0.24548882246017456,
    0.18239188194274902,
    -0.2259736955165863,
    -0.5550680160522461,
];
const TE_PIN: &[f64] = &[
    3584.0,
    0.01652861392939745,
    0.8009419245821131,
    1.0021449340675381,
    -0.6330417394638062,
    -1.3254810571670532,
    -1.2577673196792603,
    0.739124596118927,
    1.2489607334136963,
    -0.9887832403182983,
    0.010321131907403469,
    0.788017213344574,
];
const TOL: f64 = 5e-3;

/// A file whose block linears are not int8 runs its blocks on the shared linear, through the same kernels in their
/// F32 mode: with every block linear the int8 one rewritten in bf16, a step is the int8 model's up to the rounding of
/// the products' inputs (int8 there, bf16 here); loaded and streamed alike.
#[test]
fn moss_dit_runs_shared_when_not_all_int8() {
    let (path, b16) = (temp("dit-i8.safetensors"), temp("dit-bf16.safetensors"));
    tiny_dit(&path);
    int8_as_bf16(&path, &b16, |pre| pre.starts_with("layers."));
    assert_eq!(
        recognise(Part::DiffusionModel, &Checkpoint::open(&b16).unwrap()),
        Ok("MOSS-Image")
    );
    let Some(e) = engine() else {
        let _ = (std::fs::remove_file(&path), std::fs::remove_file(&b16));
        return;
    };
    let mut r = Rng::new(7);
    let lat = Tensor::from_f32(&e.dev, [128, 4, 4], &r.vec_f32(128 * 16)).unwrap();
    let ctx = Tensor::from_f32(&e.dev, [5, TEXT_DIM], &r.vec_f32(5 * TEXT_DIM)).unwrap();
    let dit = Dit::load_as(&e, &path, Residency::Load).unwrap();
    let want = dit_step(&e, &dit, &lat, &ctx).to_f32().unwrap();
    drop(dit);
    let dit = Dit::load_as(&e, &b16, Residency::Load).unwrap();
    let out = dit_step(&e, &dit, &lat, &ctx);
    let got = out.to_f32().unwrap();
    drop(dit);
    let want64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
    let r = rel_l2(&got, &want64);
    assert!(r > 0.0 && r < 2e-2, "relative L2 to the int8 model {r:.3e}");
    let dit = Dit::load_as(&e, &b16, Residency::Park).unwrap();
    assert!(
        bits(&dit_step(&e, &dit, &lat, &ctx)) == bits(&out),
        "streamed, the step differs"
    );
    drop(dit);
    let _ = (std::fs::remove_file(&path), std::fs::remove_file(&b16));
}

#[test]
fn moss_dit_tiny_forward_pinned_streamed_and_resident_alike() {
    let path = temp("dit.safetensors");
    tiny_dit(&path);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::DiffusionModel, &ck), Ok("MOSS-Image"));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let mut r = Rng::new(7);
    let lat = Tensor::from_f32(&e.dev, [128, 4, 4], &r.vec_f32(128 * 16)).unwrap();
    let ctx = Tensor::from_f32(&e.dev, [5, TEXT_DIM], &r.vec_f32(5 * TEXT_DIM)).unwrap();

    // loaded
    let dit = Dit::load_as(&e, &path, Residency::Load).unwrap();
    let out = dit_step(&e, &dit, &lat, &ctx);
    assert_eq!(out.shape.0, [128, 4, 4]);
    let want = bits(&out);
    drop(dit);

    // parked and streamed, then made resident, then evicted again: the same bits
    let dit = Dit::load_as(&e, &path, Residency::Park).unwrap();
    assert!(
        bits(&dit_step(&e, &dit, &lat, &ctx)) == want,
        "streamed, the step differs"
    );
    dit.make_resident(&e).unwrap();
    assert!(
        bits(&dit_step(&e, &dit, &lat, &ctx)) == want,
        "resident, the step differs"
    );
    dit.evict(&e).unwrap();
    assert!(
        bits(&dit_step(&e, &dit, &lat, &ctx)) == want,
        "evicted, the step differs"
    );
    drop(dit);
    let _ = std::fs::remove_file(&path);
    pin("moss dit step", &out.to_f32().unwrap(), DIT_PIN, TOL);
}

#[test]
fn moss_text_encoder_tiny_encode_pinned_streamed_and_resident_alike() {
    let (path, tok) = (temp("te.safetensors"), temp("tok.json"));
    tiny_te(&path);
    tiny_tokenizer(&tok);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::TextEncoder, &ck), Ok("MOSS-Image"));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&tok);
        return;
    };
    let ids = [3u32, 17, 42, 5, 60, 9, 1];

    // loaded
    let te = TextEncoder::load_as(&e, &path, &tok, Residency::Load).unwrap();
    let out = te.encode_ids(&e, &ids, &mut None).unwrap();
    assert_eq!(out.shape.0, [ids.len(), TD]);
    let want = bits(&out);
    drop(te);

    // parked and streamed, then made resident: the same bits
    let te = TextEncoder::load_as(&e, &path, &tok, Residency::Park).unwrap();
    let enc = || bits(&te.encode_ids(&e, &ids, &mut None).unwrap());
    assert!(enc() == want, "streamed, the states differ");
    te.make_resident(&e).unwrap();
    assert!(enc() == want, "resident, the states differ");
    te.evict(&e).unwrap();
    drop(te);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&tok);
    pin("moss text encoder", &out.to_f32().unwrap(), TE_PIN, TOL);
}

/// A file in which one tensor is not the size the model reads it at is refused as it is loaded: the kernels read each
/// product, scale, norm and bias by the model's sizes, so such a tensor would be read past its end.
#[test]
fn a_tensor_that_is_not_the_models_size_is_refused() {
    let Some(e) = engine() else { return };
    let path = temp("dit-sizes.safetensors");
    tiny_dit(&path);
    for (name, shape) in [
        ("layers.1.proj.qkv.weight", vec![3 * D - 256, D]),
        ("layers.1.proj.ffn_up_gate.weight", vec![2 * FFN - 256, D]),
        ("layers.0.proj.ffn_down.weight_scale", vec![D - 1, 1]),
        ("layers.1.norm2.weight", vec![D - 1]),
        ("layers.0.q_norm.weight", vec![64]),
        ("text_embedder.blocks.0.ffn_gate.bias", vec![FFN - 1]),
        ("text_embedder.blocks.1.qkv.weight", vec![3 * D - 128, D]),
        ("text_embedder.proj.weight", vec![D + 128, TEXT_DIM]),
        ("video_embedder.weight", vec![D + 64, 128]),
        ("video_embedder.weight", vec![D, 64]),
        ("time_embedding.2.bias", vec![D - 1]),
        ("shared_block_modulation.weight", vec![5 * D, D]),
        ("video_head_modulation.bias", vec![D]),
        ("final_norm_video.weight", vec![D - 1]),
        ("final_linear_video.weight", vec![64, D]),
    ] {
        let said = refusal(&path, name, &shape, |p| Dit::load_as(&e, p, Residency::Load));
        assert!(said.is_some_and(|s| s.contains(name)), "{name} as {shape:?}");
    }
    std::fs::remove_file(&path).unwrap();
    let (path, tok) = (temp("te-sizes.safetensors"), temp("te-sizes-tokenizer.json"));
    tiny_te(&path);
    tiny_tokenizer(&tok);
    for (name, shape) in [
        ("layers.0.mlp.gate_proj.weight_scale", vec![TFFN - 1, 1]),
        ("layers.1.mlp.down_proj.weight", vec![TD - 256, TFFN]),
        ("layers.2.mlp.up_proj.weight", vec![TFFN - 256, TD]),
        ("layers.1.input_layernorm.weight", vec![TD - 1]),
        ("layers.3.self_attn.k_norm.weight", vec![128]),
        ("layers.3.self_attn.v_proj.weight", vec![128, TD]),
        ("layers.3.self_attn.o_proj.weight_scale", vec![TD - 1, 1]),
        ("layers.1.linear_attn.A_log", vec![64]),
        ("layers.2.linear_attn.in_proj_b.weight", vec![64, TD]),
        ("layers.1.linear_attn.in_proj_z.weight", vec![TD - 128, TD]),
        ("layers.0.linear_attn.norm.weight", vec![64]),
        ("norm.weight", vec![TD + 1]),
        ("embed_tokens.weight_scale", vec![VOCAB - 1, 1]),
    ] {
        let name = format!("{PRE}.{name}");
        let said = refusal(&path, &name, &shape, |p| {
            TextEncoder::load_as(&e, p, &tok, Residency::Load)
        });
        assert!(said.is_some(), "{name} as {shape:?} was loaded");
    }
    std::fs::remove_file(&path).unwrap();
    std::fs::remove_file(&tok).unwrap();
}
