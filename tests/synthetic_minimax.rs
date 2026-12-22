//! MiniMax-H3's forward passes on small models of the same design the test writes (random weights, the real files'
//! tensor names and dtypes: int8 convrot linears with their weight scales, bf16 / f16 norms and adaLN, the fp16 VAE):
//! the text encoder's `encode`, the sampler's `refine` and its six steps, the VAE's `decode` (its bytes, and the
//! floats before the 8-bit conversion from `decode_f32`), each pinned to a recorded fingerprint, and the same bits
//! loaded, parked and streamed, and made resident.
//!
//! The sizes come from the files: the text encoder 256 wide (2 heads of 128, 1 key-value head, MLP 512, 2 layers),
//! the DiT 1792 (the fused kernels need a multiple of 256 and of 7; 2 heads, MLP 512, 2 blocks), the VAE 1024 (its
//! kernels' width; MLP 256, 2 layers) on one 256-pixel tile.

mod common;
use common::*;

use pixelago_engine::formats::{MINIMAX, Part, recognise};
use pixelago_engine::models::minimax::{sampler::Sampler, te::TextEncoder, vae::Vae};
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::{Engine, Residency, Tensor};

/// A tensor to write: its safetensors dtype and bytes.
struct T {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// writes a .safetensors file of the tensors as they are
fn write_st(path: &std::path::Path, tensors: &[T]) {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for t in tensors {
        header.insert(
            t.name.clone(),
            serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + t.bytes.len()]}),
        );
        off += t.bytes.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for t in tensors {
        out.extend_from_slice(&t.bytes);
    }
    std::fs::write(path, out).unwrap();
}

/// A checkpoint's tensors as they are made, with random values (uniform: scale times [-1, 1) plus shift).
struct Gen {
    r: Rng,
    t: Vec<T>,
}

impl Gen {
    fn new(seed: u64) -> Gen {
        Gen {
            r: Rng::new(seed),
            t: vec![],
        }
    }

    fn values(&mut self, shape: &[usize], scale: f32, shift: f32) -> Vec<f32> {
        let n = shape.iter().product();
        (0..n).map(|_| self.r.f32() * scale + shift).collect()
    }

    fn push(&mut self, name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.t.push(T {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
            bytes,
        });
    }

    fn f32(&mut self, name: &str, shape: &[usize], scale: f32, shift: f32) {
        let v = self.values(shape, scale, shift);
        self.push(name, "F32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }

    fn bf16(&mut self, name: &str, shape: &[usize], scale: f32, shift: f32) {
        let v = self.values(shape, scale, shift);
        let b = v.iter().flat_map(|x| half::bf16::from_f32(*x).to_le_bytes()).collect();
        self.push(name, "BF16", shape, b);
    }

    fn f16(&mut self, name: &str, shape: &[usize], scale: f32, shift: f32) {
        let v = self.values(shape, scale, shift);
        self.f16_values(name, shape, &v);
    }

    fn f16_values(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        let b = v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect();
        self.push(name, "F16", shape, b);
    }

    /// an int8 convrot linear [o, i] as Comfy-Org's files have one: the I8 weight, its F32 per-output scale [o, 1]
    /// (set so the output's RMS is about the input's) and its comfy_quant JSON
    fn int8(&mut self, p: &str, o: usize, i: usize) {
        self.int8_scaled(p, o, i, 1.0);
    }

    /// `int8` with an output `f` times the usual
    fn int8_scaled(&mut self, p: &str, o: usize, i: usize, f: f32) {
        let w: Vec<u8> = (0..o * i).map(|_| self.r.i8() as u8).collect();
        self.push(&format!("{p}.weight"), "I8", &[o, i], w);
        let s = f / (74.0 * (i as f32).sqrt());
        self.f32(&format!("{p}.weight_scale"), &[o, 1], 0.25 * s, s);
        let q = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#;
        self.push(&format!("{p}.comfy_quant"), "U8", &[q.len()], q.to_vec());
    }
}

fn temp(what: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "pixelago-synth-minimax-{what}-{}.safetensors",
        std::process::id()
    ))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---- the text encoder ----

const TE_D: usize = 256;
const TE_VOCAB: usize = 64;

/// Qwen3-VL's language layers as the converted file has them, with its markers (a vision tensor, layer 49's q_proj:
/// only the layers counted from 0 run).
fn small_te(path: &std::path::Path) {
    small_te_mixed(path, false);
}

/// `small_te`, with layer 1's down_proj in bf16 when `mixed` (a file the fused int8 kernels do not take).
fn small_te_mixed(path: &std::path::Path, mixed: bool) {
    let (d, qd, kd, ff) = (TE_D, 256, 128, 512);
    let mut g = Gen::new(21);
    g.bf16("model.embed_tokens.weight", &[TE_VOCAB, d], 1.0, 0.0);
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        g.bf16(&format!("{p}.input_layernorm.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.post_attention_layernorm.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.self_attn.q_norm.weight"), &[128], 0.2, 1.0);
        g.bf16(&format!("{p}.self_attn.k_norm.weight"), &[128], 0.2, 1.0);
        g.int8(&format!("{p}.self_attn.q_proj"), qd, d);
        g.int8(&format!("{p}.self_attn.k_proj"), kd, d);
        g.int8(&format!("{p}.self_attn.v_proj"), kd, d);
        g.int8(&format!("{p}.self_attn.o_proj"), d, qd);
        g.int8(&format!("{p}.mlp.gate_proj"), ff, d);
        g.int8(&format!("{p}.mlp.up_proj"), ff, d);
        if mixed && l == 1 {
            g.bf16(
                &format!("{p}.mlp.down_proj.weight"),
                &[d, ff],
                1.0 / (ff as f32).sqrt(),
                0.0,
            );
        } else {
            g.int8(&format!("{p}.mlp.down_proj"), d, ff);
        }
    }
    g.bf16("visual.deepstack_merger_list.0.norm.weight", &[16], 0.2, 1.0);
    // (tagged as a real file's linears are: recognition reads every quantized linear's format)
    g.push("model.layers.49.self_attn.q_proj.weight", "I8", &[4, 4], vec![0; 16]);
    let q = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#;
    g.push(
        "model.layers.49.self_attn.q_proj.comfy_quant",
        "U8",
        &[q.len()],
        q.to_vec(),
    );
    write_st(path, &g.t);
}

#[test]
fn text_encoder_pinned_and_streamed_alike() {
    let path = temp("te");
    small_te(&path);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::TextEncoder, &ck), Ok(MINIMAX));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let ids = [3u32, 17, 42, 5, 63, 0, 9];
    let run = |te: &TextEncoder| te.encode(&e, &ids).unwrap().to_f32().unwrap();

    let te = TextEncoder::load(&e, &path).unwrap();
    let d = te.dims();
    assert_eq!((d.d, d.heads, d.kv_heads, d.ff, d.layers), (TE_D, 2, 1, 512, 2));
    let want = run(&te);
    te.free(&e).unwrap();
    pin(
        "text encoder",
        &want,
        &[
            1792.0,
            0.04072817418468081,
            1.1356243948777254,
            1.4513284980474666,
            -1.599334716796875,
            -0.8312840461730957,
            0.6225264668464661,
            0.28617578744888306,
            1.7185267210006714,
            3.9851913452148438,
            -0.916742205619812,
            1.7472193241119385,
        ],
        2e-3,
    );

    let te = TextEncoder::load_as(&e, &path, Residency::Park).unwrap();
    assert_eq!(e.weights.held().1, 0);
    assert!(bits(&run(&te)) == bits(&want), "streamed, the text states differ");
    assert_eq!(e.weights.held().1, 0, "a streamed pass leaves nothing on the GPU");
    te.make_resident(&e).unwrap();
    assert!(e.weights.held().1 > 0);
    assert!(bits(&run(&te)) == bits(&want), "resident, the text states differ");
    te.evict(&e).unwrap();
    assert_eq!(e.weights.held().1, 0);
    te.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// The same file on the shared linear (the Qwen3 text encoder with MiniMax-H3's settings) gives the fused path's
/// conditioning up to its rounding; a file with a linear in another format runs there (not fused), streamed and
/// resident alike.
#[test]
fn text_encoder_runs_shared_when_not_all_int8() {
    use pixelago_engine::models::qwen3::te::{TextEncoder as Shared, Use};
    let (path, mixed) = (temp("te-shared"), temp("te-mixed"));
    small_te(&path);
    small_te_mixed(&mixed, true);
    assert_eq!(
        recognise(Part::TextEncoder, &Checkpoint::open(&mixed).unwrap()),
        Ok(MINIMAX)
    );
    let Some(e) = engine() else {
        let _ = (std::fs::remove_file(&path), std::fs::remove_file(&mixed));
        return;
    };
    let ids = [3u32, 17, 42, 5, 63, 0, 9];
    let fused = TextEncoder::load(&e, &path).unwrap();
    assert!(fused.fused());
    let want = fused.encode(&e, &ids).unwrap().to_f32().unwrap();
    fused.free(&e).unwrap();
    let shared = Shared::load_minimax(&e, &path, Residency::Load).unwrap();
    let got = shared
        .encode_ids_for(&e, &ids, Use::MiniMax, None)
        .unwrap()
        .to_f32()
        .unwrap();
    shared.free(&e).unwrap();
    let num: f64 = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    assert!(
        (num / den).sqrt() < 2e-3,
        "shared vs fused: relative L2 {:.3e}",
        (num / den).sqrt()
    );

    let te = TextEncoder::load(&e, &mixed).unwrap();
    assert!(!te.fused(), "a bf16 down_proj: the shared path");
    assert_eq!(te.dims().ff, 512);
    let one = te.encode(&e, &ids).unwrap().to_f32().unwrap();
    assert!(one.iter().all(|v| v.is_finite()) && one.len() == ids.len() * TE_D);
    te.free(&e).unwrap();
    let te = TextEncoder::load_as(&e, &mixed, Residency::Park).unwrap();
    assert!(
        bits(&te.encode(&e, &ids).unwrap().to_f32().unwrap()) == bits(&one),
        "streamed differs"
    );
    te.free(&e).unwrap();
    let _ = (std::fs::remove_file(&path), std::fs::remove_file(&mixed));
}

// ---- the diffusion model ----

const DIT_D: usize = 1792;

/// The image DiT as Comfy-Org's int8 convrot file has it: bf16 refiner, int8 blocks with f16 / bf16 adaLN, F32 head.
fn small_dit(path: &std::path::Path) {
    // (the residual streams small: the text and latent projections and each branch's output projection a tenth of
    // the usual, so the norms' EPS (1e-5) is a visible part of their variance)
    const SM: f32 = 0.1;
    let (d, nq, ao, f, txt) = (DIT_D, 768, 256, 512, TE_D);
    let mut g = Gen::new(31);
    g.f32("adaln_t_table", &[1025, 8], 1.0, 0.0);
    let invf: Vec<u8> = (0..16)
        .flat_map(|i| 10f32.powf(-(i as f32) / 4.0).to_le_bytes())
        .collect();
    g.push("rope.inv_freq", "F32", &[16], invf);
    g.bf16("condition_proj.weight", &[d, txt], SM / (txt as f32).sqrt(), 0.0);
    g.bf16("condition_proj.bias", &[d], 0.1 * SM, 0.0);
    g.f32("video_patch_proj.weight", &[d, 96], SM / 96f32.sqrt(), 0.0);
    g.f32("video_patch_proj.bias", &[d], 0.1 * SM, 0.0);
    for r in 0..2 {
        let p = format!("token_refiner.blocks.{r}");
        g.bf16(&format!("{p}.norm1.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.norm2.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.attn.q_norm.weight"), &[128], 0.2, 1.0);
        g.bf16(&format!("{p}.attn.k_norm.weight"), &[128], 0.2, 1.0);
        g.bf16(
            &format!("{p}.attn.qkv_proj.weight"),
            &[nq, d],
            1.0 / (d as f32).sqrt(),
            0.0,
        );
        g.bf16(
            &format!("{p}.attn.out_proj.weight"),
            &[d, ao],
            SM / (ao as f32).sqrt(),
            0.0,
        );
        g.bf16(
            &format!("{p}.mlp.fc1.weight"),
            &[2 * f, d],
            1.0 / (d as f32).sqrt(),
            0.0,
        );
        g.bf16(&format!("{p}.mlp.fc2.weight"), &[d, f], SM / (f as f32).sqrt(), 0.0);
    }
    g.bf16("token_refiner.final_norm.weight", &[d], 0.2, 1.0);
    for b in 0..2 {
        let p = format!("blocks.{b}");
        g.f16(&format!("{p}.adaln_proj.linear.weight"), &[18 * d, 8], 0.1, 0.0);
        g.bf16(&format!("{p}.adaln_proj.linear.bias"), &[18 * d], 0.2, 0.0);
        g.bf16(&format!("{p}.norm1.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.norm2.weight"), &[d], 0.2, 1.0);
        g.bf16(&format!("{p}.attn.q_norm.weight"), &[128], 0.2, 1.0);
        g.bf16(&format!("{p}.attn.k_norm.weight"), &[128], 0.2, 1.0);
        g.int8(&format!("{p}.attn.qkv_proj"), nq, d);
        g.int8_scaled(&format!("{p}.attn.out_proj"), d, ao, SM);
        g.int8(&format!("{p}.mlp.fc1"), 2 * f, d);
        g.int8_scaled(&format!("{p}.mlp.fc2"), d, f, SM);
    }
    g.f16("final_layer.adaln_proj.linear.weight", &[2 * d, 8], 0.1, 0.0);
    g.bf16("final_layer.adaln_proj.linear.bias", &[2 * d], 0.2, 0.0);
    g.bf16("final_layer.norm.weight", &[d], 0.2, 1.0);
    g.f32("final_layer.video_out.weight", &[576, d], 1.0 / (d as f32).sqrt(), 0.0);
    g.f32("final_layer.video_out.bias", &[576], 0.1, 0.0);
    write_st(path, &g.t);
}

/// The refined text rows and the latent after the six steps.
fn sample(e: &Engine, s: &Sampler, text: &[f32], lat: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let text = Tensor::from_f32(&e.dev, [text.len() / TE_D, TE_D], text).unwrap();
    let txt = s.refine(e, &text).unwrap();
    let lat = Tensor::from_f32(&e.dev, [24, 8, 8], lat).unwrap();
    s.sample(e, &txt, &lat, |_, _| Ok(())).unwrap();
    (txt.to_f32().unwrap(), lat.to_f32().unwrap())
}

#[test]
fn sampler_pinned_and_streamed_alike() {
    let path = temp("dit");
    small_dit(&path);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::DiffusionModel, &ck), Ok(MINIMAX));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let mut r = Rng::new(7);
    let text = r.vec_f32(5 * TE_D);
    let lat = r.vec_f32(24 * 8 * 8);

    let s = Sampler::load(&e, &path).unwrap();
    let d = s.dims();
    assert_eq!((d.d, d.heads, d.f, d.blocks, d.txt), (DIT_D, 2, 512, 2, TE_D));
    let (txt, out) = sample(&e, &s, &text, &lat);
    s.free(&e).unwrap();
    pin(
        "refined text",
        &txt,
        &[
            8960.0,
            0.025120277060032743,
            0.7959462024726983,
            1.002601701876725,
            0.6855015754699707,
            0.46813711524009705,
            -1.2503440380096436,
            -0.45184940099716187,
            -0.37716591358184814,
            -0.7533887624740601,
            0.4907403290271759,
            0.10512246936559677,
        ],
        2e-3,
    );
    pin(
        "latent after six steps",
        &out,
        &[
            1536.0,
            -0.033020079484382826,
            0.6712081944877658,
            0.8397727192887238,
            -0.31686437129974365,
            1.0543296337127686,
            -0.6185105443000793,
            -0.8955698013305664,
            -1.8339216709136963,
            0.39174723625183105,
            2.112950563430786,
            -1.1427044868469238,
        ],
        // (set from measured rounding noise: the text and latent times 1 +- 1e-6 or 1e-7, 8 random patterns each, moved
        // it by up to 0.011 of its RMS (int8 roundings flipping over six steps); twice that, rounded up)
        3e-2,
    );

    let s = Sampler::load_as(&e, &path, Residency::Park, Residency::Park).unwrap();
    assert_eq!(e.weights.held().1, 0);
    let (t2, o2) = sample(&e, &s, &text, &lat);
    assert!(
        bits(&t2) == bits(&txt) && bits(&o2) == bits(&out),
        "streamed, the outputs differ"
    );
    assert_eq!(e.weights.held().1, 0, "a streamed pass leaves nothing on the GPU");
    s.make_resident(&e).unwrap();
    assert!(e.weights.held().1 > 0);
    let (t2, o2) = sample(&e, &s, &text, &lat);
    assert!(
        bits(&t2) == bits(&txt) && bits(&o2) == bits(&out),
        "resident, the outputs differ"
    );
    s.evict(&e).unwrap();
    assert_eq!(e.weights.held().1, 0);
    s.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// A model with a block linear in another format runs its blocks on the shared linear, through the same kernels in
/// their F32 mode: with that linear the int8 one rewritten in bf16, its latent is the all-int8 model's up to the
/// rounding of one linear's input (int8 there, bf16 here) and its weight's; streamed and resident alike.
#[test]
fn sampler_runs_shared_when_not_all_int8() {
    let (path, mixed) = (temp("dit-int8"), temp("dit-mixed"));
    small_dit(&path);
    int8_as_bf16(&path, &mixed, |pre| pre == "blocks.1.mlp.fc2");
    assert_eq!(
        recognise(Part::DiffusionModel, &Checkpoint::open(&mixed).unwrap()),
        Ok(MINIMAX)
    );
    let Some(e) = engine() else {
        let _ = (std::fs::remove_file(&path), std::fs::remove_file(&mixed));
        return;
    };
    let mut g = Gen::new(5);
    let text = g.values(&[6, TE_D], 1.0, 0.0);
    let lat = g.values(&[24, 8, 8], 1.0, 0.0);
    let s = Sampler::load(&e, &path).unwrap();
    let (_, want) = sample(&e, &s, &text, &lat);
    s.free(&e).unwrap();
    let s = Sampler::load(&e, &mixed).unwrap();
    let (_, got) = sample(&e, &s, &text, &lat);
    s.free(&e).unwrap();
    let num: f64 = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    let r = (num / den).sqrt();
    assert!(r > 0.0 && r < 1e-2, "relative L2 to the int8 model {r:.3e}");
    let s = Sampler::load_as(&e, &mixed, Residency::Park, Residency::Park).unwrap();
    let (_, streamed) = sample(&e, &s, &text, &lat);
    assert!(bits(&streamed) == bits(&got), "streamed, the latent differs");
    s.free(&e).unwrap();
    let _ = (std::fs::remove_file(&path), std::fs::remove_file(&mixed));
}

/// A model whose linear is in a format the shared linear does not read is refused when its file is chosen, the
/// linear named: here block 1's fc1 tagged W4A8.
#[test]
fn a_linear_in_a_format_not_read_is_named() {
    let (path, w4) = (temp("dit-int8-r"), temp("dit-w4a8"));
    small_dit(&path);
    retagged(&path, &w4, "blocks.1.mlp.fc1", r#"{"format": "asym_w4a8_int8"}"#);
    let said = recognise(Part::DiffusionModel, &Checkpoint::open(&w4).unwrap());
    assert_eq!(
        said,
        Err(
            "a MiniMax-H3 diffusion model, but blocks.1.mlp.fc1 is W4A8: Pixelago reads its linears in bf16, fp8, \
             int8 convrot or NVFP4"
                .into()
        )
    );
    let _ = (std::fs::remove_file(&path), std::fs::remove_file(&w4));
}

// ---- the VAE ----

/// The ViT decoder as the fp16 file has it (1024 wide, the kernels' width), its MLP 256 wide, 2 layers. Its embedding
/// is small (a fiftieth of the usual: RMS about 0.02), so the norms' EPS (1e-5) is a visible part of the first norm's
/// variance and a change to it shows in the pixels. Its attention follows positions closely (see the qkv bias) and
/// weighs thirty times the MLP (scale1 about 0.3, scale2 about 0.01), and its output projection is wide (its weights
/// 2.5 / sqrt(1024), its bias up to 2: the pixels spread widely about their mean), so a change to RoPE's frequencies or
/// to the pixels' statistics shows too.
fn small_vae(path: &std::path::Path) {
    let (dim, ff) = (1024, 256);
    let mut g = Gen::new(41);
    let sd = 1.0 / (dim as f32).sqrt();
    let small = 0.02;
    g.f16("post_quant_conv.weight", &[24, 24, 1, 1], 1.0 / 24f32.sqrt(), 0.0);
    g.f16("post_quant_conv.bias", &[24], 0.1, 0.0);
    g.f16("decoder.x_embedder.weight", &[dim, 24], small / 24f32.sqrt(), 0.0);
    g.f16("decoder.x_embedder.bias", &[dim], 0.1 * small, 0.0);
    g.f16("decoder.register_tokens", &[1, 4, dim], small, 0.0);
    for b in 0..2 {
        let p = format!("decoder.transformer_blocks.{b}");
        g.f16(&format!("{p}.norm1.weight"), &[dim], 0.2, 1.0);
        g.f16(&format!("{p}.norm2.weight"), &[dim], 0.2, 1.0);
        g.f16(&format!("{p}.scale1"), &[dim], 6.0 * small, 15.0 * small);
        g.f16(&format!("{p}.scale2"), &[dim], 0.2 * small, 0.5 * small);
        g.f16(&format!("{p}.attn.to_qkv.weight"), &[3 * dim, dim], sd, 0.0);
        // (each head's query and key share a bias of +-20 on the rotated pairs of RoPE's frequency 1 (dims 1 and 9 of
        // 16 and their partners): queries and keys alike and nearly all in those pairs, so a pair of tokens' logit
        // follows the angle between them, and frequency 1 is the fastest one the base changes)
        let mut bias = g.values(&[3 * dim], 0.1, 0.0);
        for h in 0..16 {
            for j in [1, 9] {
                for c in [j, j + 16] {
                    let v = 20.0 * g.r.f32().signum();
                    bias[h * 192 + c] = v;
                    bias[h * 192 + 64 + c] = v;
                }
            }
        }
        g.f16_values(&format!("{p}.attn.to_qkv.bias"), &[3 * dim], &bias);
        g.f16(&format!("{p}.attn.to_out.weight"), &[dim, dim], sd, 0.0);
        g.f16(&format!("{p}.attn.to_out.bias"), &[dim], 0.1, 0.0);
        g.f16(&format!("{p}.ff.w1.weight"), &[2 * ff, dim], sd, 0.0);
        g.f16(&format!("{p}.ff.w1.bias"), &[2 * ff], 0.1, 0.0);
        g.f16(&format!("{p}.ff.w2.weight"), &[dim, ff], 1.0 / (ff as f32).sqrt(), 0.0);
        g.f16(&format!("{p}.ff.w2.bias"), &[dim], 0.1, 0.0);
    }
    g.f16("decoder.norm_out.weight", &[dim], 0.2, 1.0);
    g.f16("decoder.norm_out.bias", &[dim], 0.1, 0.0);
    g.f16("decoder.proj_out.weight", &[768, dim], 2.5 * sd, 0.0);
    g.f16("decoder.proj_out.bias", &[768], 2.0, 0.0);
    write_st(path, &g.t);
}

#[test]
fn vae_pinned_and_streamed_alike() {
    let path = temp("vae");
    small_vae(&path);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::Vae, &ck), Ok(MINIMAX));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    // one tile: 16 x 16 latent cells, 256 x 256 pixels; each channel a smooth wave across the tile (random
    // frequencies up to 3 a tile, a random phase), so attention's positions weigh alike-looking neighbours and a
    // change to where it looks adds up instead of averaging out as it would over noise
    let mut r = Rng::new(9);
    let mut lat_v = vec![];
    for _ in 0..24 {
        let (fy, fx, ph) = (3.0 * r.f32(), 3.0 * r.f32(), 3.0 * r.f32());
        for y in 0..16 {
            for x in 0..16 {
                lat_v.push((std::f32::consts::TAU * (fy * y as f32 + fx * x as f32) / 16.0 + ph).sin());
            }
        }
    }
    let lat = Tensor::from_f32(&e.dev, [24, 16, 16], &lat_v).unwrap();
    let run = |v: &Vae| {
        let (img, w, h) = v.decode(&e, &lat).unwrap();
        assert_eq!((w, h), (256, 256));
        img
    };

    let vae = Vae::load(&e, &path).unwrap();
    let want = run(&vae);
    // the floats before the 8-bit conversion (planar), and the bytes made of them
    let (fl, w, h) = vae.decode_f32(&e, &lat).unwrap();
    assert_eq!((w, h), (256, 256));
    vae.free(&e).unwrap();
    let n = 256 * 256;
    let from_floats: Vec<u8> = (0..3 * n)
        .map(|k| (fl[(k % 3) * n + k / 3] * 255.0).clamp(0.0, 255.0) as u8)
        .collect();
    assert!(from_floats == want, "the bytes are the floats' truncated");
    pin(
        "decoded floats",
        &fl,
        &[
            196608.0,
            0.4288778870366059,
            0.4288778870366059,
            0.5432593080845679,
            0.897014856338501,
            0.8046196699142456,
            0.7295681238174438,
            0.5032620429992676,
            0.5821753144264221,
            0.3911309540271759,
            0.40538421273231506,
            0.44613611698150635,
        ],
        2e-3,
    );
    let px: Vec<f32> = want.iter().map(|b| *b as f32).collect();
    pin(
        "decoded pixels",
        &px,
        &[
            196608.0,
            108.99117024739583,
            108.99117024739583,
            138.21183878367364,
            211.0,
            228.0,
            224.0,
            215.0,
            205.0,
            186.0,
            180.0,
            186.0,
        ],
        1e-2,
    );

    let vae = Vae::load_as(&e, &path, Residency::Park).unwrap();
    assert_eq!(e.weights.held().1, 0);
    assert!(run(&vae) == want, "streamed, the pictures differ");
    assert_eq!(e.weights.held().1, 0, "a streamed pass leaves nothing on the GPU");
    vae.make_resident(&e).unwrap();
    assert!(e.weights.held().1 > 0);
    assert!(run(&vae) == want, "resident, the pictures differ");
    vae.evict(&e).unwrap();
    assert_eq!(e.weights.held().1, 0);
    vae.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// A file in which one tensor is not the size the model reads it at is refused as it is loaded: the kernels read each
/// product, scale, norm and bias by the model's sizes, so such a tensor would be read past its end.
#[test]
fn a_token_refiner_weight_that_is_not_the_models_size_is_refused() {
    let Some(e) = engine() else { return };
    let path = temp("dit-sizes.safetensors");
    small_dit(&path);
    let ck = Checkpoint::open(&path).unwrap();
    let mut wrong = vec![("condition_proj.weight".to_string(), {
        let s = &ck.get("condition_proj.weight").unwrap().shape;
        vec![s[0] + 64, s[1]]
    })];
    for (n, t) in ck.tensors.iter().filter(|(n, _)| {
        n.starts_with("token_refiner.blocks.1.") && n.ends_with("_proj.weight")
            || n.starts_with("token_refiner.blocks.0.mlp.") && n.ends_with(".weight")
    }) {
        wrong.push((n.clone(), vec![t.shape[0] - 64, t.shape[1]]));
    }
    drop(ck);
    assert_eq!(wrong.len(), 5);
    for (name, shape) in wrong {
        let said = refusal(&path, &name, &shape, |p| Sampler::load(&e, p));
        assert!(said.is_some_and(|s| s.contains(&name)), "{name} as {shape:?}");
    }
    std::fs::remove_file(&path).unwrap();
}
