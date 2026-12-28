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

use pixelago_engine::formats::{MINIMAX, MINIMAX_AUDIO, MINIMAX_VIDEO, Part, recognise};
use pixelago_engine::models::minimax::latent_upscaler::LatentUpscaler;
use pixelago_engine::models::minimax::video::{self, VideoShape};
use pixelago_engine::models::minimax::video_vae::VideoVae;
use pixelago_engine::models::minimax::{
    audio_vae::AudioVae, frame_encoder::FrameEncoder, sampler::Sampler, te::TextEncoder, vae::Vae,
};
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
    small_dit_for(path, false);
}

/// `small_dit`, or the video model's: a head for one step, and the sound's projections in and out.
fn small_dit_for(path: &std::path::Path, video: bool) {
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
    let out = if video { 96 } else { 576 };
    g.f32("final_layer.video_out.weight", &[out, d], 1.0 / (d as f32).sqrt(), 0.0);
    g.f32("final_layer.video_out.bias", &[out], 0.1, 0.0);
    if video {
        g.f32("audio_patch_proj.weight", &[d, 32], SM / 32f32.sqrt(), 0.0);
        g.f32("audio_patch_proj.bias", &[d], 0.1 * SM, 0.0);
        g.f32("final_layer.audio_out.weight", &[32, d], 1.0 / (d as f32).sqrt(), 0.0);
        g.f32("final_layer.audio_out.bias", &[32], 0.1, 0.0);
    }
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

// ---- video ----

/// The video model's velocity over text, sound and video rows: pinned, the same bits whatever number of rows its linears
/// take at once, and streamed; and a whole sampling keeps to the latents' shapes.
#[test]
fn video_model_pinned_in_chunks_and_streamed_alike() {
    let path = temp("dit-video");
    small_dit_for(&path, true);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::DiffusionModel, &ck), Ok(MINIMAX_VIDEO));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let mut r = Rng::new(17);
    let text = r.vec_f32(5 * TE_D);
    let text = Tensor::from_f32(&e.dev, [5, TE_D], &text).unwrap();
    // 22 frames of 192 x 128: 7 x 24 video rows, and 2 x 37 of sound
    let s = VideoShape::of(192, 128, 22);
    assert_eq!((s.frames, s.h, s.w, s.audio), (7, 8, 12, 37));
    let x = r.vec_f32(s.values());
    let x = Tensor::from_f32(&e.dev, [x.len()], &x).unwrap();
    let call = |m: &Sampler, split: (usize, usize)| {
        let t = video::Prompt::text(m.refine(&e, &text).unwrap());
        let run = m.video_run_in(&e, &t, s, split).unwrap();
        run.velocity(&e, &x, 0.7).unwrap().to_f32().unwrap()
    };
    let m = Sampler::load(&e, &path).unwrap();
    assert!(m.is_video());
    let want = call(&m, (8192, 1));
    let (v, a) = want.split_at(s.video_values());
    pin(
        "video velocity",
        v,
        &[
            16128.0,
            -0.019413455188513912,
            0.4630278411072978,
            0.5800316368738481,
            -0.8989533185958862,
            -0.11305656284093857,
            0.4809211790561676,
            0.3564454913139343,
            -0.09428897500038147,
            0.3171910047531128,
            -0.38942447304725647,
            0.20639345049858093,
        ],
        2e-3,
    );
    pin(
        "sound velocity",
        a,
        &[
            2368.0,
            -0.043205852984888105,
            1.2805373119878602,
            1.5812999636661675,
            -1.0764738321304321,
            -1.8177865743637085,
            2.8597657680511475,
            -0.49278461933135986,
            0.2447187602519989,
            -0.8761690855026245,
            -1.8764628171920776,
            2.426569938659668,
        ],
        2e-3,
    );
    for split in [(16, 1), (100, 2)] {
        assert!(bits(&call(&m, split)) == bits(&want), "split {split:?}: another result");
    }
    let t = video::Prompt::text(m.refine(&e, &text).unwrap());
    let mut steps = vec![];
    for (uncond, cfg) in [(None, 1.0), (Some(&t), 3.0)] {
        // (a negative prompt that is the prompt changes nothing)
        let y = video::noise(&e, &s, 3).unwrap();
        let g = video::Guidance { cond: &t, uncond, cfg };
        let kind = pixelago_engine::sampling::solvers::Sampler::ResMultistep;
        let mut n = 0;
        video::sample(&e, &m, kind, &g, &s, &y, &[1.0, 0.9, 0.5, 0.0], 3, |k, of, p| {
            let p = p.expect("a preview each step");
            assert_eq!((of, p.w, p.h, p.rgb.len()), (3, 12, 8, 3 * 96));
            n = k;
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 3);
        let (v, a) = video::split(&e, &y, &s).unwrap();
        assert_eq!(
            (v.shape.0.as_slice(), a.shape.0.as_slice()),
            (&[24, 7, 8, 12][..], &[32, 2, 37][..])
        );
        let back = video::join(&e, &v, &a, &s).unwrap();
        assert!(bits(&back.to_f32().unwrap()) == bits(&y.to_f32().unwrap()));
        steps.push(y.to_f32().unwrap());
    }
    let d = steps[0]
        .iter()
        .zip(&steps[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(d < 1e-3, "guided by the prompt itself: {d}");
    m.free(&e).unwrap();
    let m = Sampler::load_as(&e, &path, Residency::Park, Residency::Park).unwrap();
    assert!(
        bits(&call(&m, (8192, 1))) == bits(&want),
        "streamed, the velocity differs"
    );
    m.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// A prompt with two pictures and the frames held for them: pinned, the same bits in chunks and streamed; and the held
/// frames are in the rows the video sees.
#[test]
fn held_frames_pinned_and_streamed_alike() {
    let Some(e) = engine() else { return };
    let path = temp("dit-video-held");
    small_dit_for(&path, true);
    let mut r = Rng::new(23);
    // two labels of 2 tokens, two pictures of 6 rows (4 and their opening and closing tokens), and 3 of prompt
    let text = Tensor::from_f32(&e.dev, [19, TE_D], &r.vec_f32(19 * TE_D)).unwrap();
    let s = VideoShape::of(192, 128, 22);
    let x = Tensor::from_f32(&e.dev, [s.values()], &r.vec_f32(s.values())).unwrap();
    let mut held = |frame: usize| video::Held {
        frame,
        latent: Tensor::from_f32(&e.dev, [24, 1, s.h, s.w], &r.vec_f32(24 * s.h * s.w)).unwrap(),
    };
    let (first, last) = (held(0), held(21));
    let cond = |held: Vec<video::Held>| video::Cond::with_frames(text.clone(), &[(3, 4), (11, 4)], held);
    let both = cond(vec![first.clone(), last.clone()]);
    assert_eq!(both.pictures, [(2, 6), (10, 6)]);
    assert_eq!(both.misfit(&s), None);
    assert!(both.misfit(&VideoShape::of(192, 160, 22)).is_some());
    assert!(both.misfit(&VideoShape::of(192, 128, 5)).is_some());
    // (one more is held beside them, one at a frame already held takes its place, and one of another size both's)
    let frames = |c: &video::Cond| c.held.iter().map(|k| k.frame).collect::<Vec<_>>();
    let (three, gone) = both.hold(video::Held {
        frame: 9,
        ..first.clone()
    });
    assert_eq!((frames(&three), gone), (vec![0, 21, 9], vec![]));
    let (again, gone) = three.hold(last.clone());
    assert_eq!((frames(&again), gone), (vec![0, 9, 21], vec![21]));
    assert_eq!(again.pictures, both.pictures);
    let larger = video::Held {
        frame: 0,
        latent: Tensor::from_f32(&e.dev, [24, 1, 2 * s.h, 2 * s.w], &vec![0.0; 96 * s.h * s.w]).unwrap(),
    };
    let (alone, gone) = both.hold(larger);
    assert_eq!((frames(&alone), gone), (vec![0], vec![0, 21]));
    assert_eq!(alone.misfit(&VideoShape::of(384, 256, 22)), None);
    let call = |m: &Sampler, c: &video::Cond, split: (usize, usize)| {
        let p = m.video_prompt(&e, c, &s, 7).unwrap();
        let run = m.video_run_in(&e, &p, s, split).unwrap();
        run.velocity(&e, &x, 0.7).unwrap().to_f32().unwrap()
    };
    // (a clip of 5 frames gives way to what is held at any of them, and a sound to one heard at the same time)
    let mut r = Rng::new(31);
    let clip = video::Held {
        frame: 3,
        latent: Tensor::from_f32(&e.dev, [24, 2, s.h, s.w], &r.vec_f32(48 * s.h * s.w)).unwrap(),
    };
    let (moving, gone) = both.hold(clip);
    assert_eq!((frames(&moving), gone), (vec![0, 21, 3], vec![]));
    for (frame, gives) in [(2, vec![]), (3, vec![3]), (7, vec![3]), (8, vec![])] {
        let (_, gone) = moving.hold(video::Held { frame, ..first.clone() });
        assert_eq!(gone, gives, "at frame {frame}");
    }
    assert!(moving.misfit(&s).is_none());
    let sound = Tensor::from_f32(&e.dev, [32, 2, 12], &r.vec_f32(768)).unwrap();
    let cut = video::HeldSound::cut(&e, 3, &sound, 5).unwrap();
    let (all, some) = (sound.to_f32().unwrap(), cut.latent.to_f32().unwrap());
    assert_eq!(cut.latent.shape.0, [32, 2, 5]);
    assert!(all.chunks(12).zip(some.chunks(5)).all(|(a, b)| a[..5] == *b));
    let (loud, gone) = moving.hold_sound(cut.clone());
    assert_eq!((loud.heard.len(), gone), (1, vec![]));
    // (from latent frame 5 to 10; a sound at frame 6 begins at the 10th)
    for (frame, gives) in [(5, vec![3]), (6, vec![])] {
        let (_, gone) = loud.hold_sound(video::HeldSound { frame, ..cut.clone() });
        assert_eq!(gone, gives, "at frame {frame}");
    }
    let (late, _) = both.hold_sound(video::HeldSound {
        frame: 20,
        latent: sound.clone(),
    });
    assert!(late.misfit(&s).unwrap().contains("sound"));
    let m = Sampler::load(&e, &path).unwrap();
    let want = call(&m, &loud, (8192, 1));
    pin("velocity with a held clip and sound", &want, HELD_CLIP, 2e-3);
    assert!(bits(&call(&m, &loud, (100, 2))) == bits(&want));
    assert!(bits(&call(&m, &moving, (8192, 1))) != bits(&want));
    let want = call(&m, &both, (8192, 1));
    pin("velocity with held frames", &want, HELD, 2e-3);
    for split in [(16, 1), (100, 2)] {
        assert!(
            bits(&call(&m, &both, split)) == bits(&want),
            "split {split:?}: another result"
        );
    }
    let first_only = call(&m, &cond(vec![first.clone()]), (8192, 1));
    let swapped = call(
        &m,
        &cond(vec![
            video::Held {
                frame: 21,
                ..first.clone()
            },
            video::Held {
                frame: 0,
                ..last.clone()
            },
        ]),
        (8192, 1),
    );
    assert!(bits(&first_only) != bits(&want) && bits(&swapped) != bits(&want));
    m.free(&e).unwrap();
    let m = Sampler::load_as(&e, &path, Residency::Park, Residency::Park).unwrap();
    assert!(
        bits(&call(&m, &both, (8192, 1))) == bits(&want),
        "streamed, the velocity differs"
    );
    m.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// A LoRA beside the video model's int8 products: what merging it into the weights comes to where it is large beside
/// their rounding, taken back by the same LoRA at the opposite strength, and the same streamed and resident.
#[test]
fn a_video_lora_runs_beside_the_int8_products() {
    let Some(e) = engine() else { return };
    let (path, lora) = (temp("dit-video-lora"), temp("lora-video.safetensors"));
    small_dit_for(&path, true);
    let mut g = Gen::new(53);
    let (d, nq, ao, f) = (DIT_D, 768, 256, 512);
    for b in ["blocks.0", "blocks.1", "token_refiner.blocks.1"] {
        for (l, n, k) in [
            ("attn.qkv_proj", nq, d),
            ("attn.out_proj", d, ao),
            ("mlp.fc1", 2 * f, d),
            ("mlp.fc2", d, f),
        ] {
            let p = format!("diffusion_model.{b}.{l}");
            g.bf16(&format!("{p}.lora_A.weight"), &[4, k], 1.0 / (k as f32).sqrt(), 0.0);
            g.bf16(&format!("{p}.lora_B.weight"), &[n, 4], 0.05, 0.0);
            g.f32(&format!("{p}.alpha"), &[1], 0.0, 2.0);
        }
    }
    write_st(&lora, &g.t);
    let mut r = Rng::new(29);
    let text = Tensor::from_f32(&e.dev, [5, TE_D], &r.vec_f32(5 * TE_D)).unwrap();
    let s = VideoShape::of(192, 128, 22);
    let x = Tensor::from_f32(&e.dev, [s.values()], &r.vec_f32(s.values())).unwrap();
    let call = |m: &Sampler| {
        let p = m.video_prompt(&e, &video::Cond::text(text.clone()), &s, 7).unwrap();
        let run = m.video_run(&e, &p, s).unwrap();
        run.velocity(&e, &x, 0.7).unwrap().to_f32().unwrap()
    };
    let far = |a: &[f32], b: &[f32]| {
        let d: f64 = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        (d / b.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt()
    };
    let m = Sampler::load_as(&e, &path, Residency::Park, Residency::Park).unwrap();
    let plain = call(&m);
    let with = m.with_lora(&e, &lora, 1.0).unwrap();
    let on = call(&with);
    let change = far(&on, &plain);
    assert!(change > 0.02, "the LoRA changes the velocity by {change}");
    pin("velocity with a LoRA", &on, LORA, 2e-3);
    let off = call(&with.with_lora(&e, &lora, -1.0).unwrap());
    let left = far(&off, &plain);
    assert!(left < 0.05 * change, "taken back, {left} of {change} is left");
    assert!(bits(&call(&m)) == bits(&plain), "the model it was put on has changed");
    with.make_resident(&e).unwrap();
    assert!(bits(&call(&with)) == bits(&on), "resident, the velocity differs");
    with.evict(&e).unwrap();
    drop(with);
    m.free(&e).unwrap();
    for p in [path, lora] {
        let _ = std::fs::remove_file(p);
    }
}

const HELD_CLIP: &[f64] = &[
    18496.0,
    -0.015986375706312634,
    0.5772787947986645,
    0.7897908842081438,
    -0.2714530825614929,
    -0.04117388278245926,
    0.2895573377609253,
    0.022531650960445404,
    0.3003152906894684,
    -1.3121079206466675,
    0.38511285185813904,
    -1.8365569114685059,
];
const HELD: &[f64] = &[
    18496.0,
    -0.017214214279107704,
    0.5770870477668993,
    0.7894438698486614,
    -0.28304100036621094,
    -0.04695174843072891,
    0.278281033039093,
    0.03410664200782776,
    0.2872372567653656,
    -1.286436676979065,
    0.3748463988304138,
    -1.811482548713684,
];
const LORA: &[f64] = &[
    18496.0,
    0.002345357689683029,
    0.5668471080577222,
    0.7865635643603504,
    0.2674105167388916,
    0.9210394620895386,
    -0.6921669840812683,
    1.1455373764038086,
    -0.6459305286407471,
    0.7204674482345581,
    0.8067653179168701,
    0.3394445776939392,
];

/// The video VAE's encoder on one frame of three tiles, two of them overlapping, and on a clip: pinned. A clip begins as a
/// picture of its first frame does, and each 17 frames of it are encoded as if they were alone.
#[test]
fn frame_encoder_pinned() {
    let Some(e) = engine() else { return };
    let path = temp("vae-video-encoder");
    let mut g = Gen::new(59);
    let conv = |g: &mut Gen, n: &str, o: usize, i: usize, k: usize| {
        g.f16(
            &format!("{n}.weight"),
            &[o, i, k, k, k],
            1.0 / ((i * k * k) as f32).sqrt(),
            0.0,
        );
        g.f16(&format!("{n}.bias"), &[o], 0.05, 0.0);
    };
    let norm = |g: &mut Gen, n: &str, ch: usize| {
        g.f16(&format!("{n}.weight"), &[ch], 0.1, 1.0);
        g.f16(&format!("{n}.bias"), &[ch], 0.05, 0.0);
    };
    g.f16("latents_mean", &[24], 0.1, 0.0);
    g.f16("latents_std", &[24], 0.1, 1.0);
    conv(&mut g, "encoder.conv_in", 32, 3, 3);
    let mut ch = 32;
    for l in 0..5 {
        let p = format!("encoder.down.{l}");
        let to = if l == 1 { 64 } else { ch };
        for b in 0..2 {
            let q = format!("{p}.block.{b}");
            norm(&mut g, &format!("{q}.norm1"), ch);
            conv(&mut g, &format!("{q}.conv1"), to, ch, 3);
            norm(&mut g, &format!("{q}.norm2"), to);
            conv(&mut g, &format!("{q}.conv2"), to, to, 3);
            if to != ch {
                conv(&mut g, &format!("{q}.nin_shortcut"), to, ch, 1);
            }
            ch = to;
        }
        if l < 4 {
            conv(&mut g, &format!("{p}.downsample.conv"), ch, ch, 3);
        }
    }
    norm(&mut g, "encoder.norm_out", ch);
    conv(&mut g, "encoder.conv_out", 48, ch, 3);
    conv(&mut g, "quant_conv", 48, 48, 1);
    write_st(&path, &g.t);
    let enc = FrameEncoder::load(&e, &path, false).unwrap();
    // (smooth, as pictures are)
    let (w, h) = (416, 256);
    let rgb: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (c, x, y) = ((i % 3) as f32, (i / 3 % w) as f32, (i / 3 / w) as f32);
            0.5 + 0.4 * (x * 0.03 + c).sin() * (y * 0.05 - c).cos()
        })
        .collect();
    let lat = enc.encode(&e, &rgb, w, h).unwrap();
    assert_eq!(lat.shape.0, [24, 1, 16, 26]);
    pin("a frame's latent", &lat.to_f32().unwrap(), FRAME, 2e-3);
    assert!(enc.encode(&e, &rgb, w - 1, h).is_err());

    let shot = |t: usize| -> Vec<f32> { rgb.iter().map(|v| v * (1.0 - 0.02 * t as f32)).collect() };
    let whole = FrameEncoder::load(&e, &path, true).unwrap();
    let clip = |from: usize, n: usize| {
        let mut done = vec![];
        let z = whole
            .encode_clip(&e, n, &mut |i| Ok(shot(from + i)), (w, h), &mut |k, of| {
                done.push((k, of));
                Ok(())
            })
            .unwrap();
        let tiles = 2 * n.div_ceil(17);
        assert_eq!(done, (1..=tiles).map(|k| (k, tiles)).collect::<Vec<_>>());
        z
    };
    let (all, last) = (clip(0, 22), clip(17, 5));
    assert_eq!(
        (all.shape.0.clone(), last.shape.0.clone()),
        (vec![24, 7, 16, 26], vec![24, 2, 16, 26])
    );
    let (all, last, lat) = (all.to_f32().unwrap(), last.to_f32().unwrap(), lat.to_f32().unwrap());
    pin("a clip's latent", &all, CLIP, 2e-3);
    let plane = 16 * 26;
    for c in 0..24 {
        let of = |v: &[f32], frames: usize, f: usize| v[(c * frames + f) * plane..][..plane].to_vec();
        let near = |a: Vec<f32>, b: Vec<f32>| a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 0.01);
        assert!(near(of(&all, 7, 0), of(&lat, 1, 0)), "channel {c} of the first frame");
        for f in 0..2 {
            assert!(
                near(of(&all, 7, 5 + f), of(&last, 2, f)),
                "channel {c} of the second run"
            );
        }
    }
    assert!(
        whole
            .encode_clip(&e, 18, &mut |i| Ok(shot(i)), (w, h), &mut |_, _| Ok(()))
            .is_err()
    );
    assert!(
        enc.encode_clip(&e, 5, &mut |i| Ok(shot(i)), (w, h), &mut |_, _| Ok(()))
            .is_err()
    );
    let _ = std::fs::remove_file(&path);
}

const CLIP: &[f64] = &[
    69888.0,
    -0.006056038749019582,
    0.21969539188885653,
    0.2841456020148499,
    -0.6165875196456909,
    0.14017270505428314,
    -0.19378285109996796,
    0.49336206912994385,
    0.1559750884771347,
    -0.3920818269252777,
    -0.02488509565591812,
    0.12369735538959503,
];
const FRAME: &[f64] = &[
    9984.0,
    0.001545761272401099,
    0.15538898206911947,
    0.19683222720506038,
    -0.4251475930213928,
    -0.044158145785331726,
    -0.09820105135440826,
    -0.17704053223133087,
    -0.1973118782043457,
    0.18848194181919098,
    -0.15536752343177795,
    0.4469139873981476,
];

/// The latent upscaler to a size that is no multiple of the first: pinned, the same streamed, and following the scale.
#[test]
fn latent_upscaler_pinned_and_streamed_alike() {
    let Some(e) = engine() else { return };
    let path = temp("h3-latent-upscaler");
    let mut g = Gen::new(61);
    let ch = 64;
    let conv = |g: &mut Gen, n: &str, o: usize, i: usize| {
        g.bf16(
            &format!("{n}.weight"),
            &[o, i, 3, 3, 3],
            0.7 / ((i * 27) as f32).sqrt(),
            0.0,
        );
        g.bf16(&format!("{n}.bias"), &[o], 0.05, 0.0);
    };
    let vec = |g: &mut Gen, n: &str, mean: f32| {
        g.bf16(&format!("{n}.weight"), &[ch], 0.1, mean);
        g.bf16(&format!("{n}.bias"), &[ch], 0.05, 0.0);
    };
    let linear = |g: &mut Gen, n: &str, o: usize, i: usize| {
        g.bf16(&format!("{n}.weight"), &[o, i], 1.0 / (i as f32).sqrt(), 0.0);
        g.bf16(&format!("{n}.bias"), &[o], 0.05, 0.0);
    };
    conv(&mut g, "conv_in", ch, 24);
    linear(&mut g, "embed.0", 64, 1);
    linear(&mut g, "embed.2", 64, 64);
    for root in ["in_blocks", "out_blocks"] {
        // (a block, a convolution over time, a block)
        for b in [0, 2] {
            let p = format!("{root}.{b}");
            vec(&mut g, &format!("{p}.in_layers.0"), 1.0);
            conv(&mut g, &format!("{p}.in_layers.2"), ch, ch);
            linear(&mut g, &format!("{p}.emb_layers.1"), 2 * ch, 64);
            vec(&mut g, &format!("{p}.out_norm"), 1.0);
            conv(&mut g, &format!("{p}.out_layers.2"), ch, ch);
        }
        let p = format!("{root}.1");
        vec(&mut g, &format!("{p}.norm"), 1.0);
        g.bf16(&format!("{p}.dwconv.weight"), &[ch, 1, 5, 1, 1], 0.4, 0.0);
        g.bf16(&format!("{p}.dwconv.bias"), &[ch], 0.05, 0.0);
        g.bf16(
            &format!("{p}.pwconv.weight"),
            &[ch, ch, 1, 1, 1],
            1.0 / (ch as f32).sqrt(),
            0.0,
        );
        g.bf16(&format!("{p}.pwconv.bias"), &[ch], 0.05, 0.0);
    }
    vec(&mut g, "norm_out", 1.0);
    conv(&mut g, "conv_out", 24, ch);
    write_st(&path, &g.t);
    let ck = Checkpoint::open(&path).unwrap();
    let x = Tensor::from_f32(&e.dev, [24, 7, 10, 16], &Rng::new(67).vec_f32(24 * 7 * 10 * 16)).unwrap();
    let up = |m: &LatentUpscaler, to| m.upscale(&e, &x, to, &mut |_, _| Ok(())).unwrap();
    let m = LatentUpscaler::load(&e, &ck, Residency::Park).unwrap();
    let streamed = up(&m, [18, 28]);
    assert_eq!(streamed.shape.0, [24, 7, 18, 28]);
    let streamed = streamed.to_f32().unwrap();
    pin("an upscaled latent", &streamed, UPSCALED, 2e-3);
    m.make_resident(&e).unwrap();
    assert!(
        bits(&up(&m, [18, 28]).to_f32().unwrap()) == bits(&streamed),
        "resident, the latent differs"
    );
    m.evict(&e).unwrap();
    assert_eq!(up(&m, [6, 8]).shape.0, [24, 7, 6, 8]);
    let _ = std::fs::remove_file(&path);
}

const UPSCALED: &[f64] = &[
    84672.0,
    -0.007596824283831107,
    0.5850535912326551,
    0.7381340063370145,
    -1.1569780111312866,
    -0.7878993153572083,
    -0.4062625467777252,
    1.2658299207687378,
    -0.3323461711406708,
    -0.31197822093963623,
    -0.0834723711013794,
    -0.04606030881404877,
];

/// The video VAE's decoder on two runs of frames and tiles three deep (480 pixels): pinned, and streamed alike.
#[test]
fn video_vae_pinned_and_streamed_alike() {
    let path = temp("vae-video");
    // (2048 wide in the file's norm alone tells it from the image VAE: this one is too, with a small MLP)
    let (dim, ff) = (2048, 256);
    let mut g = Gen::new(43);
    let sd = 1.0 / (dim as f32).sqrt();
    g.f16("latents_mean", &[24], 0.1, 0.0);
    g.f16("latents_std", &[24], 0.1, 1.0);
    g.f16("post_quant_conv.weight", &[24, 24, 1, 1, 1], 1.0 / 24f32.sqrt(), 0.0);
    g.f16("post_quant_conv.bias", &[24], 0.1, 0.0);
    g.f16("decoder.x_embedder.weight", &[dim, 24], 0.2, 0.0);
    g.f16("decoder.x_embedder.bias", &[dim], 0.1, 0.0);
    g.f16("decoder.register_tokens", &[1, 4, dim], 1.0, 0.0);
    for b in 0..2 {
        let p = format!("decoder.transformer_blocks.{b}");
        for n in ["norm1.weight", "norm2.weight"] {
            g.f16(&format!("{p}.{n}"), &[dim], 0.2, 1.0);
        }
        for n in ["scale1", "scale2"] {
            g.f16(&format!("{p}.{n}"), &[dim], 0.1, 0.3);
        }
        for (n, o, i) in [
            ("attn.to_qkv", 3 * dim, dim),
            ("attn.to_out", dim, dim),
            ("ff.w1", 2 * ff, dim),
            ("ff.w2", dim, ff),
        ] {
            let f = if i == ff { 1.0 / (ff as f32).sqrt() } else { sd };
            g.f16(&format!("{p}.{n}.weight"), &[o, i], f, 0.0);
            g.f16(&format!("{p}.{n}.bias"), &[o], 0.1, 0.0);
        }
    }
    g.f16("decoder.norm_out.weight", &[dim], 0.2, 1.0);
    g.f16("decoder.norm_out.bias", &[dim], 0.1, 0.0);
    g.f16("decoder.proj_out.weight", &[3072, dim], 1.0 * sd, 0.0);
    g.f16("decoder.proj_out.bias", &[3072], 0.2, 0.0);
    write_st(&path, &g.t);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::Vae, &ck), Ok(MINIMAX_VIDEO));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let s = VideoShape::of(256, 480, 39);
    let mut r = Rng::new(19);
    let lat = r.vec_f32(s.video_values());
    let lat = Tensor::from_f32(&e.dev, [24, s.frames, s.h, s.w], &lat).unwrap();
    let decode = |v: &VideoVae| {
        let mut out: Vec<Vec<u8>> = vec![];
        v.decode(&e, &lat, &mut |f| {
            out.push(f.to_vec());
            Ok(())
        })
        .unwrap();
        out
    };
    let v = VideoVae::load(&e, &path, Residency::Load).unwrap();
    let want = decode(&v);
    v.free(&e).unwrap();
    assert_eq!((want.len(), want[0].len()), (s.video_frames(), 3 * 256 * 480));
    let px: Vec<f32> = want.iter().flatten().map(|b| *b as f32).collect();
    pin(
        "video frames",
        &px,
        &[
            14376960.0,
            114.67213033909812,
            114.67213033909812,
            119.85684612843333,
            99.0,
            138.0,
            208.0,
            114.0,
            139.0,
            107.0,
            185.0,
            150.0,
        ],
        1e-2,
    );
    let v = VideoVae::load(&e, &path, Residency::Park).unwrap();
    assert!(decode(&v) == want, "streamed, the frames differ");
    assert_eq!(e.weights.held().1, 0);
    v.make_resident(&e).unwrap();
    assert!(decode(&v) == want, "resident, the frames differ");
    // a caller that stops ends the decode
    let mut n = 0;
    let r = v.decode(&e, &lat, &mut |_| {
        n += 1;
        if n == 2 {
            Err(pixelago_engine::error::Error::Interrupted)
        } else {
            Ok(())
        }
    });
    assert!(matches!(r, Err(pixelago_engine::error::Error::Interrupted)) && n == 2);
    v.free(&e).unwrap();
    let _ = std::fs::remove_file(&path);
}

/// The audio VAE's decoder, 800 samples a latent frame in each ear: pinned, each ear on its own.
#[test]
fn audio_vae_pinned() {
    let path = temp("vae-audio");
    let (wide, mut ch) = (64, 256);
    let mut g = Gen::new(47);
    let conv = |g: &mut Gen, n: &str, shape: [usize; 3], fan: usize, bias: usize| {
        g.f32(&format!("{n}.weight"), &shape, 1.5 / (fan as f32).sqrt(), 0.0);
        if bias > 0 {
            g.f32(&format!("{n}.bias"), &[bias], 0.02, 0.0);
        }
    };
    let snake = |g: &mut Gen, n: &str, ch: usize| {
        g.f32(&format!("{n}.act.alpha"), &[ch], 0.3, 0.0);
        g.f32(&format!("{n}.act.beta"), &[ch], 0.3, 0.0);
        g.f32(&format!("{n}.upsample.filter"), &[1, 1, 12], 0.02, 1.0 / 12.0);
        g.f32(&format!("{n}.downsample.lowpass.filter"), &[1, 1, 12], 0.02, 1.0 / 12.0);
    };
    g.f32("latents_mean", &[32], 0.1, 0.0);
    g.f32("latents_std", &[32], 0.1, 1.0);
    conv(&mut g, "dec_in_proj", [wide, 32, 1], 32, wide);
    conv(&mut g, "decoder.conv_pre", [ch, wide, 7], 7 * wide, ch);
    for (s, taps) in [9, 9, 4, 4, 4, 4, 4].into_iter().enumerate() {
        conv(
            &mut g,
            &format!("decoder.ups.{s}.0"),
            [ch, ch / 2, taps],
            2 * ch,
            ch / 2,
        );
        ch /= 2;
        for (j, taps) in [3, 7, 11].into_iter().enumerate() {
            let p = format!("decoder.resblocks.{}", 3 * s + j);
            for l in 0..3 {
                conv(&mut g, &format!("{p}.convs1.{l}"), [ch, ch, taps], 4 * taps * ch, ch);
                conv(&mut g, &format!("{p}.convs2.{l}"), [ch, ch, taps], 4 * taps * ch, ch);
            }
            for k in 0..6 {
                snake(&mut g, &format!("{p}.activations.{k}"), ch);
            }
        }
    }
    snake(&mut g, "decoder.activation_post", ch);
    conv(&mut g, "decoder.conv_post", [1, ch, 7], 40 * ch, 0);
    write_st(&path, &g.t);
    let ck = Checkpoint::open(&path).unwrap();
    assert_eq!(recognise(Part::Vae, &ck), Ok(MINIMAX_AUDIO));
    drop(ck);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let vae = AudioVae::load(&path).unwrap();
    let mut r = Rng::new(23);
    let v = r.vec_f32(32 * 2 * 9);
    let got = vae
        .decode(&e, &Tensor::from_f32(&e.dev, [32, 2, 9], &v).unwrap())
        .unwrap();
    assert_eq!((got.len(), got[0].len(), got[1].len()), (2, 7200, 7200));
    pin(
        "sound",
        &got.concat(),
        &[
            14400.0,
            0.000887521909751538,
            0.006604455361563548,
            0.008508757710586498,
            0.005503685679286718,
            -0.004861540161073208,
            0.00478191627189517,
            -0.0053358739241957664,
            -0.001843311358243227,
            0.003667187876999378,
            -0.002886166563257575,
            0.0031712776981294155,
        ],
        2e-3,
    );
    // the ears swapped: the same sounds, swapped
    let w: Vec<f32> = v.chunks(18).flat_map(|c| [&c[9..], &c[..9]].concat()).collect();
    let back = vae
        .decode(&e, &Tensor::from_f32(&e.dev, [32, 2, 9], &w).unwrap())
        .unwrap();
    assert!(bits(&back[0]) == bits(&got[1]) && bits(&back[1]) == bits(&got[0]));
    let _ = std::fs::remove_file(&path);
}
