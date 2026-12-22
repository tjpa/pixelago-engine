//! The FLUX.2 / FLUX.1 VAE under the weight store, on small VAEs of the same design the test writes (random weights):
//! loaded, parked and streamed, and made resident, it decodes and encodes to the same bits, and the store holds what
//! the memory plan counts for it (`decoder_bytes`): the decoder when resident, nothing once evicted or streamed.

mod common;
use common::*;

use pixelago_engine::models::Tiling;
use pixelago_engine::models::flux2::vae::{Vae, decoder_bytes};
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::{Residency, Tensor};

/// writes a .safetensors file of F32 tensors: (name, shape, values)
fn write_st(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, shape, v) in tensors {
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + 4 * v.len()]}),
        );
        off += 4 * v.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for (_, _, v) in tensors {
        out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, out).unwrap();
}

/// A checkpoint's tensors as they are made, with random values.
struct Gen {
    r: Rng,
    t: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Gen {
    fn add(&mut self, name: String, shape: Vec<usize>, scale: f32, shift: f32) {
        let n = shape.iter().product();
        let v = (0..n).map(|_| self.r.f32() * scale + shift).collect();
        self.t.push((name, shape, v));
    }

    fn conv(&mut self, p: &str, o: usize, i: usize, k: usize) {
        self.conv_scaled(p, o, i, k, 1.0);
    }

    /// a convolution whose output is `f` times the usual
    fn conv_scaled(&mut self, p: &str, o: usize, i: usize, k: usize, f: f32) {
        self.add(
            format!("{p}.weight"),
            vec![o, i, k, k],
            f / ((i * k * k) as f32).sqrt(),
            0.0,
        );
        self.add(format!("{p}.bias"), vec![o], 0.1 * f, 0.0);
    }

    fn norm(&mut self, p: &str, c: usize) {
        self.add(format!("{p}.weight"), vec![c], 0.2, 1.0);
        self.add(format!("{p}.bias"), vec![c], 0.1, 0.0);
    }

    fn resnet(&mut self, p: &str, i: usize, o: usize) {
        self.norm(&format!("{p}.norm1"), i);
        self.conv(&format!("{p}.conv1"), o, i, 3);
        self.norm(&format!("{p}.norm2"), o);
        self.conv(&format!("{p}.conv2"), o, o, 3);
        if i != o {
            self.conv(&format!("{p}.conv_shortcut"), o, i, 1);
        }
    }

    fn mid(&mut self, p: &str, c: usize) {
        self.resnet(&format!("{p}.mid_block.resnets.0"), c, c);
        let a = format!("{p}.mid_block.attentions.0");
        self.norm(&format!("{a}.group_norm"), c);
        for l in ["to_q", "to_k", "to_v", "to_out.0"] {
            self.add(format!("{a}.{l}.weight"), vec![c, c], 1.0 / (c as f32).sqrt(), 0.0);
            self.add(format!("{a}.{l}.bias"), vec![c], 0.1, 0.0);
        }
        self.resnet(&format!("{p}.mid_block.resnets.1"), c, c);
    }
}

/// A small VAE in the diffusers layout: channels 64 and 32 (GroupNorm's 32 groups), the FLUX.2 kind (32 latent
/// channels packed to 128, batch-norm statistics, quant convolutions) or the FLUX.1 kind (16 channels at /8).
fn small_vae(path: &std::path::Path, flux2: bool) {
    let mut g = Gen {
        r: Rng::new(if flux2 { 11 } else { 5 }),
        t: vec![],
    };
    let z = if flux2 { 32 } else { 16 };
    // decoder: 64 channels, then 32 from the second up block; three 2x upsamples
    if flux2 {
        g.conv("post_quant_conv", z, z, 1);
    }
    // (conv_in's output small, its variance of the order of 1e-6, so GroupNorm's eps (1e-6) is a visible part of the
    // first norm's variance; the norm brings it back to unit size)
    g.conv_scaled("decoder.conv_in", 64, z, 3, 0.003);
    g.mid("decoder", 64);
    let mut c = 64;
    for (b, o) in [64, 32, 32, 32].into_iter().enumerate() {
        for r in 0..3 {
            g.resnet(&format!("decoder.up_blocks.{b}.resnets.{r}"), c, o);
            c = o;
        }
        if b < 3 {
            g.conv(&format!("decoder.up_blocks.{b}.upsamplers.0.conv"), c, c, 3);
        }
    }
    g.norm("decoder.conv_norm_out", 32);
    g.conv("decoder.conv_out", 3, 32, 3);
    // encoder: 32 channels, then 64 from the second down block; three stride-2 convolutions
    // (small, as the decoder's)
    g.conv_scaled("encoder.conv_in", 32, 3, 3, 0.003);
    let mut c = 32;
    for (b, o) in [32, 64, 64, 64].into_iter().enumerate() {
        for r in 0..2 {
            g.resnet(&format!("encoder.down_blocks.{b}.resnets.{r}"), c, o);
            c = o;
        }
        if b < 3 {
            g.conv(&format!("encoder.down_blocks.{b}.downsamplers.0.conv"), c, c, 3);
        }
    }
    g.mid("encoder", 64);
    g.norm("encoder.conv_norm_out", 64);
    g.conv("encoder.conv_out", 2 * z, 64, 3);
    if flux2 {
        g.conv("quant_conv", 2 * z, 2 * z, 1);
        // (variances of the order of 0.01, so BN_EPS (1e-4) is a visible part of them)
        g.add("bn.running_mean".into(), vec![128], 0.3, 0.0);
        g.add("bn.running_var".into(), vec![128], 0.005, 0.01);
    }
    write_st(path, &g.t);
}

/// A decode's bytes and an encode's bits.
fn run(e: &pixelago_engine::Engine, vae: &Vae, lat: &Tensor, rgb: &[u8]) -> (Vec<u8>, Vec<u32>) {
    let (img, w, h) = vae.decode(e, lat).unwrap();
    assert_eq!((w, h), (32, 32));
    let enc = vae.encode(e, rgb, 32, 32).unwrap();
    (img, enc.to_f32().unwrap().iter().map(|v| v.to_bits()).collect())
}

/// The recorded fingerprints of the decode (its bytes) and the encode, FLUX.2's then FLUX.1's.
const PINS: [(&[f64], &[f64]); 2] = [
    (
        &[
            3072.0,
            134.26822916666666,
            134.26822916666666,
            140.33530809428063,
            132.0,
            133.0,
            125.0,
            149.0,
            134.0,
            138.0,
            142.0,
            144.0,
        ],
        &[
            512.0,
            -0.14529093651435687,
            2.025855828800559,
            2.571610465710838,
            1.1743698120117188,
            -0.14833198487758636,
            -0.6625820994377136,
            -1.2409048080444336,
            -0.12746916711330414,
            1.691981315612793,
            -0.5818761587142944,
            3.2869668006896973,
        ],
    ),
    (
        &[
            3072.0,
            114.3271484375,
            114.3271484375,
            122.09238225494455,
            127.0,
            91.0,
            129.0,
            150.0,
            137.0,
            102.0,
            108.0,
            132.0,
        ],
        &[
            256.0,
            -0.04479205913548867,
            0.09908892963130711,
            0.12628265008430947,
            -0.04630143567919731,
            -0.10504887253046036,
            0.01311935018748045,
            -0.1252925843000412,
            -0.12792663276195526,
            0.03390861675143242,
            0.051033101975917816,
            0.187721848487854,
        ],
    ),
];

fn check(flux2: bool) {
    let path = std::env::temp_dir().join(format!(
        "pixelago-flux-vae-{}-{}.safetensors",
        if flux2 { 2 } else { 1 },
        std::process::id()
    ));
    small_vae(&path, flux2);
    let Some(e) = engine() else {
        let _ = std::fs::remove_file(&path);
        return;
    };
    let ck = Checkpoint::open(&path).unwrap();
    let all: u64 = ck
        .tensors
        .iter()
        .filter(|(n, _)| !n.starts_with("bn."))
        .map(|(_, t)| t.bytes)
        .sum();
    let dec = decoder_bytes(&ck);
    assert!(dec > 0 && dec < all);
    let mut r = Rng::new(3);
    // (FLUX.2's latent batch-normalized, so ten times the spread: its standard deviations are about 0.1)
    let (c, s, spread) = if flux2 { (128, 2, 10.0) } else { (16, 4, 1.0) };
    let lat_v: Vec<f32> = (0..c * s * s).map(|_| spread * r.f32()).collect();
    let lat = Tensor::from_f32(&e.dev, [c, s, s], &lat_v).unwrap();
    let rgb: Vec<u8> = (0..32 * 32 * 3).map(|_| (r.f32().abs() * 255.0) as u8).collect();
    let gpu = || e.weights.held().1;

    // loaded: every weight on the GPU for good
    let loaded = Vae::load(&e, &path, false).unwrap();
    e.weights.ready().unwrap();
    assert_eq!(gpu(), all);
    let want = run(&e, &loaded, &lat, &rgb);
    // (pinned: a change to the arithmetic moves them; another GPU's rounding does not)
    let (dec_pin, enc_pin) = PINS[if flux2 { 0 } else { 1 }];
    let what = if flux2 { "FLUX.2 VAE" } else { "FLUX.1 VAE" };
    let decoded: Vec<f32> = want.0.iter().map(|b| *b as f32).collect();
    let encoded: Vec<f32> = want.1.iter().map(|b| f32::from_bits(*b)).collect();
    if std::env::var_os("PIXELAGO_SHOW").is_some() {
        eprintln!("{what} decode: &{:?}", fingerprint(&decoded));
        eprintln!("{what} encode: &{:?}", fingerprint(&encoded));
    } else {
        pin(&format!("{what} decode"), &decoded, dec_pin, 1e-2);
        pin(&format!("{what} encode"), &encoded, enc_pin, 2e-3);
    }
    drop(loaded);
    e.dev.synchronize().unwrap();
    assert_eq!(gpu(), 0, "a dropped VAE leaves nothing on the GPU");

    // parked: nothing on the GPU; each pass streams its weights and drops them
    let vae = Vae::load_as(&e, &path, false, Residency::Park).unwrap();
    assert_eq!(gpu(), 0);
    assert!(run(&e, &vae, &lat, &rgb) == want, "streamed, the pictures differ");
    assert_eq!(gpu(), 0, "a streamed pass leaves nothing on the GPU");

    // resident: the decoder held (what the memory plan counts), the encoder streamed
    vae.make_resident(&e).unwrap();
    assert_eq!(gpu(), dec);
    assert!(run(&e, &vae, &lat, &rgb) == want, "resident, the pictures differ");
    assert_eq!(gpu(), dec, "the encoder streams beside a resident decoder");
    vae.make_resident(&e).unwrap();
    assert_eq!(gpu(), dec, "making it resident twice holds it once");

    // evicted: what the plan counted is freed
    vae.evict(&e).unwrap();
    assert_eq!(gpu(), 0);
    assert!(run(&e, &vae, &lat, &rgb) == want, "evicted, the pictures differ");
    drop(vae);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn flux2_vae_streamed_and_resident_alike_holding_what_the_plan_counts() {
    check(true);
}

#[test]
fn flux1_vae_streamed_and_resident_alike_holding_what_the_plan_counts() {
    check(false);
}

/// The real VAE files (in PIXELAGO_MODELS/vae; those of them that are there, and at least one): made resident, the store's GPU total rises by
/// `decoder_bytes` (the memory plan counts its MB), and evicting takes it back off.
#[test]
#[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
fn real_vaes_hold_and_free_what_the_plan_counts() {
    let models = pixelago_engine::testing::models();
    let Some(e) = engine() else { return };
    let mut checked = 0;
    for f in ["flux2-vae_small.safetensors", "ae.safetensors"] {
        let path = models.join("vae").join(f);
        let Ok(ck) = Checkpoint::open(&path) else {
            eprintln!("skipped: no {}", path.display());
            continue;
        };
        checked += 1;
        let dec = decoder_bytes(&ck);
        let before = e.weights.held().1;
        let vae = Vae::load_as(&e, &path, false, Residency::Park).unwrap();
        assert_eq!(e.weights.held().1, before, "{f}: parked, nothing on the GPU");
        vae.make_resident(&e).unwrap();
        assert_eq!(e.weights.held().1 - before, dec, "{f}: resident, the decoder");
        eprintln!(
            "{f}: resident {} MB (the plan counts {} MB)",
            dec as f64 / 1048576.0,
            dec >> 20
        );
        vae.evict(&e).unwrap();
        assert_eq!(e.weights.held().1, before, "{f}: evicted, freed");
    }
    assert!(checked > 0, "neither VAE file is in {}", models.display());
}

/// The FLUX.1, FLUX.2 and SeedVR2 VAEs (PIXELAGO_MODELS/vae/: ae, flux2-vae, seedvr2_ema_vae_fp16; those present): a
/// picture encoded in tiles gives the latent a whole encode does, and that latent decoded in tiles the picture a whole
/// decode does: in F32 to rounding, and with TF32 (as the nodes load it) no further from the whole pass than TF32's own
/// rounding takes it from F32's. With the layers at the latent's resolution tiled too (as when they do not fit whole,
/// their attention then seeing a tile), the passes still give the picture's shape and stay near the whole pass.
#[test]
#[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
fn tiles_give_what_the_whole_pass_does() {
    let Some(e) = engine() else { return };
    let (w, h) = (448, 320);
    let px: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (p, c) = (i / 3, i % 3);
            let (x, y) = ((p % w) as f32, (p / w) as f32);
            ((x * 0.05 + c as f32).sin() * (y * 0.031).cos() + ((x * y * 0.001).sin() * 0.3)).clamp(-1.0, 1.0)
        })
        .collect();
    let rel = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| {
            (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))
        });
        (n / d).sqrt()
    };
    let mut ran = 0;
    for file in ["ae", "flux2-vae", "seedvr2_ema_vae_fp16"] {
        let path = pixelago_engine::testing::models().join(format!("vae/{file}.safetensors"));
        if !path.exists() {
            eprintln!("{file}: skipped, no {}", path.display());
            continue;
        }
        ran += 1;
        // (whole latent, tiled latent, whole picture, tiled picture) with the VAE in F32 or TF32
        let run = |tf32: bool, latent_layers_tiled: bool| {
            let vae = Vae::load_as(&e, &path, tf32, Residency::Park).unwrap();
            let whole = vae.encode_f32(&e, &px, w, h).unwrap();
            vae.tile_latent_layers(latent_layers_tiled);
            // (smaller tiles with the latent's layers tiled, so those layers are cut too)
            let tile = if latent_layers_tiled { 64 } else { 128 };
            let tiled = vae.encode_tiled_f32(&e, &px, w, h, tile, &mut |_, _| {}).unwrap();
            let a = vae.decode_f32(&e, &whole).unwrap().to_f32().unwrap();
            let b = vae
                .decode_tiled_f32(&e, &whole, tile / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            (whole.to_f32().unwrap(), tiled.to_f32().unwrap(), a, b)
        };
        let (zf, tf, af, bf) = run(false, false);
        let (zt, tt, at, bt) = run(true, false);
        let (enc_f32, dec_f32) = (rel(&tf, &zf), rel(&bf, &af));
        let (enc_tf32, dec_tf32) = (rel(&tt, &zt), rel(&bt, &at));
        let (enc_round, dec_round) = (rel(&zt, &zf), rel(&at, &af));
        eprintln!(
            "{file} encode: tiled from whole {enc_f32:.2e} in F32, {enc_tf32:.2e} in TF32 (TF32 from F32: {enc_round:.2e})"
        );
        eprintln!(
            "{file} decode: tiled from whole {dec_f32:.2e} in F32, {dec_tf32:.2e} in TF32 (TF32 from F32: {dec_round:.2e})"
        );
        assert!(
            enc_f32 < 5e-5 && dec_f32 < 5e-5,
            "{file}: in F32, tiles are {enc_f32:.2e} and {dec_f32:.2e} from whole"
        );
        assert!(
            enc_tf32 <= enc_round && dec_tf32 <= dec_round,
            "{file}: in TF32, tiles are further from whole than TF32 is from F32"
        );
        let (zl, tl, al, bl) = run(false, true);
        let (enc_l, dec_l) = (rel(&tl, &zl), rel(&bl, &al));
        eprintln!("{file} with the latent's layers tiled: encode {enc_l:.2e}, decode {dec_l:.2e} from whole");
        assert!(
            enc_l < 0.2 && dec_l < 0.2,
            "{file}: with the latent's layers tiled, {enc_l:.2e} and {dec_l:.2e} from whole"
        );
        // each tiling forced, its activations kept in the host's memory: exact (F32) as the whole pass; near-exact
        // (BF16) within that rounding (about as far as TF32's from F32); blended (in larger tiles, as it is used)
        // within its seams
        let vae = Vae::load_as(&e, &path, false, Residency::Park).unwrap();
        let whole = vae.encode_f32(&e, &px, w, h).unwrap();
        let (zw, aw) = (
            whole.to_f32().unwrap(),
            vae.decode_f32(&e, &whole).unwrap().to_f32().unwrap(),
        );
        for (t, tile, bound) in [
            (Tiling::Exact, 128, 5e-5),
            (Tiling::NearExact, 128, 3e-2),
            (Tiling::Blended, 256, 0.5),
        ] {
            vae.force_tiling(Some(t));
            let z = vae
                .encode_tiled_f32(&e, &px, w, h, tile, &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(vae.tiling(), Some(t));
            let b = vae
                .decode_tiled_f32(&e, &whole, tile / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            let (enc, dec) = (rel(&z, &zw), rel(&b, &aw));
            eprintln!("{file} {t:?}: encode {enc:.2e}, decode {dec:.2e} from whole");
            assert!(
                enc < bound && dec < bound,
                "{file} {t:?}: {enc:.2e} and {dec:.2e} from whole"
            );
        }
        // stages fused (as a host short of memory runs them: the first into the first for an encode, the last into
        // the last for a decode, their norms measured over the fused stage's tiles), exact as the whole pass
        for k in [1, 2, 4, 6] {
            vae.force_tiling(Some(Tiling::Exact));
            vae.force_fused(Some(k));
            let z = vae
                .encode_tiled_f32(&e, &px, w, h, 128, &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            let b = vae
                .decode_tiled_f32(&e, &whole, 128 / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            let (enc, dec) = (rel(&z, &zw), rel(&b, &aw));
            eprintln!("{file} with {k} stages fused: encode {enc:.2e}, decode {dec:.2e} from whole");
            assert!(
                enc < 5e-5 && dec < 5e-5,
                "{file}, {k} stages fused: {enc:.2e} and {dec:.2e} from whole"
            );
        }
        vae.force_fused(None);
        vae.force_tiling(None);
    }
    assert!(ran > 0, "none of the VAE files is in PIXELAGO_MODELS/vae");
}

/// The Wan 2.1 VAE (Krea 2's, PIXELAGO_MODELS/vae/qwen_image_vae) and Qwen-Image 2.1's (qwen_image_2.1_vae_bf16),
/// those present: tiled passes give what whole ones do, as `tiles_give_what_the_whole_pass_does` asks of the FLUX
/// VAEs.
#[test]
#[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
fn wan_tiles_give_what_the_whole_pass_does() {
    use pixelago_engine::models::wan::vae::Vae as WanVae;
    let Some(e) = engine() else { return };
    let (w, h) = (448, 320);
    let px: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (p, c) = (i / 3, i % 3);
            let (x, y) = ((p % w) as f32, (p / w) as f32);
            ((x * 0.05 + c as f32).sin() * (y * 0.031).cos() + ((x * y * 0.001).sin() * 0.3)).clamp(-1.0, 1.0)
        })
        .collect();
    let rel = |a: &[f32], b: &[f32]| {
        assert_eq!(a.len(), b.len());
        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| {
            (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))
        });
        (n / d).sqrt()
    };
    let mut ran = 0;
    for file in ["qwen_image_vae", "qwen_image_2.1_vae_bf16"] {
        let path = pixelago_engine::testing::models().join(format!("vae/{file}.safetensors"));
        if !path.exists() {
            eprintln!("{file}: skipped, no {}", path.display());
            continue;
        }
        ran += 1;
        let run = |tf32: bool, latent_layers_tiled: bool| {
            let vae = WanVae::load(&e, &path, tf32).unwrap();
            let whole = vae.encode_rgb(&e, &px, w, h).unwrap();
            vae.tile_latent_layers(latent_layers_tiled);
            let tile = if latent_layers_tiled { 64 } else { 128 };
            let tiled = vae.encode_tiled_rgb(&e, &px, w, h, tile, &mut |_, _| {}).unwrap();
            let a = vae.decode_all(&e, &whole).unwrap().to_f32().unwrap();
            let b = vae
                .decode_tiled_all(&e, &whole, tile / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            (whole.to_f32().unwrap(), tiled.to_f32().unwrap(), a, b)
        };
        let (zf, tf, af, bf) = run(false, false);
        let (zt, tt, at, bt) = run(true, false);
        let (enc_f32, dec_f32) = (rel(&tf, &zf), rel(&bf, &af));
        let (enc_tf32, dec_tf32) = (rel(&tt, &zt), rel(&bt, &at));
        let (enc_round, dec_round) = (rel(&zt, &zf), rel(&at, &af));
        eprintln!(
            "{file} encode: tiled from whole {enc_f32:.2e} in F32, {enc_tf32:.2e} in TF32 (TF32 from F32: {enc_round:.2e})"
        );
        eprintln!(
            "{file} decode: tiled from whole {dec_f32:.2e} in F32, {dec_tf32:.2e} in TF32 (TF32 from F32: {dec_round:.2e})"
        );
        assert!(
            enc_f32 < 5e-5 && dec_f32 < 5e-5,
            "{file}: in F32, tiles are {enc_f32:.2e} and {dec_f32:.2e} from whole"
        );
        assert!(
            enc_tf32 <= enc_round && dec_tf32 <= dec_round,
            "{file}: in TF32, tiles are further from whole than TF32 is from F32"
        );
        let (zl, tl, al, bl) = run(false, true);
        let (enc_l, dec_l) = (rel(&tl, &zl), rel(&bl, &al));
        eprintln!("{file} with the latent's layers tiled: encode {enc_l:.2e}, decode {dec_l:.2e} from whole");
        assert!(
            enc_l < 0.3 && dec_l < 0.2,
            "{file}: with the latent's layers tiled, {enc_l:.2e} and {dec_l:.2e} from whole"
        );
        // each tiling forced, its activations kept in the host's memory: exact (F32) as the whole pass; near-exact
        // (BF16) within that rounding (about as far as TF32's from F32); blended (in larger tiles, as it is used)
        // within its seams
        let vae = WanVae::load(&e, &path, false).unwrap();
        let whole = vae.encode_rgb(&e, &px, w, h).unwrap();
        let (zw, aw) = (
            whole.to_f32().unwrap(),
            vae.decode_all(&e, &whole).unwrap().to_f32().unwrap(),
        );
        for (t, tile, bound) in [
            (Tiling::Exact, 128, 5e-5),
            (Tiling::NearExact, 128, 3e-2),
            (Tiling::Blended, 256, 0.5),
        ] {
            vae.force_tiling(Some(t));
            let z = vae
                .encode_tiled_rgb(&e, &px, w, h, tile, &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(vae.tiling(), Some(t));
            let b = vae
                .decode_tiled_all(&e, &whole, tile / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            let (enc, dec) = (rel(&z, &zw), rel(&b, &aw));
            eprintln!("{file} {t:?}: encode {enc:.2e}, decode {dec:.2e} from whole");
            assert!(
                enc < bound && dec < bound,
                "{file} {t:?}: {enc:.2e} and {dec:.2e} from whole"
            );
        }
        // the decode's last stages fused into one (as a host short of memory runs them), exact as the whole pass
        for fused in 1..=3 {
            vae.force_tiling(Some(Tiling::Exact));
            vae.force_fused(Some(fused));
            let b = vae
                .decode_tiled_all(&e, &whole, 64 / vae.downscale(), &mut |_, _| {})
                .unwrap()
                .to_f32()
                .unwrap();
            let dec = rel(&b, &aw);
            eprintln!("{file} decode with its last {fused} stages fused: {dec:.2e} from whole");
            assert!(dec < 5e-5, "{file}, {fused} stages fused: {dec:.2e} from whole");
        }
        vae.force_fused(None);
        vae.force_tiling(None);
    }
    assert!(ran > 0, "neither Wan VAE file is in PIXELAGO_MODELS/vae");
}
