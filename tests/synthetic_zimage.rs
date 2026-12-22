//! Z-Image's DiT forward pass on a small model of the same layout the test writes (random weights: 256 wide, two
//! heads of 128, one context refiner, one noise refiner and two layers), in each weight format its files come in: bf16;
//! fp8 (the blocks' linears e4m3, multiplied in fp8); int8 convrot (every block's linears, so the fused int8 blocks
//! run; the other weights F32, as Comfy-Org's int8 files have them); NVFP4 (the layers' linears, multiplied in fp4,
//! the refiners bf16, as z_image_turbo_nvfp4 has them). One denoise call on an 8 x 6 latent with 5 caption tokens
//! (both padded to 32), pinned to a recorded fingerprint; and loaded, parked and streamed, and made resident, it gives
//! the same bits.

mod common;
mod synth;
use common::*;
use synth::*;

use pixelago_engine::models::zimage::dit::Dit;
use pixelago_engine::{Residency, Tensor};

const D: usize = 256;
const FFN: usize = 512;
const CAP: usize = 160;
/// the mid width of the timestep's MLP
const TMID: usize = 128;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Bf16,
    Fp8,
    Int8,
    Nvfp4,
}

fn small_zimage(path: &std::path::Path, kind: Kind) {
    let mut r = Rng::new(31 + kind as u64);
    let mut st = St::default();
    // (the blocks' formats: the refiners', the layers'; the other weights')
    let (fr, fl, rest) = match kind {
        Kind::Bf16 => (Fmt::Bf16, Fmt::Bf16, Fmt::Bf16),
        Kind::Fp8 => (Fmt::Fp8, Fmt::Fp8, Fmt::Bf16),
        Kind::Int8 => (Fmt::Int8, Fmt::Int8, Fmt::F32),
        Kind::Nvfp4 => (Fmt::Bf16, Fmt::Nvfp4, Fmt::Bf16),
    };
    let norm = |st: &mut St, r: &mut Rng, name: String| st.vec(r, name, vec![D], 1.0, 0.3, rest == Fmt::F32);
    for (pre, count, f, modulated) in [
        ("context_refiner", 1, fr, false),
        ("noise_refiner", 1, fr, true),
        ("layers", 2, fl, true),
    ] {
        for i in 0..count {
            let p = format!("{pre}.{i}");
            // (inputs: normed rows, about 1; the attention's and the FFN's products a little larger)
            st.linear(&mut r, &format!("{p}.attention.qkv"), 3 * D, D, f, 0.01);
            st.linear(&mut r, &format!("{p}.attention.out"), D, D, f, 0.01);
            st.linear(&mut r, &format!("{p}.feed_forward.w1"), FFN, D, f, 0.01);
            st.linear(&mut r, &format!("{p}.feed_forward.w2"), D, FFN, f, 0.01);
            st.linear(&mut r, &format!("{p}.feed_forward.w3"), FFN, D, f, 0.01);
            for n in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] {
                norm(&mut st, &mut r, format!("{p}.{n}.weight"));
            }
            for n in ["q_norm", "k_norm"] {
                st.vec(
                    &mut r,
                    format!("{p}.attention.{n}.weight"),
                    vec![128],
                    1.0,
                    0.3,
                    rest == Fmt::F32,
                );
            }
            if modulated {
                st.linear(&mut r, &format!("{p}.adaLN_modulation.0"), 4 * D, 256, f, 0.01);
                st.vec(
                    &mut r,
                    format!("{p}.adaLN_modulation.0.bias"),
                    vec![4 * D],
                    0.0,
                    0.3,
                    rest == Fmt::F32,
                );
            }
        }
    }
    for (name, n, k) in [
        ("x_embedder", D, 64),
        ("cap_embedder.1", D, CAP),
        ("t_embedder.mlp.0", TMID, 256),
        ("t_embedder.mlp.2", 256, TMID),
        ("final_layer.adaLN_modulation.1", D, 256),
        ("final_layer.linear", 64, D),
    ] {
        st.linear(&mut r, name, n, k, rest, 0.0);
        st.vec(&mut r, format!("{name}.bias"), vec![n], 0.0, 0.2, rest == Fmt::F32);
    }
    st.vec(&mut r, "cap_embedder.0.weight", vec![CAP], 1.0, 0.3, rest == Fmt::F32);
    st.vec(&mut r, "cap_pad_token", vec![1, D], 0.0, 1.0, rest == Fmt::F32);
    st.vec(&mut r, "x_pad_token", vec![1, D], 0.0, 1.0, rest == Fmt::F32);
    st.write(path);
}

fn check(kind: Kind, want: &[f64], tol: f64) {
    let file = Tmp::new(&format!("zimage-{kind:?}"), "safetensors");
    small_zimage(&file.0, kind);
    let Some(e) = engine() else { return };
    match kind {
        Kind::Fp8 if !sm_at_least(&e, 89, "an fp8 product") => return,
        // (without fp4 products NVFP4 expands to bf16: another arithmetic, another fingerprint)
        Kind::Nvfp4 if !sm_at_least(&e, 100, "an fp4 product") => return,
        _ => {}
    }
    let mut r = Rng::new(17);
    let x = Tensor::from_f32(&e.dev, [16, 8, 6], &r.vec_f32(16 * 48)).unwrap();
    let ctx = Tensor::from_f32(&e.dev, [5, CAP], &r.vec_f32(5 * CAP)).unwrap();
    let run = |dit: &Dit| dit.forward(&e, &x, 0.7, &ctx).unwrap().to_f32().unwrap();

    let dit = Dit::load_as(&e, &file.0, Residency::Load).unwrap();
    let got = run(&dit);
    drop(dit);
    pin_or_show(&format!("Z-Image {kind:?} output"), &got, want, tol);

    let parked = Dit::load_as(&e, &file.0, Residency::Park).unwrap();
    assert!(parked.streams());
    assert!(bits(&run(&parked)) == bits(&got), "streamed, the outputs differ");
    parked.make_resident(&e).unwrap();
    assert!(!parked.streams());
    assert!(bits(&run(&parked)) == bits(&got), "resident, the outputs differ");
}

#[test]
fn zimage_bf16_forward_pinned_streamed_and_resident_alike() {
    check(
        Kind::Bf16,
        &[
            768.0,
            0.016709684598026797,
            0.7625080005867252,
            0.9672906905016146,
            1.3711271286010742,
            0.616786539554596,
            1.1151913404464722,
            -1.417682409286499,
            0.84688800573349,
            -1.9002559185028076,
            -0.07450872659683228,
            -1.1491405963897705,
        ],
        2e-3,
    );
}

#[test]
fn zimage_fp8_forward_pinned_streamed_and_resident_alike() {
    check(
        Kind::Fp8,
        &[
            768.0,
            -0.03885038088386258,
            0.7814252250051746,
            0.9780955636630796,
            -1.2028658390045166,
            -1.97893226146698,
            0.2500913739204407,
            -0.7112536430358887,
            0.9931110143661499,
            1.4734702110290527,
            -1.3996782302856445,
            1.2063905000686646,
        ],
        5e-3,
    );
}

#[test]
fn zimage_int8_forward_pinned_streamed_and_resident_alike() {
    check(
        Kind::Int8,
        &[
            768.0,
            0.13614343480609628,
            0.7818796045139607,
            0.9774314214412798,
            0.7902530431747437,
            -1.7086893320083618,
            2.4502360820770264,
            -1.3277268409729004,
            1.3345674276351929,
            0.7790498733520508,
            0.40126246213912964,
            -0.03062625229358673,
        ],
        5e-3,
    );
}

#[test]
fn zimage_nvfp4_forward_pinned_streamed_and_resident_alike() {
    check(
        Kind::Nvfp4,
        &[
            768.0,
            -0.061138599179685116,
            0.7452231656449536,
            0.9305460333665172,
            -2.356872081756592,
            -0.7368453741073608,
            -0.30556637048721313,
            0.05328989028930664,
            -0.015111595392227173,
            -0.014753356575965881,
            -0.3775221109390259,
            -0.614010214805603,
        ],
        5e-3,
    );
}

/// A file in which one tensor is not the size the model reads it at is refused as it is loaded, naming the tensor:
/// the kernels read each product, scale, norm, bias and pad by the model's sizes, so such a tensor would be read past
/// its end (or written past another's).
#[test]
fn a_tensor_that_is_not_the_models_size_is_refused() {
    let Some(e) = engine() else { return };
    for (kind, name, shape) in [
        // a block's linears: too few outputs, and too many
        (Kind::Bf16, "layers.1.attention.qkv.weight", vec![3 * D - 128, D]),
        (Kind::Bf16, "layers.0.attention.out.weight", vec![D + 128, D]),
        (Kind::Fp8, "noise_refiner.0.feed_forward.w3.weight", vec![FFN - 256, D]),
        (Kind::Int8, "layers.1.feed_forward.w2.weight", vec![D - 256, FFN]),
        (Kind::Bf16, "layers.0.adaLN_modulation.0.weight", vec![3 * D, 256]),
        (Kind::Bf16, "layers.0.adaLN_modulation.0.bias", vec![3 * D]),
        // an int8 linear's row scales, and an NVFP4 one's block scales
        (Kind::Int8, "layers.0.attention.qkv.weight_scale", vec![3 * D - 1]),
        (Kind::Nvfp4, "layers.0.feed_forward.w1.weight_scale", vec![128, 16]),
        // norms, the pads, the embedders and the final layer
        (Kind::Bf16, "context_refiner.0.attention.q_norm.weight", vec![64]),
        (Kind::Bf16, "layers.0.ffn_norm2.weight", vec![D - 1]),
        (Kind::Bf16, "x_pad_token", vec![1, D - 1]),
        (Kind::Bf16, "cap_embedder.1.weight", vec![D + 64, CAP]),
        (Kind::Bf16, "x_embedder.bias", vec![D - 1]),
        (Kind::Bf16, "final_layer.linear.weight", vec![32, D]),
        (Kind::Bf16, "final_layer.adaLN_modulation.1.weight", vec![D - 64, 256]),
    ] {
        let file = Tmp::new(&format!("zimage-wrong-{kind:?}"), "safetensors");
        small_zimage(&file.0, kind);
        let said = refusal(&file.0, name, &shape, |p| Dit::load_as(&e, p, Residency::Load));
        let said = said.unwrap_or_else(|| panic!("{kind:?}: {name} as {shape:?} was loaded"));
        let tensor = name.trim_end_matches(".weight").trim_end_matches(".bias");
        assert!(said.contains(tensor), "{kind:?}: {name} as {shape:?}: {said}");
    }
}
