//! The FLUX.2 Klein DiT's forward pass on a small model of the same layout the test writes (random weights: 256 wide,
//! two heads of 128, two double and two single blocks), in bf16 and in fp8 (the blocks' linears e4m3 with their input
//! scales, the first block's image attention bf16, as the base model's file has it): one denoise call on an 8 x 8
//! latent with 64 text tokens (the query and key norms' scales about 3: attention sharp enough that RoPE's angles at
//! those positions show), without and with a reference latent (an edit), pinned to a recorded fingerprint; and
//! loaded, parked and streamed, and made resident, it gives the same bits.

mod common;
mod synth;
use common::*;
use synth::*;

use pixelago_engine::models::flux2::dit::Dit;
use pixelago_engine::{Residency, Tensor};

const D: usize = 256;
const MLP: usize = 256;
const CTX: usize = 384;
/// the activations' scale for an fp8 product (e4m3's 448 at 9)
const INPUT: f32 = 0.02;
/// the latent's side and the text's tokens (positions far enough from 0 that a change to RoPE's frequencies turns
/// them visibly)
const SIDE: usize = 8;
const TXT: usize = 64;
/// the query and key norms' scales (about this: attention sharp enough to follow the positions)
const QK: f32 = 3.0;
/// the double blocks' qkv products' gain (their projections' the inverse): queries and keys small (RMS about 0.3), so
/// the q/k norms' eps (0.0078) is a visible part of their variance
const QKV_G: f32 = 0.3;
/// img_in's and txt_in's gain: the streams small at the first blocks' LayerNorms (RMS about 0.03), so their eps
/// (1e-6) shows
const IN_G: f32 = 0.03;

fn small_klein(path: &std::path::Path, fp8: bool) {
    let mut r = Rng::new(if fp8 { 23 } else { 21 });
    let mut st = St::default();
    let f = if fp8 { Fmt::Fp8 } else { Fmt::Bf16 };
    for b in 0..2 {
        for s in ["img", "txt"] {
            let pre = format!("double_blocks.{b}.{s}");
            let fa = if b == 0 && s == "img" { Fmt::Bf16 } else { f };
            st.linear_scaled(&mut r, &format!("{pre}_attn.qkv"), 3 * D, D, fa, INPUT, QKV_G);
            st.linear_scaled(&mut r, &format!("{pre}_attn.proj"), D, D, fa, INPUT, 1.0 / QKV_G);
            st.linear(&mut r, &format!("{pre}_mlp.0"), 2 * MLP, D, f, INPUT);
            st.linear(&mut r, &format!("{pre}_mlp.2"), D, MLP, f, INPUT);
            st.vec(
                &mut r,
                format!("{pre}_attn.norm.query_norm.scale"),
                vec![128],
                QK,
                0.3,
                false,
            );
            st.vec(
                &mut r,
                format!("{pre}_attn.norm.key_norm.scale"),
                vec![128],
                QK,
                0.3,
                false,
            );
        }
    }
    for b in 0..2 {
        let pre = format!("single_blocks.{b}");
        st.linear(&mut r, &format!("{pre}.linear1"), 3 * D + 2 * MLP, D, f, INPUT);
        st.linear(&mut r, &format!("{pre}.linear2"), D, D + MLP, f, INPUT);
        st.vec(
            &mut r,
            format!("{pre}.norm.query_norm.scale"),
            vec![128],
            1.0,
            0.3,
            false,
        );
        st.vec(&mut r, format!("{pre}.norm.key_norm.scale"), vec![128], QK, 0.3, false);
    }
    for name in ["img_in", "txt_in"] {
        let k = if name == "img_in" { 128 } else { CTX };
        st.linear_scaled(&mut r, name, D, k, Fmt::Bf16, 0.0, IN_G);
    }
    for (name, n, k) in [
        ("time_in.in_layer", D, 256),
        ("time_in.out_layer", D, D),
        ("double_stream_modulation_img.lin", 6 * D, D),
        ("double_stream_modulation_txt.lin", 6 * D, D),
        ("single_stream_modulation.lin", 3 * D, D),
        ("final_layer.adaLN_modulation.1", 2 * D, D),
        ("final_layer.linear", 128, D),
    ] {
        st.linear(&mut r, name, n, k, Fmt::Bf16, 0.0);
    }
    st.write(path);
}

/// One pass without and with a reference latent: both velocities, end to end.
fn run(e: &pixelago_engine::Engine, dit: &Dit, x: &Tensor, ctx: &Tensor, refs: &[Tensor]) -> Vec<f32> {
    let mut v = dit.forward(e, x, 0.6, ctx).unwrap().to_f32().unwrap();
    let edit = dit.forward_traced(e, x, 0.6, ctx, refs, &mut |_, _| Ok(())).unwrap();
    v.extend(edit.to_f32().unwrap());
    v
}

fn check(fp8: bool, want: &[f64], want_edit: &[f64], tol: [f64; 2]) {
    let file = Tmp::new(if fp8 { "klein-fp8" } else { "klein-bf16" }, "safetensors");
    small_klein(&file.0, fp8);
    let Some(e) = engine() else { return };
    if fp8 && !sm_at_least(&e, 89, "an fp8 product") {
        return;
    }
    let mut r = Rng::new(7);
    let x = Tensor::from_f32(&e.dev, [128, SIDE, SIDE], &r.vec_f32(128 * SIDE * SIDE)).unwrap();
    let ctx = Tensor::from_f32(&e.dev, [TXT, CTX], &r.vec_f32(TXT * CTX)).unwrap();
    let refs = [Tensor::from_f32(&e.dev, [128, 2, 4], &r.vec_f32(128 * 8)).unwrap()];

    let dit = Dit::load_as(&e, &file.0, Residency::Load).unwrap();
    let got = run(&e, &dit, &x, &ctx, &refs);
    drop(dit);
    let (plain, edit) = got.split_at(128 * SIDE * SIDE);
    let what = if fp8 { "Klein fp8" } else { "Klein bf16" };
    pin_or_show(&format!("{what} velocity"), plain, want, tol[0]);
    pin_or_show(&format!("{what} velocity with a reference"), edit, want_edit, tol[1]);
    assert!(
        plain.iter().zip(edit).any(|(a, b)| a != b),
        "the reference changes the velocity"
    );

    let parked = Dit::load_as(&e, &file.0, Residency::Park).unwrap();
    assert!(parked.streams());
    assert!(
        bits(&run(&e, &parked, &x, &ctx, &refs)) == bits(&got),
        "streamed, the velocities differ"
    );
    parked.make_resident(&e).unwrap();
    assert!(!parked.streams());
    assert!(
        bits(&run(&e, &parked, &x, &ctx, &refs)) == bits(&got),
        "resident, the velocities differ"
    );
}

#[test]
fn klein_bf16_forward_pinned_streamed_and_resident_alike() {
    check(
        false,
        &[
            8192.0,
            0.04065031625714255,
            0.7898749030650833,
            0.9896219828583717,
            -0.4957546591758728,
            -0.2595985233783722,
            0.2519187927246094,
            2.4129364490509033,
            -1.0812307596206665,
            -0.915558397769928,
            -0.4909602403640747,
            0.719779372215271,
        ],
        &[
            8192.0,
            0.03935199933312106,
            0.7895063887435754,
            0.9915478785281657,
            -0.8039757609367371,
            0.7215574979782104,
            1.2569618225097656,
            1.4377747774124146,
            -0.7213405966758728,
            -1.9895156621932983,
            -0.23868665099143982,
            -0.1244761049747467,
        ],
        // (set from measured rounding noise: the inputs times 1 +- 1e-6 or 1e-7, 8 random patterns each, moved the
        // pins by up to 0.014 and 0.0094 of their RMS (bf16 roundings flipping); twice that, rounded up)
        [3e-2, 2e-2],
    );
}

#[test]
fn klein_fp8_forward_pinned_streamed_and_resident_alike() {
    check(
        true,
        &[
            8192.0,
            0.006601932694138668,
            0.8028765708031642,
            1.0078739963943832,
            0.32962045073509216,
            -1.3292323350906372,
            1.1838501691818237,
            0.5774285793304443,
            0.13806673884391785,
            -0.8476097583770752,
            1.336856722831726,
            -0.02416938543319702,
        ],
        &[
            8192.0,
            -5.891098317079013e-05,
            0.8069282791357182,
            1.0147795116570049,
            0.5286718010902405,
            -0.1716187298297882,
            1.2622933387756348,
            0.6102290749549866,
            -0.04902729392051697,
            -0.7512089014053345,
            0.778070330619812,
            -1.530041217803955,
        ],
        // (set from measured rounding noise: the inputs times 1 +- 1e-6 or 1e-7, 8 random patterns each, moved the
        // pins by up to 0.15 and 0.20 of their RMS (fp8 roundings flipping); twice that, rounded up)
        [4e-1, 4e-1],
    );
}

/// A file in which one tensor is not the size the model reads it at is refused as it is loaded: the kernels read each
/// product, scale, norm and bias by the model's sizes, so such a tensor would be read past its end.
#[test]
fn a_tensor_that_is_not_the_models_size_is_refused() {
    let Some(e) = engine() else { return };
    for (fp8, name, shape) in [
        (false, "double_blocks.0.img_attn.qkv.weight", vec![3 * D - 128, D]),
        (true, "double_blocks.1.txt_mlp.0.weight", vec![2 * MLP - 64, D]),
        (false, "double_blocks.1.img_mlp.2.weight", vec![D + 64, MLP]),
        (false, "single_blocks.0.linear1.weight", vec![3 * D + 2 * MLP - 64, D]),
        (true, "single_blocks.1.linear2.weight", vec![D - 64, D + MLP]),
        (false, "single_blocks.1.norm.query_norm.scale", vec![64]),
        (false, "double_blocks.0.txt_attn.norm.key_norm.scale", vec![127]),
        (false, "double_stream_modulation_img.lin.weight", vec![5 * D, D]),
        (false, "single_stream_modulation.lin.weight", vec![2 * D, D]),
        (false, "txt_in.weight", vec![D + 64, CTX]),
        (false, "final_layer.linear.weight", vec![64, D]),
    ] {
        let file = Tmp::new(&format!("klein-wrong-{fp8}"), "safetensors");
        small_klein(&file.0, fp8);
        let said = refusal(&file.0, name, &shape, |p| Dit::load_as(&e, p, Residency::Load));
        assert!(said.is_some(), "{name} as {shape:?} was loaded");
    }
}
