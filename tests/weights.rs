//! The weight store against a safetensors file the test writes: bytes as stored, exact widening, parking and fetching
//! under a budget, and refusals.

mod common;
use common::*;

use half::{bf16, f16};
use pixelago_engine::ops::{self, Precision};
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::{Convert, DType, Error, Tensor};

/// writes a .safetensors file: (name, dtype, shape, bytes) in order
fn write_st(path: &std::path::Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dt, shape, bytes) in tensors {
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + bytes.len()]}),
        );
        off += bytes.len();
    }
    header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for t in tensors {
        out.extend_from_slice(&t.3);
    }
    std::fs::write(path, out).unwrap();
}

struct Fixture {
    path: std::path::PathBuf,
    i8s: Vec<u8>,
    bf: Vec<u8>,
    hf: Vec<u8>,
    f32s: Vec<u8>,
}

fn fixture(tag: &str) -> Fixture {
    let mut r = Rng::new(7);
    // the bf16 tensor is 24 MB, so it crosses the store's 16 MB chunks and its 4 MB fetch pieces
    let i8s: Vec<u8> = (0..64 * 512).map(|_| r.i8() as u8).collect();
    let bf: Vec<u8> = (0..3000 * 4096)
        .flat_map(|_| bf16::from_f32(r.f32() * 3.0).to_le_bytes())
        .collect();
    let hf: Vec<u8> = (0..100 * 300)
        .flat_map(|_| f16::from_f32(r.f32() * 3.0).to_le_bytes())
        .collect();
    let f32s: Vec<u8> = (0..10 * 10).flat_map(|_| r.f32().to_le_bytes()).collect();
    let path = std::env::temp_dir().join(format!("pixelago-weights-{tag}-{}.safetensors", std::process::id()));
    write_st(
        &path,
        &[
            ("a.int8", "I8", vec![64, 512], i8s.clone()),
            ("b.bf16", "BF16", vec![3000, 4096], bf.clone()),
            ("c.f16", "F16", vec![100, 300], hf.clone()),
            ("d.f32", "F32", vec![10, 10], f32s.clone()),
        ],
    );
    Fixture {
        path,
        i8s,
        bf,
        hf,
        f32s,
    }
}

#[test]
fn load_keeps_bytes_and_widens_exactly() {
    let fx = fixture("load");
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&fx.path).unwrap();
    let w = &e.weights;
    let a = w.load(&ck, "a.int8", Convert::None).unwrap();
    let b = w.load(&ck, "b.bf16", Convert::None).unwrap();
    let bw = w.load(&ck, "b.bf16", Convert::Bf16ToF32).unwrap();
    let c = w.load(&ck, "c.f16", Convert::None).unwrap();
    let cw = w.load(&ck, "c.f16", Convert::F16ToF32).unwrap();
    let d = w.load(&ck, "d.f32", Convert::None).unwrap();
    assert_eq!(
        (a.dt, b.dt, bw.dt, c.dt, cw.dt, d.dt),
        (DType::I8, DType::BF16, DType::F32, DType::F16, DType::F32, DType::F32)
    );
    assert_eq!(w.to_tensor(&a).unwrap().to_bytes().unwrap(), fx.i8s);
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), fx.bf);
    assert_eq!(w.to_tensor(&c).unwrap().to_bytes().unwrap(), fx.hf);
    assert_eq!(w.to_tensor(&d).unwrap().to_bytes().unwrap(), fx.f32s);
    let want_bw: Vec<f32> = fx
        .bf
        .chunks_exact(2)
        .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
        .collect();
    assert_eq!(w.to_tensor(&bw).unwrap().to_f32().unwrap(), want_bw);
    let want_cw: Vec<f32> = fx
        .hf
        .chunks_exact(2)
        .map(|p| f16::from_le_bytes([p[0], p[1]]).to_f32())
        .collect();
    assert_eq!(w.to_tensor(&cw).unwrap().to_f32().unwrap(), want_cw);
    w.ready().unwrap();
    for x in [a, b, bw, c, cw, d] {
        w.free(x).unwrap();
    }
    std::fs::remove_file(&fx.path).unwrap();
}

#[test]
fn matmul_waits_for_its_weight() {
    // queued and used at once: the matmul must wait for the copy, never read a half-copied weight
    let fx = fixture("matmul");
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&fx.path).unwrap();
    let wt = e.weights.load(&ck, "b.bf16", Convert::None).unwrap();
    let mut r = Rng::new(8);
    let x: Vec<bf16> = (0..8 * 4096).map(|_| bf16::from_f32(r.f32())).collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xt = Tensor::from_bytes(&e.dev, DType::BF16, [8, 4096], &xb).unwrap();
    let got = ops::matmul(&e, &xt, &wt, Precision::F32).unwrap().to_f32().unwrap();
    let wv: Vec<f64> = fx
        .bf
        .chunks_exact(2)
        .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f64())
        .collect();
    let mut want = vec![0.0; 8 * 3000];
    for i in 0..8 {
        for j in 0..3000 {
            want[i * 3000 + j] = (0..4096).map(|t| x[i * 4096 + t].to_f64() * wv[j * 4096 + t]).sum();
        }
    }
    assert!(rel_l2(&got, &want) < 1e-6);
    std::fs::remove_file(&fx.path).unwrap();
}

#[test]
fn park_fetch_drop_under_a_budget() {
    let fx = fixture("park");
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&fx.path).unwrap();
    let w = &e.weights;
    let b = w.park(&ck, "b.bf16", Convert::None).unwrap();
    let b2 = w.park(&ck, "b.bf16", Convert::Bf16ToF32).unwrap();
    // room for b2 (48 MB) or b (24 MB), not both: b's fetch waits until b2 is dropped
    w.set_budget(50 << 20);
    for round in 0..3 {
        w.fetch(&b2).unwrap();
        w.fetch(&b).unwrap();
        let got2 = w.to_tensor(&b2).unwrap();
        w.drop_gpu(&b2).unwrap();
        let got = w.to_tensor(&b).unwrap();
        w.drop_gpu(&b).unwrap();
        assert_eq!(got.to_bytes().unwrap(), fx.bf, "round {round}");
        let want2: Vec<u8> = fx
            .bf
            .chunks_exact(2)
            .flat_map(|p| ((u16::from_le_bytes([p[0], p[1]]) as u32) << 16).to_le_bytes())
            .collect();
        assert_eq!(got2.to_bytes().unwrap(), want2, "round {round}");
    }
    // a parked weight that is not fetched is refused, and so is a second fetch or a drop with nothing fetched
    assert!(matches!(w.to_tensor(&b), Err(Error::Checkpoint(_))));
    assert!(w.drop_gpu(&b).is_err());
    w.fetch(&b).unwrap();
    assert!(w.fetch(&b).is_err());
    w.drop_gpu(&b).unwrap();
    w.free(b).unwrap();
    w.free(b2).unwrap();
    std::fs::remove_file(&fx.path).unwrap();
}

/// A tensor computed on the GPU, parked: fetched and dropped like a file's parked weights, its bytes unchanged, and its
/// handle frees it (a weight freed is gone: using it again is refused).
#[test]
fn a_parked_tensor_fetches_like_a_parked_weight() {
    let Some(e) = engine() else { return };
    let w = &e.weights;
    let bytes: Vec<u8> = (0..3 * 1024 * 1024u32).map(|i| (i * 7 + 3) as u8).collect();
    let t = Tensor::from_bytes(&e.dev, DType::I8, [3 * 1024, 1024], &bytes).unwrap();
    let p = w.park_tensor(&t).unwrap();
    drop(t);
    w.set_budget(4 << 20);
    for round in 0..3 {
        w.ensure_fetched(&p.w).unwrap();
        assert_eq!(w.to_tensor(&p.w).unwrap().to_bytes().unwrap(), bytes, "round {round}");
        w.drop_gpu(&p.w).unwrap();
    }
    // a weight lives while any handle to it does, and its memory goes back with the last one
    let (host, _) = w.held();
    let handle = p.w.clone();
    drop(p);
    w.ensure_fetched(&handle).unwrap();
    assert_eq!(w.to_tensor(&handle).unwrap().to_bytes().unwrap(), bytes);
    w.drop_gpu(&handle).unwrap();
    assert_eq!(w.held().0, host);
    drop(handle);
    assert_eq!(w.held(), (host - bytes.len() as u64, 0));
}

/// Two resident models sharing a weight (a LoRA'd model and its base) each hold it: it stays on the GPU through one
/// model's eviction and through a streamed pass's drop, and leaves when the last hold goes.
#[test]
fn a_shared_weight_stays_while_any_model_holds_it() {
    let Some(e) = engine() else { return };
    let w = &e.weights;
    let bytes: Vec<u8> = (0..1024 * 1024u32).map(|i| (i * 5 + 1) as u8).collect();
    let p = w
        .park_tensor(&Tensor::from_bytes(&e.dev, DType::I8, [1024, 1024], &bytes).unwrap())
        .unwrap();
    let on_gpu = |w: &pixelago_engine::weights::WeightStore| w.to_tensor(&p.w).is_ok();
    w.hold(&p.w).unwrap();
    w.hold(&p.w).unwrap();
    assert!(on_gpu(w));
    w.drop_gpu(&p.w).unwrap();
    assert!(on_gpu(w), "a streamed pass's drop leaves a held weight");
    w.unhold(&p.w).unwrap();
    assert!(on_gpu(w), "one model let go, the other still holds it");
    assert_eq!(w.to_tensor(&p.w).unwrap().to_bytes().unwrap(), bytes);
    w.unhold(&p.w).unwrap();
    assert!(!on_gpu(w), "the last hold gone, it leaves the GPU");
    w.hold(&p.w).unwrap();
    assert!(on_gpu(w), "and comes back when held again");
    w.unhold(&p.w).unwrap();
}

/// Models keep their residency through `Residence`: a model and a copy of it (a clone: a LoRA'd or Attention copy)
/// each make the shared weights resident on their own; evicting one leaves them while the other holds them; a streamed
/// pass of a copy leaves a resident model's weights, even when the pass ends part-way; and a model dropped while
/// resident lets go of its holds.
#[test]
fn models_sharing_weights_keep_their_own_residency() {
    use pixelago_engine::{Residence, Residency};
    let Some(e) = engine() else { return };
    let w = &e.weights;
    let bytes: Vec<u8> = (0..1024 * 1024u32).map(|i| (i * 7 + 3) as u8).collect();
    let p = w
        .park_tensor(&Tensor::from_bytes(&e.dev, DType::I8, [1024, 1024], &bytes).unwrap())
        .unwrap();
    let on_gpu = || w.to_tensor(&p.w).is_ok();
    let base = Residence::new(Residency::Park);
    let copy = base.clone();
    assert!(base.streams() && copy.streams() && !on_gpu());
    // streamed: the pass fetches, the use drops
    let pass = copy.stream(w, vec![p.w.clone()]).unwrap();
    assert!(pass.is_some() && on_gpu());
    w.drop_gpu(&p.w).unwrap();
    drop(pass);
    assert!(!on_gpu());
    // the base resident: the copy (a clone) is not
    assert!(base.make_resident(w, [p.w.clone()]).unwrap());
    assert!(!base.make_resident(w, [p.w.clone()]).unwrap(), "already resident");
    assert!(!base.streams() && copy.streams() && on_gpu());
    assert!(
        base.stream(w, vec![p.w.clone()]).unwrap().is_none(),
        "a resident model does not stream"
    );
    // the copy's streamed pass leaves the base's weight, whether it drops it or ends part-way
    let pass = copy.stream(w, vec![p.w.clone()]).unwrap();
    w.drop_gpu(&p.w).unwrap();
    drop(pass);
    assert!(
        on_gpu(),
        "a streamed pass's drop leaves a weight a resident model holds"
    );
    drop(copy.stream(w, vec![p.w.clone()]).unwrap());
    assert!(on_gpu(), "and so does a pass that ends part-way");
    // both resident; the base evicted: the copy still holds it
    assert!(copy.make_resident(w, [p.w.clone()]).unwrap());
    assert!(base.evict(w).unwrap() && !base.evict(w).unwrap());
    assert!(on_gpu() && base.streams());
    assert_eq!(w.to_tensor(&p.w).unwrap().to_bytes().unwrap(), bytes);
    // the copy dropped while resident: its hold goes with it
    drop(copy);
    assert!(!on_gpu(), "a model dropped while resident lets go of its weights");
    // a loaded model is never streamed nor made resident
    let loaded = Residence::new(Residency::Load);
    assert!(!loaded.streams() && !loaded.parked());
    assert!(!loaded.make_resident(w, [p.w.clone()]).unwrap() && !on_gpu());
}

/// A model that streams may have its first weights stay on the GPU for a step (`stay_next_hold`): it still streams the
/// others, and what stayed keeps its copy in host memory for the next step, which a hold for good lets go.
#[test]
fn first_weights_stay_for_a_step_and_keep_their_copies() {
    use pixelago_engine::{Residence, Residency};
    let fx = fixture("stay");
    let Some(e) = engine() else { return };
    let (w, ck) = (&e.weights, Checkpoint::open(&fx.path).unwrap());
    let a = w.park(&ck, "a.int8", Convert::None).unwrap();
    let b = w.park(&ck, "b.bf16", Convert::None).unwrap();
    let (a_len, b_len) = (fx.i8s.len() as u64, fx.bf.len() as u64);
    let model = Residence::new(Residency::Park);
    // room for the first alone
    w.stay_next_hold(a_len + b_len - 1);
    assert!(model.make_resident(w, [a.clone(), b.clone()]).unwrap());
    assert!(model.streams() && w.is_held(&a) && !w.is_held(&b));
    let pass = model.stream(w, vec![a.clone(), b.clone()]).unwrap();
    assert_eq!(w.to_tensor(&a).unwrap().to_bytes().unwrap(), fx.i8s);
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), fx.bf);
    w.drop_gpu(&a).unwrap();
    w.drop_gpu(&b).unwrap();
    drop(pass);
    assert_eq!(
        w.held(),
        (a_len + b_len, a_len),
        "the first stayed, and both have their copies"
    );
    assert!(model.evict(w).unwrap());
    assert_eq!(w.held(), (a_len + b_len, 0), "and its copy outlives the step");
    // where host memory has a copy of one alone (the first, here), the other stays: it would be read from the file at
    // every pass
    let c = w.park(&ck, "b.bf16", Convert::None).unwrap();
    let other = Residence::new(Residency::Park);
    w.stay_next_hold(b_len.max(a_len));
    assert!(other.make_resident(w, [a.clone(), c.clone()]).unwrap());
    assert!(other.streams() && !w.is_held(&a) && w.is_held(&c));
    assert!(other.evict(w).unwrap());
    drop(c);
    // held until evicted, as a part of the plan's is: no second copy
    w.limit_next_hold(Some(a_len));
    assert!(model.make_resident(w, [a.clone(), b.clone()]).unwrap());
    assert_eq!(w.held(), (b_len, a_len));
    assert_eq!(w.to_tensor(&a).unwrap().to_bytes().unwrap(), fx.i8s);
    // (the limit was for that hold alone)
    assert!(model.evict(w).unwrap() && model.make_resident(w, [a, b]).unwrap() && !model.streams());
    let _ = std::fs::remove_file(&fx.path);
}

/// A pass that ends part-way leaves fetches queued that wait for room only its own drops would make. Abandoning them
/// in order cancels those not started and drops the rest, so the same weights can be fetched again at once.
#[test]
fn an_abandoned_pass_leaves_nothing_behind() {
    let Some(e) = engine() else { return };
    let w = &e.weights;
    let mk = |k: u32| {
        let bytes: Vec<u8> = (0..(4 << 20) as u32).map(|i| (i * 13 + k) as u8).collect();
        let t = Tensor::from_bytes(&e.dev, DType::I8, [4 << 10, 1 << 10], &bytes).unwrap();
        (w.park_tensor(&t).unwrap(), bytes)
    };
    let ws: Vec<_> = (0..6).map(mk).collect();
    // room for two at a time: the third and later wait for drops that never come
    w.set_budget(9 << 20);
    for (p, _) in &ws {
        w.fetch(&p.w).unwrap();
    }
    let first = w.to_tensor(&ws[0].0.w).unwrap();
    assert_eq!(first.to_bytes().unwrap(), ws[0].1);
    {
        let _pass = w.pass(ws.iter().map(|(p, _)| p.w.clone()).collect());
    }
    // all of them again, used and dropped in order: nothing is left fetched or stuck in the queue
    for (p, _) in &ws {
        w.fetch(&p.w).unwrap();
    }
    for (p, bytes) in &ws {
        assert_eq!(&w.to_tensor(&p.w).unwrap().to_bytes().unwrap(), bytes);
        w.drop_gpu(&p.w).unwrap();
    }
}

#[test]
fn refusals() {
    let fx = fixture("refuse");
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&fx.path).unwrap();
    assert!(matches!(
        e.weights.load(&ck, "missing", Convert::None),
        Err(Error::Checkpoint(_))
    ));
    assert!(matches!(
        e.weights.load(&ck, "a.int8", Convert::Bf16ToF32),
        Err(Error::Checkpoint(_))
    ));
    assert!(matches!(
        e.weights.load(&ck, "d.f32", Convert::F16ToF32),
        Err(Error::Checkpoint(_))
    ));
    // a file that is not there fails the job, and the weight reports it when used
    let gone = e
        .weights
        .load_range(
            std::path::Path::new("/nonexistent/x"),
            0,
            400,
            DType::F32,
            [10, 10].into(),
            Convert::None,
        )
        .unwrap();
    assert!(matches!(e.weights.to_tensor(&gone), Err(Error::Checkpoint(_))));
    std::fs::remove_file(&fx.path).unwrap();
}

#[test]
fn png_round_trip() {
    // the writer's PNG read back (filter types are the writer's; the reader handles all five)
    let (w, h) = (37u32, 23u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let p = std::env::temp_dir().join(format!("pixelago_png_{}.png", std::process::id()));
    pixelago_engine::png::write_rgb(&p, &rgb, w, h).unwrap();
    let (back, w2, h2) = pixelago_engine::png::read_rgb(&std::fs::read(&p).unwrap()).unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!((w2, h2), (w, h));
    assert_eq!(back, rgb);
}
