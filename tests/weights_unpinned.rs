//! The weight store when the system will pin no memory but has room (as Windows pins far less than it has free):
//! parked weights and parked tensors go to ordinary memory, and come back with their bytes unchanged. And when a
//! parked weight has a host copy at all: none when parked, one made by its first streamed fetch, none again once a
//! resident model fetches it (`fetch_resident`). Its own test binary: it sets PIXELAGO_NO_PIN for the whole process.

mod common;
use common::*;

use half::bf16;
use pixelago_engine::Convert;
use pixelago_engine::safetensors::Checkpoint;

#[test]
fn a_weight_the_system_will_not_pin_stays_in_ordinary_memory() {
    unsafe { std::env::set_var("PIXELAGO_NO_PIN", "1") };
    let path = std::env::temp_dir().join(format!("pixelago-weights-unpinned-{}.safetensors", std::process::id()));
    let mut r = Rng::new(11);
    let bf: Vec<u8> = (0..3000 * 4096)
        .flat_map(|_| bf16::from_f32(r.f32() * 3.0).to_le_bytes())
        .collect();
    let mut h = serde_json::to_vec(&serde_json::json!({
        "b": {"dtype": "BF16", "shape": [3000, 4096], "data_offsets": [0, bf.len()]}
    }))
    .unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bf);
    std::fs::write(&path, out).unwrap();
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&path).unwrap();
    let w = &e.weights;
    let b = w.park(&ck, "b", Convert::None).unwrap();
    let b2 = w.park(&ck, "b", Convert::Bf16ToF32).unwrap();
    w.ready().unwrap();
    // parked lazily: no host copy, nothing on the GPU yet
    assert_eq!(w.held(), (0, 0));
    let want2: Vec<u8> = bf
        .chunks_exact(2)
        .flat_map(|p| ((u16::from_le_bytes([p[0], p[1]]) as u32) << 16).to_le_bytes())
        .collect();
    w.set_budget(50 << 20);
    for round in 0..3 {
        w.fetch(&b2).unwrap();
        w.fetch(&b).unwrap();
        let got2 = w.to_tensor(&b2).unwrap();
        w.drop_gpu(&b2).unwrap();
        let got = w.to_tensor(&b).unwrap();
        w.drop_gpu(&b).unwrap();
        assert_eq!(got.to_bytes().unwrap(), bf, "round {round}");
        assert_eq!(got2.to_bytes().unwrap(), want2, "round {round}");
        // streamed: the first fetch made each a host copy (ordinary, not pinned) from its file, the next copy from it
        assert_eq!(w.held(), ((bf.len() * 3) as u64, 0), "round {round}");
    }
    // a resident model's fetch: no host copy kept (it lets b's go), the bytes unchanged; streamed again, b gets one
    w.fetch_resident(&b).unwrap();
    assert_eq!(w.held(), ((bf.len() * 2) as u64, bf.len() as u64));
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), bf);
    w.drop_gpu(&b).unwrap();
    w.fetch(&b).unwrap();
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), bf);
    w.drop_gpu(&b).unwrap();
    assert_eq!(w.held(), ((bf.len() * 3) as u64, 0));
    // a parked tensor (a LoRA-merged copy) the same way
    let t = w.copy_to_tensor(&b).unwrap();
    let o = w.park_tensor(&t).unwrap();
    w.fetch(&o.w).unwrap();
    assert_eq!(w.to_tensor(&o.w).unwrap().to_bytes().unwrap(), bf);
    w.drop_gpu(&o.w).unwrap();
    drop(o);
    w.free(b).unwrap();
    w.free(b2).unwrap();
    assert_eq!(w.held(), (0, 0));
    std::fs::remove_file(&path).unwrap();
}
