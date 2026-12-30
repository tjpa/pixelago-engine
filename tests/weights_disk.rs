//! The weight store when the system cannot spare pinned memory: a parked weight keeps no host copy and each fetch
//! reads it from its file, with the same bytes (and the same exact widening) as a pinned one. Its own test binary: it
//! sets PIXELAGO_RAM_RESERVE_MB for the whole process, so no weight can be pinned (and XDG_CACHE_HOME, for the spill
//! files of tensors that cannot be pinned).

mod common;
use common::*;

use half::bf16;
use pixelago_engine::Convert;
use pixelago_engine::safetensors::Checkpoint;

/// writes a .safetensors file holding one bf16 tensor "b" of `rows` x 4096
fn write_bf16(path: &std::path::Path, rows: usize) -> Vec<u8> {
    let mut r = Rng::new(9);
    let bytes: Vec<u8> = (0..rows * 4096)
        .flat_map(|_| bf16::from_f32(r.f32() * 3.0).to_le_bytes())
        .collect();
    let mut h = serde_json::to_vec(&serde_json::json!({
        "b": {"dtype": "BF16", "shape": [rows, 4096], "data_offsets": [0, bytes.len()]}
    }))
    .unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bytes);
    std::fs::write(path, out).unwrap();
    bytes
}

#[test]
fn a_weight_with_no_room_to_pin_is_read_from_disk() {
    // (more than any machine has: nothing may be pinned)
    unsafe { std::env::set_var("PIXELAGO_RAM_RESERVE_MB", "1000000000") };
    // (spill files under a cache folder of the test's own)
    let cache = std::env::temp_dir().join(format!("pixelago-cache-{}", std::process::id()));
    unsafe { std::env::set_var("XDG_CACHE_HOME", &cache) };
    let path = std::env::temp_dir().join(format!("pixelago-weights-disk-{}.safetensors", std::process::id()));
    // 24 MB: across the store's 16 MB read chunks
    let bf = write_bf16(&path, 3000);
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&path).unwrap();
    let w = &e.weights;
    let b = w.park(&ck, "b", Convert::None).unwrap();
    let b2 = w.park(&ck, "b", Convert::Bf16ToF32).unwrap();
    assert_eq!(w.held(), (0, 0), "no host copy, nothing on the GPU yet");
    let want2: Vec<u8> = bf
        .chunks_exact(2)
        .flat_map(|p| ((u16::from_le_bytes([p[0], p[1]]) as u32) << 16).to_le_bytes())
        .collect();
    // room for one at a time, as a streamed model's layers pass through the window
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
    }
    // held for a resident model: on the GPU until let go, as a pinned weight is
    w.hold(&b).unwrap();
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), bf);
    assert_eq!(w.held(), (0, bf.len() as u64));
    w.unhold(&b).unwrap();
    assert_eq!(w.held(), (0, 0));
    // and one that stays for a step, whose copy has no room either
    let model = pixelago_engine::Residence::new(pixelago_engine::Residency::Park);
    w.stay_next_hold(bf.len() as u64);
    assert!(model.make_resident(w, [b.clone(), b2.clone()]).unwrap() && model.streams());
    assert_eq!(w.to_tensor(&b).unwrap().to_bytes().unwrap(), bf);
    assert_eq!(w.held(), (0, bf.len() as u64));
    assert!(model.evict(w).unwrap());
    assert_eq!(w.held(), (0, 0));
    // a copy whether or not it is fetched (as LoRA merging reads a weight)
    assert_eq!(w.copy_to_tensor(&b2).unwrap().to_bytes().unwrap(), want2);
    // a tensor computed on the GPU (a LoRA-merged copy) with no room to pin it: written to a spill file of its own,
    // fetched from it with its bytes unchanged, and the file removed when the weight goes
    let t = w.copy_to_tensor(&b).unwrap();
    let o = w.park_tensor(&t).unwrap();
    let spill = cache.join("pixelago/spill").join(std::process::id().to_string());
    let files = || std::fs::read_dir(&spill).map(|d| d.count()).unwrap_or(0);
    assert_eq!(files(), 1, "one spill file");
    assert_eq!(w.held(), (0, 0));
    w.fetch(&o.w).unwrap();
    assert_eq!(w.to_tensor(&o.w).unwrap().to_bytes().unwrap(), bf);
    w.drop_gpu(&o.w).unwrap();
    drop(o);
    assert_eq!(files(), 0, "removed with its weight");
    w.free(b).unwrap();
    w.free(b2).unwrap();
    std::fs::remove_file(&path).unwrap();
    let _ = std::fs::remove_dir_all(&cache);
}
