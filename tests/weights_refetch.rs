//! A fetch that fails is not the weight's last word: once its file reads again (or the GPU has room again), the next
//! fetch brings the weight, with the right bytes. A read error or a full GPU fails the job it happens in, not every
//! job after it.

mod common;
use common::*;

use pixelago_engine::Convert;
use pixelago_engine::safetensors::Checkpoint;

#[test]
fn a_failed_fetch_is_tried_again() {
    let path = std::env::temp_dir().join(format!("pixelago-weights-refetch-{}.safetensors", std::process::id()));
    // 24 MB: across the store's 16 MB read chunks
    let mut r = Rng::new(5);
    let bytes: Vec<u8> = (0..24 << 20).map(|_| (r.f32() * 255.0) as u8).collect();
    let mut h = serde_json::to_vec(&serde_json::json!({
        "b": {"dtype": "U8", "shape": [bytes.len()], "data_offsets": [0, bytes.len()]}
    }))
    .unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    file.extend_from_slice(&bytes);
    std::fs::write(&path, &file).unwrap();
    let Some(e) = engine() else { return };
    let ck = Checkpoint::open(&path).unwrap();
    let w = &e.weights;
    let b = w.park(&ck, "b", Convert::None).unwrap();
    // the file cut short under the store (a disk error, a download still writing it): the fetch fails
    std::fs::write(&path, &file[..file.len() / 2]).unwrap();
    w.fetch(&b).unwrap();
    assert!(w.to_tensor(&b).is_err(), "half a file is not the weight");
    w.drop_gpu(&b).unwrap();
    assert_eq!(
        w.held(),
        (0, 0),
        "nothing kept of the fetch that failed: no half-read host copy, no GPU memory"
    );
    // whole again: fetched from the file, with its bytes
    std::fs::write(&path, &file).unwrap();
    for round in 0..2 {
        w.fetch(&b).unwrap();
        let got = w.to_tensor(&b).unwrap();
        w.drop_gpu(&b).unwrap();
        assert_eq!(got.to_bytes().unwrap(), bytes, "round {round}");
    }
    // (a streamed weight keeps a host copy between fetches: the one made by the fetch that worked)
    assert_eq!(w.held(), (bytes.len() as u64, 0));
    let _ = std::fs::remove_file(&path);
}
