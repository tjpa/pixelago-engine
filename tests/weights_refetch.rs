//! A fetch that fails is not the weight's last word: once its file reads again (or the GPU has room again), the next
//! fetch brings the weight, with the right bytes. A read error or a full GPU fails the job it happens in, not every
//! job after it.

mod common;
use common::*;

use pixelago_engine::Convert;
use pixelago_engine::safetensors::Checkpoint;

/// A file of one tensor "b": its path, its whole contents and the tensor's bytes.
fn fixture(tag: &str, seed: u64) -> (std::path::PathBuf, Vec<u8>, Vec<u8>) {
    let path = std::env::temp_dir().join(format!("pixelago-weights-{tag}-{}.safetensors", std::process::id()));
    // 24 MB: across the store's 16 MB read chunks
    let mut r = Rng::new(seed);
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
    (path, file, bytes)
}

/// A weight's first streamed fetch gives it a host copy, filled as the fetch runs. Cancelled before that (a pass that
/// failed part-way), the copy holds nothing: the next fetch reads the file, and does not take the empty copy for the
/// weight.
#[test]
fn a_cancelled_first_fetch_leaves_no_empty_copy() {
    let Some(e) = engine() else { return };
    let w = &e.weights;
    let ((pa, _, a), (pb, _, b)) = (fixture("cancel-a", 6), fixture("cancel-b", 7));
    let wa = w.park(&Checkpoint::open(&pa).unwrap(), "b", Convert::None).unwrap();
    let wb = w.park(&Checkpoint::open(&pb).unwrap(), "b", Convert::None).unwrap();
    // room for one: the second waits, and is given up
    w.set_budget(a.len() as u64 + 1);
    w.fetch(&wa).unwrap();
    w.fetch(&wb).unwrap();
    assert_eq!(w.to_tensor(&wa).unwrap().to_bytes().unwrap(), a);
    w.abandon(&wb).unwrap();
    w.drop_gpu(&wa).unwrap();
    for round in 0..2 {
        w.fetch(&wb).unwrap();
        let got = w.to_tensor(&wb).unwrap().to_bytes().unwrap();
        w.drop_gpu(&wb).unwrap();
        assert!(got == b, "round {round}: not the weight's bytes");
    }
    let _ = (std::fs::remove_file(&pa), std::fs::remove_file(&pb));
}

#[test]
fn a_failed_fetch_is_tried_again() {
    let (path, file, bytes) = fixture("refetch", 5);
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
