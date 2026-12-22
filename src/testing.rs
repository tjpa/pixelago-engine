//! What a test needs of the machine it runs on, asked for so that a test that did not run is never reported as one
//! that passed.
//!
//! A test that needs the GPU asks `engine`. On a machine with no CUDA GPU (or a driver that does not start) the
//! test fails, saying so: a pass means it ran. A machine known to have no GPU sets `PIXELAGO_NO_GPU=1`, and those
//! tests then pass without running, each saying it was skipped; that is the one way they are skipped.
//!
//! A test that needs the real model files is `#[ignore]`d (so `cargo test` counts it as ignored, not passed), and
//! run with `cargo test -- --ignored` asks `models`, which fails when the folder was not given.

use std::path::PathBuf;

use crate::Engine;

/// The GPU's engine for a test; None only where `PIXELAGO_NO_GPU` says this machine has none (said on stderr).
pub fn engine() -> Option<Engine> {
    match Engine::new(0) {
        Ok(e) => Some(e),
        Err(err) if no_gpu() => {
            eprintln!("skipped: PIXELAGO_NO_GPU is set, and there is no CUDA GPU ({err})");
            None
        }
        Err(err) => panic!(
            "this test needs a CUDA GPU, and none started: {err}. (On a machine with no GPU, set PIXELAGO_NO_GPU=1 to \
             skip the GPU tests.)"
        ),
    }
}

/// The GPU's free memory (MB) for a test that needs the GPU, as `engine` answers: None only with `PIXELAGO_NO_GPU`.
pub fn free_memory_mb() -> Option<u64> {
    match crate::device::free_memory_mb() {
        Some(mb) => Some(mb),
        None if no_gpu() => {
            eprintln!("skipped: PIXELAGO_NO_GPU is set, and there is no CUDA GPU");
            None
        }
        None => panic!(
            "this test needs a CUDA GPU, and none was found. (On a machine with no GPU, set PIXELAGO_NO_GPU=1 to skip \
             the GPU tests.)"
        ),
    }
}

fn no_gpu() -> bool {
    std::env::var_os("PIXELAGO_NO_GPU").is_some_and(|v| !v.is_empty() && v != "0")
}

/// The models folder (`PIXELAGO_MODELS`: ComfyUI's layout) for a test run on the real models.
pub fn models() -> PathBuf {
    folder("PIXELAGO_MODELS", "the models folder")
}

fn folder(var: &str, what: &str) -> PathBuf {
    let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) else {
        panic!("this test runs on the real models: set {var} to {what}")
    };
    let p = PathBuf::from(v);
    assert!(p.is_dir(), "{var} is {}, which is not a folder", p.display());
    p
}
