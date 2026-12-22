//! MiniMax-H3's text encoder on both paths, against the authors' f32 pipeline: an int8 convrot file on the fused
//! kernels and on the shared linear, and other files (NVFP4) on the shared linear. For each recording folder (its
//! manifest's token ids, its cond.f32), each file's relative L2 error, and the mean; and the time of one encode.
//! Usage: te_paths <int8 file> <dump folder>... [-- <other file>...]
use std::time::Instant;

use pixelago_engine::models::minimax::te::{Fused, TextEncoder};
use pixelago_engine::models::qwen3::te::{TextEncoder as Shared, Use};
use pixelago_engine::{Engine, Residency};

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn f32s(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Each prompt's output, the errors, and the best time of three encodes of the first.
fn run(
    name: &str,
    cases: &[(String, Vec<u32>, Vec<f32>)],
    enc: &dyn Fn(&[u32]) -> Vec<f32>,
    base: Option<&[Vec<f32>]>,
) -> Vec<Vec<f32>> {
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        enc(&cases[0].1);
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    let outs: Vec<Vec<f32>> = cases.iter().map(|c| enc(&c.1)).collect();
    let errs: Vec<f64> = cases.iter().zip(&outs).map(|(c, o)| rel(o, &c.2)).collect();
    let mean = errs.iter().sum::<f64>() / errs.len() as f64;
    print!("{name:<28} {best:6.0} ms  mean {mean:.4e}  [");
    for (c, e) in cases.iter().zip(&errs) {
        print!(" {} {e:.3e}", c.0);
    }
    println!(" ]");
    if let Some(b) = base {
        let d: f64 = outs.iter().zip(b).map(|(o, f)| rel(o, f)).sum::<f64>() / outs.len() as f64;
        println!("{:<28} mean relative L2 to int8 fused {d:.4e}", "");
    }
    outs
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let split = a.iter().position(|s| s == "--").unwrap_or(a.len());
    let (int8, dumps, others) = (&a[0], &a[1..split], a.get(split + 1..).unwrap_or(&[]));
    let cases: Vec<(String, Vec<u32>, Vec<f32>)> = dumps
        .iter()
        .map(|d| {
            let d = std::path::Path::new(d);
            let m: serde_json::Value =
                serde_json::from_slice(&std::fs::read(d.join("manifest.json")).unwrap()).unwrap();
            let ids: Vec<u32> = m["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let name = d
                .file_name()
                .unwrap()
                .to_string_lossy()
                .split('-')
                .next()
                .unwrap()
                .to_string();
            (name, ids, f32s(&d.join("cond.f32")))
        })
        .collect();
    let e = Engine::new(0).unwrap();

    let fused = Fused::load_as(&e, int8, Residency::Load).unwrap();
    e.weights.ready().unwrap();
    let base = run(
        "int8, fused",
        &cases,
        &|ids| fused.encode(&e, ids).unwrap().to_f32().unwrap(),
        None,
    );
    fused.free(&e).unwrap();

    let shared = Shared::load_minimax(&e, int8, Residency::Load).unwrap();
    e.weights.ready().unwrap();
    run(
        "int8, shared",
        &cases,
        &|ids| {
            shared
                .encode_ids_for(&e, ids, Use::MiniMax, None)
                .unwrap()
                .to_f32()
                .unwrap()
        },
        Some(&base),
    );
    shared.free(&e).unwrap();

    for f in others {
        let te = TextEncoder::load_as(&e, f, Residency::Load).unwrap();
        e.weights.ready().unwrap();
        let name = format!(
            "{}, {}",
            std::path::Path::new(f)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .rsplit('_')
                .next()
                .unwrap(),
            if te.fused() { "fused" } else { "shared" }
        );
        run(
            &name,
            &cases,
            &|ids| te.encode(&e, ids).unwrap().to_f32().unwrap(),
            Some(&base),
        );
        te.free(&e).unwrap();
    }
}
