//! src/resize.rs against PIL, byte for byte: recorded cases, and (given a Klein
//! edit recording) the recorded 1 MP scaling of the edit images.
//! Usage: resize_check <cases dir> [<klein edit ref dir>]
use pixelago_engine::resize::{lanczos_rgb, scale_to_megapixels};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[1];
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
    let mut bad = 0;
    for c in cases.as_array().unwrap() {
        let n = |k: &str| c[k].as_u64().unwrap() as usize;
        let name = c["name"].as_str().unwrap();
        let input = std::fs::read(format!("{dir}/{name}.in")).unwrap();
        let want = std::fs::read(format!("{dir}/{name}.out")).unwrap();
        let t0 = std::time::Instant::now();
        let got = lanczos_rgb(&input, n("w"), n("h"), n("ow"), n("oh"));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let diff = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        bad += diff;
        println!(
            "{name}: {} ({ms:.1} ms)",
            if diff == 0 {
                "identical".to_string()
            } else {
                format!("{diff} bytes differ")
            }
        );
    }
    if let Some(rd) = a.get(2) {
        let m: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{rd}/manifest.json")).unwrap()).unwrap();
        for (j, path) in m["edit"].as_array().unwrap().iter().enumerate() {
            let (rgb, w, h) = pixelago_engine::png::read_rgb(&std::fs::read(path.as_str().unwrap()).unwrap()).unwrap();
            let (got, ow, oh) = scale_to_megapixels(&rgb, w as usize, h as usize, 1.0);
            let want: Vec<u8> = std::fs::read(format!("{rd}/ref{j}_scaled.f32"))
                .unwrap()
                .chunks(4)
                .map(|c| (f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * 255.0).round() as u8)
                .collect();
            let diff = if got.len() == want.len() {
                got.iter().zip(&want).filter(|(g, w)| g != w).count()
            } else {
                usize::MAX
            };
            bad += diff.min(1 << 30);
            println!(
                "the recorded scaling of reference {j} ({w} x {h} -> {ow} x {oh}): {}",
                if diff == 0 {
                    "identical".to_string()
                } else {
                    format!("{diff} bytes differ")
                }
            );
        }
    }
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
