//! SeedVR2's colour correction (Post-process SeedVR2) against a recording: the
//! recorded decoded picture and resized input through each method, against the recording's output, as PSNR (8-bit)
//! and the largest difference in 8-bit steps, and the time.
//! Usage: seedvr2_color_check <recording dir>
use std::time::Instant;

use pixelago_engine::models::seedvr2::color;

fn read(dir: &str, name: &str) -> (Vec<f32>, Vec<usize>) {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape: Vec<usize> = serde_json::from_value(m["tensors"][name].clone()).unwrap();
    let v = std::fs::read(format!("{dir}/{name}.f32"))
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    (v, shape)
}

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let (dec, ds) = read(&dir, "decoded");
    let (refp, rs) = read(&dir, "resized");
    for (k, m) in color::METHODS.iter().enumerate() {
        let t = Instant::now();
        let (got, w, h) = color::post_process(&dec, (ds[1], ds[0]), &refp, (rs[1], rs[0]), k);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (want, ws) = read(&dir, &format!("post_{m}"));
        assert_eq!((ws[1], ws[0]), (w, h));
        let (mut se, mut most) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            let d = (*g as f64 - *w as f64) * 255.0;
            se += d * d;
            most = most.max(d.abs());
        }
        let psnr = 10.0 * (255f64.powi(2) / (se / got.len() as f64)).log10();
        println!("{m:8} {w} x {h}: {psnr:.1} dB, at most {most:.2} steps from the recording, {ms:.0} ms");
    }
}
