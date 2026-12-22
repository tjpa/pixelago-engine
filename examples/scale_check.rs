//! Upscale image and Upscale latent against a recording: each recorded case run
//! through `pixelago_engine::scale` as the nodes run it, a picture compared as 8-bit PSNR and its largest difference in
//! 8-bit steps, a latent as relative L2.
//! Usage: scale_check <picture> <recording dir>
use pixelago_engine::models::tiles::{self, Tile};
use pixelago_engine::scale::{self, Method};

fn read(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn method(name: &str) -> Method {
    scale::IMAGE_METHODS
        .iter()
        .chain(&scale::LATENT_METHODS)
        .find(|m| m.0 == name)
        .unwrap()
        .1
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[2]);
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let (rgb, _, w, h) = pixelago_engine::picture::read_rgba(&std::fs::read(&a[1]).unwrap()).unwrap();
    let (w, h) = (w as usize, h as usize);
    let lat = read(&dir.join("latent.f32"));
    let (lc, lh, lw) = (16, 37, 53);
    for case in m["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let node = case["node"].as_str().unwrap();
        let meth = method(case["method"].as_str().unwrap());
        let n = |k: &str| case[k].as_u64().unwrap_or(0) as usize;
        let want = read(&dir.join(format!("{name}.f32")));
        if node.starts_with("UpscaleImage") {
            let (mut px, mut sw, mut sh) = (rgb.clone(), w, h);
            let (ow, oh) = if node == "UpscaleImageBy" {
                scale::size_by(w, h, n("scale_by") as f64 / 100.0)
            } else {
                scale::size_to(w, h, n("width"), n("height"), 1).unwrap()
            };
            if n("crop") == 1 {
                let (x, y, cw, ch) = scale::centre_crop(w, h, ow, oh);
                px = tiles::crop_rgb(&px, w, Tile { y, x, h: ch, w: cw });
                (sw, sh) = (cw, ch);
            }
            let got = scale::bytes(&px, 3, sw, sh, ow, oh, meth);
            assert_eq!(got.len(), want.len(), "{name}: {ow} x {oh}");
            let (mut se, mut most) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) {
                let d = *g as f64 - (*w as f64 * 255.0);
                se += d * d;
                most = most.max(d.abs());
            }
            let psnr = 10.0 * (255.0f64.powi(2) / (se / got.len() as f64)).log10();
            println!("{name:24} {ow} x {oh}: {psnr:.1} dB, at most {most:.2} steps");
        } else {
            let (mut v, mut sw, mut sh) = (lat.clone(), lw, lh);
            let (ow, oh) = if node == "UpscaleLatentBy" {
                scale::size_by(lw, lh, n("scale_by") as f64 / 100.0)
            } else {
                let (pw, ph) = scale::size_to(lw * 8, lh * 8, n("width"), n("height"), 64).unwrap();
                (pw / 8, ph / 8)
            };
            if n("crop") == 1 {
                let (x, y, cw, ch) = scale::centre_crop(lw, lh, ow, oh);
                v = tiles::crop(&v, lc, lh, lw, Tile { y, x, h: ch, w: cw });
                (sw, sh) = (cw, ch);
            }
            let got = match meth {
                Method::Bislerp => scale::bislerp(&v, lc, sh, sw, oh, ow),
                m => scale::planes(&v, lc, sh, sw, oh, ow, m),
            };
            assert_eq!(got.len(), want.len(), "{name}: {ow} x {oh}");
            let (mut num, mut den) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) {
                num += (*g as f64 - *w as f64).powi(2);
                den += (*w as f64).powi(2);
            }
            println!("{name:24} {ow} x {oh} cells: rel L2 {:.2e}", (num / den).sqrt());
        }
    }
}
