//! A picture through a FLUX VAE in exact and near-exact tiles: encoded exact, then decoded exact and near-exact, and
//! encoded near-exact and decoded exact; the pictures written beside each other and their 8-bit differences counted.
//! Usage: tiling_compare <vae file> <picture.png> <out dir>
use pixelago_engine::models::Tiling;
use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, png};

/// (PSNR, the largest 8-bit difference, the share of pixels with any channel different) of `a` against `b`.
fn diff(a: &[u8], b: &[u8]) -> (f64, u8, f64) {
    let se: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    let max = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y)).max().unwrap_or(0);
    let changed = a.chunks(3).zip(b.chunks(3)).filter(|(p, q)| p != q).count();
    let psnr = 10.0 * (255f64.powi(2) / (se / a.len() as f64)).log10();
    (psnr, max, changed as f64 / (a.len() / 3) as f64)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = std::path::Path::new(&a[3]);
    let (rgb, w, h) = png::read_rgb(&std::fs::read(&a[2]).unwrap()).unwrap();
    let (w, h) = (w as usize, h as usize);
    let e = Engine::new(0).unwrap();
    let vae = Vae::load_as(&e, &a[1], true, Residency::Park).unwrap();
    let encode = |t| {
        vae.force_tiling(Some(t));
        vae.encode_tiled(&e, &rgb, w, h, 512, &mut |_, _| {}).unwrap()
    };
    let decode = |lat, t| {
        vae.force_tiling(Some(t));
        vae.decode_tiled(&e, lat, 64, &mut |_, _| {}).unwrap()
    };
    let lat = encode(Tiling::Exact);
    let (exact, ow, oh) = decode(&lat, Tiling::Exact);
    let (near, _, _) = decode(&lat, Tiling::NearExact);
    let lat_near = encode(Tiling::NearExact);
    let (enc_near, _, _) = decode(&lat_near, Tiling::Exact);
    png::write_rgb(&out.join("exact.png"), &exact, ow, oh).unwrap();
    png::write_rgb(&out.join("decode-near.png"), &near, ow, oh).unwrap();
    png::write_rgb(&out.join("encode-near.png"), &enc_near, ow, oh).unwrap();
    for (name, p) in [("decoded near-exact", &near), ("encoded near-exact", &enc_near)] {
        let (psnr, max, changed) = diff(p, &exact);
        println!(
            "{name}: {psnr:.1} dB from exact, largest difference {max} of 255, {:.2} % of pixels differ",
            changed * 100.0
        );
    }
}
