//! A VAE's tiled passes against its whole passes on a picture: the picture encoded whole and in tiles (relative L2
//! against the whole latent), and the whole latent decoded whole and in tiles (PSNR and the largest difference in
//! 8-bit steps against the whole decode), with the times. FLUX.1, FLUX.2 and SeedVR2's VAEs (`flux`), Wan 2.1's and
//! Qwen-Image 2.1's (`wan`).
//! Usage: vae_exact_tiles_check <flux|wan> <vae file> <picture> [tf32: 0 or 1] [latent layers tiled: 0 or 1]
//! (With the layers at the latent's resolution tiled, as when they do not fit whole, each tiled latent is decoded
//! whole too, and that picture set against the whole latent's.)
use std::time::Instant;

use pixelago_engine::models::flux2::vae::Vae as FluxVae;
use pixelago_engine::models::wan::vae::Vae as WanVae;
use pixelago_engine::{Engine, Tensor};

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

/// Two pictures in -1..1: PSNR and the largest difference, in 8-bit steps.
fn psnr(got: &[f32], want: &[f32]) -> String {
    assert_eq!(got.len(), want.len());
    let (mut se, mut big) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = ((g.clamp(-1.0, 1.0) - w.clamp(-1.0, 1.0)) / 2.0) as f64;
        se += d * d;
        big = big.max(d.abs() * 255.0);
    }
    let mse = se / got.len() as f64;
    let p = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    format!("{p:6.1} dB, max {big:5.1}")
}

/// What the check needs of a VAE.
trait Pass {
    fn downscale(&self) -> usize;
    fn encode(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Tensor;
    fn encode_tiled(&self, e: &Engine, px: &[f32], w: usize, h: usize, tile: usize) -> Tensor;
    fn decode(&self, e: &Engine, lat: &Tensor) -> Tensor;
    fn decode_tiled(&self, e: &Engine, lat: &Tensor, tile: usize) -> Tensor;
    fn tile_latent_layers(&self, on: bool);
}

impl Pass for FluxVae {
    fn downscale(&self) -> usize {
        FluxVae::downscale(self)
    }
    fn encode(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Tensor {
        self.encode_f32(e, px, w, h).unwrap()
    }
    fn encode_tiled(&self, e: &Engine, px: &[f32], w: usize, h: usize, tile: usize) -> Tensor {
        self.encode_tiled_f32(e, px, w, h, tile, &mut |_, _| {}).unwrap()
    }
    fn decode(&self, e: &Engine, lat: &Tensor) -> Tensor {
        self.decode_f32(e, lat).unwrap()
    }
    fn decode_tiled(&self, e: &Engine, lat: &Tensor, tile: usize) -> Tensor {
        self.decode_tiled_f32(e, lat, tile, &mut |_, _| {}).unwrap()
    }
    fn tile_latent_layers(&self, on: bool) {
        FluxVae::tile_latent_layers(self, on)
    }
}

impl Pass for WanVae {
    fn downscale(&self) -> usize {
        WanVae::downscale(self)
    }
    fn encode(&self, e: &Engine, px: &[f32], w: usize, h: usize) -> Tensor {
        self.encode_rgb(e, px, w, h).unwrap()
    }
    fn encode_tiled(&self, e: &Engine, px: &[f32], w: usize, h: usize, tile: usize) -> Tensor {
        self.encode_tiled_rgb(e, px, w, h, tile, &mut |_, _| {}).unwrap()
    }
    fn decode(&self, e: &Engine, lat: &Tensor) -> Tensor {
        self.decode_all(e, lat).unwrap()
    }
    fn decode_tiled(&self, e: &Engine, lat: &Tensor, tile: usize) -> Tensor {
        self.decode_tiled_all(e, lat, tile, &mut |_, _| {}).unwrap()
    }
    fn tile_latent_layers(&self, on: bool) {
        WanVae::tile_latent_layers(self, on)
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let tf32 = a.get(4).is_some_and(|v| v == "1");
    let latent_tiled = a.get(5).is_some_and(|v| v == "1");
    let e = Engine::new(0).unwrap();
    let vae: Box<dyn Pass> = match a[1].as_str() {
        "flux" => Box::new(FluxVae::load(&e, &a[2], tf32).unwrap()),
        "wan" => Box::new(WanVae::load(&e, &a[2], tf32).unwrap()),
        k => panic!("no VAE kind {k}"),
    };
    let (rgb, _, w, h) = pixelago_engine::picture::read_rgba(&std::fs::read(&a[3]).unwrap()).unwrap();
    let k = vae.downscale();
    // (cropped to whole cells, as the VAE takes it: F32 in -1..1)
    let (cw, ch) = (w as usize / k * k, h as usize / k * k);
    let mut px = Vec::with_capacity(cw * ch * 3);
    for y in 0..ch {
        for x in 0..cw {
            for c in 0..3 {
                px.push(rgb[(y * w as usize + x) * 3 + c] as f32 / 127.5 - 1.0);
            }
        }
    }
    let (w, h) = (cw, ch);
    println!(
        "{} ({}), {w} x {h}, tf32 {tf32}, latent layers tiled {latent_tiled}",
        a[2], a[1]
    );

    // ---- encode ----
    let t = Instant::now();
    let whole = vae.encode(&e, &px, w, h);
    e.dev.synchronize().unwrap();
    println!("encode whole              {:6.2} s", t.elapsed().as_secs_f64());
    let wl = whole.to_f32().unwrap();
    let whole_pic = latent_tiled.then(|| vae.decode(&e, &whole).to_f32().unwrap());
    vae.tile_latent_layers(latent_tiled);
    for t_px in [256, 512, 1024] {
        let t = Instant::now();
        let lat = vae.encode_tiled(&e, &px, w, h, t_px);
        e.dev.synchronize().unwrap();
        let secs = t.elapsed().as_secs_f64();
        let got = lat.to_f32().unwrap();
        let pic = whole_pic.as_ref().map(|p| {
            vae.tile_latent_layers(false);
            let r = psnr(&vae.decode(&e, &lat).to_f32().unwrap(), p);
            vae.tile_latent_layers(true);
            format!("   decoded vs whole's {r}")
        });
        println!(
            "encode tiles {t_px:5}        {secs:6.2} s   vs whole {:.2e}{}",
            rel_l2(&got, &wl),
            pic.unwrap_or_default()
        );
    }

    // ---- decode ----
    vae.tile_latent_layers(false);
    let t = Instant::now();
    let dw = vae.decode(&e, &whole).to_f32().unwrap();
    println!("decode whole              {:6.2} s", t.elapsed().as_secs_f64());
    vae.tile_latent_layers(latent_tiled);
    for t_px in [128, 256, 512] {
        let t = Instant::now();
        let got = vae.decode_tiled(&e, &whole, t_px / k).to_f32().unwrap();
        println!(
            "decode tiles {t_px:5} px     {:6.2} s   vs whole {}",
            t.elapsed().as_secs_f64(),
            psnr(&got, &dw)
        );
    }
}
