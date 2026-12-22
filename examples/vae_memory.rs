//! The GPU memory a whole VAE decode and encode take beyond the VAE's weights, at several picture sizes: what the
//! estimates Decode and Encode image check before a whole pass (`vae_estimate`) are measured from. Prints each pass's
//! peak over what was in use before it, per output pixel, and the estimate beside it.
//! Usage: vae_memory <flux2|flux1|wan21|qi21> <vae file>
use pixelago_engine::models::flux2::vae::Vae as FluxVae;
use pixelago_engine::models::wan::vae::Vae as WanVae;
use pixelago_engine::{Engine, Result, Tensor};

/// The peak memory `f` takes over what was in use before it, in bytes.
fn peak(e: &Engine, f: impl FnOnce() -> Result<()>) -> u64 {
    e.dev.synchronize().unwrap();
    let before = e.dev.used_memory().unwrap();
    e.dev.reset_peak_memory().unwrap();
    f().unwrap();
    e.dev.synchronize().unwrap();
    e.dev.peak_memory().unwrap() - before
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, file) = (a[1].as_str(), &a[2]);
    let e = Engine::new(0).unwrap();
    let sizes = [
        (512, 512),
        (1024, 1024),
        (768, 1536),
        (1536, 1536),
        (2048, 2048),
        (1024, 3072),
        (2560, 2560),
    ];
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    match kind {
        "flux2" | "flux1" => {
            let vae = FluxVae::load(&e, file, false).unwrap();
            let (k, c) = (vae.downscale(), vae.latent_channels());
            for (h, w) in sizes {
                let lat = Tensor::from_f32(&e.dev, [c, h / k, w / k], &vec![0.5; c * (h / k) * (w / k)]).unwrap();
                let d = peak(&e, || vae.decode_f32(&e, &lat).map(drop));
                let rgb = vec![128u8; h * w * 3];
                let n = peak(&e, || vae.encode(&e, &rgb, w, h).map(drop));
                let px = (h * w) as f64;
                println!(
                    "{h:>5} x {w:<5} decode {:>8.0} MiB ({:>6.0} B/px, estimate {:>8.0} MiB)   encode {:>8.0} MiB ({:>6.0} B/px, estimate {:>8.0} MiB)",
                    mib(d),
                    d as f64 / px,
                    mib(vae.decode_bytes(h, w)),
                    mib(n),
                    n as f64 / px,
                    mib(vae.encode_bytes(h, w)),
                );
            }
            // a tiled decode's peak at each tile size (in latent cells), against the estimate its choice of tile uses
            for (h, w) in [(1216, 832), (2048, 2048)] {
                let lat = Tensor::from_f32(&e.dev, [c, h / k, w / k], &vec![0.5; c * (h / k) * (w / k)]).unwrap();
                for tile in [64, 48, 32, 16] {
                    let d = peak(&e, || vae.decode_tiled_f32(&e, &lat, tile, &mut |_, _| ()).map(drop));
                    println!(
                        "{h:>5} x {w:<5} decode in tiles of {tile:>2} cells {:>8.0} MiB (estimate {:>8.0} MiB)",
                        mib(d),
                        mib(vae.decode_tiled_bytes(h, w, tile * k)),
                    );
                }
            }
        }
        "wan21" | "qi21" => {
            let vae = WanVae::load(&e, file, false).unwrap();
            let (k, c) = (vae.downscale(), vae.channels());
            for (h, w) in sizes {
                let lat = Tensor::from_f32(&e.dev, [c, h / k, w / k], &vec![0.5; c * (h / k) * (w / k)]).unwrap();
                let d = peak(&e, || vae.decode_all(&e, &lat).map(drop));
                let px = vec![0f32; h * w * 3];
                let n = peak(&e, || vae.encode_rgb(&e, &px, w, h).map(drop));
                let p = (h * w) as f64;
                println!(
                    "{h:>5} x {w:<5} decode {:>8.0} MiB ({:>6.0} B/px, estimate {:>8.0} MiB)   encode {:>8.0} MiB ({:>6.0} B/px, estimate {:>8.0} MiB)",
                    mib(d),
                    d as f64 / p,
                    mib(vae.decode_bytes(h, w)),
                    mib(n),
                    n as f64 / p,
                    mib(vae.encode_bytes(h, w)),
                );
            }
        }
        k => panic!("no VAE kind {k}"),
    }
}
