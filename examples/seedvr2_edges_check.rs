//! SeedVR2's upscale against the picture it should give back, for each way of fitting the picture to the model's
//! multiples of 16 and each colour correction. A picture (the truth) is cut to sides 8 past a multiple of 16, shrunk
//! 4 times (area) and scaled back up (Lanczos), as the upscale template does; that is padded with black on the right
//! and bottom, padded by reflection (as Pre-process SeedVR2 input does), or cut to multiples of 16 (as the authors'
//! pipeline does); each is upscaled (tiled encode, one step, tiled decode), cut back and colour corrected, and
//! measured against the truth: PSNR over the picture and over its last 16 pixels on the right and bottom (where the
//! padding is), and the colour's drift (CIELAB distance of 16 x 16 block means). The Lanczos picture itself is the
//! baseline.
//! Usage: seedvr2_edges_check <dit file> <vae file> <picture.png> [seed]
use pixelago_engine::models::flux2::vae::Vae;
use pixelago_engine::models::seedvr2::{Cond, color, dit::Dit, sampler};
use pixelago_engine::scale::{self, Method};
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor};

/// sRGB in 0..1 to CIELAB (D65).
fn lab(rgb: [f32; 3]) -> [f32; 3] {
    let lin = |c: f32| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let [r, g, b] = rgb.map(lin);
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883;
    let f = |t: f32| {
        if t > (6.0f32 / 29.0).powi(3) {
            t.cbrt()
        } else {
            t / (3.0 * (6.0f32 / 29.0).powi(2)) + 4.0 / 29.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// (PSNR over all, PSNR over the last `band` columns and rows, colour drift: mean CIELAB distance of 16 x 16 block
/// means) of `got` against `want`, both interleaved RGB in 0..1, `w` x `h`.
fn measure(got: &[f32], want: &[f32], w: usize, h: usize, band: usize) -> (f64, f64, f64) {
    let psnr = |sel: &dyn Fn(usize, usize) -> bool| {
        let (mut se, mut n) = (0f64, 0usize);
        for y in 0..h {
            for x in 0..w {
                if sel(x, y) {
                    for c in 0..3 {
                        let i = (y * w + x) * 3 + c;
                        se += ((got[i] - want[i]) as f64 * 255.0).powi(2);
                        n += 1;
                    }
                }
            }
        }
        10.0 * (255f64.powi(2) / (se / n as f64)).log10()
    };
    let all = psnr(&|_, _| true);
    let edge = psnr(&|x, y| x >= w - band || y >= h - band);
    let (mut d, mut n) = (0f64, 0usize);
    for by in 0..h / 16 {
        for bx in 0..w / 16 {
            let mean = |p: &[f32]| {
                let mut m = [0f32; 3];
                for y in by * 16..by * 16 + 16 {
                    for x in bx * 16..bx * 16 + 16 {
                        for (c, mc) in m.iter_mut().enumerate() {
                            *mc += p[(y * w + x) * 3 + c] / 256.0;
                        }
                    }
                }
                m
            };
            let (a, b) = (lab(mean(got)), lab(mean(want)));
            d += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() as f64;
            n += 1;
        }
    }
    (all, edge, d / n as f64)
}

/// The `w` x `h` top-left of an interleaved RGB picture `pw` wide.
fn cut<T: Copy>(p: &[T], pw: usize, w: usize, h: usize) -> Vec<T> {
    (0..h)
        .flat_map(|y| p[y * pw * 3..(y * pw + w) * 3].iter().copied())
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seed: u32 = a.get(4).map_or(42, |s| s.parse().unwrap());
    let (src, sw, sh) = pixelago_engine::png::read_rgb(&std::fs::read(&a[3]).unwrap()).unwrap();
    let (sw, sh) = (sw as usize, sh as usize);
    // the truth: sides 8 past a multiple of 16 (and of 4, so it shrinks evenly)
    let (w, h) = ((sw - 8) / 16 * 16 + 8, (sh - 8) / 16 * 16 + 8);
    let truth8 = cut(&src, sw, w, h);
    let small = scale::bytes(&truth8, 3, w, h, w / 4, h / 4, Method::Area);
    let up = scale::bytes(&small, 3, w / 4, h / 4, w, h, Method::Lanczos);
    let unit = |v: &[u8]| v.iter().map(|&b| b as f32 / 255.0).collect::<Vec<f32>>();
    let truth = unit(&truth8);
    println!("{} at {w} x {h} (from {} x {}), seed {seed}", a[3], w / 4, h / 4);
    let (ew, eh) = (w - w % 2, h - h % 2);
    let (pa, pe, pd) = measure(&unit(&up), &truth, w, h, 16);
    println!(
        "{:<34} {pa:6.2} dB  edges {pe:6.2} dB  colour drift {pd:5.2} ΔE",
        "Lanczos (the input)"
    );

    let e = Engine::new(0).unwrap();
    let vae = Vae::load(&e, &a[2], true).unwrap();
    let dit = Dit::load_as(&e, &a[1], Residency::Park).unwrap();
    e.weights.ready().unwrap();
    let (pw, ph) = (w.next_multiple_of(16), h.next_multiple_of(16));
    let black = {
        let mut p = vec![0u8; pw * ph * 3];
        for y in 0..h {
            p[y * pw * 3..(y * pw + w) * 3].copy_from_slice(&up[y * w * 3..(y + 1) * w * 3]);
        }
        p
    };
    // (as Pre-process SeedVR2 input pads it)
    let reflect = color::reflect_pad(&up, w, h, pw, ph);
    let (cw, ch) = (w / 16 * 16, h / 16 * 16);
    let cropped = cut(&up, w, cw, ch);
    for (name, input, iw, ih, rw, rh) in [
        ("black padding", &black, pw, ph, w, h),
        ("reflection padding", &reflect, pw, ph, w, h),
        ("cut to 16s", &cropped, cw, ch, cw, ch),
    ] {
        let lat = vae.encode_tiled(&e, input, iw, ih, 512, &mut |_, _| {}).unwrap();
        let [c, lh, lw] = lat.shape.dims3("latent").unwrap();
        let mut cv = lat.to_f32().unwrap();
        cv.extend(std::iter::repeat_n(1f32, lh * lw));
        let cond = Cond {
            cond: Tensor::from_f32(&e.dev, [c + 1, lh, lw], &cv).unwrap(),
            text: dit.text(false),
        };
        let x = sampler::noise(&e, lh, lw, seed).unwrap();
        let g = sampler::Guidance {
            cond: &cond,
            uncond: None,
            cfg: 1.0,
            inpaint: None,
        };
        sampler::sample(
            &e,
            &dit,
            pixelago_engine::sampling::solvers::Sampler::Euler,
            &g,
            &x,
            &[1.0, 0.0],
            |_| unreachable!(),
            |_, _, _, _| Ok(()),
        )
        .unwrap();
        let (img, dw, dh) = vae.decode_tiled(&e, &x, 64, &mut |_, _| {}).unwrap();
        let dec = unit(&img);
        let reference = unit(&cut(&up, w, rw, rh));
        for (k, method) in color::METHODS.iter().enumerate() {
            let (out, ow, oh) = color::post_process(&dec, (dw as usize, dh as usize), &reference, (rw, rh), k);
            let want = cut(&truth, w, ow, oh);
            let (pa, pe, pd) = measure(&out, &want, ow, oh, 16);
            let lost = ew * eh - ow * oh;
            println!(
                "{:<34} {pa:6.2} dB  edges {pe:6.2} dB  colour drift {pd:5.2} ΔE{}",
                format!("{name}, {method}"),
                if lost > 0 {
                    format!("  ({lost} pixels lost)")
                } else {
                    String::new()
                }
            );
        }
    }
}
