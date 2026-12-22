//! The tiled VAE passes on the GPU against their host forms (the blend in f32), bit for bit: tiles that each give a
//! function of their place, upscaled (a decoder's) and downscaled (an encoder's), in one pass and in the three averaged
//! passes, with sides that do and do not fit a tile.

mod common;
use common::*;

use pixelago_engine::Tensor;
use pixelago_engine::models::tiles::{self, Scale, Tile};

/// A tile's output: c channels of its h x w input cells scaled by `scale`, each a function of its place in the whole.
fn tile_out(t: Tile, c: usize, scale: Scale) -> Vec<f32> {
    let (k, up) = match scale {
        Scale::Up(k) => (k, true),
        Scale::Down(k) => (k, false),
    };
    let (th, tw, oy, ox) = if up {
        (t.h * k, t.w * k, t.y * k, t.x * k)
    } else {
        (t.h / k, t.w / k, t.y / k, t.x / k)
    };
    let mut v = Vec::with_capacity(c * th * tw);
    for ch in 0..c {
        for y in 0..th {
            for x in 0..tw {
                // (a tile's own term too, so overlapping tiles disagree, as a VAE's do)
                v.push((((ch * 7 + oy + y) * 31 + ox + x) as f32 * 0.013).sin() + (t.y * 3 + t.x) as f32 * 1e-3);
            }
        }
    }
    v
}

#[test]
fn gpu_passes_are_the_host_passes() {
    let Some(e) = engine() else { return };
    let mut quiet = |_: usize, _: usize| {};
    for (h, w, tile, overlap, scale) in [
        (37, 53, 16, 4, Scale::Up(8)),
        (64, 96, 32, 4, Scale::Up(16)),
        (12, 12, 16, 4, Scale::Up(8)),
        (96, 160, 64, 16, Scale::Down(16)),
        (512, 768, 512, 64, Scale::Down(8)),
    ] {
        let c = 3;
        let mut host_run = |t: Tile| Ok(tile_out(t, c, scale));
        let mut gpu_run = |t: Tile| {
            let v = tile_out(t, c, scale);
            let (th, tw) = match scale {
                Scale::Up(k) => (t.h * k, t.w * k),
                Scale::Down(k) => (t.h / k, t.w / k),
            };
            Tensor::from_f32(&e.dev, [c, th, tw], &v)
        };
        let (want, got) = match scale {
            Scale::Up(_) => (
                tiles::decode_2d(h, w, tile, overlap, scale, c, &mut host_run).unwrap(),
                tiles::decode_2d_gpu(&e, h, w, tile, overlap, scale, c, &mut gpu_run, &mut quiet).unwrap(),
            ),
            Scale::Down(_) => (
                tiles::encode_2d(h, w, tile, overlap, scale, c, &mut host_run).unwrap(),
                tiles::encode_2d_gpu(&e, h, w, tile, overlap, scale, c, &mut gpu_run, &mut quiet).unwrap(),
            ),
        };
        let got = got.to_f32().unwrap();
        assert_eq!(want.len(), got.len());
        let differ = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "{h} x {w}, tiles of {tile}: {differ} values differ");
        // one pass
        let want = tiles::pass(h, w, (tile, tile), overlap, scale, c, &mut host_run).unwrap();
        let got = tiles::pass_gpu(&e, h, w, (tile, tile), overlap, scale, c, &mut gpu_run, &mut quiet)
            .unwrap()
            .to_f32()
            .unwrap();
        let differ = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differ, 0,
            "{h} x {w}, one pass of tiles of {tile}: {differ} values differ"
        );
    }
}

/// Progress reaches every tile, in order, and ends at the count.
#[test]
fn gpu_progress_counts_every_tile() {
    let Some(e) = engine() else { return };
    let mut seen = Vec::new();
    let mut run = |t: Tile| Tensor::from_f32(&e.dev, [1, t.h * 8, t.w * 8], &vec![1.0; t.h * t.w * 64]);
    tiles::decode_2d_gpu(&e, 64, 64, 16, 4, Scale::Up(8), 1, &mut run, &mut |d, of| {
        seen.push((d, of))
    })
    .unwrap();
    let of = tiles::count_2d(64, 64, 16, 4, true).unwrap();
    assert_eq!(seen, (1..=of).map(|d| (d, of)).collect::<Vec<_>>());
}
