//! The VAE decoder (the minimax_h3_image_vae_fp16 file): the latent is split into 256-pixel tiles with overlaps of at
//! least 64 pixels (split_tiles), every tile (16 x 16 latent tokens, 4 register tokens and a zero token: 261 rows) goes
//! through the 24-layer ViT decoder at once, and the decoded tiles are blended in a fixed order and finalized to 8-bit
//! RGB. The kernels and parameters are chosen so the pixels match the model's own decoder bit for bit.

use std::path::Path;

use crate::Engine;
use crate::error::{Result, ensure};
use crate::ops::{self, AttnOpts, Fx, OutLayout, Precision, bits, fx, gemm_f32_strided};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Convert, Residence, Residency, Weight};

use super::bk;

/// the layers run (at most; the file's, counted from layer 0)
const LAYERS: usize = 24;
/// the kernels' (fx_vqkv's: 16 heads of 64, rows of 3 x 1024)
const HEADS: usize = 16;
const DIM: usize = 1024;
const EPS: f32 = 1e-5;
pub(super) const TILE: usize = 256;
const OVERLAP_MIN: usize = 64;
const RATIO: usize = 16;
const ROWS_A_TILE: usize = 261;

/// The latent's mean (24) then its standard deviation (24), as float32 bits.
const LAT_STAT_BITS: [u32; 48] = [
    0x3f5babcf, 0xbf75edc2, 0x3f887810, 0xbf024ff5, 0xbe8ba6f6, 0xbfaf0b99, 0xbe82ba06, 0xbe89c445, 0xbf09a5aa,
    0xbd3e1821, 0x3f2a6dbe, 0x3e49a07d, 0xbf0bcaa4, 0xbece9c09, 0xbe7283a1, 0x3e84c0f1, 0xbe9a492a, 0x3e586a09,
    0xbf8f729a, 0x3eb7651e, 0xbd2d0fd8, 0x3e855e07, 0x3e6a20d9, 0x3f34a269, 0x3f9c76dd, 0x3fa36bc5, 0x3fd7725c,
    0x3fe0a20e, 0x3fc824c1, 0x400c6cd9, 0x3f771ece, 0x3f874b67, 0x3f5789f7, 0x3f45e305, 0x3ff2a2d1, 0x3f72643a,
    0x3f4cb7e4, 0x3ee657da, 0x3f3840e1, 0x3f3191b1, 0x403d8295, 0x40313e2d, 0x40432cf3, 0x4006f6ab, 0x4051adb1,
    0x404a6a43, 0x40120711, 0x402737dc,
];
/// ImageNet's mean and std, the pixels' statistics.
pub(super) const IMG_STAT: [f32; 6] = [0.485, 0.456, 0.406, 0.229, 0.224, 0.225];

/// The per-layer small tensors in P, for an MLP of width ff: (tag, cells, suffix after
/// "decoder.transformer_blocks.<b>.").
fn small(ff: usize) -> [(&'static str, usize, &'static str); 8] {
    [
        ("n1", DIM, "norm1.weight"),
        ("n2", DIM, "norm2.weight"),
        ("s1", DIM, "scale1"),
        ("s2", DIM, "scale2"),
        ("bqkv", 3 * DIM, "attn.to_qkv.bias"),
        ("bout", DIM, "attn.to_out.bias"),
        ("bw1", 2 * ff, "ff.w1.bias"),
        ("bw2", DIM, "ff.w2.bias"),
    ]
}
const LIN: [&str; 4] = ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"];

fn small_offset(ff: usize, tag: &str) -> usize {
    let mut o = 0;
    for (t, n, _) in small(ff) {
        if t == tag {
            return o;
        }
        o += n;
    }
    unreachable!()
}

fn layer_size(ff: usize) -> usize {
    small(ff).iter().map(|(_, n, _)| n).sum()
}

/// RoPE's 8 inverse frequencies, computed in float32: 1 / 100^(i / 8).
pub fn inv_freq() -> [f32; 8] {
    let mut f = [0f32; 8];
    for (i, v) in f.iter_mut().enumerate() {
        *v = 1.0f32 / crate::fma::powf32(100.0, i as f32 * 0.125);
    }
    f
}

/// The tiling over n pixels: tile starts and the overlaps between consecutive tiles.
pub fn split_tiles(n: usize) -> (Vec<usize>, Vec<usize>) {
    if TILE >= n {
        return (vec![0], vec![]);
    }
    let mut count = n.div_ceil(TILE);
    let (mut ov, rem) = loop {
        let ov = vec![OVERLAP_MIN; count - 1];
        let rem = (TILE * count) as i64 - ov.iter().sum::<usize>() as i64 - n as i64;
        if rem < 0 {
            count += 1;
        } else {
            break (ov, rem as usize);
        }
    };
    for i in 0..rem / RATIO {
        ov[i % (count - 1)] += RATIO;
    }
    let mut st = vec![0];
    for o in &ov {
        st.push(st.last().unwrap() + TILE - o);
    }
    (st, ov)
}

/// Whether a pixel lies under three tiles of a side's plan (its starts): fx_vblend blends two at most, so such a plan
/// would lose the first tile's share (sides of 464, 480 and 496 pixels; the graph's multiples of 256 never do).
pub fn three_deep(starts: &[usize]) -> bool {
    starts.windows(3).any(|s| s[0] + TILE > s[2])
}

pub struct Vae {
    /// parked or loaded; streamed or resident
    res: Residence,
    /// the MLP's width (the real model's FF)
    ff: usize,
    weights: Vec<[Weight; 4]>,
    p: Tensor,
    pq_w: Tensor,
    pq_b: Tensor,
    xe_w: Tensor,
    xe_b: Tensor,
    reg: Tensor,
    no_w: Tensor,
    no_b: Tensor,
    po_w: Tensor,
    po_b: Tensor,
    lat_stat: Tensor,
    img_stat: Tensor,
    invf: Tensor,
}

fn upload(e: &Engine, ck: &Checkpoint, name: &str, n: usize) -> Result<Tensor> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Tensor::from_f32(&e.dev, [n], &v)
}

fn u32_tensor(e: &Engine, v: &[u32], cells: usize) -> Result<Tensor> {
    let mut b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    b.resize(cells.max(v.len()) * 4, 0);
    Tensor::from_bytes(&e.dev, DType::I32, [b.len() / 4], &b)
}

impl Vae {
    pub fn load(e: &Engine, path: impl AsRef<Path>) -> Result<Vae> {
        Vae::load_as(e, path, Residency::Load)
    }

    /// `load`, or with `Residency::Park` the weights parked: then `decode` streams them (fetches all under the
    /// store's budget, drops each layer's after the layer) unless `make_resident` put them on the GPU.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Vae> {
        let ck = Checkpoint::open(path)?;
        // the layers (the real model's 24) and the MLP's width (its 4096) from the file; the width is the kernels'
        let layers = (0..LAYERS)
            .take_while(|b| {
                ck.tensors
                    .contains_key(&format!("decoder.transformer_blocks.{b}.attn.to_qkv.weight"))
            })
            .count();
        let s = &ck.get("decoder.transformer_blocks.0.ff.w2.weight")?.shape;
        ensure!(
            s.len() == 2 && s[0] == DIM,
            "decoder.transformer_blocks.0.ff.w2.weight is {s:?}, expected [{DIM}, ff]"
        );
        let ff = s[1];
        let mut weights = Vec::new();
        for b in 0..layers {
            let ws: Vec<Weight> = LIN
                .iter()
                .map(|l| {
                    e.weights.add(
                        res,
                        &ck,
                        &format!("decoder.transformer_blocks.{b}.{l}.weight"),
                        Convert::F16ToF32,
                    )
                })
                .collect::<Result<_>>()?;
            weights.push(ws.try_into().unwrap());
        }
        let pl = layer_size(ff);
        let mut p = vec![0f32; layers * pl];
        for b in 0..layers {
            for (tag, n, suffix) in small(ff) {
                let v = ck.read_f32(&format!("decoder.transformer_blocks.{b}.{suffix}"))?;
                ensure!(
                    v.len() == n,
                    "decoder.transformer_blocks.{b}.{suffix}: {} values, expected {n}",
                    v.len()
                );
                let o = b * pl + small_offset(ff, tag);
                p[o..o + n].copy_from_slice(&v);
            }
        }
        let dev = &e.dev;
        let lat_stat: Vec<f32> = LAT_STAT_BITS.iter().map(|b| f32::from_bits(*b)).collect();
        Ok(Vae {
            res: Residence::new(res),
            ff,
            weights,
            p: Tensor::from_f32(dev, [p.len()], &p)?,
            pq_w: upload(e, &ck, "post_quant_conv.weight", 576)?,
            pq_b: upload(e, &ck, "post_quant_conv.bias", 24)?,
            xe_w: upload(e, &ck, "decoder.x_embedder.weight", 24 * DIM)?,
            xe_b: upload(e, &ck, "decoder.x_embedder.bias", DIM)?,
            reg: upload(e, &ck, "decoder.register_tokens", 4 * DIM)?,
            no_w: upload(e, &ck, "decoder.norm_out.weight", DIM)?,
            no_b: upload(e, &ck, "decoder.norm_out.bias", DIM)?,
            po_w: upload(e, &ck, "decoder.proj_out.weight", 768 * DIM)?,
            po_b: upload(e, &ck, "decoder.proj_out.bias", 768)?,
            lat_stat: Tensor::from_f32(dev, [48], &lat_stat)?,
            img_stat: Tensor::from_f32(dev, [6], &IMG_STAT)?,
            invf: Tensor::from_f32(dev, [8], &inv_freq())?,
        })
    }

    /// Decodes a [24, L, L] latent into an (L * 16) x (L * 16) RGB image: its bytes, interleaved, rows top to bottom.
    pub fn decode(&self, e: &Engine, lat: &Tensor) -> Result<(Vec<u8>, u32, u32)> {
        let (fin, w, h) = self.decode_planes(e, lat)?;
        let rgb = Tensor::alloc(&e.dev, DType::I8, [fin.shape.numel()])?;
        bk::rgb8(e, &fin, &rgb, w, h)?;
        Ok((rgb.to_bytes()?, w, h))
    }

    /// `decode` before its 8-bit conversion: the finalized pixels in [0, 1] as floats, planar (the red plane, then
    /// green, then blue, each rows top to bottom), and the width and height. `decode`'s bytes are these, scaled by 255
    /// and truncated.
    pub fn decode_f32(&self, e: &Engine, lat: &Tensor) -> Result<(Vec<f32>, u32, u32)> {
        let (fin, w, h) = self.decode_planes(e, lat)?;
        Ok((fin.to_f32()?, w, h))
    }

    /// The decoder's passes up to the finalized float planes ([3 * h * w] on the GPU), and the width and height.
    fn decode_planes(&self, e: &Engine, lat: &Tensor) -> Result<(Tensor, u32, u32)> {
        let [ch, l, l2] = lat.shape.dims3("latent")?;
        ensure!(ch == 24 && l == l2, "latent is {:?}, expected [24, L, L]", lat.shape);
        let _pass = self
            .res
            .stream(&e.weights, self.weights.iter().flatten().cloned().collect())?;
        let stream = _pass.is_some();
        let dev = &e.dev;
        let (h, w) = (l * RATIO, l * RATIO);
        let (ys, yo) = split_tiles(h);
        let (xs, xo) = split_tiles(w);
        ensure!(
            !three_deep(&ys) && !three_deep(&xs),
            "the decoder's tiles for {w} x {h} would overlap three deep; the blend takes two"
        );
        let (ny, nx) = (ys.len(), xs.len());
        let nt = ny * nx;
        let r = nt * ROWS_A_TILE;
        let ru = r as u32;
        // the tile plan as the kernels take it: starts in latent cells; each canvas row's band parity; the blend plan
        let to_cells = |v: &[usize]| v.iter().map(|x| (x / RATIO) as u32).collect::<Vec<_>>();
        let ys_t = u32_tensor(e, &to_cells(&ys), 0)?;
        let xs_t = u32_tensor(e, &to_cells(&xs), 0)?;
        let mut band = vec![0u32; h];
        for (i, y) in ys.iter().enumerate() {
            for b in band.iter_mut().skip(*y) {
                *b = (i % 2) as u32;
            }
        }
        let band_t = u32_tensor(e, &band, 0)?;
        let mut bplan = vec![ny as u32, nx as u32];
        for v in [&ys, &xs, &yo, &xo] {
            bplan.extend(v.iter().map(|x| *x as u32));
        }
        let bplan_t = u32_tensor(e, &bplan, 64)?;

        // embedding: gather and normalize each tile's latent tokens, post_quant_conv, x_embedder, pack with registers
        let g = Tensor::alloc(dev, DType::F32, [nt * 256, 24])?;
        bk::gather(
            e,
            lat,
            &self.lat_stat,
            &ys_t,
            &xs_t,
            &g,
            l as u32,
            l as u32,
            nx as u32,
            (nt * 256) as u32,
        )?;
        let c24 = Tensor::alloc(dev, DType::F32, [nt * 256, 24])?;
        gemm_f32_strided(
            e,
            true,
            false,
            24,
            nt * 256,
            24,
            (&self.pq_w, 24, 0, 0),
            (&g, 24, 0, 0),
            (&c24, 24, 0, 0),
            1,
            false,
        )?;
        let g2 = Tensor::alloc(dev, DType::F32, [nt * 256, 24])?;
        bk::bias(e, &c24, &self.pq_b, &g2, 24, 0, (nt * 256) as u32)?;
        let cd = Tensor::alloc(dev, DType::F32, [nt * 256, DIM])?;
        gemm_f32_strided(
            e,
            true,
            false,
            DIM,
            nt * 256,
            24,
            (&self.xe_w, 24, 0, 0),
            (&g2, 24, 0, 0),
            (&cd, DIM, 0, 0),
            1,
            false,
        )?;
        let emb = Tensor::alloc(dev, DType::F32, [nt * 256, DIM])?;
        bk::bias(e, &cd, &self.xe_b, &emb, DIM as u32, 0, (nt * 256) as u32)?;
        let hs = Tensor::alloc(dev, DType::F32, [r, DIM])?;
        bk::pack(e, &emb, &self.reg, &hs, DIM as u32, ru)?;
        drop((g, c24, g2, cd, emb));

        // the 24 layers
        let eb = bits(EPS);
        let ff = self.ff;
        let pl = layer_size(ff);
        let p = &self.p;
        // the MLP's activations, and the rows of DIM before and after it (the real model's are 4 * DIM wide)
        let act = Tensor::alloc(dev, DType::F32, [r, ff.max(DIM)])?;
        let a_d = act.prefix([r, DIM])?;
        let a_ff = act.prefix([r, ff])?;
        let qh = Tensor::alloc(dev, DType::F32, [nt * HEADS, ROWS_A_TILE, 64])?;
        let kh = Tensor::alloc(dev, DType::F32, [nt * HEADS, ROWS_A_TILE, 64])?;
        let vh = Tensor::alloc(dev, DType::F32, [nt * HEADS, ROWS_A_TILE, 64])?;
        let layout = OutLayout {
            row_stride: DIM,
            col_offset: 0,
            heads_per_group: HEADS,
            group_stride: ROWS_A_TILE * DIM,
        };
        let attn = AttnOpts {
            scale: 0.125,
            kv_group: 1,
            causal: false,
            int8: false,
            int8_pv: false,
            keys: None,
        };
        for (b, wt) in self.weights.iter().enumerate() {
            let lo = |tag: &str| (b * pl + small_offset(ff, tag)) as u32;
            fx(
                e,
                Fx::Vnorm,
                [Some(&hs), Some(p), Some(&a_d), None, None, None],
                ru,
                &[DIM as u32, eb, lo("n1")],
            )?;
            let c = ops::matmul(e, &a_d, &wt[0], Precision::F32)?;
            fx(
                e,
                Fx::Vqkv,
                [Some(&c), Some(p), Some(&self.invf), Some(&qh), Some(&kh), Some(&vh)],
                ru,
                &[eb, lo("bqkv"), ROWS_A_TILE as u32, HEADS as u32, 0],
            )?;
            ops::attention_into(e, &qh, &kh, &vh, &a_d, layout, attn)?;
            let c = ops::matmul(e, &a_d, &wt[1], Precision::F32)?;
            fx(
                e,
                Fx::Bresn,
                [Some(&hs), Some(&c), Some(p), Some(&a_d), None, None],
                ru,
                &[DIM as u32, eb, lo("bout"), lo("s1"), lo("n2"), 1],
            )?;
            let c = ops::matmul(e, &a_d, &wt[2], Precision::F32)?;
            fx(
                e,
                Fx::Bsw,
                [Some(&c), Some(p), Some(&act), None, None, None],
                ru,
                &[ff as u32, lo("bw1")],
            )?;
            let c = ops::matmul(e, &a_ff, &wt[3], Precision::F32)?;
            fx(
                e,
                Fx::Bresn,
                [Some(&hs), Some(&c), Some(p), Some(&a_d), None, None],
                ru,
                &[DIM as u32, eb, lo("bw2"), lo("s2"), 0, 0],
            )?;
            if stream {
                for w in wt {
                    e.weights.drop_gpu(w)?;
                }
            }
        }
        drop((qh, kh, vh));

        // the output projection, unpatchified into tiles, blended, finalized to bytes
        bk::layernorm(e, &hs, &self.no_w, &self.no_b, &a_d, DIM as u32, EPS, ru)?;
        let c768 = Tensor::alloc(dev, DType::F32, [r, 768])?;
        gemm_f32_strided(
            e,
            true,
            false,
            768,
            r,
            DIM,
            (&self.po_w, DIM, 0, 0),
            (&a_d, DIM, 0, 0),
            (&c768, 768, 0, 0),
            1,
            false,
        )?;
        let out = Tensor::alloc(dev, DType::F32, [r, 768])?;
        bk::bias(e, &c768, &self.po_b, &out, 768, 0, ru)?;
        drop((act, c768));
        let dt = Tensor::alloc(dev, DType::F32, [nt * 196_608])?;
        bk::unpatch(e, &out, &dt, (nt * 196_608) as u32)?;
        let b0 = Tensor::zeros(dev, DType::F32, [3 * h * w])?;
        let b1 = Tensor::zeros(dev, DType::F32, [3 * h * w])?;
        fx(
            e,
            Fx::Vblend,
            [Some(&dt), Some(&b0), Some(&b1), Some(&bplan_t), None, None],
            (3 * h) as u32,
            &[w as u32, h as u32],
        )?;
        let fin = Tensor::alloc(dev, DType::F32, [3 * h * w])?;
        bk::finalize(e, &b0, &b1, &band_t, &self.img_stat, &fin, w as u32, h as u32)?;
        Ok((fin, w as u32, h as u32))
    }

    /// Puts a parked model's weights on the GPU until `evict` (a no-op if they are there).
    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res
            .make_resident(&e.weights, self.weights.iter().flatten().cloned())
            .map(|_| ())
    }

    /// Takes a resident parked model's weights off the GPU (a no-op if they are not there).
    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    pub fn free(self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights)?;
        for ws in &self.weights {
            for w in ws {
                e.weights.free(w.clone())?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What fx_vblend and the gather assume of the tile plan, which they cannot check on the GPU, for every side the
    /// graph accepts and twice the largest (multiples of 256 up to 8192): the tiles start on latent cells, cover the
    /// side end to end, each pixel lies inside every tile it is read from (the kernel indexes a tile's 256 x 256
    /// block by y - start), and no pixel lies under three tiles (the kernel blends two at most).
    #[test]
    fn the_tile_plan_keeps_every_read_inside_its_tile() {
        for n in (TILE..=8192).step_by(TILE) {
            let (st, ov) = split_tiles(n);
            assert_eq!(st[0], 0, "n {n}");
            assert_eq!(ov.len() + 1, st.len(), "n {n}");
            assert!(!three_deep(&st), "n {n}: three tiles deep");
            if n <= TILE {
                assert_eq!(st.len(), 1, "n {n}");
                continue;
            }
            assert_eq!(*st.last().unwrap() + TILE, n, "n {n}: the last tile ends at the edge");
            for (i, s) in st.iter().enumerate() {
                assert_eq!(s % RATIO, 0, "n {n}: tile {i} starts between latent cells");
            }
            for (i, o) in ov.iter().enumerate() {
                assert!(*o >= OVERLAP_MIN && *o < TILE, "n {n}: overlap {i} is {o}");
                assert_eq!(
                    st[i] + TILE - o,
                    st[i + 1],
                    "n {n}: overlap {i} disagrees with the starts"
                );
            }
            // pixel by pixel, as the kernel walks it: the last tile starting at or before y, and the one before it
            // inside their overlap
            for y in 0..n {
                let i = st.iter().rposition(|s| *s <= y).unwrap();
                assert!(y - st[i] < TILE, "n {n}: pixel {y} past tile {i}");
                if i > 0 && y - st[i] < ov[i - 1] {
                    assert!(y - st[i - 1] < TILE, "n {n}: pixel {y} past tile {}", i - 1);
                }
            }
        }
    }

    /// The sides whose plan the decoder refuses: exactly those three tiles cover somewhere, from one latent cell to
    /// 8192 pixels.
    #[test]
    fn only_464_480_and_496_pixel_sides_overlap_three_deep() {
        let deep: Vec<usize> = (1..=8192 / RATIO)
            .map(|l| l * RATIO)
            .filter(|n| three_deep(&split_tiles(*n).0))
            .collect();
        assert_eq!(deep, [464, 480, 496]);
    }
}
