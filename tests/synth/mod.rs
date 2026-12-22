#![allow(dead_code)]
//! Small checkpoints with random weights in the real files' layouts (tensor names and dtypes), for the synthetic
//! forward-pass tests: a .safetensors writer for any dtype, and linears in each of the weight formats the models read
//! (bf16; fp8 e4m3 with a scale; int8 convrot with its comfy_quant tag; NVFP4 with blocked e4m3 scales; the
//! language model's int8 and W4A8). Values are drawn so a layer's output is of the order of its input (scaled by
//! 1/sqrt(k)).

use crate::common::{Rng, fingerprint, pin};

/// A checkpoint's tensors: (name, dtype, shape, bytes), and its metadata.
#[derive(Default)]
pub struct St {
    pub t: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    pub meta: Vec<(String, String)>,
}

/// f32 to bf16, rounded to nearest even.
pub fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

impl St {
    pub fn raw(&mut self, name: impl Into<String>, dt: &'static str, shape: Vec<usize>, bytes: Vec<u8>) {
        self.t.push((name.into(), dt, shape, bytes));
    }

    pub fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, v: &[f32]) {
        self.raw(name, "F32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }

    pub fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, v: &[f32]) {
        self.raw(
            name,
            "BF16",
            shape,
            v.iter().flat_map(|x| bf16(*x).to_le_bytes()).collect(),
        );
    }

    /// Writes the file: tensors at 64-byte-aligned offsets; runs of zeros left as holes (a sparse file: a large
    /// embedding table of which a test reads a few rows costs no disk).
    pub fn write(&self, path: &std::path::Path) {
        use std::os::unix::fs::FileExt;
        let mut header = serde_json::Map::new();
        if !self.meta.is_empty() {
            let m: serde_json::Map<String, serde_json::Value> =
                self.meta.iter().map(|(k, v)| (k.clone(), v.clone().into())).collect();
            header.insert("__metadata__".into(), m.into());
        }
        let mut off = 0usize;
        let mut at = vec![];
        for (name, dt, shape, b) in &self.t {
            off = off.next_multiple_of(64);
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + b.len()]}),
            );
            at.push(off);
            off += b.len();
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !(h.len() + 8).is_multiple_of(64) {
            h.push(b' ');
        }
        let base = 8 + h.len();
        let f = std::fs::File::create(path).unwrap();
        f.set_len((base + off) as u64).unwrap();
        f.write_all_at(&(h.len() as u64).to_le_bytes(), 0).unwrap();
        f.write_all_at(&h, 8).unwrap();
        for ((_, _, _, b), o) in self.t.iter().zip(at) {
            for (i, c) in b.chunks(1 << 16).enumerate() {
                if c.iter().any(|x| *x != 0) {
                    f.write_all_at(c, (base + o + (i << 16)) as u64).unwrap();
                }
            }
        }
    }
}

/// A linear weight's format in a synthetic file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Bf16,
    /// bf16 values stored as F32 (Z-Image's int8 files keep their other weights so)
    F32,
    /// e4m3 with a per-tensor weight scale and an input scale
    Fp8,
    /// int8 rotated in groups of 256 (the int8_tensorwise convrot tag), a scale a row
    Int8,
    /// e2m1 values, blocked e4m3 scales per 16, a global scale and an input scale
    Nvfp4,
    /// the language model's int8 (a scale a row, no tag)
    LmInt8,
    /// the language model's W4A8: 4-bit codes into a 16-value codebook, e4m3 scales per 16, row scales
    W4a8,
}

/// A random e4m3 byte of magnitude 2^(lo - 7) .. 2^(hi - 6) (exponent field lo..=hi), either sign.
fn e4m3(r: &mut Rng, lo: u64, hi: u64, signed: bool) -> u8 {
    let x = r.next_u64();
    let e = lo + (x >> 8) % (hi - lo + 1);
    let s = if signed { (x & 1) << 7 } else { 0 };
    (s | (e << 3) | ((x >> 4) & 7)) as u8
}

/// Plain block scales [rows, sc] in cuBLAS's blocked layout [rows to 128, sc to 4].
fn to_blocked(s: &[u8], rows: usize, sc: usize) -> Vec<u8> {
    let (rb, cb) = (rows.div_ceil(128), sc.div_ceil(4));
    let mut out = vec![0u8; rb * cb * 512];
    for r in 0..rows {
        for c in 0..sc {
            let tile = (r / 128) * cb + c / 4;
            let (rr, cc) = (r % 128, c % 4);
            out[tile * 512 + (rr % 32) * 16 + (rr / 32) * 4 + cc] = s[r * sc + c];
        }
    }
    out
}

impl St {
    /// A random linear `pre` ([n, k], its `.weight` and its format's scales), its product about the size of its
    /// input; `input`: the activations' scale a native fp8 or NVFP4 product quantizes with.
    pub fn linear(&mut self, r: &mut Rng, pre: &str, n: usize, k: usize, f: Fmt, input: f32) {
        self.linear_scaled(r, pre, n, k, f, input, 1.0);
    }

    /// `linear` with a product `gain` times the usual.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_scaled(&mut self, r: &mut Rng, pre: &str, n: usize, k: usize, f: Fmt, input: f32, gain: f32) {
        let sd = gain / (k as f32).sqrt();
        let w = format!("{pre}.weight");
        match f {
            Fmt::Bf16 | Fmt::F32 => {
                let v: Vec<f32> = (0..n * k).map(|_| r.f32() * sd * 1.7).collect();
                if f == Fmt::Bf16 {
                    self.bf16(w, vec![n, k], &v)
                } else {
                    let v: Vec<f32> = v.iter().map(|x| f32::from_bits((bf16(*x) as u32) << 16)).collect();
                    self.f32(w, vec![n, k], &v)
                }
            }
            Fmt::Fp8 => {
                // (magnitudes 0.25 .. 3.75, rms about 1.3)
                let b = (0..n * k).map(|_| e4m3(r, 5, 8, true)).collect();
                self.raw(w, "F8_E4M3", vec![n, k], b);
                self.f32(format!("{pre}.weight_scale"), vec![], &[sd / 1.3]);
                self.f32(format!("{pre}.input_scale"), vec![], &[input]);
            }
            Fmt::Int8 | Fmt::LmInt8 => {
                let b = (0..n * k).map(|_| (r.i8().max(-127)) as u8).collect();
                self.raw(w, "I8", vec![n, k], b);
                let s: Vec<f32> = (0..n).map(|_| sd / 73.0 * (1.0 + 0.2 * r.f32())).collect();
                if f == Fmt::Int8 {
                    self.f32(format!("{pre}.weight_scale"), vec![n], &s);
                    let tag = br#"{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}"#;
                    self.raw(format!("{pre}.comfy_quant"), "U8", vec![tag.len()], tag.to_vec());
                } else {
                    self.f32(format!("{pre}.weight_scale"), vec![n, 1], &s);
                }
            }
            Fmt::Nvfp4 => {
                // (e2m1 values rms about 3.2, block scales 0.5 .. 3.75)
                let b = (0..n * k / 2).map(|_| r.next_u64() as u8).collect();
                self.raw(w, "U8", vec![n, k / 2], b);
                let sc = k / 16;
                let s: Vec<u8> = (0..n * sc).map(|_| e4m3(r, 6, 8, false)).collect();
                self.raw(
                    format!("{pre}.weight_scale"),
                    "F8_E4M3",
                    vec![n.next_multiple_of(128), sc.next_multiple_of(4)],
                    to_blocked(&s, n, sc),
                );
                self.f32(format!("{pre}.weight_scale_2"), vec![], &[sd / 3.2 / 1.6]);
                self.f32(format!("{pre}.input_scale"), vec![], &[input]);
            }
            Fmt::W4a8 => {
                let b = (0..n * k / 2).map(|_| r.next_u64() as u8).collect();
                self.raw(w, "I8", vec![n, k / 2], b);
                let s: Vec<u8> = (0..n * k / 16).map(|_| e4m3(r, 6, 8, false)).collect();
                self.raw(format!("{pre}.weight_s_rel"), "F8_E4M3", vec![n, k / 16], s);
                // (codes times the scale rounded to int8 levels: about 1.6 * 40)
                let rows: Vec<f32> = (0..n).map(|_| sd / 64.0 * (1.0 + 0.2 * r.f32())).collect();
                self.f32(format!("{pre}.weight_s_channel"), vec![n], &rows);
                let cb: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 6.0).collect();
                self.f32(format!("{pre}.weight_codebook"), vec![16], &cb);
            }
        }
    }

    /// A random tensor `name` of values about `mean` (spread `spread`), bf16 or (`wide`) F32.
    pub fn vec(&mut self, r: &mut Rng, name: impl Into<String>, shape: Vec<usize>, mean: f32, spread: f32, wide: bool) {
        let n = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| mean + spread * r.f32()).collect();
        if wide {
            self.f32(name, shape, &v)
        } else {
            self.bf16(name, shape, &v)
        }
    }
}

/// A file in the temp folder named for the test and the process, removed when dropped.
pub struct Tmp(pub std::path::PathBuf);

impl Tmp {
    pub fn new(what: &str, ext: &str) -> Tmp {
        Tmp(std::env::temp_dir().join(format!("pixelago-synth-{what}-{}.{ext}", std::process::id())))
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `common::pin`, or with PIXELAGO_SHOW set, the fingerprint printed (to record several at once) and not checked.
pub fn pin_or_show(what: &str, v: &[f32], want: &[f64], tol: f64) {
    if std::env::var_os("PIXELAGO_SHOW").is_some() {
        eprintln!("{what}: &{:?}", fingerprint(v));
        return;
    }
    pin(what, v, want, tol);
}

/// The bits of F32 values (to compare two passes exactly).
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
