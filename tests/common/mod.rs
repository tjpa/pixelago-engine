#![allow(dead_code)]
//! Test helpers: a seeded generator and error measures. References are computed in f64 on the CPU.

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// uniform in [-1, 1)
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn i8(&mut self) -> i8 {
        (self.next_u64() >> 56) as u8 as i8
    }
    pub fn vec_f32(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

/// ||got - want|| / ||want||
pub fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0.0, 0.0);
    for (g, w) in got.iter().zip(want) {
        num += (*g as f64 - w).powi(2);
        den += w * w;
    }
    (num / den.max(1e-300)).sqrt()
}

/// the largest |got - want| / (|want| + floor)
pub fn max_rel(got: &[f32], want: &[f64], floor: f64) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - w).abs() / (w.abs() + floor))
        .fold(0.0, f64::max)
}

/// The GPU's engine. With no CUDA GPU the test fails (a pass means it ran), unless `PIXELAGO_NO_GPU` says this
/// machine has none: then None, said on stderr (pixelago_engine::testing).
pub fn engine() -> Option<pixelago_engine::Engine> {
    pixelago_engine::testing::engine()
}

/// Whether the GPU is compute capability `major.minor` or newer (sm_89 is 89); said on stderr when not, for a test
/// that then skips.
#[allow(dead_code)]
pub fn sm_at_least(e: &pixelago_engine::Engine, want: u32, what: &str) -> bool {
    let sm = e.dev.arch().trim_start_matches("sm_").parse::<u32>().unwrap_or(0);
    if sm < want {
        eprintln!("skipped: {what} needs sm_{want} or newer, this GPU is sm_{sm}");
    }
    sm >= want
}

/// A tensor's fingerprint, to pin a forward pass's output to a recorded value: its length, mean, mean |x| and RMS,
/// and the values at 8 spread positions.
pub fn fingerprint(v: &[f32]) -> Vec<f64> {
    let n = v.len().max(1) as f64;
    let mut f = vec![
        v.len() as f64,
        v.iter().map(|x| *x as f64).sum::<f64>() / n,
        v.iter().map(|x| x.abs() as f64).sum::<f64>() / n,
        (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / n).sqrt(),
    ];
    f.extend((0..8).map(|k| v.get(k * v.len() / 8 + v.len() / 16).copied().unwrap_or(0.0) as f64));
    f
}

/// Checks `v`'s fingerprint against `want` (recorded from an earlier run of the same code): each figure within `tol` of
/// the recorded RMS (so a value near zero is not held to a relative bound), the length exactly. A change to the
/// arithmetic moves the figures far past such a bound; another GPU's rounding does not. With `want` empty, or with
/// PIXELAGO_RECORD set, it prints the fingerprint to record and fails.
pub fn pin(what: &str, v: &[f32], want: &[f64], tol: f64) {
    let got = fingerprint(v);
    assert!(v.iter().all(|x| x.is_finite()), "{what}: not finite");
    if want.is_empty() || std::env::var_os("PIXELAGO_RECORD").is_some() {
        panic!("{what}: record this fingerprint: &{got:?}");
    }
    assert_eq!(got[0], want[0], "{what}: length {} (recorded {})", got[0], want[0]);
    let scale = want[3].max(1e-30);
    for (i, (g, w)) in got.iter().zip(want).enumerate().skip(1) {
        assert!(
            (g - w).abs() <= tol * scale,
            "{what}: figure {i} is {g}, recorded {w} (tolerance {tol} of the RMS {scale}); all: {got:?}"
        );
    }
}

/// A copy of the .safetensors file `src` at `dst` in which the tensor `name` has `shape` (its values cut short, or
/// zeros added): a file whose tensor is not the size its model reads it at, as a header that is consistent with its
/// bytes (so it opens) but not with the model.
#[allow(dead_code)]
pub fn resized(src: &std::path::Path, dst: &std::path::Path, name: &str, shape: &[usize]) {
    let file = std::fs::read(src).unwrap();
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&file[8..8 + n]).unwrap();
    let data = &file[8 + n..];
    let mut out = Vec::new();
    let mut found = false;
    for (k, v) in header.iter_mut().filter(|(k, _)| *k != "__metadata__") {
        let (b, e) = (
            v["data_offsets"][0].as_u64().unwrap() as usize,
            v["data_offsets"][1].as_u64().unwrap() as usize,
        );
        let mut bytes = data[b..e].to_vec();
        if k == name {
            found = true;
            let old: usize = v["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .product();
            bytes.resize(bytes.len() / old.max(1) * shape.iter().product::<usize>(), 0);
            v["shape"] = serde_json::json!(shape);
        }
        // (aligned as the engine's own writers leave them)
        out.resize(out.len().next_multiple_of(64), 0);
        v["data_offsets"] = serde_json::json!([out.len(), out.len() + bytes.len()]);
        out.extend(bytes);
    }
    assert!(found, "no tensor {name} in {}", src.display());
    let mut h = serde_json::to_vec(&header).unwrap();
    while !(h.len() + 8).is_multiple_of(64) {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend(h);
    bytes.extend(out);
    std::fs::write(dst, bytes).unwrap();
}

/// The 256-point Hadamard matrix the int8 convrot kernels rotate by (kernels/fx_kernels.cu `hadamard`): its radix-4
/// passes applied to each unit vector; h[c * 256 + i] = (H e_i)[c].
#[allow(dead_code)]
pub fn hadamard256() -> Vec<f32> {
    let mut h = vec![0f32; 256 * 256];
    for i in 0..256 {
        let mut row = [0f32; 256];
        row[i] = 1.0;
        for st in 0..4 {
            let stride = 1 << (2 * st);
            for g in 0..64 {
                let (low, high) = (g % stride, g / stride);
                let b = high * stride * 4 + low;
                let (a0, a1, a2, a3) = (row[b], row[b + stride], row[b + 2 * stride], row[b + 3 * stride]);
                row[b] = a0 + a1 + a2 - a3;
                row[b + stride] = a0 + a1 - a2 + a3;
                row[b + 2 * stride] = a0 - a1 + a2 + a3;
                row[b + 3 * stride] = a1 + a2 + a3 - a0;
            }
        }
        for (c, v) in row.iter().enumerate() {
            h[c * 256 + i] = v * 0.0625;
        }
    }
    h
}

/// `src` with each int8 convrot linear `pre` that `pick` chooses rewritten in bf16 as the same linear: the int8
/// weight times its row scales, out of the rotated basis (W = s q H, H the rotation of each 256-wide chunk), rounded
/// to bf16; its scale and format tag dropped. The rest as it is.
#[allow(dead_code)]
pub fn int8_as_bf16(src: &std::path::Path, dst: &std::path::Path, pick: impl Fn(&str) -> bool) {
    let file = std::fs::read(src).unwrap();
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&file[8..8 + n]).unwrap();
    let data = &file[8 + n..];
    let bytes_of = |k: &str| {
        let v = &header[k];
        let (b, e) = (
            v["data_offsets"][0].as_u64().unwrap() as usize,
            v["data_offsets"][1].as_u64().unwrap() as usize,
        );
        &data[b..e]
    };
    let chosen: Vec<String> = header
        .iter()
        .filter_map(|(k, v)| {
            let pre = k.strip_suffix(".weight")?;
            (v["dtype"] == "I8" && header.contains_key(&format!("{pre}.weight_scale")) && pick(pre))
                .then(|| pre.to_string())
        })
        .collect();
    let h = hadamard256();
    let mut out_h = serde_json::Map::new();
    let mut out = Vec::new();
    for (k, v) in header.iter().filter(|(k, _)| *k != "__metadata__") {
        let dropped = chosen
            .iter()
            .any(|p| *k == format!("{p}.weight_scale") || *k == format!("{p}.comfy_quant"));
        if dropped {
            continue;
        }
        let mut v = v.clone();
        let bytes: Vec<u8> = match k.strip_suffix(".weight").filter(|p| chosen.iter().any(|c| c == p)) {
            Some(pre) => {
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect();
                let (rows, k_in) = (shape[0], shape[1]);
                let q = bytes_of(k);
                let sb = bytes_of(&format!("{pre}.weight_scale"));
                let sc: Vec<f32> = sb
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut w = Vec::with_capacity(rows * k_in * 2);
                for j in 0..rows {
                    for c0 in (0..k_in).step_by(256) {
                        for i in 0..256 {
                            let mut acc = 0f64;
                            for c in 0..256 {
                                acc += (q[j * k_in + c0 + c] as i8) as f64 * h[c * 256 + i] as f64;
                            }
                            w.extend(half::bf16::from_f64(acc * sc[j] as f64).to_le_bytes());
                        }
                    }
                }
                v["dtype"] = serde_json::json!("BF16");
                w
            }
            None => bytes_of(k).to_vec(),
        };
        out.resize(out.len().next_multiple_of(64), 0);
        v["data_offsets"] = serde_json::json!([out.len(), out.len() + bytes.len()]);
        out.extend(bytes);
        out_h.insert(k.clone(), v);
    }
    let mut hb = serde_json::to_vec(&out_h).unwrap();
    while !(hb.len() + 8).is_multiple_of(64) {
        hb.push(b' ');
    }
    let mut bytes = (hb.len() as u64).to_le_bytes().to_vec();
    bytes.extend(hb);
    bytes.extend(out);
    std::fs::write(dst, bytes).unwrap();
}

/// `src` with the linear `pre`'s format tag (`<pre>.comfy_quant`) replaced by `json`: a file whose linear says it is
/// in another format.
#[allow(dead_code)]
pub fn retagged(src: &std::path::Path, dst: &std::path::Path, pre: &str, json: &str) {
    let file = std::fs::read(src).unwrap();
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&file[8..8 + n]).unwrap();
    let data = &file[8 + n..];
    let tag = format!("{pre}.comfy_quant");
    assert!(header.contains_key(&tag), "no {tag} in {}", src.display());
    let mut out = Vec::new();
    for (k, v) in header.iter_mut().filter(|(k, _)| *k != "__metadata__") {
        let (b, e) = (
            v["data_offsets"][0].as_u64().unwrap() as usize,
            v["data_offsets"][1].as_u64().unwrap() as usize,
        );
        let bytes = if *k == tag {
            v["shape"] = serde_json::json!([json.len()]);
            json.as_bytes().to_vec()
        } else {
            data[b..e].to_vec()
        };
        out.resize(out.len().next_multiple_of(64), 0);
        v["data_offsets"] = serde_json::json!([out.len(), out.len() + bytes.len()]);
        out.extend(bytes);
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !(h.len() + 8).is_multiple_of(64) {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend(h);
    bytes.extend(out);
    std::fs::write(dst, bytes).unwrap();
}

/// What loading the file `src` says once its tensor `name` has `shape` instead (`load`: the model's loader; its error,
/// or None if it loaded all the same).
#[allow(dead_code)]
pub fn refusal<T>(
    src: &std::path::Path,
    name: &str,
    shape: &[usize],
    load: impl Fn(&std::path::Path) -> pixelago_engine::Result<T>,
) -> Option<String> {
    let dst = src.with_extension(format!("wrong-{}.safetensors", name.replace('/', "-")));
    resized(src, &dst, name, shape);
    let r = load(&dst).err().map(|e| e.to_string());
    std::fs::remove_file(&dst).unwrap();
    r
}
