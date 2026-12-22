//! A release against its authors' own code (a recording of the original release; the engine
//! reading checkpoints converted from that release), for any image family behind `Family`:
//! - the prompt's tokens and the text encoder's output;
//! - each transformer call from the recorded inputs, against the recorded output (and the denoised latent), once on
//!   the recorded conditioning and once on the engine's own (the whole pipeline: RULES.md's bar);
//! - the whole run from the recorded noise, each step's latent against the recorded one;
//! - the decoded picture in dB against the recorded one (8-bit).
//!
//! Usage: release_check <family> <files...> <dump dir> [--png <out.png>] [--json <out.json>] [--stream-dit]
//!   --stream-dit: the transformer's weights parked in host memory and streamed each call (one larger than the GPU)
//!   minimax_h3_image: <dit.safetensors> <text encoder.safetensors> <vae.safetensors> <tokenizer.json>
//!
//! The report is printed as it goes and, with --json, written as one object:
//! tokens_identical, text_encoder, calls [{sigma, error, denoised, error_own}], mean_call, mean_call_own,
//! steps, sampling_seconds, picture_db.
use std::time::Instant;

use pixelago_engine::models::minimax::sampler::{SIGMAS, Sampler, f32_lit};
use pixelago_engine::models::minimax::te::TextEncoder;
use pixelago_engine::models::minimax::vae::Vae;
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor, png};
use serde_json::{Value, json};

/// The check's own errors (the engine's, I/O, JSON, and its messages), boxed.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

macro_rules! bail {
    ($($t:tt)*) => {
        return Err(format!($($t)*).into())
    };
}

/// A dump: its manifest and its tensors (raw little-endian f32, row-major in the manifest's shapes).
struct Dump {
    dir: String,
    m: Value,
}

impl Dump {
    fn open(dir: &str) -> Result<Dump> {
        let text = std::fs::read_to_string(format!("{dir}/manifest.json")).map_err(|e| format!("{dir}: {e}"))?;
        Ok(Dump {
            dir: dir.into(),
            m: serde_json::from_str(&text)?,
        })
    }

    fn read(&self, name: &str) -> Result<Vec<f32>> {
        let p = format!("{}/{name}.f32", self.dir);
        let b = std::fs::read(&p).map_err(|e| format!("{p}: {e}"))?;
        Ok(b.chunks(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let s = self.m["tensors"][name]
            .as_array()
            .ok_or_else(|| format!("no {name} in the dump"))?;
        Ok(s.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
    }

    fn tokens(&self) -> Vec<u32> {
        self.m["tokens"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect())
            .unwrap_or_default()
    }
}

/// The relative L2 error of `got` against `want`.
fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

/// One transformer call: the engine's output and the recorded one, the call's input and sigma, as flat rows in the
/// recording's layout (so `rel` compares them and the denoised latent is x + sign * sigma * out).
struct Call {
    out: Vec<f32>,
    want: Vec<f32>,
    x: Vec<f32>,
    sigma: f32,
}

/// What a family gives the check. The family owns its conditioning: `encode` keeps it (the engine's), and `call`
/// runs on it (`own`) or on the recorded one.
trait Family {
    /// The prompt's tokens from the dump's prompt (the engine's tokenizer).
    fn tokens(&self, d: &Dump) -> Result<Vec<u32>>;
    /// The text encoder on the tokens; answers its output, flat, in the recording's cond layout.
    fn encode(&mut self, e: &Engine, d: &Dump, ids: &[u32]) -> Result<Vec<f32>>;
    /// Loads the transformer (after the text encoder is freed).
    fn load(&mut self, e: &Engine, d: &Dump) -> Result<()>;
    /// How many calls the recording has.
    fn calls(&self, d: &Dump) -> Result<usize>;
    /// Call `i` from the recorded input, on the engine's own conditioning or the recorded one.
    fn call(&self, e: &Engine, d: &Dump, i: usize, own: bool) -> Result<Call>;
    /// The denoised latent's sign: x + sign * sigma * out.
    fn sign(&self) -> f32;
    /// The whole run from the recorded noise on the engine's own conditioning; `step(k, latent)` after each step,
    /// the latent in the recording's step layout. Frees the transformer.
    fn sample(&mut self, e: &Engine, d: &Dump, step: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()>;
    /// The recorded latent after step k (0-based), in the layout `sample` gives the engine's.
    fn want_step(&self, d: &Dump, k: usize) -> Result<Vec<f32>>;
    /// The final latent decoded: 8-bit RGB, width, height.
    fn decode(&mut self, e: &Engine, d: &Dump) -> Result<(Vec<u8>, u32, u32)>;
}

/// MiniMax-H3-Image: the int8 Qwen3-VL text encoder, the PDD transformer on its six fixed sigmas, the f16 VAE.
struct MiniMax {
    files: [String; 4], // dit, te, vae, tokenizer
    tk: tokenizers::Tokenizer,
    cond: Option<Tensor>,
    txt: Option<Tensor>,
    ref_txt: Option<Tensor>,
    dit: Option<Sampler>,
    lat: Option<Tensor>,
}

impl MiniMax {
    fn new(args: &[String]) -> Result<MiniMax> {
        if args.len() != 4 {
            bail!("minimax_h3_image takes <dit> <text encoder> <vae> <tokenizer.json>");
        }
        let tk = tokenizers::Tokenizer::from_file(&args[3]).map_err(|e| format!("{}: {e}", args[3]))?;
        Ok(MiniMax {
            files: [args[0].clone(), args[1].clone(), args[2].clone(), args[3].clone()],
            tk,
            cond: None,
            txt: None,
            ref_txt: None,
            dit: None,
            lat: None,
        })
    }

    fn side(d: &Dump) -> Result<usize> {
        Ok(d.shape("noise")?[1])
    }
}

/// The pipeline's image rows [(L/2)^2, 96] (feature c * 4 + py * 2 + px) to a latent [24, L, L].
fn to_latent(rows: &[f32], l: usize) -> Vec<f32> {
    let gw = l / 2;
    let mut lat = vec![0f32; 24 * l * l];
    for (i, v) in lat.iter_mut().enumerate() {
        let (c, y, x) = (i / (l * l), (i % (l * l)) / l, i % l);
        *v = rows[((y / 2) * gw + x / 2) * 96 + c * 4 + (y % 2) * 2 + x % 2];
    }
    lat
}

impl Family for MiniMax {
    fn tokens(&self, d: &Dump) -> Result<Vec<u32>> {
        let prompt = d.m["prompt"].as_str().ok_or("no prompt in the dump")?;
        Ok(self
            .tk
            .encode(prompt, false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .to_vec())
    }

    fn encode(&mut self, e: &Engine, _d: &Dump, ids: &[u32]) -> Result<Vec<f32>> {
        let te = TextEncoder::load_as(e, &self.files[1], Residency::Load)?;
        let cond = te.encode(e, ids)?;
        te.free(e)?;
        let v = cond.to_f32()?;
        self.cond = Some(cond);
        Ok(v)
    }

    fn load(&mut self, e: &Engine, d: &Dump) -> Result<()> {
        let res = if STREAM_DIT.load(std::sync::atomic::Ordering::Relaxed) {
            Residency::Park
        } else {
            Residency::Load
        };
        let dit = Sampler::load_as(e, &self.files[0], Residency::Park, res)?;
        e.weights.ready()?;
        let cs = d.shape("cond")?;
        let want = Tensor::from_f32(&e.dev, [cs[0], cs[1]], &d.read("cond")?)?;
        self.ref_txt = Some(dit.refine(e, &want)?);
        self.txt = Some(dit.refine(e, self.cond.as_ref().ok_or("encode first")?)?);
        self.dit = Some(dit);
        Ok(())
    }

    fn calls(&self, _d: &Dump) -> Result<usize> {
        Ok(6)
    }

    fn call(&self, e: &Engine, d: &Dump, k: usize, own: bool) -> Result<Call> {
        let dit = self.dit.as_ref().ok_or("load first")?;
        let l = Self::side(d)?;
        let t = d.shape("cond")?[0];
        let img = (l / 2) * (l / 2);
        let x = d.read(&format!("call{k}_x"))?;
        let lat = Tensor::from_f32(&e.dev, [24, l, l], &to_latent(&x, l))?;
        let txt = if own { self.txt.as_ref() } else { self.ref_txt.as_ref() }.ok_or("load first")?;
        let out = dit.velocity(e, txt, &lat, k)?.to_f32()?;
        Ok(Call {
            out: out[t * 96..(t + img) * 96].to_vec(),
            want: d.read(&format!("call{k}_out"))?,
            x,
            sigma: f32_lit(SIGMAS[k]),
        })
    }

    fn sign(&self) -> f32 {
        1.0
    }

    fn sample(&mut self, e: &Engine, d: &Dump, step: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        let l = Self::side(d)?;
        let dit = self.dit.take().ok_or("load first")?;
        let lat = Tensor::from_f32(&e.dev, [24, l, l], &d.read("noise")?)?;
        dit.sample(e, self.txt.as_ref().ok_or("load first")?, &lat, |k, lat| {
            step(k, &lat.to_f32()?).map_err(|e| pixelago_engine::Error::Internal(e.to_string()))
        })?;
        dit.free(e)?;
        self.lat = Some(lat);
        Ok(())
    }

    fn want_step(&self, d: &Dump, k: usize) -> Result<Vec<f32>> {
        // (MiniMax records each step's image rows; the engine's latent is [24, L, L])
        Ok(to_latent(&d.read(&format!("step{}", k + 1))?, Self::side(d)?))
    }

    fn decode(&mut self, e: &Engine, _d: &Dump) -> Result<(Vec<u8>, u32, u32)> {
        let vae = Vae::load(e, &self.files[2])?;
        let (rgb, w, h) = vae.decode(e, self.lat.as_ref().ok_or("sample first")?)?;
        Ok((rgb, w, h))
    }
}

/// --stream-dit: the transformer parked and streamed, not loaded.
static STREAM_DIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut pos = Vec::new();
    let (mut png_out, mut json_out) = (None, None);
    let mut it = a.iter().skip(1);
    while let Some(s) = it.next() {
        match s.as_str() {
            "--png" => png_out = it.next().cloned(),
            "--json" => json_out = it.next().cloned(),
            "--stream-dit" => STREAM_DIT.store(true, std::sync::atomic::Ordering::Relaxed),
            _ => pos.push(s.clone()),
        }
    }
    if pos.len() < 2 {
        bail!("usage: release_check <family> <files...> <dump dir> [--png <out.png>] [--json <out.json>]");
    }
    let (family, files, dir) = (&pos[0], &pos[1..pos.len() - 1], &pos[pos.len() - 1]);
    let mut f: Box<dyn Family> = match family.as_str() {
        "minimax_h3_image" => Box::new(MiniMax::new(files)?),
        other => bail!("no family {other} (minimax_h3_image)"),
    };
    let d = Dump::open(dir)?;
    let e = Engine::new(0)?;
    let mut report = json!({ "family": family });

    // the tokens and the text encoder
    let ids = f.tokens(&d)?;
    let same = ids == d.tokens();
    println!(
        "tokens: {} (recorded {}), {}",
        ids.len(),
        d.tokens().len(),
        if same { "identical" } else { "DIFFERENT" }
    );
    let t0 = Instant::now();
    let cond = f.encode(&e, &d, &ids)?;
    let te = rel(&cond, &d.read("cond")?);
    println!(
        "text encoder: rel L2 {te:.2e} ({:.1} s with loading)",
        t0.elapsed().as_secs_f64()
    );
    report["tokens_identical"] = json!(same);
    report["text_encoder"] = json!(te);

    // each transformer call, on the recorded conditioning and on the engine's own
    let t0 = Instant::now();
    f.load(&e, &d)?;
    println!("transformer loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let sign = f.sign();
    let mut calls = Vec::new();
    let (mut errs, mut own_errs) = (Vec::new(), Vec::new());
    for k in 0..f.calls(&d)? {
        let c = f.call(&e, &d, k, false)?;
        let den = |o: &[f32]| -> Vec<f32> { c.x.iter().zip(o).map(|(x, o)| x + sign * c.sigma * o).collect() };
        let (e1, dn) = (rel(&c.out, &c.want), rel(&den(&c.out), &den(&c.want)));
        let o = f.call(&e, &d, k, true)?;
        let e2 = rel(&o.out, &o.want);
        println!(
            "call {k} sigma {:.4}: output rel L2 {e1:.2e}, denoised {dn:.2e}; on its own conditioning {e2:.2e}",
            c.sigma
        );
        calls.push(json!({ "sigma": c.sigma, "error": e1, "denoised": dn, "error_own": e2 }));
        errs.push(e1);
        own_errs.push(e2);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    println!("mean error a call: {:.3e}", mean(&errs));
    println!(
        "mean error a call, the whole pipeline (its own text encoder): {:.3e}",
        mean(&own_errs)
    );
    report["calls"] = json!(calls);
    report["mean_call"] = json!(mean(&errs));
    report["mean_call_own"] = json!(mean(&own_errs));

    // the whole run: the recorded noise, the engine's own conditioning
    let t0 = Instant::now();
    let mut want = Vec::new();
    for k in 0..f.calls(&d)? {
        want.push(f.want_step(&d, k)?);
    }
    let mut steps = Vec::new();
    f.sample(&e, &d, &mut |k, lat| {
        let r = rel(lat, &want[k]);
        println!("step {}: latent rel L2 {r:.2e}", k + 1);
        steps.push(r);
        Ok(())
    })?;
    let secs = t0.elapsed().as_secs_f64();
    println!("sampling: {secs:.1} s");
    report["steps"] = json!(steps);
    report["sampling_seconds"] = json!(secs);

    // the picture
    let (rgb, w, h) = f.decode(&e, &d)?;
    let want = d.read("image")?;
    if rgb.len() != want.len() {
        bail!("picture {w} x {h}, the recorded one {:?}", d.shape("image")?);
    }
    let mse = rgb
        .iter()
        .zip(&want)
        .map(|(g, w)| (*g as f64 - (w.clamp(0.0, 1.0) * 255.0).round() as f64).powi(2))
        .sum::<f64>()
        / want.len() as f64;
    let db = 10.0 * (255.0f64 * 255.0 / mse.max(1e-12)).log10();
    println!("picture: {db:.1} dB against the recorded one (8-bit)");
    report["picture_db"] = json!(db);
    if let Some(p) = png_out {
        png::write_rgb(std::path::Path::new(&p), &rgb, w, h)?;
        println!("wrote {p}");
    }
    if let Some(p) = json_out {
        std::fs::write(&p, serde_json::to_string_pretty(&report)?)?;
        println!("wrote {p}");
    }
    Ok(())
}
