//! Smoke tests on the real models: every family, format and node kind the templates use runs a small graph (256 px, two
//! steps; MiniMax-H3 512 px, its six) from `tests/smoke/graphs`, twice: with the GPU budget the server would take
//! (models resident where they fit) and with almost none (every model streamed). The two runs must give the same
//! pixels, and each picture must match its expected picture in `tests/smoke/expected` (shrunk to 128 px) to within
//! `MIN_DB`: other GPUs pick other kernels, so a picture may differ in its last bits, not in what it shows.
//!
//! Needs the model files, so it is ignored unless asked for (`cargo test -- --ignored`: counted as
//! ignored, not passed), and then fails unless they are given:
//! - PIXELAGO_MODELS: the models folder (ComfyUI's layout: diffusion_models/, text_encoders/, vae/, loras/); a case
//!   whose files are not there is skipped by name (and one case at least must have its files).
//!
//! PIXELAGO_SMOKE=<case,case> runs only those cases. PIXELAGO_SMOKE_UPDATE=1 writes the expected pictures from this run
//! (after a change meant to alter pictures, checked by eye first). PIXELAGO_SMOKE_DUMP=<dir> writes every picture at
//! full size there (<case>.resident.png, <case>.streamed.png), to compare two builds' pictures byte for byte.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pixelago_engine::exec::{Config, Event, Executor, Graph};
use pixelago_engine::{device, png, resize};

/// The least PSNR (dB, over the 128 px pictures) a picture may have against its expected one.
const MIN_DB: f64 = 30.0;
/// The expected pictures' size.
const SHRUNK: usize = 128;

/// A picture: RGB, width, height.
type Picture = (Vec<u8>, u32, u32);

struct Case {
    name: String,
    graph: Graph,
}

fn dir(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/smoke").join(sub)
}

/// The cases to run (PIXELAGO_SMOKE picks some), and those skipped for want of a model file.
fn cases(models: &Path) -> (Vec<Case>, Vec<String>) {
    let only: Option<Vec<String>> = std::env::var("PIXELAGO_SMOKE")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir("graphs"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let (mut run, mut skipped) = (vec![], vec![]);
    for p in paths {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        if only.as_ref().is_some_and(|o| !o.contains(&name)) {
            continue;
        }
        let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let missing: Vec<String> = doc["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|n| ["file", "lora"].map(|k| n["inputs"][k].as_str().map(str::to_string)))
            .flatten()
            .filter(|f| !models.join(f).exists())
            .collect();
        if missing.is_empty() {
            run.push(Case {
                name,
                graph: serde_json::from_value(doc).unwrap(),
            });
        } else {
            skipped.push(format!("{name} (no {})", missing.join(", ")));
        }
    }
    (run, skipped)
}

/// Runs every case on one executor with `budget_mb`: each case's picture (RGB, width, height), or why it failed.
fn run_all(cases: &[Case], models: &Path, budget_mb: u32, stream_mb: u64) -> BTreeMap<String, Result<Picture, String>> {
    let out = std::env::temp_dir().join(format!("pixelago-smoke-{}", std::process::id()));
    let mut ex = Executor::new(Config {
        models_dir: models.into(),
        out_dir: out.clone().into(),
        budget_mb,
        stream_mb,
        input_dir: dir("input").into(),
    })
    .unwrap();
    let mut got = BTreeMap::new();
    for c in cases {
        let t0 = Instant::now();
        let mut image = None;
        let mut rejected = None;
        let r = ex.submit(&c.graph, &mut |e| match e {
            Event::Image { png, .. } => image = Some(png),
            Event::Rejected(p) => rejected = Some(format!("{p:?}")),
            _ => {}
        });
        let picture = match (r, rejected, image) {
            (Err(e), _, _) => Err(e.to_string()),
            (_, Some(p), _) => Err(format!("rejected: {p}")),
            (_, _, None) => Err("no picture".into()),
            (Ok(()), None, Some(p)) => png::read_rgb(&p).map_err(|e| e.to_string()),
        };
        eprintln!(
            "  {} (budget {budget_mb} MB): {} in {:.1} s",
            c.name,
            if picture.is_ok() { "ran" } else { "FAILED" },
            t0.elapsed().as_secs_f64()
        );
        got.insert(c.name.clone(), picture);
    }
    drop(ex);
    let _ = std::fs::remove_dir_all(out);
    got
}

fn shrink(rgb: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let (sw, sh) = if w >= h {
        (SHRUNK, (SHRUNK * h as usize / w as usize).max(1))
    } else {
        ((SHRUNK * w as usize / h as usize).max(1), SHRUNK)
    };
    (
        resize::lanczos_rgb(rgb, w as usize, h as usize, sw, sh),
        sw as u32,
        sh as u32,
    )
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

#[test]
#[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
fn every_family_makes_its_picture_resident_and_streamed() {
    let models = pixelago_engine::testing::models();
    let Some(free) = pixelago_engine::testing::free_memory_mb() else {
        return;
    };
    let (cases, skipped) = cases(&models);
    for s in &skipped {
        eprintln!("skipped: {s}");
    }
    assert!(!cases.is_empty(), "no case has its model files in {}", models.display());
    eprintln!("resident where they fit:");
    let resident = run_all(&cases, &models, device::budget_mb(free), device::stream_mb(free));
    eprintln!("streamed:");
    let streamed = run_all(&cases, &models, 0, device::stream_mb(free));
    if let Some(d) = std::env::var_os("PIXELAGO_SMOKE_DUMP") {
        std::fs::create_dir_all(&d).unwrap();
        for (how, got) in [("resident", &resident), ("streamed", &streamed)] {
            for (name, (rgb, w, h)) in got.iter().filter_map(|(n, p)| Some((n, p.as_ref().ok()?))) {
                png::write_rgb(&Path::new(&d).join(format!("{name}.{how}.png")), rgb, *w, *h).unwrap();
            }
        }
    }
    let update = std::env::var_os("PIXELAGO_SMOKE_UPDATE").is_some();
    let mut failures = vec![];
    for c in &cases {
        let (a, b) = (&resident[&c.name], &streamed[&c.name]);
        let (rgb, w, h) = match (a, b) {
            (Err(e), _) | (_, Err(e)) => {
                failures.push(format!("{}: {e}", c.name));
                continue;
            }
            (Ok(a), Ok(b)) => {
                if a != b {
                    failures.push(format!(
                        "{}: streamed, the picture differs from the resident run's",
                        c.name
                    ));
                }
                a
            }
        };
        let (small, sw, sh) = shrink(rgb, *w, *h);
        let path = dir("expected").join(format!("{}.png", c.name));
        if update {
            png::write_rgb(&path, &small, sw, sh).unwrap();
            eprintln!("  {}: expected picture written", c.name);
            continue;
        }
        match std::fs::read(&path).ok().and_then(|b| png::read_rgb(&b).ok()) {
            None => failures.push(format!("{}: no expected picture ({})", c.name, path.display())),
            Some((want, ww, wh)) if (ww, wh) != (sw, sh) => failures.push(format!(
                "{}: {sw}x{sh} shrunk, the expected picture is {ww}x{wh}",
                c.name
            )),
            Some((want, ..)) => {
                let db = psnr(&small, &want);
                eprintln!("  {}: {db:.1} dB against its expected picture", c.name);
                if db < MIN_DB {
                    failures.push(format!(
                        "{}: {db:.1} dB against its expected picture (at least {MIN_DB})",
                        c.name
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
