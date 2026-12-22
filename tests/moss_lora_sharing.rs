//! Models that share LoRA-merged layers keep their own residency: a MOSS-Image model with a LoRA and its Attention
//! copy share the merged layers, and taking one of them off the GPU (its node removed from the graph) must leave the
//! other's there. On the real models, like the smoke tests: needs PIXELAGO_MODELS, and is
//! ignored unless asked for (`cargo test -- --ignored`); then it fails without it or without the files it names.

use std::path::Path;

use pixelago_engine::exec::{Config, Event, Executor, Graph};
use pixelago_engine::{device, png};

/// The smoke tests' MOSS-Image edit (a LoRA merged into the model), with an Attention node between the LoRA and the
/// sampler when `attention`.
fn graph(attention: bool) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/smoke/graphs/moss-edit.json");
    let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    if attention {
        let nodes = doc["nodes"].as_array_mut().unwrap();
        let sample = nodes.iter_mut().find(|n| n["type"] == "Sample").unwrap();
        let lora = sample["inputs"]["diffusion_model"].clone();
        sample["inputs"]["diffusion_model"] = serde_json::json!([90, 0]);
        nodes.push(serde_json::json!({"id": 90, "type": "Attention",
                                      "inputs": {"diffusion_model": lora, "attention": "FP16 (standard)"}}));
    }
    doc
}

fn run(ex: &mut Executor, doc: &serde_json::Value) -> Result<Vec<u8>, String> {
    let g: Graph = serde_json::from_value(doc.clone()).unwrap();
    let (mut image, mut rejected) = (None, None);
    let r = ex.submit(&g, &mut |e| match e {
        Event::Image { png, .. } => image = Some(png),
        Event::Rejected(p) => rejected = Some(format!("{p:?}")),
        _ => {}
    });
    match (r, rejected, image) {
        (Err(e), _, _) => Err(e.to_string()),
        (_, Some(p), _) => Err(format!("rejected: {p}")),
        (_, _, None) => Err("no picture".into()),
        (Ok(()), None, Some(p)) => png::read_rgb(&p).map(|p| p.0).map_err(|e| e.to_string()),
    }
}

#[test]
#[ignore = "needs the real models: set PIXELAGO_MODELS and run with --ignored"]
fn an_attention_copy_taken_off_the_gpu_leaves_the_loras_model_its_layers() {
    let models = pixelago_engine::testing::models();
    let Some(free) = pixelago_engine::testing::free_memory_mb() else {
        return;
    };
    let (with, without) = (graph(true), graph(false));
    let missing: Vec<String> = without["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|n| ["file", "lora"].map(|k| n["inputs"][k].as_str().map(str::to_string)))
        .flatten()
        .filter(|f| !models.join(f).exists())
        .collect();
    assert!(
        missing.is_empty(),
        "not in {}: {}",
        models.display(),
        missing.join(", ")
    );
    let out = std::env::temp_dir().join(format!("pixelago-moss-lora-sharing-{}", std::process::id()));
    // (each executor's budget from what the GPU has free as it starts: the one before it has just gone)
    let executor = |resident: bool| {
        let free = device::free_memory_mb().unwrap_or(free);
        eprintln!("  an executor with {free} MB free on the GPU");
        Executor::new(Config {
            models_dir: models.clone().into(),
            out_dir: out.clone().into(),
            budget_mb: if resident { device::budget_mb(free) } else { 0 },
            stream_mb: device::stream_mb(free),
            input_dir: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/smoke/input").into(),
        })
        .unwrap()
    };
    // with the models resident (the first executor: the whole GPU is its), and with every model streamed: the
    // Attention copy comes and goes
    let mut got = vec![];
    for (how, resident) in [("resident", true), ("streamed", false)] {
        let mut ex = executor(resident);
        for (step, doc) in [
            ("with the Attention node", &with),
            ("the Attention node removed", &without),
            ("the Attention node back", &with),
            ("and removed again", &without),
        ] {
            match run(&mut ex, doc) {
                Ok(p) => got.push((format!("{how}, {step}"), p, doc == &with)),
                Err(e) => panic!("{how}, {step}: {e}"),
            }
        }
    }
    // each run gave the picture its graph gives alone, on an executor of its own
    let alone = |doc: &serde_json::Value| run(&mut executor(true), doc).unwrap();
    let (want_with, want_without) = (alone(&with), alone(&without));
    for (what, p, attention) in &got {
        assert!(
            p == if *attention { &want_with } else { &want_without },
            "{what}: another picture"
        );
    }
    let _ = std::fs::remove_dir_all(out);
}
