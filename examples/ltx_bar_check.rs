//! LTX-2.5's diffusion model against the √2 bar: the error a call against recordings of the published bf16 weights run
//! in f32, each call from the recorded inputs, both from the engine's own connectors and from the recorded prompt.
//! Usage: ltx_bar_check <diffusion model file> <recordings> <case>...
//! Writes <recordings>/<case>/engine.json.
use pixelago_engine::Engine;
use pixelago_engine::models::ltx::dit::{Anew, Dit, Prompt, Video};
use pixelago_engine::models::ltx::te::Features;
use pixelago_engine::tensor::Tensor;
use pixelago_engine::weights::Residency;
use serde_json::{Value, json};

fn read(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = Engine::new(0).unwrap();
    let dit = Dit::load(&e, &a[1], Residency::Load).unwrap();
    e.weights.ready().unwrap();
    for case in &a[3..] {
        let dir = format!("{}/{case}", a[2]);
        let m: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
        let num = |k: &str| m[k].as_u64().unwrap() as usize;
        let get = |n: &str| read(&format!("{dir}/{n}.f32"));
        let tensor = |v: &[f32], d: usize| Tensor::from_f32(&e.dev, [v.len() / d, d], v).unwrap();
        let text = Features {
            video: tensor(&get("text_v"), 4096),
            audio: tensor(&get("text_a"), 2048),
        };
        let own = dit.prompt(&e, &text).unwrap();
        let (cv, ca) = (get("ctx_v"), get("ctx_a"));
        let ctx = [
            rel(&own.video.to_f32().unwrap(), &cv),
            rel(&own.sound.to_f32().unwrap(), &ca),
        ];
        let given = Prompt {
            video: tensor(&cv, 4096),
            sound: tensor(&ca, 2048),
        };
        let v = Video::of(
            num("width"),
            num("height"),
            num("frames"),
            m["fps"].as_f64().unwrap() as f32,
        );
        let mask = m["frame_mask"].as_array().map(|f| Anew {
            video: f.iter().map(|x| x.as_f64().unwrap() as f32).collect(),
            sound: vec![1.0; v.sound],
        });
        let runs = [
            ("own", dit.run(&e, &own, &v).unwrap()),
            ("given", dit.run(&e, &given, &v).unwrap()),
        ];
        let mut rows = vec![];
        for i in 0..m["calls"].as_object().unwrap().len() {
            let sigma = m["calls"][i.to_string()].as_f64().unwrap() as f32;
            let mut x = get(&format!("call{i}_xv"));
            x.extend(get(&format!("call{i}_xa")));
            let x = Tensor::from_f32(&e.dev, [x.len()], &x).unwrap();
            let (wv, wa) = (get(&format!("call{i}_outv")), get(&format!("call{i}_outa")));
            let mut row = json!({ "ctx": ctx });
            for (name, run) in &runs {
                let o = run.velocity(&e, &x, sigma, mask.as_ref()).unwrap().to_f32().unwrap();
                let (ov, oa) = o.split_at(v.video_values());
                row[*name] = json!([rel(ov, &wv), rel(oa, &wa)]);
            }
            println!("{case} {i} {row}");
            rows.push(row);
        }
        std::fs::write(format!("{dir}/engine.json"), json!({ "calls": rows }).to_string()).unwrap();
    }
}
