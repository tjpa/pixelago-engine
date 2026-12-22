//! Generates with the engine's language model (models::qwen35): MiniMax-H3-Image-PE's request, read from a
//! recorded expansion (its system and task prompts) or given; the chat template checked
//! against the recorded prompt tokens when a recording is given.
//! Usage: lm_generate <model.safetensors> <tokenizer.json> <expansion.json> [seed] [--greedy] [--guard] [--no-mtp] [--no-think] [--park] [--save <record.json>]
//! [--check <recording dir>]
use pixelago_engine::Engine;
use pixelago_engine::models::qwen35::generate::{Chat, Request, Sampling, generate};
use pixelago_engine::models::qwen35::lm::Lm;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, tok, rec) = (&a[1], &a[2], &a[3]);
    let seed: u64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(42);
    let greedy = a.iter().any(|s| s == "--greedy");
    let guard = a.iter().any(|s| s == "--guard");
    let check = a.iter().position(|s| s == "--check").map(|i| a[i + 1].clone());
    let verify = a.iter().any(|s| s == "--verify");
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rec).unwrap()).unwrap();
    let msgs = r["messages"].as_array().unwrap();
    let (system, prompt) = (
        msgs[0]["content"].as_str().unwrap(),
        msgs[1]["content"].as_str().unwrap(),
    );
    let e = Engine::new(0).unwrap();
    // (--park: the weights in host memory, what fits held on the GPU and the rest streamed, as on a small card)
    let lm = if a.iter().any(|s| s == "--park") {
        // (the GPU budget and streaming window as the executor sizes them from what is free)
        use pixelago_engine::device;
        let free = device::free_memory_mb().unwrap();
        let (budget, window) = (device::budget_mb(free) as u64, device::stream_mb(free));
        e.weights.set_budget((budget + window) << 20);
        e.weights.set_window(window << 20);
        Lm::load_as(&e, model, pixelago_engine::weights::Residency::Park).unwrap()
    } else {
        Lm::load(&e, model).unwrap()
    };
    e.weights.ready().unwrap();
    let chat = Chat::new(tokenizers::Tokenizer::from_file(tok).unwrap(), lm.chat.as_deref()).unwrap();
    if let Some(d) = check {
        let m: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{d}/manifest.json")).unwrap()).unwrap();
        let n = m["prompt_tokens"].as_u64().unwrap() as usize;
        let want: Vec<u32> = m["tokens"].as_array().unwrap()[..n]
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = chat.encode(&chat.template(system, prompt, true)).unwrap();
        println!(
            "template: {} tokens (the recording's {}), {}",
            got.len(),
            want.len(),
            if got == want { "identical" } else { "DIFFERENT" }
        );
    }
    let req = Request {
        system: system.into(),
        prompt: prompt.into(),
        pictures: Vec::new(),
        thinking: !a.iter().any(|s| s == "--no-think"),
        max_tokens: std::env::var("LM_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096),
        sampling: Sampling {
            greedy,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            // LM_PRESENCE: the presence penalty
            presence: std::env::var("LM_PRESENCE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            seed,
        },
        json_guard: guard,
        speculate: !a.iter().any(|s| s == "--no-mtp"),
    };
    let g = generate(&e, &lm, &chat, &req, |_, _| true).unwrap();
    if let Some(i) = a.iter().position(|s| s == "--then") {
        // another request after it (another record's prompts): the template's start from the kept state
        let r2: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[i + 1]).unwrap()).unwrap();
        let m2 = r2["messages"].as_array().unwrap();
        let req2 = Request {
            system: m2[0]["content"].as_str().unwrap().into(),
            prompt: m2[1]["content"].as_str().unwrap().into(),
            ..req.clone()
        };
        let g2 = generate(&e, &lm, &chat, &req2, |_, _| true).unwrap();
        println!(
            "then {}: {} prompt tokens in {:.2} s; {} generated; answer valid JSON: {}",
            a[i + 1],
            g2.prompt_tokens,
            g2.prefill_s,
            g2.tokens.len(),
            serde_json::from_str::<serde_json::Value>(&g2.answer).is_ok()
        );
    }
    if a.iter().any(|s| s == "--twice") {
        // the same request again: its prompt's start from the kept state
        let g2 = generate(&e, &lm, &chat, &req, |_, _| true).unwrap();
        println!(
            "again: prompt in {:.2} s (first {:.2} s); the same {} tokens: {}",
            g2.prefill_s,
            g.prefill_s,
            g2.tokens.len(),
            g2.tokens == g.tokens
        );
    }
    let n = g.tokens.len();
    println!(
        "{} prompt tokens in {:.1} s; {n} generated in {:.1} s ({:.1}/s), finished {}",
        g.prompt_tokens,
        g.prefill_s,
        g.decode_s,
        n as f64 / g.decode_s,
        g.finished
    );
    if let Some(i) = a.iter().position(|s| s == "--save") {
        // the expansion as a record (its request, thinking and answer), for calibration
        let mut rec = r.clone();
        rec["reasoning"] = g.thinking.clone().into();
        rec["content"] = g.answer.clone().into();
        rec["seed"] = seed.into();
        rec["params"] = serde_json::json!({"chat_template_kwargs": {"enable_thinking": req.thinking}});
        std::fs::write(&a[i + 1], serde_json::to_string(&rec).unwrap()).unwrap();
    }
    if g.drafted > 0 {
        println!(
            "drafts: {} of {} kept ({:.1} %), {:.2} tokens a pass",
            g.accepted,
            g.drafted,
            100.0 * g.accepted as f64 / g.drafted as f64,
            n as f64 / (n - g.accepted) as f64
        );
    }
    println!("thinking: {} chars; answer:\n{}", g.thinking.len(), g.answer);
    match serde_json::from_str::<serde_json::Value>(&g.answer) {
        Ok(v) => println!(
            "answer: valid JSON; caption {} chars; aspect {}",
            v["expanded_caption"].as_str().map_or(0, |c| c.chars().count()),
            v["aspect_ratio"]
        ),
        Err(_) => println!("answer: NOT valid JSON"),
    }
    if verify {
        // decoding against the prompt path: the generated tokens run again in one call, each greedy choice should
        // be that call's most likely token
        let mut ids = chat.encode(&chat.template(system, prompt, true)).unwrap();
        let n = ids.len();
        ids.extend(&g.tokens);
        let mut st = lm.state(&e, ids.len()).unwrap();
        let h = lm.forward(&e, &mut st, &ids[..ids.len() - 1]).unwrap();
        let d = lm.cfg.d;
        let hv = h.to_f32().unwrap();
        let rows = g.tokens.len();
        let sel = pixelago_engine::Tensor::from_f32(&e.dev, [rows, d], &hv[(n - 1) * d..(n - 1 + rows) * d]).unwrap();
        let lg = lm.logits(&e, &sel).unwrap();
        let mut same = 0;
        for (j, l) in lg.iter().enumerate() {
            let top = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            same += (top == g.tokens[j]) as usize;
        }
        println!("decoding against one call: {same} of {rows} tokens the same");
    }
    match serde_json::from_str::<serde_json::Value>(&g.answer) {
        Ok(v) => println!("valid JSON: aspect {}", v["aspect_ratio"]),
        Err(err) => println!("NOT JSON: {err}"),
    }
}
