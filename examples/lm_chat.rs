//! Conversations with the engine's language model (models::qwen35::chat): each recorded conversation of a
//! work folder (`conversations/<name>.json`) written in
//! the model's template and checked token for token against what its reference ran (`reference/<name>-f32/
//! manifest.json`); then, with `--live <name>`, that conversation answered with the tool-call guard, its calls given
//! made-up results and the next turn answered from the state the first kept.
//! Usage: lm_chat <model.safetensors> <tokenizer.json> <work folder> [--live <name>] [--seed N] [--turns N]
use pixelago_engine::Engine;
use pixelago_engine::models::qwen35::chat::{Calls, Dialect, render};
use pixelago_engine::models::qwen35::generate::{Chat, Guard, Run, Sampling, generate_ids};
use pixelago_engine::models::qwen35::lm::Lm;
use pixelago_protocol::{ChatMessage, ToolCall};

/// The top-level items of the JSON array that starts at `text` (`[`), each as its text.
fn items(text: &str) -> Vec<String> {
    let (mut depth, mut in_str, mut esc, mut start) = (0, false, false, 0);
    let mut out = Vec::new();
    for (i, c) in text.char_indices() {
        if in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '[' | '{' => {
                depth += 1;
                if depth == 2 {
                    start = i;
                }
            }
            ']' | '}' => {
                depth -= 1;
                if depth == 1 {
                    out.push(text[start..=i].to_string());
                }
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
    }
    out
}

/// A record's messages in the protocol's form.
fn messages(r: &serde_json::Value) -> Vec<ChatMessage> {
    r["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| ChatMessage {
            role: m["role"].as_str().unwrap().into(),
            content: m["content"].as_str().unwrap_or("").into(),
            thinking: m["reasoning_content"].as_str().unwrap_or("").into(),
            calls: m["tool_calls"]
                .as_array()
                .map(|cs| {
                    cs.iter()
                        .map(|c| ToolCall {
                            name: c["function"]["name"].as_str().unwrap().into(),
                            arguments: c["function"]["arguments"]
                                .as_object()
                                .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                                .unwrap_or_default(),
                        })
                        .collect()
                })
                .unwrap_or_default(),
            images: Vec::new(),
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (model, tok, work) = (&a[1], &a[2], &a[3]);
    let opt = |k: &str| a.iter().position(|s| s == k).map(|i| a[i + 1].clone());
    let e = Engine::new(0).unwrap();
    let chat = Chat::new(tokenizers::Tokenizer::from_file(tok).unwrap(), None).unwrap();
    let template = {
        let ck = pixelago_engine::safetensors::Checkpoint::open(std::path::Path::new(model)).unwrap();
        ck.metadata.get("chat_template").cloned()
    };
    let d = Dialect::of(template.as_deref());
    println!("dialect: {d:?}");
    // the recorded conversations, written as their reference ran them
    let mut names: Vec<String> = std::fs::read_dir(format!("{work}/conversations"))
        .unwrap()
        .filter_map(|f| f.ok()?.file_name().to_str()?.strip_suffix(".json").map(String::from))
        .collect();
    names.sort();
    let mut all_same = true;
    let load = |name: &str| {
        let text = std::fs::read_to_string(format!("{work}/conversations/{name}.json")).unwrap();
        let r: serde_json::Value = serde_json::from_str(&text).unwrap();
        // (each tool's text as recorded: the engine writes it in its own key order)
        let tools = match text.find("\"tools\": [") {
            Some(i) if r["agent"].as_bool() == Some(true) => items(&text[i + "\"tools\": ".len()..]),
            _ => Vec::new(),
        };
        let effort = r["params"]["chat_template_kwargs"]["reasoning_effort"]
            .as_str()
            .map(String::from);
        (r, tools, effort)
    };
    for name in &names {
        let (r, tools, effort) = load(name);
        let msgs = messages(&r);
        let ids = chat
            .encode(&render(d, &msgs, &tools, effort.as_deref(), true).unwrap())
            .unwrap();
        let man: serde_json::Value = match std::fs::read_to_string(format!("{work}/reference/{name}-f32/manifest.json"))
        {
            Ok(t) => serde_json::from_str(&t).unwrap(),
            Err(_) => {
                println!("{name}: no reference");
                continue;
            }
        };
        let n = man["prompt_tokens"].as_u64().unwrap() as usize;
        let want: Vec<u32> = man["tokens"].as_array().unwrap()[..n]
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let same = ids == want;
        all_same &= same;
        println!(
            "{name}: {} tokens (the reference's {n}), {}",
            ids.len(),
            if same { "identical" } else { "DIFFERENT" }
        );
    }
    println!("templates: {}", if all_same { "all identical" } else { "DIFFERENT" });
    let Some(live) = opt("--live") else { return };
    let lm = Lm::load(&e, model).unwrap();
    e.weights.ready().unwrap();
    let (r, tools, effort) = load(&live);
    let mut msgs = messages(&r);
    let calls = Calls::new(&tools).unwrap();
    let seed: u64 = opt("--seed").and_then(|s| s.parse().ok()).unwrap_or(42);
    let turns: usize = opt("--turns").and_then(|s| s.parse().ok()).unwrap_or(2);
    for turn in 0..turns {
        let ids = chat
            .encode(&render(d, &msgs, &tools, effort.as_deref(), true).unwrap())
            .unwrap();
        let start = chat.turn_start().unwrap();
        let tail = ids.len() - ids.iter().rposition(|&t| t == start).unwrap();
        let sampling = Sampling {
            greedy: false,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence: 0.0,
            seed: seed + turn as u64,
        };
        let run = Run {
            ids,
            pictures: &[],
            thinking: true,
            max_tokens: 6144,
            sampling: &sampling,
            guard: if tools.is_empty() {
                Guard::None
            } else {
                Guard::Calls(&calls)
            },
            speculate: true,
            tail,
            extend: true,
        };
        let g = generate_ids(&e, &lm, &chat, &run, |_, _| true).unwrap();
        let parsed = if tools.is_empty() {
            Some((g.answer.clone(), Vec::new()))
        } else {
            calls.parse(&g.answer)
        };
        println!(
            "turn {turn}: {} prompt tokens ({} from the kept state) in {:.2} s; {} generated in {:.1} s ({:.1}/s, {} of {} drafts kept), finished {}",
            g.prompt_tokens,
            g.prompt_reused,
            g.prefill_s,
            g.tokens.len(),
            g.decode_s,
            g.tokens.len() as f64 / g.decode_s,
            g.accepted,
            g.drafted,
            g.finished
        );
        println!("  thinking: {} chars", g.thinking.len());
        let Some((content, cs)) = parsed else {
            println!("  the answer does not hold to the call format:\n{}", g.answer);
            std::process::exit(1);
        };
        println!("  content: {content}");
        for c in &cs {
            println!("  call {}({})", c.name, serde_json::to_string(&c.arguments).unwrap());
        }
        if cs.is_empty() {
            break;
        }
        msgs.push(ChatMessage {
            role: "assistant".into(),
            content,
            thinking: g.thinking.clone(),
            calls: cs.clone(),
            images: Vec::new(),
        });
        for c in &cs {
            msgs.push(ChatMessage {
                role: "tool".into(),
                content: format!(
                    "{{\"ok\": true, \"tool\": \"{}\", \"note\": \"a made-up result for a test\"}}",
                    c.name
                ),
                ..Default::default()
            });
        }
    }
}
