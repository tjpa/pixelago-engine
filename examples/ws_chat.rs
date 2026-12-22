//! A frontend's conversation with the engine (protocol 14): a recorded conversation (a JSON
//! record, its tools among its params) sent to a running pixelago-server as Chat, its calls
//! given made-up results and the conversation sent again for the next turn, each turn's text streamed and its answer
//! reported (a record without calls: its `follow_up` questions asked in turn); then a turn stopped after its first few
//! pieces of text.
//! Usage: ws_chat <ws://host:port> <model file in the models folder> <conversation.json> [turns]
use std::time::Instant;

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

/// The top-level items of the JSON array that starts at `text` (`[`), each as its text (the tools keep their order).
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

#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (url, model, conv) = (&a[1], &a[2], &a[3]);
    let turns: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let text = std::fs::read_to_string(conv).unwrap();
    let r: Value = serde_json::from_str(&text).unwrap();
    let tools = match text.find("\"tools\": [") {
        Some(i) => items(&text[i + "\"tools\": ".len()..]),
        None => Vec::new(),
    };
    // the record's messages in the protocol's form
    let mut msgs: Vec<Value> = r["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let calls: Vec<Value> = m["tool_calls"]
                .as_array()
                .map(|cs| {
                    cs.iter()
                        .map(|c| {
                            let args: Vec<Value> = c["function"]["arguments"]
                                .as_object()
                                .map(|o| o.iter().map(|(k, v)| json!([k, v])).collect())
                                .unwrap_or_default();
                            json!({"name": c["function"]["name"], "arguments": args})
                        })
                        .collect()
                })
                .unwrap_or_default();
            json!({"role": m["role"], "content": m["content"], "calls": calls, "images": m.get("images").cloned().unwrap_or(json!([]))})
        })
        .collect();
    let options = json!({"effort": r["params"]["chat_template_kwargs"]["reasoning_effort"], "seed": 42});
    let (mut ws, _) = tokio_tungstenite::connect_async(url.as_str()).await.unwrap();
    for turn in 0..=turns {
        // (the last: stopped after its first pieces of text)
        let stop = turn == turns;
        ws.send(Message::text(
            json!({"type": "chat", "model": model, "messages": msgs, "tools": tools, "options": options}).to_string(),
        ))
        .await
        .unwrap();
        let t0 = Instant::now();
        let (mut pieces, mut first) = (0, None);
        let (mut thought, mut said) = (String::new(), String::new());
        let done = loop {
            let Some(Ok(Message::Text(t))) = ws.next().await else {
                panic!("the connection ended")
            };
            let v: Value = serde_json::from_str(&t).unwrap();
            match v["type"].as_str().unwrap() {
                "chat_delta" => {
                    pieces += 1;
                    first.get_or_insert(t0.elapsed());
                    let s = v["text"].as_str().unwrap();
                    if v["thinking"].as_bool().unwrap() {
                        thought.push_str(s);
                    } else {
                        said.push_str(s);
                    }
                    if stop && pieces == 20 {
                        ws.send(Message::text(json!({"type": "cancel", "job": v["job"]}).to_string()))
                            .await
                            .unwrap();
                    }
                }
                "chat_done" => break Some(v),
                "interrupted" => {
                    println!(
                        "stopped after {pieces} pieces of text, {:.2} s after asking",
                        t0.elapsed().as_secs_f64()
                    );
                    break None;
                }
                "failed" | "error" => panic!("{t}"),
                _ => {}
            }
        };
        let Some(d) = done else { break };
        // the job's last message
        loop {
            let Some(Ok(Message::Text(t))) = ws.next().await else {
                panic!("the connection ended")
            };
            if serde_json::from_str::<Value>(&t).unwrap()["type"] == "done" {
                break;
            }
        }
        println!(
            "turn {turn}: {} prompt tokens ({} run), {} generated; first text after {:.2} s, all {:.2} s; {pieces} pieces",
            d["prompt_tokens"],
            d["prompt_run"],
            d["generated"],
            first.map_or(0.0, |f| f.as_secs_f64()),
            t0.elapsed().as_secs_f64()
        );
        // what was streamed is what the answer says
        assert_eq!(thought.trim(), d["thinking"].as_str().unwrap(), "the streamed thinking");
        let content = d["content"].as_str().unwrap();
        assert!(
            said.trim().starts_with(content),
            "the streamed answer starts with its text"
        );
        println!("  content: {content}");
        let calls = d["calls"].as_array().cloned().unwrap_or_default();
        for c in &calls {
            println!("  call {} {}", c["name"], c["arguments"]);
        }
        if calls.is_empty() {
            // (a record's follow-up questions, asked in turn)
            let Some(q) = r["follow_up"].get(turn).and_then(Value::as_str) else {
                break;
            };
            msgs.push(json!({"role": "assistant", "content": content, "thinking": d["thinking"]}));
            msgs.push(json!({"role": "user", "content": q}));
            continue;
        }
        msgs.push(json!({"role": "assistant", "content": content, "thinking": d["thinking"], "calls": calls}));
        for c in &calls {
            msgs.push(json!({"role": "tool", "content": format!("{{\"ok\": true, \"tool\": {}}}", c["name"])}));
        }
    }
}
