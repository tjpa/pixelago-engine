//! The WebSocket protocol, with a stand-in runner (no GPU): message order, images as binary frames, rejection,
//! failure, cancelling a waiting job, stopping a running one, and events going only to the connection that submitted the job;
//! previews, file lists and uploads (protocol 1); images by name and graph files (protocol 2); the queue and the
//! history (protocol 5); the cache (protocol 6); freeing memory (protocol 11); chat (protocol 14).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use pixelago_engine::error::{Error, Result};
use pixelago_engine::exec::{ChatAnswer, ChatEvent, ChatRequest, Event, Graph};
use pixelago_engine::nodes::catalog;
use pixelago_engine::server::{Runner, Site, serve};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite::Message};

/// Node type "Hold" waits for the test to release it, or for a stop; "Fail" fails; "Panic" panics (a bug in the
/// engine); a graph with no nodes is rejected.
struct Fake {
    hold: Arc<Mutex<mpsc::Receiver<()>>>,
    /// jobs run, which its cache tells (protocol 6)
    runs: u32,
    /// times it unloaded (protocol 11), which its cache tells too
    unloads: u32,
    /// model files it was told to forget (protocol 16), which its cache tells too
    forgot: Vec<String>,
}

impl Runner for Fake {
    fn submit(&mut self, g: &Graph, ev: &mut dyn FnMut(Event), stop: &AtomicBool) -> Result<()> {
        if g.nodes.is_empty() {
            ev(Event::Rejected(vec![pixelago_engine::exec::Problem {
                node: None,
                input: None,
                message: "the workflow has no output node".into(),
                code: Some(pixelago_protocol::code::NO_OUTPUT.into()),
            }]));
            return Ok(());
        }
        self.runs += 1;
        let ids: Vec<u32> = g.nodes.iter().map(|n| n.id).collect();
        ev(Event::Accepted {
            run: ids.clone(),
            reused: vec![],
        });
        for n in &g.nodes {
            ev(Event::NodeStart { node: n.id });
            match n.kind.as_str() {
                "Hold" => loop {
                    if stop.load(Ordering::Relaxed) {
                        return Err(Error::Interrupted);
                    }
                    if self
                        .hold
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_millis(10))
                        .is_ok()
                    {
                        break;
                    }
                },
                "Fail" => return Err(Error::Cuda("out of memory".into())),
                "Panic" => panic!("a bug"),
                "Film" => {
                    ev(Event::Video {
                        node: n.id,
                        path: "out/x.mp4".into(),
                        about: pixelago_engine::exec::VideoFile {
                            size: 1 << 33,
                            w: 1344,
                            h: 768,
                            frames: 124,
                            fps: 24.0,
                            sound: true,
                        },
                        poster: Arc::new(vec![255, 216, 255]),
                    });
                    continue;
                }
                "Compare" => {
                    for input in ["image_a", "image_b"] {
                        ev(Event::Shown {
                            node: n.id,
                            input,
                            png: Arc::new(vec![137, 80]),
                        });
                    }
                    continue;
                }
                "Peek" => ev(Event::Preview {
                    node: n.id,
                    step: 1,
                    w: 2,
                    h: 1,
                    rgb: vec![1, 2, 3, 4, 5, 6],
                }),
                _ => {}
            }
            ev(Event::Progress {
                node: n.id,
                step: 1,
                of: 1,
            });
            ev(Event::Image {
                node: n.id,
                path: "out/x.png".into(),
                png: Arc::new(vec![137, 80, 78, 71]),
            });
            ev(Event::NodeDone { node: n.id, ms: 1 });
        }
        Ok(())
    }

    fn cache(&self) -> pixelago_protocol::CacheKeys {
        pixelago_protocol::CacheKeys {
            keys: vec![vec![0, 1, 2, 0]],
            texts: vec![format!("{} runs", self.runs)]
                .into_iter()
                .chain((self.unloads > 0).then(|| format!("{} unloads", self.unloads)))
                .chain(self.forgot.iter().map(|p| format!("forgot {p}")))
                .collect(),
        }
    }

    fn forget_files(&mut self, paths: &[String]) {
        self.forgot.extend(paths.iter().cloned());
    }

    fn unload(&mut self) -> (u32, (u64, u64), (u64, u64)) {
        self.unloads += 1;
        (2, (3 << 20, 4 << 20), (0, 1 << 20))
    }

    /// A conversation: a thought and the last message's text, called back with a call of a tool `echo`; model
    /// "missing" fails.
    fn chat(&mut self, c: &ChatRequest, ev: &mut dyn FnMut(ChatEvent), _stop: &AtomicBool) -> Result<ChatAnswer> {
        if c.model == "missing" {
            return Err(Error::Node("Chat: there is no language model \"missing\"".into()));
        }
        let last = c.messages.last().map_or("", |m| m.content.as_str()).to_string();
        ev(ChatEvent::Delta {
            thinking: true,
            text: "hm".into(),
        });
        ev(ChatEvent::Delta {
            thinking: false,
            text: last.clone(),
        });
        Ok(ChatAnswer {
            thinking: "hm".into(),
            content: last.clone(),
            calls: vec![pixelago_protocol::ToolCall {
                name: "echo".into(),
                arguments: vec![("text".into(), json!(last)), ("times".into(), json!(2))],
            }],
            finished: true,
            prompt_tokens: 10,
            prompt_run: 4,
            generated: 3,
            ms: 5,
        })
    }
}

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// A server with a models folder (two model files and a stray file) and an empty input folder, under `root`.
async fn start(root: &std::path::Path) -> (String, mpsc::Sender<()>) {
    start_on(root, "127.0.0.1:0").await
}

/// The test server, listening at `at`.
async fn start_on(root: &std::path::Path, at: &str) -> (String, mpsc::Sender<()>) {
    start_with(root, at, |_| {}).await
}

/// The test server, its site changed by `change`.
async fn start_with(root: &std::path::Path, at: &str, change: impl FnOnce(&mut Site)) -> (String, mpsc::Sender<()>) {
    let _ = std::fs::remove_dir_all(root);
    let models = root.join("models");
    std::fs::create_dir_all(models.join("diffusion_models/sub")).unwrap();
    // b: a MOSS-Image DiT's header (the keys its family is read from); a: not a model
    let mut head = serde_json::Map::new();
    for (k, (n, d)) in [
        ("shared_block_modulation.weight", "BF16"),
        ("layers.0.proj.ffn_up_gate.weight", "I8"),
        ("layers.0.proj.qkv.weight", "I8"),
        ("layers.0.proj.qkv.weight_scale", "F32"),
    ]
    .iter()
    .enumerate()
    {
        head.insert(
            n.to_string(),
            // (eight bytes each: a few values of its dtype)
            serde_json::json!({
                "dtype": d,
                "shape": [8 / match *d { "F32" => 4, "BF16" => 2, _ => 1 }],
                "data_offsets": [8 * k, 8 * k + 8],
            }),
        );
    }
    let mut head = serde_json::to_vec(&head).unwrap();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
    bytes.extend(head);
    bytes.extend([0u8; 32]);
    std::fs::write(models.join("diffusion_models/b.safetensors"), bytes).unwrap();
    std::fs::write(models.join("diffusion_models/sub/a.safetensors"), b"x").unwrap();
    std::fs::write(models.join("diffusion_models/notes.txt"), b"x").unwrap();
    std::fs::create_dir_all(root.join("input")).unwrap();
    // two outputs, the second written later
    std::fs::create_dir_all(root.join("output")).unwrap();
    let rgb: Vec<u8> = (0..64 * 32 * 3).map(|i| (i % 251) as u8).collect();
    pixelago_engine::png::write_rgb(&root.join("output/a_00002.png"), &rgb, 64, 32).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    pixelago_engine::png::write_rgb(&root.join("output/a_00001.png"), &rgb, 64, 32).unwrap();
    let mut site = Site {
        web: None,
        models: Some(models.into()),
        input: Some(root.join("input").into()),
        output: Some(root.join("output").into()),
        graphs: Some(root.join("graphs").into()),
        token: Some("secret".into()),
        ..Default::default()
    };
    change(&mut site);
    let l = tokio::net::TcpListener::bind(at).await.unwrap();
    let url = format!("ws://{}", l.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    let hold = Arc::new(Mutex::new(rx));
    tokio::spawn(async move {
        serve(l, &catalog(), site, move || {
            Ok(Fake {
                hold,
                runs: 0,
                unloads: 0,
                forgot: vec![],
            })
        })
        .await
    });
    (url, tx)
}

async fn connect(url: &str) -> Ws {
    for _ in 0..50 {
        if let Ok((ws, _)) = tokio_tungstenite::connect_async(url).await {
            return ws;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no server at {url}")
}

async fn next(ws: &mut Ws) -> Message {
    tokio::time::timeout(Duration::from_secs(5), ws.next())
        .await
        .expect("no message in 5 s")
        .unwrap()
        .unwrap()
}

async fn json(ws: &mut Ws) -> Value {
    match next(ws).await {
        Message::Text(t) => serde_json::from_str(&t).unwrap(),
        m => panic!("expected a text frame, got {m:?}"),
    }
}

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::text(v.to_string())).await.unwrap();
}

fn graph(kinds: &[&str]) -> Value {
    json!({"nodes": kinds.iter().enumerate().map(|(i, k)| json!({"id": i as u32 + 10, "type": k, "inputs": {}})).collect::<Vec<_>>()})
}

/// An `Error`'s code (protocol 20), or what came instead.
fn refusal(m: Value) -> String {
    match (m["type"].as_str(), m["code"].as_str()) {
        (Some("error"), Some(c)) => c.to_string(),
        _ => format!("not a coded error: {m}"),
    }
}

/// The types of messages up to and including the job's "done" or "failed" (binary frames as "<png N bytes>").
/// Messages until a "failed": that one.
async fn until_failed(ws: &mut Ws) -> Value {
    loop {
        if let Message::Text(t) = next(ws).await {
            let m: Value = serde_json::from_str(&t).unwrap();
            if m["type"] == "failed" {
                return m;
            }
        }
    }
}

async fn until_end(ws: &mut Ws) -> Vec<String> {
    let mut seen = vec![];
    loop {
        match next(ws).await {
            Message::Binary(b) => seen.push(format!("<{} bytes>", b.len())),
            Message::Text(t) => {
                let v: Value = serde_json::from_str(&t).unwrap();
                let ty = v["type"].as_str().unwrap().to_string();
                seen.push(ty.clone());
                if ty == "done" || ty == "failed" || ty == "interrupted" {
                    return seen;
                }
            }
            m => panic!("unexpected {m:?}"),
        }
    }
}

#[tokio::test]
async fn protocol() {
    let root = std::env::temp_dir().join(format!("pixelago-server-test-{}", std::process::id()));
    let (url, release) = start(&root).await;
    let mut a = connect(&url).await;

    let hello = json(&mut a).await;
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["protocol"], 28);
    let sample = hello["catalog"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["type"] == "Sample")
        .unwrap();
    assert_eq!(
        sample["inputs"][3],
        json!({"name": "seed", "kind": "num", "lo": 0, "hi": u32::MAX - 1, "default": 42})
    );
    assert_eq!(sample["category"], "Sampling");
    assert_eq!(sample["kind"], "sampling");
    let moss = hello["catalog"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["type"] == "Sample·MOSS-Image")
        .unwrap();
    let cfg = moss["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["name"] == "cfg")
        .unwrap();
    assert_eq!(
        (cfg["label"].as_str(), cfg["decimals"].as_u64(), cfg["default"].as_u64()),
        (None, Some(2), Some(250))
    );

    // the generic loaders, and the types that resolve them for each family (protocol 9)
    let cat = hello["catalog"].as_array().unwrap();
    let dit = cat.iter().find(|k| k["type"] == "LoadDiffusionModel").unwrap();
    assert_eq!(
        (
            dit["inputs"][0]["name"].as_str(),
            dit["inputs"][0]["folder"].as_str(),
            dit["category"].as_str()
        ),
        (Some("file"), Some("diffusion_models"), Some("Models"))
    );
    let moss_dit = cat
        .iter()
        .find(|k| k["type"] == "LoadDiffusionModel·MOSS-Image")
        .unwrap();
    assert_eq!(
        (moss_dit["resolves"].as_str(), moss_dit["family"].as_str()),
        (Some("LoadDiffusionModel"), Some("MOSS-Image"))
    );
    assert_eq!(
        moss_dit["outputs"][0]["port"],
        cat.iter().find(|k| k["type"] == "Sample·MOSS-Image").unwrap()["inputs"][0]["port"]
    );

    // file lists: model files by the names the loaders take, each with its family (read from its header) or why it
    // has none; only known folders
    send(&mut a, json!({"type": "list_files", "folder": "diffusion_models"})).await;
    let files = json(&mut a).await;
    assert_eq!(
        files["names"],
        json!(["diffusion_models/b.safetensors", "diffusion_models/sub/a.safetensors"])
    );
    assert_eq!(files["families"][0], json!({"Ok": "MOSS-Image"}));
    assert!(
        files["families"][1]["Err"]
            .as_str()
            .is_some_and(|m| m.contains("cannot be read")),
        "{files}"
    );
    send(&mut a, json!({"type": "list_files", "folder": "../"})).await;
    assert_eq!(refusal(json(&mut a).await), "no_folder");

    // uploads: a PNG is kept under its hash and listed in the input folder; a non-PNG or a short frame is refused
    let png_path = root.join("up.png");
    pixelago_engine::png::write_rgb(&png_path, &[255, 0, 0, 0, 255, 0], 2, 1).unwrap();
    let png = std::fs::read(&png_path).unwrap();
    send(&mut a, json!({"type": "upload", "name": "red.png", "bytes": png.len()})).await;
    a.send(Message::binary(png.clone())).await.unwrap();
    let up = json(&mut a).await;
    assert_eq!(up["type"], "uploaded");
    let file = up["file"].as_str().unwrap().to_string();
    assert!(file.starts_with("uploads/") && file.ends_with(".png"));
    assert_eq!(std::fs::read(root.join("input").join(&file)).unwrap(), png);
    send(
        &mut a,
        json!({"type": "upload", "name": "again.png", "bytes": png.len()}),
    )
    .await;
    a.send(Message::binary(png.clone())).await.unwrap();
    assert_eq!(json(&mut a).await["file"], file.as_str()); // the same image, the same file
    send(&mut a, json!({"type": "list_files", "folder": "input"})).await;
    assert_eq!(json(&mut a).await["names"], json!([file]));
    send(&mut a, json!({"type": "upload", "name": "x.png", "bytes": 3})).await;
    a.send(Message::binary(vec![1, 2, 3])).await.unwrap();
    assert_eq!(refusal(json(&mut a).await), "unreadable_file");
    send(&mut a, json!({"type": "upload", "name": "x.png", "bytes": 9})).await;
    a.send(Message::binary(vec![1, 2, 3])).await.unwrap();
    assert_eq!(refusal(json(&mut a).await), "unreadable_message");
    a.send(Message::binary(vec![1])).await.unwrap();
    assert_eq!(refusal(json(&mut a).await), "unreadable_message");
    // an image larger than the WebSocket library's own frame limit (16 MiB) and under the server's (64 MiB), in one
    // frame as the app sends it: taken, and the connection goes on
    let mut seed = 1u32;
    let noise: Vec<u8> = (0..2700 * 2700 * 3)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        })
        .collect();
    let big = pixelago_engine::png::encode_rgb(&noise, 2700, 2700).unwrap();
    assert!(
        big.len() > 16 << 20 && (big.len() as u64) < pixelago_engine::server::MAX_UPLOAD,
        "{}",
        big.len()
    );
    send(&mut a, json!({"type": "upload", "name": "big.png", "bytes": big.len()})).await;
    a.send(Message::binary(big.clone())).await.unwrap();
    let up = json(&mut a).await;
    assert_eq!(up["type"], "uploaded", "{up}");
    assert_eq!(
        std::fs::read(root.join("input").join(up["file"].as_str().unwrap()))
            .unwrap()
            .len(),
        big.len()
    );

    // the output folder newest first; an image as it is, or shrunk; names outside a folder refused
    send(&mut a, json!({"type": "list_files", "folder": "output"})).await;
    assert_eq!(json(&mut a).await["names"], json!(["a_00001.png", "a_00002.png"]));
    send(
        &mut a,
        json!({"type": "get_image", "folder": "output", "name": "a_00002.png", "max": 0}),
    )
    .await;
    let m = json(&mut a).await;
    assert_eq!(
        (m["type"].as_str(), m["w"].as_u64(), m["h"].as_u64()),
        (Some("image_data"), Some(64), Some(32))
    );
    assert_eq!(m["full"], json!([64, 32]));
    let Message::Binary(b) = next(&mut a).await else {
        panic!("no PNG")
    };
    assert_eq!(b.to_vec(), std::fs::read(root.join("output/a_00002.png")).unwrap());
    send(
        &mut a,
        json!({"type": "get_image", "folder": "output", "name": "a_00002.png", "max": 16}),
    )
    .await;
    let m = json(&mut a).await;
    assert_eq!(
        (m["w"].as_u64(), m["h"].as_u64(), m["max"].as_u64()),
        (Some(16), Some(8), Some(16))
    );
    assert_eq!(m["full"], json!([64, 32]), "its own size, not the small copy's");
    let Message::Binary(b) = next(&mut a).await else {
        panic!("no PNG")
    };
    assert_eq!(pixelago_engine::png::read_rgb(&b).unwrap().1, 16);
    for (folder, name) in [
        ("output", "../models/diffusion_models/b.safetensors"),
        ("models", "x.png"),
        ("output", "/etc/passwd"),
        ("output", "none.png"),
    ] {
        send(&mut a, json!({"type": "get_image", "folder": folder, "name": name})).await;
        assert_eq!(json(&mut a).await["type"], "error", "{folder}/{name}");
    }

    // graph files: saved, listed, loaded as they were; a name with a path refused
    let gf = json!({"nodes": [{"id": 1, "type": "Save", "inputs": {}}], "layout": {"1": [10.0, 20.0]}});
    send(&mut a, json!({"type": "save_graph", "name": "fox v2", "graph": gf})).await;
    assert_eq!(json(&mut a).await, json!({"type": "saved", "name": "fox v2"}));
    send(&mut a, json!({"type": "list_files", "folder": "graphs"})).await;
    assert_eq!(json(&mut a).await["names"], json!(["fox v2"]));
    send(&mut a, json!({"type": "load_graph", "name": "fox v2"})).await;
    assert_eq!(
        json(&mut a).await,
        json!({"type": "graph_file", "name": "fox v2", "graph": gf})
    );
    for bad in ["../x", "a/.b", ".hidden", ""] {
        send(&mut a, json!({"type": "save_graph", "name": bad, "graph": gf})).await;
        assert_eq!(json(&mut a).await["type"], "error", "{bad:?}");
    }
    send(&mut a, json!({"type": "load_graph", "name": "missing"})).await;
    assert_eq!(json(&mut a).await["type"], "error");

    // a preview's JSON comes right before its RGB bytes
    send(&mut a, json!({"type": "submit", "graph": graph(&["Peek"])})).await;
    assert_eq!(
        until_end(&mut a).await,
        [
            "queued",
            "started",
            "accepted",
            "node_start",
            "preview",
            "<6 bytes>",
            "progress",
            "image",
            "<4 bytes>",
            "node_done",
            "done"
        ]
    );

    // images shown and not saved: which input each came in by, no path, its PNG right after
    send(&mut a, json!({"type": "submit", "graph": graph(&["Compare"])})).await;
    let mut shown = vec![];
    loop {
        let v = json(&mut a).await;
        if v["type"] == "image" {
            assert_eq!((&v["path"], &v["bytes"]), (&json!(""), &json!(2)));
            shown.push(v["input"].as_str().unwrap().to_string());
            assert!(matches!(a.next().await, Some(Ok(Message::Binary(b))) if b.len() == 2));
        }
        if v["type"] == "done" {
            break;
        }
    }
    assert_eq!(shown, ["image_a", "image_b"]);

    // a video saved: what it holds, and its first frame right after (the file is got when it is wanted)
    send(&mut a, json!({"type": "submit", "graph": graph(&["Film"])})).await;
    loop {
        let v = json(&mut a).await;
        assert_ne!(v["type"], "done", "no video was told of");
        if v["type"] == "video" {
            assert_eq!((&v["bytes"], &v["size"]), (&json!(3), &json!(1u64 << 33)));
            assert_eq!(
                (&v["w"], &v["h"], &v["frames"]),
                (&json!(1344), &json!(768), &json!(124))
            );
            assert_eq!((&v["fps"], &v["sound"]), (&json!(24.0), &json!(true)));
            assert!(v["path"].as_str().unwrap().ends_with("x.mp4"));
            assert_eq!(v["name"], "x.mp4");
            assert!(matches!(a.next().await, Some(Ok(Message::Binary(b))) if b.len() == 3));
            break;
        }
    }
    assert_eq!(json(&mut a).await["type"], "done");
    send(&mut a, json!({"type": "list_history"})).await;
    let h = json(&mut a).await;
    let last = &h["runs"][0];
    assert!(last["videos"][0].as_str().unwrap().ends_with("x.mp4"), "{last}");
    assert!(last.get("images").is_none(), "{last}");

    // a job, in order; the image's JSON comes right before its PNG
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    assert_eq!(
        until_end(&mut a).await,
        [
            "queued",
            "started",
            "accepted",
            "node_start",
            "progress",
            "image",
            "<4 bytes>",
            "node_done",
            "done"
        ]
    );

    // a conversation: its text as it comes, then its answer, then done; one that fails
    send(
        &mut a,
        json!({"type": "chat", "model": "lm", "messages": [{"role": "user", "content": "Hello"}],
               "tools": ["{\"type\": \"function\", \"function\": {\"name\": \"echo\"}}"]}),
    )
    .await;
    let mut seen = vec![];
    let mut answer = Value::Null;
    loop {
        let Message::Text(t) = next(&mut a).await else {
            panic!("a binary frame in a chat")
        };
        let m: Value = serde_json::from_str(&t).unwrap();
        seen.push(m["type"].as_str().unwrap().to_string());
        match m["type"].as_str().unwrap() {
            "chat_delta" => assert_eq!(m["thinking"], seen.len() == 3),
            "chat_done" => answer = m,
            "done" => break,
            _ => {}
        }
    }
    assert_eq!(
        seen,
        ["queued", "started", "chat_delta", "chat_delta", "chat_done", "done"]
    );
    assert_eq!(
        (&answer["thinking"], &answer["content"], &answer["prompt_run"]),
        (&json!("hm"), &json!("Hello"), &json!(4))
    );
    assert_eq!(
        answer["calls"],
        json!([{"name": "echo", "arguments": [["text", "Hello"], ["times", 2]]}]),
        "a call's arguments keep their order"
    );
    send(
        &mut a,
        json!({"type": "chat", "model": "missing", "messages": [{"role": "user", "content": "Hello"}]}),
    )
    .await;
    let last = until_failed(&mut a).await;
    assert!(last["error"].as_str().unwrap().contains("missing"), "{last}");

    // rejected, failed, unreadable
    send(&mut a, json!({"type": "submit", "graph": {"nodes": []}})).await;
    let seen = until_end(&mut a).await;
    assert_eq!(seen, ["queued", "started", "rejected", "done"]);
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save", "Fail"])})).await;
    let last = until_failed(&mut a).await;
    assert_eq!(last["node"], 11, "the failure names the node that was running");
    // a panic in the engine fails its job, and the server goes on running jobs
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save", "Panic"])})).await;
    let last = until_failed(&mut a).await;
    assert_eq!(
        (last["node"].as_u64(), last["error"].as_str(), last["code"].as_str()),
        (Some(11), Some("internal error: a bug"), Some("internal"))
    );
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    assert_eq!(until_end(&mut a).await.last().map(String::as_str), Some("done"));
    send(&mut a, json!({"type": "launch"})).await;
    assert_eq!(refusal(json(&mut a).await), "unreadable_message");
    send(&mut a, json!({"type": "submit", "graph": {"nodes": [{"id": "x"}]}})).await;
    assert_eq!(refusal(json(&mut a).await), "unreadable_message");

    // cancelling: a waiting job is removed, by any connection; its own hears too
    let mut b = connect(&url).await;
    json(&mut b).await; // hello
    send(&mut a, json!({"type": "submit", "graph": graph(&["Hold"])})).await;
    let q1 = json(&mut a).await;
    assert_eq!((q1["type"].as_str(), q1["ahead"].as_u64()), (Some("queued"), Some(0)));
    assert!(q1["job"].is_u64());
    for ty in ["started", "accepted", "node_start"] {
        assert_eq!(json(&mut a).await["type"], ty); // then the runner holds
    }
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    let q2 = json(&mut a).await;
    let j2 = q2["job"].as_u64().unwrap();
    assert_eq!(q2["ahead"], 0); // the held job is running, not waiting
    send(&mut b, json!({"type": "cancel", "job": j2})).await;
    assert_eq!(json(&mut b).await, json!({"type": "cancelled", "job": j2})); // a's job, cancelled from b
    assert_eq!(json(&mut a).await, json!({"type": "cancelled", "job": j2}));

    // b's job runs after the held one; b hears only its own job, a hears only the rest of j1
    send(&mut b, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    let qb = json(&mut b).await;
    assert_eq!(qb["ahead"], 0);
    release.send(()).unwrap();
    assert_eq!(
        until_end(&mut a).await,
        ["progress", "image", "<4 bytes>", "node_done", "done"]
    );
    let rest = until_end(&mut b).await;
    assert_eq!(rest[0], "started");
    assert_eq!(rest.last().unwrap(), "done");
    // the cancelled job never ran: nothing more arrives on a
    assert!(
        tokio::time::timeout(Duration::from_millis(300), a.next())
            .await
            .is_err()
    );

    // stopping: a running job is stopped by any connection, says "stopping" first (to both), and ends
    // "interrupted"; the next job is not stopped
    send(&mut a, json!({"type": "submit", "graph": graph(&["Hold", "Save"])})).await;
    let j3 = json(&mut a).await["job"].as_u64().unwrap();
    for ty in ["started", "accepted", "node_start"] {
        assert_eq!(json(&mut a).await["type"], ty);
    }
    send(&mut b, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    assert_eq!(json(&mut b).await["ahead"], 0);
    send(&mut b, json!({"type": "cancel", "job": j3})).await;
    assert_eq!(until_end(&mut a).await, ["stopping", "interrupted"]);
    let rest = until_end(&mut b).await;
    assert_eq!(&rest[..2], ["stopping", "started"]);
    assert_eq!(rest.last().unwrap(), "done");
    send(&mut a, json!({"type": "cancel", "job": j3})).await;
    assert_eq!(refusal(json(&mut a).await), "not_found"); // over
    let _ = std::fs::remove_dir_all(&root);
}

/// The queue as a watcher sees it: (running job, waiting jobs).
async fn queue(ws: &mut Ws) -> (Option<u64>, Vec<u64>) {
    loop {
        let v = json(ws).await;
        if v["type"] == "queue" {
            let ids = |x: &Value| x["job"].as_u64().unwrap();
            return (
                v.get("running").map(ids),
                v["waiting"].as_array().unwrap().iter().map(ids).collect(),
            );
        }
    }
}

#[tokio::test]
async fn queue_and_history() {
    let root = std::env::temp_dir().join(format!("pixelago-queue-test-{}", std::process::id()));
    let (url, release) = start(&root).await;
    let mut a = connect(&url).await;
    json(&mut a).await; // hello
    let mut w = connect(&url).await;
    json(&mut w).await;
    send(&mut w, json!({"type": "watch_queue"})).await;
    assert_eq!(queue(&mut w).await, (None, vec![]));

    // a held job runs; four wait behind it, labelled, marked as a's own (not w's)
    send(
        &mut a,
        json!({"type": "submit", "graph": graph(&["Hold"]), "label": "first"}),
    )
    .await;
    let j1 = json(&mut a).await["job"].as_u64().unwrap();
    let mut ids = vec![];
    for k in 0..4 {
        send(
            &mut a,
            json!({"type": "submit", "graph": graph(&["Save"]), "label": format!("run {k}")}),
        )
        .await;
        loop {
            let v = json(&mut a).await;
            if v["type"] == "queued" {
                ids.push(v["job"].as_u64().unwrap());
                break;
            }
        }
    }
    let mut seen = queue(&mut w).await;
    while seen != (Some(j1), ids.clone()) {
        seen = queue(&mut w).await;
    }
    // a, watching too, sees its jobs marked as its own
    send(&mut a, json!({"type": "watch_queue"})).await;
    let mine = loop {
        let v = json(&mut a).await;
        if v["type"] == "queue" {
            break v;
        }
    };
    assert_eq!(mine["running"]["label"], "first");
    assert!(mine["waiting"].as_array().unwrap().iter().all(|j| j["mine"] == true));

    // the last moves to the front; the second is cancelled by w
    send(&mut w, json!({"type": "move_job", "job": ids[3], "to": 0})).await;
    assert_eq!(queue(&mut w).await, (Some(j1), vec![ids[3], ids[0], ids[1], ids[2]]));
    send(&mut w, json!({"type": "move_job", "job": 999, "to": 0})).await;
    assert_eq!(json(&mut w).await["type"], "error");
    send(&mut w, json!({"type": "cancel", "job": ids[1]})).await;
    assert_eq!(json(&mut w).await, json!({"type": "cancelled", "job": ids[1]}));
    assert_eq!(queue(&mut w).await, (Some(j1), vec![ids[3], ids[0], ids[2]]));

    // released, the rest run in the new order; each run is reported to the watchers, and kept
    release.send(()).unwrap();
    let mut ran = vec![];
    while ran.len() < 4 {
        let v = json(&mut w).await;
        if v["type"] == "ran" {
            assert_eq!(v["run"]["outcome"], "done");
            ran.push(v["run"]["job"].as_u64().unwrap());
        }
    }
    assert_eq!(ran, [j1, ids[3], ids[0], ids[2]]);
    send(&mut w, json!({"type": "list_history"})).await;
    let h = loop {
        let v = json(&mut w).await;
        if v["type"] == "history" {
            break v;
        }
    };
    let runs = h["runs"].as_array().unwrap();
    assert_eq!(
        runs.iter().map(|r| r["job"].as_u64().unwrap()).collect::<Vec<_>>(),
        [ids[2], ids[0], ids[3], j1],
        "newest first"
    );
    assert_eq!(runs[0]["label"], "run 2");
    assert_eq!(runs[0]["images"], json!(["x.png"]));
    send(&mut w, json!({"type": "get_run", "job": ids[3]})).await;
    let r = loop {
        let v = json(&mut w).await;
        if v["type"] == "run_graph" {
            break v;
        }
    };
    assert_eq!(r["graph"]["nodes"][0]["type"], "Save");
    send(&mut w, json!({"type": "get_run", "job": 999})).await;
    assert_eq!(json(&mut w).await["type"], "error");

    // the history is a file in the output folder, one run a line
    let text = std::fs::read_to_string(root.join("output/history.jsonl")).unwrap();
    assert_eq!(text.lines().count(), 4);
    let _ = std::fs::remove_dir_all(&root);
}

/// The next state of the queue: the running job, those waiting, and whether it is paused.
async fn queue_state(ws: &mut Ws) -> (Option<u64>, Vec<u64>, bool) {
    let v = until_type(ws, "queue").await;
    let ids = |x: &Value| x["job"].as_u64().unwrap();
    let waiting = v["waiting"].as_array().unwrap().iter().map(ids).collect();
    (v.get("running").map(ids), waiting, v["paused"] == true)
}

/// Paused, the queue lets the running job end and starts no other but a conversation, and memory can be freed; what
/// waits when the engine stops waits again when it starts, the job that ran first, until the queue is resumed.
#[tokio::test]
async fn the_queue_pauses_and_outlives_the_engine() {
    let root = std::env::temp_dir().join(format!("pixelago-pause-test-{}", std::process::id()));
    let (url, release) = start(&root.join("a")).await;
    let mut a = connect(&url).await;
    json(&mut a).await; // hello
    send(&mut a, json!({"type": "watch_queue"})).await;
    assert_eq!(queue_state(&mut a).await, (None, vec![], false));
    let submit = |kind: &str| json!({"type": "submit", "graph": graph(&[kind]), "label": kind});
    let file = |of: &str| root.join(of).join("output/queue.jsonl");

    // (jobs are numbered from 1) one runs, three wait, and the last of them goes first
    send(&mut a, submit("Hold")).await;
    while queue_state(&mut a).await != (Some(1), vec![], false) {}
    for _ in 0..3 {
        send(&mut a, submit("Save")).await;
    }
    send(&mut a, json!({"type": "move_job", "job": 4, "to": 0})).await;
    while queue_state(&mut a).await != (Some(1), vec![4, 2, 3], false) {}
    let stopped = std::fs::read(file("a")).unwrap();

    // paused: the running one ends, the rest wait; a conversation is answered
    send(&mut a, json!({"type": "pause_queue", "paused": true})).await;
    assert_eq!(queue_state(&mut a).await, (Some(1), vec![4, 2, 3], true));
    let paused = std::fs::read(file("a")).unwrap();
    release.send(()).unwrap();
    assert_eq!(queue_state(&mut a).await, (None, vec![4, 2, 3], true));
    send(&mut a, json!({"type": "free_memory"})).await;
    until_type(&mut a, "unloaded").await;
    send(
        &mut a,
        json!({"type": "chat", "model": "m", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    until_type(&mut a, "chat_done").await;
    // resumed by a connection that does not watch, which is answered
    let mut b = connect(&url).await;
    json(&mut b).await;
    send(&mut b, json!({"type": "pause_queue", "paused": false, "id": 9})).await;
    let v = json(&mut b).await;
    assert_eq!(
        (&v["type"], &v["re"], v.get("paused")),
        (&json!("queue"), &json!(9), None)
    );
    while queue_state(&mut a).await != (None, vec![], false) {}
    // (nothing waits: nothing is kept)
    assert!(!file("a").exists());

    // the engine stopped as the first job ran: it starts with the four, paused, and new jobs are numbered after them
    let kept = stopped.clone();
    let (url, release) = start_with(&root.join("b"), "127.0.0.1:0", move |s| {
        std::fs::write(s.output.as_ref().unwrap().path().join("queue.jsonl"), kept).unwrap();
    })
    .await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_queue"})).await;
    let v = until_type(&mut a, "queue").await;
    assert_eq!(
        (&v["waiting"][0]["label"], v["waiting"][0].get("mine")),
        (&json!("Hold"), None)
    );
    send(&mut a, submit("Save")).await;
    assert_eq!(queue_state(&mut a).await, (None, vec![1, 4, 2, 3, 5], true));
    send(&mut a, json!({"type": "pause_queue", "paused": false})).await;
    while queue_state(&mut a).await != (Some(1), vec![4, 2, 3, 5], false) {}
    let twice = std::fs::read(file("b")).unwrap();
    release.send(()).unwrap();
    while queue_state(&mut a).await != (None, vec![], false) {}
    send(&mut a, json!({"type": "list_history"})).await;
    assert_eq!(until_type(&mut a, "history").await["runs"].as_array().unwrap().len(), 5);

    // told to go on by itself, it does, unless it was paused; a job it stopped at twice has failed
    for (kept, first, runs) in [(stopped, Some(1), 0), (twice, None, 1)] {
        let (url, release) = start_with(&root.join("c"), "127.0.0.1:0", move |s| {
            std::fs::write(s.output.as_ref().unwrap().path().join("queue.jsonl"), kept).unwrap();
            s.resume = true;
        })
        .await;
        let mut a = connect(&url).await;
        json(&mut a).await;
        send(&mut a, json!({"type": "watch_queue"})).await;
        if first.is_some() {
            while queue_state(&mut a).await.0 != first {}
        }
        send(&mut a, json!({"type": "list_history"})).await;
        let h = until_type(&mut a, "history").await;
        let failed: Vec<&Value> = h["runs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["outcome"] == "failed")
            .collect();
        assert_eq!(failed.len(), runs, "{h}");
        assert!(
            failed
                .iter()
                .all(|r| r["job"] == 1 && r["error"].as_str().unwrap().contains("twice"))
        );
        let _ = release.send(());
        send(&mut a, json!({"type": "watch_queue"})).await;
        while queue_state(&mut a).await != (None, vec![], false) {}
    }
    let (url, _release) = start_with(&root.join("d"), "127.0.0.1:0", move |s| {
        std::fs::write(s.output.as_ref().unwrap().path().join("queue.jsonl"), paused).unwrap();
        s.resume = true;
    })
    .await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_queue"})).await;
    assert_eq!(queue_state(&mut a).await, (None, vec![1, 4, 2, 3], true));
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn cache_watch() {
    let root = std::env::temp_dir().join(format!("pixelago-cache-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    let mut b = connect(&url).await;
    json(&mut a).await;
    json(&mut b).await;
    // the runner's cache now (the stand-in's before any run)...
    send(&mut a, json!({"type": "watch_cache"})).await;
    assert_eq!(json(&mut a).await, json!({"type": "cache", "keys": [], "texts": []}));
    // ...and after each run, before the job's last message; a connection not watching hears nothing of it
    send(&mut b, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    assert_eq!(
        json(&mut a).await,
        json!({"type": "cache", "keys": [[0, 1, 2, 0]], "texts": ["1 runs"]})
    );
    let seen = until_end(&mut b).await;
    assert!(!seen.iter().any(|t| t == "cache"), "{seen:?}");
    assert!(
        tokio::time::timeout(Duration::from_millis(200), a.next())
            .await
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn variables_library() {
    let root = std::env::temp_dir().join(format!("pixelago-vars-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    let mut b = connect(&url).await;
    json(&mut a).await;
    json(&mut b).await;
    // none kept yet: null
    send(&mut a, json!({"type": "watch_variables"})).await;
    assert_eq!(json(&mut a).await, json!({"type": "variables", "library": null}));
    // b saves: answered with it, and a (watching) hears it
    let lib = json!({"global": [{"name": "subject", "value": "a fox"}], "environments": []});
    send(&mut b, json!({"type": "save_variables", "library": lib})).await;
    assert_eq!(json(&mut b).await, json!({"type": "variables", "library": lib}));
    assert_eq!(json(&mut a).await, json!({"type": "variables", "library": lib}));
    // kept on disk, out of the graphs' list
    send(&mut b, json!({"type": "watch_variables"})).await;
    assert_eq!(json(&mut b).await, json!({"type": "variables", "library": lib}));
    send(&mut b, json!({"type": "list_files", "folder": "graphs"})).await;
    assert_eq!(json(&mut b).await["names"], json!([]));
    // a's own save is answered once (not again as a watcher)
    send(&mut a, json!({"type": "save_variables", "library": {}})).await;
    assert_eq!(json(&mut a).await, json!({"type": "variables", "library": {}}));
    assert_eq!(json(&mut b).await, json!({"type": "variables", "library": {}}));
    assert!(
        tokio::time::timeout(Duration::from_millis(200), a.next())
            .await
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// The next message of type `ty`, skipping others (what a watcher hears comes when the file system tells).
async fn until_type(ws: &mut Ws, ty: &str) -> Value {
    loop {
        if let Message::Text(t) = next(ws).await {
            let m: Value = serde_json::from_str(&t).unwrap();
            if m["type"] == ty {
                return m;
            }
        }
    }
}

fn tree(folder: &Value) -> Vec<String> {
    folder["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["path"].as_str().unwrap().to_string())
        .collect()
}

/// This machine's address on its network, as another machine would reach it: a UDP socket's own address once
/// "connected" to a documentation address, which sends nothing (none, and a test of such connections has nothing to
/// try).
fn network_address() -> Option<std::net::IpAddr> {
    let ip = std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|u| u.connect("192.0.2.1:9").and(u.local_addr()))
        .ok()
        .map(|a| a.ip())
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified());
    if ip.is_none() {
        eprintln!("no network address: skipped");
    }
    ip
}

/// Whether the connection ends within 5 s (whatever it still sends first).
async fn ends(ws: &mut Ws) -> bool {
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(Ok(_)) = ws.next().await {}
    })
    .await
    .is_ok()
}

/// (protocol 22) The token is replaced from this machine only: connections from elsewhere end, one with a job running
/// and the log watched too, the old token is refused and the new one, kept in its file, taken.
#[tokio::test]
async fn a_replaced_token_ends_the_connections_from_other_machines() {
    let Some(ip) = network_address() else { return };
    let root = std::env::temp_dir().join(format!("pixelago-replace-test-{}", std::process::id()));
    let file = root.join("token");
    let kept = file.clone();
    let (url, release) = start_with(&root, "0.0.0.0:0", move |s| s.token_file = Some(kept)).await;
    let port = url.rsplit(':').next().unwrap();
    let (near, far) = (format!("ws://127.0.0.1:{port}"), format!("ws://{ip}:{port}"));
    let mut a = connect(&far).await;
    json(&mut a).await;
    let mut stranger = connect(&far).await;
    json(&mut stranger).await;
    send(&mut a, json!({"type": "access", "token": "secret"})).await;
    assert_eq!(until_type(&mut a, "access").await["write"], true);
    send(&mut a, json!({"type": "new_token"})).await;
    assert_eq!(refusal(until_type(&mut a, "error").await), "no_access");
    send(&mut a, json!({"type": "watch_log"})).await;
    until_type(&mut a, "log").await;
    send(&mut a, json!({"type": "submit", "graph": graph(&["Hold"])})).await;
    until_type(&mut a, "node_start").await;

    let mut b = connect(&near).await;
    json(&mut b).await;
    send(&mut b, json!({"type": "new_token"})).await;
    let new = until_type(&mut b, "token").await["token"].as_str().unwrap().to_string();
    assert_eq!(std::fs::read_to_string(&file).unwrap().trim(), new);
    assert!(ends(&mut a).await && ends(&mut stranger).await);
    // (this machine's stays)
    send(&mut b, json!({"type": "access", "token": ""})).await;
    assert_eq!(
        until_type(&mut b, "access").await,
        json!({"type": "access", "write": true, "local": true, "renew": true})
    );
    release.send(()).unwrap();

    let mut a = connect(&far).await;
    json(&mut a).await;
    for (t, taken) in [("secret", false), (new.as_str(), true)] {
        send(&mut a, json!({"type": "access", "token": t})).await;
        assert_eq!(until_type(&mut a, "access").await["write"], taken);
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// A token given with `--token` is not the engine's to replace.
#[tokio::test]
async fn a_given_token_is_not_replaced() {
    let root = std::env::temp_dir().join(format!("pixelago-given-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "new_token"})).await;
    let m = until_type(&mut a, "error").await;
    assert!(m["message"].as_str().unwrap().contains("--token"), "{m}");
    let _ = std::fs::remove_dir_all(&root);
}

/// Behind a proxy every connection comes from this machine: one with a proxy's header needs the token, and with
/// `require_token` all do (a web page may then have the proxy's name too).
#[tokio::test]
async fn a_connection_through_a_proxy_needs_the_token() {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let root = std::env::temp_dir().join(format!("pixelago-proxy-test-{}", std::process::id()));
    let with = |url: &str, headers: &[(&'static str, &str)]| {
        let mut r = url.into_client_request().unwrap();
        for (k, v) in headers {
            r.headers_mut().insert(*k, v.parse().unwrap());
        }
        r
    };
    let page = [("host", "engine.example"), ("origin", "https://engine.example")];
    let (url, _release) = start(&root).await;
    connect(&url).await;
    let (mut a, _) = tokio_tungstenite::connect_async(with(&url, &[("x-forwarded-for", "192.0.2.7")]))
        .await
        .unwrap();
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_queue"})).await;
    assert_eq!(refusal(json(&mut a).await), "no_access");
    assert!(tokio_tungstenite::connect_async(with(&url, &page)).await.is_err());

    let (url, _release) = start_with(&root, "127.0.0.1:0", |s| s.require_token = true).await;
    let mut b = connect(&url).await;
    json(&mut b).await;
    send(&mut b, json!({"type": "watch_queue"})).await;
    assert_eq!(refusal(json(&mut b).await), "no_access");
    send(&mut b, json!({"type": "access", "token": "secret"})).await;
    assert_eq!(
        until_type(&mut b, "access").await,
        json!({"type": "access", "write": true, "local": false})
    );
    assert!(tokio_tungstenite::connect_async(with(&url, &page)).await.is_ok());
    let _ = std::fs::remove_dir_all(&root);
}

/// With a certificate: a WebSocket and a page over TLS; without TLS, this machine still connects, another is told to
/// use it; and the certificate is read again once its file changes. (The certificate and its key, in tests/data, are
/// for "localhost" and only for this test.)
#[tokio::test]
async fn tls() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName, pem::PemObject};
    use tokio_rustls::rustls::{ClientConfig, RootCertStore, crypto::aws_lc_rs};
    let root = std::env::temp_dir().join(format!("pixelago-tls-test-{}", std::process::id()));
    let keep = std::env::temp_dir().join(format!("pixelago-tls-files-{}", std::process::id()));
    std::fs::create_dir_all(&keep).unwrap();
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let (cert, key) = (keep.join("cert.pem"), keep.join("key.pem"));
    std::fs::copy(data.join("localhost-test-cert.pem"), &cert).unwrap();
    std::fs::copy(data.join("localhost-test-key.pem"), &key).unwrap();
    let t = pixelago_engine::tls::Tls::open(cert.clone(), key).unwrap();
    let (url, _release) = start_with(&root, "0.0.0.0:0", move |s| s.tls = Some(Arc::new(t))).await;
    let port: u16 = url.rsplit(':').next().unwrap().parse().unwrap();

    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from_pem_file(&cert).unwrap()).unwrap();
    let client = ClientConfig::builder_with_provider(Arc::new(aws_lc_rs::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client));
    let open = || async {
        let s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        connector.connect(ServerName::try_from("localhost").unwrap(), s).await
    };
    // (retried: the server starts beside the test)
    connect(&format!("ws://127.0.0.1:{port}")).await;
    for _ in 0..2 {
        let (mut ws, _) = tokio_tungstenite::client_async(format!("wss://localhost:{port}/"), open().await.unwrap())
            .await
            .unwrap();
        let Some(Ok(Message::Text(hello))) = ws.next().await else {
            panic!("no hello")
        };
        assert!(hello.contains("\"type\":\"hello\""));
        // a certificate that cannot be read leaves the last one in use
        std::fs::write(&cert, "not a certificate").unwrap();
    }
    let mut page = open().await.unwrap();
    page.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut got = String::new();
    page.read_to_string(&mut got).await.unwrap();
    assert!(got.starts_with("HTTP/1.1 200 OK") && got.contains("</html>"), "{got}");
    // another certificate: the one the client trusts is no longer shown
    std::fs::copy(data.join("localhost-test-cert-2.pem"), &cert).unwrap();
    assert!(open().await.is_err());
    if let Some(ip) = network_address() {
        let mut s = TcpStream::connect((ip, port)).await.unwrap();
        s.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap();
        let mut got = String::new();
        s.read_to_string(&mut got).await.unwrap();
        assert!(got.starts_with("HTTP/1.1 400") && got.contains("wss://"), "{got}");
    }
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&keep);
}

/// Protocol 16: a folder's tree is watched (changes made outside the engine too), files are moved, renamed, copied
/// and deleted to the trash, which restores and empties; each connection watching hears the moves and deletes.
#[tokio::test]
async fn a_connection_from_another_machine_does_nothing_without_the_token() {
    let Some(ip) = network_address() else { return };
    let root = std::env::temp_dir().join(format!("pixelago-access-test-{}", std::process::id()));
    let (url, _release) = start_on(&root, &format!("{ip}:0")).await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "access", "token": ""})).await;
    assert_eq!(
        json(&mut a).await,
        json!({"type": "access", "write": false, "local": false})
    );
    // (protocol 19) nothing but the token: no folder read, no job, no workflow saved, no upload
    let refused = |m: Value| refusal(m) == "no_access";
    for m in [
        json!({"type": "watch_folder", "root": "graphs"}),
        json!({"type": "new_folder", "root": "graphs", "path": "x"}),
        json!({"type": "submit", "graph": graph(&["Num"])}),
        json!({"type": "watch_queue"}),
        json!({"type": "get_file", "root": "graphs", "path": "g.json", "offset": 0}),
        json!({"type": "save_graph", "name": "g", "graph": graph(&["Num"])}),
        json!({"type": "upload", "name": "a.png", "bytes": 3}),
    ] {
        send(&mut a, m.clone()).await;
        let got = json(&mut a).await;
        assert!(refused(got.clone()), "{m}: {got}");
    }
    a.send(Message::binary(vec![1u8, 2, 3])).await.unwrap();
    assert!(refused(json(&mut a).await), "an upload's bytes");
    assert!(!root.join("graphs").join("g.json").exists(), "nothing saved");
    send(&mut a, json!({"type": "access", "token": "wrong"})).await;
    assert_eq!(until_type(&mut a, "access").await["write"], false);
    send(&mut a, json!({"type": "access", "token": "secret"})).await;
    assert_eq!(
        until_type(&mut a, "access").await,
        json!({"type": "access", "write": true, "local": false})
    );
    // with it, anything
    send(&mut a, json!({"type": "watch_folder", "root": "graphs"})).await;
    assert_eq!(until_type(&mut a, "folder").await["type"], "folder");
    send(&mut a, json!({"type": "new_folder", "root": "graphs", "path": "x"})).await;
    assert_eq!(until_type(&mut a, "made").await["path"], "x");
    send(&mut a, json!({"type": "watch_queue"})).await;
    assert_eq!(until_type(&mut a, "queue").await["type"], "queue");
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn models_are_managed() {
    let root = std::env::temp_dir().join(format!("pixelago-models-test-{}", std::process::id()));
    let (url, release) = start(&root).await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    // the model folders there are, their models with their families; not other files
    send(&mut a, json!({"type": "watch_folder", "root": "models"})).await;
    let f = until_type(&mut a, "folder").await;
    assert_eq!(
        tree(&f),
        [
            "diffusion_models",
            "diffusion_models/sub",
            "latent_upscale_models",
            "loras",
            "model_patches",
            "text_encoders",
            "vae",
            "diffusion_models/b.safetensors",
            "diffusion_models/sub/a.safetensors"
        ]
    );
    let b = f["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["path"] == "diffusion_models/b.safetensors");
    assert_eq!(b.unwrap()["family"], "MOSS-Image");
    // a workflow names b; renaming b with rewrite changes it
    send(
        &mut a,
        json!({"type": "save_graph", "name": "fox", "graph": {"nodes": [
            {"id": 1, "type": "LoadDiffusionModel", "inputs": {"file": "diffusion_models/b.safetensors"}}
        ]}}),
    )
    .await;
    until_type(&mut a, "saved").await;
    send(&mut a, json!({"type": "model_uses"})).await;
    assert_eq!(
        until_type(&mut a, "model_uses").await["uses"],
        json!({"diffusion_models/b.safetensors": ["fox"]})
    );
    // the model folders stay; models go into them, nowhere else
    for bad in [
        json!({"type": "rename_file", "root": "models", "path": "diffusion_models", "name": "x"}),
        json!({"type": "delete_files", "root": "models", "paths": ["diffusion_models"]}),
        json!({"type": "move_files", "root": "models", "paths": ["diffusion_models/b.safetensors"], "to": ""}),
        json!({"type": "new_folder", "root": "models", "path": "checkpoints"}),
        json!({"type": "rename_file", "root": "models", "path": "diffusion_models/b.safetensors", "name": "b.txt"}),
    ] {
        send(&mut a, bad.clone()).await;
        assert_eq!(until_type(&mut a, "error").await["type"], "error", "{bad}");
    }
    send(
        &mut a,
        json!({"type": "rename_file", "root": "models", "path": "diffusion_models/b.safetensors", "name": "c.safetensors", "rewrite": true}),
    )
    .await;
    assert_eq!(
        until_type(&mut a, "moved").await,
        json!({"type": "moved", "root": "models", "moves": [["diffusion_models/b.safetensors", "diffusion_models/c.safetensors"]], "rewritten": ["fox"]})
    );
    send(&mut a, json!({"type": "load_graph", "name": "fox"})).await;
    assert_eq!(
        until_type(&mut a, "graph_file").await["graph"]["nodes"][0]["inputs"]["file"],
        "diffusion_models/c.safetensors"
    );
    // a move without rewrite leaves the workflows
    send(
        &mut a,
        json!({"type": "move_files", "root": "models", "paths": ["diffusion_models/c.safetensors"], "to": "diffusion_models/sub"}),
    )
    .await;
    assert_eq!(until_type(&mut a, "moved").await.get("rewritten"), None);
    // a model a running job loads stays where it is
    let mut g = graph(&["Hold"]);
    g["nodes"][0]["inputs"] = json!({"file": "diffusion_models/sub/a.safetensors"});
    send(&mut a, json!({"type": "submit", "graph": g, "label": "held"})).await;
    until_type(&mut a, "started").await;
    send(
        &mut a,
        json!({"type": "delete_files", "root": "models", "paths": ["diffusion_models/sub"]}),
    )
    .await;
    let e = until_type(&mut a, "error").await;
    assert!(e["message"].as_str().unwrap().contains("held"), "{e}");
    release.send(()).unwrap();
    until_type(&mut a, "done").await;
    send(
        &mut a,
        json!({"type": "delete_files", "root": "models", "paths": ["diffusion_models/sub/a.safetensors"]}),
    )
    .await;
    assert_eq!(
        until_type(&mut a, "deleted").await["paths"][0],
        "diffusion_models/sub/a.safetensors"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Protocol 16: the input and output folders list the kinds of file Pixelago knows; outputs are copied into the input
/// folder (a file of the same content there used as it is); an upload may keep its own name; an input a job loads
/// stays where it is.
#[tokio::test]
async fn inputs_and_outputs_are_managed() {
    let root = std::env::temp_dir().join(format!("pixelago-media-test-{}", std::process::id()));
    let (url, release) = start(&root).await;
    std::fs::create_dir_all(root.join("output/portraits")).unwrap();
    std::fs::write(root.join("output/portraits/a_00001.png"), b"not the same").unwrap();
    std::fs::write(root.join("output/notes.md"), b"x").unwrap();
    // (a folder of another program's files: not shown, not deleted)
    std::fs::create_dir_all(root.join("input/tok/sub")).unwrap();
    std::fs::write(root.join("input/tok/sub/vocab.json"), b"x").unwrap();
    std::fs::write(root.join("output/song.flac"), b"x").unwrap();
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_folder", "root": "output"})).await;
    assert_eq!(
        tree(&until_type(&mut a, "folder").await),
        [
            "portraits",
            "a_00001.png",
            "a_00002.png",
            "portraits/a_00001.png",
            "song.flac"
        ]
    );
    send(&mut a, json!({"type": "watch_folder", "root": "input"})).await;
    assert_eq!(tree(&until_type(&mut a, "folder").await), Vec::<String>::new());
    // copied in; again: the same file is used; another of that name goes beside it
    let copy = |paths: Value, to: &str| json!({"type": "copy_files", "from_root": "output", "paths": paths, "root": "input", "to": to});
    send(&mut a, copy(json!(["a_00001.png"]), "")).await;
    assert_eq!(
        until_type(&mut a, "copied").await,
        json!({"type": "copied", "root": "input", "copies": [["a_00001.png", "a_00001.png"]]})
    );
    send(&mut a, copy(json!(["a_00001.png", "portraits/a_00001.png"]), "")).await;
    assert_eq!(
        until_type(&mut a, "copied").await["copies"],
        json!([
            ["a_00001.png", "a_00001.png"],
            ["portraits/a_00001.png", "a_00001 copy.png"]
        ])
    );
    assert_eq!(
        std::fs::read(root.join("input/a_00001 copy.png")).unwrap(),
        b"not the same"
    );
    // only from output to input; only files it lists; names keep a kind's extension
    for bad in [
        json!({"type": "copy_files", "from_root": "input", "paths": ["a_00001.png"], "root": "output", "to": ""}),
        copy(json!(["notes.md"]), ""),
        copy(json!(["../input/a_00001.png"]), ""),
        json!({"type": "rename_file", "root": "input", "path": "a_00001.png", "name": "a.txt"}),
    ] {
        send(&mut a, bad.clone()).await;
        assert_eq!(until_type(&mut a, "error").await["type"], "error", "{bad}");
    }
    // another program's folder: deleting it is refused
    send(
        &mut a,
        json!({"type": "delete_files", "root": "input", "paths": ["tok"]}),
    )
    .await;
    assert!(
        until_type(&mut a, "error").await["message"]
            .as_str()
            .unwrap()
            .contains("does not list")
    );
    // an upload kept under its own name, in a folder
    send(&mut a, json!({"type": "new_folder", "root": "input", "path": "mine"})).await;
    until_type(&mut a, "made").await;
    let picture = |shade: u8| pixelago_engine::png::encode_rgb(&[shade, 0, 0], 1, 1).unwrap();
    // (the same again is the same file; another of that name goes beside it, once)
    for (shade, file) in [
        (1, "mine/cat.png"),
        (1, "mine/cat.png"),
        (2, "mine/cat copy.png"),
        (3, "mine/cat copy 2.png"),
        (2, "mine/cat copy.png"),
    ] {
        let png = picture(shade);
        send(
            &mut a,
            json!({"type": "upload", "name": "cat.png", "bytes": png.len(), "to": "mine"}),
        )
        .await;
        a.send(Message::binary(png)).await.unwrap();
        assert_eq!(until_type(&mut a, "uploaded").await["file"], file);
    }
    send(
        &mut a,
        json!({"type": "upload", "name": "broken.png", "bytes": 3, "to": ""}),
    )
    .await;
    a.send(Message::binary(vec![1, 2, 3])).await.unwrap();
    assert_eq!(refusal(until_type(&mut a, "error").await), "unreadable_file");
    send(
        &mut a,
        json!({"type": "upload", "name": "cat.txt", "bytes": 3, "to": ""}),
    )
    .await;
    a.send(Message::binary(vec![1, 2, 3])).await.unwrap();
    until_type(&mut a, "error").await;
    // an input a running job loads stays where it is
    let mut g = graph(&["Hold"]);
    g["nodes"][0]["inputs"] = json!({"file": "mine/cat.png"});
    send(&mut a, json!({"type": "submit", "graph": g, "label": "held"})).await;
    until_type(&mut a, "started").await;
    send(
        &mut a,
        json!({"type": "delete_files", "root": "input", "paths": ["mine"]}),
    )
    .await;
    let e = until_type(&mut a, "error").await;
    assert!(e["message"].as_str().unwrap().contains("held"), "{e}");
    release.send(()).unwrap();
    until_type(&mut a, "done").await;
    send(
        &mut a,
        json!({"type": "delete_files", "root": "input", "paths": ["mine"]}),
    )
    .await;
    assert_eq!(until_type(&mut a, "deleted").await["paths"][0], "mine");
    let _ = std::fs::remove_dir_all(&root);
}

/// A model file's bytes: a safetensors header naming one F32 tensor of `n` values, then the values.
fn model_bytes(n: usize) -> Vec<u8> {
    let mut head = format!(
        r#"{{"w":{{"dtype":"F32","shape":[{n}],"data_offsets":[0,{}]}}}}"#,
        n * 4
    );
    while (head.len() + 8) % 8 != 0 {
        head.push(' ');
    }
    let mut b = (head.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(head.as_bytes());
    b.extend((0..n * 4).map(|i| (i * 7 % 251) as u8));
    b
}

fn sha256_hex(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// An HTTP server on this machine serving `body` (honouring Range) for `n` requests: answers its address and the
/// Range each request asked for (None: the whole file).
fn serve_file(body: Vec<u8>, n: usize) -> (String, Arc<Mutex<Vec<Option<usize>>>>) {
    let whole = format!("bytes */{}", body.len());
    serve_file_past(body, n, Some(whole))
}

/// `serve_file`, with the Content-Range its answer to a Range past the file's end (416) has.
fn serve_file_past(body: Vec<u8>, n: usize, says: Option<String>) -> (String, Arc<Mutex<Vec<Option<usize>>>>) {
    use std::io::{Read, Write};
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = server.local_addr().unwrap().port();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let a2 = asked.clone();
    std::thread::spawn(move || {
        for s in server.incoming().take(n) {
            let mut s = s.unwrap();
            let mut req = [0u8; 4096];
            let got = s.read(&mut req).unwrap_or(0);
            let text = String::from_utf8_lossy(&req[..got]).to_lowercase();
            let from = text
                .lines()
                .find_map(|l| l.strip_prefix("range: bytes="))
                .and_then(|r| r.split('-').next()?.trim().parse::<usize>().ok());
            a2.lock().unwrap().push(from);
            let head = match from {
                Some(f) if f >= body.len() => {
                    let says = says
                        .as_ref()
                        .map_or(String::new(), |r| format!("Content-Range: {r}\r\n"));
                    format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\n{says}Content-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                }
                Some(f) => format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {f}-{}/{}\r\nConnection: close\r\n\r\n",
                    body.len() - f,
                    body.len() - 1,
                    body.len()
                ),
                None => format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                ),
            };
            let _ = s.write_all(head.as_bytes());
            let _ = s.write_all(&body[from.unwrap_or(0).min(body.len())..]);
        }
    });
    (format!("http://127.0.0.1:{port}/model.safetensors"), asked)
}

/// The fetches as told until `path`'s has ended: its item. (An error instead fails the test.)
async fn fetch_ended(ws: &mut Ws, path: &str) -> Value {
    loop {
        let m = json(ws).await;
        assert_ne!(m["type"], "error", "{m}");
        if m["type"] != "fetches" {
            continue;
        }
        if let Some(i) = m["items"].as_array().unwrap().iter().find(|i| i["path"] == path)
            && matches!(i["state"].as_str(), Some("done" | "failed" | "stopped"))
        {
            return i.clone();
        }
    }
}

/// Protocol 18: the engine fetches a model from an address into the models folder: whole and checked; carried on
/// from what an earlier fetch left (only the rest asked for); a wrong SHA-256 or a file that is not a model leaves
/// nothing; an address that is not https, or a file that would not fit, is refused before anything comes.
#[tokio::test]
async fn models_are_fetched_by_the_engine() {
    let root = std::env::temp_dir().join(format!("pixelago-fetch-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let models = root.join("models");
    let body = model_bytes(300_000);
    let sha = sha256_hex(&body);
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_fetches"})).await;
    assert_eq!(until_type(&mut a, "fetches").await["items"], json!([]));
    send(&mut a, json!({"type": "watch_folder", "root": "models"})).await;
    until_type(&mut a, "folder").await;
    // whole, checked, in place, and the folder told
    let (addr, _) = serve_file(body.clone(), 1);
    let path = "diffusion_models/f.safetensors";
    send(
        &mut a,
        json!({"type": "fetch", "path": path, "url": addr, "size": body.len(), "sha256": sha}),
    )
    .await;
    let end = fetch_ended(&mut a, path).await;
    assert_eq!(
        (end["state"].as_str(), end["done"].as_u64()),
        (Some("done"), Some(body.len() as u64)),
        "{end}"
    );
    assert_eq!(std::fs::read(models.join(path)).unwrap(), body);
    loop {
        if tree(&until_type(&mut a, "folder").await).contains(&path.to_string()) {
            break;
        }
    }
    // carried on from a part: only the rest asked for
    let path = "diffusion_models/g.safetensors";
    std::fs::write(models.join("diffusion_models/.g.safetensors.part"), &body[..123_456]).unwrap();
    let (addr, asked) = serve_file(body.clone(), 1);
    send(
        &mut a,
        json!({"type": "fetch", "path": path, "url": addr, "sha256": sha}),
    )
    .await;
    assert_eq!(fetch_ended(&mut a, path).await["state"], "done");
    assert_eq!(*asked.lock().unwrap(), vec![Some(123_456)]);
    assert_eq!(std::fs::read(models.join(path)).unwrap(), body);
    // a wrong SHA-256, or not a model: nothing left
    let (addr, _) = serve_file(body.clone(), 1);
    let path = "vae/h.safetensors";
    send(
        &mut a,
        json!({"type": "fetch", "path": path, "url": addr, "sha256": "0".repeat(64)}),
    )
    .await;
    let end = fetch_ended(&mut a, path).await;
    assert!(
        end["state"] == "failed" && end["error"].as_str().unwrap().contains("SHA-256"),
        "{end}"
    );
    let (addr, _) = serve_file(vec![7u8; 5000], 1);
    let path = "vae/i.safetensors";
    send(&mut a, json!({"type": "fetch", "path": path, "url": addr})).await;
    let end = fetch_ended(&mut a, path).await;
    assert!(end["error"].as_str().unwrap().contains("not a model"), "{end}");
    let vae: Vec<_> = std::fs::read_dir(models.join("vae"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert!(vae.is_empty(), "{vae:?}");
    // an ended one leaves the list when stopped
    send(&mut a, json!({"type": "stop_fetch", "path": path})).await;
    let left = until_type(&mut a, "fetches").await;
    assert!(!left["items"].as_array().unwrap().iter().any(|i| i["path"] == path));
    // and once more (as when two frontends clear it): the list again, not an error
    send(&mut a, json!({"type": "stop_fetch", "path": path})).await;
    assert_eq!(json(&mut a).await["type"], "fetches");
    // refused before anything comes
    for (url, size, why) in [
        ("http://example.com/x.safetensors", 10u64, "https"),
        ("https://example.com/x.safetensors", 1 << 60, "free"),
    ] {
        send(
            &mut a,
            json!({"type": "fetch", "path": "loras/x.safetensors", "url": url, "size": size}),
        )
        .await;
        let e = until_type(&mut a, "error").await;
        assert!(e["message"].as_str().unwrap().contains(why), "{e}");
    }
    send(
        &mut a,
        json!({"type": "fetch", "path": "loras/x.png", "url": "https://example.com/x"}),
    )
    .await;
    until_type(&mut a, "error").await;
    let _ = std::fs::remove_dir_all(&root);
}

/// Protocol 16: a delete that stops part way (deleting at once, which cannot be undone) is followed up for what went:
/// its loads are forgotten, everyone watching the folder hears which files went, and the asker why it stopped.
#[cfg(unix)]
#[tokio::test]
async fn a_delete_that_stops_part_way_is_followed_up() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("pixelago-part-way-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let locked = root.join("models/diffusion_models/locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::write(locked.join("l.safetensors"), b"x").unwrap();
    let mode = |m| std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    // (root is refused nothing: there is no failure to see)
    if std::fs::write(locked.join("probe"), b"").is_err() {
        let mut a = connect(&url).await;
        let mut b = connect(&url).await;
        json(&mut a).await;
        json(&mut b).await;
        send(
            &mut a,
            json!({"type": "set_file_settings", "settings": {"trash": false, "keep_days": 0}}),
        )
        .await;
        until_type(&mut a, "trash").await;
        for ws in [&mut a, &mut b] {
            send(ws, json!({"type": "watch_folder", "root": "models"})).await;
            until_type(ws, "folder").await;
        }
        let mut c = connect(&url).await;
        json(&mut c).await;
        send(&mut c, json!({"type": "watch_cache"})).await;
        until_type(&mut c, "cache").await;
        let (gone, stays) = ("diffusion_models/b.safetensors", "diffusion_models/locked");
        send(
            &mut a,
            json!({"type": "delete_files", "root": "models", "paths": [gone, stays]}),
        )
        .await;
        let told = json!({"type": "deleted", "root": "models", "paths": [gone]});
        assert_eq!(until_type(&mut a, "deleted").await, told);
        assert_eq!(until_type(&mut b, "deleted").await, told);
        let e = until_type(&mut a, "error").await;
        let why = e["message"].as_str().unwrap();
        assert!(why.contains(stays) && why.contains(gone), "{why}");
        let cache = until_type(&mut c, "cache").await;
        assert!(
            cache["texts"]
                .as_array()
                .unwrap()
                .contains(&json!(format!("forgot {gone}"))),
            "{cache}"
        );
    }
    mode(0o755);
    let _ = std::fs::remove_dir_all(&root);
}

/// Protocol 18: a file that had all come, its size not known (so the fetch before could not tell): the server has
/// nothing past its end (416), and the fetch ends with what is there, checked. Where the server's size is another, or
/// not told, the file comes again from the start, once.
#[tokio::test]
async fn a_whole_part_is_finished() {
    let root = std::env::temp_dir().join(format!("pixelago-fetch-whole-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let models = root.join("models");
    let body = model_bytes(3_000);
    let n = body.len();
    let sha = sha256_hex(&body);
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(&mut a, json!({"type": "watch_fetches"})).await;
    until_type(&mut a, "fetches").await;
    let longer: Vec<u8> = body.iter().copied().chain([1; 10]).collect();
    let mut wrong = body.clone();
    wrong[n - 1] ^= 1;
    let told = Some(format!("bytes */{n}"));
    for (k, (part, says, extra, asked, end)) in [
        // whole: nothing more asked for
        (&body, told.clone(), json!({}), vec![Some(n)], "done"),
        (&body, told.clone(), json!({"sha256": sha}), vec![Some(n)], "done"),
        // of another length than the server's, or one not told: again from the start
        (&longer, told.clone(), json!({}), vec![Some(n + 10), None], "done"),
        (&body, None, json!({}), vec![Some(n), None], "done"),
        (&body, Some("bytes */*".into()), json!({}), vec![Some(n), None], "done"),
        // whole, but not what was asked for
        (&wrong, told.clone(), json!({"sha256": sha}), vec![Some(n)], "SHA-256"),
        (&body, told.clone(), json!({"size": n + 5}), vec![Some(n)], "expected"),
    ]
    .into_iter()
    .enumerate()
    {
        let path = format!("diffusion_models/w{k}.safetensors");
        let left = models.join(format!("diffusion_models/.w{k}.safetensors.part"));
        std::fs::write(&left, part).unwrap();
        let (addr, was_asked) = serve_file_past(body.clone(), 2, says);
        let mut m = json!({"type": "fetch", "path": path, "url": addr});
        m.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        send(&mut a, m).await;
        let e = fetch_ended(&mut a, &path).await;
        assert_eq!(*was_asked.lock().unwrap(), asked, "{k}: {e}");
        if end == "done" {
            assert_eq!(e["state"], "done", "{k}: {e}");
            assert_eq!(std::fs::read(models.join(&path)).unwrap(), body, "{k}");
            assert!(!left.exists(), "{k}");
        } else {
            assert!(e["error"].as_str().unwrap().contains(end), "{k}: {e}");
            assert!(!models.join(&path).exists(), "{k}");
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Reading a folder's files is not a change to it: listing the models folder reads its models' headers, and
/// "model_uses" reads the workflows, but a watcher is not sent the folder again for it (once, every answer brought
/// another listing, and with it another reading, for as long as an app was connected).
#[tokio::test]
async fn reading_files_is_not_a_change() {
    let root = std::env::temp_dir().join(format!("pixelago-quiet-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    json(&mut a).await;
    for r in ["models", "graphs"] {
        send(&mut a, json!({"type": "watch_folder", "root": r})).await;
        until_type(&mut a, "folder").await;
    }
    for _ in 0..3 {
        send(&mut a, json!({"type": "model_uses"})).await;
        until_type(&mut a, "model_uses").await;
    }
    let again = tokio::time::timeout(Duration::from_millis(1500), until_type(&mut a, "folder")).await;
    assert!(again.is_err(), "sent again: {again:?}");
    let _ = std::fs::remove_dir_all(&root);
}

/// Protocol 17: a file put in pieces, cut off half way, is carried on by another connection and lands whole, checked;
/// a piece that came changed is refused; a model that is not one is not kept; a file is got back in pieces as it is.
#[tokio::test]
async fn files_are_put_and_got_in_pieces() {
    use sha2::Digest;
    let root = std::env::temp_dir().join(format!("pixelago-put-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let model = std::fs::read(root.join("models/diffusion_models/b.safetensors")).unwrap();
    let hex = |b: &[u8]| {
        sha2::Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    };
    let path = "diffusion_models/sub/new.safetensors";
    let size = model.len() as u64;
    let (first, rest) = model.split_at(40);
    let mut a = connect(&url).await;
    json(&mut a).await;
    send(
        &mut a,
        json!({"type": "put_file", "root": "models", "path": path, "size": size}),
    )
    .await;
    assert_eq!(until_type(&mut a, "put_at").await["offset"], 0);
    let piece = |offset: usize, b: &[u8], sha: String| json!({"type": "put_chunk", "root": "models", "path": path, "size": size, "offset": offset, "bytes": b.len(), "sha256": sha});
    send(&mut a, piece(0, first, hex(first))).await;
    a.send(Message::binary(first.to_vec())).await.unwrap();
    assert_eq!(until_type(&mut a, "put_at").await["offset"], 40);
    drop(a);
    // another connection carries on from what came
    let mut b = connect(&url).await;
    json(&mut b).await;
    send(&mut b, json!({"type": "watch_folder", "root": "models"})).await;
    assert!(
        !tree(&until_type(&mut b, "folder").await)
            .iter()
            .any(|p| p.contains("new"))
    );
    send(
        &mut b,
        json!({"type": "put_file", "root": "models", "path": path, "size": size}),
    )
    .await;
    assert_eq!(until_type(&mut b, "put_at").await["offset"], 40);
    // a piece that came changed is not kept
    send(&mut b, piece(40, rest, hex(b"other"))).await;
    b.send(Message::binary(rest.to_vec())).await.unwrap();
    assert!(
        until_type(&mut b, "error").await["message"]
            .as_str()
            .unwrap()
            .contains("changed")
    );
    send(&mut b, piece(40, rest, hex(rest))).await;
    b.send(Message::binary(rest.to_vec())).await.unwrap();
    let done = until_type(&mut b, "put_at").await;
    assert_eq!(
        (done["offset"].as_u64(), done["done"].as_bool()),
        (Some(size), Some(true))
    );
    assert_eq!(std::fs::read(root.join("models").join(path)).unwrap(), model);
    assert!(tree(&until_type(&mut b, "folder").await).contains(&path.to_string()));
    // a file of a name that is taken goes beside it; one that is there is used; one cut short is carried on
    let ends = |b: &[u8]| json!([hex(b), hex(b)]);
    let put =
        |b: &[u8]| json!({"type": "put_file", "root": "input", "path": "song.wav", "size": b.len(), "ends": ends(b)});
    std::fs::write(root.join("input/song.wav"), b"one song").unwrap();
    for (song, name, offset, done) in [
        (b"one song", "song.wav", 8, true),
        (b"new song", "song copy.wav", 0, false),
    ] {
        send(&mut b, put(song)).await;
        let at = until_type(&mut b, "put_at").await;
        assert_eq!(at["path"], name);
        assert_eq!(
            (at["offset"].as_u64(), at["done"].as_bool().unwrap_or(false)),
            (Some(offset), done)
        );
    }
    let song = b"new song";
    send(
        &mut b,
        json!({"type": "put_chunk", "root": "input", "path": "song copy.wav", "size": 8, "offset": 0, "bytes": 8, "sha256": hex(song)}),
    )
    .await;
    b.send(Message::binary(song.to_vec())).await.unwrap();
    assert_eq!(until_type(&mut b, "put_at").await["done"], true);
    send(&mut b, put(song)).await;
    let at = until_type(&mut b, "put_at").await;
    assert_eq!((&at["path"], &at["done"]), (&json!("song copy.wav"), &json!(true)));
    // (what came of another file stays apart)
    std::fs::write(root.join("input/.song copy 2.wav.part"), b"ot").unwrap();
    send(&mut b, put(b"3rd song")).await;
    assert_eq!(until_type(&mut b, "put_at").await["path"], "song copy 3.wav");
    // there already: refused; not a model: not kept
    send(
        &mut b,
        json!({"type": "put_file", "root": "models", "path": path, "size": size}),
    )
    .await;
    until_type(&mut b, "error").await;
    let junk = b"not a model at all".to_vec();
    let jpath = "diffusion_models/junk.safetensors";
    send(
        &mut b,
        json!({"type": "put_chunk", "root": "models", "path": jpath, "size": junk.len(), "offset": 0, "bytes": junk.len(), "sha256": hex(&junk)}),
    )
    .await;
    b.send(Message::binary(junk)).await.unwrap();
    let said = until_type(&mut b, "error").await["message"]
        .as_str()
        .unwrap()
        .to_string();
    // (said without the engine's own paths)
    assert!(
        said.contains("not a model") && !said.contains(".part") && !said.contains(&*root.to_string_lossy()),
        "{said}"
    );
    assert!(!root.join("models").join(jpath).exists());
    // got back in pieces, as it is
    send(
        &mut b,
        json!({"type": "get_file", "root": "models", "path": path, "offset": 10}),
    )
    .await;
    let d = until_type(&mut b, "file_data").await;
    assert_eq!((d["size"].as_u64(), d["bytes"].as_u64()), (Some(size), Some(size - 10)));
    match b.next().await.unwrap().unwrap() {
        Message::Binary(got) => assert_eq!(got.to_vec(), model[10..].to_vec()),
        m => panic!("the piece, not {m:?}"),
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn files_are_managed() {
    let root = std::env::temp_dir().join(format!("pixelago-files-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    let mut b = connect(&url).await;
    json(&mut a).await;
    json(&mut b).await;
    // this machine: may change files, token or not
    send(&mut a, json!({"type": "access", "token": ""})).await;
    assert_eq!(
        json(&mut a).await,
        json!({"type": "access", "write": true, "local": true})
    );
    send(&mut a, json!({"type": "watch_folder", "root": "nope"})).await;
    assert_eq!(json(&mut a).await["type"], "error");
    send(&mut a, json!({"type": "watch_folder", "root": "graphs"})).await;
    let f = json(&mut a).await;
    assert_eq!((f["type"].as_str(), tree(&f)), (Some("folder"), vec![]));
    send(&mut b, json!({"type": "watch_folder", "root": "graphs"})).await;
    json(&mut b).await;
    // a graph saved: both hear the tree
    send(
        &mut b,
        json!({"type": "save_graph", "name": "fox", "graph": {"nodes": []}}),
    )
    .await;
    assert_eq!(json(&mut b).await["type"], "saved");
    assert_eq!(tree(&until_type(&mut a, "folder").await), ["fox.json"]);
    // a folder made, the graph moved into it: a is answered, b told
    send(
        &mut a,
        json!({"type": "new_folder", "root": "graphs", "path": "animals"}),
    )
    .await;
    assert_eq!(
        until_type(&mut a, "made").await,
        json!({"type": "made", "root": "graphs", "path": "animals"})
    );
    send(
        &mut a,
        json!({"type": "move_files", "root": "graphs", "paths": ["fox.json"], "to": "animals"}),
    )
    .await;
    let moved = json!({"type": "moved", "root": "graphs", "moves": [["fox.json", "animals/fox.json"]]});
    assert_eq!(until_type(&mut a, "moved").await, moved);
    assert_eq!(until_type(&mut b, "moved").await, moved);
    assert_eq!(
        tree(&until_type(&mut b, "folder").await),
        ["animals", "animals/fox.json"]
    );
    // a graph in a folder loads by its path
    send(&mut b, json!({"type": "load_graph", "name": "animals/fox"})).await;
    assert_eq!(until_type(&mut b, "graph_file").await["name"], "animals/fox");
    // renamed, copied; names checked; nothing outside the folder
    send(
        &mut a,
        json!({"type": "rename_file", "root": "graphs", "path": "animals/fox.json", "name": "vixen.json"}),
    )
    .await;
    assert_eq!(
        until_type(&mut a, "moved").await["moves"],
        json!([["animals/fox.json", "animals/vixen.json"]])
    );
    send(
        &mut a,
        json!({"type": "duplicate_file", "root": "graphs", "path": "animals/vixen.json"}),
    )
    .await;
    assert_eq!(until_type(&mut a, "made").await["path"], "animals/vixen copy.json");
    for bad in [
        json!({"type": "rename_file", "root": "graphs", "path": "animals/vixen.json", "name": "x.txt"}),
        json!({"type": "move_files", "root": "graphs", "paths": ["../graphs"], "to": ""}),
        json!({"type": "new_folder", "root": "graphs", "path": ".trash"}),
        json!({"type": "delete_files", "root": "graphs", "paths": [".variables.json"]}),
    ] {
        send(&mut a, bad.clone()).await;
        assert_eq!(until_type(&mut a, "error").await["type"], "error", "{bad}");
    }
    // deleted to the trash: both hear it; the trash lists it, restores it, empties
    send(&mut b, json!({"type": "watch_trash"})).await;
    let t = until_type(&mut b, "trash").await;
    assert_eq!(
        (t["items"].as_array().unwrap().len(), &t["settings"]),
        (0, &json!({"trash": true, "keep_days": 0}))
    );
    send(
        &mut a,
        json!({"type": "delete_files", "root": "graphs", "paths": ["animals"]}),
    )
    .await;
    let d = until_type(&mut a, "deleted").await;
    assert_eq!(
        (d["type"].as_str(), &d["paths"]),
        (Some("deleted"), &json!(["animals"]))
    );
    let id = d["trash"][0].clone();
    assert_eq!(until_type(&mut b, "deleted").await, d);
    let t = until_type(&mut b, "trash").await;
    assert_eq!(t["items"][0]["path"], "animals");
    assert_eq!(t["items"][0]["dir"], true);
    assert_eq!(tree(&until_type(&mut b, "folder").await), Vec::<String>::new());
    send(&mut a, json!({"type": "restore_trash", "ids": [id]})).await;
    assert_eq!(until_type(&mut a, "trash").await["items"], json!([]));
    assert_eq!(
        tree(&until_type(&mut b, "folder").await),
        ["animals", "animals/vixen copy.json", "animals/vixen.json"]
    );
    send(
        &mut a,
        json!({"type": "delete_files", "root": "graphs", "paths": ["animals/vixen copy.json"]}),
    )
    .await;
    until_type(&mut a, "deleted").await;
    send(&mut a, json!({"type": "empty_trash"})).await;
    assert_eq!(until_type(&mut a, "trash").await["items"], json!([]));
    // deleting at once, once the settings say so (kept by the engine; the trash's watchers hear them)
    send(
        &mut a,
        json!({"type": "set_file_settings", "settings": {"trash": false, "keep_days": 7}}),
    )
    .await;
    assert_eq!(
        until_type(&mut a, "trash").await["settings"],
        json!({"trash": false, "keep_days": 7})
    );
    // (b heard the trash change before: the last it hears has the settings)
    while until_type(&mut b, "trash").await["settings"] != json!({"trash": false, "keep_days": 7}) {}
    send(
        &mut a,
        json!({"type": "delete_files", "root": "graphs", "paths": ["animals/vixen.json"]}),
    )
    .await;
    let d = until_type(&mut a, "deleted").await;
    assert!(d.get("trash").is_none(), "{d}");
    assert!(!root.join("graphs/animals/vixen.json").exists());
    assert!(root.join("graphs/.files.json").exists());
    // a change made outside the engine is heard too
    std::fs::write(root.join("graphs/outside.json"), b"{}").unwrap();
    loop {
        if tree(&until_type(&mut b, "folder").await).contains(&"outside.json".to_string()) {
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn system_watch() {
    let root = std::env::temp_dir().join(format!("pixelago-system-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let mut a = connect(&url).await;
    let mut b = connect(&url).await;
    json(&mut a).await;
    json(&mut b).await;
    // the machine's load, once a second, to the connection watching it (the GPU's figures only where NVML is)
    send(&mut a, json!({"type": "watch_system"})).await;
    for _ in 0..2 {
        let m = json(&mut a).await;
        assert_eq!(m["type"], "system");
        let cpu = m["cpu"].as_f64().unwrap();
        assert!((0.0..=100.0).contains(&cpu), "{m}");
        assert!(
            m["ram_total"].as_u64().unwrap() >= m["ram_used"].as_u64().unwrap(),
            "{m}"
        );
    }
    // a connection not watching hears none of it
    assert!(
        tokio::time::timeout(Duration::from_millis(1200), b.next())
            .await
            .is_err()
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn free_memory_and_idle_unload() {
    let root = std::env::temp_dir().join(format!("pixelago-unload-test-{}", std::process::id()));
    let (url, release) = start(&root).await;
    let mut a = connect(&url).await;
    let mut b = connect(&url).await;
    json(&mut a).await;
    json(&mut b).await;
    send(&mut b, json!({"type": "watch_cache"})).await;
    json(&mut b).await;
    // asked while a job runs: unloaded once the queue is empty, answered to the asker, the cache told to watchers
    send(&mut a, json!({"type": "submit", "graph": graph(&["Hold"])})).await;
    assert_eq!(json(&mut a).await["type"], "queued");
    assert_eq!(json(&mut a).await["type"], "started");
    send(&mut a, json!({"type": "free_memory"})).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(200), b.next())
            .await
            .is_err(),
        "nothing unloaded while the job runs"
    );
    release.send(()).unwrap();
    until_end(&mut a).await;
    assert_eq!(json(&mut b).await["texts"], json!(["1 runs"]));
    assert_eq!(
        json(&mut a).await,
        json!({"type": "unloaded", "models": 2, "host_mb": [3, 0], "gpu_mb": [4, 1]})
    );
    assert_eq!(json(&mut b).await["texts"], json!(["1 runs", "1 unloads"]));
    // idle: nothing more to unload until a job runs (it has just been freed)
    send(&mut a, json!({"type": "memory_settings", "idle_unload": 1})).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(1500), b.next())
            .await
            .is_err(),
        "nothing loaded since: no unload"
    );
    // a job, then unloaded once after the set time with no job (and not again while nothing runs). The worker starts
    // its idle wait after the job, so after t0 (taken before the job was sent): the unload cannot come sooner than the
    // set second after t0 however slow the machine is (a slow machine only makes the gap longer).
    let t0 = std::time::Instant::now();
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    until_end(&mut a).await;
    assert_eq!(json(&mut b).await["texts"], json!(["2 runs", "1 unloads"]));
    assert_eq!(json(&mut b).await["texts"], json!(["2 runs", "2 unloads"]));
    assert!(
        t0.elapsed() >= Duration::from_secs(1),
        "unloaded {:?} after the job was sent, before the idle second",
        t0.elapsed()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(1500), b.next())
            .await
            .is_err(),
        "an idle engine unloads once"
    );
    // set to 0: never
    send(&mut a, json!({"type": "memory_settings", "idle_unload": 0})).await;
    send(&mut a, json!({"type": "submit", "graph": graph(&["Save"])})).await;
    until_end(&mut a).await;
    assert_eq!(json(&mut b).await["texts"], json!(["3 runs", "2 unloads"]));
    assert!(
        tokio::time::timeout(Duration::from_millis(1500), b.next())
            .await
            .is_err(),
        "never, once set to 0"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Protocol 13: a message's id comes back as `re` on what answers it (and only on that), whichever kind of answer
/// it is, so a client need not read an error's text to know what it refuses.
#[tokio::test]
async fn an_answer_names_the_message_it_answers() {
    let root = std::env::temp_dir().join(format!("pixelago-server-ids-{}", std::process::id()));
    let (url, release) = start(&root).await;
    let mut ws = connect(&url).await;
    let hello = json(&mut ws).await;
    assert_eq!(hello["type"], "hello");
    assert!(hello.get("re").is_none());

    // a save and its refusal, the same name both times: only the number tells them apart
    send(
        &mut ws,
        json!({"id": 1, "type": "save_graph", "name": "g", "graph": {}}),
    )
    .await;
    send(
        &mut ws,
        json!({"id": 2, "type": "save_graph", "name": "bad/../name", "graph": {}}),
    )
    .await;
    send(&mut ws, json!({"type": "save_graph", "name": "h", "graph": {}})).await;
    let m = json(&mut ws).await;
    assert_eq!(
        (&m["type"], &m["re"], &m["name"]),
        (&json!("saved"), &json!(1), &json!("g"))
    );
    let m = json(&mut ws).await;
    assert_eq!((&m["type"], &m["re"]), (&json!("error"), &json!(2)));
    let m = json(&mut ws).await;
    assert_eq!(m["type"], "saved");
    assert!(
        m.get("re").is_none(),
        "a message without an id is answered without one: {m}"
    );

    // the other single answers
    for (id, msg, answer) in [
        (10, json!({"type": "load_graph", "name": "g"}), "graph_file"),
        (11, json!({"type": "load_graph", "name": "missing"}), "error"),
        (12, json!({"type": "list_files", "folder": "graphs"}), "files"),
        (13, json!({"type": "list_history"}), "history"),
        (14, json!({"type": "get_run", "job": 99}), "error"),
        (15, json!({"type": "cancel", "job": 99}), "error"),
        (16, json!({"type": "move_job", "job": 99, "to": 0}), "error"),
        (17, json!({"type": "watch_log"}), "log"),
        (18, json!({"type": "watch_cache"}), "cache"),
        (19, json!({"type": "teleport"}), "error"),
        (20, json!({"type": "upload", "name": "x", "bytes": u64::MAX}), "error"),
    ] {
        let mut msg = msg;
        msg["id"] = json!(id);
        send(&mut ws, msg).await;
        // (the log's watchers also hear lines other tests' servers log)
        let m = loop {
            let m = json(&mut ws).await;
            if m["type"] != "log" || m.get("re").is_some() {
                break m;
            }
        };
        assert_eq!((&m["type"], &m["re"]), (&json!(answer), &json!(id)), "{m}");
    }

    // an image and an upload: the id is on the message before the bytes, and on the upload's answer after them
    send(
        &mut ws,
        json!({"id": 30, "type": "get_image", "folder": "output", "name": "a_00001.png"}),
    )
    .await;
    let m = loop {
        let m = json(&mut ws).await;
        if m["type"] != "log" {
            break m;
        }
    };
    assert_eq!((&m["type"], &m["re"]), (&json!("image_data"), &json!(30)));
    assert!(matches!(next(&mut ws).await, Message::Binary(_)));
    let png = std::fs::read(root.join("output/a_00001.png")).unwrap();
    send(
        &mut ws,
        json!({"id": 31, "type": "upload", "name": "mine.png", "bytes": png.len()}),
    )
    .await;
    ws.send(Message::binary(png)).await.unwrap();
    let m = loop {
        let m = json(&mut ws).await;
        if m["type"] != "log" {
            break m;
        }
    };
    assert_eq!(
        (&m["type"], &m["re"], &m["name"]),
        (&json!("uploaded"), &json!(31), &json!("mine.png"))
    );

    // a job: its "queued" answers the submit; what the job sends after, and the queue told to watchers, carry none
    send(&mut ws, json!({"id": 40, "type": "watch_queue"})).await;
    let m = loop {
        let m = json(&mut ws).await;
        if m["type"] != "log" {
            break m;
        }
    };
    assert_eq!((&m["type"], &m["re"]), (&json!("queue"), &json!(40)));
    send(&mut ws, json!({"id": 41, "type": "submit", "graph": graph(&["Out"])})).await;
    let mut queued = None;
    release.send(()).unwrap();
    loop {
        let m = match next(&mut ws).await {
            Message::Text(t) => serde_json::from_str::<Value>(&t).unwrap(),
            _ => continue,
        };
        if m["type"] == "queued" {
            assert_eq!(m["re"], 41, "{m}");
            queued = m["job"].as_u64();
        } else {
            assert!(m.get("re").is_none(), "only the answer carries the id: {m}");
        }
        if m["type"] == "done" || m["type"] == "failed" {
            break;
        }
    }
    assert!(queued.is_some());

    // freeing memory is answered later, by the worker: still with its id
    send(&mut ws, json!({"id": 50, "type": "free_memory"})).await;
    let m = loop {
        let m = json(&mut ws).await;
        if m["type"] == "unloaded" {
            break m;
        }
    };
    assert_eq!(m["re"], 50);
    let _ = std::fs::remove_dir_all(&root);
}

/// Without a web app the engine says that it is running; a page it does not have is not found.
#[tokio::test]
async fn a_browser_is_told_that_the_engine_is_running() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let root = std::env::temp_dir().join(format!("pixelago-page-test-{}", std::process::id()));
    let (url, _release) = start(&root).await;
    let at = url.trim_start_matches("ws://").trim_end_matches('/').to_string();
    for (path, status, text) in [
        ("/", "200 OK", "The Pixelago engine is running"),
        ("/index.html?a=b", "200 OK", "The Pixelago engine is running"),
        ("/test", "404 Not Found", "not found"),
    ] {
        let mut s = TcpStream::connect(&at).await.unwrap();
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: {at}\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut got = String::new();
        s.read_to_string(&mut got).await.unwrap();
        assert!(
            got.starts_with(&format!("HTTP/1.1 {status}\r\n")) && got.contains(text),
            "{got}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}
