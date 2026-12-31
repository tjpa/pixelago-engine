//! A conversation with a language model (protocol 14's Chat): the whole conversation, with the tools the model may
//! call, written in the model's chat template (models::qwen35::chat), its answer generated with the tool-call guard,
//! and read back as its thinking, its text and its calls.
//!
//! The model is the one a graph's cache holds for the same file, else one loaded for conversations (kept until
//! the models are unloaded). The graph's resident models leave the GPU first: the model holds what fits of itself
//! while it generates. The state after the conversation so far is kept, so the next turn runs only what it adds.
//! Pictures are read from the input folder, or the output folder for a name that begins "output/", and seen by the model's vision tower; what it
//! saw is kept for the next turn of the same conversation.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use pixelago_protocol::{ChatMessage, ChatOptions, ToolCall};

use super::{Executor, LanguageModel, Value};
use crate::error::{Error, Result};
use crate::models::qwen35::{chat, generate};

/// Tokens generated at most when the options do not say.
const MAX_TOKENS: u32 = 8192;

/// A conversation to answer.
#[derive(Clone, Debug)]
pub struct ChatRequest {
    /// the language model's file in the models folder (as Load text encoder names it)
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// each tool's JSON text (`{"type": "function", "function": {...}}`)
    pub tools: Vec<String>,
    pub options: ChatOptions,
}

/// What a conversation's answer tells as it comes.
#[derive(Clone, Debug)]
pub enum ChatEvent {
    /// The next text, of the thinking or of the answer (a tool call's text among it, as the model writes it).
    Delta { thinking: bool, text: String },
}

/// A conversation's answer.
#[derive(Clone, Debug)]
pub struct ChatAnswer {
    pub thinking: String,
    /// its text before its calls
    pub content: String,
    pub calls: Vec<ToolCall>,
    /// it ended its turn (rather than reaching its tokens' limit)
    pub finished: bool,
    pub prompt_tokens: u32,
    /// the prompt's tokens run (the rest from the state kept by the turn before)
    pub prompt_run: u32,
    pub generated: u32,
    pub ms: u64,
}

fn bad(m: String) -> Error {
    Error::Node(format!("Chat: {m}"))
}

impl Executor {
    /// Answers a conversation, telling its text as it comes; ends with `Error::Interrupted` once `stop` is set.
    pub fn chat(&mut self, r: &ChatRequest, ev: &mut dyn FnMut(ChatEvent), stop: &AtomicBool) -> Result<ChatAnswer> {
        let t0 = Instant::now();
        let path = self.cfg.models_dir.stamped_file(&r.model)?;
        if !path.is_file() {
            return Err(bad(format!(
                "there is no language model {:?} in the models folder",
                r.model
            )));
        }
        let m = self.chat_model(&path)?;
        // (the graph's models off the GPU: the conversation's model holds what fits of itself)
        for k in std::mem::take(&mut self.resident) {
            self.evict(&k)?;
        }
        let pictures = self.chat_pictures_of(&m, &r.messages)?;
        let o = &r.options;
        let thinking = o.thinking.unwrap_or(true);
        let dialect = chat::Dialect::of(m.lm.chat_template.as_deref());
        let text = chat::render(dialect, &r.messages, &r.tools, o.effort.as_deref(), thinking)?;
        let ids = m.chat.encode(&text)?;
        let calls = if r.tools.is_empty() {
            None
        } else {
            Some(chat::Calls::new(&r.tools)?)
        };
        let temperature = o.temperature.unwrap_or(1.0);
        let sampling = generate::Sampling {
            greedy: temperature <= 0.0,
            temperature,
            top_k: o.top_k.unwrap_or(20) as usize,
            top_p: o.top_p.unwrap_or(0.95),
            min_p: 0.0,
            presence: 0.0,
            seed: o.seed.unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64)
            }),
        };
        // (kept for the next turn: the conversation up to the assistant's turn this one opens, which the next
        // writes again with what it said)
        let tail = m
            .chat
            .turn_start()
            .and_then(|s| ids.iter().rposition(|&t| t == s))
            .map_or(1, |i| ids.len() - i);
        let run = generate::Run {
            ids,
            pictures: &pictures,
            thinking,
            max_tokens: o.max_tokens.unwrap_or(MAX_TOKENS).max(1) as usize,
            sampling: &sampling,
            guard: match &calls {
                Some(c) => generate::Guard::Calls(c),
                None => generate::Guard::None,
            },
            speculate: true,
            tail,
            extend: true,
        };
        // the text as it comes: each token's once it is whole characters (a character may span tokens), the
        // thinking's until </think>
        let think_end = m.chat.think_end();
        let mut in_thinking = thinking;
        let mut from = 0;
        let g = generate::generate_ids(&self.e, &m.lm, &m.chat, &run, |k, out| {
            if in_thinking && out[k - 1] == think_end {
                let s = m.chat.decode(&out[from..k - 1]);
                if !s.is_empty() {
                    ev(ChatEvent::Delta {
                        thinking: true,
                        text: s,
                    });
                }
                in_thinking = false;
                from = k;
            } else {
                let s = m.chat.decode(&out[from..k]);
                if !s.ends_with('\u{FFFD}') {
                    if !s.is_empty() {
                        ev(ChatEvent::Delta {
                            thinking: in_thinking,
                            text: s,
                        });
                    }
                    from = k;
                }
            }
            !stop.load(Ordering::Relaxed)
        })?;
        if stop.load(Ordering::Relaxed) {
            return Err(Error::Interrupted);
        }
        let (content, calls) = match calls.as_ref().and_then(|c| c.parse(&g.answer)) {
            Some(read) => read,
            None => (g.answer.clone(), Vec::new()),
        };
        let ms = t0.elapsed().as_millis() as u64;
        crate::elog!(
            "pixelago-server: chat: {} prompt tokens ({} run), {} generated in {:.1} s ({:.1} tokens/s; {} of {} drafts kept), {} call{}{}",
            g.prompt_tokens,
            g.prompt_tokens - g.prompt_reused,
            g.tokens.len(),
            ms as f64 / 1000.0,
            g.tokens.len() as f64 / g.decode_s.max(1e-9),
            g.accepted,
            g.drafted,
            calls.len(),
            if calls.len() == 1 { "" } else { "s" },
            if g.finished { "" } else { ", cut short" }
        );
        Ok(ChatAnswer {
            thinking: g.thinking,
            content,
            calls,
            finished: g.finished,
            prompt_tokens: g.prompt_tokens as u32,
            prompt_run: (g.prompt_tokens - g.prompt_reused) as u32,
            generated: g.tokens.len() as u32,
            ms,
        })
    }

    /// The language model of `path`: the graph cache's, else the one kept for conversations (loaded if another).
    fn chat_model(&mut self, path: &std::path::Path) -> Result<Arc<LanguageModel>> {
        let cached = self.cache.values().flatten().find_map(|v| match v {
            Value::LanguageModel(m) if m.path == path => Some(m.clone()),
            _ => None,
        });
        if let Some(m) = cached.or_else(|| self.chat_model.clone().filter(|m| m.path == path)) {
            return Ok(m);
        }
        self.chat_model = None;
        self.chat_pictures.clear();
        let m = Arc::new(LanguageModel::load(&self.e, path)?);
        self.chat_model = Some(m.clone());
        Ok(m)
    }

    /// The conversation's pictures, in order, as the model's vision tower sees them (those it saw for the last
    /// conversation taken again).
    fn chat_pictures_of(&mut self, m: &LanguageModel, msgs: &[ChatMessage]) -> Result<Vec<generate::Picture>> {
        let mut seen: HashMap<u64, generate::Picture> = HashMap::new();
        let mut out = Vec::new();
        for name in msgs.iter().flat_map(|m| &m.images) {
            let path = match name.strip_prefix("output/") {
                Some(n) => self.cfg.out_dir.file(n)?,
                None => self.cfg.input_dir.stamped_file(name)?,
            };
            let bytes =
                std::fs::read(&path).map_err(|err| bad(format!("the image {name:?}: {}: {err}", path.display())))?;
            let (rgb, _, w, h) = crate::picture::read_named(name, &bytes)?;
            let key = generate::picture_key(w, h, &rgb);
            let p = match self.chat_pictures.remove(&key).or_else(|| seen.get(&key).cloned()) {
                Some(p) => p,
                None => {
                    let px: Vec<f32> = rgb.iter().map(|v| *v as f32 / 255.0).collect();
                    let s = m
                        .vision(&self.e)?
                        .see(&self.e, &px, w as usize, h as usize, &mut |_, _| Ok(()))?;
                    generate::Picture {
                        tokens: s.tokens,
                        grid: s.grid,
                        key: Some(key),
                    }
                }
            };
            seen.insert(key, p.clone());
            out.push(p);
        }
        self.chat_pictures = seen;
        Ok(out)
    }
}
