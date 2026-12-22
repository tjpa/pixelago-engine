//! Generating text with a language model (models::qwen35::lm): the prompt in the model's chat template, the tokens
//! after it sampled one at a time until the end of the turn or a length, the thinking split from the answer.
//!
//! The chat template is ChatML (as Qwen3.5's): a system turn, the user's turn (each trimmed for a file with its own
//! chat metadata, as its authors' template does; as given for one without), then the assistant's turn opened with
//! `<think>\n` (thinking) or an empty think block. The model's file may add a text at the start of the system turn
//! when thinking (its `chat` metadata, `thinking_system`: MiniMax-H3-Image-PE's reasoning-effort instructions).
//!
//! Sampling as transformers and SGLang order it: the logits divided by the temperature, then kept to the top k, to
//! the smallest set reaching probability top p, and to those at least min p times the most likely; then a draw from
//! what is left, with the run's own random numbers (a seed). Greedy takes the most likely. A presence penalty, first,
//! takes a constant off the logit of every token already generated (the prompt's not counted).
//!
//! Speculative decoding (a model with an MTP layer, `Request::speculate`): each pass drafts the token after the next
//! with the MTP layer, runs the next token and the draft through the model together, and keeps the draft with
//! probability min(1, p / q) (p the model's sampling distribution there, q the draft's, both with the same filters);
//! a rejected draft is replaced by a draw from max(0, p - q) and the model's state rewound by one token. What is
//! generated has the model's own distribution (greedy: the same tokens); a seed's draws are used differently, so a
//! seed gives another text than without drafting.
//!
//! The JSON guard (an option): after the thinking, the answer may not end before a `{` has opened it, and nothing but
//! whitespace may come before that `{`. A model asked for a JSON object sometimes ends its turn right after its
//! thinking (an empty answer); this keeps it to the object it was asked for, without a full grammar.
//!
//! The calls guard (a conversation with tools, models::qwen35::chat): after the thinking, each token drawn must keep
//! the answer a beginning of one that holds to the tool-call format (`Calls::fit`), and the turn may end only where
//! the answer is complete. The sampling distribution is cut to the tokens that do and renormalized (when none of its
//! tokens does: the most likely token that does).
//!
//! A conversation (`generate_ids`) is given as its template's tokens. The state after the start of a long prompt is
//! kept for the next generation (one at a time): a prompt that starts with the same tokens and the same pictures
//! there skips that part. A picture is told apart by its content's key; a picture without one ends what is kept.

use crate::Engine;
use crate::error::{Error, Result, ensure};
use crate::models::qwen35::chat::{Calls, Fit};
use crate::models::qwen35::lm::{Lm, State};
use crate::tensor::Tensor;

/// The prompt's last tokens not kept with its start (a template's request and the turn's end: MiniMax-H3-Image-PE's
/// task prompt puts the request in its last few dozen), and the shortest start worth keeping.
const PREFIX_TAIL: usize = 128;
const PREFIX_MIN: usize = 512;

/// How the next token is chosen.
#[derive(Clone, Debug)]
pub struct Sampling {
    /// Most likely each time (temperature and the filters are then not used).
    pub greedy: bool,
    pub temperature: f32,
    /// 0: no top-k filter.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// Taken off the logit of every token generated so far, before the rest (0: none).
    pub presence: f32,
    pub seed: u64,
}

/// A picture the model sees (Qwen3.5's vision tower, models::qwen3::vision): its tokens ([rows, d] F32, a 2 x 2
/// group of patches a row), its grid in those groups (rows, columns), and its content's key (`picture_key`; none:
/// a prompt's start kept for the next generation ends before it).
#[derive(Clone)]
pub struct Picture {
    pub tokens: Tensor,
    pub grid: (usize, usize),
    pub key: Option<u64>,
}

/// A picture's key: its size and pixels hashed.
pub fn picture_key(w: u32, h: u32, rgb: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut s = std::collections::hash_map::DefaultHasher::new();
    (w, h).hash(&mut s);
    rgb.hash(&mut s);
    s.finish()
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Picture {:?}", self.grid)
    }
}

/// The RoPE positions (t, h, w) of a prompt of `n` rows with pictures (each: its first row, and its grid in groups), as
/// Qwen2-VL's multimodal RoPE numbers them: text at its index; a picture's rows all at its start in t, at its start
/// plus their row and column in h and w; the text after it from its start plus its longer side, the positions then
/// running behind the rows. And what later rows add to their index (`State::delta`).
pub fn mrope_positions(n: usize, pics: &[(usize, (usize, usize))]) -> (Vec<[i32; 3]>, i32) {
    let mut pos: Vec<[i32; 3]> = (0..n as i32).map(|i| [i; 3]).collect();
    let mut offset = 0i64;
    for &(start, (gh, gw)) in pics {
        let size = gh * gw;
        let end = start + size;
        let len_max = gh.max(gw) as i64;
        let start_next = start as i64 + len_max;
        for (j, p) in pos.iter_mut().enumerate().skip(end) {
            *p = [(start_next + offset + (j - end) as i64) as i32; 3];
        }
        let s0 = start as i64 + offset;
        for k in 0..size {
            pos[start + k] = [s0 as i32, (s0 + (k / gw) as i64) as i32, (s0 + (k % gw) as i64) as i32];
        }
        offset += len_max - size as i64;
    }
    let next = pos.last().map_or(0, |p| p.iter().copied().max().unwrap() + 1);
    (pos, next - n as i32)
}

/// A generation's request.
#[derive(Clone, Debug)]
pub struct Request {
    pub system: String,
    pub prompt: String,
    /// Pictures before the prompt's text in the user's turn (a model with a vision tower).
    pub pictures: Vec<Picture>,
    pub thinking: bool,
    /// Tokens generated at most (the thinking and the answer).
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub json_guard: bool,
    /// Draft with the model's MTP layer, if it has one.
    pub speculate: bool,
}

/// What the answer is held to after the thinking.
#[derive(Clone, Copy)]
pub enum Guard<'a> {
    None,
    Json,
    Calls(&'a Calls),
}

/// A generation from a prompt in its template (`generate_ids`).
pub struct Run<'a> {
    /// the prompt's tokens (a picture's place: one <|image_pad|>)
    pub ids: Vec<u32>,
    /// the pictures, in the order of their places
    pub pictures: &'a [Picture],
    /// the prompt opened the thinking (the answer starts after </think>)
    pub thinking: bool,
    /// tokens generated at most (the thinking and the answer)
    pub max_tokens: usize,
    pub sampling: &'a Sampling,
    pub guard: Guard<'a>,
    /// draft with the model's MTP layer, if it has one
    pub speculate: bool,
    /// the prompt's last tokens not kept with its start for the next generation (where the next prompt differs)
    pub tail: usize,
    /// a prompt that starts with the kept state moves it forward to its own start (a conversation, whose next turn
    /// starts with this one); else the kept state stays (a template's start, which other prompts share)
    pub extend: bool,
}

/// What a generation gave.
#[derive(Clone, Debug)]
pub struct Generated {
    pub prompt_tokens: usize,
    /// The prompt's tokens taken from the state kept by an earlier generation (not run again).
    pub prompt_reused: usize,
    pub tokens: Vec<u32>,
    pub thinking: String,
    pub answer: String,
    /// It ended its turn (rather than reaching max_tokens).
    pub finished: bool,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// Drafts made and kept (speculative decoding; 0 without).
    pub drafted: usize,
    pub accepted: usize,
}

/// A tokenizer and the special tokens and texts generation needs.
pub struct Chat {
    pub tok: tokenizers::Tokenizer,
    end: u32,
    /// <|endoftext|>, which ends a generation too (a sample may end with it instead)
    eot: Option<u32>,
    think_end: u32,
    thinking_system: String,
    /// <|image_pad|>: a picture's place, one a picture in the template
    image_pad: Option<u32>,
    /// the system and user texts trimmed (a file with its own chat metadata: its authors' template does)
    trim: bool,
    /// Each token's text (decoded alone): for the JSON guard.
    text: Vec<String>,
}

impl Chat {
    /// A token's text, decoded alone.
    pub fn token_text(&self, t: u32) -> &str {
        self.text.get(t as usize).map_or("", String::as_str)
    }

    /// The token that opens a turn (<|im_start|>).
    pub fn turn_start(&self) -> Option<u32> {
        self.tok.token_to_id("<|im_start|>")
    }

    /// The token that ends the thinking (</think>).
    pub fn think_end(&self) -> u32 {
        self.think_end
    }

    /// Whether a token ends the generation.
    pub fn ends(&self, t: u32) -> bool {
        t == self.end || Some(t) == self.eot
    }

    pub fn new(tok: tokenizers::Tokenizer, lm_metadata_chat: Option<&str>) -> Result<Chat> {
        let id = |s: &str| {
            tok.token_to_id(s)
                .ok_or_else(|| Error::Checkpoint(format!("the tokenizer has no {s}")))
        };
        let thinking_system = match lm_metadata_chat {
            Some(j) => serde_json::from_str::<serde_json::Value>(j)
                .map_err(|err| Error::Checkpoint(format!("chat: {err}")))?["thinking_system"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            None => String::new(),
        };
        let n = tok.get_vocab_size(true);
        let text = (0..n as u32)
            .map(|i| tok.decode(&[i], false).unwrap_or_default())
            .collect();
        Ok(Chat {
            end: id("<|im_end|>")?,
            eot: tok.token_to_id("<|endoftext|>"),
            think_end: id("</think>")?,
            thinking_system,
            image_pad: tok.token_to_id("<|image_pad|>"),
            trim: lm_metadata_chat.is_some(),
            text,
            tok,
        })
    }

    /// The prompt's text in the chat template.
    pub fn template(&self, system: &str, prompt: &str, thinking: bool) -> String {
        self.template_pictures(system, prompt, thinking, 0)
    }

    /// The prompt's text in the chat template with `pictures` pictures (a vision block each) before the user's text.
    pub fn template_pictures(&self, system: &str, prompt: &str, thinking: bool, pictures: usize) -> String {
        let mut s = String::new();
        let edge = |t: &'_ str| -> String { if self.trim { t.trim().into() } else { t.into() } };
        let sys = edge(system);
        let sys = sys.as_str();
        let pre = if thinking { self.thinking_system.as_str() } else { "" };
        if !sys.is_empty() || !pre.is_empty() {
            s.push_str("<|im_start|>system\n");
            if !pre.is_empty() {
                s.push_str(pre);
                if !sys.is_empty() {
                    s.push_str("\n\n");
                }
            }
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        for _ in 0..pictures {
            s.push_str("<|vision_start|><|image_pad|><|vision_end|>");
        }
        s.push_str(&edge(prompt));
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        s.push_str(if thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        });
        s
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tok
            .encode(text, false)
            .map_err(|err| Error::Checkpoint(format!("tokenizer: {err}")))?
            .get_ids()
            .to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids, false).unwrap_or_default()
    }
}

/// A small, seeded generator (SplitMix64): uniform numbers in [0, 1).
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A sampling distribution: the tokens it may give, most likely first, with their weights (`p`, summing to `z`:
/// the softmax's probabilities before renormalizing, as the draw uses them).
struct Dist {
    p: Vec<f64>,
    ids: Vec<u32>,
    z: f64,
}

impl Dist {
    /// The probability of `id` (0 if the filters dropped it).
    fn prob(&self, id: u32) -> f64 {
        self.ids
            .iter()
            .position(|&i| i == id)
            .map_or(0.0, |i| self.p[i] / self.z)
    }

    /// Its tokens that `ok` keeps, renormalized (None: it keeps none).
    fn restrict(self, ok: impl Fn(u32) -> bool) -> Option<Dist> {
        let (ids, p): (Vec<u32>, Vec<f64>) = self.ids.into_iter().zip(self.p).filter(|(i, _)| ok(*i)).unzip();
        (!ids.is_empty()).then(|| Dist {
            z: p.iter().sum(),
            p,
            ids,
        })
    }
}

/// The `k` largest of `logits` that `ok` keeps (value, index), in no order: one pass, a buffer of k and its least
/// (ties to the earlier index).
fn top_k(logits: &[f32], k: usize, ok: &dyn Fn(usize) -> bool) -> Vec<(f32, usize)> {
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(k);
    // (the least kept: its value and place in `top`)
    let mut least = (f32::NEG_INFINITY, 0usize);
    for (i, &v) in logits.iter().enumerate() {
        if top.len() == k && v.total_cmp(&least.0).is_le() || !ok(i) {
            continue;
        }
        if top.len() < k {
            top.push((v, i));
            if top.len() < k {
                continue;
            }
        } else {
            top[least.1] = (v, i);
        }
        least = top.iter().enumerate().fold((f32::INFINITY, 0), |m, (j, x)| {
            if x.0.total_cmp(&m.0).is_lt() { (x.0, j) } else { m }
        });
    }
    top
}

/// The distribution the next token is drawn from, `allowed` (if any) masking the vocabulary.
fn dist(logits: &[f32], s: &Sampling, allowed: Option<&dyn Fn(usize) -> bool>) -> Dist {
    let ok = |i: usize| allowed.is_none_or(|f| f(i));
    if s.greedy {
        let mut best = (f32::NEG_INFINITY, 0usize);
        for (i, v) in logits.iter().enumerate() {
            if ok(i) && *v > best.0 {
                best = (*v, i);
            }
        }
        return Dist {
            p: vec![1.0],
            ids: vec![best.1 as u32],
            z: 1.0,
        };
    }
    let t = s.temperature.max(1e-5) as f64;
    // (the top k selected in one pass, before anything else: the vocabulary is a quarter of a million, k a few dozen)
    let mut c: Vec<(f64, usize)> = if s.top_k > 0 {
        top_k(logits, s.top_k, &ok)
            .into_iter()
            .map(|(v, i)| (v as f64 / t, i))
            .collect()
    } else {
        logits
            .iter()
            .enumerate()
            .filter(|(i, _)| ok(*i))
            .map(|(i, v)| (*v as f64 / t, i))
            .collect()
    };
    c.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mx = c[0].0;
    let mut p: Vec<f64> = c.iter().map(|(v, _)| (v - mx).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= z);
    // top p: the smallest prefix whose probability reaches it (the first always kept)
    let mut keep = p.len();
    let mut acc = 0.0;
    for (i, v) in p.iter().enumerate() {
        acc += v;
        if acc >= s.top_p as f64 {
            keep = i + 1;
            break;
        }
    }
    // min p: at least min_p times the most likely
    let floor = s.min_p as f64 * p[0];
    keep = keep.min(p.iter().take_while(|v| **v >= floor).count().max(1));
    p.truncate(keep);
    Dist {
        z: p.iter().sum(),
        p,
        ids: c[..keep].iter().map(|(_, i)| *i as u32).collect(),
    }
}

/// The next token from `logits` as `s` says (models::qwen3's generation shares this sampler).
pub(crate) fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> u32 {
    draw(&dist(logits, s, None), rng)
}

/// A draw from a distribution (greedy: its one token, no number drawn).
fn draw(d: &Dist, rng: &mut Rng) -> u32 {
    if d.ids.len() == 1 {
        return d.ids[0];
    }
    let mut u = rng.next() * d.z;
    for i in 0..d.ids.len() {
        u -= d.p[i];
        if u <= 0.0 {
            return d.ids[i];
        }
    }
    d.ids[d.ids.len() - 1]
}

/// Speculative sampling's check of a draft `d` drawn from `q` against the model's `p`: kept with probability
/// min(1, p(d) / q(d)); else the replacement, drawn from max(0, p - q) renormalized.
fn verify(p: &Dist, q: &Dist, d: u32, rng: &mut Rng) -> std::result::Result<(), u32> {
    let (pd, qd) = (p.prob(d), q.prob(d));
    if pd >= qd || (pd > 0.0 && rng.next() * qd < pd) {
        return Ok(());
    }
    let w: Vec<f64> = p
        .ids
        .iter()
        .zip(&p.p)
        .map(|(&i, &v)| (v / p.z - q.prob(i)).max(0.0))
        .collect();
    let z: f64 = w.iter().sum();
    if z <= 0.0 {
        return Err(p.ids[0]);
    }
    let r = Dist {
        p: w,
        ids: p.ids.clone(),
        z,
    };
    let mut u = rng.next() * r.z;
    for i in 0..r.ids.len() {
        u -= r.p[i];
        if u <= 0.0 && r.p[i] > 0.0 {
            return Err(r.ids[i]);
        }
    }
    Err(*r.ids.iter().zip(&r.p).rev().find(|(_, v)| **v > 0.0).unwrap().0)
}

/// `logits` with `presence` taken off each of the `seen` tokens' (borrowed as they are when there is nothing to take).
fn penalized<'a>(
    logits: &'a [f32],
    seen: &std::collections::BTreeSet<u32>,
    presence: f32,
) -> std::borrow::Cow<'a, [f32]> {
    if presence == 0.0 || seen.is_empty() {
        return std::borrow::Cow::Borrowed(logits);
    }
    let mut l = logits.to_vec();
    for &t in seen {
        if let Some(v) = l.get_mut(t as usize) {
            *v -= presence;
        }
    }
    std::borrow::Cow::Owned(l)
}

/// Where the answer stands, for the guards: past the thinking, whether its object has opened (JSON), its text so far
/// (calls; each token's text decoded alone).
struct Track<'c> {
    chat: &'c Chat,
    guard: bool,
    calls: Option<&'c Calls>,
    in_answer: bool,
    opened: bool,
    answer: String,
    /// the tokens generated so far, for the presence penalty
    seen: std::collections::BTreeSet<u32>,
}

impl Track<'_> {
    /// The guard's mask now (None: no restriction).
    fn mask(&self) -> Option<impl Fn(usize) -> bool + '_> {
        (self.guard && self.in_answer && !self.opened).then_some(move |i: usize| -> bool {
            if self.chat.ends(i as u32) {
                return false;
            }
            let s = self.chat.text.get(i).map(String::as_str).unwrap_or("");
            let t = s.trim_start();
            // whitespace (not yet the object), or the object's start
            t.is_empty() && !s.is_empty() || t.starts_with('{')
        })
    }

    /// Whether the calls guard lets `t` come next.
    fn fits(&self, calls: &Calls, t: u32) -> bool {
        if self.chat.ends(t) {
            return calls.fit(&self.answer) == Fit::Complete;
        }
        // (a token with no text never moves the answer on: taken, it could be taken forever)
        let text = self.chat.token_text(t);
        if text.is_empty() {
            return false;
        }
        let mut a = self.answer.clone();
        a.push_str(text);
        calls.fit(&a) != Fit::No
    }

    fn dist(&self, logits: &[f32], s: &Sampling) -> Dist {
        let logits = penalized(logits, &self.seen, s.presence);
        let logits = &logits[..];
        let d = match self.mask() {
            Some(m) => dist(logits, s, Some(&m)),
            None => dist(logits, s, None),
        };
        let Some(calls) = self.calls.filter(|_| self.in_answer) else {
            return d;
        };
        if let Some(d) = d.restrict(|t| self.fits(calls, t)) {
            return d;
        }
        // (none of the distribution's tokens holds to the format: the most likely token that does)
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let t = order
            .into_iter()
            .map(|i| i as u32)
            .find(|&t| self.fits(calls, t))
            .unwrap_or(self.chat.end);
        Dist {
            p: vec![1.0],
            ids: vec![t],
            z: 1.0,
        }
    }

    fn push(&mut self, t: u32) {
        self.seen.insert(t);
        if t == self.chat.think_end && !self.in_answer {
            self.in_answer = true;
        } else if self.in_answer {
            let s = self.chat.token_text(t);
            self.opened |= s.contains('{');
            if self.calls.is_some() {
                self.answer.push_str(s);
            }
        }
    }
}

/// Rows a .. b of a [rows, d] tensor (through the host).
fn rows(e: &Engine, t: &Tensor, a: usize, b: usize) -> Result<Tensor> {
    let [_, d] = t.shape.dims2("rows")?;
    Tensor::from_f32(&e.dev, [b - a, d], &t.to_f32()?[a * d..b * d])
}

/// Two [rows, d] tensors' rows one after the other (through the host).
fn cat(e: &Engine, a: &[f32], b: &Tensor) -> Result<Tensor> {
    let [n, d] = b.shape.dims2("rows")?;
    let mut v = a.to_vec();
    v.extend(b.to_f32()?);
    Tensor::from_f32(&e.dev, [a.len() / d + n, d], &v)
}

/// Generates a request's answer. `each` is told each token's count as it comes, and stops the generation by answering
/// false (what was generated so far is answered, `finished` false).
pub fn generate(
    e: &Engine,
    lm: &Lm,
    chat: &Chat,
    r: &Request,
    each: impl FnMut(usize, &[u32]) -> bool,
) -> Result<Generated> {
    let ids = chat.encode(&chat.template_pictures(&r.system, &r.prompt, r.thinking, r.pictures.len()))?;
    let run = Run {
        ids,
        pictures: &r.pictures,
        thinking: r.thinking,
        max_tokens: r.max_tokens,
        sampling: &r.sampling,
        guard: if r.json_guard { Guard::Json } else { Guard::None },
        speculate: r.speculate,
        tail: PREFIX_TAIL,
        extend: false,
    };
    generate_ids(e, lm, chat, &run, each)
}

/// Generates the answer to a prompt in its template, as `generate`.
pub fn generate_ids(
    e: &Engine,
    lm: &Lm,
    chat: &Chat,
    r: &Run,
    mut each: impl FnMut(usize, &[u32]) -> bool,
) -> Result<Generated> {
    ensure!(r.max_tokens > 0, "no tokens to generate");
    // each picture's <|image_pad|> as many rows as it has tokens, and their positions
    let mut prompt = Vec::with_capacity(r.ids.len());
    let mut at: Vec<(usize, (usize, usize))> = Vec::new();
    for &id in &r.ids {
        if Some(id) == chat.image_pad && at.len() < r.pictures.len() {
            let p = &r.pictures[at.len()];
            let [n, _] = p.tokens.shape.dims2("picture tokens")?;
            ensure!(
                n == p.grid.0 * p.grid.1,
                "a picture of {n} tokens for a grid of {:?}",
                p.grid
            );
            at.push((prompt.len(), p.grid));
            prompt.extend(std::iter::repeat_n(id, n));
        } else {
            prompt.push(id);
        }
    }
    ensure!(
        at.len() == r.pictures.len(),
        "the tokenizer gave no place for the pictures (<|image_pad|>)"
    );
    // (the start kept for the next generation ends before the first picture without a key, and not inside one; it
    // is reused only where the pictures in it are the same)
    let unkeyed = at
        .iter()
        .zip(r.pictures)
        .find(|(_, p)| p.key.is_none())
        .map_or(usize::MAX, |((s, _), _)| *s);
    let cut = |n: usize| -> usize {
        let n = n.min(unkeyed);
        at.iter()
            .find(|(s, (gh, gw))| *s < n && n < s + gh * gw)
            .map_or(n, |(s, _)| *s)
    };
    let keys_before = |n: usize| -> Vec<(usize, u64)> {
        at.iter()
            .zip(r.pictures)
            .filter(|((s, _), _)| *s < n)
            .map(|((s, _), p)| (*s, p.key.unwrap_or(0)))
            .collect()
    };
    let positions = (!at.is_empty()).then(|| mrope_positions(prompt.len(), &at));
    let with_positions = |st: &mut State| {
        if let Some((p, d)) = &positions {
            st.mpos = Some(p.clone());
            st.delta = *d;
        }
    };
    // rows from .. to of the prompt through the model, the pictures among them in place of their rows
    let fwd = |st: &mut State, from: usize, to: usize| -> Result<Tensor> {
        let pics: Vec<(usize, &Tensor)> = at
            .iter()
            .zip(r.pictures)
            .filter(|((s, _), _)| *s >= from && *s < to)
            .map(|((s, _), p)| (s - from, &p.tokens))
            .collect();
        lm.forward_pictures(e, st, &prompt[from..to], &pics)
    };
    let spec = r.speculate && lm.has_mtp();
    // (a pass may run one token past the last kept)
    let cap = prompt.len() + r.max_tokens + 2;
    let d = lm.cfg.d;
    // (a model that does not fit the card: what fits held for the generation, the rest streamed each token)
    // (the reserve: the state, and a prompt's temporaries: its rows' activations through the widest layer and one
    // weight expanded to F32, with room to spare)
    let temps = (prompt.len() * (lm.cfg.ffn * 3 + lm.cfg.d * 4) * 4) as u64 + (lm.cfg.ffn * lm.cfg.d * 4) as u64;
    let _held = lm.hold_fitting(e, lm.state_bytes(cap) + temps + (512 << 20))?;
    let t0 = std::time::Instant::now();
    // The prompt's start from the kept state when it starts the same way (a template's task prompt), else run and
    // kept for the next: all of the prompt but its last PREFIX_TAIL tokens, where a template puts the request.
    // With drafting, the MTP layer also runs over the prompt (row i: hidden state i and token i + 1), all but the
    // last row, which waits for the first generated token (`pending`, F32 rows mtp_pos .. pos).
    let mtp_over = |st: &mut State, h: &Tensor, upto: usize| -> Result<()> {
        // (rows st.mtp_pos .. upto of the prompt, `h` holding rows st.mtp_pos ..)
        let n = upto - st.mtp_pos;
        if n > 0 {
            let next = prompt[st.mtp_pos + 1..upto + 1].to_vec();
            lm.mtp(e, st, &rows(e, h, 0, n)?, &next)?;
        }
        Ok(())
    };
    let mut st: State;
    let kept = lm.prefix.lock().unwrap();
    let hit = kept
        .as_ref()
        .filter(|s| {
            s.ids.len() < prompt.len()
                && s.ids.len() <= unkeyed
                && prompt.starts_with(&s.ids)
                && s.pictures == keys_before(s.ids.len())
        })
        // (drafting needs the MTP layer's rows too: a state kept without them is run again)
        .filter(|s| !spec || (s.mtp_pos > 0 && s.pending.len() == (s.ids.len() - s.mtp_pos) * d));
    // the prompt from `from` on still to run; the MTP layer's rows before it it has not taken (`before`)
    let (from, mut before) = match hit {
        Some(snap) => {
            st = lm.restore(e, snap, cap)?;
            (snap.ids.len(), snap.pending.clone())
        }
        None => {
            st = lm.state(e, cap)?;
            (0, Vec::new())
        }
    };
    drop(kept);
    with_positions(&mut st);
    let reused = from;
    // what is kept for the next generation: a new start when nothing was kept for this prompt, or (`extend`, a
    // conversation, which grows) one further on than the kept one
    let split = cut(prompt.len().saturating_sub(r.tail));
    let from = if split >= PREFIX_MIN && split > from && (from == 0 || r.extend) {
        let h1 = fwd(&mut st, from, split)?;
        let mut keep = Vec::new();
        if spec {
            let all = if before.is_empty() {
                h1.clone()
            } else {
                cat(e, &before, &h1)?
            };
            mtp_over(&mut st, &all, split - 1)?;
            let n = h1.shape.dims2("h")?[0];
            keep = rows(e, &h1, n - 1, n)?.to_f32()?;
        }
        let mut snap = lm.snapshot(&st, &prompt[..split], &keep)?;
        snap.pictures = keys_before(split);
        *lm.prefix.lock().unwrap() = Some(snap);
        before = keep;
        split
    } else {
        from
    };
    let h = fwd(&mut st, from, prompt.len())?;
    let pend = if spec {
        let all = if before.is_empty() {
            h.clone()
        } else {
            cat(e, &before, &h)?
        };
        mtp_over(&mut st, &all, prompt.len() - 1)?;
        let n = h.shape.dims2("h")?[0];
        Some(rows(e, &h, n - 1, n)?)
    } else {
        None
    };
    let [n, _] = h.shape.dims2("hidden")?;
    let last = crate::tensor::Tensor::from_f32(&e.dev, [1, d], &h.to_f32()?[(n - 1) * d..])?;
    let mut logits = lm.logits(e, &last)?.remove(0);
    let prefill_s = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let mut rng = Rng(r.sampling.seed);
    let mut out: Vec<u32> = Vec::new();
    // (the answer starts after </think>, or at once without thinking)
    let mut track = Track {
        chat,
        guard: matches!(r.guard, Guard::Json),
        calls: match r.guard {
            Guard::Calls(c) => Some(c),
            _ => None,
        },
        in_answer: !r.thinking,
        opened: false,
        answer: String::new(),
        seen: Default::default(),
    };
    let mut finished = false;
    let (mut drafted, mut accepted) = (0, 0);
    // drafting: the hidden rows the MTP layer has not taken, the token after each but the last, and the next token
    // when a rejected draft's replacement already chose it
    let mut pend = pend;
    let mut pend_next: Vec<u32> = Vec::new();
    let mut preset: Option<u32> = None;
    'run: while out.len() < r.max_tokens {
        let next = match preset.take() {
            Some(t) => t,
            None => draw(&track.dist(&logits, r.sampling), &mut rng),
        };
        if chat.ends(next) {
            finished = true;
            break;
        }
        out.push(next);
        track.push(next);
        if !each(out.len(), &out) {
            break;
        }
        let Some(ph) = pend.as_ref() else {
            let h = lm.forward(e, &mut st, &[next])?;
            logits = lm.logits(e, &h)?.remove(0);
            continue;
        };
        if out.len() >= r.max_tokens {
            break;
        }
        // the draft: the MTP layer over the rows it has not taken, the last row's logits
        let mut nx = std::mem::take(&mut pend_next);
        nx.push(next);
        let m = lm.mtp(e, &mut st, ph, &nx)?;
        let mr = m.shape.dims2("mtp")?[0];
        let q = track.dist(&lm.logits(e, &rows(e, &m, mr - 1, mr)?)?.remove(0), r.sampling);
        let dr = draw(&q, &mut rng);
        drafted += 1;
        // the next token and the draft together; the state after the first kept for a rejection
        let h = lm.forward_keep(e, &mut st, &[next, dr], 1)?;
        let mut lg = lm.logits(e, &h)?;
        let p = track.dist(&lg[0], r.sampling);
        match verify(&p, &q, dr, &mut rng) {
            Ok(()) => {
                accepted += 1;
                if chat.ends(dr) {
                    finished = true;
                    break 'run;
                }
                out.push(dr);
                track.push(dr);
                if !each(out.len(), &out) {
                    break;
                }
                logits = lg.remove(1);
                pend = Some(h);
                pend_next = vec![dr];
            }
            Err(rep) => {
                lm.rewind(&mut st)?;
                preset = Some(rep);
                pend = Some(rows(e, &h, 0, 1)?);
            }
        }
    }
    let text = chat.decode(&out);
    let (thinking, answer) = match text.split_once("</think>") {
        Some((a, b)) => (a.trim().to_string(), b.trim().to_string()),
        None if r.thinking => (text.trim().to_string(), String::new()),
        None => (String::new(), text.trim().to_string()),
    };
    Ok(Generated {
        prompt_tokens: prompt.len(),
        prompt_reused: reused,
        tokens: out,
        thinking,
        answer,
        finished,
        prefill_s,
        decode_s: t0.elapsed().as_secs_f64(),
        drafted,
        accepted,
    })
}

#[cfg(test)]
mod tests {
    /// The one-pass top k keeps the same values as a sort does, masked tokens left out.
    #[test]
    fn top_k_keeps_the_k_largest() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let logits: Vec<f32> = (0..5000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 10_000) as f32 / 100.0 - 50.0
            })
            .collect();
        for k in [1, 2, 20, 64, 5000, 6000] {
            let ok = |i: usize| i % 7 != 3;
            let mut want: Vec<f32> = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| ok(*i))
                .map(|(_, v)| *v)
                .collect();
            want.sort_by(|a, b| b.total_cmp(a));
            want.truncate(k);
            let got = super::top_k(&logits, k, &ok);
            assert!(got.iter().all(|(v, i)| ok(*i) && logits[*i] == *v));
            let mut got: Vec<f32> = got.into_iter().map(|(v, _)| v).collect();
            got.sort_by(|a, b| b.total_cmp(a));
            assert_eq!(got, want, "k {k}");
        }
    }

    /// A picture's positions: two text rows, a 2 x 3 picture (t at its start, h and w its start plus row and column),
    /// then the text from its start plus its longer side.
    #[test]
    fn a_pictures_positions_are_its_rows_and_columns() {
        let (p, delta) = mrope_positions(10, &[(2, (2, 3))]);
        assert_eq!(
            p,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 3],
                [2, 2, 4],
                [2, 3, 2],
                [2, 3, 3],
                [2, 3, 4],
                [5, 5, 5],
                [6, 6, 6],
            ]
        );
        // (the next row, 10, at 7)
        assert_eq!(delta, -3);
        assert_eq!(mrope_positions(3, &[]), (vec![[0; 3], [1; 3], [2; 3]], 0));
    }

    use super::*;

    /// Speculative sampling keeps the model's distribution: over many drafts from q checked against p, the tokens
    /// kept or put in their place are distributed as p.
    /// The presence penalty takes its constant off the tokens generated so far, and only theirs: a seen token that led
    /// by less than the penalty loses the greedy pick.
    #[test]
    fn the_presence_penalty_lowers_seen_tokens() {
        let s = Sampling {
            greedy: true,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence: 0.5,
            seed: 1,
        };
        let logits = [2.0f32, 1.9, 0.0, 1.0];
        let seen: std::collections::BTreeSet<u32> = [0, 3].into();
        assert_eq!(&penalized(&logits, &seen, s.presence)[..], &[1.5, 1.9, 0.0, 0.5]);
        assert_eq!(dist(&penalized(&logits, &seen, s.presence), &s, None).ids, vec![1]);
        assert_eq!(
            dist(&penalized(&logits, &Default::default(), s.presence), &s, None).ids,
            vec![0]
        );
        assert!(matches!(penalized(&logits, &seen, 0.0), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn verify_keeps_the_distribution() {
        let p = Dist {
            p: vec![0.5, 0.3, 0.2],
            ids: vec![1, 2, 3],
            z: 1.0,
        };
        let q = Dist {
            p: vec![0.6, 0.3, 0.1],
            ids: vec![2, 4, 1],
            z: 1.0,
        };
        let mut rng = Rng(7);
        let mut count = [0usize; 5];
        let n = 400_000;
        for _ in 0..n {
            let d = draw(&q, &mut rng);
            let t = match verify(&p, &q, d, &mut rng) {
                Ok(()) => d,
                Err(r) => r,
            };
            count[t as usize] += 1;
        }
        for (id, want) in [(1, 0.5), (2, 0.3), (3, 0.2), (4, 0.0)] {
            let got = count[id] as f64 / n as f64;
            assert!((got - want).abs() < 0.005, "token {id}: {got} against {want}");
        }
    }
}
