//! Ideogram 4.6's magic prompt: a plain request rewritten into the structured caption the model reads, by its text
//! encoder (Qwen3-VL 8B) generating with the magic-prompt LoRA (models::qwen3::generate), prompted as its authors
//! trained it (ideogram-oss/ideogram4.6, `lora_magic_prompt.py`):
//! - text to image, two generations: the request into a brief (`Aspect ratio: <W:H or auto>\nPrompt: <request>`,
//!   answered as `{"aspect_ratio", "prompt"}`), then the brief into the caption (the same user turn with the brief),
//!   whose aspect ratio and boxes are dropped and whose elements' keys are put in the caption's order;
//! - an edit, one generation: the reference pictures, then their aspect ratios and the request, answered with a
//!   target canvas (dropped: the output's size is the latent's) and the instruction caption, kept to its known keys.
//!
//! The captions are minified JSON with their keys in the order the model was trained on (`Json` keeps the order the
//! generation wrote them in).

use crate::Engine;
use crate::error::{Error, Result};
use crate::models::qwen3::generate::Lora;
use crate::models::qwen3::te::TextEncoder;
use crate::models::qwen35::generate::Sampling;

/// The system prompts the magic-prompt LoRA was trained with, verbatim (`magic_prompts.json`: text to image's brief and
/// caption, an edit's).
struct Prompts {
    brief: String,
    caption: String,
    edit: String,
}

fn prompts() -> Result<Prompts> {
    let v: serde_json::Value = serde_json::from_str(include_str!("magic_prompts.json"))
        .map_err(|err| Error::Checkpoint(format!("magic prompts: {err}")))?;
    let get = |k: &str| -> Result<String> {
        v[k].as_str()
            .map(str::to_string)
            .ok_or_else(|| Error::Checkpoint(format!("magic prompts: no {k}")))
    };
    Ok(Prompts {
        brief: get("text_to_image_brief")?,
        caption: get("text_to_image_caption")?,
        edit: get("image_to_image")?,
    })
}

/// The sampling the LoRA was trained for: temperature 0.7, top k 20, top p 0.8.
pub fn sampling(seed: u64) -> Sampling {
    Sampling {
        greedy: false,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        min_p: 0.0,
        presence: 0.0,
        seed,
    }
}

/// `w:h` in lowest terms.
pub fn ratio(w: usize, h: usize) -> String {
    let (mut a, mut b) = (w.max(1), h.max(1));
    while b != 0 {
        (a, b) = (b, a % b);
    }
    format!("{}:{}", w.max(1) / a, h.max(1) / a)
}

/// `ratio`, clamped to 1:6 .. 6:1 (a reference's, as the edit prompt was trained with).
pub fn ratio_clamped(w: usize, h: usize) -> String {
    if w > 6 * h {
        "6:1".into()
    } else if h > 6 * w {
        "1:6".into()
    } else {
        ratio(w, h)
    }
}

/// A text-to-image expansion: the request, the size whose aspect ratio it is for (None: the model picks the framing),
/// generated with `s` (its seed for each generation, as the LoRA's authors seed each), each generation at most `max` tokens. `each`
/// sees every token (which generation, 0 or 1, and its count) and stops it by answering false. Answers the brief and
/// the caption.
#[allow(clippy::too_many_arguments)]
pub fn expand(
    e: &Engine,
    te: &TextEncoder,
    lora: &Lora,
    request: &str,
    size: Option<(usize, usize)>,
    s: &Sampling,
    max: usize,
    mut each: impl FnMut(usize, usize) -> bool,
) -> Result<(String, String)> {
    let p = prompts()?;
    let turn = |text: &str| text_to_image_turn(text, size);
    let mut run = |k: usize, system: &str, user: &str, seed: u64| -> Result<String> {
        let ids = te.chat_tokens(system, user)?;
        let s = Sampling { seed, ..s.clone() };
        let g = te.generate(e, &ids, &[], Some(lora), &s, max, |n, _| each(k, n))?;
        if !g.finished && g.ids.len() >= max {
            return Err(Error::Shape(format!(
                "magic prompt: the answer ran past {max} tokens and was cut off; raise max tokens"
            )));
        }
        te.text_of(&g.ids)
    };
    let answer = run(0, &p.brief, &turn(request), s.seed)?;
    let brief = parse_brief(&answer)?;
    let answer = run(1, &p.caption, &turn(&brief), s.seed)?;
    Ok((brief, parse_caption(&answer)?))
}

/// A text-to-image generation's user turn: the aspect ratio of `size` (None: auto) and the request or brief.
pub fn text_to_image_turn(text: &str, size: Option<(usize, usize)>) -> String {
    let ar = size.map_or_else(|| "auto".to_string(), |(w, h)| ratio(w, h));
    format!("Aspect ratio: {ar}\nPrompt: {text}")
}

/// Text to image's system prompts: the brief's and the caption's.
pub fn text_to_image_systems() -> Result<(String, String)> {
    let p = prompts()?;
    Ok((p.brief, p.caption))
}

/// An edit's expansion: the request and its reference pictures (each h x w x 3 in 0..1, the first the one edited),
/// generated with `s`, at most `max` tokens; `each` sees every token's count and stops it by answering false. Answers
/// the instruction caption.
#[allow(clippy::too_many_arguments)]
pub fn edit(
    e: &Engine,
    te: &TextEncoder,
    lora: &Lora,
    request: &str,
    pictures: &[(&[f32], usize, usize)],
    s: &Sampling,
    max: usize,
    mut each: impl FnMut(usize) -> bool,
) -> Result<String> {
    // (the encoder's own tower when it has one loaded; else one loaded for these pictures and freed before the
    // generation, so it takes no room from the generation or from the nodes after it)
    let seen = {
        let own;
        let tower = match te.vision_loaded() {
            Some(v) => v,
            None => {
                own = te.vision_apart(e)?;
                &own
            }
        };
        let mut seen = Vec::with_capacity(pictures.len());
        for (rgb, w, h) in pictures {
            let (tw, th) = reference_size(*w, *h);
            let px = crate::models::qwen3::vision::area_scale(rgb, *w, *h, tw, th);
            seen.push(lora.see(e, tower, &px, tw, th)?);
        }
        seen
    };
    let sizes: Vec<(usize, usize)> = pictures.iter().map(|(_, w, h)| (*w, *h)).collect();
    let user = format!(
        "{}{}",
        "<|vision_start|><|image_pad|><|vision_end|>".repeat(pictures.len()),
        edit_turn(request, &sizes)
    );
    let ids = te.chat_tokens(&edit_system()?, &user)?;
    let g = te.generate(e, &ids, &seen, Some(lora), s, max, |n, _| each(n))?;
    if !g.finished && g.ids.len() >= max {
        return Err(Error::Shape(format!(
            "magic prompt: the answer ran past {max} tokens and was cut off; raise max tokens"
        )));
    }
    parse_edit(&te.text_of(&g.ids)?)
}

/// The size a reference is seen at: shrunk to 1024 on its longer side if larger (as the LoRA's training shrank them),
/// then its sides rounded to multiples of 32 within 65,536 .. 16,777,216 pixels (the processor it was trained with).
pub fn reference_size(w: usize, h: usize) -> (usize, usize) {
    let (mut w, mut h) = (w.max(1) as f64, h.max(1) as f64);
    if w.max(h) > 1024.0 {
        let k = 1024.0 / w.max(h);
        (w, h) = ((w * k).round().max(1.0), (h * k).round().max(1.0));
    }
    let f = 32.0;
    let (min, max) = (65_536.0, 16_777_216.0);
    let (mut hb, mut wb) = ((h / f).round_ties_even() * f, (w / f).round_ties_even() * f);
    if hb * wb > max {
        let beta = (h * w / max).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < min {
        let beta = (min / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (wb.max(f) as usize, hb.max(f) as usize)
}

/// The user turn of an edit's expansion, after its pictures: each reference's aspect ratio (from its own size), then
/// the request.
pub fn edit_turn(request: &str, sizes: &[(usize, usize)]) -> String {
    let lines: Vec<String> = sizes
        .iter()
        .enumerate()
        .map(|(i, (w, h))| format!("  image {}: {}", i + 1, ratio_clamped(*w, *h)))
        .collect();
    format!(
        "REFERENCE IMAGE ASPECT RATIOS:\n{}\n\nUSER PROMPT:\n{request}",
        lines.join("\n")
    )
}

/// An edit's system prompt.
pub fn edit_system() -> Result<String> {
    Ok(prompts()?.edit)
}

/// A generation's text without a surrounding code fence (```json ... ```), trimmed.
fn unfenced(t: &str) -> &str {
    let t = t.trim();
    if !t.starts_with("```") {
        return t;
    }
    let body = t.split_once('\n').map_or("", |(_, b)| b);
    body.trim_end().strip_suffix("```").unwrap_or(body).trim()
}

fn not_json(what: &str, t: &str) -> Error {
    let cut: String = t.chars().take(300).collect();
    Error::Shape(format!(
        "magic prompt: the answer is not {what}; try another seed: {cut}"
    ))
}

/// A brief's `prompt`.
pub fn parse_brief(answer: &str) -> Result<String> {
    let v = Json::parse(unfenced(answer)).ok_or_else(|| not_json("a brief", answer))?;
    match v.get("prompt") {
        Some(Json::Str(s)) if !s.trim().is_empty() => Ok(s.clone()),
        _ => Err(not_json("a brief", answer)),
    }
}

/// The caption the model reads: no aspect ratio, no element boxes, each element's keys as the caption orders them
/// (type, bbox, text, desc, color_palette, then any others as written), minified.
pub fn parse_caption(answer: &str) -> Result<String> {
    let Some(Json::Obj(mut top)) = Json::parse(unfenced(answer)) else {
        return Err(not_json("a JSON caption", answer));
    };
    top.retain(|(k, _)| k != "aspect_ratio");
    for (k, v) in top.iter_mut() {
        if k != "compositional_deconstruction" {
            continue;
        }
        let Json::Obj(cd) = v else { continue };
        for (k, v) in cd.iter_mut() {
            if k != "elements" {
                continue;
            }
            let Json::Arr(els) = v else { continue };
            for el in els.iter_mut() {
                if let Json::Obj(f) = el {
                    f.retain(|(k, _)| k != "bbox");
                    order(f, &["type", "bbox", "text", "desc", "color_palette"]);
                }
            }
        }
    }
    Ok(Json::Obj(top).to_string())
}

/// An edit's answer as the model reads it: `{"instruction_caption": {...}}` with its five fields in order (those
/// present) and each list entry's type and desc (other keys and the target canvas dropped), minified.
pub fn parse_edit(answer: &str) -> Result<String> {
    let v = Json::parse(unfenced(answer)).ok_or_else(|| not_json("an edit caption", answer))?;
    let Some(Json::Obj(ic)) = v.get("instruction_caption") else {
        return Err(not_json("an edit caption", answer));
    };
    let mut out = Vec::new();
    for key in [
        "high_level_instruction",
        "content_change_instructions",
        "content_that_stay_the_same",
        "style_change_instructions",
        "style_that_stay_the_same",
    ] {
        let Some((_, v)) = ic.iter().find(|(k, _)| k == key) else {
            continue;
        };
        let v = match v {
            Json::Arr(a) => Json::Arr(
                a.iter()
                    .map(|en| match en {
                        Json::Obj(f) => Json::Obj(
                            ["type", "desc"]
                                .iter()
                                .filter_map(|k| f.iter().find(|(fk, _)| fk == k).cloned())
                                .collect(),
                        ),
                        other => other.clone(),
                    })
                    .collect(),
            ),
            other => other.clone(),
        };
        out.push((key.to_string(), v));
    }
    Ok(Json::Obj(vec![("instruction_caption".into(), Json::Obj(out))]).to_string())
}

/// An object's fields put in `keys`' order, the others after them as they were.
fn order(f: &mut [(String, Json)], keys: &[&str]) {
    let rank = |k: &str| keys.iter().position(|x| *x == k).unwrap_or(keys.len());
    f.sort_by_key(|(k, _)| rank(k));
}

/// JSON that keeps its objects' keys in the order they were written.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(serde_json::Number),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// The JSON value `t` is (nothing after it but whitespace), or None.
    pub fn parse(t: &str) -> Option<Json> {
        serde_json::from_str(t).ok()
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(f) => f.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

impl std::fmt::Display for Json {
    /// Minified, strings escaped as JSON requires and no more (non-ASCII written as it is).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = |x: &str| serde_json::to_string(x).map_err(|_| std::fmt::Error);
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(b) => write!(f, "{b}"),
            Json::Num(n) => write!(f, "{n}"),
            Json::Str(x) => f.write_str(&s(x)?),
            Json::Arr(a) => {
                f.write_str("[")?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
            Json::Obj(o) => {
                f.write_str("{")?;
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{}:{v}", s(k)?)?;
                }
                f.write_str("}")
            }
        }
    }
}

impl<'de> serde::Deserialize<'de> for Json {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Json, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> std::result::Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, b: bool) -> std::result::Result<Json, E> {
                Ok(Json::Bool(b))
            }
            fn visit_i64<E>(self, n: i64) -> std::result::Result<Json, E> {
                Ok(Json::Num(n.into()))
            }
            fn visit_u64<E>(self, n: u64) -> std::result::Result<Json, E> {
                Ok(Json::Num(n.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, n: f64) -> std::result::Result<Json, E> {
                serde_json::Number::from_f64(n)
                    .map(Json::Num)
                    .ok_or_else(|| E::custom("not a finite number"))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<Json, E> {
                Ok(Json::Str(s.to_string()))
            }
            fn visit_string<E>(self, s: String) -> std::result::Result<Json, E> {
                Ok(Json::Str(s))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Json, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element()? {
                    v.push(x);
                }
                Ok(Json::Arr(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> std::result::Result<Json, A::Error> {
                let mut v: Vec<(String, Json)> = Vec::new();
                while let Some((k, x)) = a.next_entry::<String, Json>()? {
                    // (a repeated key: the last one, where the first was)
                    match v.iter_mut().find(|(kk, _)| *kk == k) {
                        Some(slot) => slot.1 = x,
                        None => v.push((k, x)),
                    }
                }
                Ok(Json::Obj(v))
            }
        }
        d.deserialize_any(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_drops_ratio_and_boxes_and_orders_keys() {
        let a = "```json\n{\"aspect_ratio\":\"1:1\",\"high_level_description\":\"A café, \\\"open\\\"\",\
                 \"compositional_deconstruction\":{\"background\":\"b\",\"elements\":[{\"desc\":\"d\",\"type\":\"text\",\
                 \"bbox\":[1,2,3,4],\"text\":\"OPEN\"},{\"type\":\"obj\",\"desc\":\"x\",\"z\":1.5}]}}\n```";
        assert_eq!(
            parse_caption(a).unwrap(),
            "{\"high_level_description\":\"A café, \\\"open\\\"\",\"compositional_deconstruction\":{\"background\":\"b\",\
             \"elements\":[{\"type\":\"text\",\"text\":\"OPEN\",\"desc\":\"d\"},{\"type\":\"obj\",\"desc\":\"x\",\"z\":1.5}]}}"
        );
    }

    #[test]
    fn brief_and_edit() {
        assert_eq!(
            parse_brief("{\"aspect_ratio\":\"16:9\",\"prompt\":\"medium: photograph\\nscene: x\"}").unwrap(),
            "medium: photograph\nscene: x"
        );
        assert!(parse_brief("{\"prompt\":\"  \"}").is_err());
        let e = "{\"target_canvas\":\"3:2\",\"instruction_caption\":{\"style_that_stay_the_same\":[],\
                 \"high_level_instruction\":\"h\",\"content_change_instructions\":[{\"desc\":\"d\",\"type\":\"t\",\"bbox\":[0]}]}}";
        assert_eq!(
            parse_edit(e).unwrap(),
            "{\"instruction_caption\":{\"high_level_instruction\":\"h\",\"content_change_instructions\":[{\"type\":\"t\",\
             \"desc\":\"d\"}],\"style_that_stay_the_same\":[]}}"
        );
        assert_eq!(ratio(1920, 1080), "16:9");
        assert_eq!(ratio_clamped(7000, 1000), "6:1");
        assert_eq!(
            edit_turn("make it red", &[(1500, 1000)]),
            "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:2\n\nUSER PROMPT:\nmake it red"
        );
    }
}
