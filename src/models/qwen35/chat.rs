//! Conversations with a Qwen3.5-family language model: a whole conversation, with the tools the model may call, in
//! the model's chat template; its tool calls held to their format and read back.
//!
//! Two dialects, as the releases' templates (Jinja) write a conversation:
//! - Qwen3.5 (Qwen3.5-9B, and any file that does not carry its template): an assistant turn's thinking is written
//!   again only after the last user message; a tool call's arguments that are not text are written as Python's
//!   `str` gives them (`True`, `None`).
//! - Qwen3.8 (a file whose `chat_template` metadata takes a reasoning effort): every assistant turn's thinking is
//!   written again; the effort's instructions open the system turn (`xhigh`, the default, and `low`; `medium` has
//!   none); arguments that are not text are written as JSON.
//!
//! Both: a system turn first, holding the tools (each as `json.dumps` writes it: ", " and ": " between items, the key
//! order kept) and how to call them, then the system message; user turns; assistant turns (thinking, text, calls);
//! tool results as one user turn of `<tool_response>` blocks; then the assistant's turn opened, with `<think>\n`
//! (thinking) or an empty think block. Each message's text is trimmed; a picture is a vision block before it.
//!
//! A tool call, as the templates teach it:
//!   <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n</tool_call>
//! `Calls` holds an answer to that: free text, then calls of the tools there are, with their own parameters (the
//! required ones before `</function>`), each value ended by `\n</parameter>\n`, and nothing after the calls but
//! more calls.

use pixelago_protocol::{ChatMessage, ToolCall};

use crate::error::{Error, Result};

/// How a model's template writes a conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Qwen35,
    Qwen38,
}

impl Dialect {
    /// The dialect of a file's `chat_template` metadata (none: Qwen3.5's).
    pub fn of(template: Option<&str>) -> Dialect {
        match template {
            Some(t) if t.contains("reasoning_effort") => Dialect::Qwen38,
            _ => Dialect::Qwen35,
        }
    }
}

const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_HOW: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const EFFORT_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const EFFORT_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
const VISION: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// A JSON string as Python's `json.dumps(ensure_ascii=False)` writes it.
fn py_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A JSON text as Python's `json.dumps(ensure_ascii=False)` writes it (the templates' `tojson`): ", " between items,
/// ": " after keys, no other space, strings escaped as Python escapes them, the key order and numbers as written.
pub fn tojson(text: &str) -> Result<String> {
    let bad = |m: &str| Error::Node(format!("a tool's JSON: {m}"));
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b' ' | b'\n' | b'\r' | b'\t' => i += 1,
            b',' => {
                out.push_str(", ");
                i += 1;
            }
            b':' => {
                out.push_str(": ");
                i += 1;
            }
            b'"' => {
                let mut j = i + 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
                let lit = text.get(i..=j).ok_or_else(|| bad("a string is not closed"))?;
                let s: String = serde_json::from_str(lit).map_err(|e| bad(&e.to_string()))?;
                py_string(&s, &mut out);
                i = j + 1;
            }
            b'{' | b'}' | b'[' | b']' => {
                out.push(b[i] as char);
                i += 1;
            }
            _ => {
                // a number or a literal, as written
                let n = text[i..]
                    .find([' ', '\n', '\r', '\t', ',', ':', '"', '{', '}', '[', ']'])
                    .unwrap_or(text.len() - i);
                out.push_str(&text[i..i + n]);
                i += n;
            }
        }
    }
    serde_json::from_str::<serde_json::Value>(text).map_err(|e| bad(&e.to_string()))?;
    Ok(out)
}

/// A value as Python's `str` writes it (Qwen3.5's arguments that are not text).
fn py_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Bool(true) => "True".into(),
        serde_json::Value::Bool(false) => "False".into(),
        serde_json::Value::Null => "None".into(),
        serde_json::Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// A message's text as the templates write it: a vision block for each picture, then the text, trimmed.
fn content(m: &ChatMessage) -> String {
    let mut s = VISION.repeat(m.images.len());
    s.push_str(&m.content);
    s.trim().to_string()
}

/// A tool call's argument as the dialect writes it.
fn argument(d: Dialect, v: &serde_json::Value) -> Result<String> {
    Ok(match (d, v) {
        (_, serde_json::Value::String(s)) => s.clone(),
        (Dialect::Qwen38, v) => tojson(&v.to_string())?,
        (Dialect::Qwen35, v @ (serde_json::Value::Object(_) | serde_json::Value::Array(_))) => tojson(&v.to_string())?,
        (Dialect::Qwen35, v) => py_str(v),
    })
}

/// The conversation in the template, the assistant's turn opened. `tools`: each tool's JSON text (written as
/// `tojson` gives it). `effort`: Qwen3.8's reasoning effort (none: its default, xhigh).
pub fn render(
    d: Dialect,
    msgs: &[ChatMessage],
    tools: &[String],
    effort: Option<&str>,
    thinking: bool,
) -> Result<String> {
    let bad = |m: String| Error::Node(format!("Chat: {m}"));
    if msgs.is_empty() {
        return Err(bad("no messages".into()));
    }
    let effort_text = match (d, thinking) {
        (Dialect::Qwen38, true) => match effort.unwrap_or("xhigh") {
            "xhigh" => EFFORT_XHIGH,
            "low" => EFFORT_LOW,
            "medium" => "",
            e => {
                return Err(bad(format!(
                    "the reasoning effort {e} is not one of xhigh, medium and low"
                )));
            }
        },
        _ => "",
    };
    let mut s = String::new();
    let system = (msgs[0].role == "system").then(|| content(&msgs[0]));
    if !tools.is_empty() {
        s.push_str("<|im_start|>system\n");
        if !effort_text.is_empty() {
            s.push_str(effort_text);
            s.push_str("\n\n");
        }
        s.push_str(TOOLS_HEAD);
        for t in tools {
            s.push('\n');
            s.push_str(&tojson(t)?);
        }
        s.push_str("\n</tools>");
        s.push_str(TOOLS_HOW);
        if let Some(c) = system.as_deref().filter(|c| !c.is_empty()) {
            s.push_str("\n\n");
            s.push_str(c);
        }
        s.push_str("<|im_end|>\n");
    } else {
        match (d, system.as_deref()) {
            (Dialect::Qwen35, Some(c)) => s.push_str(&format!("<|im_start|>system\n{c}<|im_end|>\n")),
            (Dialect::Qwen38, Some(c)) if !c.is_empty() => {
                let pre = if effort_text.is_empty() {
                    String::new()
                } else {
                    format!("{effort_text}\n\n")
                };
                s.push_str(&format!("<|im_start|>system\n{pre}{c}<|im_end|>\n"));
            }
            _ if !effort_text.is_empty() => s.push_str(&format!("<|im_start|>system\n{effort_text}<|im_end|>\n")),
            _ => {}
        }
    }
    // the last user message that is a query (not tool results passed as a user's)
    let last_query = msgs
        .iter()
        .rposition(|m| {
            let c = content(m);
            m.role == "user" && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
        })
        .ok_or_else(|| bad("no user message".into()))?;
    for (i, m) in msgs.iter().enumerate() {
        let c = content(m);
        match m.role.as_str() {
            "system" if i == 0 => {}
            "system" => return Err(bad("a system message after the first".into())),
            "user" => s.push_str(&format!("<|im_start|>user\n{c}<|im_end|>\n")),
            "assistant" => {
                let r = m.thinking.trim();
                s.push_str("<|im_start|>assistant\n");
                if d == Dialect::Qwen38 || i > last_query {
                    s.push_str(&format!("<think>\n{r}\n</think>\n\n"));
                }
                s.push_str(&c);
                for (k, call) in m.calls.iter().enumerate() {
                    s.push_str(match (k, c.is_empty()) {
                        (0, true) => "<tool_call>\n<function=",
                        (0, false) => "\n\n<tool_call>\n<function=",
                        _ => "\n<tool_call>\n<function=",
                    });
                    s.push_str(&call.name);
                    s.push_str(">\n");
                    for (name, v) in &call.arguments {
                        s.push_str(&format!("<parameter={name}>\n{}\n</parameter>\n", argument(d, v)?));
                    }
                    s.push_str("</function>\n</tool_call>");
                }
                s.push_str("<|im_end|>\n");
            }
            "tool" => {
                if i > 0 && msgs[i - 1].role != "tool" {
                    s.push_str("<|im_start|>user");
                }
                s.push_str(&format!("\n<tool_response>\n{c}\n</tool_response>"));
                if msgs.get(i + 1).is_none_or(|n| n.role != "tool") {
                    s.push_str("<|im_end|>\n");
                }
            }
            r => return Err(bad(format!("a message of role {r:?}"))),
        }
    }
    s.push_str("<|im_start|>assistant\n");
    s.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    Ok(s)
}

/// A tool as its calls are held to it: its name, its parameters (and whether each is text) and the required ones.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub params: Vec<(String, bool)>,
    pub required: Vec<String>,
}

impl Tool {
    /// A tool from its JSON (`{"type": "function", "function": {...}}`, or the function itself).
    pub fn from_json(text: &str) -> Result<Tool> {
        let bad = |m: &str| Error::Node(format!("a tool: {m}"));
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
        let f = v.get("function").unwrap_or(&v);
        let name = f["name"].as_str().ok_or_else(|| bad("no name"))?.to_string();
        let p = &f["parameters"];
        let params = p["properties"]
            .as_object()
            .map(|o| {
                o.iter()
                    .map(|(k, s)| (k.clone(), s["type"].as_str() == Some("string")))
                    .collect()
            })
            .unwrap_or_default();
        let required = p["required"]
            .as_array()
            .map(|a| a.iter().filter_map(|r| r.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        Ok(Tool { name, params, required })
    }
}

/// How a text stands against the call format: not a beginning of any answer that holds to it, a beginning that may
/// end here, or one that must go on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    No,
    Complete,
    Open,
}

/// `s` against the literal `l`: past it (the rest), a beginning of it (Open), or neither.
enum Lit<'a> {
    Past(&'a str),
    Short,
    No,
}

fn lit<'a>(s: &'a str, l: &str) -> Lit<'a> {
    if let Some(r) = s.strip_prefix(l) {
        Lit::Past(r)
    } else if l.starts_with(s) {
        Lit::Short
    } else {
        Lit::No
    }
}

/// What reading an answer found: its text before the first call, and the calls with their parameters' raw values.
struct Read<'a> {
    fit: Fit,
    text: &'a str,
    calls: Vec<(&'a str, Vec<(&'a str, &'a str)>)>,
}

/// The tools an answer's calls are held to.
pub struct Calls {
    pub tools: Vec<Tool>,
}

impl Calls {
    pub fn new(tools: &[String]) -> Result<Calls> {
        Ok(Calls {
            tools: tools.iter().map(|t| Tool::from_json(t)).collect::<Result<_>>()?,
        })
    }

    /// How the answer so far (the text after the thinking) stands.
    pub fn fit(&self, answer: &str) -> Fit {
        self.read(answer).fit
    }

    fn read<'a>(&self, answer: &'a str) -> Read<'a> {
        const OPEN: &str = "<tool_call>";
        let mut out = Read {
            fit: Fit::No,
            text: answer,
            calls: Vec::new(),
        };
        macro_rules! open {
            () => {{
                out.fit = Fit::Open;
                return out;
            }};
        }
        macro_rules! no {
            () => {{
                out.fit = Fit::No;
                return out;
            }};
        }
        macro_rules! past {
            ($s:expr, $l:expr) => {
                match lit($s, $l) {
                    Lit::Past(r) => r,
                    Lit::Short => open!(),
                    Lit::No => no!(),
                }
            };
        }
        // the text before the calls (a call's opening anywhere in it starts the calls)
        let mut rest = match answer.find(OPEN) {
            Some(i) => {
                out.text = answer[..i].trim();
                &answer[i + OPEN.len()..]
            }
            None => {
                out.text = answer.trim();
                // (an opening cut short at the end must be able to go on)
                out.fit = if (1..OPEN.len()).any(|k| answer.ends_with(&OPEN[..k])) {
                    Fit::Open
                } else {
                    Fit::Complete
                };
                return out;
            }
        };
        loop {
            rest = past!(rest, "\n<function=");
            let Some(gt) = rest.find('>') else {
                if !rest.contains('\n') && self.tools.iter().any(|t| t.name.starts_with(rest)) {
                    open!()
                }
                no!()
            };
            let name = &rest[..gt];
            let Some(tool) = self.tools.iter().find(|t| t.name == name) else {
                no!()
            };
            rest = past!(&rest[gt + 1..], "\n");
            let mut params: Vec<(&str, &str)> = Vec::new();
            loop {
                // (the closing only once the required parameters are in, another parameter only while one is
                // left: a beginning that cannot go on would hold the guard with no token to take)
                let done = tool.required.iter().all(|r| params.iter().any(|(p, _)| p == r));
                let more = tool.params.iter().any(|(p, _)| !params.iter().any(|(q, _)| q == p));
                match (lit(rest, "</function>"), lit(rest, "<parameter=")) {
                    (Lit::Past(r), _) if done => {
                        rest = past!(r, "\n</tool_call>");
                        break;
                    }
                    (_, Lit::Past(r)) if more => rest = r,
                    (Lit::Short, _) if done => open!(),
                    (_, Lit::Short) if more => open!(),
                    _ => no!(),
                }
                let Some(gt) = rest.find('>') else {
                    if !rest.contains('\n')
                        && tool
                            .params
                            .iter()
                            .any(|(p, _)| p.starts_with(rest) && !params.iter().any(|(q, _)| q == p))
                    {
                        open!()
                    }
                    no!()
                };
                let p = &rest[..gt];
                if !tool.params.iter().any(|(q, _)| q == p) || params.iter().any(|(q, _)| *q == p) {
                    no!()
                }
                rest = past!(&rest[gt + 1..], "\n");
                let Some(end) = rest.find("\n</parameter>\n") else {
                    open!()
                };
                params.push((p, &rest[..end]));
                rest = &rest[end + "\n</parameter>\n".len()..];
            }
            out.calls.push((name, params));
            // after a call: nothing, or another
            let t = rest.trim_start();
            if t.is_empty() {
                out.fit = Fit::Complete;
                return out;
            }
            rest = past!(t, OPEN);
        }
    }

    /// The answer's text before its calls and its calls (the values of parameters that are not text read as JSON
    /// where they are JSON); None when the answer does not hold to the format.
    pub fn parse(&self, answer: &str) -> Option<(String, Vec<ToolCall>)> {
        let r = self.read(answer);
        if r.fit != Fit::Complete {
            return None;
        }
        let calls = r
            .calls
            .iter()
            .map(|(name, ps)| {
                let tool = self.tools.iter().find(|t| t.name == *name);
                ToolCall {
                    name: name.to_string(),
                    arguments: ps
                        .iter()
                        .map(|(p, v)| {
                            let text = tool.is_none_or(|t| t.params.iter().any(|(q, s)| q == p && *s));
                            let val = if text {
                                serde_json::Value::String(v.to_string())
                            } else {
                                serde_json::from_str(v.trim())
                                    .unwrap_or_else(|_| serde_json::Value::String(v.to_string()))
                            };
                            (p.to_string(), val)
                        })
                        .collect(),
                }
            })
            .collect();
        Some((r.text.to_string(), calls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Calls {
        Calls::new(&[
            r#"{"type": "function", "function": {"name": "get_graph", "description": "x", "parameters": {"type": "object", "properties": {}}}}"#.into(),
            r#"{"type":"function","function":{"name":"set_inputs","parameters":{"type":"object","properties":{"node":{"type":"integer"},"inputs":{"type":"object"},"note":{"type":"string"}},"required":["node","inputs"]}}}"#.into(),
        ])
        .unwrap()
    }

    /// The JSON as Python writes it: spaces after commas and colons only, the key order kept, strings re-escaped.
    #[test]
    fn json_is_written_as_python_writes_it() {
        assert_eq!(
            tojson(r#"{"b":1,"a":[1, 2,{"c":"xé\/y\n"}] , "t":true}"#).unwrap(),
            r#"{"b": 1, "a": [1, 2, {"c": "xé/y\n"}], "t": true}"#
        );
        assert_eq!(
            tojson(r#"{"a":-1.5e3,"b":null}"#).unwrap(),
            r#"{"a": -1.5e3, "b": null}"#
        );
        assert!(tojson(r#"{"a":"#).is_err());
    }

    #[test]
    fn a_call_in_the_format_is_read() {
        let c = tools();
        let a = "Let me look.\n\n<tool_call>\n<function=set_inputs>\n<parameter=node>\n5\n</parameter>\n<parameter=inputs>\n{\"seed\": 7}\n</parameter>\n<parameter=note>\n7\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_graph>\n</function>\n</tool_call>";
        assert_eq!(c.fit(a), Fit::Complete);
        let (text, calls) = c.parse(a).unwrap();
        assert_eq!(text, "Let me look.");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0].arguments,
            vec![
                ("node".into(), serde_json::json!(5)),
                ("inputs".into(), serde_json::json!({"seed": 7})),
                ("note".into(), serde_json::json!("7")),
            ]
        );
        assert_eq!(calls[1].name, "get_graph");
        // every beginning of it may go on
        for (i, _) in a.char_indices() {
            assert_ne!(c.fit(&a[..i]), Fit::No, "{:?}", &a[..i]);
        }
    }

    #[test]
    fn calls_out_of_the_format_are_refused() {
        let c = tools();
        let call = |body: &str| format!("<tool_call>\n<function={body}");
        // a tool that is not there, a parameter it does not take, one given twice, a required one missing
        assert_eq!(c.fit(&call("run>\n")), Fit::No);
        assert_eq!(c.fit(&call("get_graph>\n<parameter=x>\n")), Fit::No);
        assert_eq!(
            c.fit(&call(
                "set_inputs>\n<parameter=node>\n1\n</parameter>\n<parameter=node>"
            )),
            Fit::No
        );
        assert_eq!(
            c.fit(&call("set_inputs>\n<parameter=node>\n1\n</parameter>\n</function>")),
            Fit::No
        );
        // text after the calls
        assert_eq!(
            c.fit(&format!("{}</function>\n</tool_call>\nDone.", call("get_graph>\n"))),
            Fit::No
        );
        // beginnings that cannot go on: a parameter where none is left, the closing before the required ones
        assert_eq!(c.fit(&call("get_graph>\n<parameter")), Fit::No);
        assert_eq!(c.fit(&call("get_graph>\n<")), Fit::Open);
        assert_eq!(
            c.fit(&call(
                "set_inputs>\n<parameter=node>\n1\n</parameter>\n<parameter=inputs>\n{}\n</parameter>\n<parameter=note>\nx\n</parameter>\n<par"
            )),
            Fit::No
        );
        assert_eq!(
            c.fit(&call("set_inputs>\n<parameter=node>\n1\n</parameter>\n</fun")),
            Fit::No
        );
        // open, not complete: a name, a value or the closing cut short
        assert_eq!(c.fit(&call("get_gr")), Fit::Open);
        assert_eq!(c.fit(&call("set_inputs>\n<parameter=node>\n12")), Fit::Open);
        assert_eq!(c.fit("I will <tool_c"), Fit::Open);
        assert_eq!(c.fit("Plain text, no call."), Fit::Complete);
    }

    /// Whatever the guard lets an answer begin with can go on: walks of answers it accepts, a character at a time,
    /// never reach a beginning with no next character it accepts.
    #[test]
    fn the_guard_has_no_dead_ends() {
        let c = tools();
        let alphabet: Vec<char> = "<tool_call>\n</function=parameter> get_graphset_inputsnodenote{}1x"
            .chars()
            .collect();
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..3000 {
            // (from a call's opening: free text seldom spells one out)
            let mut a = String::from("<tool_call>\n<function=");
            for _ in 0..160 {
                let ok: Vec<char> = alphabet
                    .iter()
                    .copied()
                    .filter(|ch| c.fit(&format!("{a}{ch}")) != Fit::No)
                    .collect();
                if c.fit(&a) == Fit::Open {
                    assert!(!ok.is_empty(), "a dead end: {a:?}");
                }
                if ok.is_empty() {
                    break;
                }
                // (towards the format: its characters mostly, so walks reach deep into calls)
                a.push(ok[next() as usize % ok.len()]);
            }
        }
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            thinking: String::new(),
            calls: vec![],
            images: vec![],
        }
    }

    /// The templates' outputs for conversations with tools, earlier turns, tool results and pictures (written
    /// with each release's own template).
    #[test]
    fn conversations_are_written_as_the_releases_templates_write_them() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../../../tests/fixtures/chat_templates.json")).unwrap();
        assert!(cases.len() >= 10);
        for (i, c) in cases.iter().enumerate() {
            let d = match c["dialect"].as_str().unwrap() {
                "qwen3.8" => Dialect::Qwen38,
                _ => Dialect::Qwen35,
            };
            let msgs: Vec<ChatMessage> = serde_json::from_value(c["messages"].clone()).unwrap();
            let tools: Vec<String> = serde_json::from_value(c["tools"].clone()).unwrap();
            let got = render(d, &msgs, &tools, c["effort"].as_str(), c["thinking"].as_bool().unwrap()).unwrap();
            assert_eq!(got, c["expected"].as_str().unwrap(), "case {i} ({})", c["name"]);
        }
    }

    #[test]
    fn a_conversation_needs_a_user_message() {
        assert!(render(Dialect::Qwen38, &[msg("system", "s")], &[], None, true).is_err());
        assert!(
            render(
                Dialect::Qwen38,
                &[msg("user", "u"), msg("system", "s")],
                &[],
                None,
                true
            )
            .is_err()
        );
    }
}
