//! The graph core's request and answer, and their line format: one line of decimal
//! numbers each way. In a request every list is its items, each after a 1, then a 0; in an answer every list is its
//! length, then its items.
//!
//! Shared by the engine (which plans and runs a graph) and its frontends (which check one while it is edited, with
//! the core's `check`, law check_agrees: the errors the planner would report): reading a graph into a request
//! (`node_args`, `check_request`) and an answer's errors into problems (`describe`) are the same code on both sides,
//! so a frontend shows exactly the problems the engine would reject a graph for.
//!
//! Protocol 6 adds the cache: the engine shares its cache keys (`share_cache`, with texts by content), a frontend
//! builds its request against them (`marks_request`), and the core's `marks` (the check, then `reuse`, law
//! reuse_agrees: the nodes the planner would take from the cache) answers which nodes the engine would reuse.

use std::collections::HashMap;

mod core;

pub use core::{check, checked, plan, reuse};

use crate::{CacheKeys, FORMAT, Graph, Input, InputKind, InputSpec, NodeTypeSpec, Problem, code};

/// A core answer that does not read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreError(pub String);

impl std::fmt::Display for CoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

type Result<T> = std::result::Result<T, CoreError>;

/// What an input takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spec {
    /// A wire from an output of this port type.
    Wire { port: u32, required: bool },
    /// A whole number in lo..=hi, spanning fewer than 2^32 values. The core works on unsigned numbers: it is sent
    /// as 0..=hi-lo, and a value v (an `Arg::Num`) as v - lo; `Arg::Num` holds the value as the core sees it.
    Num { lo: i64, hi: i64 },
    /// A text literal (sent as an interned id).
    Text,
    /// One of n choices.
    Enum { n: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeType {
    pub inputs: Vec<Spec>,
    /// Each output's port type.
    pub outputs: Vec<u32>,
    /// Output nodes always run and seed the graph.
    pub output: bool,
    /// A volatile node's outputs are never reused from the cache.
    pub volatile: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Arg {
    Wire { node: u32, slot: u32 },
    Num(u32),
    Text(u32),
    Enum(u32),
    None,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    /// The node type's position in the catalog.
    pub ty: u32,
    pub args: Vec<Arg>,
    /// MB of model weights each output stands for (0: not a model).
    pub weight_mb: Vec<u32>,
    /// This request takes the node as an output node, whatever its type (a run up to it): it and what it depends on
    /// are needed, and it runs. Its cache key is the same either way, so what such a run makes later runs reuse.
    pub output: bool,
}

/// A cache key: the core's tokens for a node's type and arguments (a wire's being its source's key), compared
/// exactly. What a node made is kept under it.
pub type Key = Vec<u32>;

/// A model's name: what the core calls the weights one output of a node stands for, compared exactly. It is not a
/// cache key, and is a type of its own so that neither is taken for the other: a model that later jobs can refer to
/// is named for its source's cache key and the output's slot; one whose source has no key (a volatile node's) is
/// local to its job, named for the node's position in the request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelName(Vec<u32>);

impl ModelName {
    /// The model that is output `slot` of the node whose cache key is `key`: [0] ++ key ++ [slot].
    pub fn of(key: &Key, slot: u32) -> ModelName {
        let mut t = Vec::with_capacity(key.len() + 2);
        t.push(0);
        t.extend(key);
        t.push(slot);
        ModelName(t)
    }

    /// A job-local model, output `slot` of the node at position `node` in the request: [1, node, slot].
    pub fn local(node: u32, slot: u32) -> ModelName {
        ModelName(vec![1, node, slot])
    }

    /// A name from its tokens (as an answer's line carries it).
    pub fn from_tokens(tokens: Vec<u32>) -> ModelName {
        ModelName(tokens)
    }

    pub fn tokens(&self) -> &[u32] {
        &self.0
    }

    /// Whether no later job can refer to it (such a model is always streamed, never resident).
    pub fn is_local(&self) -> bool {
        self.0.first() == Some(&1)
    }

    /// Where its value is in the cache: its source's cache key (as tokens) and the output's slot. None for a
    /// job-local name, or tokens that are no name.
    pub fn source(&self) -> Option<(&[u32], usize)> {
        match self.0.as_slice() {
            [0, key @ .., slot] => Some((key, *slot as usize)),
            _ => None,
        }
    }

    /// Whether it is an output of the node whose cache key is `key`.
    pub fn is_of(&self, key: &Key) -> bool {
        self.source().is_some_and(|(k, _)| k == key.as_slice())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub types: Vec<NodeType>,
    pub nodes: Vec<Node>,
    pub cache: Vec<Key>,
    pub resident: Vec<ModelName>,
    /// The residents held in part (the rest of each streamed), and the MB of each held: a resident not named here is
    /// held whole.
    pub parts: Vec<(ModelName, u32)>,
    pub budget_mb: u32,
    /// The least MB worth holding a model in part (0: never in part).
    pub part_floor_mb: u32,
    /// MB of GPU memory each node (by position in `nodes`) takes beside the models' weights when it runs, as last
    /// measured: a running step's residents get the budget less its node's need. A node not listed needs none
    /// (the budget then keeps room for it, as it did before needs were measured).
    pub need_mb: Vec<u32>,
    /// MB a step that streams a model keeps free beside its residents for the layers in flight (0: none).
    pub stream_mb: u32,
    /// The passes each node (by position in `nodes`) makes through its models when it runs (a sampler's steps; not
    /// listed or 0: one): streaming a model costs its size each pass, evicting one a reload of it.
    pub passes: Vec<u32>,
    /// MB of host memory free for the copies of the models the job evicts (`u32::MAX`: no limit). A step evicts
    /// models an earlier step of the job used, to load or hold another, only when their copies fit what is left: one
    /// with no copy would come back from its file every job.
    pub host_mb: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrKind {
    NoOutput,
    NoType,
    Dup,
    Arity,
    Dangling,
    Slot,
    Port,
    Missing,
    Kind,
    Range,
    Cycle,
}

/// A problem in the graph: its kind, the node's position in the request (if any), and the input (if any).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphError {
    pub kind: ErrKind,
    pub node: Option<usize>,
    pub input: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemActions {
    pub evict: Vec<ModelName>,
    pub load: Vec<ModelName>,
    pub keep: Vec<ModelName>,
    pub stream: Vec<ModelName>,
    /// Models held in part, each with the MB held; the rest of each streams.
    pub part: Vec<(ModelName, u32)>,
    /// Models evicted after the step's own actions so that what it streams has room (`Request::stream_mb`).
    pub window: Vec<ModelName>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    Run {
        node: usize,
        key: Option<Key>,
        mem: MemActions,
    },
    Reuse {
        node: usize,
        key: Option<Key>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub steps: Vec<Step>,
    pub drop_cache: Vec<Key>,
    pub drop_models: Vec<ModelName>,
    pub resident: Vec<ModelName>,
    /// The residents after the job held in part, and the MB of each held (as `Request::parts`).
    pub parts: Vec<(ModelName, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Errors(Vec<GraphError>),
    Plan(Plan),
}

// ---- encoding a request ----

/// A number spec's values as the core sees them: 0..=span.
pub fn span(lo: i64, hi: i64) -> u32 {
    assert!(
        hi >= lo && hi - lo < u32::MAX as i64,
        "a number input spans fewer than 2^32 values ({lo}..={hi})"
    );
    (hi - lo) as u32
}

/// A number as the core sees it under spec lo..=hi: v - lo, or span + 1 (out of range, which the core reports) when
/// v is outside.
pub fn shift(v: i64, lo: i64, hi: i64) -> u32 {
    if (lo..=hi).contains(&v) {
        (v - lo) as u32
    } else {
        span(lo, hi) + 1
    }
}

fn list<T>(out: &mut Vec<u32>, xs: &[T], mut f: impl FnMut(&mut Vec<u32>, &T)) {
    for x in xs {
        out.push(1);
        f(out, x);
    }
    out.push(0);
}

impl Request {
    pub fn encode(&self) -> Vec<u32> {
        let mut o = vec![self.budget_mb];
        list(&mut o, &self.types, |o, t| {
            list(o, &t.inputs, |o, s| match s {
                Spec::Wire { port, required } => o.extend([0, *port, *required as u32]),
                Spec::Num { lo, hi } => o.extend([1, 0, span(*lo, *hi)]),
                Spec::Text => o.push(2),
                Spec::Enum { n } => o.extend([3, *n]),
            });
            list(o, &t.outputs, |o, p| o.push(*p));
            o.extend([t.output as u32, t.volatile as u32]);
        });
        list(&mut o, &self.nodes, |o, n| {
            o.extend([n.id, n.ty]);
            list(o, &n.args, |o, a| match a {
                Arg::Wire { node, slot } => o.extend([0, *node, *slot]),
                Arg::Num(v) => o.extend([1, *v]),
                Arg::Text(v) => o.extend([2, *v]),
                Arg::Enum(v) => o.extend([3, *v]),
                Arg::None => o.push(4),
            });
            list(o, &n.weight_mb, |o, w| o.push(*w));
            o.push(n.output as u32);
        });
        list(&mut o, &self.cache, |o, k| list(o, k, |o, x| o.push(*x)));
        list(&mut o, &self.resident, |o, k| list(o, k.tokens(), |o, x| o.push(*x)));
        list(&mut o, &self.parts, |o, (k, mb)| {
            list(o, k.tokens(), |o, x| o.push(*x));
            o.push(*mb);
        });
        o.push(self.part_floor_mb);
        list(&mut o, &self.need_mb, |o, n| o.push(*n));
        o.push(self.stream_mb);
        list(&mut o, &self.passes, |o, n| o.push(*n));
        o.push(self.host_mb);
        o
    }

    /// The request as the core reads it: one line of decimal numbers.
    pub fn line(&self) -> String {
        let t = self.encode();
        let mut s = String::with_capacity(t.len() * 4);
        for (i, x) in t.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&x.to_string());
        }
        s
    }
}

// ---- decoding an answer ----

struct Rd<'a> {
    t: &'a [u32],
    i: usize,
}

impl Rd<'_> {
    fn n(&mut self) -> Result<u32> {
        let v = *self
            .t
            .get(self.i)
            .ok_or_else(|| CoreError("answer ends early".into()))?;
        self.i += 1;
        Ok(v)
    }
    fn key(&mut self) -> Result<Key> {
        let n = self.n()? as usize;
        (0..n).map(|_| self.n()).collect()
    }
    fn keys(&mut self) -> Result<Vec<Key>> {
        let n = self.n()? as usize;
        (0..n).map(|_| self.key()).collect()
    }
    fn names(&mut self) -> Result<Vec<ModelName>> {
        Ok(self.keys()?.into_iter().map(ModelName::from_tokens).collect())
    }
    /// A list of names, each with its MB.
    fn parts(&mut self) -> Result<Vec<(ModelName, u32)>> {
        let n = self.n()? as usize;
        (0..n)
            .map(|_| Ok((ModelName::from_tokens(self.key()?), self.n()?)))
            .collect()
    }
    fn mkey(&mut self) -> Result<Option<Key>> {
        Ok(if self.n()? == 1 { Some(self.key()?) } else { None })
    }
}

fn numbers(line: &str) -> Result<Vec<u32>> {
    line.split_whitespace()
        .map(|x| {
            x.parse::<u32>()
                .map_err(|_| CoreError(format!("bad number {x:?} in the answer")))
        })
        .collect()
}

impl Answer {
    pub fn decode(line: &str) -> Result<Answer> {
        let t = numbers(line)?;
        let mut r = Rd { t: &t, i: 0 };
        let a = Answer::read(&mut r)?;
        if r.i != t.len() {
            return Err(CoreError("the answer has tokens left over".into()));
        }
        Ok(a)
    }

    fn read(r: &mut Rd) -> Result<Answer> {
        Ok(match r.n()? {
            0 => {
                let n = r.n()? as usize;
                let mut es = Vec::with_capacity(n);
                for _ in 0..n {
                    let tag = r.n()?;
                    use ErrKind::*;
                    let kind = [
                        NoOutput, NoType, Dup, Arity, Dangling, Slot, Port, Missing, Kind, Range, Cycle,
                    ]
                    .get(tag as usize)
                    .copied()
                    .ok_or_else(|| CoreError(format!("unknown error tag {tag}")))?;
                    let (node, input) = match tag {
                        0 => (None, None),
                        1 | 2 | 3 | 10 => (Some(r.n()? as usize), None),
                        _ => (Some(r.n()? as usize), Some(r.n()? as usize)),
                    };
                    es.push(GraphError { kind, node, input });
                }
                Answer::Errors(es)
            }
            1 => {
                let n = r.n()? as usize;
                let mut steps = Vec::with_capacity(n);
                for _ in 0..n {
                    let tag = r.n()?;
                    let node = r.n()? as usize;
                    let key = r.mkey()?;
                    steps.push(if tag == 0 {
                        let mem = MemActions {
                            evict: r.names()?,
                            load: r.names()?,
                            keep: r.names()?,
                            stream: r.names()?,
                            part: r.parts()?,
                            window: vec![],
                        };
                        Step::Run { node, key, mem }
                    } else {
                        Step::Reuse { node, key }
                    });
                }
                Answer::Plan(Plan {
                    steps,
                    drop_cache: r.keys()?,
                    drop_models: r.names()?,
                    resident: r.names()?,
                    parts: r.parts()?,
                })
            }
            2 => return Err(CoreError("the core could not read the request".into())),
            x => return Err(CoreError(format!("unknown answer tag {x}"))),
        })
    }
}

/// The core's marks for a frontend (graph-check's answer): the check's answer, then the nodes (by position in the
/// request) the planner would reuse from the request's cache, in step order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marks {
    pub answer: Answer,
    pub reused: Vec<usize>,
}

impl Marks {
    /// Reads a marks answer; a check's answer alone (an older graph-check) reads as reusing nothing.
    pub fn decode(line: &str) -> Result<Marks> {
        let t = numbers(line)?;
        let mut r = Rd { t: &t, i: 0 };
        let answer = Answer::read(&mut r)?;
        let mut reused = Vec::new();
        if r.i < t.len() {
            let n = r.n()? as usize;
            for _ in 0..n {
                reused.push(r.n()? as usize);
            }
        }
        if r.i != t.len() {
            return Err(CoreError("the answer has tokens left over".into()));
        }
        Ok(Marks { answer, reused })
    }

    /// The ids of the reused nodes of `g` (the graph the request was read from).
    pub fn reused_ids(&self, g: &Graph) -> Vec<u32> {
        self.reused
            .iter()
            .filter_map(|i| g.nodes.get(*i))
            .map(|n| n.id)
            .collect()
    }
}

// ---- reading a graph (both sides) ----

/// What an input takes, as the core sees it.
pub fn spec(k: &InputKind) -> Spec {
    match k {
        InputKind::Wire { port, required } => Spec::Wire {
            port: *port,
            required: *required,
        },
        InputKind::Num { lo, hi } => Spec::Num { lo: *lo, hi: *hi },
        InputKind::Text => Spec::Text,
        InputKind::Enum { n } => Spec::Enum { n: *n },
        // (a kind from a newer engine, which no engine sends to itself: a required wire no output can fill, so a
        // graph with it is refused rather than checked as something it is not)
        InputKind::Unknown => Spec::Wire {
            port: u32::MAX,
            required: true,
        },
    }
}

/// A node type as the core sees it (whether it is volatile only matters to cache keys, not to checking).
pub fn node_type(t: &NodeTypeSpec, volatile: bool) -> NodeType {
    NodeType {
        inputs: t.inputs.iter().map(|i| spec(&i.kind)).collect(),
        outputs: t.outputs.iter().map(|o| o.port).collect(),
        output: t.output,
        volatile,
    }
}

/// A node's arguments for the core from its inputs as the graph gives them (graph format version 1, reading draft 0
/// too), and the input names its type does not have (sorted). A number is shifted into the core's unsigned range; a
/// choice may be its name or (draft 0) its index; a value input left out takes the catalog's default, a wire never
/// does; anything the core should refuse becomes an argument it refuses (a choice past the last, a number out of
/// range, a number where a text goes). `text` interns a text, told the input it is for.
pub fn node_args(
    t: &NodeTypeSpec,
    inputs: &HashMap<String, Input>,
    text: &mut dyn FnMut(&InputSpec, &str) -> u32,
) -> (Vec<Arg>, Vec<String>) {
    let mut unknown: Vec<String> = inputs
        .keys()
        .filter(|k| !t.inputs.iter().any(|i| &i.name == *k))
        .cloned()
        .collect();
    unknown.sort();
    let mut args = Vec::with_capacity(t.inputs.len());
    for inp in &t.inputs {
        let ui = &inp.ui;
        let given = match (inputs.get(&inp.name), &inp.kind) {
            (Some(v), _) => Some(v.clone()),
            (None, InputKind::Wire { .. }) => None,
            (None, _) => ui.default.clone(),
        };
        args.push(match (&given, &inp.kind) {
            (None, _) => Arg::None,
            (Some(Input::Wire([node, slot])), _) => Arg::Wire {
                node: *node,
                slot: *slot,
            },
            (Some(Input::Num(v)), InputKind::Enum { n }) => {
                Arg::Enum(if (0..*n as i64).contains(v) { *v as u32 } else { *n })
            }
            (Some(Input::Text(c)), InputKind::Enum { n }) => {
                Arg::Enum(ui.choices.iter().position(|x| x == c).map_or(*n, |i| i as u32))
            }
            (Some(Input::Num(v)), InputKind::Num { lo, hi }) => Arg::Num(shift(*v, *lo, *hi)),
            (Some(Input::Num(_)), _) => Arg::Num(0),
            (Some(Input::Text(s)), _) => Arg::Text(text(inp, s)),
        });
    }
    (args, unknown)
}

/// The problem a graph from a newer format has (nothing else is read from it).
pub fn version_problem(g: &Graph) -> Option<Problem> {
    g.version.filter(|v| *v > FORMAT).map(|v| Problem {
        node: None,
        input: None,
        message: format!("the workflow is in format {v}, made by a newer Pixelago (this engine reads up to {FORMAT})"),
        code: Some(code::NEWER_FORMAT.into()),
    })
}

/// The graph's nodes for the core, against the catalog `cat` (a node's type is its position there; a type it does
/// not have is `cat.len()`, which the core reports), and the problems found reading them: input names a type does
/// not have. `text` interns a text, told the node's type and the input it is for (the engine gives a file's name its
/// stamp there). Model sizes are left at 0 (the engine fills them).
pub fn read_nodes(
    cat: &[NodeTypeSpec],
    g: &Graph,
    text: &mut dyn FnMut(&NodeTypeSpec, &InputSpec, &str) -> u32,
) -> (Vec<Node>, Vec<Problem>) {
    let mut nodes = Vec::with_capacity(g.nodes.len());
    let mut problems = Vec::new();
    for n in &g.nodes {
        let Some(ty) = cat.iter().position(|t| t.name == n.kind) else {
            nodes.push(Node {
                id: n.id,
                ty: cat.len() as u32,
                args: vec![],
                weight_mb: vec![],
                output: false,
            });
            continue;
        };
        let t = &cat[ty];
        let (args, unknown) = node_args(t, &n.inputs, &mut |inp: &InputSpec, s: &str| text(t, inp, s));
        for k in unknown {
            let message = no_such_input(&t.name, &k, matches!(n.inputs.get(&k), Some(Input::Wire(_))));
            problems.push(Problem {
                node: Some(n.id),
                input: Some(k),
                message,
                code: Some(code::UNKNOWN_INPUT.into()),
            });
        }
        // a file a node reads is named inside its folder, and must stay there
        for inp in t.inputs.iter().filter(|i| i.ui.folder.is_some()) {
            if let Some(Input::Text(s)) = n.inputs.get(&inp.name)
                && !crate::plain_name(s)
            {
                // (none chosen yet, as a template leaves an image to pick, is said as such)
                let (message, c) = if s.is_empty() {
                    ("choose a file".to_string(), code::NO_FILE)
                } else {
                    (
                        format!("not a file name inside its folder ({})", crate::NAME_RULE),
                        code::BAD_NAME,
                    )
                };
                problems.push(Problem {
                    node: Some(n.id),
                    input: Some(inp.name.clone()),
                    message,
                    code: Some(c.into()),
                });
            }
        }
        // what a node saves too: found out when it is written, the work is done and lost
        if let Some(Input::Text(s)) = n.inputs.get(crate::FILENAME_PREFIX)
            && t.inputs.iter().any(|i| i.name == crate::FILENAME_PREFIX)
            && !crate::plain_prefix(s)
        {
            problems.push(Problem {
                node: Some(n.id),
                input: Some(crate::FILENAME_PREFIX.into()),
                message: format!("not a file name inside the output folder ({})", crate::NAME_RULE),
                code: Some(code::BAD_NAME.into()),
            });
        }
        // an optional wire another one needs
        let wired = |name: &str| matches!(n.inputs.get(name), Some(Input::Wire(_)));
        for inp in t.inputs.iter().filter(|i| !wired(&i.name)) {
            if let Some(by) = inp.ui.needed_with.iter().find(|by| wired(by)) {
                problems.push(Problem {
                    node: Some(n.id),
                    input: Some(inp.name.clone()),
                    message: format!("needs a wire while {by} has one"),
                    code: Some(code::MISSING_INPUT.into()),
                });
            }
        }
        nodes.push(Node {
            id: n.id,
            ty: ty as u32,
            args,
            weight_mb: vec![0; t.outputs.len()],
            output: false,
        });
    }
    (nodes, problems)
}

/// A request to check a graph (no cache, models or budget: checking does not look at them), and the problems found
/// reading it. A graph from a newer format gives no request, only its problem.
pub fn check_request(cat: &[NodeTypeSpec], g: &Graph) -> (Option<Request>, Vec<Problem>) {
    marks_request(cat, g, &CacheKeys::default())
}

/// A request to check a graph and find the nodes the engine would reuse from its cache (`cache`, as the engine shared
/// it), and the problems found reading it. Texts are matched by content: a text the cache holds gets its index there
/// (a file's name, an input image's or a model's, matches the engine's entry for it, whose modification stamp follows a NUL), any other a
/// new one past them. Models and the budget are left out: they do not change what is reused.
pub fn marks_request(cat: &[NodeTypeSpec], g: &Graph, cache: &CacheKeys) -> (Option<Request>, Vec<Problem>) {
    if let Some(p) = version_problem(g) {
        return (None, vec![p]);
    }
    let mut known: HashMap<&str, u32> = HashMap::new();
    for (i, t) in cache.texts.iter().enumerate() {
        known.entry(t.as_str()).or_insert(i as u32);
        if let Some((name, _stamp)) = t.split_once('\0') {
            known.entry(name).or_insert(i as u32);
        }
    }
    let mut fresh: HashMap<String, u32> = HashMap::new();
    let base = cache.texts.len() as u32;
    let (nodes, problems) = read_nodes(cat, g, &mut |_, _, s: &str| {
        if let Some(i) = known.get(s) {
            return *i;
        }
        let n = base + fresh.len() as u32;
        *fresh.entry(s.to_string()).or_insert(n)
    });
    let req = Request {
        types: cat.iter().map(|t| node_type(t, t.volatile)).collect(),
        nodes,
        cache: cache.keys.clone(),
        resident: vec![],
        parts: vec![],
        budget_mb: 0,
        part_floor_mb: 0,
        need_mb: vec![],
        stream_mb: 0,
        passes: vec![],
        host_mb: u32::MAX,
    };
    (Some(req), problems)
}

/// Rewrites the text tokens of a cache key (core.rs: [type, argument count] ++ each argument: [1, v] number,
/// [2, id] text, [3, i] enum, [4] none, [5, slot] ++ the source's key), from position `i`; the position after it.
fn map_key(k: &[u32], mut i: usize, out: &mut Vec<u32>, text: &mut dyn FnMut(u32) -> u32) -> Option<usize> {
    let (ty, n) = (*k.get(i)?, *k.get(i + 1)?);
    out.extend([ty, n]);
    i += 2;
    for _ in 0..n {
        let tag = *k.get(i)?;
        out.push(tag);
        i += 1;
        match tag {
            1 | 3 => {
                out.push(*k.get(i)?);
                i += 1;
            }
            2 => {
                out.push(text(*k.get(i)?));
                i += 1;
            }
            4 => {}
            5 => {
                out.push(*k.get(i)?);
                i = map_key(k, i + 1, out, text)?;
            }
            _ => return None,
        }
    }
    Some(i)
}

/// The engine's cache keys in a form a frontend can match: each text id (the engine's own) becomes an index into the
/// texts sent alongside (`text` gives an id's text). A key that does not read as one is left out.
pub fn share_cache<'a>(keys: impl IntoIterator<Item = &'a Key>, text: &dyn Fn(u32) -> String) -> CacheKeys {
    let mut index: HashMap<u32, u32> = HashMap::new();
    let mut c = CacheKeys::default();
    for k in keys {
        let mut out = Vec::with_capacity(k.len());
        let mut add = |id: u32| {
            *index.entry(id).or_insert_with(|| {
                c.texts.push(text(id));
                c.texts.len() as u32 - 1
            })
        };
        if map_key(k, 0, &mut out, &mut add) == Some(k.len()) {
            c.keys.push(out);
        }
    }
    c
}

// ---- generic loaders (protocol 9) ----

/// Whether `kind` is a generic node: one that resolved types stand for (a loader, Encode text, Sample...).
pub fn is_generic(cat: &[NodeTypeSpec], kind: &str) -> bool {
    cat.iter().any(|t| t.resolves.as_deref() == Some(kind))
}

/// Whether a generic node is a loader: a file input (from a models folder) and no wires. (A LoRA has a file too, but
/// takes its family from the model wired into it.)
fn is_loader(t: &NodeTypeSpec) -> bool {
    t.inputs.iter().any(|i| i.ui.folder.is_some()) && !t.inputs.iter().any(|i| matches!(i.kind, InputKind::Wire { .. }))
}

/// A file's family, as `families` asks for it: `(folder, file)` to Some(Ok(family)), Some(Err(why the file has
/// none)), or None (not known yet). A file of several families answers them joined by `|`, its usual one first.
pub type FamilyOf<'a> = dyn Fn(&str, &str) -> Option<std::result::Result<String, String>> + 'a;

/// Each node's model family, and the problems found telling them. A node's family is:
///
/// - a generic loader's: its file's, as `family_of(folder, file)` tells it (Some(Ok) the family, Some(Err) why the
///   file has none, said on the file; None not known yet, as in a frontend before the engine has listed the folder);
/// - a type of one family's (its LoRA, control and edit nodes, or a resolved type): its type's;
/// - any other generic node's: that of the source of its first wired input that has one (Encode text its text
///   encoder's, Sample its model's, Decode its VAE's); failing that, that of a node its output feeds (Empty latent
///   takes its sampler's).
///
/// The families settle in passes along the wires, however the graph is ordered. Nodes of no family (Load image,
/// Save image, a generic node wired to nothing that has one) are not in the map.
pub fn families(cat: &[NodeTypeSpec], g: &Graph, family_of: &FamilyOf) -> (HashMap<u32, String>, Vec<Problem>) {
    let s = settle(cat, g, family_of, &chosen(cat, g, family_of));
    (s.fam, s.problems)
}

/// A file of several families (`family_of` answers them joined by `|`, its usual one first: the Qwen3.5 9B file is
/// MOSS-Image's text encoder and a language model) is, for each loader of it, the first of them under which nothing
/// the loader gives a family to is left without a type or meets another family; the first when none is.
fn chosen(cat: &[NodeTypeSpec], g: &Graph, family_of: &FamilyOf) -> HashMap<u32, String> {
    let mut fix: HashMap<u32, String> = HashMap::new();
    for n in &g.nodes {
        let Some(t) = cat.iter().find(|t| t.name == n.kind) else {
            continue;
        };
        if !is_generic(cat, &n.kind) || !is_loader(t) {
            continue;
        }
        let Some(inp) = t.inputs.iter().find(|i| i.ui.folder.is_some()) else {
            continue;
        };
        let (Some(folder), Some(Input::Text(file))) = (inp.ui.folder.as_deref(), n.inputs.get(&inp.name)) else {
            continue;
        };
        if file.is_empty() || !crate::plain_name(file) {
            continue;
        }
        let Some(Ok(f)) = family_of(folder, file) else {
            continue;
        };
        if !f.contains('|') {
            continue;
        }
        for alt in f.split('|') {
            let mut tried = fix.clone();
            tried.insert(n.id, alt.to_string());
            let t = settle(cat, g, family_of, &tried);
            let (r2, ps) = apply(cat, g, &t.fam);
            let mine = |id: u32| root(&t.origin, id) == n.id;
            if ps.iter().all(|p| p.node.is_none_or(|id| !mine(id))) && wires_fit(cat, &r2, &mine) {
                fix.insert(n.id, alt.to_string());
                break;
            }
        }
    }
    fix
}

/// What `families` finds, with where each node took its family from.
struct Settled {
    fam: HashMap<u32, String>,
    /// The node each node took its family from (itself for a loader or a type of one family).
    origin: HashMap<u32, u32>,
    problems: Vec<Problem>,
}

/// `families`, keeping where each family came from; `fix` gives loaders a family of their own instead of their file's
/// (to ask which families of one would fit, or the one `chosen` for a file of several). A file of several families
/// is otherwise its first.
fn settle(cat: &[NodeTypeSpec], g: &Graph, family_of: &FamilyOf, fix: &HashMap<u32, String>) -> Settled {
    let spec = |kind: &str| cat.iter().find(|t| t.name == kind);
    let mut fam: HashMap<u32, String> = HashMap::new();
    let mut origin: HashMap<u32, u32> = HashMap::new();
    let mut problems = Vec::new();
    for n in &g.nodes {
        let Some(t) = spec(&n.kind) else { continue };
        if let Some(generic) = &t.resolves {
            problems.push(Problem {
                node: Some(n.id),
                input: None,
                message: format!("a type the engine resolves itself: use {generic}"),
                code: Some(code::RESOLVED_TYPE.into()),
            });
        }
        if let Some(f) = &t.family {
            fam.insert(n.id, f.clone());
            origin.insert(n.id, n.id);
            continue;
        }
        if !is_generic(cat, &n.kind) {
            continue;
        }
        // a loader (a file input and no wires): its file's family
        if !is_loader(t) {
            continue;
        }
        if let Some(f) = fix.get(&n.id) {
            fam.insert(n.id, f.clone());
            origin.insert(n.id, n.id);
            continue;
        }
        let Some(inp) = t.inputs.iter().find(|i| i.ui.folder.is_some()) else {
            continue;
        };
        let (Some(folder), Some(Input::Text(file))) = (inp.ui.folder.as_deref(), n.inputs.get(&inp.name)) else {
            continue;
        };
        if file.is_empty() || !crate::plain_name(file) {
            continue;
        }
        match family_of(folder, file) {
            Some(Ok(f)) => {
                fam.insert(n.id, f.split('|').next().unwrap_or_default().to_string());
                origin.insert(n.id, n.id);
            }
            Some(Err(why)) => problems.push(Problem {
                node: Some(n.id),
                input: Some(inp.name.clone()),
                message: why,
                code: Some(code::MODEL_FILE.into()),
            }),
            None => {}
        }
    }
    // along the wires, by ports: a generic node takes the family whose type takes, at its first wired input, the port
    // its source gives (a latent from a MOSS-Image sampler is FLUX.2's: a Decode it feeds is FLUX.2's); failing that,
    // the family whose type gives, at an output, the port a node it feeds takes there. Only one family may fit: a port
    // several families' types take or give (an image) tells nothing.
    let generic: Vec<&crate::GraphNode> = g
        .nodes
        .iter()
        .filter(|n| is_generic(cat, &n.kind) && spec(&n.kind).is_some_and(|t| !is_loader(t)))
        .collect();
    // a node's type as it stands: its family's for a generic node that has one
    let type_of = |n: &crate::GraphNode, fam: &HashMap<u32, String>| -> Option<&NodeTypeSpec> {
        match fam.get(&n.id) {
            Some(f) if is_generic(cat, &n.kind) => cat
                .iter()
                .find(|r| r.resolves.as_deref() == Some(n.kind.as_str()) && r.family.as_deref() == Some(f.as_str())),
            _ => spec(&n.kind),
        }
    };
    let port_in = |t: &NodeTypeSpec, name: &str| {
        t.inputs.iter().find(|i| i.name == name).and_then(|i| match i.kind {
            InputKind::Wire { port, .. } => Some(port),
            _ => None,
        })
    };
    for _ in 0..=g.nodes.len() {
        let mut changed = false;
        for n in &generic {
            if fam.contains_key(&n.id) {
                continue;
            }
            let t = spec(&n.kind).unwrap();
            let resolved: Vec<&NodeTypeSpec> = cat
                .iter()
                .filter(|r| r.resolves.as_deref() == Some(n.kind.as_str()))
                .collect();
            // the port a wire from `src` (slot) carries, when its source's type is known
            let src_port = |src: u32, slot: u32| -> Option<u32> {
                let m = g.nodes.iter().find(|m| m.id == src)?;
                if is_generic(cat, &m.kind) && !fam.contains_key(&m.id) {
                    return None;
                }
                type_of(m, &fam)?.outputs.get(slot as usize).map(|o| o.port)
            };
            // the one family among `fits`, if exactly one
            let one = |fits: Vec<&&NodeTypeSpec>| -> Option<String> {
                let mut f: Vec<&String> = fits.iter().filter_map(|r| r.family.as_ref()).collect();
                f.dedup();
                if f.len() == 1 { Some(f[0].clone()) } else { None }
            };
            let from_source = t.inputs.iter().find_map(|i| {
                let Some(Input::Wire([src, slot])) = n.inputs.get(&i.name) else {
                    return None;
                };
                let p = src_port(*src, *slot)?;
                one(resolved.iter().filter(|r| port_in(r, &i.name) == Some(p)).collect()).map(|f| (f, *src))
            });
            let from_consumer = || {
                g.nodes.iter().find_map(|m| {
                    if is_generic(cat, &m.kind) && !fam.contains_key(&m.id) {
                        return None;
                    }
                    let mt = type_of(m, &fam)?;
                    m.inputs.iter().find_map(|(name, v)| match v {
                        Input::Wire([src, slot]) if *src == n.id => {
                            let p = port_in(mt, name)?;
                            let fits: Vec<&&NodeTypeSpec> = resolved
                                .iter()
                                .filter(|r| r.outputs.get(*slot as usize).map(|o| o.port) == Some(p))
                                .collect();
                            // several fit (an empty latent both FLUX.2 samplers take): the family of the node it feeds
                            let own = fam
                                .get(&m.id)
                                .filter(|f| fits.iter().any(|r| r.family.as_ref() == Some(*f)))
                                .cloned();
                            own.or_else(|| one(fits)).map(|f| (f, m.id))
                        }
                        _ => None,
                    })
                })
            };
            if let Some((f, from)) = from_source.or_else(from_consumer) {
                fam.insert(n.id, f);
                origin.insert(n.id, from);
                changed = true;
            }
        }
        if changed {
            continue;
        }
        // what is still left and feeds a node of no family by a port several families give (an empty latent only the
        // magic prompt takes): the family of what else that node takes
        let last = generic.iter().filter(|n| !fam.contains_key(&n.id)).find_map(|n| {
            g.nodes.iter().filter(|m| !is_generic(cat, &m.kind)).find_map(|m| {
                let mt = spec(&m.kind)?;
                let (name, slot) = m.inputs.iter().find_map(|(name, v)| match v {
                    Input::Wire([src, slot]) if *src == n.id => Some((name, *slot)),
                    _ => None,
                })?;
                let p = port_in(mt, name)?;
                let fits = |f: &String| {
                    cat.iter().any(|r| {
                        r.resolves.as_deref() == Some(n.kind.as_str())
                            && r.family.as_ref() == Some(f)
                            && r.outputs.get(slot as usize).map(|o| o.port) == Some(p)
                    })
                };
                mt.inputs.iter().find_map(|i| match m.inputs.get(&i.name) {
                    Some(Input::Wire([src, _])) => fam.get(src).filter(|f| fits(f)).map(|f| (n.id, f.clone(), *src)),
                    _ => None,
                })
            })
        });
        let Some((id, f, from)) = last else { break };
        fam.insert(id, f);
        origin.insert(id, from);
    }
    Settled { fam, origin, problems }
}

/// The node a node's family comes from in the end: a loader, a type of one family, or (no family) itself.
fn root(origin: &HashMap<u32, u32>, mut id: u32) -> u32 {
    for _ in 0..=origin.len() {
        match origin.get(&id) {
            Some(&o) if o != id => id = o,
            _ => break,
        }
    }
    id
}

/// `a` or `an`, for a word.
fn article(w: &str) -> &'static str {
    if w.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    }
}

/// What a port carries, in words: the name of an output that gives it, with its family where the type has one ("a
/// MOSS-Image conditioning", "an image").
fn port_words(cat: &[NodeTypeSpec], port: u32) -> String {
    fn gives(t: &NodeTypeSpec, port: u32) -> Option<&crate::OutputSpec> {
        t.outputs.iter().find(|o| o.port == port)
    }
    let Some(t) = cat
        .iter()
        .filter(|t| t.family.is_some())
        .find(|t| gives(t, port).is_some())
        .or_else(|| cat.iter().find(|t| gives(t, port).is_some()))
    else {
        return "something else".into();
    };
    let name = gives(t, port).unwrap().name.replace('_', " ");
    let w = match &t.family {
        Some(f) => format!("{f} {name}"),
        None => name,
    };
    format!("{} {w}", article(&w))
}

/// The wrong-type message for a wire bringing `got` into an input that takes `wants`.
fn wrong_wire(cat: &[NodeTypeSpec], got: u32, wants: u32) -> String {
    format!(
        "a wire of the wrong type: it brings {}, where this takes {}",
        port_words(cat, got),
        port_words(cat, wants)
    )
}

/// A wire between two families' nodes that does not fit, in the resolved graph: (node, input, its port, source,
/// source's slot, the port it gives).
type Misfit = (u32, String, u32, u32, u32, u32);

/// Every wire in `r` (resolved) into or out of a node `mine` says, between two nodes of a type (not a generic node
/// left unresolved), gives the port its input takes (a family's or not: Generate text takes a language model).
fn wires_fit(cat: &[NodeTypeSpec], r: &Graph, mine: &dyn Fn(u32) -> bool) -> bool {
    let spec = |kind: &str| cat.iter().find(|t| t.name == kind).filter(|_| !is_generic(cat, kind));
    r.nodes.iter().all(|n| {
        let Some(t) = spec(&n.kind) else { return true };
        t.inputs.iter().all(|i| {
            let (InputKind::Wire { port, .. }, Some(Input::Wire([src, slot]))) = (&i.kind, n.inputs.get(&i.name))
            else {
                return true;
            };
            if !mine(n.id) && !mine(*src) {
                return true;
            }
            r.nodes
                .iter()
                .find(|m| m.id == *src)
                .and_then(|m| spec(&m.kind))
                .and_then(|mt| mt.outputs.get(*slot as usize))
                .is_none_or(|o| o.port == *port)
        })
    })
}

/// The wires in `r` (resolved) whose node and source are both of a family and whose ports differ: two families met.
fn misfits(cat: &[NodeTypeSpec], r: &Graph) -> Vec<Misfit> {
    let spec = |kind: &str| cat.iter().find(|t| t.name == kind);
    let mut v = Vec::new();
    for n in &r.nodes {
        let Some(t) = spec(&n.kind).filter(|t| t.family.is_some()) else {
            continue;
        };
        for i in &t.inputs {
            let (InputKind::Wire { port, .. }, Some(Input::Wire([src, slot]))) = (&i.kind, n.inputs.get(&i.name))
            else {
                continue;
            };
            let Some(gives) = r
                .nodes
                .iter()
                .find(|m| m.id == *src)
                .and_then(|m| spec(&m.kind))
                .filter(|mt| mt.family.is_some())
                .and_then(|mt| mt.outputs.get(*slot as usize))
                .map(|o| o.port)
            else {
                continue;
            };
            if gives != *port {
                v.push((n.id, i.name.clone(), *port, *src, *slot, gives));
            }
        }
    }
    v
}

/// The problems two families meeting make, one for each cause (`misfits`): on the loader whose file is of the family
/// the rest does not take (rather than the diffusion model's, which the rest follows), saying what it is, what the
/// other side is and takes, and what would fit; where no loader is the cause (the two sides go back to loaders of the
/// same kind, two diffusion models, or to no loader, or one to a node of no family), on the wire, saying what it
/// brings and what the input takes.
fn family_problems(cat: &[NodeTypeSpec], g: &Graph, r: &Graph, family_of: &FamilyOf, s: &Settled) -> Vec<Problem> {
    let node = |id: u32| g.nodes.iter().find(|n| n.id == id);
    let spec = |kind: &str| cat.iter().find(|t| t.name == kind);
    // a loader of the graph as written, and its file input
    let loader = |id: u32| {
        let t = spec(&node(id)?.kind).filter(|t| is_generic(cat, &t.name) && is_loader(t))?;
        let i = t.inputs.iter().find(|i| i.ui.folder.is_some())?;
        Some((t, i))
    };
    // what a loader loads: its title without "Load " ("text encoder", "VAE")
    let noun = |t: &NodeTypeSpec| {
        let w = t.title();
        w.strip_prefix("Load ").unwrap_or(w).to_string()
    };
    // the families loader `l` could be for no two families to meet on its side (no misfit going back to it, and no
    // node it gives a family left without a type), the other loaders as they are
    let fitting = |l: u32| -> Vec<String> {
        let kind = &node(l).unwrap().kind;
        let mut v: Vec<String> = Vec::new();
        for f in cat
            .iter()
            .filter(|t| t.resolves.as_deref() == Some(kind.as_str()))
            .filter_map(|t| t.family.clone())
        {
            if v.contains(&f) {
                continue;
            }
            let t = settle(cat, g, family_of, &HashMap::from([(l, f.clone())]));
            let (r2, ps) = apply(cat, g, &t.fam);
            let mine = |id: u32| root(&t.origin, id) == l;
            if ps.iter().all(|p| p.node.is_none_or(|id| !mine(id)))
                && misfits(cat, &r2)
                    .iter()
                    .all(|(n, _, _, src, _, _)| !mine(*n) && !mine(*src))
            {
                v.push(f);
            }
        }
        v
    };
    let or = |fs: &[String]| fs.join(" or ");
    let mut out: Vec<Problem> = Vec::new();
    let mut blamed: Vec<u32> = Vec::new();
    for m in misfits(cat, r) {
        let (n, input, wants, src, _, gives) = &m;
        let (a, b) = (root(&s.origin, *src), root(&s.origin, *n));
        let is_model = |id: u32| loader(id).is_some_and(|(_, i)| i.ui.folder.as_deref() == Some("diffusion_models"));
        // the loader to blame, and the other side
        let pick = match (loader(a), loader(b)) {
            (Some((ta, _)), Some((tb, _))) if ta.name == tb.name => None,
            (Some(_), Some(_)) => Some(if is_model(a) { (b, a) } else { (a, b) }),
            (Some(_), None) => Some((a, b)),
            (None, Some(_)) => Some((b, a)),
            (None, None) => None,
        };
        let wire = || Problem {
            node: Some(*n),
            input: Some(input.clone()),
            message: wrong_wire(cat, *gives, *wants),
            code: Some(code::WRONG_WIRE.into()),
        };
        let Some((l, o)) = pick else {
            out.push(wire());
            continue;
        };
        if blamed.contains(&l) {
            continue;
        }
        // the other side may go back to a node of no family (a Save image, where one family alone has a Decode): it
        // is no family's then, and only the wire can be said wrong
        let (Some(fl), Some(fo)) = (s.fam.get(&l), s.fam.get(&o)) else {
            out.push(wire());
            continue;
        };
        blamed.push(l);
        let (tl, il) = loader(l).unwrap();
        let what = noun(tl);
        let mut msg = format!("{} {fl} {what}, but the ", article(fl));
        let other = match loader(o) {
            Some((to, _)) => noun(to),
            None => node(o)
                .and_then(|x| spec(&x.kind))
                .map_or("rest".into(), |t| t.title().to_string()),
        };
        let takes = fitting(l);
        msg += &format!("{other} is {fo}'s");
        if takes.is_empty() {
            msg += &format!(", which takes no {what} Pixelago knows");
        } else {
            msg += &format!(" and takes {} {} {what}", article(&takes[0]), or(&takes));
        }
        let instead = if loader(o).is_some() { fitting(o) } else { vec![] };
        if !takes.is_empty() {
            msg += ": choose one";
            if !instead.is_empty() {
                msg += &format!(", or {} {} {other}", article(&instead[0]), or(&instead));
            }
        } else if !instead.is_empty() {
            msg += &format!(": choose {} {} {other}", article(&instead[0]), or(&instead));
        }
        out.push(Problem {
            node: Some(l),
            input: Some(il.name.clone()),
            message: msg,
            code: Some(code::WRONG_MODEL.into()),
        });
    }
    out
}

/// The problem with an input a node's type does not have, naming it, and for a type resolved for a family (`Sample·MiniMax-H3`)
/// the family, since the input is usually left from another family's node; a wire into it is what to delete.
fn no_such_input(ty: &str, input: &str, wired: bool) -> String {
    let mut m = format!("this node has no {input} input");
    if let Some((_, family)) = ty.split_once('·') {
        m += &format!(" with {family} models");
    }
    if wired {
        m += ": delete the wire into it";
    }
    m
}

/// The graph with each generic node given its family's type (`fam`), and the problems that makes.
fn apply(cat: &[NodeTypeSpec], g: &Graph, fam: &HashMap<u32, String>) -> (Graph, Vec<Problem>) {
    let mut problems = Vec::new();
    let mut out = g.clone();
    for n in &mut out.nodes {
        if !is_generic(cat, &n.kind) {
            continue;
        }
        let Some(f) = fam.get(&n.id) else {
            // no family yet: values that one of its families' types takes are kept for when it has one, unsent
            let kind = n.kind.clone();
            let generic = cat.iter().find(|t| t.name == kind);
            n.inputs.retain(|k, v| {
                matches!(v, Input::Wire(_))
                    || generic.is_some_and(|t| t.inputs.iter().any(|i| &i.name == k))
                    || !cat
                        .iter()
                        .any(|r| r.resolves.as_deref() == Some(kind.as_str()) && r.inputs.iter().any(|i| &i.name == k))
            });
            continue;
        };
        match cat
            .iter()
            .find(|r| r.resolves.as_deref() == Some(n.kind.as_str()) && r.family.as_deref() == Some(f.as_str()))
        {
            Some(r) => {
                n.kind = r.name.clone();
                n.inputs
                    .retain(|k, v| matches!(v, Input::Wire(_)) || r.inputs.iter().any(|i| &i.name == k));
            }
            None => {
                let what = cat
                    .iter()
                    .find(|t| t.name == n.kind)
                    .map_or(n.kind.as_str(), |t| t.title());
                let input = cat
                    .iter()
                    .find(|t| t.name == n.kind)
                    .and_then(|t| t.inputs.iter().find(|i| i.ui.folder.is_some()))
                    .map(|i| i.name.clone());
                problems.push(Problem {
                    node: Some(n.id),
                    input,
                    message: format!("a {f} model, which this engine has no {what} for"),
                    code: Some(code::UNSUPPORTED_MODEL.into()),
                });
            }
        }
    }
    (out, problems)
}

/// The graph with each generic node given the type that resolves it for its family (`families`), so its wires carry
/// that family's ports and it takes that family's inputs, and the problems found. A value input the resolved type does
/// not have (left from another family: CFG after a sampler's model became one without it) is dropped; a wire into one
/// is kept, and the check says the type has no such input.
pub fn resolve(cat: &[NodeTypeSpec], g: &Graph, family_of: &FamilyOf) -> (Graph, Vec<Problem>) {
    let settled = settle(cat, g, family_of, &chosen(cat, g, family_of));
    let (out, mut problems) = apply(cat, g, &settled.fam);
    problems.splice(0..0, settled.problems.clone());
    // two families meeting: said once, by its cause (the core's wrong-wire errors for them are left out: `echo`)
    problems.extend(family_problems(cat, g, &out, family_of, &settled));
    (out, problems)
}

/// The graph as it is written: each resolved node back to its generic type (what a saved image carries).
pub fn unresolve(cat: &[NodeTypeSpec], g: &Graph) -> Graph {
    let mut out = g.clone();
    for n in &mut out.nodes {
        if let Some(generic) = cat.iter().find(|t| t.name == n.kind).and_then(|t| t.resolves.clone()) {
            n.kind = generic;
        }
    }
    out
}

/// Whether a core error is only an echo: a wire "of the wrong type" from or into a generic node left unresolved (its
/// own problem, or the missing wire that would give it a family, is the one to fix), or between two families' nodes
/// (`resolve` says that once, by its cause).
fn echo(cat: &[NodeTypeSpec], g: &Graph, e: &GraphError) -> bool {
    if e.kind != ErrKind::Port {
        return false;
    }
    let Some(n) = e.node.and_then(|i| g.nodes.get(i)) else {
        return false;
    };
    if is_generic(cat, &n.kind) {
        return true;
    }
    let Some(t) = cat.iter().find(|t| t.name == n.kind) else {
        return false;
    };
    let Some(inp) = e.input.and_then(|k| t.inputs.get(k)) else {
        return false;
    };
    let Some(Input::Wire([src, _])) = n.inputs.get(&inp.name) else {
        return false;
    };
    g.nodes.iter().find(|m| m.id == *src).is_some_and(|m| {
        is_generic(cat, &m.kind)
            || (t.family.is_some() && cat.iter().any(|mt| mt.name == m.kind && mt.family.is_some()))
    })
}

/// The core's errors as problems, in order, leaving out the echoes of unresolved loaders (`echo`).
pub fn error_problems(cat: &[NodeTypeSpec], g: &Graph, es: &[GraphError]) -> Vec<Problem> {
    es.iter()
        .filter(|e| !echo(cat, g, e))
        .map(|e| describe(cat, g, e))
        .collect()
}

/// A core error as a problem: the node's id, the input's name, and what is wrong, in words.
pub fn describe(cat: &[NodeTypeSpec], g: &Graph, e: &GraphError) -> Problem {
    use ErrKind::*;
    let node = e.node.and_then(|i| g.nodes.get(i));
    let ty = node.and_then(|n| cat.iter().find(|t| t.name == n.kind));
    let inp = match (ty, e.input) {
        (Some(t), Some(k)) => t.inputs.get(k),
        _ => None,
    };
    let what = match e.kind {
        NoOutput => "the workflow has no output node (add a Save image)",
        NoType => "no such node type",
        Dup => "a second node with this id",
        Arity => "the wrong number of inputs",
        Dangling => "a wire from a node that is not in the workflow",
        Slot => "a wire from an output the source does not have",
        Port => "a wire of the wrong type",
        Missing => "a required input is missing (no wire or value)",
        Kind => "a value of the wrong kind",
        Range => "a number outside its range",
        Cycle => "part of a cycle",
    };
    // a choice out of range is a name the input does not have (or an index past the last)
    // a wire of the wrong type says what it brings and what the input takes
    let brings = || {
        let (InputKind::Wire { port, .. }, Some(Input::Wire([src, slot]))) = (&inp?.kind, node?.inputs.get(&inp?.name))
        else {
            return None;
        };
        let m = g.nodes.iter().find(|m| m.id == *src)?;
        let gives = cat.iter().find(|t| t.name == m.kind)?.outputs.get(*slot as usize)?.port;
        Some(wrong_wire(cat, gives, *port))
    };
    let what = match (inp, e.kind) {
        (Some(i), Range) if !i.ui.choices.is_empty() => format!("not one of its choices ({})", i.ui.choices.join(", ")),
        (Some(_), Port) => brings().unwrap_or_else(|| what.to_string()),
        _ => what.to_string(),
    };
    Problem {
        node: node.map(|n| n.id),
        input: inp.map(|i| i.name.clone()),
        message: what,
        code: Some(
            match e.kind {
                NoOutput => code::NO_OUTPUT,
                NoType => code::UNKNOWN_TYPE,
                Dup => code::DUPLICATE_ID,
                Arity => code::WRONG_INPUTS,
                Dangling => code::DANGLING_WIRE,
                Slot => code::NO_SUCH_OUTPUT,
                Port => code::WRONG_WIRE,
                Missing => code::MISSING_INPUT,
                Kind => code::WRONG_VALUE,
                Range => code::OUT_OF_RANGE,
                Cycle => code::CYCLE,
            }
            .into(),
        ),
    }
}

/// The problems found reading a graph (`read_nodes`, `resolve`) that stop a run: those on the nodes the core checks
/// (`checked`: what an output node depends on), and those about no node. A problem on a node nothing that runs reads,
/// as a branch still being built beside a finished one, stops nothing: the core does not check that node either.
/// With no output node at all every problem stays (nothing would run, and all of them are to be fixed).
pub fn on_checked(req: &Request, read: Vec<Problem>) -> Vec<Problem> {
    let ty = |n: &Node| req.types.get(n.ty as usize);
    if !req.nodes.iter().any(|n| n.output || ty(n).is_some_and(|t| t.output)) {
        return read;
    }
    let ids: std::collections::HashSet<u32> = checked(req).into_iter().map(|i| req.nodes[i].id).collect();
    read.into_iter()
        .filter(|p| p.node.is_none_or(|id| ids.contains(&id)))
        .collect()
}

/// Every problem a check finds: those found reading the graph that count (`on_checked`), then the core's errors, in
/// words (the engine's order).
pub fn check_problems(cat: &[NodeTypeSpec], g: &Graph, req: &Request, read: Vec<Problem>, a: &Answer) -> Vec<Problem> {
    let mut read = on_checked(req, read);
    if let Answer::Errors(es) = a {
        read.extend(error_problems(cat, g, es));
    }
    read
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn shared_keys_carry_texts_by_content() {
        // type 3 with a text and a wire to type 1 with a text and a number; another key repeating a text
        let a: Key = vec![3, 2, 2, 40, 5, 0, 1, 2, 2, 41, 1, 7];
        let b: Key = vec![1, 1, 2, 41];
        let bad: Key = vec![1, 1, 9];
        let texts = |id: u32| format!("t{id}");
        let c = share_cache([&a, &b, &bad], &texts);
        assert_eq!(c.texts, vec!["t40".to_string(), "t41".to_string()]);
        assert_eq!(
            c.keys,
            vec![vec![3, 2, 2, 0, 5, 0, 1, 2, 2, 1, 1, 7], vec![1, 1, 2, 1]],
            "a key that does not read is left out"
        );
    }

    #[test]
    fn marks_read_after_the_check() {
        assert_eq!(
            Marks::decode("0 0 2 4 1").unwrap(),
            Marks {
                answer: Answer::Errors(vec![]),
                reused: vec![4, 1]
            }
        );
        assert_eq!(
            Marks::decode("0 0").unwrap().reused,
            Vec::<usize>::new(),
            "an older check reuses nothing"
        );
        assert!(Marks::decode("0 0 2 4").is_err());
        assert!(Marks::decode("0 0 1 4 5").is_err());
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::*;
    use crate::{GraphNode, InputSpec, InputUi, OutputSpec};

    fn ty(
        name: &str,
        inputs: Vec<(&str, InputKind, Option<&str>)>,
        outputs: Vec<u32>,
        resolves: Option<&str>,
        family: Option<&str>,
    ) -> NodeTypeSpec {
        NodeTypeSpec {
            name: name.into(),
            inputs: inputs
                .into_iter()
                .map(|(n, kind, folder)| InputSpec {
                    name: n.into(),
                    kind,
                    ui: InputUi {
                        folder: folder.map(|f| f.into()),
                        ..Default::default()
                    },
                })
                .collect(),
            outputs: outputs
                .into_iter()
                .map(|p| OutputSpec {
                    name: "diffusion_model".into(),
                    port: p,
                })
                .collect(),
            output: name == "Save",
            title: None,
            category: None,
            help: None,
            kind: None,
            volatile: false,
            resolves: resolves.map(|s| s.into()),
            family: family.map(|s| s.into()),
        }
    }

    /// A generic loader (port 11, which nothing takes), its types for families A (port 1) and B (port 7), a sampler
    /// for A, and an output.
    fn cat() -> Vec<NodeTypeSpec> {
        let file = || vec![("file", InputKind::Text, Some("diffusion_models"))];
        vec![
            ty("LoadDiffusionModel", file(), vec![11], None, None),
            ty(
                "SampleA",
                vec![(
                    "diffusion_model",
                    InputKind::Wire {
                        port: 1,
                        required: true,
                    },
                    None,
                )],
                vec![4],
                None,
                None,
            ),
            ty(
                "Save",
                vec![(
                    "latent",
                    InputKind::Wire {
                        port: 4,
                        required: true,
                    },
                    None,
                )],
                vec![],
                None,
                None,
            ),
            ty(
                "LoadDiffusionModel·A",
                file(),
                vec![1],
                Some("LoadDiffusionModel"),
                Some("A"),
            ),
            ty(
                "LoadDiffusionModel·B",
                file(),
                vec![7],
                Some("LoadDiffusionModel"),
                Some("B"),
            ),
        ]
    }

    fn graph(loader: &str, file: &str) -> Graph {
        let node = |id: u32, kind: &str, inputs: Vec<(&str, Input)>| GraphNode {
            id,
            kind: kind.into(),
            inputs: inputs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        };
        Graph::new(vec![
            node(1, loader, vec![("file", Input::Text(file.into()))]),
            node(2, "SampleA", vec![("diffusion_model", Input::Wire([1, 0]))]),
            node(3, "Save", vec![("latent", Input::Wire([2, 0]))]),
        ])
    }

    /// The problems a check finds after resolving with `family_of`.
    fn problems(g: &Graph, family_of: &FamilyOf) -> (Graph, Vec<Problem>) {
        let cat = cat();
        let (r, mut ps) = resolve(&cat, g, family_of);
        let (req, read) = check_request(&cat, &r);
        ps.extend(read);
        ps.extend(error_problems(&cat, &r, &check(&req.unwrap())));
        (r, ps)
    }

    #[test]
    fn a_loader_takes_its_files_family() {
        let (r, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/a.safetensors"),
            &|folder, file| {
                assert_eq!((folder, file), ("diffusion_models", "diffusion_models/a.safetensors"));
                Some(Ok("A".into()))
            },
        );
        assert_eq!(r.nodes[0].kind, "LoadDiffusionModel·A");
        assert!(ps.is_empty(), "{ps:?}");
        assert_eq!(
            unresolve(&cat(), &r),
            graph("LoadDiffusionModel", "diffusion_models/a.safetensors")
        );
    }

    /// A file of two families is, on a loader, the one what it feeds takes, whichever is said first.
    #[test]
    fn a_file_of_two_families_is_the_one_it_feeds() {
        for both in ["B|A", "A|B"] {
            let (r, ps) = problems(
                &graph("LoadDiffusionModel", "diffusion_models/x.safetensors"),
                &|_, _| Some(Ok(both.into())),
            );
            assert_eq!(r.nodes[0].kind, "LoadDiffusionModel·A", "{both}");
            assert!(ps.is_empty(), "{both}: {ps:?}");
        }
        // what fits neither: said as of its first
        let (_, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/x.safetensors"),
            &|_, _| Some(Ok("B|C".into())),
        );
        assert!(ps.iter().any(|p| p.message.contains("a B diffusion model")), "{ps:?}");
    }

    #[test]
    fn a_model_of_another_family_is_the_wrong_wire() {
        let (_, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/b.safetensors"),
            &|_, _| Some(Ok("B".into())),
        );
        assert_eq!(ps.len(), 1, "{ps:?}");
        assert_eq!(
            (ps[0].node, ps[0].input.as_deref(), ps[0].message.as_str()),
            (
                Some(2),
                Some("diffusion_model"),
                "a wire of the wrong type: it brings a B diffusion model, where this takes an A diffusion model"
            )
        );
    }

    #[test]
    fn an_unknown_family_says_nothing_yet_and_a_file_that_is_no_model_says_why() {
        // not known yet: the loader stays generic, and the wire from it is not called wrong
        let (r, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/a.safetensors"),
            &|_, _| None,
        );
        assert_eq!(r.nodes[0].kind, "LoadDiffusionModel");
        assert!(ps.is_empty(), "{ps:?}");
        // not a model: its reason, on the loader's file, and only that
        let (_, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/l.safetensors"),
            &|_, _| Some(Err("is a LoRA".into())),
        );
        assert_eq!(
            ps,
            vec![Problem {
                node: Some(1),
                code: Some(code::MODEL_FILE.into()),
                input: Some("file".into()),
                message: "is a LoRA".into()
            }]
        );
        // a family with no loader here
        let (_, ps) = problems(
            &graph("LoadDiffusionModel", "diffusion_models/c.safetensors"),
            &|_, _| Some(Ok("C".into())),
        );
        assert_eq!(ps.len(), 1, "{ps:?}");
        assert!(ps[0].message.contains("which this engine has no"), "{ps:?}");
        // no file: reading the graph says so, and the family is not asked
        let (_, ps) = problems(&graph("LoadDiffusionModel", ""), &|_, _| panic!("asked about no file"));
        assert_eq!(
            ps.iter().map(|p| p.message.as_str()).collect::<Vec<_>>(),
            vec!["choose a file"]
        );
    }

    #[test]
    fn a_resolved_type_is_not_written_in_a_graph() {
        let (_, ps) = problems(
            &graph("LoadDiffusionModel·A", "diffusion_models/a.safetensors"),
            &|_, _| Some(Ok("A".into())),
        );
        assert_eq!(ps.len(), 1, "{ps:?}");
        assert!(ps[0].message.contains("use LoadDiffusionModel"), "{ps:?}");
    }
}

#[cfg(test)]
mod family_tests {
    use super::*;
    use crate::{GraphNode, InputSpec, InputUi, OutputSpec};

    /// A catalog of two families, A and B: a generic loader, empty latent, sampler and decoder ("any" ports 11 and
    /// 15), the types resolving them for each family (A: model 1, latent 4; B: model 7, latent 10; B's sampler has a
    /// CFG), and a save node.
    fn cat() -> Vec<NodeTypeSpec> {
        let w = |n: &str, port: u32| (n.to_string(), InputKind::Wire { port, required: true }, None::<&str>);
        let ty = |name: &str,
                  inputs: Vec<(String, InputKind, Option<&str>)>,
                  outs: Vec<(&str, u32)>,
                  resolves: Option<&str>,
                  family: Option<&str>| NodeTypeSpec {
            name: name.into(),
            inputs: inputs
                .into_iter()
                .map(|(n, kind, folder)| InputSpec {
                    name: n,
                    kind,
                    ui: InputUi {
                        folder: folder.map(|f| f.into()),
                        ..Default::default()
                    },
                })
                .collect(),
            outputs: outs
                .into_iter()
                .map(|(n, p)| OutputSpec {
                    name: n.into(),
                    port: p,
                })
                .collect(),
            output: name == "Save",
            title: None,
            category: None,
            help: None,
            kind: None,
            volatile: false,
            resolves: resolves.map(|s| s.into()),
            family: family.map(|s| s.into()),
        };
        let file = || ("file".to_string(), InputKind::Text, Some("diffusion_models"));
        let num = |n: &str| (n.to_string(), InputKind::Num { lo: 0, hi: 100 }, None::<&str>);
        let mut c = vec![
            ty("Load", vec![file()], vec![("model", 11)], None, None),
            ty("Latent", vec![num("width")], vec![("latent", 15)], None, None),
            ty(
                "Sample",
                vec![w("model", 11), w("latent", 15), num("seed")],
                vec![("latent", 15)],
                None,
                None,
            ),
            ty("Decode", vec![w("latent", 15)], vec![("image", 5)], None, None),
            ty("Save", vec![w("image", 5)], vec![], None, None),
        ];
        for (f, model, latent) in [("A", 1, 4), ("B", 7, 10)] {
            let mut sample = vec![w("model", model), w("latent", latent), num("seed")];
            if f == "B" {
                sample.push(num("cfg"));
            }
            c.push(ty(
                &format!("Load·{f}"),
                vec![file()],
                vec![("model", model)],
                Some("Load"),
                Some(f),
            ));
            c.push(ty(
                &format!("Latent·{f}"),
                vec![num("width")],
                vec![("latent", latent)],
                Some("Latent"),
                Some(f),
            ));
            c.push(ty(
                &format!("Sample·{f}"),
                sample,
                vec![("latent", latent)],
                Some("Sample"),
                Some(f),
            ));
            c.push(ty(
                &format!("Decode·{f}"),
                vec![w("latent", latent)],
                vec![("image", 5)],
                Some("Decode"),
                Some(f),
            ));
        }
        c
    }

    fn node(id: u32, kind: &str, inputs: Vec<(&str, Input)>) -> GraphNode {
        GraphNode {
            id,
            kind: kind.into(),
            inputs: inputs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        }
    }

    /// One chain from model file `file`, its nodes from id `at`.
    fn chain(at: u32, file: &str) -> Vec<GraphNode> {
        vec![
            node(at, "Load", vec![("file", Input::Text(file.into()))]),
            node(at + 1, "Latent", vec![("width", Input::Num(64))]),
            node(
                at + 2,
                "Sample",
                vec![
                    ("model", Input::Wire([at, 0])),
                    ("latent", Input::Wire([at + 1, 0])),
                    ("seed", Input::Num(1)),
                    ("cfg", Input::Num(7)),
                ],
            ),
            node(at + 3, "Decode", vec![("latent", Input::Wire([at + 2, 0]))]),
            node(at + 4, "Save", vec![("image", Input::Wire([at + 3, 0]))]),
        ]
    }

    /// Files a.safetensors and b.safetensors are of families A and B.
    fn family_of(_: &str, file: &str) -> Option<std::result::Result<String, String>> {
        Some(Ok(if file.starts_with('a') { "A" } else { "B" }.into()))
    }

    fn checked(g: &Graph) -> (Graph, Vec<Problem>) {
        let cat = cat();
        let (r, mut ps) = resolve(&cat, g, &family_of);
        let (req, read) = check_request(&cat, &r);
        ps.extend(read);
        ps.extend(error_problems(&cat, &r, &check(&req.unwrap())));
        (r, ps)
    }

    #[test]
    fn two_families_in_one_graph_each_resolve_along_their_wires() {
        // (listed backwards, so the families must settle whatever the order)
        let mut nodes = chain(1, "a.safetensors");
        nodes.extend(chain(11, "b.safetensors"));
        nodes.reverse();
        let (r, ps) = checked(&Graph::new(nodes));
        assert!(ps.is_empty(), "{ps:?}");
        let kind = |id: u32| r.nodes.iter().find(|n| n.id == id).unwrap().kind.clone();
        // the empty latent takes its family from the sampler it feeds
        assert_eq!(
            [kind(1), kind(2), kind(3), kind(4)],
            ["Load·A", "Latent·A", "Sample·A", "Decode·A"]
        );
        assert_eq!(
            [kind(11), kind(12), kind(13), kind(14)],
            ["Load·B", "Latent·B", "Sample·B", "Decode·B"]
        );
        // a value the family's type has no input for (A's sampler has no CFG) is dropped; B's keeps it
        let inputs = |id: u32| r.nodes.iter().find(|n| n.id == id).unwrap().inputs.clone();
        assert!(!inputs(3).contains_key("cfg") && inputs(13).get("cfg") == Some(&Input::Num(7)));
        // as written, the graph names the generic nodes again
        assert!(unresolve(&cat(), &r).nodes.iter().all(|n| !n.kind.contains('·')));
    }

    #[test]
    fn families_meeting_is_one_wrong_wire() {
        // one empty latent feeding A's sampler and B's: it is A's (the first it feeds), and B's latent wire is wrong
        let mut nodes = chain(1, "a.safetensors");
        nodes.extend(chain(11, "b.safetensors"));
        if let Some(Input::Wire(w)) = nodes[7].inputs.get_mut("latent") {
            *w = [2, 0];
        }
        let (_, ps) = checked(&Graph::new(nodes));
        assert_eq!(
            ps,
            vec![Problem {
                node: Some(13),
                code: Some(code::WRONG_WIRE.into()),
                input: Some("latent".into()),
                message: "a wire of the wrong type: it brings an A latent, where this takes a B latent".into()
            }]
        );
    }

    /// Where one family alone has a Decode, a Decode takes that family from the Save it feeds, which has none itself:
    /// a loader's model wired into it is the wrong wire, not a model of another family.
    #[test]
    fn a_family_taken_from_a_node_of_none_is_a_wrong_wire() {
        let mut cat = cat();
        cat.retain(|t| t.name != "Decode·B");
        for (file, brings) in [("a.safetensors", "an A model"), ("b.safetensors", "a B model")] {
            let mut nodes = chain(1, file);
            nodes[3].inputs.insert("latent".into(), Input::Wire([1, 0]));
            let g = Graph::new(nodes);
            let (r, mut ps) = resolve(&cat, &g, &family_of);
            assert_eq!(r.nodes[3].kind, "Decode·A");
            let (req, read) = check_request(&cat, &r);
            ps.extend(read);
            ps.extend(error_problems(&cat, &r, &check(&req.unwrap())));
            assert_eq!(
                ps,
                vec![Problem {
                    node: Some(4),
                    code: Some(code::WRONG_WIRE.into()),
                    input: Some("latent".into()),
                    message: format!("a wire of the wrong type: it brings {brings}, where this takes an A latent"),
                }]
            );
        }
    }

    #[test]
    fn a_sampler_with_no_model_says_only_that() {
        // no model: the sampler stays generic, and only the missing wire is said (not the wires it cannot type)
        let mut nodes = chain(1, "a.safetensors");
        nodes[2].inputs.remove("model");
        let (r, ps) = checked(&Graph::new(nodes));
        assert_eq!(r.nodes[2].kind, "Sample", "nothing it is wired to has a family");
        assert_eq!(
            ps,
            vec![Problem {
                node: Some(3),
                code: Some(code::MISSING_INPUT.into()),
                input: Some("model".into()),
                message: "a required input is missing (no wire or value)".into()
            }]
        );
        // nothing of any family wired at all: generic throughout, and still only the missing wires
        let g = Graph::new(vec![
            node(2, "Latent", vec![("width", Input::Num(64))]),
            node(
                3,
                "Sample",
                vec![("latent", Input::Wire([2, 0])), ("seed", Input::Num(1))],
            ),
            node(4, "Decode", vec![("latent", Input::Wire([3, 0]))]),
            node(5, "Save", vec![("image", Input::Wire([4, 0]))]),
        ]);
        let (r, ps) = checked(&g);
        assert!(r.nodes.iter().all(|n| !n.kind.contains('·')));
        assert_eq!(
            ps.iter().map(|p| (p.node, p.input.as_deref())).collect::<Vec<_>>(),
            vec![(Some(3), Some("model"))]
        );
    }

    /// A model's name leads back to its source's key and slot, a job-local one to nothing; and it is an output of
    /// that key's node alone.
    #[test]
    fn a_model_name_is_its_sources_key_and_slot() {
        let key: Key = vec![7, 1, 42];
        let name = ModelName::of(&key, 1);
        assert_eq!(name.tokens(), [0, 7, 1, 42, 1]);
        assert_eq!(name.source(), Some((&key[..], 1)));
        assert!(
            name.is_of(&key) && ModelName::of(&key, 0).is_of(&key),
            "any of its outputs"
        );
        assert!(!name.is_local());
        assert!(!name.is_of(&vec![7, 1, 43]) && !name.is_of(&vec![7, 1]) && !name.is_of(&vec![7, 1, 42, 1]));
        // the empty key's model
        assert_eq!(ModelName::of(&vec![], 3).source(), Some((&[][..], 3)));
        let local = ModelName::local(4, 0);
        assert_eq!(local.tokens(), [1, 4, 0]);
        assert!(local.is_local() && local.source().is_none() && !local.is_of(&vec![4]));
        // tokens that are no name (an answer's line could carry any)
        for t in [vec![], vec![0], vec![2, 1, 0]] {
            let n = ModelName::from_tokens(t);
            assert!(n.source().is_none() && !n.is_of(&vec![]), "{n:?}");
        }
    }
}

#[cfg(test)]
mod cause_tests {
    use super::*;
    use crate::{GraphNode, InputSpec, InputUi, OutputSpec};

    /// Diffusion models of families A, B and C; text encoders of family B (B's own) and Q (one A and C share); a
    /// sampler taking both, and a save node.
    fn cat() -> Vec<NodeTypeSpec> {
        let ty = |name: &str, title: Option<&str>, inputs: Vec<(&str, u32)>, file: Option<&str>, out: (&str, u32)| {
            let (generic, family) = match name.split_once('·') {
                Some((g, f)) => (Some(g.to_string()), Some(f.to_string())),
                None => (None, None),
            };
            let mut ins: Vec<InputSpec> = inputs
                .into_iter()
                .map(|(n, port)| InputSpec {
                    name: n.into(),
                    kind: InputKind::Wire { port, required: true },
                    ui: InputUi::default(),
                })
                .collect();
            if let Some(f) = file {
                ins.push(InputSpec {
                    name: "file".into(),
                    kind: InputKind::Text,
                    ui: InputUi {
                        folder: Some(f.into()),
                        ..Default::default()
                    },
                });
            }
            NodeTypeSpec {
                name: name.into(),
                inputs: ins,
                outputs: vec![OutputSpec {
                    name: out.0.into(),
                    port: out.1,
                }],
                output: false,
                title: title.map(|t| t.into()),
                category: None,
                help: None,
                kind: None,
                volatile: false,
                resolves: generic,
                family,
            }
        };
        let dm = Some("diffusion_models");
        let te = Some("text_encoders");
        let mut save = ty("Save", None, vec![("image", 5)], None, ("none", 99));
        save.output = true;
        save.outputs.clear();
        vec![
            ty(
                "Load",
                Some("Load diffusion model"),
                vec![],
                dm,
                ("diffusion_model", 11),
            ),
            ty("LoadT", Some("Load text encoder"), vec![], te, ("text_encoder", 12)),
            ty(
                "Sample",
                Some("Sample"),
                vec![("model", 11), ("text", 12)],
                None,
                ("image", 5),
            ),
            save,
            ty(
                "Load·A",
                Some("Load diffusion model"),
                vec![],
                dm,
                ("diffusion_model", 1),
            ),
            ty(
                "Load·B",
                Some("Load diffusion model"),
                vec![],
                dm,
                ("diffusion_model", 7),
            ),
            ty(
                "Load·C",
                Some("Load diffusion model"),
                vec![],
                dm,
                ("diffusion_model", 8),
            ),
            ty("LoadT·B", Some("Load text encoder"), vec![], te, ("text_encoder", 21)),
            ty("LoadT·Q", Some("Load text encoder"), vec![], te, ("text_encoder", 22)),
            ty(
                "Sample·A",
                Some("Sample"),
                vec![("model", 1), ("text", 22)],
                None,
                ("image", 5),
            ),
            ty(
                "Sample·B",
                Some("Sample"),
                vec![("model", 7), ("text", 21)],
                None,
                ("image", 5),
            ),
            ty(
                "Sample·C",
                Some("Sample"),
                vec![("model", 8), ("text", 22)],
                None,
                ("image", 5),
            ),
        ]
    }

    /// A diffusion model file and a text encoder file into a sampler; a file's family is its first letter.
    fn problems(model: &str, text: &str) -> Vec<Problem> {
        let node = |id: u32, kind: &str, inputs: Vec<(&str, Input)>| GraphNode {
            id,
            kind: kind.into(),
            inputs: inputs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        };
        let g = Graph::new(vec![
            node(1, "Load", vec![("file", Input::Text(model.into()))]),
            node(2, "LoadT", vec![("file", Input::Text(text.into()))]),
            node(
                3,
                "Sample",
                vec![("model", Input::Wire([1, 0])), ("text", Input::Wire([2, 0]))],
            ),
            node(4, "Save", vec![("image", Input::Wire([3, 0]))]),
        ]);
        let cat = cat();
        let family_of = |_: &str, file: &str| Some(Ok(file[..1].to_uppercase()));
        let (r, mut ps) = resolve(&cat, &g, &family_of);
        let (req, read) = check_request(&cat, &r);
        ps.extend(read);
        ps.extend(error_problems(&cat, &r, &check(&req.unwrap())));
        ps
    }

    #[test]
    fn a_text_encoder_of_another_family_is_said_once_on_its_loader() {
        assert_eq!(
            problems("a.safetensors", "b.safetensors"),
            vec![Problem {
                node: Some(2),
                code: Some(code::WRONG_MODEL.into()),
                input: Some("file".into()),
                message: "a B text encoder, but the diffusion model is A's and takes a Q text encoder: choose one, \
                          or a B diffusion model"
                    .into()
            }]
        );
        // the other way round: still on the text encoder, the diffusion model being what the rest follows
        assert_eq!(
            problems("b.safetensors", "q.safetensors"),
            vec![Problem {
                node: Some(2),
                code: Some(code::WRONG_MODEL.into()),
                input: Some("file".into()),
                message: "a Q text encoder, but the diffusion model is B's and takes a B text encoder: choose one, \
                          or an A or C diffusion model"
                    .into()
            }]
        );
    }

    #[test]
    fn a_text_encoder_two_families_share_fits_both() {
        assert_eq!(problems("a.safetensors", "q.safetensors"), vec![]);
        assert_eq!(problems("c.safetensors", "q.safetensors"), vec![]);
        assert_eq!(problems("b.safetensors", "b.safetensors"), vec![]);
    }
}

/// A video family beside an image family, as MiniMax-H3's are: they share a text encoder, and a video is decoded with
/// two VAEs, both loaded by the one generic loader.
#[cfg(test)]
mod video_tests {
    use super::*;
    use crate::{GraphNode, InputSpec, InputUi, OutputSpec};

    const ANY: [u32; 5] = [11, 12, 13, 14, 15];
    const VIDEO: u32 = 46;

    /// The catalog: a diffusion model, text encoder, VAE, conditioning and latent port for "any" family, the image
    /// family I, the video family V, and V's sound (a VAE alone).
    fn cat() -> Vec<NodeTypeSpec> {
        let ty = |name: &str, inputs: &[(&str, u32, bool)], folder: &str, outputs: &[u32]| {
            let (generic, family) = name.split_once('·').map_or((None, None), |(g, f)| (Some(g), Some(f)));
            let input = |name: &str, kind: InputKind, folder: Option<String>| InputSpec {
                name: name.into(),
                kind,
                ui: InputUi {
                    folder,
                    ..Default::default()
                },
            };
            let mut ins: Vec<InputSpec> = inputs
                .iter()
                .map(|&(n, port, required)| input(n, InputKind::Wire { port, required }, None))
                .collect();
            if !folder.is_empty() {
                ins.push(input("file", InputKind::Text, Some(folder.into())));
            }
            NodeTypeSpec {
                name: name.into(),
                inputs: ins,
                outputs: outputs
                    .iter()
                    .map(|&port| OutputSpec {
                        name: "out".into(),
                        port,
                    })
                    .collect(),
                output: outputs.is_empty(),
                title: None,
                category: None,
                help: None,
                kind: None,
                volatile: false,
                resolves: generic.map(Into::into),
                family: family.map(Into::into),
            }
        };
        let of = |n: &str, f: &str| {
            if f.is_empty() {
                n.to_string()
            } else {
                format!("{n}·{f}")
            }
        };
        let mut v = vec![ty("SaveVideo", &[("video", VIDEO, true)], "", &[])];
        for (f, [dm, te, vae, cond, lat]) in [("", ANY), ("I", [1, 2, 3, 4, 5]), ("V", [21, 2, 23, 24, 25])] {
            v.push(ty(&of("LoadModel", f), &[], "diffusion_models", &[dm]));
            v.push(ty(&of("LoadVAE", f), &[], "vae", &[vae]));
            v.push(ty(
                &of("Sample", f),
                &[("model", dm, true), ("positive", cond, true), ("latent", lat, true)],
                "",
                &[lat],
            ));
            if f != "V" {
                // (V's text encoder is I's)
                v.push(ty(&of("LoadText", f), &[], "text_encoders", &[te]));
                v.push(ty(&of("EncodeText", f), &[("text_encoder", te, true)], "", &[cond]));
            }
            if f != "I" {
                let sound = if f.is_empty() { vae } else { 33 };
                v.push(ty(&of("EmptyVideoLatent", f), &[], "", &[lat]));
                v.push(ty(
                    &of("EncodeVideo", f),
                    &[("text_encoder", te, true), ("latent", lat, false), ("vae", vae, false)],
                    "",
                    &[cond],
                ));
                v.push(ty(
                    &of("DecodeVideo", f),
                    &[("vae", vae, true), ("latent", lat, true), ("audio_vae", sound, false)],
                    "",
                    &[VIDEO],
                ));
            }
        }
        v.push(ty("LoadVAE·Sound", &[], "vae", &[33]));
        v
    }

    /// Text to video, each file named for its family (its name's first part), with an `audio_vae` file if given: the
    /// types its nodes resolve to, and the problems.
    fn run(vae: &str, audio_vae: Option<&str>) -> (Vec<String>, Vec<Problem>) {
        let node = |id: u32, kind: &str, inputs: &[(&str, Input)]| GraphNode {
            id,
            kind: kind.into(),
            inputs: inputs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        };
        let file = |f: &str| [("file", Input::Text(format!("{f}.safetensors")))];
        let from = |id: u32| Input::Wire([id, 0]);
        let mut decode = vec![("vae", from(3)), ("latent", from(6))];
        if audio_vae.is_some() {
            decode.push(("audio_vae", from(9)));
        }
        let mut nodes = vec![
            node(1, "LoadModel", &file("V")),
            node(2, "LoadText", &file("I")),
            node(3, "LoadVAE", &file(vae)),
            node(4, "EmptyVideoLatent", &[]),
            node(
                5,
                "EncodeVideo",
                &[("text_encoder", from(2)), ("latent", from(4)), ("vae", from(3))],
            ),
            node(
                6,
                "Sample",
                &[("model", from(1)), ("positive", from(5)), ("latent", from(4))],
            ),
            node(7, "DecodeVideo", &decode),
            node(8, "SaveVideo", &[("video", from(7))]),
        ];
        if let Some(a) = audio_vae {
            nodes.push(node(9, "LoadVAE", &file(a)));
        }
        let g = Graph::new(nodes);
        let cat = cat();
        let (r, mut ps) = resolve(&cat, &g, &|_, f| {
            f.split_once('.').map(|(family, _)| Ok(family.to_string()))
        });
        assert_eq!(unresolve(&cat, &r), g);
        let (req, read) = check_request(&cat, &r);
        ps.extend(read);
        ps.extend(error_problems(&cat, &r, &check(&req.unwrap())));
        (r.nodes.into_iter().map(|n| n.kind).collect(), ps)
    }

    #[test]
    fn a_video_workflow_resolves_along_its_wires() {
        let want = [
            "LoadModel·V",
            // the image family's text encoder, which the video family's node takes
            "LoadText·I",
            "LoadVAE·V",
            "EmptyVideoLatent·V",
            "EncodeVideo·V",
            "Sample·V",
            "DecodeVideo·V",
            "SaveVideo",
        ];
        let (kinds, ps) = run("V", None);
        assert_eq!((kinds, ps), (want.map(String::from).to_vec(), vec![]));
        let (kinds, ps) = run("V", Some("Sound"));
        assert_eq!(kinds[..8], want);
        assert_eq!((kinds[8].as_str(), ps), ("LoadVAE·Sound", vec![]));
    }

    #[test]
    fn a_wire_another_one_needs_is_told() {
        let mut cat = cat();
        let ty = cat.iter_mut().find(|t| t.name == "EncodeVideo·V").unwrap();
        ty.inputs.iter_mut().find(|i| i.name == "vae").unwrap().ui.needed_with = vec!["latent".into()];
        let problems = |inputs: &[(&str, u32)]| {
            let g = Graph::new(vec![GraphNode {
                id: 5,
                kind: "EncodeVideo·V".into(),
                inputs: inputs
                    .iter()
                    .map(|(k, id)| (k.to_string(), Input::Wire([*id, 0])))
                    .collect(),
            }]);
            check_request(&cat, &g).1
        };
        assert_eq!(problems(&[("text_encoder", 2)]), vec![]);
        assert_eq!(problems(&[("latent", 4), ("vae", 3)]), vec![]);
        let ps = problems(&[("latent", 4)]);
        assert_eq!(ps.len(), 1);
        assert_eq!((ps[0].node, ps[0].input.as_deref()), (Some(5), Some("vae")));
        assert_eq!(ps[0].code.as_deref(), Some(code::MISSING_INPUT));
    }

    #[test]
    fn the_two_vaes_in_each_others_place_are_told() {
        // the video's VAE where the sound's goes: said there, and only there
        let (_, ps) = run("V", Some("V"));
        assert_eq!(ps.len(), 1, "{ps:?}");
        assert!(ps[0].node == Some(9) || ps[0].node == Some(7), "{ps:?}");
        // the sound's where the video's goes
        let (_, ps) = run("Sound", None);
        assert!(!ps.is_empty());
        assert!(
            ps.iter().all(|p| [Some(3), Some(5), Some(7)].contains(&p.node)),
            "{ps:?}"
        );
    }
}
