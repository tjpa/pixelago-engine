//! The graph core: from a request (the node types, the graph, the engine's cache and the models resident on the GPU)
//! to either every error in the graph or a plan: which nodes run, in what order, which outputs come from the cache,
//! which cache entries and models to drop, and which models to load, keep, evict or stream at each step.
//!
//! Its rules are stated as laws in laws.rs (checked on 20,000 seeded random requests), and `protocol/examples/mutants.rs`
//! plants known bugs here to make sure the laws catch them. A change to the rules changes the law first.
//!
//! Nodes are referred to by their position in the request's node list ("index"); a wire names a node by its id, and
//! resolves to the first node with that id.

use std::collections::{HashMap, HashSet};

use super::{
    Answer, Arg, ErrKind, GraphError, Key, MemActions, ModelName, Node, NodeType, Plan, Request, Spec, Step, span,
};

// ---- the request as the core sees it ----

/// What an input takes, as the core reads it: a number spec is its bounds as sent (a `Request` sends 0..=span).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CSpec {
    Wire { ty: u32, req: bool },
    Num { lo: u32, hi: u32 },
    Text,
    Enum { n: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CType {
    pub ins: Vec<CSpec>,
    pub outs: Vec<u32>,
    pub output: bool,
    pub volatile: bool,
}

/// A request in the core's terms (number bounds as sent), as the law tests generate it.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CReq {
    pub types: Vec<CType>,
    pub nodes: Vec<Node>,
    pub cache: Vec<Key>,
    pub resident: Vec<ModelName>,
    pub parts: Vec<(ModelName, u32)>,
    pub budget: u32,
    pub floor: u32,
    pub needs: Vec<u32>,
    pub stream: u32,
    pub passes: Vec<u32>,
    pub host: u32,
}

fn ctype(t: &NodeType) -> CType {
    CType {
        ins: t
            .inputs
            .iter()
            .map(|s| match s {
                Spec::Wire { port, required } => CSpec::Wire {
                    ty: *port,
                    req: *required,
                },
                Spec::Num { lo, hi } => CSpec::Num {
                    lo: 0,
                    hi: span(*lo, *hi),
                },
                Spec::Text => CSpec::Text,
                Spec::Enum { n } => CSpec::Enum { n: *n },
            })
            .collect(),
        outs: t.outputs.clone(),
        output: t.output,
        volatile: t.volatile,
    }
}

// ---- the entry points ----

/// The core's answer to a request: every error in the graph, or the plan.
pub fn plan(r: &Request) -> Answer {
    let types: Vec<CType> = r.types.iter().map(ctype).collect();
    let room = Room {
        budget: r.budget_mb,
        floor: r.part_floor_mb,
        needs: &r.need_mb,
        stream: r.stream_mb,
        passes: &r.passes,
        host: r.host_mb,
    };
    Core::new(&types, &r.nodes).plan(&r.cache, &r.resident, &r.parts, room)
}

/// The errors the planner would report for a request (none when it would plan): a frontend's live check
/// (law check_agrees).
pub fn check(r: &Request) -> Vec<GraphError> {
    let types: Vec<CType> = r.types.iter().map(ctype).collect();
    Core::new(&types, &r.nodes).analyse().errs
}

/// The nodes (by index) whose output the planner would take from the cache, in step order; none when it would refuse
/// the request (law reuse_agrees). Found as the planner finds them, without planning memory.
pub fn reuse(r: &Request) -> Vec<usize> {
    let types: Vec<CType> = r.types.iter().map(ctype).collect();
    Core::new(&types, &r.nodes).reuse(&r.cache)
}

/// The nodes (by index, ascending) the planner checks: the needed ones (those an output node depends on) and, when
/// an output node is stuck on a cycle, the stuck ones. A problem with any other node does not stop a run: nothing
/// that runs reads it (law checked_are_needed_or_blocked).
pub fn checked(r: &Request) -> Vec<usize> {
    let types: Vec<CType> = r.types.iter().map(ctype).collect();
    Core::new(&types, &r.nodes).checked()
}

#[cfg(test)]
impl CReq {
    pub(crate) fn checked(&self) -> Vec<usize> {
        Core::new(&self.types, &self.nodes).checked()
    }
    pub(crate) fn plan(&self) -> Answer {
        let room = Room {
            budget: self.budget,
            floor: self.floor,
            needs: &self.needs,
            stream: self.stream,
            passes: &self.passes,
            host: self.host,
        };
        Core::new(&self.types, &self.nodes).plan(&self.cache, &self.resident, &self.parts, room)
    }
    pub(crate) fn check(&self) -> Vec<GraphError> {
        Core::new(&self.types, &self.nodes).analyse().errs
    }
    pub(crate) fn reuse(&self) -> Vec<usize> {
        Core::new(&self.types, &self.nodes).reuse(&self.cache)
    }
}

/// The GPU memory a plan works within: the models' budget (MB), the least worth holding in part, each node's need
/// beside the weights (by position; none past the list's end), the window a streaming step keeps, each node's
/// passes through its models (one past the list's end, or for 0), and the host memory free for evicted models'
/// copies (MB; `u32::MAX`: no limit).
struct Room<'a> {
    budget: u32,
    floor: u32,
    needs: &'a [u32],
    stream: u32,
    passes: &'a [u32],
    host: u32,
}

// ---- the graph ----

struct Core<'a> {
    types: &'a [CType],
    nodes: &'a [Node],
    /// a node id's first index
    first: HashMap<u32, usize>,
    /// edges[i]: the indices node i's wires resolve to, in argument order (wires to no node left out)
    edges: Vec<Vec<usize>>,
}

/// The graph's analysis: the order (sources first), the nodes that could not be ordered, the needed nodes (in
/// order), and the errors.
struct An {
    order: Vec<usize>,
    needed: Vec<usize>,
    errs: Vec<GraphError>,
}

fn err(kind: ErrKind, node: usize, input: Option<usize>) -> GraphError {
    GraphError {
        kind,
        node: Some(node),
        input,
    }
}

impl<'a> Core<'a> {
    fn new(types: &'a [CType], nodes: &'a [Node]) -> Core<'a> {
        let mut first = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            first.entry(n.id).or_insert(i);
        }
        let edges = nodes
            .iter()
            .map(|n| {
                n.args
                    .iter()
                    .filter_map(|a| match a {
                        Arg::Wire { node, .. } => first.get(node).copied(),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        Core {
            types,
            nodes,
            first,
            edges,
        }
    }

    fn ntype(&self, i: usize) -> Option<&'a CType> {
        self.types.get(self.nodes[i].ty as usize)
    }

    /// Node i is an output node: its type is known and marks it so, or the request takes this node as one (a run up
    /// to it).
    fn is_out(&self, i: usize) -> bool {
        self.nodes[i].output || self.ntype(i).is_some_and(|t| t.output)
    }

    /// Kahn's algorithm, the earliest ready node (lowest index) first; a node is ready when all its sources are
    /// done. Answers the order and the nodes left over (stuck on a cycle, or fed by one), in index order.
    fn kahn(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.nodes.len();
        let mut waiting: Vec<usize> = self.edges.iter().map(|e| e.len()).collect();
        let mut consumers: Vec<Vec<usize>> = vec![vec![]; n];
        for (c, es) in self.edges.iter().enumerate() {
            for &s in es {
                consumers[s].push(c);
            }
        }
        let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<usize>> =
            (0..n).filter(|&i| waiting[i] == 0).map(std::cmp::Reverse).collect();
        let mut done = vec![false; n];
        let mut order = Vec::with_capacity(n);
        while let Some(std::cmp::Reverse(i)) = ready.pop() {
            done[i] = true;
            order.push(i);
            for &c in &consumers[i] {
                waiting[c] -= 1;
                if waiting[c] == 0 {
                    ready.push(std::cmp::Reverse(c));
                }
            }
        }
        let stuck = (0..n).filter(|&i| !done[i]).collect();
        (order, stuck)
    }

    /// The order, the needed nodes and every error.
    ///
    /// Needed (decision 9): the ordered nodes an output node depends on, and, when an output node is stuck on a
    /// cycle, the ordered nodes the stuck nodes depend on (decision 12: their problems are reported with the cycle).
    fn analyse(&self) -> An {
        let n = self.nodes.len();
        let (order, stuck) = self.kahn();
        let stuck_out = stuck.iter().any(|&i| self.is_out(i));
        // fed[i]: a needed node (or, when an output is stuck, a stuck node) has i among its sources
        let mut fed = vec![false; n];
        if stuck_out {
            for &c in &stuck {
                for &s in &self.edges[c] {
                    fed[s] = true;
                }
            }
        }
        // consumers come after their sources in the order, so walking it backwards meets them first
        let mut needed = vec![];
        for &i in order.iter().rev() {
            if self.is_out(i) || fed[i] {
                needed.push(i);
                for &s in &self.edges[i] {
                    fed[s] = true;
                }
            }
        }
        needed.reverse();
        let mut is_needed = vec![false; n];
        for &i in &needed {
            is_needed[i] = true;
        }
        let mut errs = vec![];
        if !(0..n).any(|i| self.is_out(i)) {
            errs.push(GraphError {
                kind: ErrKind::NoOutput,
                node: None,
                input: None,
            });
        }
        for i in (0..n).filter(|&i| is_needed[i]) {
            self.node_errs(i, &mut errs);
        }
        // a cycle no output node is stuck on is ignored
        if stuck_out {
            errs.extend(stuck.iter().map(|&i| err(ErrKind::Cycle, i, None)));
        }
        An { order, needed, errs }
    }

    fn checked(&self) -> Vec<usize> {
        let an = self.analyse();
        let mut out = an.needed;
        out.extend(
            an.errs
                .iter()
                .filter(|e| e.kind == ErrKind::Cycle)
                .filter_map(|e| e.node),
        );
        out.sort_unstable();
        out.dedup();
        out
    }

    /// One node's checks: a repeated id, then its type, its arity and each input.
    fn node_errs(&self, i: usize, errs: &mut Vec<GraphError>) {
        let node = &self.nodes[i];
        if self.first.get(&node.id) != Some(&i) {
            errs.push(err(ErrKind::Dup, i, None));
        }
        let Some(t) = self.ntype(i) else {
            errs.push(err(ErrKind::NoType, i, None));
            return;
        };
        if node.args.len() != t.ins.len() {
            errs.push(err(ErrKind::Arity, i, None));
            return;
        }
        for (k, (sp, a)) in t.ins.iter().zip(&node.args).enumerate() {
            if let Some(e) = self.input_err(sp, a) {
                errs.push(err(e, i, Some(k)));
            }
        }
    }

    /// One input's check.
    fn input_err(&self, sp: &CSpec, a: &Arg) -> Option<ErrKind> {
        use ErrKind::*;
        match (sp, a) {
            (CSpec::Wire { ty, .. }, Arg::Wire { node, slot }) => {
                let Some(&j) = self.first.get(node) else {
                    return Some(Dangling);
                };
                match self.ntype(j).and_then(|t| t.outs.get(*slot as usize)) {
                    None => Some(Slot),
                    Some(p) if p != ty => Some(Port),
                    Some(_) => None,
                }
            }
            (CSpec::Wire { req, .. }, Arg::None) => req.then_some(Missing),
            (_, Arg::None) => Some(Missing),
            (CSpec::Num { lo, hi }, Arg::Num(v)) => (!(lo <= v && v <= hi)).then_some(Range),
            (CSpec::Text, Arg::Text(_)) => None,
            (CSpec::Enum { n }, Arg::Enum(e)) => (e >= n).then_some(Range),
            _ => Some(Kind),
        }
    }

    // ---- cache keys: a node's type, its literals, and its sources' keys, as a prefix-free token list ----
    // key = [type, argument count] ++ each argument: [1, v] number, [2, id] text, [3, i] enum, [4] none,
    // [5, slot] ++ the source's key for a wire. A volatile node, and every node downstream of one, has no key.

    /// The keys of the ordered nodes (by index; none for the others).
    fn keys(&self, order: &[usize]) -> Vec<Option<Key>> {
        let mut keys: Vec<Option<Key>> = vec![None; self.nodes.len()];
        for &i in order {
            keys[i] = self.key_of(i, &keys);
        }
        keys
    }

    fn key_of(&self, i: usize, keys: &[Option<Key>]) -> Option<Key> {
        let node = &self.nodes[i];
        let t = self.ntype(i)?;
        if t.volatile {
            return None;
        }
        let mut k = vec![node.ty, node.args.len() as u32];
        for a in &node.args {
            match a {
                Arg::Num(v) => k.extend([1, *v]),
                Arg::Text(id) => k.extend([2, *id]),
                Arg::Enum(e) => k.extend([3, *e]),
                Arg::None => k.push(4),
                Arg::Wire { node, slot } => {
                    let j = *self.first.get(node)?;
                    k.extend([5, *slot]);
                    k.extend(keys[j].as_ref()?);
                }
            }
        }
        Some(k)
    }

    // ---- what runs: live nodes are output nodes and the sources of nodes that run; a live node runs unless it is
    // not an output node, has a key, and the cache holds that key (then its output is reused) ----

    /// The nodes that run and the nodes reused, each in order.
    fn live(&self, needed: &[usize], keys: &[Option<Key>], cache: &[Key]) -> (Vec<usize>, Vec<usize>) {
        let cached: HashSet<&Key> = cache.iter().collect();
        let mut fed = vec![false; self.nodes.len()];
        let (mut runs, mut reused) = (vec![], vec![]);
        for &i in needed.iter().rev() {
            let out = self.is_out(i);
            if !(out || fed[i]) {
                continue;
            }
            if out || !keys[i].as_ref().is_some_and(|k| cached.contains(k)) {
                runs.push(i);
                for &s in &self.edges[i] {
                    fed[s] = true;
                }
            } else {
                reused.push(i);
            }
        }
        runs.reverse();
        reused.reverse();
        (runs, reused)
    }

    fn reuse(&self, cache: &[Key]) -> Vec<usize> {
        let an = self.analyse();
        if !an.errs.is_empty() {
            return vec![];
        }
        let keys = self.keys(&an.order);
        self.live(&an.needed, &keys, cache).1
    }

    // ---- models: a wire from an output that stands for model weights (wmb > 0) is a model the consumer needs ----
    // A model is named [0] ++ its source's key ++ [slot]; a source without a key gives a job-local name [1, source
    // index, slot], which no later job can refer to: such a model is always streamed, and never taken as resident.

    /// The models node i needs, in argument order, each once.
    fn needs(&self, i: usize, keys: &[Option<Key>]) -> Vec<Mdl> {
        let mut out: Vec<Mdl> = vec![];
        for a in &self.nodes[i].args {
            let Arg::Wire { node, slot } = a else { continue };
            let Some(&j) = self.first.get(node) else { continue };
            let mb = self.nodes[j].weight_mb.get(*slot as usize).copied().unwrap_or(0) as u64;
            if mb == 0 {
                continue;
            }
            let k = match &keys[j] {
                None => ModelName::local(j as u32, *slot),
                Some(k) => ModelName::of(k, *slot),
            };
            if !out.iter().any(|m| m.k == k) {
                out.push(Mdl { k, mb, whole: mb });
            }
        }
        out
    }

    // ---- the plan ----

    fn plan(&self, cache: &[Key], resident: &[ModelName], parts: &[(ModelName, u32)], room: Room) -> Answer {
        let (budget, floor) = (room.budget, room.floor);
        let an = self.analyse();
        if !an.errs.is_empty() {
            return Answer::Errors(an.errs);
        }
        let budget = budget as u64;
        let keys = self.keys(&an.order);
        let (runs, reused) = self.live(&an.needed, &keys, cache);
        let is_run: HashSet<usize> = runs.iter().copied().collect();
        let is_reused: HashSet<usize> = reused.iter().copied().collect();

        // the models the needed nodes need, each once
        let mut gm: Vec<Mdl> = vec![];
        for &i in &an.needed {
            for m in self.needs(i, &keys) {
                if !gm.iter().any(|g| g.k == m.k) {
                    gm.push(m);
                }
            }
        }
        // the model names each running node needs, in step order (a step sees the ones after it)
        let run_needs: Vec<Vec<ModelName>> = an
            .order
            .iter()
            .filter(|i| is_run.contains(i))
            .map(|&i| self.needs(i, &keys).into_iter().map(|m| m.k).collect())
            .collect();

        // the resident models this graph still uses, in the engine's order (least recently used first): each name
        // once, and never a job-local name, a part with the MB held of it (no more than the whole); then, if the
        // budget was lowered, evicted (the latest next use first) until they fit
        let mut seen: HashSet<&ModelName> = HashSet::new();
        let mut res: Vec<Mdl> = vec![];
        for k in resident {
            let skip = is_local(k) || seen.contains(k);
            seen.insert(k);
            if !skip && let Some(m) = gm.iter().find(|m| &m.k == k) {
                let mut m = m.clone();
                if let Some((_, mb)) = parts.iter().find(|(p, _)| p == k) {
                    m.mb = m.mb.min(*mb as u64);
                }
                res.push(m);
            }
        }
        let mut over: Vec<ModelName> = vec![];
        for _ in 0..res.len() {
            if budget >= used_mb(&res) {
                break;
            }
            let Some(v) = first_best(&run_needs, &res) else { break };
            remove_key(&mut res, &v.k);
            over.push(v.k);
        }

        // the steps in order: each live node runs (with its memory actions) or is reused
        let mut steps = vec![];
        let mut ran = 0;
        // (host memory left for the copies of the models the job evicts after using them)
        let mut host = Copies {
            left: room.host as u64,
            used: vec![],
        };
        for &i in &an.order {
            if is_run.contains(&i) {
                ran += 1;
                let later = &run_needs[ran..];
                let ns = self.needs(i, &keys);
                let step: Vec<ModelName> = ns.iter().map(|m| m.k.clone()).collect();
                // (the step's own budget: what its node needs beside the weights left out, and while it streams, the
                // window too)
                let base = budget.saturating_sub(room.needs.get(i).copied().unwrap_or(0) as u64);
                let window = room.stream as u64;
                let passes = room.passes.get(i).copied().unwrap_or(1).max(1) as u64;
                let mut mem = MemActions::default();
                // (residents over the step's budget, its node needing more than the others: those it does not need
                // leave, in eviction order, until they fit; a node that would find the card full could not run)
                for _ in 0..res.len() {
                    if used_mb(&res) <= base {
                        break;
                    }
                    let Some(v) = first_best(later, &evictable(&res, &step)) else {
                        break;
                    };
                    remove_key(&mut res, &v.k);
                    host.take(std::slice::from_ref(&v));
                    mem.evict.push(v.k);
                }
                for m in ns.clone() {
                    mem_need(base, passes, &mut host, later, &step, m, &mut res, &mut mem);
                }
                mem_part(
                    base.saturating_sub(window),
                    floor as u64,
                    passes,
                    &mut host,
                    later,
                    &gm,
                    &ns,
                    &mut res,
                    &mut mem,
                );
                if !mem.stream.is_empty() || !mem.part.is_empty() {
                    mem_window(
                        base.saturating_sub(window),
                        window,
                        &mut host,
                        later,
                        &step,
                        &mut res,
                        &mut mem,
                    );
                }
                for k in &step {
                    if !host.used.contains(k) {
                        host.used.push(k.clone());
                    }
                }
                steps.push(Step::Run {
                    node: i,
                    key: keys[i].clone(),
                    mem,
                });
            } else if is_reused.contains(&i) {
                steps.push(Step::Reuse {
                    node: i,
                    key: keys[i].clone(),
                });
            }
        }

        let keep: HashSet<&Key> = an.needed.iter().filter_map(|&i| keys[i].as_ref()).collect();
        let gm_keys: HashSet<&ModelName> = gm.iter().map(|m| &m.k).collect();
        let drop_cache = cache.iter().filter(|k| !keep.contains(k)).cloned().collect();
        let mut drop_models: Vec<ModelName> = resident.iter().filter(|k| !gm_keys.contains(k)).cloned().collect();
        drop_models.extend(over);
        Answer::Plan(Plan {
            steps,
            drop_cache,
            drop_models,
            parts: res
                .iter()
                .filter(|m| m.mb < m.whole)
                .map(|m| (m.k.clone(), m.mb as u32))
                .collect(),
            resident: res.into_iter().map(|m| m.k).collect(),
        })
    }
}

// ---- the memory plan: models resident on the GPU, least recently used first ----

#[derive(Clone, Debug)]
struct Mdl {
    k: ModelName,
    /// MB of it held (resident) or needed (all of it)
    mb: u64,
    /// MB of the whole model (a part holds less)
    whole: u64,
}

/// The host memory left for the copies of the models a job evicts after using them (MB), and the models its steps
/// have used so far: an evicted one comes back from its copy, or with no room for one, from its file.
struct Copies {
    left: u64,
    used: Vec<ModelName>,
}

impl Copies {
    /// MB of copies evicting `vs` takes: those the job has used.
    fn need(&self, vs: &[Mdl]) -> u64 {
        vs.iter().filter(|v| self.used.contains(&v.k)).map(|v| v.mb).sum()
    }

    fn take(&mut self, vs: &[Mdl]) {
        self.left = self.left.saturating_sub(self.need(vs));
    }
}

fn used_mb(xs: &[Mdl]) -> u64 {
    xs.iter().map(|m| m.mb).sum()
}

fn is_local(k: &ModelName) -> bool {
    k.is_local()
}

/// Removes the first model named k.
fn remove_key(xs: &mut Vec<Mdl>, k: &ModelName) {
    if let Some(p) = xs.iter().position(|m| &m.k == k) {
        xs.remove(p);
    }
}

/// The position among the later steps of the first that uses a model, or none.
fn next_use(later: &[Vec<ModelName>], k: &ModelName) -> Option<usize> {
    later.iter().position(|ms| ms.contains(k))
}

/// a is used strictly later than b (never counts as latest).
fn later_than(a: Option<usize>, b: Option<usize>) -> bool {
    match (a, b) {
        (None, None) => false,
        (None, Some(_)) => true,
        (Some(_), None) => false,
        (Some(x), Some(y)) => y < x,
    }
}

/// The eviction victim among cands: the latest next use, the least recently used of equals (the first of them).
fn first_best(later: &[Vec<ModelName>], cands: &[Mdl]) -> Option<Mdl> {
    let (first, rest) = cands.split_first()?;
    let mut best = first;
    let mut bu = next_use(later, &first.k);
    for x in rest {
        let nu = next_use(later, &x.k);
        if later_than(nu, bu) {
            best = x;
            bu = nu;
        }
    }
    Some(best.clone())
}

/// The residents a step may evict: those it does not need.
fn evictable(res: &[Mdl], step: &[ModelName]) -> Vec<Mdl> {
    res.iter().filter(|m| !step.contains(&m.k)).cloned().collect()
}

/// One model a running step needs. A job-local model is streamed; a resident one is kept (and becomes the most
/// recently used, keeping the size it was loaded with, whole or in part); another is loaded if it fits; else, if
/// evicting what this step does not need makes room, and the victims (taken in eviction order until it fits) are no
/// bigger in all than it times the step's `passes` after the first, they are evicted and it is loaded; else it is
/// streamed and nothing is evicted (`mem_part` may then hold it in part). (An eviction costs the victim's reload when a
/// later step or job uses it again. Streaming costs the model's size each pass, and loading costs it once, so a model
/// passed through once evicts nothing: a text encoder run once a prompt streams rather than evict the diffusion model
/// the job samples with next, and the sampler's 12 steps evict the encoder.) The
/// victims the job has used must also fit in `host`, the host memory left for their copies: one with no room for its
/// copy comes back from its file, every job (on a 16 GB machine, a text encoder the magic prompt holds and the sampler
/// would evict). One the job has not used (a text encoder whose prompt was cached) needs no copy.
#[allow(clippy::too_many_arguments)]
fn mem_need(
    budget: u64,
    passes: u64,
    host: &mut Copies,
    later: &[Vec<ModelName>],
    step: &[ModelName],
    m: Mdl,
    res: &mut Vec<Mdl>,
    mem: &mut MemActions,
) {
    let free = budget.saturating_sub(used_mb(res));
    if is_local(&m.k) {
        mem.stream.push(m.k);
    } else if let Some(p) = res.iter().position(|r| r.k == m.k) {
        let kept = res.remove(p);
        mem.keep.push(m.k);
        res.push(kept);
    } else if m.mb <= free {
        mem.load.push(m.k.clone());
        res.push(m);
    } else {
        let mut after = res.clone();
        let mut victims = vec![];
        for _ in 0..res.len() {
            if m.mb <= budget.saturating_sub(used_mb(&after)) {
                break;
            }
            let Some(v) = first_best(later, &evictable(&after, step)) else {
                break;
            };
            remove_key(&mut after, &v.k);
            victims.push(v);
        }
        let fits = m.mb <= budget.saturating_sub(used_mb(&after));
        // (loading moves the model once as well: it saves the passes after the first)
        let worth = used_mb(&victims) <= m.mb * (passes - 1);
        if fits && worth && host.need(&victims) <= host.left {
            *res = after;
            host.take(&victims);
            mem.evict.extend(victims.into_iter().map(|v| v.k));
            mem.load.push(m.k.clone());
            res.push(m);
        } else {
            mem.stream.push(m.k);
        }
    }
}

/// After the actions of a step that streams (or holds a model in part): residents it does not need are evicted, in
/// eviction order, while they exceed `cap` (the step's budget less the window) and the victims stay no bigger in all
/// than the window, so its layers in flight have room.
fn mem_window(
    cap: u64,
    window: u64,
    host: &mut Copies,
    later: &[Vec<ModelName>],
    step: &[ModelName],
    res: &mut Vec<Mdl>,
    mem: &mut MemActions,
) {
    let mut taken = 0;
    for _ in 0..res.len() {
        if used_mb(res) <= cap {
            break;
        }
        let Some(v) = first_best(later, &evictable(res, step)) else {
            break;
        };
        if taken + v.mb > window {
            break;
        }
        taken += v.mb;
        host.take(std::slice::from_ref(&v));
        remove_key(res, &v.k);
        mem.window.push(v.k);
    }
}

/// After a step's models, when it passes through them more than once (a part saves a single pass nothing): its first
/// streamed model that is not job-local is held in part instead, if the room left
/// once the residents no step of the job uses again (this one included) are evicted, less what later steps load
/// (`later_loads`), is at least `floor` MB (and `floor` is not 0), less than the whole model, and no smaller than
/// those residents in all once times the step's `passes`, and with room in `host` for their copies (as for a load):
/// they are evicted (after the step's other evictions) and it takes all that room.
#[allow(clippy::too_many_arguments)]
fn mem_part(
    budget: u64,
    floor: u64,
    passes: u64,
    host: &mut Copies,
    later: &[Vec<ModelName>],
    all: &[Mdl],
    step: &[Mdl],
    res: &mut Vec<Mdl>,
    mem: &mut MemActions,
) {
    let names: Vec<ModelName> = step.iter().map(|m| m.k.clone()).collect();
    let Some(at) = mem.stream.iter().position(|k| !is_local(k)) else {
        return;
    };
    let spare: Vec<Mdl> = evictable(res, &names)
        .into_iter()
        .filter(|r| next_use(later, &r.k).is_none())
        .collect();
    let keep = later_loads(budget, later, all, res, &mem.stream[at]);
    let room = (budget + used_mb(&spare)).saturating_sub(used_mb(res) + keep);
    // (as for a load, the residents evicted no bigger in all than the part times the step's passes, what it saves;
    // and a part of all of it would be a load, which that rule refused)
    let whole = step.iter().find(|m| m.k == mem.stream[at]).map_or(0, |m| m.whole);
    // (a part saves a single pass nothing)
    if floor == 0 || passes < 2 {
        return;
    }
    if room < floor || room >= whole || used_mb(&spare) > room * passes || host.need(&spare) > host.left {
        return;
    }
    host.take(&spare);
    for v in spare {
        remove_key(res, &v.k);
        mem.evict.push(v.k);
    }
    let k = mem.stream.remove(at);
    let whole = step.iter().find(|m| m.k == k).map_or(0, |m| m.whole);
    let mb = budget.saturating_sub(used_mb(res) + keep);
    mem.part.push((k.clone(), mb as u32));
    res.push(Mdl { k, mb, whole });
}

/// The room (MB) a part leaves for the models later steps of the job use and will load: each once, not resident,
/// not job-local, not the model held in part (`part`), and not bigger than the budget (one that is streams anyway).
/// So a part is not evicted later in the job for a small model, as a decoder after the sampler.
fn later_loads(budget: u64, later: &[Vec<ModelName>], all: &[Mdl], res: &[Mdl], part: &ModelName) -> u64 {
    let mut seen: Vec<&ModelName> = vec![];
    for k in later.iter().flatten() {
        if k != part && !is_local(k) && !seen.contains(&k) && !res.iter().any(|r| &r.k == k) {
            seen.push(k);
        }
    }
    seen.iter()
        .filter_map(|k| all.iter().find(|m| &m.k == *k))
        .map(|m| m.whole)
        .filter(|&mb| mb <= budget)
        .sum()
}

#[cfg(test)]
#[path = "laws.rs"]
mod laws;

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(ins: Vec<Spec>, outs: Vec<u32>, output: bool) -> NodeType {
        NodeType {
            inputs: ins,
            outputs: outs,
            output,
            volatile: false,
        }
    }
    fn node(id: u32, ty: u32, args: Vec<Arg>, wmb: Vec<u32>) -> Node {
        Node {
            id,
            ty,
            args,
            weight_mb: wmb,
            output: false,
        }
    }
    fn wire(node: u32) -> Arg {
        Arg::Wire { node, slot: 0 }
    }
    fn req(types: Vec<NodeType>, nodes: Vec<Node>) -> Request {
        Request {
            types,
            nodes,
            cache: vec![],
            resident: vec![],
            parts: vec![],
            budget_mb: 100,
            part_floor_mb: 0,
            need_mb: vec![],
            stream_mb: 0,
            passes: vec![],
            host_mb: u32::MAX,
        }
    }
    /// 0: a model loader (one output, port 0); 1: a step (a model in, an output on port 1); 2: an output node.
    fn types() -> Vec<NodeType> {
        vec![
            ty(vec![Spec::Text], vec![0], false),
            ty(
                vec![
                    Spec::Wire {
                        port: 0,
                        required: true,
                    },
                    Spec::Num { lo: 1, hi: 4 },
                ],
                vec![1],
                false,
            ),
            ty(
                vec![Spec::Wire {
                    port: 1,
                    required: true,
                }],
                vec![],
                true,
            ),
        ]
    }

    fn steps(a: &Answer) -> &[Step] {
        match a {
            Answer::Plan(p) => &p.steps,
            Answer::Errors(e) => panic!("errors: {e:?}"),
        }
    }

    #[test]
    fn a_chain_plans_in_order() {
        let r = req(
            types(),
            vec![
                node(9, 2, vec![wire(5)], vec![]),
                node(5, 1, vec![wire(3), Arg::Num(2)], vec![0]),
                node(3, 0, vec![Arg::Text(7)], vec![40]),
            ],
        );
        let a = plan(&r);
        let s = steps(&a);
        assert_eq!(
            s.iter()
                .map(|s| match s {
                    Step::Run { node, .. } | Step::Reuse { node, .. } => *node,
                })
                .collect::<Vec<_>>(),
            vec![2, 1, 0]
        );
        let Step::Run { mem, .. } = &s[1] else { panic!() };
        assert_eq!(mem.load.len(), 1, "the model is loaded for the step that needs it");
        assert!(check(&r).is_empty());
    }

    /// A run up to a node: the request takes that node as an output node, not every node of its type. In a chain of
    /// two nodes of one type, a run up to the second reuses the first from the cache (it is no output node: only an
    /// output node runs whatever the cache holds), and the second's key is what it is in any other run.
    #[test]
    fn a_run_up_to_a_node_makes_that_node_an_output_not_its_type() {
        let w = |required| Spec::Wire { port: 1, required };
        // 0: a source; 1: a step, which takes a source's or a step's output
        let t = vec![ty(vec![Spec::Text], vec![1], false), ty(vec![w(true)], vec![1], false)];
        let nodes = |upto: Option<u32>| {
            let mut ns = vec![
                node(1, 0, vec![Arg::Text(7)], vec![0]),
                node(2, 1, vec![wire(1)], vec![0]),
                node(3, 1, vec![wire(2)], vec![0]),
            ];
            for n in &mut ns {
                n.output = Some(n.id) == upto;
            }
            ns
        };
        let none = req(t.clone(), nodes(None));
        assert_eq!(check(&none).len(), 1, "no node is an output unless the request says so");
        let mut r = req(t.clone(), nodes(Some(3)));
        let a = plan(&r);
        let key = |s: &Step| match s {
            Step::Run { key, .. } | Step::Reuse { key, .. } => key.clone().unwrap(),
        };
        assert!(
            steps(&a).iter().all(|s| matches!(s, Step::Run { .. })),
            "nothing is cached yet"
        );
        let keys: Vec<Key> = steps(&a).iter().map(key).collect();
        assert_eq!(keys.len(), 3);
        // again, with what that run made: the first step is reused, and only the node run up to runs
        r.cache = keys.clone();
        let again = plan(&r);
        let how: Vec<(usize, bool)> = steps(&again)
            .iter()
            .map(|s| match s {
                Step::Run { node, .. } => (*node, true),
                Step::Reuse { node, .. } => (*node, false),
            })
            .collect();
        assert_eq!(how, vec![(1, false), (2, true)]);
        // a run up to the first step instead needs nothing after it, and its key is the same key
        let mut first = req(t, nodes(Some(2)));
        let a = plan(&first);
        assert_eq!(steps(&a).iter().map(key).collect::<Vec<_>>(), keys[..2]);
        first.cache = keys;
        let a = plan(&first);
        assert!(matches!(
            steps(&a),
            [Step::Reuse { node: 0, .. }, Step::Run { node: 1, .. }]
        ));
    }

    #[test]
    fn errors_name_node_and_input() {
        let r = req(
            types(),
            vec![
                node(9, 2, vec![wire(5)], vec![]),
                node(5, 1, vec![wire(4), Arg::Num(9)], vec![0]),
            ],
        );
        assert_eq!(
            check(&r),
            vec![err(ErrKind::Dangling, 1, Some(0)), err(ErrKind::Range, 1, Some(1))]
        );
        let none = req(types(), vec![node(3, 0, vec![Arg::Text(1)], vec![0])]);
        assert_eq!(
            check(&none),
            vec![GraphError {
                kind: ErrKind::NoOutput,
                node: None,
                input: None
            }]
        );
    }

    #[test]
    fn a_cycle_an_output_is_stuck_on_is_reported() {
        let t = vec![ty(
            vec![Spec::Wire {
                port: 1,
                required: true,
            }],
            vec![1],
            true,
        )];
        let r = req(
            t,
            vec![node(1, 0, vec![wire(2)], vec![]), node(2, 0, vec![wire(1)], vec![])],
        );
        assert_eq!(
            check(&r),
            vec![err(ErrKind::Cycle, 0, None), err(ErrKind::Cycle, 1, None)]
        );
    }

    #[test]
    fn a_cached_output_is_reused() {
        let mut r = req(
            types(),
            vec![
                node(9, 2, vec![wire(5)], vec![]),
                node(5, 1, vec![wire(3), Arg::Num(2)], vec![0]),
                node(3, 0, vec![Arg::Text(7)], vec![40]),
            ],
        );
        let Answer::Plan(p) = plan(&r) else { panic!() };
        let Step::Run { key: Some(k), .. } = &p.steps[1] else {
            panic!()
        };
        r.cache = vec![k.clone()];
        assert_eq!(reuse(&r), vec![1]);
        let a = plan(&r);
        assert!(
            matches!(steps(&a)[0], Step::Reuse { node: 1, .. }),
            "the step is reused, and its loader does not run"
        );
        assert_eq!(steps(&a).len(), 2);
    }

    #[test]
    fn a_full_budget_evicts_the_model_used_latest() {
        // two loaders of 60 MB under a 100 MB budget: the second step evicts the first's model
        let t = vec![
            ty(vec![Spec::Text], vec![0], false),
            ty(
                vec![Spec::Wire {
                    port: 0,
                    required: true,
                }],
                vec![1],
                true,
            ),
        ];
        let mut r = req(
            t,
            vec![
                node(1, 0, vec![Arg::Text(1)], vec![60]),
                node(2, 0, vec![Arg::Text(2)], vec![60]),
                node(3, 1, vec![wire(1)], vec![]),
                node(4, 1, vec![wire(2)], vec![]),
            ],
        );
        r.budget_mb = 100;
        let actions = |r: &Request| -> (usize, usize) {
            let a = plan(r);
            let runs = steps(&a).iter().filter_map(|s| match s {
                Step::Run { mem, .. } => Some((mem.load.len(), mem.evict.len())),
                _ => None,
            });
            runs.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        // (one pass each: the second streams, as loading it would save nothing)
        assert_eq!(actions(&r), (1, 0));
        r.passes = vec![1, 1, 2, 2];
        assert_eq!(actions(&r), (2, 1));
    }
    #[test]
    fn a_model_too_big_is_held_in_part_after_what_the_job_is_done_with() {
        // an encoder of 60 MB used first, then a 150 MB model under a 100 MB budget: the encoder (used by no later
        // step) leaves and the big model is held in part, all 100 MB; with no floor it streams and the encoder stays
        let t = vec![
            ty(vec![Spec::Text], vec![0], false),
            ty(
                vec![Spec::Wire {
                    port: 0,
                    required: true,
                }],
                vec![1],
                true,
            ),
        ];
        let mut r = req(
            t,
            vec![
                node(1, 0, vec![Arg::Text(1)], vec![60]),
                node(2, 0, vec![Arg::Text(2)], vec![150]),
                node(3, 1, vec![wire(1)], vec![]),
                node(4, 1, vec![wire(2)], vec![]),
            ],
        );
        r.part_floor_mb = 10;
        r.passes = vec![1, 1, 1, 2];
        let Answer::Plan(p) = plan(&r) else { panic!("refused") };
        let mems: Vec<&MemActions> = p
            .steps
            .iter()
            .filter_map(|s| if let Step::Run { mem, .. } = s { Some(mem) } else { None })
            .collect();
        let big = mems.iter().find(|m| !m.part.is_empty()).expect("a part");
        assert_eq!(big.part[0].1, 100);
        assert_eq!(big.evict.len(), 1);
        assert_eq!(p.parts.len(), 1);
        assert_eq!(p.resident.len(), 1);
        r.passes = vec![];
        let Answer::Plan(p) = plan(&r) else { panic!("refused") };
        assert!(p.parts.is_empty(), "a single pass gains nothing from a part: {p:?}");
        r.passes = vec![1, 1, 1, 2];
        r.part_floor_mb = 0;
        let Answer::Plan(p) = plan(&r) else { panic!("refused") };
        assert!(p.parts.is_empty() && p.resident.len() == 1, "{p:?}");
    }

    #[test]
    fn a_part_leaves_room_for_a_model_a_later_step_loads() {
        // a 150 MB model under a 100 MB budget, then a 20 MB decoder on its output: the part is 80 MB, so the
        // decoder loads beside it and evicts nothing
        let t = vec![
            ty(vec![Spec::Text], vec![0], false),
            ty(
                vec![Spec::Wire {
                    port: 0,
                    required: true,
                }],
                vec![1],
                false,
            ),
            ty(
                vec![
                    Spec::Wire {
                        port: 1,
                        required: true,
                    },
                    Spec::Wire {
                        port: 0,
                        required: true,
                    },
                ],
                vec![],
                true,
            ),
        ];
        let mut r = req(
            t,
            vec![
                node(1, 0, vec![Arg::Text(1)], vec![150]),
                node(2, 0, vec![Arg::Text(2)], vec![20]),
                node(3, 1, vec![wire(1)], vec![]),
                node(4, 2, vec![wire(3), wire(2)], vec![]),
            ],
        );
        r.part_floor_mb = 10;
        r.passes = vec![1, 1, 2, 1];
        let Answer::Plan(p) = plan(&r) else { panic!("refused") };
        let mems: Vec<&MemActions> = p
            .steps
            .iter()
            .filter_map(|s| if let Step::Run { mem, .. } = s { Some(mem) } else { None })
            .collect();
        let part = mems.iter().find(|m| !m.part.is_empty()).expect("a part");
        assert_eq!(part.part[0].1, 80, "{p:?}");
        assert!(mems.iter().all(|m| m.evict.is_empty()), "{p:?}");
        assert_eq!(p.resident.len(), 2, "{p:?}");
    }
}
