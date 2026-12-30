//! The graph core's laws, each checked on every request of a seeded random set.
//!
//! Each law is a property every answer must have, written out again from the decisions rather than from the core's
//! code where that matters: the cache key is defined directly (recursively, not along the order), and the memory plan
//! is replayed with its own model names, sizes, starting residents and least-recently-used order. Which nodes are
//! ordered, stuck and needed is the core's analysis; the laws about those pin it down.
//!
//! The requests (`requests`) are MiniMax-like graphs, random graphs over a random catalog, and mutations of both
//! (missing inputs, wrong ports, cycles, dangling wires, repeated ids, unknown types, literals out of range, volatile
//! types, a refused graph against a useful cache), with caches and residents taken from a first plan and random
//! budgets. `generator_reaches_every_case` checks the set still exercises every part of the core.
//!
//! Mutants: `protocol/examples/mutants.rs` plants known bugs in core.rs, one at a time, and requires these tests to catch each.
//!
//! `LAW_REQUESTS=n` sets the requests per seed (default 5,000, four seeds: 20,000 requests).

use std::collections::HashMap;
use std::sync::OnceLock;

use super::{CReq, CSpec, CType, Core};
use crate::graph_core::{Answer, Arg, ErrKind, GraphError, Key, MemActions, ModelName, Node, Step};

// ---- a small seeded generator (splitmix64) ----

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// 0..n
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// lo..=hi
    fn int(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next() % (hi as u64 - lo as u64 + 1)) as u32
    }
    fn chance(&mut self, p: f64) -> bool {
        ((self.next() >> 11) as f64 / (1u64 << 53) as f64) < p
    }
    fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())].clone()
    }
}

// ---- the requests ----

fn wire(node: u32, slot: u32) -> Arg {
    Arg::Wire { node, slot }
}

fn ctype(ins: Vec<CSpec>, outs: Vec<u32>, output: bool, volatile: bool) -> CType {
    CType {
        ins,
        outs,
        output,
        volatile,
    }
}

fn node(id: u32, ty: u32, args: Vec<Arg>, weight_mb: Vec<u32>) -> Node {
    Node {
        id,
        ty,
        args,
        weight_mb,
        output: false,
    }
}

fn rand_catalog(rng: &mut Rng) -> Vec<CType> {
    let ports = rng.int(1, 4);
    (0..rng.int(2, 6))
        .map(|_| {
            let ins = (0..rng.int(0, 3))
                .map(|_| match rng.below(5) {
                    0 | 1 => CSpec::Wire {
                        ty: rng.int(0, ports - 1),
                        req: rng.chance(0.8),
                    },
                    2 => CSpec::Num {
                        lo: rng.int(0, 5),
                        hi: rng.int(5, 10),
                    },
                    3 => CSpec::Text,
                    _ => CSpec::Enum { n: rng.int(1, 3) },
                })
                .collect();
            let outs = (0..rng.int(0, 2)).map(|_| rng.int(0, ports - 1)).collect();
            ctype(ins, outs, rng.chance(0.3), rng.chance(0.15))
        })
        .collect()
}

fn rand_arg(rng: &mut Rng, spec: &CSpec, ids: &[u32], mutate: bool) -> Arg {
    if mutate && rng.chance(0.15) {
        return match rng.below(5) {
            0 => Arg::None,
            1 => Arg::Num(rng.int(0, 12)),
            2 => Arg::Text(1),
            3 => Arg::Enum(rng.int(0, 4)),
            _ => wire(rng.int(0, 12), rng.int(0, 2)),
        };
    }
    match *spec {
        CSpec::Wire { req, .. } => {
            if ids.is_empty() || (!req && rng.chance(0.2)) {
                Arg::None
            } else {
                wire(rng.pick(ids), rng.int(0, 1))
            }
        }
        CSpec::Num { lo, hi } => Arg::Num(rng.int(lo, hi)),
        CSpec::Text => Arg::Text(rng.int(1, 4)),
        CSpec::Enum { n } => Arg::Enum(rng.int(0, n - 1)),
    }
}

fn rand_graph(rng: &mut Rng, types: &[CType], mutate: bool) -> Vec<Node> {
    let n = rng.int(1, 8);
    let mut nodes = vec![];
    let mut ids: Vec<u32> = vec![];
    for _ in 0..n {
        let id = if mutate && rng.chance(0.1) {
            rng.int(1, 12)
        } else {
            ids.len() as u32 + 1
        };
        let unknown = mutate && rng.chance(0.05);
        let ty = rng.below(types.len() + unknown as usize);
        let (ins, outs) = types
            .get(ty)
            .map_or((vec![], vec![]), |t| (t.ins.clone(), t.outs.clone()));
        // wires to earlier nodes mostly, sometimes later ones (which can make cycles)
        let pool: Vec<u32> = if rng.chance(0.85) {
            ids.clone()
        } else {
            (1..=n + 1).collect()
        };
        let mut args: Vec<Arg> = ins.iter().map(|sp| rand_arg(rng, sp, &pool, mutate)).collect();
        // a wrong argument count: one fewer, or one where none is taken
        if mutate && rng.chance(0.05) && args.pop().is_none() {
            args.push(Arg::None);
        }
        let wmb = outs
            .iter()
            .map(|_| {
                let mb = rng.int(1, 30);
                rng.pick(&[0, 0, mb])
            })
            .collect();
        nodes.push(node(id, ty as u32, args, wmb));
        ids.push(id);
    }
    nodes
}

/// Port types: 0 text encoder, 1 diffusion model, 2 VAE, 3 conditioning, 4 latent, 5 image.
fn minimax_types() -> Vec<CType> {
    let w = |ty| CSpec::Wire { ty, req: true };
    let num = |lo, hi| CSpec::Num { lo, hi };
    vec![
        ctype(vec![CSpec::Text, CSpec::Text, CSpec::Text], vec![0, 1, 2], false, false), // load the model
        ctype(vec![w(0), CSpec::Text], vec![3], false, false),                           // encode text
        ctype(vec![num(256, 4096), num(256, 4096)], vec![4], false, false),              // empty latent
        ctype(vec![w(1), w(3), w(4), num(0, u32::MAX)], vec![4], false, false),          // sample
        ctype(vec![w(2), w(4)], vec![5], false, false),                                  // decode
        ctype(vec![w(5), CSpec::Text], vec![], true, false),                             // save image
    ]
}

fn minimax_nodes(seed: u32, prompt: u32) -> Vec<Node> {
    vec![
        node(
            1,
            0,
            vec![Arg::Text(1), Arg::Text(2), Arg::Text(3)],
            vec![23300, 19500, 1600],
        ),
        node(2, 1, vec![wire(1, 0), Arg::Text(prompt)], vec![0]),
        node(3, 2, vec![Arg::Num(2048), Arg::Num(2048)], vec![0]),
        node(4, 3, vec![wire(1, 1), wire(2, 0), wire(3, 0), Arg::Num(seed)], vec![0]),
        node(5, 4, vec![wire(1, 2), wire(4, 0)], vec![0]),
        node(6, 5, vec![wire(5, 0), Arg::Text(11)], vec![]),
    ]
}

/// Memory stress: loaders of three models each, consumers needing one to three of them in a chain to one output.
fn mem_types() -> Vec<CType> {
    let w = |ty, req| CSpec::Wire { ty, req };
    vec![
        ctype(vec![CSpec::Text], vec![0, 0, 0], false, false), // 0 loader: three models
        ctype(vec![w(0, true)], vec![1], false, false),        // 1 uses one model
        ctype(vec![w(0, true), w(0, true), w(1, false)], vec![1], false, false), // 2 uses two
        ctype(
            vec![w(0, true), w(0, true), w(0, true), w(1, false)],
            vec![1],
            false,
            false,
        ), // 3 uses three
        ctype(vec![w(1, true)], vec![], true, false),          // 4 output
        ctype(vec![CSpec::Text], vec![0, 0, 0], false, true),  // 5 volatile loader (no keys)
    ]
}

fn mem_graph(rng: &mut Rng) -> Vec<Node> {
    let mut nodes = vec![];
    let mut models: Vec<(u32, u32)> = vec![];
    for l in 0..rng.int(1, 3) {
        let id = nodes.len() as u32 + 1;
        // sometimes a second loader with the first's key: one model name, other sizes
        let lit = if l > 0 && rng.chance(0.3) { 1 } else { l + 1 };
        let ty = if rng.chance(0.25) { 5 } else { 0 };
        let wmb = (0..3).map(|_| rng.int(1, 20)).collect();
        nodes.push(node(id, ty, vec![Arg::Text(lit)], wmb));
        models.extend((0..3).map(|s| (id, s)));
    }
    let mut prev: Option<u32> = None;
    for _ in 0..rng.int(2, 7) {
        let k = (rng.int(1, 3) as usize).min(models.len());
        // k of the models, without repeats
        let mut pool = models.clone();
        let ms: Vec<(u32, u32)> = (0..k).map(|_| pool.remove(rng.below(pool.len()))).collect();
        let mut args: Vec<Arg> = ms.iter().map(|&(j, s)| wire(j, s)).collect();
        if ms.len() >= 2 {
            args.push(prev.map_or(Arg::None, |p| wire(p, 0)));
        }
        let id = nodes.len() as u32 + 1;
        nodes.push(node(id, ms.len() as u32, args, vec![0]));
        prev = Some(id);
    }
    let id = nodes.len() as u32 + 1;
    nodes.push(node(id, 4, vec![prev.map_or(Arg::None, |p| wire(p, 0))], vec![]));
    nodes
}

/// `count` random requests from `seed`.
fn gen_requests(count: usize, seed: u64) -> Vec<CReq> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| {
            let mem = rng.chance(0.35);
            let (types, nodes) = if mem {
                (mem_types(), mem_graph(&mut rng))
            } else if rng.chance(0.3) {
                let seed = rng.int(0, 3);
                let prompt = rng.int(10, 12);
                let mut nodes = minimax_nodes(seed, prompt);
                if rng.chance(0.5) {
                    let i = rng.below(nodes.len());
                    if !nodes[i].args.is_empty() {
                        let j = rng.below(nodes[i].args.len());
                        let w = wire(rng.int(1, 7), rng.int(0, 2));
                        nodes[i].args[j] = rng.pick(&[Arg::None, w, Arg::Num(5)]);
                    }
                }
                (minimax_types(), nodes)
            } else {
                let types = rand_catalog(&mut rng);
                let mutate = rng.chance(0.5);
                let nodes = rand_graph(&mut rng, &types, mutate);
                (types, nodes)
            };
            let mut nodes = nodes;
            if rng.chance(0.3) {
                // a run up to some nodes: each an output node for this request, whatever its type
                for n in &mut nodes {
                    n.output = rng.chance(0.2);
                }
            }
            let mut budget = if mem {
                rng.int(8, 50)
            } else {
                rng.pick(&[5, 20, 40, 100, 24000, 5000])
            };
            // (the least worth holding in part: never, or a few MB as the budgets here go)
            let floor = if mem {
                rng.pick(&[0, 1, 3, 6])
            } else {
                rng.pick(&[0, 1024])
            };
            // (each node's need beside the weights, often none, and the window a streaming step keeps)
            let needs: Vec<u32> = if rng.chance(0.5) {
                vec![]
            } else {
                nodes
                    .iter()
                    .map(|_| if rng.chance(0.5) { 0 } else { rng.int(0, budget / 2) })
                    .collect()
            };
            // (each node's passes through its models: one, or a sampler's steps)
            let passes: Vec<u32> = if rng.chance(0.3) {
                vec![]
            } else {
                nodes.iter().map(|_| rng.pick(&[0, 1, 2, 2, 12])).collect()
            };
            let stream = if mem {
                rng.pick(&[0, 0, 1, 3, 8])
            } else {
                rng.pick(&[0, 1024])
            };
            // (host memory for evicted models' copies: no limit, none, or a few MB as the budgets here go)
            let host = if rng.chance(0.5) {
                u32::MAX
            } else {
                rng.pick(&[0, 2, 5, 10, 20])
            };
            let (mut cache, mut resident, mut parts) = (vec![], vec![], vec![]);
            if rng.chance(0.6) {
                // a first round: its keys become the cache, its residents the residents
                let first = CReq {
                    types: types.clone(),
                    nodes: nodes.clone(),
                    cache: vec![],
                    resident: vec![],
                    parts: vec![],
                    budget,
                    floor,
                    needs: needs.clone(),
                    stream,
                    passes: passes.clone(),
                    host,
                }
                .plan();
                if let Answer::Plan(p) = first {
                    for s in &p.steps {
                        let (Step::Run { key: Some(k), .. } | Step::Reuse { key: Some(k), .. }) = s else {
                            continue;
                        };
                        if rng.chance(0.7) {
                            cache.push(k.clone());
                        }
                    }
                    resident = p.resident.into_iter().filter(|_| rng.chance(0.8)).collect();
                    parts = p.parts.into_iter().filter(|(k, _)| resident.contains(k)).collect();
                    if let Some((k, mb)) = parts.first().cloned()
                        && rng.chance(0.2)
                    {
                        parts.push((k, mb.saturating_mul(3))); // a part said bigger than its model (the first counts)
                    }
                }
                if rng.chance(0.3) {
                    cache.push(vec![9, 9, 9]);
                }
                if !resident.is_empty() && rng.chance(0.2) {
                    resident.push(resident[0].clone()); // a repeated resident
                }
                if rng.chance(0.3) {
                    // job-local names among the residents (as a model a node of this graph has)
                    for (j, n) in nodes.iter().enumerate() {
                        for (s, &mb) in n.weight_mb.iter().enumerate() {
                            if mb > 0 && rng.chance(0.5) {
                                resident.push(ModelName::from_tokens(vec![1, j as u32, s as u32]));
                            }
                        }
                    }
                }
                if rng.chance(0.5) {
                    // resubmit a changed graph against that cache
                    for n in &mut nodes {
                        for a in &mut n.args {
                            if let Arg::Num(v) = a
                                && rng.chance(0.3)
                            {
                                *v = v.wrapping_add(1);
                            }
                        }
                    }
                }
                budget = rng.pick(&[budget, (budget / 2).max(1)]);
                if rng.chance(0.15) {
                    // refused against a useful cache: an output node's id repeated (a duplicate error)
                    let outs: Vec<Node> = nodes
                        .iter()
                        .filter(|n| n.output || types.get(n.ty as usize).is_some_and(|t| t.output))
                        .cloned()
                        .collect();
                    if !outs.is_empty() {
                        nodes.push(rng.pick(&outs));
                    }
                }
            }
            CReq {
                types,
                nodes,
                cache,
                resident,
                parts,
                budget,
                floor,
                needs,
                stream,
                passes,
                host,
            }
        })
        .collect()
}

/// A case random requests seldom make: of 20 MB, 15 are held by a model the job is done with and 14 are for one it loads
/// later, so a part of the model between them would be 6, which two passes do not make worth evicting 15 for.
fn a_part_not_worth_its_evictions() -> CReq {
    CReq {
        types: mem_types(),
        nodes: vec![
            node(1, 0, vec![Arg::Text(1)], vec![15, 30, 14]),
            node(2, 1, vec![wire(1, 0)], vec![0]),
            node(3, 2, vec![wire(1, 1), wire(1, 1), wire(2, 0)], vec![0]),
            node(4, 2, vec![wire(1, 2), wire(1, 2), wire(3, 0)], vec![0]),
            node(5, 4, vec![wire(4, 0)], vec![]),
        ],
        cache: vec![],
        resident: vec![],
        parts: vec![],
        budget: 20,
        floor: 1,
        needs: vec![],
        stream: 0,
        passes: vec![1, 1, 2, 1, 1],
        host: u32::MAX,
    }
}

/// Another: a model of 11 MB streamed at two passes, as 19 would leave for it, and used by a later step too. No part of it
/// is held, the room being all of it and more: the later step is not another model to leave room for.
fn a_streamed_model_a_later_step_uses() -> CReq {
    CReq {
        types: mem_types(),
        nodes: vec![
            node(1, 0, vec![Arg::Text(1)], vec![17, 11, 19]),
            node(2, 0, vec![Arg::Text(2)], vec![11]),
            node(3, 2, vec![wire(1, 2), wire(1, 0), Arg::None], vec![0]),
            node(4, 2, vec![wire(1, 1), wire(1, 0), wire(3, 0)], vec![0]),
            node(5, 2, vec![wire(2, 0), wire(1, 1), wire(4, 0)], vec![0]),
            node(6, 2, vec![wire(2, 0), wire(1, 0), wire(5, 0)], vec![0]),
            node(7, 4, vec![wire(6, 0)], vec![]),
        ],
        cache: vec![],
        resident: vec![],
        parts: vec![],
        budget: 49,
        floor: 6,
        needs: vec![],
        stream: 0,
        passes: vec![1, 1, 2, 2, 2, 1, 1],
        host: u32::MAX,
    }
}

/// And a third: a node that needs 10 of 40 MB itself sends off a model of 20 the job has used, whose copy leaves 10 of the
/// 30 MB of host memory. So another of 15 cannot leave for the sampler's of 30, which streams.
fn a_copy_that_leaves_no_room_for_the_next() -> CReq {
    CReq {
        types: mem_types(),
        nodes: vec![
            node(1, 0, vec![Arg::Text(1)], vec![20, 15, 30]),
            node(2, 1, vec![wire(1, 0)], vec![0]),
            node(3, 2, vec![wire(1, 1), wire(1, 1), wire(2, 0)], vec![0]),
            node(4, 2, vec![wire(1, 1), wire(1, 1), wire(3, 0)], vec![0]),
            node(5, 2, vec![wire(1, 2), wire(1, 2), wire(4, 0)], vec![0]),
            node(6, 4, vec![wire(5, 0)], vec![]),
        ],
        cache: vec![],
        resident: vec![],
        parts: vec![],
        budget: 40,
        floor: 0,
        needs: vec![0, 0, 0, 10, 0, 0],
        stream: 0,
        passes: vec![1, 1, 1, 1, 12, 1],
        host: 30,
    }
}

fn requests() -> &'static [CReq] {
    static R: OnceLock<Vec<CReq>> = OnceLock::new();
    R.get_or_init(|| {
        let count = std::env::var("LAW_REQUESTS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5000);
        let mut all: Vec<CReq> = (1..=4).flat_map(|seed| gen_requests(count, seed)).collect();
        all.push(a_part_not_worth_its_evictions());
        all.push(a_streamed_model_a_later_step_uses());
        all.push(a_copy_that_leaves_no_room_for_the_next());
        all
    })
}

// ---- reading a request and its answer ----

/// A model and its size, as the replay sees it.
#[derive(Clone, Debug)]
struct M {
    k: ModelName,
    mb: u64,
    /// held in part (a resident the request says is, or one a step held in part)
    part: bool,
}

struct Ctx<'a> {
    r: &'a CReq,
    /// srcs[i]: the nodes node i's wires resolve to (each to the first node with its id), in argument order
    srcs: Vec<Vec<usize>>,
    order: Vec<usize>,
    stuck: Vec<usize>,
    needed: Vec<usize>,
    answer: Answer,
    keys: Vec<Option<Key>>,
}

impl<'a> Ctx<'a> {
    fn new(r: &'a CReq) -> Ctx<'a> {
        let core = Core::new(&r.types, &r.nodes);
        let (order, stuck) = core.kahn();
        let needed = core.analyse().needed;
        let first = |id: u32| r.nodes.iter().position(|n| n.id == id);
        let srcs = r
            .nodes
            .iter()
            .map(|n| {
                n.args
                    .iter()
                    .filter_map(|a| match a {
                        Arg::Wire { node, .. } => first(*node),
                        _ => None,
                    })
                    .collect()
            })
            .collect();
        Ctx {
            r,
            srcs,
            order,
            stuck,
            needed,
            answer: r.plan(),
            keys: direct_keys(r),
        }
    }

    fn n(&self) -> usize {
        self.r.nodes.len()
    }
    fn first_with(&self, id: u32) -> Option<usize> {
        self.r.nodes.iter().position(|n| n.id == id)
    }
    /// An output node: one whose type is an output type, or one the request takes as an output (a run up to it).
    fn is_out(&self, i: usize) -> bool {
        self.r.nodes[i].output || self.r.types.get(self.r.nodes[i].ty as usize).is_some_and(|t| t.output)
    }
    fn steps(&self) -> &[Step] {
        match &self.answer {
            Answer::Plan(p) => &p.steps,
            Answer::Errors(_) => &[],
        }
    }
    fn errs(&self) -> &[GraphError] {
        match &self.answer {
            Answer::Plan(_) => &[],
            Answer::Errors(es) => es,
        }
    }
    fn is_plan(&self) -> bool {
        matches!(self.answer, Answer::Plan(_))
    }
    /// The stuck nodes when an output node is among them; else none.
    fn blocked(&self) -> &[usize] {
        if self.stuck.iter().any(|&i| self.is_out(i)) {
            &self.stuck
        } else {
            &[]
        }
    }
    fn skey(&self, i: usize) -> &Option<Key> {
        &self.keys[i]
    }
}

fn step_node(s: &Step) -> usize {
    match s {
        Step::Run { node, .. } | Step::Reuse { node, .. } => *node,
    }
}

fn step_key(s: &Step) -> &Option<Key> {
    match s {
        Step::Run { key, .. } | Step::Reuse { key, .. } => key,
    }
}

fn runs(s: &Step) -> bool {
    matches!(s, Step::Run { .. })
}

fn all_in(xs: &[usize], ys: &[usize]) -> bool {
    xs.iter().all(|x| ys.contains(x))
}

/// The cache key defined directly: the node's type and argument count, then each argument's tokens ([1, v] number,
/// [2, id] text, [3, i] enum, [4] none, [5, slot] and the source's key for a wire); none for a volatile or unknown
/// type, a wire to no node, a source without a key, or a node on a cycle.
fn direct_keys(r: &CReq) -> Vec<Option<Key>> {
    fn go(r: &CReq, i: usize, memo: &mut HashMap<usize, Option<Key>>, path: &mut Vec<usize>) -> Option<Key> {
        if let Some(k) = memo.get(&i) {
            return k.clone();
        }
        if path.contains(&i) {
            return None;
        }
        path.push(i);
        let k = (|| {
            let n = &r.nodes[i];
            let t = r.types.get(n.ty as usize)?;
            if t.volatile {
                return None;
            }
            let mut k = vec![n.ty, n.args.len() as u32];
            for a in &n.args {
                match *a {
                    Arg::Num(v) => k.extend([1, v]),
                    Arg::Text(v) => k.extend([2, v]),
                    Arg::Enum(v) => k.extend([3, v]),
                    Arg::None => k.push(4),
                    Arg::Wire { node, slot } => {
                        let j = r.nodes.iter().position(|m| m.id == node)?;
                        k.extend([5, slot]);
                        k.extend(go(r, j, memo, path)?);
                    }
                }
            }
            Some(k)
        })();
        path.pop();
        memo.insert(i, k.clone());
        k
    }
    let mut memo = HashMap::new();
    (0..r.nodes.len()).map(|i| go(r, i, &mut memo, &mut vec![])).collect()
}

// ---- the errors, predicted from the decisions ----

impl Ctx<'_> {
    fn e(kind: ErrKind, node: usize, input: Option<usize>) -> GraphError {
        GraphError {
            kind,
            node: Some(node),
            input,
        }
    }

    /// One input's problem: a wire input takes a wire that resolves, from an output that exists and has the input's
    /// port type, or nothing when optional; a number input a number in lo..=hi; a text input a text; an enum input a
    /// choice below n; anything else is the wrong kind, and nothing where something is required is missing.
    fn input_problem(&self, sp: &CSpec, a: &Arg) -> Option<ErrKind> {
        use ErrKind::*;
        match (sp, a) {
            (CSpec::Wire { ty, .. }, Arg::Wire { node, slot }) => {
                let Some(j) = self.first_with(*node) else {
                    return Some(Dangling);
                };
                let port = self
                    .r
                    .types
                    .get(self.r.nodes[j].ty as usize)
                    .and_then(|t| t.outs.get(*slot as usize));
                match port {
                    None => Some(Slot),
                    Some(p) => (p != ty).then_some(Port),
                }
            }
            (CSpec::Wire { req, .. }, Arg::None) => req.then_some(Missing),
            (CSpec::Num { lo, hi }, Arg::Num(v)) => (v < lo || v > hi).then_some(Range),
            (CSpec::Text, Arg::Text(_)) => None,
            (CSpec::Enum { n }, Arg::Enum(e)) => (e >= n).then_some(Range),
            (_, Arg::None) => Some(Missing),
            _ => Some(Kind),
        }
    }

    /// Every error the graph should get: no output node at all; each needed node's problems (a later node with an
    /// earlier node's id, an unknown type, a wrong argument count, or each input's); and, when an output node could
    /// not be ordered, a cycle error for every node that could not be.
    fn predicted_errs(&self) -> Vec<GraphError> {
        let mut es = vec![];
        if !(0..self.n()).any(|i| self.is_out(i)) {
            es.push(GraphError {
                kind: ErrKind::NoOutput,
                node: None,
                input: None,
            });
        }
        for &i in &self.needed {
            let n = &self.r.nodes[i];
            if self.first_with(n.id) != Some(i) {
                es.push(Self::e(ErrKind::Dup, i, None));
            }
            match self.r.types.get(n.ty as usize) {
                None => es.push(Self::e(ErrKind::NoType, i, None)),
                Some(t) if t.ins.len() != n.args.len() => es.push(Self::e(ErrKind::Arity, i, None)),
                Some(t) => {
                    for (k, (sp, a)) in t.ins.iter().zip(&n.args).enumerate() {
                        if let Some(p) = self.input_problem(sp, a) {
                            es.push(Self::e(p, i, Some(k)));
                        }
                    }
                }
            }
        }
        for &i in self.blocked() {
            es.push(Self::e(ErrKind::Cycle, i, None));
        }
        es
    }
}

// ---- the memory plan, replayed ----

fn local(k: &ModelName) -> bool {
    k.is_local()
}
fn has(xs: &[M], k: &ModelName) -> bool {
    xs.iter().any(|m| &m.k == k)
}
fn mb_of(xs: &[M], k: &ModelName) -> u64 {
    xs.iter().find(|m| &m.k == k).map_or(0, |m| m.mb)
}
fn sum(xs: &[M]) -> u64 {
    xs.iter().map(|m| m.mb).sum()
}
/// Without every model named k.
fn rm(xs: &[M], k: &ModelName) -> Vec<M> {
    xs.iter().filter(|m| &m.k != k).cloned().collect()
}
fn names(xs: &[M]) -> Vec<ModelName> {
    xs.iter().map(|m| m.k.clone()).collect()
}
/// The first of each name.
fn first_only(xs: Vec<M>) -> Vec<M> {
    let mut out: Vec<M> = vec![];
    for m in xs {
        if !has(&out, &m.k) {
            out.push(m);
        }
    }
    out
}
/// How many later steps pass before k is next needed (none: never).
fn nxt(later: &[Vec<ModelName>], k: &ModelName) -> Option<usize> {
    later.iter().position(|ns| ns.contains(k))
}
/// a is needed strictly later than b (never is latest of all).
fn later_than(a: Option<usize>, b: Option<usize>) -> bool {
    match (b, a) {
        (Some(_), None) => true,
        (Some(y), Some(x)) => y < x,
        _ => false,
    }
}

/// An eviction of v from res: v resident and not needed by the step; no evictable model needed strictly later; among
/// those needed as late, v the least recently used.
fn evict_ok(later: &[Vec<ModelName>], need: &[ModelName], res: &[M], v: &ModelName) -> bool {
    let vu = nxt(later, v);
    let evictable = || res.iter().filter(|m| !need.contains(&m.k));
    let belady = evictable().all(|m| !later_than(nxt(later, &m.k), vu));
    let lru = res
        .iter()
        .take_while(|m| &m.k != v)
        .all(|m| need.contains(&m.k) || later_than(vu, nxt(later, &m.k)));
    has(res, v) && !need.contains(v) && belady && lru
}

/// The total size of the victims that would make room for `mb` MB in `cur` under `budget`, taken one at a time in
/// eviction order (`evict_ok`, the step needing `need`); none when evicting all it may does not make room.
fn victims_mb(later: &[Vec<ModelName>], need: &[ModelName], cur: &[M], mb: u64, budget: u64) -> Option<u64> {
    victims(later, need, cur, mb, budget).map(|vs| sum(&vs))
}

/// The resident named k in `cur`, if any (as a list, to take from `Copies`).
fn of(cur: &[M], k: &ModelName) -> Vec<M> {
    cur.iter().filter(|m| &m.k == k).take(1).cloned().collect()
}

/// `victims_mb`'s victims.
fn victims(later: &[Vec<ModelName>], need: &[ModelName], cur: &[M], mb: u64, budget: u64) -> Option<Vec<M>> {
    let mut c = cur.to_vec();
    let mut out = vec![];
    while mb + sum(&c) > budget {
        let v = c.iter().find(|m| evict_ok(later, need, &c, &m.k))?.clone();
        c = rm(&c, &v.k);
        out.push(v);
    }
    Some(out)
}

/// The host memory left for the copies of the models the job evicts after using them (MB), and the models the steps
/// run so far used: evicting one of those takes its size.
struct Copies {
    left: u64,
    used: Vec<ModelName>,
}

impl Copies {
    fn need(&self, vs: &[M]) -> u64 {
        vs.iter().filter(|v| self.used.contains(&v.k)).map(|v| v.mb).sum()
    }
    fn take(&mut self, vs: &[M]) {
        self.left = self.left.saturating_sub(self.need(vs));
    }
}

/// One running step's memory actions replayed from `res`, against the step's budget `budget` (the request's less
/// its node's need), the node's `passes` through its models and the window `window`: first, while the residents
/// exceed the budget, those the step does not need evicted in eviction order (each as `evict_ok` says) until they
/// fit or none is left; then its models in argument order, a kept one (resident, needed, not
/// job-local) moving to the most recently used end with the size it was loaded with; a loaded one (not resident,
/// needed, not job-local) taking the next evictions (each as `evict_ok` says) until it fits, no more, and those no
/// bigger in all than it times the passes after the first, then added there; a streamed one (or one held in part) only
/// if job-local, or if no evictions make room for it, or if those that would (in eviction order) are bigger in all than
/// it times the passes after the first; each model
/// kept, loaded, streamed or held in part exactly once; evictions left over only for a part.
///
/// Parts, judged on the step's end against the budget less the window: only for a step of more than one pass (without
/// which there is none, whatever the room); at most one, of a model the step needs, at
/// least `floor` (not 0) and less than the whole, taking all the room but what later steps load (the residents and
/// those then fill that budget), with no resident left that the step may evict and no later step needs, those
/// evicted for it no bigger in all than it times the passes; and with no part, the first shared model streamed held
/// in none only if that room is under `floor` (or the floor is 0), is all of it or more, or times the passes is less
/// than those residents in all.
///
/// The window, after them: only for a step that streams or holds a model in part, residents the step does not need
/// evicted (each as `evict_ok` says) only while the residents exceed the budget less the window, the victims no
/// bigger in all than the window, and stopping only once the residents fit or the next victim would take more.
///
/// Host memory: every eviction of a model an earlier step of the job used takes its size from `host` (the memory
/// left for evicted models' copies); a load's victims and a part's that the job used are no bigger in all than what
/// is left when they are taken, and a shared model streams also when those that would make room for it are bigger
/// than that.
#[allow(clippy::too_many_arguments)]
fn replay_step(
    budget: u64,
    passes: u64,
    host: &mut Copies,
    window: u64,
    floor: u64,
    later: &[Vec<ModelName>],
    gm: &[M],
    ns: &[M],
    mem: &MemActions,
    res: &[M],
) -> (bool, Vec<M>) {
    let need = names(ns);
    let mut ok = true;
    let mut cur = res.to_vec();
    let mut evs = mem.evict.iter();
    // (over the step's budget as it begins: what it does not need leaves first, in eviction order, until they fit)
    while sum(&cur) > budget && cur.iter().any(|m| !need.contains(&m.k)) {
        let Some(v) = evs.next() else {
            ok = false;
            break;
        };
        ok &= evict_ok(later, &need, &cur, v);
        host.take(&of(&cur, v));
        cur = rm(&cur, v);
    }
    for m in ns {
        let k = &m.k;
        if mem.keep.contains(k) {
            ok &= has(&cur, k) && !local(k);
            let (mb, part) = cur.iter().find(|m| &m.k == k).map_or((0, false), |m| (m.mb, m.part));
            cur = rm(&cur, k);
            cur.push(M { k: k.clone(), mb, part });
        } else if mem.load.contains(k) {
            ok &= !has(&cur, k) && !local(k);
            let mut taken = vec![];
            while m.mb + sum(&cur) > budget {
                let Some(v) = evs.next() else {
                    ok = false;
                    break;
                };
                ok &= evict_ok(later, &need, &cur, v);
                taken.extend(of(&cur, v));
                cur = rm(&cur, v);
            }
            ok &= sum(&taken) <= m.mb * (passes - 1) && host.need(&taken) <= host.left;
            host.take(&taken);
            cur.push(M {
                k: k.clone(),
                mb: m.mb,
                part: false,
            });
        } else {
            ok &= !has(&cur, k)
                && (local(k)
                    || victims(later, &need, &cur, m.mb, budget)
                        .is_none_or(|vs| sum(&vs) > m.mb * (passes - 1) || host.need(&vs) > host.left));
        }
    }
    // (evictions left: a part's, of the residents no step needs again)
    let rest: Vec<&ModelName> = evs.collect();
    ok &= rest.is_empty() || !mem.part.is_empty();
    let host_part = host.left;
    let rest_ms: Vec<M> = rest.iter().flat_map(|v| of(&cur, v)).collect();
    for v in &rest {
        host.take(&of(&cur, v));
        ok &= evict_ok(later, &need, &cur, v);
        cur = rm(&cur, v);
    }
    let pbudget = budget.saturating_sub(window);
    // the part, added last (it took the room the step's other models left)
    for (k, mb) in &mem.part {
        let mb = *mb as u64;
        ok &= !has(&cur, k) && !local(k) && floor > 0 && passes > 1 && mb >= floor && mb < mb_of(ns, k);
        cur.push(M {
            k: k.clone(),
            mb,
            part: true,
        });
    }
    let spare: Vec<M> = cur
        .iter()
        .filter(|m| !need.contains(&m.k) && nxt(later, &m.k).is_none())
        .cloned()
        .collect();
    // (what later steps load: the models they name that are not resident after this step, each once, shared, and
    // no bigger than the budget; a part leaves room for them)
    let mut to_load: Vec<&ModelName> = vec![];
    for k in later.iter().flatten() {
        if !local(k) && !has(&cur, k) && !to_load.contains(&k) {
            to_load.push(k);
        }
    }
    let reserve: u64 = to_load.iter().map(|k| mb_of(gm, k)).filter(|&mb| mb <= pbudget).sum();
    let parts_ok = if mem.part.is_empty() {
        match mem.stream.iter().find(|k| !local(k)) {
            None => true,
            Some(k) => {
                // (no room is left for the model itself, should a later step load it)
                let own = Some(mb_of(gm, k)).filter(|&mb| to_load.contains(&k) && mb <= pbudget);
                let room = (pbudget + sum(&spare)).saturating_sub(sum(&cur) + reserve - own.unwrap_or(0));
                floor == 0
                    || passes < 2
                    || room < floor
                    || room >= mb_of(ns, k)
                    || sum(&spare) > room * passes
                    || host.need(&spare) > host_part
            }
        }
    } else {
        let evicted: u64 = rest.iter().map(|v| mb_of(res, v)).sum();
        mem.part.len() == 1
            && sum(&cur) + reserve == pbudget
            && spare.is_empty()
            && evicted <= mem.part[0].1 as u64 * passes
            && host.need(&rest_ms) <= host_part
            && rest
                .last()
                .is_none_or(|v| pbudget < sum(&cur) + reserve + mb_of(res, v))
    };
    let part_names: Vec<ModelName> = mem.part.iter().map(|(k, _)| k.clone()).collect();
    let named = [&mem.keep, &mem.load, &mem.stream, &part_names]
        .iter()
        .all(|ks| ks.iter().all(|k| need.contains(k)));
    let count = |ks: &[ModelName], k: &ModelName| ks.iter().filter(|x| *x == k).count();
    let once = ns.iter().all(|m| {
        count(&mem.keep, &m.k) + count(&mem.load, &m.k) + count(&mem.stream, &m.k) + count(&part_names, &m.k) == 1
    });
    let locals = ns.iter().all(|m| !local(&m.k) || mem.stream.contains(&m.k));
    // the window
    let streams = !mem.stream.is_empty() || !mem.part.is_empty();
    ok &= mem.window.is_empty() || streams;
    let mut taken = 0;
    for v in &mem.window {
        ok &= sum(&cur) > pbudget && evict_ok(later, &need, &cur, v);
        taken += mb_of(&cur, v);
        host.take(&of(&cur, v));
        cur = rm(&cur, v);
    }
    ok &= taken <= window;
    if streams && sum(&cur) > pbudget {
        let next = cur.iter().find(|m| evict_ok(later, &need, &cur, &m.k));
        ok &= next.is_none_or(|n| taken + n.mb > window);
    }
    // (the residents fit the step's budget, or are all the step's own)
    let fits = sum(&cur) <= budget || cur.iter().all(|m| need.contains(&m.k));
    (ok && parts_ok && named && once && locals && fits, cur)
}

impl Ctx<'_> {
    /// The models node i needs: each wire from an output standing for model weights (MB > 0), named [0] ++ the
    /// source's key ++ [slot], or job-local [1, source index, slot] for a source without a key; first occurrences.
    fn mneeds(&self, i: usize) -> Vec<M> {
        let mut out = vec![];
        for a in &self.r.nodes[i].args {
            let Arg::Wire { node, slot } = *a else { continue };
            let Some(j) = self.first_with(node) else { continue };
            let mb = self.r.nodes[j].weight_mb.get(slot as usize).copied().unwrap_or(0) as u64;
            if mb == 0 {
                continue;
            }
            let k = match self.skey(j) {
                None => vec![1, j as u32, slot],
                Some(k) => [&[0][..], &k[..], &[slot][..]].concat(),
            };
            // (written out here, not with ModelName's own constructors: the law says what a name is)
            out.push(M {
                k: ModelName::from_tokens(k),
                mb,
                part: false,
            });
        }
        first_only(out)
    }

    /// The models each running step among ss needs, in step order.
    fn mlater(&self, ss: &[Step]) -> Vec<Vec<ModelName>> {
        ss.iter()
            .filter(|s| runs(s))
            .map(|s| names(&self.mneeds(step_node(s))))
            .collect()
    }
}

// ---- the laws ----

impl Ctx<'_> {
    // which nodes are checked: the ones an output node depends on (decision 9)

    /// Every source of a needed node is needed. (Else a node an output depends on could fail at run time, or run with
    /// an input nobody validated.)
    fn needed_closed(&self) -> bool {
        self.needed.iter().all(|&i| all_in(&self.srcs[i], &self.needed))
    }

    /// Every needed node is an output node, a source of a needed node, or, when an output node is stuck on a cycle, a
    /// source of a stuck node. (Else a half-built branch no output uses would be checked and block a run.)
    fn needed_minimal(&self) -> bool {
        let feeds = |cs: &[usize], i: usize| cs.iter().any(|&c| self.srcs[c].contains(&i));
        self.needed
            .iter()
            .all(|&i| self.is_out(i) || feeds(&self.needed, i) || feeds(self.blocked(), i))
    }

    /// When an output node is stuck on a cycle, every ordered source of a stuck node is needed, so its problems are
    /// reported with the cycle (decision 12: fixing the cycle should not reveal a second round of problems).
    fn blocked_feeders_checked(&self) -> bool {
        self.blocked().iter().all(|&b| {
            self.srcs[b]
                .iter()
                .filter(|s| self.order.contains(s))
                .all(|s| self.needed.contains(s))
        })
    }

    /// The checked nodes are the needed ones and, when an output node is stuck on a cycle, the stuck ones: every
    /// error names one of them (or no node), and a host's own problems count on exactly these. (Else a half-built
    /// branch no output uses would block a run, or a problem on a node that runs would not.)
    fn checked_are_needed_or_blocked(&self) -> bool {
        let checked = self.r.checked();
        let mut want: Vec<usize> = self.needed.iter().chain(self.blocked()).copied().collect();
        want.sort_unstable();
        want.dedup();
        checked == want && self.errs().iter().all(|e| e.node.is_none_or(|i| checked.contains(&i)))
    }

    /// Every needed node is ordered (so no node on a cycle, or after one, is needed).
    fn needed_ordered(&self) -> bool {
        all_in(&self.needed, &self.order)
    }

    /// Every output node that could be ordered is needed. (Else it would silently produce nothing.)
    fn outputs_needed(&self) -> bool {
        self.order.iter().all(|&i| !self.is_out(i) || self.needed.contains(&i))
    }

    // the order

    /// Every node is either ordered or stuck, exactly once, and nothing else is in either list.
    fn order_partition(&self) -> bool {
        let count = |xs: &[usize], i: usize| xs.iter().filter(|&&x| x == i).count();
        (0..self.n()).all(|i| count(&self.order, i) + count(&self.stuck, i) == 1)
            && self.order.iter().chain(&self.stuck).all(|&i| i < self.n())
    }

    /// In the order, every node's sources come before it.
    fn order_topological(&self) -> bool {
        self.order
            .iter()
            .enumerate()
            .all(|(p, &i)| all_in(&self.srcs[i], &self.order[..p]))
    }

    /// Every stuck node has a source that is also stuck, so the stuck nodes contain a cycle (and an acyclic graph has
    /// none).
    fn stuck_waits(&self) -> bool {
        self.stuck
            .iter()
            .all(|&i| self.srcs[i].iter().any(|s| self.stuck.contains(s)))
    }

    // errors (decisions 5, 6, 9)

    /// The errors are exactly the predicted ones, nothing else, and nothing for a node no output depends on.
    fn errors_exact(&self) -> bool {
        let p = self.predicted_errs();
        self.errs().iter().all(|e| p.contains(e)) && p.iter().all(|e| self.errs().contains(e))
    }

    /// The core answers a plan exactly when no error is predicted.
    fn plan_iff_valid(&self) -> bool {
        self.is_plan() == self.predicted_errs().is_empty()
    }

    // checking alone

    /// Checking without planning finds exactly the errors the planner reports, in the same order, and none when it
    /// plans. (A frontend marks the problems the engine would reject the graph for, no more and no fewer.)
    fn check_agrees(&self) -> bool {
        self.r.check() == self.errs()
    }

    /// Reuse alone names exactly the nodes the plan takes from the cache, in step order, and none when the planner
    /// refuses the request. (A frontend marks nodes "cached" before Run from this.)
    fn reuse_agrees(&self) -> bool {
        let reused: Vec<usize> = self.steps().iter().filter(|s| !runs(s)).map(step_node).collect();
        self.r.reuse() == reused
    }

    // the steps

    /// Every source of a node that runs appears in an earlier step.
    fn steps_in_order(&self) -> bool {
        let ss = self.steps();
        ss.iter().enumerate().all(|(p, s)| {
            let seen: Vec<usize> = ss[..p].iter().map(step_node).collect();
            !runs(s) || all_in(&self.srcs[step_node(s)], &seen)
        })
    }

    /// No node appears in two steps.
    fn steps_once(&self) -> bool {
        let is: Vec<usize> = self.steps().iter().map(step_node).collect();
        is.iter().enumerate().all(|(p, i)| !is[p + 1..].contains(i))
    }

    /// Every step's node is an output node or a source of a node that runs after it. (Else work nothing uses, such as
    /// a node behind a cached one, would cost a model run.)
    fn steps_only_live(&self) -> bool {
        let ss = self.steps();
        ss.iter().enumerate().all(|(p, s)| {
            let i = step_node(s);
            self.is_out(i)
                || ss[p + 1..]
                    .iter()
                    .any(|t| runs(t) && self.srcs[step_node(t)].contains(&i))
        })
    }

    /// With a plan, every output node runs (decision 1: resubmitting saves again).
    fn outputs_run(&self) -> bool {
        let ran: Vec<usize> = self.steps().iter().filter(|s| runs(s)).map(step_node).collect();
        !self.is_plan() || (0..self.n()).all(|i| !self.is_out(i) || ran.contains(&i))
    }

    /// A step runs exactly when its node is an output node, has no cache key, or the cache does not hold its key;
    /// otherwise its output is reused (decision 1).
    fn run_rule(&self) -> bool {
        self.steps().iter().all(|s| {
            let i = step_node(s);
            let cached = self.skey(i).as_ref().is_some_and(|k| self.r.cache.contains(k));
            runs(s) == (self.is_out(i) || !cached)
        })
    }

    /// Each step carries its node's cache key as defined directly.
    fn keys_direct(&self) -> bool {
        self.steps().iter().all(|s| step_key(s) == self.skey(step_node(s)))
    }

    // the cache (decision 2)

    /// The cache entries the plan drops are exactly the cached keys no needed node has, in cache order.
    fn cache_latest_job(&self) -> bool {
        let Answer::Plan(p) = &self.answer else { return true };
        let keep: Vec<&Key> = self.needed.iter().filter_map(|&i| self.skey(i).as_ref()).collect();
        let want: Vec<Key> = self.r.cache.iter().filter(|k| !keep.contains(k)).cloned().collect();
        p.drop_cache == want
    }

    // the models (decisions 3 and 10, and residents over a lowered budget)

    /// Replaying the plan from the residents the job starts with (the request's, each once, those a needed node uses,
    /// none with a job-local name): the dropped models were resident and include every one no needed node uses, and
    /// a used one is dropped only while the residents exceed the budget, as an eviction; the residents fit after the
    /// drops; each step is as `replay_step` says, against the budget less its node's need and the host memory the
    /// job's evictions so far have left; the plan's final residents are the replay's, in order (least recently used
    /// first).
    fn memory_plan(&self) -> bool {
        self.replay_plan().0
    }

    /// `memory_plan`'s replay: whether it holds, whether some step streamed a shared model that evictions would
    /// have made room for, those being bigger in all than it times its node's passes after the first, and whether one streamed for
    /// want of host memory for their copies (for `generator_reaches_every_case`).
    fn replay_plan(&self) -> (bool, bool, bool) {
        let Answer::Plan(p) = &self.answer else {
            return (true, false, false);
        };
        let (mut rather, mut short) = (false, false);
        let budget = self.r.budget as u64;
        let need_of = |i: usize| self.r.needs.get(i).copied().unwrap_or(0) as u64;
        let passes_of = |i: usize| self.r.passes.get(i).copied().unwrap_or(1).max(1) as u64;
        let gm = first_only(self.needed.iter().flat_map(|&i| self.mneeds(i)).collect());
        let mut cur: Vec<M> = vec![];
        let mut seen: Vec<&ModelName> = vec![];
        for k in &self.r.resident {
            let skip = local(k) || seen.contains(&k);
            seen.push(k);
            if !skip && let Some(m) = gm.iter().find(|m| &m.k == k) {
                // (a part: the MB the request says are held, the first it names, no more than the whole)
                let held = self.r.parts.iter().find(|(p, _)| p == k).map(|(_, mb)| *mb as u64);
                cur.push(M {
                    k: k.clone(),
                    mb: held.map_or(m.mb, |h| h.min(m.mb)),
                    part: held.is_some_and(|h| h < m.mb),
                });
            }
        }
        let mut ok = true;
        let mut host = Copies {
            left: self.r.host as u64,
            used: vec![],
        };
        let all_later = self.mlater(&p.steps);
        for d in &p.drop_models {
            ok &= !has(&cur, d) || (budget < sum(&cur) && evict_ok(&all_later, &[], &cur, d));
            cur = rm(&cur, d);
        }
        ok &= sum(&cur) <= budget;
        for (at, s) in p.steps.iter().enumerate() {
            if let Step::Run { node, mem, .. } = s {
                let later = self.mlater(&p.steps[at + 1..]);
                let base = budget.saturating_sub(need_of(*node));
                let ns = self.mneeds(*node);
                let passes = passes_of(*node);
                rather |= mem.stream.iter().any(|k| {
                    !local(k)
                        && victims_mb(&later, &names(&ns), &cur, mb_of(&ns, k), base)
                            .is_some_and(|t| t > mb_of(&ns, k) * (passes - 1))
                });
                short |= mem.stream.iter().any(|k| {
                    !local(k)
                        && victims(&later, &names(&ns), &cur, mb_of(&ns, k), base)
                            .is_some_and(|vs| sum(&vs) <= mb_of(&ns, k) * (passes - 1) && host.need(&vs) > host.left)
                });
                let (o, next) = replay_step(
                    base,
                    passes,
                    &mut host,
                    self.r.stream as u64,
                    self.r.floor as u64,
                    &later,
                    &gm,
                    &self.mneeds(*node),
                    mem,
                    &cur,
                );
                ok &= o;
                cur = next;
                for k in names(&ns) {
                    if !host.used.contains(&k) {
                        host.used.push(k);
                    }
                }
            }
        }
        let used = names(&gm);
        let dropped_resident = p.drop_models.iter().all(|k| self.r.resident.contains(k));
        let unused_dropped = self
            .r
            .resident
            .iter()
            .filter(|k| !used.contains(k))
            .all(|k| p.drop_models.contains(k));
        // the final residents held in part: those held for less than their whole, each with the MB held, in order
        let parts: Vec<(ModelName, u32)> = cur
            .iter()
            .filter(|m| m.part)
            .map(|m| (m.k.clone(), m.mb as u32))
            .collect();
        (
            ok && dropped_resident && unused_dropped && names(&cur) == p.resident && parts == p.parts,
            rather,
            short,
        )
    }
}

// ---- running them ----

fn holds(name: &str, law: impl Fn(&Ctx) -> bool) {
    let rs = requests();
    let failing: Vec<usize> = (0..rs.len()).filter(|&i| !law(&Ctx::new(&rs[i]))).collect();
    if let Some(&i) = failing.first() {
        panic!(
            "law {name} fails on {} of {} requests; the first (request {i}):\n{:#?}\nanswer: {:#?}",
            failing.len(),
            rs.len(),
            rs[i],
            rs[i].plan()
        );
    }
}

macro_rules! laws {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                holds(stringify!($name), |c| c.$name());
            }
        )*
    };
}

laws!(
    needed_closed,
    needed_minimal,
    blocked_feeders_checked,
    checked_are_needed_or_blocked,
    needed_ordered,
    outputs_needed,
    order_partition,
    order_topological,
    stuck_waits,
    errors_exact,
    plan_iff_valid,
    check_agrees,
    reuse_agrees,
    steps_in_order,
    steps_once,
    steps_only_live,
    outputs_run,
    run_rule,
    keys_direct,
    cache_latest_job,
    memory_plan,
);

/// The requests reach every part of the core: plans and refusals, each kind of error, reuse, and each memory action,
/// including drops over a lowered budget. A generator that stopped reaching one would let its laws pass vacuously.
#[test]
fn generator_reaches_every_case() {
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut hit = |what: &'static str| *seen.entry(what).or_default() += 1;
    for r in requests() {
        match r.plan() {
            Answer::Errors(es) => {
                hit("refused");
                for e in es {
                    hit(match e.kind {
                        ErrKind::NoOutput => "no output",
                        ErrKind::NoType => "no type",
                        ErrKind::Dup => "dup",
                        ErrKind::Arity => "arity",
                        ErrKind::Dangling => "dangling",
                        ErrKind::Slot => "slot",
                        ErrKind::Port => "port",
                        ErrKind::Missing => "missing",
                        ErrKind::Kind => "kind",
                        ErrKind::Range => "range",
                        ErrKind::Cycle => "cycle",
                    });
                }
            }
            Answer::Plan(p) => {
                hit("plan");
                let (_, rather, short) = Ctx::new(r).replay_plan();
                if rather {
                    hit("stream rather than evict more");
                }
                if short {
                    hit("stream for want of host memory");
                }
                if !p.drop_cache.is_empty() {
                    hit("drop cache");
                }
                if p.drop_models.iter().any(|k| p.steps.iter().any(|s| uses(s, k))) {
                    hit("drop a used model");
                }
                for s in &p.steps {
                    match s {
                        Step::Reuse { .. } => hit("reuse"),
                        Step::Run { mem, .. } => {
                            for (what, ks) in [
                                ("evict", &mem.evict),
                                ("load", &mem.load),
                                ("keep", &mem.keep),
                                ("stream", &mem.stream),
                            ] {
                                if !ks.is_empty() {
                                    hit(what);
                                }
                            }
                            if mem.stream.iter().any(|k| !local(k)) {
                                hit("stream a shared model");
                            }
                            if !mem.part.is_empty() {
                                hit("part");
                                if !mem.evict.is_empty() {
                                    hit("evict for a part");
                                }
                            }
                            if mem.keep.iter().any(|k| p.parts.iter().any(|(q, _)| q == k)) {
                                hit("keep a part");
                            }
                            if !mem.window.is_empty() {
                                hit("window");
                            }
                            if r.needs.iter().any(|&n| n > 0) && !mem.load.is_empty() {
                                hit("load beside a need");
                            }
                        }
                    }
                }
            }
        }
    }
    let missing: Vec<&str> = [
        "refused",
        "no output",
        "no type",
        "dup",
        "arity",
        "dangling",
        "slot",
        "port",
        "missing",
        "kind",
        "range",
        "cycle",
        "plan",
        "drop cache",
        "drop a used model",
        "reuse",
        "evict",
        "load",
        "keep",
        "stream",
        "stream a shared model",
        "part",
        "evict for a part",
        "keep a part",
        "window",
        "load beside a need",
        "stream rather than evict more",
        "stream for want of host memory",
    ]
    .into_iter()
    .filter(|w| !seen.contains_key(w))
    .collect();
    assert!(missing.is_empty(), "no request reaches: {missing:?} (seen: {seen:?})");
}

fn uses(s: &Step, k: &ModelName) -> bool {
    match s {
        Step::Run { mem, .. } => {
            mem.load.contains(k)
                || mem.keep.contains(k)
                || mem.stream.contains(k)
                || mem.part.iter().any(|(p, _)| p == k)
        }
        Step::Reuse { .. } => false,
    }
}
