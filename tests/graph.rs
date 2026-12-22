//! The graph core on the engine's catalog: MiniMax and MOSS graphs plan, resubmitted graphs reuse, errors name the node
//! and input.

use pixelago_engine::graph::*;

fn minimax_types() -> Vec<NodeType> {
    use Spec::*;
    let w = |port| Wire { port, required: true };
    vec![
        NodeType {
            inputs: vec![Text, Text, Text],
            outputs: vec![0, 1, 2],
            output: false,
            volatile: false,
        },
        NodeType {
            inputs: vec![w(0), Text],
            outputs: vec![3],
            output: false,
            volatile: false,
        },
        NodeType {
            inputs: vec![Num { lo: 256, hi: 4096 }, Num { lo: 256, hi: 4096 }],
            outputs: vec![4],
            output: false,
            volatile: false,
        },
        NodeType {
            inputs: vec![
                w(1),
                w(3),
                w(4),
                Num {
                    lo: 0,
                    hi: u32::MAX as i64 - 1,
                },
            ],
            outputs: vec![4],
            output: false,
            volatile: false,
        },
        NodeType {
            inputs: vec![w(2), w(4)],
            outputs: vec![5],
            output: false,
            volatile: false,
        },
        NodeType {
            inputs: vec![w(5), Text],
            outputs: vec![],
            output: true,
            volatile: false,
        },
    ]
}

fn minimax_nodes(seed: u32) -> Vec<Node> {
    use Arg::*;
    let wire = |node, slot| Wire { node, slot };
    vec![
        Node {
            id: 1,
            ty: 0,
            args: vec![Text(1), Text(2), Text(3)],
            weight_mb: vec![23300, 19500, 1600],
            output: false,
        },
        Node {
            id: 2,
            ty: 1,
            args: vec![wire(1, 0), Text(10)],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 3,
            ty: 2,
            args: vec![Num(2048), Num(2048)],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 4,
            ty: 3,
            args: vec![wire(1, 1), wire(2, 0), wire(3, 0), Num(seed)],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 5,
            ty: 4,
            args: vec![wire(1, 2), wire(4, 0)],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 6,
            ty: 5,
            args: vec![wire(5, 0), Text(11)],
            weight_mb: vec![],
            output: false,
        },
    ]
}

#[test]
fn plan_then_resubmit() {
    let req = Request {
        types: minimax_types(),
        nodes: minimax_nodes(7),
        cache: vec![],
        resident: vec![],
        parts: vec![],
        part_floor_mb: 0,
        need_mb: vec![],
        stream_mb: 0,
        // (the executor's: Sample, the fourth node, passes through the DiT once a step)
        passes: vec![1, 1, 1, 20, 1, 1],
        host_mb: u32::MAX,
        budget_mb: 24000,
    };
    let Answer::Plan(p) = plan(&req) else {
        panic!("expected a plan")
    };
    assert_eq!(p.steps.len(), 6);
    assert!(p.steps.iter().all(|s| matches!(s, Step::Run { .. })));
    let Step::Run { mem, .. } = &p.steps[3] else {
        unreachable!()
    };
    assert_eq!(
        (mem.evict.len(), mem.load.len()),
        (1, 1),
        "Sample swaps the text encoder for the DiT"
    );
    // resubmit unchanged: only the output node runs, Decode's image is reused
    let keys: Vec<Key> = p
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Run { key, .. } | Step::Reuse { key, .. } => key.clone(),
        })
        .collect();
    let again = Request {
        cache: keys,
        resident: p.resident.clone(),
        parts: p.parts.clone(),
        part_floor_mb: 0,
        need_mb: vec![],
        stream_mb: 0,
        passes: vec![],
        host_mb: u32::MAX,
        ..req.clone()
    };
    let Answer::Plan(p2) = plan(&again) else {
        panic!("expected a plan")
    };
    assert!(
        matches!(
            p2.steps.as_slice(),
            [Step::Reuse { node: 4, .. }, Step::Run { node: 5, .. }]
        ),
        "{:?}",
        p2.steps
    );
    // a new seed reruns Sample, Decode and Save and drops their old entries
    let seeded = Request {
        nodes: minimax_nodes(8),
        ..again
    };
    let Answer::Plan(p3) = plan(&seeded) else {
        panic!("expected a plan")
    };
    let runs: Vec<usize> = p3
        .steps
        .iter()
        .filter_map(|s| {
            if let Step::Run { node, .. } = s {
                Some(*node)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(runs, vec![3, 4, 5]);
    assert_eq!(p3.drop_cache.len(), 3);
}

#[test]
fn errors_name_node_and_input() {
    let mut nodes = minimax_nodes(7);
    nodes[5].args[1] = Arg::None;
    nodes[2].args[0] = Arg::Num(5000);
    let req = Request {
        types: minimax_types(),
        nodes,
        cache: vec![],
        resident: vec![],
        parts: vec![],
        part_floor_mb: 0,
        need_mb: vec![],
        stream_mb: 0,
        passes: vec![],
        host_mb: u32::MAX,
        budget_mb: 24000,
    };
    let Answer::Errors(es) = plan(&req) else {
        panic!("expected errors")
    };
    assert_eq!(
        es,
        vec![
            GraphError {
                kind: ErrKind::Range,
                node: Some(2),
                input: Some(0)
            },
            GraphError {
                kind: ErrKind::Missing,
                node: Some(5),
                input: Some(1)
            },
        ]
    );
    // disconnecting Sample's latent leaves Empty Latent unused: its bad width is no longer reported (decision 9)
    let mut nodes = minimax_nodes(7);
    nodes[3].args[2] = Arg::None;
    nodes[2].args[0] = Arg::Num(5000);
    let req = Request { nodes, ..req };
    let Answer::Errors(es) = plan(&req) else {
        panic!("expected errors")
    };
    assert_eq!(
        es,
        vec![GraphError {
            kind: ErrKind::Missing,
            node: Some(3),
            input: Some(2)
        }]
    );
}

/// A MOSS-Image graph over the engine's own catalog (nodes::catalog), its loaders resolved (as graph_core::resolve
/// leaves them): load the text encoder, encode both prompts, sample, decode, save; the diffusion model and VAE
/// loaders last.
fn moss_nodes(kinds: &[pixelago_engine::nodes::Kind]) -> Vec<Node> {
    use Arg::*;
    let ty = |name: &str| kinds.iter().position(|k| k.name == name).unwrap() as u32;
    let wire = |node, slot| Wire { node, slot };
    vec![
        Node {
            id: 1,
            ty: ty("LoadTextEncoder·MOSS-Image"),
            args: vec![Text(1)],
            weight_mb: vec![8000],
            output: false,
        },
        Node {
            id: 2,
            ty: ty("EncodeText·MOSS-Image"),
            args: vec![wire(1, 0), Text(10), None],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 3,
            ty: ty("EncodeText·MOSS-Image"),
            args: vec![wire(1, 0), Text(11), None],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 4,
            ty: ty("EmptyLatent·MOSS-Image"),
            args: vec![Num(1024), Num(1024), None],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 5,
            ty: ty("Sample·MOSS-Image"),
            args: vec![
                wire(11, 0),
                wire(2, 0),
                wire(3, 0),
                wire(4, 0),
                Num(42),
                Num(25),
                Num(250),
                Enum(1),
                Enum(0),
                Enum(0),
                Num(100),
            ],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 6,
            ty: ty("Decode·FLUX.2"),
            args: vec![wire(12, 0), wire(5, 0)],
            weight_mb: vec![0],
            output: false,
        },
        Node {
            id: 7,
            ty: ty("SaveImage"),
            args: vec![wire(6, 0), Text(12), Enum(0)],
            weight_mb: vec![],
            output: false,
        },
        Node {
            id: 11,
            ty: ty("LoadDiffusionModel·MOSS-Image"),
            args: vec![Text(2)],
            weight_mb: vec![6000],
            output: false,
        },
        Node {
            id: 12,
            ty: ty("LoadVAE·FLUX.2"),
            args: vec![Text(3)],
            weight_mb: vec![120],
            output: false,
        },
    ]
}

#[test]
fn moss_graph_plans_and_ports_are_checked() {
    let kinds = pixelago_engine::nodes::catalog();
    let types: Vec<NodeType> = kinds.iter().map(|k| k.node_type()).collect();
    let req = Request {
        types: types.clone(),
        nodes: moss_nodes(&kinds),
        cache: vec![],
        resident: vec![],
        parts: vec![],
        part_floor_mb: 0,
        need_mb: vec![],
        stream_mb: 0,
        passes: vec![],
        host_mb: u32::MAX,
        budget_mb: 24000,
    };
    let Answer::Plan(p) = plan(&req) else {
        panic!("expected a plan")
    };
    assert_eq!(p.steps.len(), 9, "every node runs");
    // the negative prompt is optional: without it the graph still plans, and its encoder does not run
    let mut nodes = moss_nodes(&kinds);
    nodes[4].args[2] = Arg::None;
    let req2 = Request { nodes, ..req.clone() };
    let Answer::Plan(p) = plan(&req2) else {
        panic!("expected a plan without the negative prompt")
    };
    assert_eq!(p.steps.len(), 8, "the unused encoder is left out");
    // a MiniMax text encoder wired into a MOSS encoder is a port error, found by the core
    let mut nodes = moss_nodes(&kinds);
    let mm = kinds
        .iter()
        .position(|k| k.name == "LoadTextEncoder·MiniMax-H3")
        .unwrap() as u32;
    nodes.push(Node {
        id: 8,
        ty: mm,
        args: vec![Arg::Text(1)],
        weight_mb: vec![1],
        output: false,
    });
    nodes[1].args[0] = Arg::Wire { node: 8, slot: 0 };
    let req3 = Request { nodes, ..req.clone() };
    let Answer::Errors(es) = plan(&req3) else {
        panic!("expected a port error")
    };
    assert_eq!(
        es,
        vec![GraphError {
            kind: ErrKind::Port,
            node: Some(1),
            input: Some(0)
        }]
    );
    // a LoRA node between the loader and the sampler plans too
    let mut nodes = moss_nodes(&kinds);
    let lt = kinds.iter().position(|k| k.name == "Lora·MOSS-Image").unwrap() as u32;
    nodes.push(Node {
        id: 9,
        ty: lt,
        args: vec![Arg::Wire { node: 11, slot: 0 }, Arg::Text(13), Arg::Num(1100)],
        weight_mb: vec![6200],
        output: false,
    });
    nodes[4].args[0] = Arg::Wire { node: 9, slot: 0 };
    let req5 = Request { nodes, ..req.clone() };
    let Answer::Plan(p) = plan(&req5) else {
        panic!("expected a plan with the LoRA")
    };
    assert_eq!(p.steps.len(), 10);
    // the skip-layer switch takes 0 or 1 only
    let mut nodes = moss_nodes(&kinds);
    nodes[4].args[7] = Arg::Enum(2);
    let req4 = Request { nodes, ..req };
    let Answer::Errors(es) = plan(&req4) else {
        panic!("expected a range error")
    };
    assert_eq!(
        es,
        vec![GraphError {
            kind: ErrKind::Range,
            node: Some(4),
            input: Some(7)
        }]
    );
}
