//! A frontend's live check, as the frontends run it: the shared request (graph_core::check_request) through the
//! core's check (graph_core::check), its errors in words (graph_core::check_problems). The problems are those the
//! engine reported for the same graphs when they were submitted.

use pixelago_engine::graph::{check_problems, check_request};
use pixelago_engine::nodes::catalog;
use pixelago_engine::server;
use pixelago_protocol::graph_core::Answer;
use pixelago_protocol::{Graph, Problem};
use serde_json::json;

/// The problems the check finds in `g`, compared without their codes (`p`).
fn check(g: serde_json::Value) -> Vec<Problem> {
    coded(g).into_iter().map(|p| Problem { code: None, ..p }).collect()
}

fn coded(g: serde_json::Value) -> Vec<Problem> {
    let cat = server::catalog(&catalog());
    let g: Graph = serde_json::from_value(g).unwrap();
    // every model file here is a MOSS-Image one (as the engine reads it from the header)
    let (g, resolved) = pixelago_protocol::graph_core::resolve(&cat, &g, &|folder, _| {
        Some(Ok(if folder == "vae" { "FLUX.2" } else { "MOSS-Image" }.into()))
    });
    let (req, mut read) = check_request(&cat, &g);
    read.splice(0..0, resolved);
    let Some(req) = req else { return read };
    let a = Answer::Errors(pixelago_engine::graph::check(&req));
    check_problems(&cat, &g, &req, read, &a)
}

/// A problem as these tests compare it: where it is and what it says (each kind's code is tested beside the core).
fn p(node: Option<u32>, input: Option<&str>, message: &str) -> Problem {
    Problem {
        node,
        input: input.map(str::to_string),
        message: message.into(),
        code: None,
    }
}

#[test]
fn the_check_finds_what_the_engine_rejects() {
    // a valid graph: nothing
    let moss = json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "t"}},
        {"id": 11, "type": "LoadDiffusionModel", "inputs": {"file": "d"}},
        {"id": 12, "type": "LoadVAE", "inputs": {"file": "v"}},
        {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "a fox"}},
        {"id": 3, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "blurry"}},
        {"id": 4, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
        {"id": 5, "type": "Sample", "inputs": {"diffusion_model": [11, 0], "positive": [2, 0], "negative": [3, 0], "latent": [4, 0], "seed": 42, "sampler": "euler"}},
        {"id": 6, "type": "Decode", "inputs": {"vae": [12, 0], "latent": [5, 0]}},
        {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": "x"}}
    ]});
    assert_eq!(check(moss.clone()), vec![]);
    // an input the type does not have: found reading the graph
    let mut bogus = moss.clone();
    bogus["nodes"][8]["inputs"]["zzz"] = json!(1);
    assert_eq!(
        check(bogus),
        vec![p(Some(7), Some("zzz"), "this node has no zzz input")]
    );
    // the engine's answer to this graph, word for word, in its order
    let bad = json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "EmptyLatent", "inputs": {"width": 99999, "height": 1024}},
        {"id": 8, "type": "LoadDiffusionModel", "inputs": {"file": "d"}},
        {"id": 2, "type": "Sample", "inputs": {"diffusion_model": [8, 0], "latent": [1, 0], "seed": 1, "steps": 25, "cfg": 250, "skip_layer_guidance": 1, "sampler": "nope", "scheduler": "simple"}},
        {"id": 3, "type": "Nonsense", "inputs": {}},
        {"id": 4, "type": "Decode", "inputs": {"vae": [9, 0], "latent": [2, 0]}},
        {"id": 5, "type": "SaveImage", "inputs": {"image": [4, 0], "filename_prefix": "x"}},
        {"id": 6, "type": "Decode", "inputs": {"vae": [7, 0], "latent": [7, 0]}},
        {"id": 7, "type": "Decode", "inputs": {"vae": [6, 0], "latent": [6, 0]}}
    ]});
    assert_eq!(
        check(bad),
        vec![
            p(Some(1), Some("width"), "a number outside its range"),
            p(
                Some(2),
                Some("positive"),
                "a required input is missing (no wire or value)"
            ),
            p(
                Some(2),
                Some("sampler"),
                "not one of its choices (euler, heun, dpmpp_2m, uni_pc, uni_pc_bh2, er_sde, res_multistep, euler_ancestral)"
            ),
            p(Some(4), Some("vae"), "a wire from a node that is not in the workflow"),
        ]
    );
    // a branch no output uses, still being built (an input its type does not have, a file not chosen, a loader whose
    // file is no model): it stops nothing, as the core's own check of those nodes would not
    let mut side = moss.clone();
    let nodes = side["nodes"].as_array_mut().unwrap();
    nodes.push(json!({"id": 20, "type": "LoadImage", "inputs": {"image": ""}}));
    nodes.push(json!({"id": 21, "type": "EncodeText", "inputs": {"prompt": "later", "zzz": 1}}));
    nodes.push(json!({"id": 22, "type": "LoadImage", "inputs": {"image": "../outside.png"}}));
    assert_eq!(check(side.clone()), vec![]);
    // the same nodes once an output depends on them: each problem counts
    side["nodes"][8]["inputs"]["image"] = json!([20, 0]);
    assert_eq!(check(side), vec![p(Some(20), Some("image"), "choose a file")]);
    // and with no output node at all, every problem is said (nothing would run: all of them are to be fixed)
    let none = json!({"pixelago": 1, "nodes": [
        {"id": 21, "type": "EncodeText", "inputs": {"prompt": "later", "zzz": 1}}
    ]});
    assert_eq!(
        check(none),
        vec![
            p(Some(21), Some("zzz"), "this node has no zzz input"),
            p(None, None, "the workflow has no output node (add a Save image)"),
        ]
    );
    // a graph from a newer format: only that
    let mut newer = moss;
    newer["pixelago"] = json!(9);
    assert_eq!(check(newer).len(), 1);
}

/// Resolves a graph whose files' families are named by the file ("moss-*", "klein-*", "klein4-*" (its text encoder
/// "klein4-te" is Qwen3 4B), "qwen4-*", "zimage-*", "minimax-*" (its VAE too); a VAE "ae*" is FLUX.1's, any other FLUX.2's), and checks it: the
/// resolved types by node id, and the problems.
fn resolve_and_check(g: serde_json::Value) -> (Vec<(u32, String)>, Vec<Problem>) {
    let cat = server::catalog(&catalog());
    let g: Graph = serde_json::from_value(g).unwrap();
    let fam = |folder: &str, file: &str| {
        Some(Ok(match (folder, file) {
            ("vae", f) if f.starts_with("ae") => "FLUX.1",
            (_, f) if f.starts_with("ideogram") => "Ideogram 4.6",
            (_, f) if f.starts_with("minimax") => "MiniMax-H3",
            ("vae", _) => "FLUX.2",
            (_, "klein4-te") => "Qwen3 4B",
            (_, f) if f.starts_with("qwen4") => "Qwen3 4B",
            (_, f) if f.starts_with("zimage") => "Z-Image",
            (_, f) if f.starts_with("klein4") => "FLUX.2 Klein 4B",
            (_, f) if f.starts_with("klein") => "FLUX.2 Klein",
            _ => "MOSS-Image",
        }
        .into()))
    };
    let (g, resolved) = pixelago_protocol::graph_core::resolve(&cat, &g, &fam);
    let kinds = g.nodes.iter().map(|n| (n.id, n.kind.clone())).collect();
    let (req, mut read) = check_request(&cat, &g);
    read.splice(0..0, resolved);
    let Some(req) = req else { return (kinds, read) };
    let a = Answer::Errors(pixelago_engine::graph::check(&req));
    let problems = check_problems(&cat, &g, &req, read, &a);
    (
        kinds,
        problems.into_iter().map(|p| Problem { code: None, ..p }).collect(),
    )
}

/// A latent that only the magic prompt takes, for its shape, is of the magic prompt's model.
#[test]
fn a_latent_only_the_magic_prompt_takes_has_its_family() {
    let (kinds, problems) = resolve_and_check(json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "ideogram-te"}},
        {"id": 4, "type": "EmptyLatent", "inputs": {"width": 832, "height": 1216}},
        {"id": 3, "type": "IdeogramMagicPrompt", "inputs": {"text_encoder": [1, 0], "lora": "loras/x", "prompt": "a poster", "seed": 1, "max_tokens": 100, "latent": [4, 0]}},
        {"id": 10, "type": "ShowText", "inputs": {"text": [3, 0]}}
    ]}));
    assert_eq!(problems, vec![]);
    assert!(kinds.contains(&(4, "EmptyLatent·Ideogram 4.6".into())), "{kinds:?}");
}

/// An edit graph: text encoder `te`, diffusion model `dm`, an image, Encode edit for both prompts.
fn edit_graph(te: &str, dm: &str) -> serde_json::Value {
    json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": te}},
        {"id": 11, "type": "LoadDiffusionModel", "inputs": {"file": dm}},
        {"id": 12, "type": "LoadVAE", "inputs": {"file": "v"}},
        {"id": 13, "type": "LoadImage", "inputs": {"image": "a.png"}},
        {"id": 2, "type": "EncodeEdit", "inputs": {"text_encoder": [1, 0], "vae": [12, 0], "image": [13, 0], "prompt": "make it night"}},
        {"id": 3, "type": "EncodeEdit", "inputs": {"text_encoder": [1, 0], "vae": [12, 0], "image": [13, 0], "prompt": ""}},
        {"id": 4, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
        {"id": 5, "type": "Sample", "inputs": {"diffusion_model": [11, 0], "positive": [2, 0], "negative": [3, 0], "latent": [4, 0], "seed": 42, "steps": 4, "cfg": 100}},
        {"id": 6, "type": "Decode", "inputs": {"vae": [12, 0], "latent": [5, 0]}},
        {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": "x"}}
    ]})
}

#[test]
fn encode_edit_is_its_text_encoders_familys() {
    for (fam, te, dm) in [
        ("FLUX.2 Klein", "klein-te", "klein-dit"),
        ("MOSS-Image", "moss-te", "moss-dit"),
    ] {
        let (kinds, problems) = resolve_and_check(edit_graph(te, dm));
        assert_eq!(problems, vec![], "{fam}");
        let kind = |id: u32| kinds.iter().find(|k| k.0 == id).unwrap().1.clone();
        assert_eq!(kind(2), format!("EncodeEdit·{fam}"));
        assert_eq!(kind(3), format!("EncodeEdit·{fam}"));
        assert_eq!(kind(5), format!("Sample·{fam}"));
    }
    // a MOSS-Image text encoder's edit feeding a FLUX.2 Klein sampler: refused once, on the text encoder,
    // naming what would fit (the wrong-type wires it makes are not said again)
    let (kinds, problems) = resolve_and_check(edit_graph("moss-te", "klein-dit"));
    assert_eq!(kinds.iter().find(|k| k.0 == 2).unwrap().1, "EncodeEdit·MOSS-Image");
    assert_eq!(
        problems,
        vec![p(
            Some(1),
            Some("file"),
            "a MOSS-Image text encoder, but the diffusion model is FLUX.2 Klein's and takes a FLUX.2 Klein text encoder: choose one, or a MOSS-Image diffusion model"
        )]
    );
}

#[test]
fn empty_latent_takes_an_image_for_the_families_that_edit() {
    // Klein's and MOSS-Image's Empty latent take an image wired (its size); MiniMax-H3's does not (its own sizes)
    for (te, dm, ok) in [("klein-te", "klein-dit", true), ("moss-te", "moss-dit", true)] {
        let mut g = edit_graph(te, dm);
        g["nodes"][6]["inputs"]["image"] = json!([13, 0]);
        let (_, problems) = resolve_and_check(g);
        assert_eq!(problems.is_empty(), ok, "{te}: {problems:?}");
    }
    let cat = server::catalog(&catalog());
    let hint = |kind: &str, input: &str| {
        cat.iter()
            .find(|t| t.name == kind)
            .and_then(|t| t.inputs.iter().find(|i| i.name == input))
            .map(|i| i.ui.unused_when.clone())
    };
    assert_eq!(hint("EmptyLatent·FLUX.2 Klein", "width"), Some(Some("image".into())));
    assert_eq!(hint("EmptyLatent·MiniMax-H3", "width"), Some(None));
    assert_eq!(
        hint("EmptyLatent·MiniMax-H3", "image"),
        None,
        "MiniMax-H3's Empty latent has no image input"
    );
}

#[test]
fn encode_image_is_its_vaes_familys() {
    // a picture encoded by the FLUX.2 VAE feeds a Klein or MOSS-Image sampler's latent
    for (te, dm) in [("klein-te", "klein-dit"), ("moss-te", "moss-dit")] {
        let mut g = edit_graph(te, dm);
        let nodes = g["nodes"].as_array_mut().unwrap();
        nodes.push(json!({"id": 20, "type": "EncodeImage", "inputs": {"vae": [12, 0], "image": [13, 0]}}));
        nodes[7]["inputs"]["latent"] = json!([20, 0]);
        nodes[7]["inputs"]["denoise"] = json!(60);
        let (kinds, problems) = resolve_and_check(g);
        assert_eq!(problems, vec![], "{te}");
        assert_eq!(kinds.iter().find(|k| k.0 == 20).unwrap().1, "EncodeImage·FLUX.2");
    }
    let cat = server::catalog(&catalog());
    let denoise = cat
        .iter()
        .find(|t| t.name == "Sample·FLUX.2 Klein")
        .unwrap()
        .inputs
        .iter()
        .find(|i| i.name == "denoise")
        .unwrap()
        .clone();
    assert_eq!(
        (denoise.ui.default.clone(), denoise.ui.decimals),
        (Some(pixelago_protocol::Input::Num(100)), 2)
    );
    assert!(
        cat.iter().all(|t| t.name != "EncodeImage·MiniMax-H3"),
        "MiniMax-H3 has no VAE encoder"
    );
}

#[test]
fn klein_4b_is_its_own_family() {
    // each size's files make a whole graph of its own types
    // (Klein 4B's text encoder is Qwen3 4B, a family of its own that Z-Image shares)
    for (te, dm, te_fam, fam) in [
        ("klein4-te", "klein4-dit", "Qwen3 4B", "FLUX.2 Klein 4B"),
        ("klein-te", "klein-dit", "FLUX.2 Klein", "FLUX.2 Klein"),
    ] {
        let (kinds, problems) = resolve_and_check(edit_graph(te, dm));
        assert_eq!(problems, vec![], "{fam}");
        let kind = |id: u32| kinds.iter().find(|k| k.0 == id).unwrap().1.clone();
        assert_eq!(
            (kind(1), kind(2), kind(5)),
            (
                format!("LoadTextEncoder·{te_fam}"),
                format!("EncodeEdit·{fam}"),
                format!("Sample·{fam}")
            )
        );
    }
    // Klein 9B's text encoder (Qwen3 8B) with the 4B model: refused before anything runs
    let (_, problems) = resolve_and_check(edit_graph("klein-te", "klein4-dit"));
    assert_eq!(
        problems,
        vec![p(
            Some(1),
            Some("file"),
            "a FLUX.2 Klein text encoder, but the diffusion model is FLUX.2 Klein 4B's and takes a Qwen3 4B text encoder: choose one, or a FLUX.2 Klein diffusion model"
        )]
    );
}

/// A text to image graph: text encoder `te`, diffusion model `dm`, VAE `vae`; `latent`: Empty latent's inputs.
fn t2i_graph(te: &str, dm: &str, vae: &str) -> serde_json::Value {
    json!({"pixelago": 1, "nodes": [
        {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": te}},
        {"id": 11, "type": "LoadDiffusionModel", "inputs": {"file": dm}},
        {"id": 12, "type": "LoadVAE", "inputs": {"file": vae}},
        {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "a lighthouse"}},
        {"id": 3, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": ""}},
        {"id": 4, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
        {"id": 5, "type": "Sample", "inputs": {"diffusion_model": [11, 0], "positive": [2, 0], "negative": [3, 0], "latent": [4, 0], "seed": 42}},
        {"id": 6, "type": "Decode", "inputs": {"vae": [12, 0], "latent": [5, 0]}},
        {"id": 7, "type": "SaveImage", "inputs": {"image": [6, 0], "filename_prefix": "x"}}
    ]})
}

#[test]
fn z_image_shares_qwen3_4b_with_klein_4b() {
    // the same text encoder file serves both: Encode text takes the family of the Sample it feeds
    for (dm, vae, fam, latent) in [
        ("zimage-turbo", "ae", "Z-Image", "FLUX.1"),
        ("klein4-dit", "v", "FLUX.2 Klein 4B", "FLUX.2"),
    ] {
        let (kinds, problems) = resolve_and_check(t2i_graph("qwen4-te", dm, vae));
        assert_eq!(problems, vec![], "{fam}");
        let kind = |id: u32| kinds.iter().find(|k| k.0 == id).unwrap().1.clone();
        assert_eq!(
            [kind(1), kind(2), kind(3), kind(4), kind(5), kind(12), kind(6)],
            [
                "LoadTextEncoder·Qwen3 4B".to_string(),
                format!("EncodeText·{fam}"),
                format!("EncodeText·{fam}"),
                format!("EmptyLatent·{fam}"),
                format!("Sample·{fam}"),
                format!("LoadVAE·{latent}"),
                format!("Decode·{latent}")
            ],
        );
    }
    // Z-Image's Sample: Turbo's settings by default (8 steps, CFG 1, res_multistep, simple)
    let cat = server::catalog(&catalog());
    let sample = cat.iter().find(|t| t.name == "Sample·Z-Image").unwrap();
    let default = |n: &str| sample.inputs.iter().find(|i| i.name == n).unwrap().ui.default.clone();
    let choice = |n: &str| {
        let i = sample.inputs.iter().find(|i| i.name == n).unwrap();
        let Some(pixelago_protocol::Input::Num(k)) = i.ui.default else {
            panic!("{n}: no default")
        };
        i.ui.choices[k as usize].clone()
    };
    assert_eq!(
        (default("steps"), default("cfg")),
        (
            Some(pixelago_protocol::Input::Num(8)),
            Some(pixelago_protocol::Input::Num(100))
        )
    );
    assert_eq!(
        (choice("sampler"), choice("scheduler")),
        ("res_multistep".to_string(), "simple".to_string())
    );
    // Klein 9B's text encoder (Qwen3 8B) with Z-Image: refused before anything runs
    let (_, problems) = resolve_and_check(t2i_graph("klein-te", "zimage-turbo", "ae"));
    assert_eq!(
        problems,
        vec![p(
            Some(1),
            Some("file"),
            "a FLUX.2 Klein text encoder, but the diffusion model is Z-Image's and takes a Qwen3 4B text encoder: choose one"
        )]
    );
    // FLUX.2's VAE with Z-Image's latents: refused on the VAE (Klein 4B, which shares the text encoder, would take it)
    let (_, problems) = resolve_and_check(t2i_graph("qwen4-te", "zimage-turbo", "v"));
    assert_eq!(
        problems,
        vec![p(
            Some(12),
            Some("file"),
            "a FLUX.2 VAE, but the diffusion model is Z-Image's and takes a FLUX.1 VAE: choose one, or a FLUX.2 Klein 4B \
             diffusion model"
        )]
    );
    // image to image: Encode image with FLUX.1's VAE into Z-Image's Sample
    let mut g = t2i_graph("qwen4-te", "zimage-turbo", "ae");
    let nodes = g["nodes"].as_array_mut().unwrap();
    nodes.push(json!({"id": 13, "type": "LoadImage", "inputs": {"image": "a.png"}}));
    nodes.push(json!({"id": 20, "type": "EncodeImage", "inputs": {"vae": [12, 0], "image": [13, 0]}}));
    nodes[6]["inputs"]["latent"] = json!([20, 0]);
    nodes[6]["inputs"]["denoise"] = json!(60);
    let (kinds, problems) = resolve_and_check(g);
    assert_eq!(problems, vec![]);
    assert_eq!(kinds.iter().find(|k| k.0 == 20).unwrap().1, "EncodeImage·FLUX.1");
}

#[test]
fn a_lora_takes_the_family_of_its_model() {
    // a LoRA between the diffusion model and Sample: Z-Image's, FLUX.2 Klein 4B's
    for (dm, vae, fam) in [
        ("zimage-turbo", "ae", "Z-Image"),
        ("klein4-dit", "v", "FLUX.2 Klein 4B"),
    ] {
        let mut g = t2i_graph("qwen4-te", dm, vae);
        let nodes = g["nodes"].as_array_mut().unwrap();
        nodes.push(json!({"id": 30, "type": "Lora", "inputs": {"diffusion_model": [11, 0], "lora": "loras/x.safetensors", "strength": 100}}));
        nodes[6]["inputs"]["diffusion_model"] = json!([30, 0]);
        let (kinds, problems) = resolve_and_check(g);
        assert_eq!(problems, vec![], "{fam}");
        let kind = |id: u32| kinds.iter().find(|k| k.0 == id).unwrap().1.clone();
        assert_eq!((kind(30), kind(5)), (format!("Lora·{fam}"), format!("Sample·{fam}")));
    }
}

#[test]
fn an_attention_node_takes_the_family_of_its_model() {
    // an Attention node between the diffusion model and Sample, for each family it serves; its choice by name, a
    // missing one its default (the first: int8)
    for (te, dm, vae, fam) in [
        ("qwen4-te", "zimage-turbo", "ae", "Z-Image"),
        ("qwen4-te", "klein4-dit", "v", "FLUX.2 Klein 4B"),
        ("moss-te", "moss-dit", "v", "MOSS-Image"),
    ] {
        for choice in [Some("FP16 (standard)"), None] {
            let mut g = t2i_graph(te, dm, vae);
            let nodes = g["nodes"].as_array_mut().unwrap();
            let mut inputs = json!({"diffusion_model": [11, 0]});
            if let Some(c) = choice {
                inputs["attention"] = json!(c);
            }
            nodes.push(json!({"id": 30, "type": "Attention", "inputs": inputs}));
            nodes[6]["inputs"]["diffusion_model"] = json!([30, 0]);
            let (kinds, problems) = resolve_and_check(g);
            assert_eq!(problems, vec![], "{fam}");
            let kind = |id: u32| kinds.iter().find(|k| k.0 == id).unwrap().1.clone();
            assert_eq!(
                (kind(30), kind(5)),
                (format!("Attention·{fam}"), format!("Sample·{fam}"))
            );
        }
    }
    use pixelago_engine::ops::AttnMode;
    assert_eq!(
        (0..4).map(pixelago_engine::nodes::attention_mode).collect::<Vec<_>>(),
        vec![Some(AttnMode::Int8), Some(AttnMode::Int8Qk), Some(AttnMode::Fp16), None]
    );
}

#[test]
fn another_familys_part_in_a_workflow_is_said_once_on_its_loader() {
    // MiniMax-H3's text encoder in a MOSS-Image workflow: on the text encoder, not on the two prompts' wires (a
    // MiniMax-H3 diffusion model is not offered: FLUX.2's VAE would not fit it)
    let (_, problems) = resolve_and_check(t2i_graph("minimax-te", "moss-dit", "v"));
    assert_eq!(
        problems,
        vec![p(
            Some(1),
            Some("file"),
            "a MiniMax-H3 text encoder, but the diffusion model is MOSS-Image's and takes a MOSS-Image text encoder: \
             choose one"
        )]
    );
    // MiniMax-H3's VAE in it: on the VAE (MOSS-Image takes FLUX.2's, as FLUX.2 Klein does)
    let (_, problems) = resolve_and_check(t2i_graph("moss-te", "moss-dit", "minimax-vae"));
    assert_eq!(
        problems,
        vec![p(
            Some(12),
            Some("file"),
            "a MiniMax-H3 VAE, but the diffusion model is MOSS-Image's and takes a FLUX.2 VAE: choose one"
        )]
    );
    // all three MiniMax-H3's: only the negative prompt's wire, which MiniMax-H3's Sample does not take
    let (_, problems) = resolve_and_check(t2i_graph("minimax-te", "minimax-dit", "minimax-vae"));
    assert_eq!(
        problems,
        vec![p(
            Some(5),
            Some("negative"),
            "this node has no negative input with MiniMax-H3 models: delete the wire into it"
        )]
    );
}
