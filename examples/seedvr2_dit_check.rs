//! SeedVR2's diffusion model against a recording: the recorded call (the noise and
//! the condition at sigma 1) run through the model, each traced stage and the denoised latent (x - sigma * out) against
//! the recording's, as relative L2, and the time of a forward.
//! Usage: seedvr2_dit_check <dit file> <recording dir> [park]
//! With SEEDVR2_ALSO=<another recording dir> (the same call recorded another way, e.g. in F32), each stage against that
//! recording too.
use std::time::Instant;

use pixelago_engine::models::seedvr2::{Cond, dit::Dit};
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor};

fn read(dir: &str, name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape: Vec<usize> = serde_json::from_value(m["tensors"].get(name)?.clone()).unwrap();
    let v = std::fs::read(format!("{dir}/{name}.f32"))
        .ok()?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Some((v, shape))
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = a[2].clone();
    let res = if a.get(3).map(String::as_str) == Some("park") {
        Residency::Park
    } else {
        Residency::Load
    };
    let e = Engine::new(0).unwrap();
    let t = Instant::now();
    let dit = Dit::load_as(&e, &a[1], res).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let (x, xs) = read(&dir, "call0_x").unwrap();
    let (c, cs) = read(&dir, "condition").unwrap();
    let xt = Tensor::from_f32(&e.dev, [xs[0], xs[1], xs[2]], &x).unwrap();
    let ct = Cond {
        cond: Tensor::from_f32(&e.dev, [cs[0], cs[1], cs[2]], &c).unwrap(),
        text: dit.text(false),
    };
    let also = std::env::var("SEEDVR2_ALSO").ok();
    let mut trace = |name: &str, t: &Tensor| {
        if let Some((want, _)) = read(&dir, &format!("call0_{name}")) {
            let got = t.to_f32()?;
            let other = also
                .as_ref()
                .and_then(|o| read(o, &format!("call0_{name}")))
                .map(|(o, _)| {
                    format!(
                        ", {:.2e} from the other, which is {:.2e} from it",
                        rel_l2(&got, &o),
                        rel_l2(&o, &want)
                    )
                })
                .unwrap_or_default();
            println!("  {name:12} rel L2 {:.2e}{other}", rel_l2(&got, &want));
        }
        Ok(())
    };
    let v = dit
        .forward_traced(&e, &xt, 1.0, &ct, &mut trace)
        .unwrap()
        .to_f32()
        .unwrap();
    let den: Vec<f32> = x.iter().zip(&v).map(|(x, v)| x - v).collect();
    let (want, _) = read(&dir, "call0_out").unwrap();
    println!("denoised: rel L2 {:.2e} from the recording", rel_l2(&den, &want));
    if let Some((o, _)) = std::env::var("SEEDVR2_ALSO").ok().and_then(|o| read(&o, "call0_out")) {
        println!(
            "          {:.2e} from the other, which is {:.2e} from it",
            rel_l2(&den, &o),
            rel_l2(&o, &want)
        );
    }
    let t = Instant::now();
    dit.forward(&e, &xt, 1.0, &ct).unwrap().to_f32().unwrap();
    println!("a forward: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
}
