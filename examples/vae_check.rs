//! Checks the VAE decoder against the recorded values: the last latent to a PNG, compared byte for byte.
//! Usage: vae_check <vae checkpoint> <recording dir: lat6.f32, ref.png> <out.png>
//! [prep dir: inv_freq.f32, L128/bplan.u32]
use std::time::Instant;

use pixelago_engine::models::minimax::vae::{Vae, inv_freq, split_tiles};
use pixelago_engine::{DType, Engine, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[2]);
    if let Some(prep) = a.get(4) {
        let p = std::path::Path::new(prep);
        let file = std::fs::read(p.join("inv_freq.f32")).unwrap();
        let ours: Vec<u8> = inv_freq().iter().flat_map(|x| x.to_le_bytes()).collect();
        println!("RoPE frequencies identical: {}", file == ours);
        let (ys, yo) = split_tiles(2048);
        let mut plan = vec![ys.len(), ys.len()];
        plan.extend(&ys);
        plan.extend(&ys);
        plan.extend(&yo);
        plan.extend(&yo);
        let ours: Vec<u8> = plan.iter().flat_map(|x| (*x as u32).to_le_bytes()).collect();
        println!(
            "tile plan identical: {}",
            std::fs::read(p.join("L128/bplan.u32")).unwrap() == ours
        );
    }
    let e = Engine::new(0).unwrap();
    let t0 = Instant::now();
    let vae = Vae::load(&e, &a[1]).unwrap();
    e.weights.ready().unwrap();
    println!("loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let lat = std::fs::read(dir.join("lat6.f32")).unwrap();
    let l = ((lat.len() / 4 / 24) as f64).sqrt() as usize;
    let lat = Tensor::from_bytes(&e.dev, DType::F32, [24, l, l], &lat).unwrap();
    for run in 0..2 {
        let t1 = Instant::now();
        let (rgb, w, h) = vae.decode(&e, &lat).unwrap();
        let t2 = Instant::now();
        pixelago_engine::png::write_rgb(std::path::Path::new(&a[3]), &rgb, w, h).unwrap();
        let t3 = Instant::now();
        let same = std::fs::read(&a[3]).unwrap() == std::fs::read(dir.join("ref.png")).unwrap();
        println!(
            "run {run}: decode {:.0} ms, PNG {:.0} ms; PNG byte-identical to the recorded one: {same}",
            (t2 - t1).as_secs_f64() * 1e3,
            (t3 - t2).as_secs_f64() * 1e3
        );
    }
}
