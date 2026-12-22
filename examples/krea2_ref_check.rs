//! Krea 2's style reference, part by part, against the recorded values: the
//! Wan 2.1 VAE's encoding of each picture as the recording scaled it (its reference latent), and that latent as the
//! model takes it; the pictures scaled for the vision tower from their files, their patches, and the tower's stages.
//! Usage: krea2_ref_check <vae file> <ref dir> [<text encoder file> <tokenizer.json>]
use pixelago_engine::models::qwen3::te::TextEncoder;
use pixelago_engine::models::qwen3::vision::{self, Vision};
use pixelago_engine::models::wan::vae::Vae;
use pixelago_engine::weights::Residency;
use pixelago_engine::{Engine, Tensor};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "sizes differ");
    let (mut n, mut d) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        n += (*g as f64 - *w as f64).powi(2);
        d += (*w as f64).powi(2);
    }
    (n / d).sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let e = Engine::new(0).unwrap();
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap()).unwrap();
    let shape = |name: &str| -> Vec<usize> {
        m["tensors"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect()
    };
    let vae = Vae::load(&e, &a[1], false).unwrap();
    for i in 0..m["pictures"].as_array().unwrap().len() {
        // H x W x 3 in 0..1 -> [3, H, W] in -1..1
        let s = shape(&format!("pic{i}_vae"));
        let (h, w) = (s[0], s[1]);
        let p = read(&format!("{dir}/pic{i}_vae.f32"));
        let mut x = vec![0f32; 3 * h * w];
        for c in 0..3 {
            for q in 0..h * w {
                x[c * h * w + q] = p[q * 3 + c] * 2.0 - 1.0;
            }
        }
        let z = vae
            .encode_f32(&e, &Tensor::from_f32(&e.dev, [3, h, w], &x).unwrap())
            .unwrap();
        println!(
            "picture {i} ({w} x {h}): reference latent rel L2 {:.2e}",
            rel(&z.to_f32().unwrap(), &read(&format!("{dir}/ref{i}.f32")))
        );
        let zm = Vae::to_model(&e, &z).unwrap();
        println!(
            "  as the model takes it: rel L2 {:.2e}",
            rel(&zm.to_f32().unwrap(), &read(&format!("{dir}/call0_ref{i}.f32")))
        );
    }
    let Some(te) = a.get(3) else { return };
    let tower = Vision::load(&e, te).unwrap();
    let mut seen = vec![];
    for (i, file) in m["pictures"].as_array().unwrap().iter().enumerate() {
        let (rgb8, w, h) = pixelago_engine::png::read_rgb(&std::fs::read(file.as_str().unwrap()).unwrap()).unwrap();
        let rgb: Vec<f32> = rgb8.iter().map(|v| *v as f32 / 255.0).collect();
        let (w, h) = (w as usize, h as usize);
        let (vw, vh) = vision::scaled_size(w, h, vision::PIXELS, 1);
        let small = vision::area_scale(&rgb, w, h, vw, vh);
        println!(
            "picture {i}: scaled to {vw} x {vh} for the tower: rel L2 {:.2e}",
            rel(&small, &read(&format!("{dir}/pic{i}_vl.f32")))
        );
        let (pw, ph) = vision::scaled_size(w, h, 1024 * 1024, 8);
        println!(
            "  scaled to {pw} x {ph} for the VAE: rel L2 {:.2e}",
            rel(
                &vision::area_scale(&rgb, w, h, pw, ph),
                &read(&format!("{dir}/pic{i}_vae.f32"))
            )
        );
        let (p, gh, gw) = vision::patches(&small, vw, vh);
        println!(
            "  patches ({gh} x {gw}): rel L2 {:.2e}",
            rel(&p, &read(&format!("{dir}/pic{i}_patches.f32")))
        );
        let s = tower
            .see(&e, &small, vw, vh, &mut |name, t| {
                // (the recorder counted pictures as their last deepstack merger ran: the main merger is the next's)
                let file = if name == "merger" {
                    format!("{dir}/vis{}_merger.f32", i + 1)
                } else {
                    format!("{dir}/vis{i}_{name}.f32")
                };
                if name == "merger" && std::env::var_os("DUMP").is_some() {
                    let b: Vec<u8> = t.to_f32()?.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(format!("/tmp/pxtry/k2/merger_ours{i}.f32"), b).unwrap();
                }
                // (blocks.23 ran after the recorder counted its picture: its file is not this picture's)
                if name != "blocks.23" && std::fs::metadata(&file).is_ok() {
                    println!("  {name}: rel L2 {:.2e}", rel(&t.to_f32()?, &read(&file)));
                }
                Ok(())
            })
            .unwrap();
        seen.push(s);
    }
    // the language model with the pictures
    let tok = a.get(4).expect("a tokenizer.json after the text encoder");
    let lm = TextEncoder::load_krea2(&e, te, tok, Residency::Load).unwrap();
    e.weights.ready().unwrap();
    let mut trace = vec![];
    let cond = lm
        .encode_krea2_pictures(
            &e,
            m["prompt"].as_str().unwrap(),
            &seen,
            Some((&[0, 1, 34][..], &mut trace)),
        )
        .unwrap();
    for (l, t) in &trace {
        if std::env::var_os("DUMP").is_some() {
            let b: Vec<u8> = t.to_f32().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("/tmp/pxtry/k2/te_layer{l}.f32"), b).unwrap();
        }
        println!(
            "after layer {l:2}: rel L2 {:.2e}",
            rel(&t.to_f32().unwrap(), &read(&format!("{dir}/te_layer{l}.f32")))
        );
    }
    println!(
        "conditioning {:?}: rel L2 {:.2e}",
        cond.shape.0,
        rel(&cond.to_f32().unwrap(), &read(&format!("{dir}/cond.f32")))
    );
}
