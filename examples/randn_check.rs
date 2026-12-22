//! src/torch_rng.rs against torch, value for value: recorded draws.
//! Usage: randn_check <cases dir>
use pixelago_engine::torch_rng::randn;

fn main() {
    let dir = &std::env::args().nth(1).expect("randn_check <cases dir>");
    let m: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cases.json")).unwrap()).unwrap();
    println!("torch {} (CPU capability {})", m["info"]["torch"], m["info"]["cpu"]);
    let mut bad = 0;
    for c in m["cases"].as_array().unwrap() {
        let (name, seed, n) = (
            c["name"].as_str().unwrap(),
            c["seed"].as_u64().unwrap(),
            c["n"].as_u64().unwrap() as usize,
        );
        let want: Vec<f32> = std::fs::read(format!("{dir}/{name}.f32"))
            .unwrap()
            .chunks(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let t0 = std::time::Instant::now();
        let got = randn(seed, n);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let diff = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        bad += diff;
        println!(
            "{name}: {} ({ms:.1} ms)",
            if diff == 0 {
                format!("{n} values identical")
            } else {
                format!("{diff} of {n} differ")
            }
        );
    }
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
