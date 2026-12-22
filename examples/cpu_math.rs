//! The CPU-side numbers the engine computes with the platform's maths library (the starting noise, the schedules'
//! sigmas, the RoPE tables), as hashes of their bits and their first values: run on two systems and compared, they
//! tell whether a difference between their pictures starts on the CPU. Needs no GPU.
use pixelago_engine::models::{flux2, moss, zimage};
use pixelago_engine::sampling::schedule::{SCHEDULERS, schedule};

fn digest(name: &str, v: &[f32]) {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    let head: Vec<String> = v.iter().take(3).map(|x| format!("{:08x}", x.to_bits())).collect();
    println!("{name:40} {:6} {h:016x} {}", v.len(), head.join(" "));
}

fn main() {
    // cpu_math dump <file>: the noise for seed 42 (2^20 values) as raw f32, to find where two systems differ
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).is_some_and(|x| x == "dump") {
        let v = pixelago_engine::torch_rng::randn(42, 1 << 20);
        std::fs::write(&a[2], v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        return;
    }
    for seed in [42u64, 43, 7] {
        digest(
            &format!("randn seed {seed}"),
            &pixelago_engine::torch_rng::randn(seed, 1 << 20),
        );
    }
    for (fam, m) in [
        ("flux2", flux2::sampler::SAMPLING),
        ("moss", moss::sampler::SAMPLING),
        ("zimage", zimage::sampler::SAMPLING),
    ] {
        for s in SCHEDULERS {
            for steps in [4usize, 8, 25] {
                if let Some(v) = schedule(s, &m, steps, 1024 * 1024) {
                    digest(&format!("{fam} {s} {steps}"), &v);
                }
            }
        }
    }
    digest("zimage rope 128x128", &zimage::dit::rope_table(96, 64, 64, 0));
    digest("flux2 rope 64x64", &flux2::dit::rope_table(512, 64, 64, &[]));
    digest(
        "flux2 rope 64x64 + ref",
        &flux2::dit::rope_table(512, 64, 64, &[(64, 64)]),
    );
}
