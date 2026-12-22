//! Loads every tensor of a checkpoint to the GPU and reports the rate. Usage: load_bench <file.safetensors> [park]
use std::time::Instant;

use pixelago_engine::safetensors::{Checkpoint, FileDType};
use pixelago_engine::{Convert, Engine};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let park = args.get(2).map(|a| a == "park").unwrap_or(false);
    let e = Engine::new(0).unwrap();
    e.weights.ready().unwrap();
    let t0 = Instant::now();
    let ck = Checkpoint::open(&args[1]).unwrap();
    let mut bytes = 0u64;
    let mut ws = Vec::new();
    for (name, info) in &ck.tensors {
        if matches!(
            info.dtype,
            FileDType::Other(_) | FileDType::U8 | FileDType::I32 | FileDType::I64
        ) {
            continue;
        }
        let w = if park {
            e.weights.park(&ck, name, Convert::None)
        } else {
            e.weights.load(&ck, name, Convert::None)
        };
        ws.push(w.unwrap());
        bytes += info.bytes;
    }
    let t1 = Instant::now();
    e.weights.ready().unwrap();
    let t2 = Instant::now();
    let s = (t2 - t0).as_secs_f64();
    println!(
        "{} tensors, {:.2} GB {} in {:.2} s ({:.1} GB/s; queuing {:.0} ms)",
        ws.len(),
        bytes as f64 / 1e9,
        if park { "parked" } else { "loaded" },
        s,
        bytes as f64 / 1e9 / s,
        (t1 - t0).as_secs_f64() * 1e3
    );
}
