//! Reads sound files as Load audio does and compares each with its samples decoded by another program: raw interleaved
//! F32 at the file's own rate, beside it as `<file>.f32`.
//! Usage: sound_check <file ...>
use std::path::Path;

fn main() {
    for name in std::env::args().skip(1) {
        let t = std::time::Instant::now();
        let a = match pixelago_engine::sound::read(Path::new(&name)) {
            Ok(a) => a,
            Err(e) => {
                println!("{name}: {e}");
                continue;
            }
        };
        let taken = t.elapsed().as_secs_f64();
        let (n, len) = (a.channels.len(), a.channels[0].len());
        print!("{name}: {n} x {len} at {} Hz in {taken:.3} s", a.rate);
        let Ok(b) = std::fs::read(format!("{name}.f32")) else {
            println!();
            continue;
        };
        let want: Vec<f32> = (b.chunks_exact(4))
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let frames = want.len() / n;
        // (how many samples later than the other's ours are, by the smallest difference over a second in the middle)
        let off = |by: i64| -> f64 {
            let (mut d, mut s) = (0f64, 0f64);
            let mid = len.min(frames) / 2;
            for t in mid.saturating_sub(a.rate as usize / 2)..mid + a.rate as usize / 2 {
                let (Some(x), Some(y)) = (a.channels[0].get((t as i64 + by).max(0) as usize), want.get(t * n)) else {
                    continue;
                };
                d += (*x as f64 - *y as f64).powi(2);
                s += (*y as f64).powi(2);
            }
            (d / s).sqrt()
        };
        let best = (-3000..=3000).min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap();
        println!("; {frames} expected, {best} samples late, {:.1e} apart", off(best));
    }
}
