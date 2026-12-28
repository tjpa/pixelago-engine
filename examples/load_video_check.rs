//! Loads a video as Load video does, for comparing with another decoder's frames: prints what it is and how long it
//! took, and writes its frames as raw RGB if a second path is given.
//! Usage: load_video_check <video> [<out.rgb> [<start seconds> <length seconds>]]
use std::io::Write;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let e = pixelago_engine::Engine::new(0).unwrap();
    let num = |k: usize| a.get(k).map(|v| v.parse::<f64>().unwrap());
    let t = Instant::now();
    let r = pixelago_engine::video::load(
        &e,
        std::path::Path::new(&a[1]),
        num(3).unwrap_or(0.0),
        num(4),
        true,
        &mut |_, _| Ok(()),
    );
    let l = match r {
        Ok(l) => l,
        Err(err) => return println!("{err}"),
    };
    let v = &l.video;
    println!(
        "{:?}, {} frames, {}/{} a second, {} damaged, sound {:?} {:?}, {:.0} ms",
        v.frames.size(),
        v.frames.len(),
        v.fps.0,
        v.fps.1,
        l.damaged,
        v.audio
            .as_ref()
            .map(|a| (a.rate, a.channels.len(), a.channels[0].len() as f64 / a.rate as f64)),
        l.no_sound,
        t.elapsed().as_secs_f64() * 1000.0
    );
    if let Some(p) = a.get(2) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
        for k in 0..v.frames.len() {
            f.write_all(&v.frames.get(k).unwrap()).unwrap();
        }
    }
}
