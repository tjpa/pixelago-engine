//! Makes a video with nothing but a pattern in it, or a picture panned across, and saves it as Save video does: for
//! looking at the encoder's quality and at whether sound and picture stay together. A white bar crosses the picture
//! once a second; as it reaches the middle the frame's border flashes and a beep sounds. The frame number is counted
//! in the blocks along the bottom, in binary.
//!
//!   video_check <out.mp4> [--seconds N] [--size WxH] [--fps N/D] [--rate HZ] [--quality high|"very high"|"small file"]
//!               [--picture file] [--silent | --sound stereo.f32] [--raw frames.rgb]
//!
//! `--sound`: interleaved 32-bit float stereo at `--rate`, instead of the beeps.

use std::io::Write;
use std::sync::Arc;

use pixelago_engine::video::{Audio, Frames, QUALITIES, Video, save};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1));
    let pair = |s: &str, by: char| -> Option<(u32, u32)> {
        let (a, b) = s.split_once(by)?;
        Some((a.parse().ok()?, b.parse().ok()?))
    };
    let out = args.first().ok_or("give the file to write")?;
    let seconds: f64 = opt("--seconds").map_or(Ok(5.0), |s| s.parse())?;
    let (w, h) = opt("--size")
        .map_or(Some((1344, 768)), |s| pair(s, 'x'))
        .ok_or("--size WxH")?;
    let fps = opt("--fps")
        .map_or(Some((24, 1)), |s| pair(s, '/'))
        .ok_or("--fps N/D")?;
    let rate: u32 = opt("--rate").map_or(Ok(32000), |s| s.parse())?;
    let quality = match opt("--quality") {
        Some(q) => QUALITIES.iter().find(|k| k.0 == q).ok_or("no such quality")?.1,
        None => QUALITIES[0].1,
    };
    let picture = match opt("--picture") {
        Some(p) => Some(pixelago_engine::picture::read_rgba(&std::fs::read(p)?)?),
        None => None,
    };
    let count = (seconds * fps.0 as f64 / fps.1 as f64).round().max(1.0) as u32;
    let mut raw = opt("--raw").map(std::fs::File::create).transpose()?;

    let mut frames = Frames::new(w, h);
    for k in 0..count {
        let t = k as f64 * fps.1 as f64 / fps.0 as f64;
        let beat = t.fract();
        // (the bar is in the middle at each whole second, where the beep starts)
        let bar = ((beat + 0.5).fract() * w as f64) as i64;
        let flash = t >= 1.0 && beat < 0.1;
        let mut px = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let base = match &picture {
                    Some((rgb, _, pw, ph)) => {
                        let i = ((y % ph * pw + (x + 2 * k) % pw) * 3) as usize;
                        [rgb[i], rgb[i + 1], rgb[i + 2]]
                    }
                    None => [
                        (x * 255 / w) as u8,
                        (y * 255 / h) as u8,
                        (128.0 + 100.0 * (t + (x + y) as f64 / 200.0).sin()) as u8,
                    ],
                };
                let edge = x.min(y).min(w - 1 - x).min(h - 1 - y) < 16;
                let digit = (y + 48 > h && y + 24 < h && (32..32 + 16 * 32).contains(&x)).then(|| 15 - (x - 32) / 32);
                px.extend(match digit {
                    Some(d) => [if k >> d & 1 == 1 { 255 } else { 20 }; 3],
                    None if flash && edge => [255, 40, 40],
                    None if picture.is_none() && (x as i64 - bar).abs() < 6 => [255; 3],
                    None => base,
                });
            }
        }
        if let Some(f) = &mut raw {
            f.write_all(&px)?;
        }
        frames.push(&px)?;
    }

    let samples = (count as u64 * fps.1 as u64 * rate as u64 / fps.0 as u64) as usize;
    let sound = |tone: f64| {
        (0..samples)
            .map(|i| {
                let t = i as f64 / rate as f64;
                let wave = (t * tone * std::f64::consts::TAU).sin();
                let quiet = 0.03 * (t * 220.0 * std::f64::consts::TAU).sin();
                let beep = if t >= 1.0 && t.fract() < 0.1 { 0.4 * wave } else { 0.0 };
                (quiet + beep) as f32
            })
            .collect::<Vec<f32>>()
    };
    // (left a fifth above right, so the two can be told apart)
    let own = match opt("--sound") {
        Some(p) => {
            let s: Vec<f32> = std::fs::read(p)?
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Some([0, 1].map(|c| s.iter().skip(c).step_by(2).copied().take(samples).collect::<Vec<f32>>()))
        }
        None => None,
    };
    let audio = (!args.iter().any(|a| a == "--silent")).then(|| {
        Arc::new(Audio {
            rate,
            channels: own.map_or_else(|| vec![sound(1320.0), sound(880.0)], Vec::from),
        })
    });
    let v = Video {
        frames: Arc::new(frames),
        fps,
        audio,
    };
    let e = pixelago_engine::Engine::new(0)?;
    let t0 = std::time::Instant::now();
    let size = save(
        &e,
        &v,
        quality,
        "{\"pixelago\":1,\"nodes\":[]}",
        out.as_ref(),
        &mut |_| Ok(()),
    )?;
    println!(
        "{count} frames of {w} x {h}: {:.2} MB in {:.2} s ({:.1} Mb/s)",
        size as f64 / 1e6,
        t0.elapsed().as_secs_f64(),
        size as f64 * 8e-6 * fps.0 as f64 / fps.1 as f64 / count as f64
    );
    Ok(())
}
