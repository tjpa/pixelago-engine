//! Reading a video file: its frames from the decoder on the graphics card (`nvdec`), and its sound.

use std::cell::RefCell;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use crate::Engine;
use crate::error::{Error, Result};

use super::{Audio, Frames, Video, demux, mp4, nvdec};

/// What was read.
pub struct Loaded {
    pub video: Video,
    /// frames that did not decode, each shown as the one before it
    pub damaged: usize,
    /// why the file's sound was left out, where it has one
    pub no_sound: Option<String>,
}

/// Disk space left alone when a long video goes there.
const SPARE: u64 = 2 << 30;

/// The video in the file at `path` from `start` seconds on, for `length` seconds (none: to its end), with its sound if
/// `sound`. `step` hears of each frame and of how many there will be, and may stop it.
pub fn load(
    e: &Engine,
    path: &Path,
    start: f64,
    length: Option<f64>,
    sound: bool,
    step: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<Loaded> {
    let bad = |why: String| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        Error::Node(format!("Load video: {name}: {why}"))
    };
    let mut f = BufReader::new(File::open(path)?);
    let track = demux::track(&mut f).map_err(bad)?;
    let plan = track.plan(start, length).map_err(bad)?;
    let of = plan.show.len();

    struct Out {
        frames: Option<Frames>,
        last: Vec<u8>,
        damaged: usize,
    }
    let out = RefCell::new(Out {
        frames: None,
        last: vec![],
        damaged: 0,
    });
    let mut job = nvdec::Job {
        codec: track.codec,
        turn: track.turn,
        colour: track.colour,
        wanted: &|t| {
            // (not one that only others are made from, or that no place in the plan shows)
            let k = out.borrow().frames.as_ref().map_or(0, Frames::len);
            plan.show[k..].binary_search(&t).is_ok()
        },
        frame: &mut |t, (w, h), rgb| {
            let mut o = out.borrow_mut();
            let Out { frames, last, damaged } = &mut *o;
            if frames.is_none() {
                let size = of as u64 * rgb.len() as u64;
                if let Some(short) = no_room(size) {
                    return Err(bad(format!(
                        "{of} frames of {w} x {h} take {:.0} GB unpacked, and {short}. Set a shorter length.",
                        size as f64 / 1e9
                    )));
                }
            }
            let frames = frames.get_or_insert_with(|| Frames::new(w, h));
            // (what should have come before it and did not)
            while plan.show.get(frames.len()).is_some_and(|s| *s < t) {
                frames.push(if last.is_empty() { &rgb } else { last })?;
                *damaged += 1;
            }
            while plan.show.get(frames.len()) == Some(&t) {
                frames.push(&rgb)?;
                step(frames.len(), of)?;
            }
            *last = rgb;
            Ok(())
        },
    };
    let mut k = plan.decode.0;
    let mut setup = track.setup.clone();
    nvdec::decode(e, &mut job, &mut || {
        if k >= plan.decode.1 {
            return Ok(None);
        }
        let Some((data, time)) = track.read(&mut f, k)? else {
            return Ok(None);
        };
        k += 1;
        // (the stream's parameters go with its first frame)
        let mut all = std::mem::take(&mut setup);
        all.extend(data);
        Ok(Some((all, time)))
    })?;
    let Out { frames, damaged, .. } = out.into_inner();
    let frames =
        frames.ok_or_else(|| bad("none of its frames could be decoded: it is damaged, or cut short".into()))?;

    let mut audio = None;
    let mut no_sound = None;
    if sound && mp4::sound_span(&mut f).is_some() {
        match crate::sound::read(path) {
            Ok(a) => audio = cut(a, start, frames.len() as f64 * plan.fps.1 as f64 / plan.fps.0 as f64),
            Err(Error::Shape(why)) => no_sound = Some(why),
            Err(e) => return Err(e),
        }
    }
    Ok(Loaded {
        video: Video {
            frames: Arc::new(frames),
            fps: plan.fps,
            audio: audio.map(Arc::new),
        },
        damaged,
        no_sound,
    })
}

/// Why `size` bytes of frames cannot be kept, if they cannot.
fn no_room(size: u64) -> Option<String> {
    if size <= super::budget() as u64 {
        return None;
    }
    let free = crate::files::free_space(&crate::device::spill_dir()?)?;
    (size + SPARE > free).then(|| format!("{:.0} GB are free on the disk", free as f64 / 1e9))
}

/// `length` seconds of a sound from `start` on; none if it is over by then.
fn cut(mut a: Audio, start: f64, length: f64) -> Option<Audio> {
    let at = |s: f64| (s * a.rate as f64).round() as usize;
    let (from, to) = (at(start), at(start + length));
    for c in &mut a.channels {
        c.truncate(to);
        c.drain(..from.min(c.len()));
    }
    (!a.channels[0].is_empty()).then_some(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of slow gradients that move, so a frame is told from the next.
    fn frame(w: u32, h: u32, k: u32) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x * 200 / w + 20) as u8, (y * 200 / h + 20) as u8, (k * 4 + 20) as u8]
            })
            .collect()
    }

    fn off(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / a.len() as f64
    }

    #[test]
    fn a_saved_video_loads_as_it_was() {
        let Some(e) = crate::testing::engine() else { return };
        let (w, h) = (256, 192);
        let mut frames = Frames::new(w, h);
        for k in 0..50 {
            frames.push(&frame(w, h, k)).unwrap();
        }
        let v = Video {
            frames: Arc::new(frames),
            fps: (24, 1),
            audio: Some(Arc::new(Audio {
                rate: 32000,
                channels: vec![(0..32000 * 50 / 24).map(|i| (i as f32 * 0.05).sin() * 0.3).collect()],
            })),
        };
        let path = std::env::temp_dir().join(format!("pixelago-load-{}.mp4", std::process::id()));
        super::super::save(&e, &v, 14, "", &path, &mut |_| Ok(())).unwrap();
        let all = load(&e, &path, 0.0, None, true, &mut |_, _| Ok(()));
        // (from past the second key frame, and from before it)
        let part = load(&e, &path, 1.0, Some(1.0), true, &mut |_, _| Ok(()));
        let stopped = load(&e, &path, 0.0, None, true, &mut |k, _| {
            if k == 3 { Err(Error::Interrupted) } else { Ok(()) }
        });
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(stopped, Err(Error::Interrupted)));
        let all = all.unwrap();
        assert_eq!((all.damaged, all.video.fps), (0, (24, 1)));
        assert_eq!((all.video.frames.len(), all.video.frames.size()), (50, (w, h)));
        for k in 0..50 {
            let d = off(&all.video.frames.get(k).unwrap(), &frame(w, h, k as u32));
            assert!(d < 1.5, "frame {k}: {d}");
        }
        let heard = all.video.audio.unwrap();
        assert!(heard.channels[0].len().abs_diff(32000 * 50 / 24) < 32000 / 24);
        let part = part.unwrap().video;
        assert_eq!(part.frames.len(), 24);
        assert!(off(&part.frames.get(0).unwrap(), &frame(w, h, 24)) < 1.5);
        assert!(off(&part.frames.get(23).unwrap(), &frame(w, h, 47)) < 1.5);
        let sound = part.audio.unwrap();
        assert_eq!(sound.channels[0].len(), 32000);
        assert!((sound.channels[0][1000] - heard.channels[0][33000]).abs() < 1e-6);
    }
}
