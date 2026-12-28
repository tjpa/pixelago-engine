//! Video on a wire, and saving it: H.264 from the graphics card's encoder (`nvenc`) and AAC sound (`aac`) in an MP4
//! (`mp4`), which browsers, phones and editors all play.

use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use crate::Engine;
use crate::error::{Error, Result};

mod aac;
mod load;
mod mp4;
pub(crate) mod nvdec;
mod nvenc;

pub use load::{Loaded, load};
#[cfg(test)]
pub(crate) use mp4::tests::file as test_file;
pub(crate) use mp4::{other_tracks, told_length};
pub use mp4::{read_poster, read_text};
pub use pixelago_protocol::mp4 as demux;
pub use pixelago_protocol::mp4::sound_span;

/// A decoded video: its frames, how fast they are shown, and its sound.
#[derive(Clone)]
pub struct Video {
    pub frames: Arc<Frames>,
    /// frames a second, as a fraction (24/1, 30000/1001)
    pub fps: (u32, u32),
    pub audio: Option<Arc<Audio>>,
}

impl Video {
    pub fn fps(&self) -> f64 {
        self.fps.0 as f64 / self.fps.1 as f64
    }
}

/// Sound: samples of -1 to 1, a list for each channel (one, or left and right).
pub struct Audio {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
}

/// The frames of a video, 8-bit RGB of one size: the first in memory, and those past a budget in a file with no
/// name, which goes when they do.
pub struct Frames {
    w: u32,
    h: u32,
    count: usize,
    memory: Vec<u8>,
    file: Option<File>,
    budget: usize,
}

/// The most memory one video's frames take: a 32nd of the machine's, at most 1 GB (15 s at 1344 x 768 are 1.1 GB).
fn budget() -> usize {
    let total = crate::system::memory().map_or(16 << 30, |m| m.1);
    (total / 32).min(1 << 30) as usize
}

impl Frames {
    pub fn new(w: u32, h: u32) -> Frames {
        Frames::within(w, h, budget())
    }

    /// Frames kept in memory up to `budget` bytes.
    fn within(w: u32, h: u32, budget: usize) -> Frames {
        assert!(w > 0 && h > 0);
        Frames {
            w,
            h,
            count: 0,
            memory: Vec::new(),
            file: None,
            budget,
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn frame_bytes(&self) -> usize {
        self.w as usize * self.h as usize * 3
    }

    /// Adds the next frame.
    pub fn push(&mut self, rgb: &[u8]) -> Result<()> {
        assert_eq!(rgb.len(), self.frame_bytes(), "a frame of another size");
        if self.file.is_none() && self.memory.len() + rgb.len() > self.budget {
            // (with nowhere to put a file, memory is all there is)
            self.file = unnamed_file();
        }
        match &mut self.file {
            Some(f) => f.write_all(rgb)?,
            None => self.memory.extend_from_slice(rgb),
        }
        self.count += 1;
        Ok(())
    }

    /// Frame `k`, from 0.
    pub fn get(&self, k: usize) -> Result<Cow<'_, [u8]>> {
        assert!(k < self.count);
        let n = self.frame_bytes();
        if let Some(b) = self.memory.get(k * n..(k + 1) * n) {
            return Ok(Cow::Borrowed(b));
        }
        let f = self
            .file
            .as_ref()
            .ok_or_else(|| Error::Internal("a video's frames are not where they were put".into()))?;
        let mut b = vec![0; n];
        read_at(f, &mut b, (k * n - self.memory.len()) as u64)?;
        Ok(Cow::Owned(b))
    }
}

#[cfg(not(windows))]
fn read_at(f: &File, b: &mut [u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, b, at)
}

#[cfg(windows)]
fn read_at(f: &File, mut b: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(f, b, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                b = &mut b[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

/// A file in the spill folder that is gone when it is closed, however the engine ends.
fn unnamed_file() -> Option<File> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = crate::device::spill_dir()?.join(format!("video-{n}"));
    let mut o = std::fs::OpenOptions::new();
    o.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        // FILE_FLAG_DELETE_ON_CLOSE
        std::os::windows::fs::OpenOptionsExt::custom_flags(&mut o, 0x0400_0000);
    }
    let f = o.open(&path).ok()?;
    #[cfg(not(windows))]
    std::fs::remove_file(&path).ok()?;
    Some(f)
}

/// Save video's `quality` choices, the first its default: the name, and the constant quality the encoder aims at
/// (1 to 51, smaller is better).
pub const QUALITIES: [(&str, u8); 3] = [("high", 19), ("very high", 14), ("small file", 26)];

/// Saves `v` as an MP4 at `path`, with `text` (the workflow) inside, and answers its size in bytes. `step` hears of
/// each frame encoded and may stop it. The file appears whole or not at all.
pub fn save(
    e: &Engine,
    v: &Video,
    quality: u8,
    text: &str,
    path: &Path,
    step: &mut dyn FnMut(usize) -> Result<()>,
) -> Result<u64> {
    let (w, h) = v.frames.size();
    if v.frames.is_empty() || v.fps.0 == 0 || v.fps.1 == 0 {
        return Err(Error::Node(
            "Save video: the video has no frames, or no frame rate".into(),
        ));
    }
    // (4:2:0 colour takes even sides: an odd last row or column is left out)
    let (ew, eh) = (w & !1, h & !1);
    let mut enc = nvenc::Encoder::new(
        &e.dev.ctx,
        nvenc::Settings {
            w: ew,
            h: eh,
            fps: v.fps,
            quality,
        },
    )?;
    let parameters = enc.parameters()?;
    let poster = small_poster(&v.frames)?;
    let mut frames = Vec::with_capacity(v.frames.len());
    // the sound beside the pictures: neither waits for the other
    let sound = std::thread::scope(|s| -> Result<Option<aac::Coded>> {
        let sound = v.audio.as_deref().map(|a| s.spawn(|| aac::encode(a)));
        for k in 0..v.frames.len() {
            let rgb = v.frames.get(k)?;
            let rgb = if (ew, eh) == (w, h) {
                rgb
            } else {
                rgb.chunks(w as usize * 3)
                    .take(eh as usize)
                    .flat_map(|r| &r[..ew as usize * 3])
                    .copied()
                    .collect()
            };
            frames.push(enc.encode(&rgb)?);
            step(k + 1)?;
        }
        match sound {
            Some(t) => match t.join() {
                Ok(r) => r.map(Some),
                Err(_) => Err(Error::Internal("the AAC encoder panicked".into())),
            },
            None => Ok(None),
        }
    })?;
    drop(enc);
    let audio = v.audio.as_deref().zip(sound).map(|(a, coded)| mp4::AudioTrack {
        rate: a.rate,
        channels: a.channels.len() as u32,
        samples: a.channels[0].len() as u64,
        coded,
    });
    let video = mp4::VideoTrack {
        w: ew,
        h: eh,
        fps: v.fps,
        parameters,
        frames,
    };
    // (under a name no list shows, until it is whole)
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = std::path::PathBuf::from(part);
    let written = (|| -> Result<u64> {
        let mut f = BufWriter::new(File::create(&part)?);
        mp4::write(&mut f, video, audio, text, &poster)?;
        let f = f.into_inner().map_err(|e| Error::Io(e.into_error()))?;
        let n = f.metadata()?.len();
        drop(f);
        std::fs::rename(&part, path)?;
        Ok(n)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    written
}

/// Frame `k` of a video as a JPEG, to show in its place.
pub fn poster(frames: &Frames, k: usize) -> Result<Vec<u8>> {
    jpeg(&frames.get(k)?, frames.w, frames.h)
}

/// The longest side of the picture inside a saved video.
const POSTER_SIDE: u32 = 640;

/// A video's first frame, small: kept inside the file, so a list of files shows it without a video decoder.
fn small_poster(frames: &Frames) -> Result<Vec<u8>> {
    let rgb = frames.get(0)?;
    if frames.w.max(frames.h) <= POSTER_SIDE {
        return jpeg(&rgb, frames.w, frames.h);
    }
    let (small, w, h) = crate::png::shrink(&rgb, 3, frames.w, frames.h, POSTER_SIDE);
    jpeg(&small, w, h)
}

fn jpeg(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode(rgb, w, h, image::ExtendedColorType::Rgb8)
        .map_err(|e| Error::Internal(format!("JPEG: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_past_the_budget_come_back_from_the_file() {
        let (w, h) = (8, 4);
        let one = |k: usize| vec![k as u8 + 1; 8 * 4 * 3];
        let mut f = Frames::within(w, h, 3 * 8 * 4 * 3 + 5);
        for k in 0..10 {
            f.push(&one(k)).unwrap();
        }
        assert_eq!((f.len(), f.memory.len()), (10, 3 * 8 * 4 * 3));
        assert!(f.file.is_some());
        for k in [9, 0, 3, 2, 5] {
            assert_eq!(*f.get(k).unwrap(), one(k), "frame {k}");
        }
        // (nothing of it is left to see)
        let mut names = std::fs::read_dir(crate::device::spill_dir().unwrap())
            .unwrap()
            .flatten();
        #[cfg(not(windows))]
        assert!(!names.any(|n| n.file_name().to_string_lossy().starts_with("video-")));
        #[cfg(windows)]
        let _ = &mut names;
    }

    #[test]
    fn a_video_is_saved_with_its_sound_and_workflow() {
        let Some(e) = crate::testing::engine() else { return };
        // (odd sides, and a rate that is not whole)
        let (w, h) = (257, 193);
        let mut frames = Frames::new(w, h);
        for k in 0..40u32 {
            let px = (0..w * h).flat_map(|i| [(i % w) as u8, (i / w + k) as u8, (k * 5) as u8]);
            frames.push(&px.collect::<Vec<_>>()).unwrap();
        }
        let tone = |f: f32| {
            (0..32000 * 40 * 1001 / 30000)
                .map(|i| (i as f32 * f * std::f32::consts::TAU / 32000.0).sin() * 0.3)
                .collect()
        };
        let v = Video {
            frames: Arc::new(frames),
            fps: (30000, 1001),
            audio: Some(Arc::new(Audio {
                rate: 32000,
                channels: vec![tone(440.0), tone(660.0)],
            })),
        };
        let dir = std::env::temp_dir().join(format!("pixelago-video-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.mp4");
        let mut heard = Vec::new();
        let size = save(&e, &v, QUALITIES[0].1, "{\"nodes\": []}", &path, &mut |k| {
            heard.push(k);
            Ok(())
        })
        .unwrap();
        assert_eq!(heard, (1..=40).collect::<Vec<_>>());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
        assert_eq!(
            read_text(&mut File::open(&path).unwrap()).as_deref(),
            Some("{\"nodes\": []}")
        );
        let (jpeg, size) = read_poster(&mut File::open(&path).unwrap()).unwrap();
        assert_eq!((&jpeg[..2], size), (&[0xff, 0xd8][..], [256, 192]));
        // stopped part way: no file, whole or not
        let stopped = dir.join("b.mp4");
        let r = save(&e, &v, 19, "", &stopped, &mut |k| {
            if k == 3 { Err(Error::Interrupted) } else { Ok(()) }
        });
        assert!(matches!(r, Err(Error::Interrupted)));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
