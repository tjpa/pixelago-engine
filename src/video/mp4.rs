//! An MP4 file with an H.264 track and, if there is sound, an AAC one (ISO/IEC 14496-12, -14 and -15), and the
//! workflow that made it in its metadata.
//!
//! The index comes before the data, so a browser can play the file while it loads. The tracks' data are laid in turns
//! of about half a second, as players read them together. Every video frame lasts the same whole number of ticks, and
//! the sound's edit list skips the encoder's priming, so both start at 0 and stay together to the end.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};

pub struct VideoTrack {
    pub w: u32,
    pub h: u32,
    pub fps: (u32, u32),
    /// the stream's parameter sets, each after a start code
    pub parameters: Vec<u8>,
    /// the frames in order, each its NAL units after start codes
    pub frames: Vec<Vec<u8>>,
}

pub struct AudioTrack {
    pub rate: u32,
    pub channels: u32,
    /// the sound's own samples a channel, without the priming
    pub samples: u64,
    pub coded: super::aac::Coded,
}

/// The metadata key the workflow is under, as in a PNG's text.
const KEY: &[u8] = b"pixelago";
/// The key players look for a video's own picture under.
const POSTER: &[u8] = b"com.apple.quicktime.artwork";

/// The clock edit lists and the whole file's length are told in, in ticks a second.
const MOVIE_CLOCK: u64 = 90_000;

/// The matrix that shows a picture as it is.
const UNITY: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];

/// A box (or any run of bytes) being written, big-endian.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, v: u8) -> &mut Out {
        self.0.push(v);
        self
    }
    fn u16(&mut self, v: u16) -> &mut Out {
        self.bytes(&v.to_be_bytes())
    }
    fn u32(&mut self, v: u32) -> &mut Out {
        self.bytes(&v.to_be_bytes())
    }
    fn u32s(&mut self, v: &[u32]) -> &mut Out {
        for &v in v {
            self.u32(v);
        }
        self
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Out {
        self.0.extend_from_slice(b);
        self
    }
    /// A box named `name` holding what `f` writes.
    fn boxed(&mut self, name: &[u8; 4], f: impl FnOnce(&mut Out)) -> &mut Out {
        let at = self.0.len();
        self.u32(0).bytes(name);
        f(self);
        let size = (self.0.len() - at) as u32;
        self.0[at..at + 4].copy_from_slice(&size.to_be_bytes());
        self
    }
    /// A box that starts with a version (0) and `flags`.
    fn full(&mut self, name: &[u8; 4], flags: u32, f: impl FnOnce(&mut Out)) -> &mut Out {
        self.boxed(name, |o| f(o.u32(flags)))
    }
    /// An MPEG-4 descriptor.
    fn descriptor(&mut self, tag: u8, f: impl FnOnce(&mut Out)) -> &mut Out {
        let mut d = Out::default();
        f(&mut d);
        assert!(
            d.0.len() < 128,
            "an MPEG-4 descriptor longer than one length byte tells"
        );
        self.u8(tag).u8(d.0.len() as u8).bytes(&d.0)
    }
}

/// The NAL units of a stream that has each after a start code (00 00 01, or 00 00 00 01).
fn nals(b: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= b.len() {
        if b[i..i + 3] == [0, 0, 1] {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    (0..starts.len())
        .map(|k| {
            let end = starts.get(k + 1).copied().unwrap_or(b.len());
            let mut n = &b[starts[k] + 3..end];
            // (a unit never ends in a zero byte: those are the next start code's, or padding)
            while let [rest @ .., 0] = n {
                n = rest;
            }
            n
        })
        .filter(|n| !n.is_empty())
        .collect()
}

const NAL_KEY: u8 = 5;
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
const NAL_DELIMITER: u8 = 9;

fn nal_type(n: &[u8]) -> u8 {
    n[0] & 31
}

/// A track's samples (frames or packets), ready to be laid out.
struct Track {
    /// ticks a second, and ticks a sample lasts
    clock: u32,
    each: u32,
    samples: Vec<Vec<u8>>,
    /// the samples decoding can start at, from 1; None: any
    keys: Option<Vec<u32>>,
    /// samples in each turn of the data, and where in the file each turn is
    turn: usize,
    at: Vec<u64>,
}

impl Track {
    fn new(clock: u32, each: u32, samples: Vec<Vec<u8>>, keys: Option<Vec<u32>>) -> Track {
        Track {
            turn: (clock as usize / 2 / each as usize).max(1),
            clock,
            each,
            samples,
            keys,
            at: Vec::new(),
        }
    }

    fn ticks(&self) -> u64 {
        self.samples.len() as u64 * self.each as u64
    }

    fn turn_bytes(&self, k: usize) -> Option<u64> {
        let c = self.samples.chunks(self.turn).nth(k)?;
        Some(c.iter().map(|s| s.len() as u64).sum())
    }

    /// The track's boxes that say what its samples are and where, `entry` its sample description.
    fn table(&self, o: &mut Out, wide: bool, entry: impl FnOnce(&mut Out)) {
        let n = self.samples.len();
        o.boxed(b"stbl", |o| {
            o.full(b"stsd", 0, |o| entry(o.u32(1)));
            o.full(b"stts", 0, |o| {
                o.u32s(&[1, n as u32, self.each]);
            });
            if let Some(k) = &self.keys {
                o.full(b"stss", 0, |o| {
                    o.u32(k.len() as u32).u32s(k);
                });
            }
            o.full(b"stsc", 0, |o| {
                let last = n % self.turn;
                match (n / self.turn, last) {
                    (_, 0) => o.u32s(&[1, 1, self.turn as u32, 1]),
                    (0, _) => o.u32s(&[1, 1, last as u32, 1]),
                    (full, _) => o.u32s(&[2, 1, self.turn as u32, 1, full as u32 + 1, last as u32, 1]),
                };
            });
            o.full(b"stsz", 0, |o| {
                o.u32s(&[0, n as u32]);
                for s in &self.samples {
                    o.u32(s.len() as u32);
                }
            });
            let turns = n.div_ceil(self.turn);
            // (as many places as there will be, before they are known: the index's size must not change)
            let at = (0..turns).map(|k| self.at.get(k).copied().unwrap_or(0));
            if wide {
                o.full(b"co64", 0, |o| {
                    o.u32(turns as u32);
                    for a in at {
                        o.bytes(&a.to_be_bytes());
                    }
                });
            } else {
                o.full(b"stco", 0, |o| {
                    o.u32(turns as u32);
                    for a in at {
                        o.u32(a as u32);
                    }
                });
            }
        });
    }
}

fn movie_ticks(ticks: u64, clock: u32) -> u32 {
    (ticks * MOVIE_CLOCK).div_ceil(clock as u64).min(u32::MAX as u64) as u32
}

/// A track's header, edit list, and media header around `media` (its media header and table).
#[allow(clippy::too_many_arguments)]
fn track(
    o: &mut Out,
    id: u32,
    t: &Track,
    length: u32,
    from: u32,
    size: (u32, u32),
    handler: (&[u8; 4], &str),
    media: impl FnOnce(&mut Out),
) {
    o.boxed(b"trak", |o| {
        // (flags: on, in the movie, in its preview)
        o.full(b"tkhd", 7, |o| {
            o.u32s(&[0, 0, id, 0, length, 0, 0]).u16(0);
            let sound = handler.0 == b"soun";
            o.u16(sound as u16).u16(if sound { 0x100 } else { 0 }).u16(0);
            o.u32s(&UNITY).u32s(&[size.0 << 16, size.1 << 16]);
        });
        o.boxed(b"edts", |o| {
            o.full(b"elst", 0, |o| {
                o.u32s(&[1, length, from, 0x10000]);
            });
        });
        o.boxed(b"mdia", |o| {
            o.full(b"mdhd", 0, |o| {
                // (language: undetermined)
                o.u32s(&[0, 0, t.clock, t.ticks().min(u32::MAX as u64) as u32])
                    .u16(0x55c4)
                    .u16(0);
            });
            o.full(b"hdlr", 0, |o| {
                o.u32(0).bytes(handler.0).u32s(&[0; 3]);
                o.bytes(handler.1.as_bytes()).u8(0);
            });
            o.boxed(b"minf", |o| {
                if handler.0 == b"soun" {
                    o.full(b"smhd", 0, |o| {
                        o.u32(0);
                    });
                } else {
                    o.full(b"vmhd", 1, |o| {
                        o.u32s(&[0, 0]);
                    });
                }
                o.boxed(b"dinf", |o| {
                    o.full(b"dref", 0, |o| {
                        o.u32(1).full(b"url ", 1, |_| {});
                    });
                });
                media(o);
            });
        });
    });
}

/// The `avcC` box's contents: the stream's profile and parameter sets.
fn avc_config(parameters: &[u8]) -> Result<Vec<u8>> {
    let all = nals(parameters);
    let of = |t: u8| all.iter().copied().filter(|n| nal_type(n) == t).collect::<Vec<_>>();
    let (sps, pps) = (of(NAL_SPS), of(NAL_PPS));
    let Some(first) = sps.first().filter(|s| s.len() >= 4 && !pps.is_empty()) else {
        return Err(Error::Internal("the video encoder gave no stream parameters".into()));
    };
    let mut o = Out::default();
    // (lengths before units are 4 bytes)
    o.u8(1).bytes(&first[1..4]).u8(0xfc | 3).u8(0xe0 | sps.len() as u8);
    for s in &sps {
        o.u16(s.len() as u16).bytes(s);
    }
    o.u8(pps.len() as u8);
    for p in &pps {
        o.u16(p.len() as u16).bytes(p);
    }
    if first[1] >= 100 {
        // High profile: 4:2:0, 8 bits, no further sets
        o.bytes(&[0xfc | 1, 0xf8, 0xf8, 0]);
    }
    Ok(o.0)
}

/// Writes the file. For its metadata, each left out if empty: `text`, the workflow, and `poster`, a JPEG to show in the
/// video's place.
pub fn write(out: &mut impl Write, v: VideoTrack, a: Option<AudioTrack>, text: &str, poster: &[u8]) -> Result<()> {
    if v.frames.is_empty() {
        return Err(Error::Node("Save video: the video has no frames".into()));
    }
    let avcc = avc_config(&v.parameters)?;
    let mut keys = Vec::new();
    let frames = v.frames.iter().enumerate().map(|(k, f)| {
        let mut o = Out::default();
        for n in nals(f) {
            match nal_type(n) {
                NAL_SPS | NAL_PPS | NAL_DELIMITER => continue,
                NAL_KEY if keys.last() != Some(&(k as u32 + 1)) => keys.push(k as u32 + 1),
                _ => {}
            }
            o.u32(n.len() as u32).bytes(n);
        }
        o.0
    });
    let frames: Vec<Vec<u8>> = frames.collect();
    if keys.first() != Some(&1) || frames.iter().any(|f| f.is_empty()) {
        return Err(Error::Internal(
            "the video encoder left out a frame, or did not start with a key frame".into(),
        ));
    }
    // (some players want a clock finer than the frames)
    let finer = 10_000u32.div_ceil(v.fps.0.max(1));
    let mut video = Track::new(v.fps.0 * finer, v.fps.1 * finer, frames, Some(keys));
    let mut audio = a.map(|a| {
        let t = Track::new(a.rate, super::aac::PACKET, a.coded.packets, None);
        (t, a.coded.config, a.coded.priming, a.samples, a.channels)
    });

    let video_length = movie_ticks(video.ticks(), video.clock);
    let moov = |video: &Track, audio: &Option<(Track, Vec<u8>, u32, u64, u32)>, wide: bool| {
        let audio_length = audio.as_ref().map_or(0, |a| movie_ticks(a.3, a.0.clock));
        let mut o = Out::default();
        o.boxed(b"moov", |o| {
            o.full(b"mvhd", 0, |o| {
                o.u32s(&[0, 0, MOVIE_CLOCK as u32, video_length.max(audio_length), 0x10000]);
                // (full volume, then reserved)
                o.u16(0x100).u16(0).u32s(&[0, 0]).u32s(&UNITY).u32s(&[0; 6]);
                o.u32(2 + audio.is_some() as u32);
            });
            track(o, 1, video, video_length, 0, (v.w, v.h), (b"vide", "Video"), |o| {
                video.table(o, wide, |o| {
                    o.boxed(b"avc1", |o| {
                        o.u32(0).u16(0).u16(1).u32s(&[0; 4]);
                        o.u16(v.w as u16).u16(v.h as u16);
                        // (72 dots an inch, one frame a sample, no name, 24 bits of colour)
                        o.u32s(&[0x48_0000, 0x48_0000, 0]).u16(1).bytes(&[0; 32]);
                        o.u16(24).u16(0xffff);
                        o.boxed(b"avcC", |o| {
                            o.bytes(&avcc);
                        });
                        // (BT.709, limited range, as the stream itself says)
                        o.boxed(b"colr", |o| {
                            o.bytes(b"nclx").u16(1).u16(1).u16(1).u8(0);
                        });
                    });
                });
            });
            if let Some((t, config, priming, _, channels)) = audio {
                let bytes: u64 = t.samples.iter().map(|p| p.len() as u64).sum();
                let rate = (bytes * 8 * t.clock as u64 / t.ticks().max(1)) as u32;
                let most = t.samples.iter().map(|p| p.len()).max().unwrap_or(0) as u32;
                track(o, 2, t, audio_length, *priming, (0, 0), (b"soun", "Sound"), |o| {
                    t.table(o, wide, |o| {
                        o.boxed(b"mp4a", |o| {
                            o.u32(0).u16(0).u16(1).u32s(&[0, 0]);
                            o.u16(*channels as u16).u16(16).u32(0).u32(t.clock << 16);
                            o.full(b"esds", 0, |o| {
                                o.descriptor(3, |o| {
                                    o.u16(2).u8(0);
                                    o.descriptor(4, |o| {
                                        // (MPEG-4 audio; an audio stream; its buffer, most and mean bits a second)
                                        o.u8(0x40).u8(0x15).bytes(&most.to_be_bytes()[1..]);
                                        let peak = most as u64 * 8 * t.clock as u64 / t.each as u64;
                                        o.u32s(&[peak as u32, rate]);
                                        o.descriptor(5, |o| {
                                            o.bytes(config);
                                        });
                                    });
                                    o.descriptor(6, |o| {
                                        o.u8(2);
                                    });
                                });
                            });
                        });
                    });
                });
            }
            metadata(o, text, poster);
        });
        o.0
    };

    let mut head = Out::default();
    head.boxed(b"ftyp", |o| {
        o.bytes(b"isom").u32(0x200).bytes(b"isomiso2avc1mp41");
    });
    let total: u64 = video
        .samples
        .iter()
        .chain(audio.iter().flat_map(|a| &a.0.samples))
        .map(|s| s.len() as u64)
        .sum();
    // where each turn goes, after the index, whose size does not depend on the places in it
    let wide = total + (1 << 28) > u32::MAX as u64;
    let start = head.0.len() + moov(&video, &audio, wide).len() + 16;
    let mut at = start as u64;
    let mut order: Vec<(bool, usize)> = Vec::new();
    for k in 0.. {
        let (v, a) = (video.turn_bytes(k), audio.as_ref().and_then(|a| a.0.turn_bytes(k)));
        if v.is_none() && a.is_none() {
            break;
        }
        if let Some(n) = v {
            video.at.push(at);
            order.push((false, k));
            at += n;
        }
        if let (Some(n), Some(t)) = (a, &mut audio) {
            t.0.at.push(at);
            order.push((true, k));
            at += n;
        }
    }
    head.bytes(&moov(&video, &audio, wide));
    // (a box with a 64-bit size, as a long video may need)
    head.u32(1).bytes(b"mdat").bytes(&(total + 16).to_be_bytes());
    debug_assert_eq!(head.0.len(), start);
    out.write_all(&head.0)?;
    for (sound, k) in order {
        let t = match &audio {
            Some(a) if sound => &a.0,
            _ => &video,
        };
        for s in &t.samples[k * t.turn..((k + 1) * t.turn).min(t.samples.len())] {
            out.write_all(s)?;
        }
    }
    Ok(())
}

/// The metadata box: the workflow under `KEY`, and the picture shown in the video's place under `POSTER`.
fn metadata(o: &mut Out, text: &str, poster: &[u8]) {
    // (each value's kind: 1 is UTF-8 text, 13 a JPEG)
    let all = [(KEY, 1, text.as_bytes()), (POSTER, 13, poster)];
    let has: Vec<_> = all.into_iter().filter(|v| !v.2.is_empty()).collect();
    if has.is_empty() {
        return;
    }
    o.full(b"meta", 0, |o| {
        o.full(b"hdlr", 0, |o| {
            o.u32(0).bytes(b"mdta").u32s(&[0; 3]).u8(0);
        });
        o.full(b"keys", 0, |o| {
            o.u32(has.len() as u32);
            for (key, ..) in &has {
                o.boxed(b"mdta", |o| {
                    o.bytes(key);
                });
            }
        });
        o.boxed(b"ilst", |o| {
            // (each named by its key's number, from 1, and of no language)
            for (k, (_, kind, value)) in (1u32..).zip(&has) {
                o.boxed(&k.to_be_bytes(), |o| {
                    o.boxed(b"data", |o| {
                        o.u32s(&[*kind, 0]).bytes(value);
                    });
                });
            }
        });
    });
}

/// The most of a file's index this reads: hours of video come to a few megabytes.
const INDEX_MOST: u64 = 256 << 20;

/// A file's index (its `moov` box).
pub(super) fn index(f: &mut (impl Read + Seek)) -> Option<Vec<u8>> {
    index_at(f).map(|i| i.0)
}

/// A file's index, and where in the file it is.
fn index_at(f: &mut (impl Read + Seek)) -> Option<(Vec<u8>, u64)> {
    let mut at = 0;
    loop {
        f.seek(SeekFrom::Start(at)).ok()?;
        let mut h = [0u8; 16];
        f.read_exact(&mut h).ok()?;
        let size = match u32::from_be_bytes(h[..4].try_into().ok()?) {
            1 => u64::from_be_bytes(h[8..].try_into().ok()?),
            n => n as u64,
        };
        if &h[4..8] == b"moov" {
            // (as much as the file has: a size it does not have takes no memory)
            let n = size.checked_sub(8).filter(|n| *n <= INDEX_MOST)?;
            let mut b = Vec::new();
            f.seek(SeekFrom::Start(at + 8)).ok()?;
            f.take(n).read_to_end(&mut b).ok()?;
            return (b.len() as u64 == n).then_some((b, at + 8));
        }
        at = at.checked_add(size.max(8))?;
    }
}

/// What an index's metadata has under `key`.
fn value<'a>(moov: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let meta = child(moov, b"meta")?.get(4..)?;
    let place = boxes(child(meta, b"keys")?.get(8..)?).position(|(_, k)| k == key)? as u32 + 1;
    child(child(child(meta, b"ilst")?, &place.to_be_bytes())?, b"data")?.get(8..)
}

/// The workflow a video Pixelago saved carries, if any.
pub fn read_text(f: &mut (impl Read + Seek)) -> Option<String> {
    String::from_utf8(value(&index(f)?, KEY)?.to_vec()).ok()
}

/// The picture a video Pixelago saved carries to be shown in its place (a JPEG), if any, and the video's own size.
pub fn read_poster(f: &mut (impl Read + Seek)) -> Option<(Vec<u8>, [u32; 2])> {
    let moov = index(f)?;
    let jpeg = value(&moov, POSTER)?.to_vec();
    let stsd = [b"trak", b"mdia", b"minf", b"stbl", b"stsd"]
        .iter()
        .try_fold(&moov[..], |b, name| child(b, name))?;
    let size = child(stsd.get(8..)?, b"avc1")?.get(24..28)?;
    let side = |k: usize| u16::from_be_bytes([size[k], size[k + 1]]) as u32;
    Some((jpeg, [side(0), side(2)]))
}

/// How long a file's boxes say it is, where that is more than it has: it was cut short.
pub fn told_length(f: &mut (impl Read + Seek)) -> Option<u64> {
    let has = f.seek(SeekFrom::End(0)).ok()?;
    let mut at = 0u64;
    while at < has {
        f.seek(SeekFrom::Start(at)).ok()?;
        let mut h = [0u8; 16];
        f.read_exact(&mut h).ok()?;
        at = at.checked_add(match u32::from_be_bytes(h[..4].try_into().ok()?) {
            // (to the end of the file)
            0 => return None,
            1 => u64::from_be_bytes(h[8..].try_into().ok()?).max(16),
            n => n.max(8) as u64,
        })?;
    }
    (at > has && at < i64::MAX as u64).then_some(at)
}

/// Where in a file the names are of its tracks (`trak` boxes) that are not sound.
pub fn other_tracks(f: &mut (impl Read + Seek)) -> Vec<u64> {
    let Some((moov, start)) = index_at(f) else {
        return vec![];
    };
    let mut at = start;
    let mut out = Vec::new();
    for (name, inside) in boxes(&moov) {
        let handler = child(inside, b"mdia").and_then(|m| child(m, b"hdlr"));
        if &name == b"trak" && handler.and_then(|h| h.get(8..12)) != Some(b"soun") {
            out.push(at + 4);
        }
        at += inside.len() as u64 + 8;
    }
    out
}

/// Where a file's sound begins in what its first sound track decodes to, and how long it lasts, in seconds: what its edit
/// list leaves out is the encoder's own beginning and end. (The whole track, where it has no list.)
pub fn sound_span(f: &mut (impl Read + Seek)) -> Option<(f64, Option<f64>)> {
    let moov = index(f)?;
    let track = boxes(&moov).filter(|(n, _)| n == b"trak").find_map(|(_, t)| {
        let handler = child(child(t, b"mdia")?, b"hdlr")?.get(8..12)?;
        (handler == b"soun").then_some(t)
    })?;
    // (each of these boxes: its version, then two dates of 4 or 8 bytes, then its ticks a second)
    let clock = |b: &[u8]| {
        let at = if *b.first()? == 1 { 20 } else { 12 };
        Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?) as f64).filter(|c| *c > 0.0)
    };
    let (movie, media) = (
        clock(child(&moov, b"mvhd")?)?,
        clock(child(child(track, b"mdia")?, b"mdhd")?)?,
    );
    let list = child(child(track, b"edts")?, b"elst")?;
    let size = if *list.first()? == 1 { 8 } else { 4 };
    list.get(8..)?.chunks_exact(2 * size + 4).find_map(|edit| {
        let (lasts, start) = if size == 8 {
            let v = |at: usize| u64::from_be_bytes(std::array::from_fn(|i| edit[at + i]));
            (v(0) as f64, v(8) as i64)
        } else {
            let v = |at: usize| u32::from_be_bytes(std::array::from_fn(|i| edit[at + i]));
            (v(0) as f64, v(4) as i32 as i64)
        };
        // (a start of -1: nothing plays for that long)
        (start >= 0).then(|| (start as f64 / media, (lasts > 0.0).then_some(lasts / movie)))
    })
}

/// The boxes laid one after another in `b`: each one's name and contents.
pub(super) fn boxes(mut b: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(b.get(..4)?.try_into().ok()?) as usize;
        let name = b.get(4..8)?.try_into().ok()?;
        let inside = b.get(8..size)?;
        b = &b[size..];
        Some((name, inside))
    })
}

pub(super) fn child<'a>(b: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(b).find(|(n, _)| n == name).map(|(_, b)| b)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A whole small file with `poster` inside.
    pub fn file(poster: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut out, video(5), None, "", poster).unwrap();
        out
    }

    fn video(frames: usize) -> VideoTrack {
        let unit = |t: u8, n: usize| [vec![0, 0, 0, 1, t], vec![7; n]].concat();
        VideoTrack {
            w: 64,
            h: 32,
            fps: (24, 1),
            parameters: [vec![0, 0, 0, 1, 0x67, 100, 0, 30, 9], unit(0x68, 3)].concat(),
            frames: (0..frames)
                .map(|k| match k % 48 {
                    // (a key frame: with parameter sets the file's header has already)
                    0 => [unit(0x67, 4), unit(0x65, 40 + k)].concat(),
                    _ => unit(0x41, 10 + k),
                })
                .collect(),
        }
    }

    fn sound(packets: usize) -> AudioTrack {
        AudioTrack {
            rate: 32000,
            channels: 2,
            samples: (packets as u64 - 1) * 1024 - 100,
            coded: super::super::aac::Coded {
                packets: (0..packets).map(|k| vec![200; 20 + k]).collect(),
                config: vec![0x12, 0x90],
                priming: 1024,
            },
        }
    }

    /// The sound of a saved video reads back as it went in: at the same place, as long, and the same tone.
    #[test]
    fn a_saved_videos_sound_reads_back() {
        let n = 30_000;
        let tone = |k: usize| (k as f32 * 0.1).sin() * 0.5;
        let a = super::super::Audio {
            rate: 32_000,
            channels: vec![(0..n).map(tone).collect(), vec![0.0; n]],
        };
        let track = AudioTrack {
            rate: a.rate,
            channels: 2,
            samples: n as u64,
            coded: super::super::aac::encode(&a).unwrap(),
        };
        let mut out = Vec::new();
        write(&mut out, video(23), Some(track), "", b"").unwrap();
        let path = std::env::temp_dir().join(format!("pixelago-sound-{}.mp4", std::process::id()));
        std::fs::write(&path, &out).unwrap();
        let b = crate::sound::read(&path);
        std::fs::remove_file(&path).unwrap();
        let b = b.unwrap();
        assert_eq!((b.rate, b.channels.len()), (32_000, 2));
        assert!(b.channels[0].len().abs_diff(n) <= 1, "{}", b.channels[0].len());
        let worst = (2000..n - 2000)
            .map(|k| (b.channels[0][k] - tone(k)).abs())
            .fold(0.0, f32::max);
        assert!(worst < 0.02, "{worst}");
        assert!(b.channels[1].iter().all(|v| v.abs() < 0.02));
        assert!(crate::sound::check(out).is_ok());
    }

    fn be(b: &[u8], at: usize) -> usize {
        u32::from_be_bytes(b[at..at + 4].try_into().unwrap()) as usize
    }

    fn path<'a>(b: &'a [u8], names: &[&[u8; 4]]) -> &'a [u8] {
        names.iter().fold(b, |b, n| child(b, n).unwrap())
    }

    /// A track's samples as its tables find them in the file.
    fn samples(file: &[u8], trak: &[u8]) -> Vec<Vec<u8>> {
        let t = path(trak, &[b"mdia", b"minf", b"stbl"]);
        let (sizes, turns, runs) = (
            child(t, b"stsz").unwrap(),
            child(t, b"stco").unwrap(),
            child(t, b"stsc").unwrap(),
        );
        let runs: Vec<(usize, usize)> = (0..be(runs, 4))
            .map(|k| (be(runs, 8 + 12 * k), be(runs, 12 + 12 * k)))
            .collect();
        let mut out = Vec::new();
        for turn in 1..=be(turns, 4) {
            let n = runs.iter().rev().find(|r| r.0 <= turn).unwrap().1;
            let mut at = be(turns, 4 + 4 * turn);
            for _ in 0..n {
                let size = be(sizes, 12 + 4 * out.len());
                out.push(file[at..at + size].to_vec());
                at += size;
            }
        }
        assert_eq!(out.len(), be(sizes, 8));
        out
    }

    #[test]
    fn the_tables_find_every_sample() {
        for (n, packets) in [(1, 1), (12, 17), (100, 131), (124, 162)] {
            let (v, a) = (video(n), sound(packets.max(2)));
            let packets = a.coded.packets.clone();
            let mut file = Vec::new();
            write(&mut file, video(n), Some(a), "{\"a\": 1}", b"a jpeg").unwrap();
            let moov = child(&file, b"moov").unwrap();
            let traks: Vec<&[u8]> = boxes(moov).filter(|b| &b.0 == b"trak").map(|b| b.1).collect();
            assert_eq!(traks.len(), 2);
            let got = samples(&file, traks[0]);
            for (k, (got, f)) in got.iter().zip(&v.frames).enumerate() {
                let own = *nals(f).last().unwrap();
                assert_eq!(got[..4], (own.len() as u32).to_be_bytes(), "frame {k}");
                assert_eq!(&got[4..], own, "frame {k}: its picture alone, not the parameter sets");
            }
            assert_eq!(got.len(), n);
            assert_eq!(samples(&file, traks[1]), packets);
            let keys = path(traks[0], &[b"mdia", b"minf", b"stbl", b"stss"]);
            let keys: Vec<usize> = (0..be(keys, 4)).map(|k| be(keys, 8 + 4 * k)).collect();
            assert_eq!(keys, (0..n).step_by(48).map(|k| k + 1).collect::<Vec<_>>());
            assert_eq!(
                read_text(&mut std::io::Cursor::new(&file)).as_deref(),
                Some("{\"a\": 1}")
            );
            assert_eq!(
                read_poster(&mut std::io::Cursor::new(&file)),
                Some((b"a jpeg".to_vec(), [64, 32]))
            );
        }
    }

    #[test]
    fn a_silent_video_and_one_with_no_workflow() {
        let mut file = Vec::new();
        write(&mut file, video(5), None, "", b"").unwrap();
        let moov = child(&file, b"moov").unwrap();
        assert_eq!(boxes(moov).filter(|b| &b.0 == b"trak").count(), 1);
        assert_eq!(read_text(&mut std::io::Cursor::new(&file)), None);
        for junk in [&b""[..], b"not a video at all", &file[..40], &[0; 64]] {
            assert_eq!(read_text(&mut std::io::Cursor::new(junk)), None);
            assert_eq!(read_poster(&mut std::io::Cursor::new(junk)), None);
        }
        // (a picture and no workflow)
        let mut file = Vec::new();
        write(&mut file, video(5), None, "", b"a jpeg").unwrap();
        assert_eq!(read_text(&mut std::io::Cursor::new(&file)), None);
        assert!(read_poster(&mut std::io::Cursor::new(&file)).is_some());
        // (cut short in its index)
        assert_eq!(read_poster(&mut std::io::Cursor::new(&file[..200])), None);
        assert!(write(&mut Vec::new(), video(0), None, "", b"").is_err());
    }

    #[test]
    fn nal_units_are_split_at_either_start_code() {
        let b = [0, 0, 0, 1, 0x67, 1, 0, 0, 1, 0x68, 2, 0, 0, 0, 1, 0x65, 0, 3, 0];
        assert_eq!(nals(&b), [&[0x67, 1][..], &[0x68, 2], &[0x65, 0, 3]]);
        assert!(nals(&[1, 2, 3]).is_empty());
    }
}
