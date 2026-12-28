//! The picture and sound tracks of an MP4 or MOV file (ISO/IEC 14496-12, -14 and -15), for the engine and for the app
//! that plays it: where each frame's data are, when each is shown, how the picture is turned, and which frames make a
//! video of one steady rate between two times.
//!
//! A phone's video is not steady (its frames come as the light allows), and nothing here plays one that is not: such a
//! video is told at its usual rate, a frame shown again where the next is late and left out where two fall together,
//! so it lasts as long and stays with its sound.

use std::io::{Read, Seek, SeekFrom};

/// What the frames are compressed as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    Hevc,
    Vp9,
    Av1,
}

impl Codec {
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "H.265 (HEVC)",
            Codec::Vp9 => "VP9",
            Codec::Av1 => "AV1",
        }
    }
}

/// One frame's data in the file, in decoding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sample {
    at: u64,
    size: u32,
    /// when it is shown, in the track's ticks
    time: i64,
    /// decoding can start here
    key: bool,
}

/// How a picture's colours are told: the numbers of ITU-T H.273, and whether its values use the full range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Colour {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full: bool,
}

/// A file's first picture track.
#[derive(Debug)]
pub struct Track {
    pub codec: Codec,
    /// the stream's parameters, as the decoder takes them before the first frame
    pub setup: Vec<u8>,
    /// the bytes of the length before each NAL unit (0: the codec has none)
    lengths: usize,
    clock: u32,
    samples: Vec<Sample>,
    /// what its edit list shows: from this tick, for so many
    first: i64,
    lasts: Option<i64>,
    /// quarter turns clockwise to stand it up
    pub turn: u8,
    /// what the file says, for a stream that does not
    pub colour: Option<Colour>,
}

/// The frames to show, one after the other at a steady rate.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub fps: (u32, u32),
    /// the time of the frame each shows, in the track's ticks, never falling
    pub show: Vec<i64>,
    /// the samples to decode for them, first and past the last
    pub decode: (usize, usize),
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// The entries of a table box (its version and flags, their count, then `size` bytes each).
fn rows<'a>(stbl: &'a [u8], name: &[u8; 4], size: usize) -> Option<std::slice::ChunksExact<'a, u8>> {
    let b = child(stbl, name)?;
    let n = (u32_at(b, 4)? as usize).min(b.len().saturating_sub(8) / size);
    Some(b[8..8 + n * size].chunks_exact(size))
}

const START: [u8; 4] = [0, 0, 0, 1];

/// The parameter sets of an `avcC` box, each after a start code, and the bytes of a unit's length.
fn avc(b: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    let mut at = 5;
    for mask in [31, 255] {
        let n = b.get(at)? & mask;
        at += 1;
        for _ in 0..n {
            let size = u16_at(b, at)? as usize;
            out.extend(START);
            out.extend(b.get(at + 2..at + 2 + size)?);
            at += 2 + size;
        }
    }
    Some((out, (b[4] & 3) as usize + 1))
}

/// The same of an `hvcC` box.
fn hevc(b: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    let mut at = 23;
    for _ in 0..*b.get(22)? {
        let n = u16_at(b, at + 1)?;
        at += 3;
        for _ in 0..n {
            let size = u16_at(b, at)? as usize;
            out.extend(START);
            out.extend(b.get(at + 2..at + 2 + size)?);
            at += 2 + size;
        }
    }
    Some((out, (b[21] & 3) as usize + 1))
}

/// Why a file has no picture track to read, or the track.
pub fn track(f: &mut (impl Read + Seek)) -> Result<Track, String> {
    let moov = index(f).ok_or("it is not an MP4 or MOV file, or it was cut short")?;
    let mut why = "it has no pictures, only sound".to_string();
    for (_, t) in boxes(&moov).filter(|(n, _)| n == b"trak") {
        let media = child(t, b"mdia").unwrap_or(&[]);
        if child(media, b"hdlr").and_then(|h| h.get(8..12)) != Some(b"vide") {
            continue;
        }
        match read_track(&moov, t, media) {
            Some(Ok(t)) if t.samples.is_empty() => {
                why = if child(&moov, b"mvex").is_some() {
                    "it is a fragmented MP4, which is not read here: save it again as an ordinary MP4".into()
                } else {
                    "it has no frames".into()
                };
            }
            Some(Ok(t)) => return Ok(t),
            Some(Err(e)) => why = e,
            None => why = "its index is damaged".into(),
        }
    }
    Err(why)
}

fn read_track(moov: &[u8], trak: &[u8], media: &[u8]) -> Option<Result<Track, String>> {
    let stbl = child(child(media, b"minf")?, b"stbl")?;
    let (kind, entry) = boxes(child(stbl, b"stsd")?.get(8..)?).next()?;
    let codec = match &kind {
        b"avc1" | b"avc3" => Codec::H264,
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => Codec::Hevc,
        b"vp09" => Codec::Vp9,
        b"av01" => Codec::Av1,
        other => {
            let name = match other {
                b"apch" | b"apcn" | b"apcs" | b"apco" | b"ap4h" | b"ap4x" => "ProRes".to_string(),
                b"mp4v" => "MPEG-4 Part 2".to_string(),
                b"jpeg" | b"mjpa" | b"mjpb" => "Motion JPEG".to_string(),
                n => format!("{:?}", String::from_utf8_lossy(n)),
            };
            return Some(Err(format!(
                "its pictures are {name}, and a graphics card decodes H.264, H.265 (HEVC), VP9 and AV1"
            )));
        }
    };
    // (the picture's own fields, then boxes)
    let inside = entry.get(78..)?;
    let (setup, lengths) = match codec {
        Codec::H264 => avc(child(inside, b"avcC")?)?,
        Codec::Hevc => hevc(child(inside, b"hvcC")?)?,
        Codec::Vp9 => (vec![], 0),
        Codec::Av1 => (child(inside, b"av1C")?.get(4..)?.to_vec(), 0),
    };
    let colour = child(inside, b"colr").and_then(|c| {
        let one = |k: usize| u16_at(c, 4 + 2 * k).map(|v| v.min(255) as u8);
        matches!(c.get(..4)?, b"nclx" | b"nclc").then_some(Colour {
            primaries: one(0)?,
            transfer: one(1)?,
            matrix: one(2)?,
            full: &c[..4] == b"nclx" && c.get(10).is_some_and(|b| b >> 7 == 1),
        })
    });

    // (the header boxes: a version, two dates of 4 or 8 bytes, then the ticks a second)
    let clock = |b: &[u8]| u32_at(b, if *b.first()? == 1 { 20 } else { 12 }).filter(|c| *c > 0);
    let (movie, clock) = (clock(child(moov, b"mvhd")?)?, clock(child(media, b"mdhd")?)?);
    let samples = samples(stbl)?;
    let (mut first, mut lasts) = (samples.iter().map(|s| s.time).min().unwrap_or(0), None);
    if let Some(list) = child(trak, b"edts").and_then(|e| child(e, b"elst")) {
        let wide = *list.first()? == 1;
        for edit in list.get(8..)?.chunks_exact(if wide { 20 } else { 12 }) {
            let (long, from) = if wide {
                (u64_at(edit, 0)?, u64_at(edit, 8)? as i64)
            } else {
                (u32_at(edit, 0)? as u64, u32_at(edit, 4)? as i32 as i64)
            };
            // (from -1: nothing is shown for that long)
            if from >= 0 {
                first = from;
                let ticks = long as f64 / movie as f64 * clock as f64;
                lasts = (long > 0).then_some(ticks.round() as i64);
                break;
            }
        }
    }
    let turn = child(trak, b"tkhd").and_then(|h| {
        let at = if *h.first()? == 1 { 52 } else { 40 };
        let m = |k: usize| u32_at(h, at + 4 * k).map(|v| (v as i32).signum());
        Some(match (m(0)?, m(1)?, m(3)?, m(4)?) {
            (0, 1, -1, 0) => 1,
            (-1, 0, 0, -1) => 2,
            (0, -1, 1, 0) => 3,
            _ => 0,
        })
    });
    Some(Ok(Track {
        codec,
        setup,
        lengths,
        clock,
        samples,
        first,
        lasts,
        turn: turn.unwrap_or(0),
        colour,
    }))
}

/// The samples as a track's tables tell them.
fn samples(stbl: &[u8]) -> Option<Vec<Sample>> {
    let sizes = child(stbl, b"stsz")?;
    let (same, count) = (u32_at(sizes, 4)?, u32_at(sizes, 8)? as usize);
    // (as many as have a size told; of one size for all, no more than a day of them at 120 a second)
    let count = if same == 0 {
        count.min((sizes.len() - 12) / 4)
    } else {
        count.min(24 * 3600 * 120)
    };
    let places: Vec<u64> = match rows(stbl, b"stco", 4) {
        Some(r) => r.map(|b| u32_at(b, 0).unwrap_or(0) as u64).collect(),
        None => rows(stbl, b"co64", 8)?.map(|b| u64_at(b, 0).unwrap_or(0)).collect(),
    };
    let runs: Vec<(usize, usize)> = rows(stbl, b"stsc", 12)?
        .map(|b| (u32_at(b, 0).unwrap_or(0) as usize, u32_at(b, 4).unwrap_or(0) as usize))
        .collect();
    let mut out = Vec::with_capacity(count);
    let mut run = 0;
    'all: for (k, place) in places.iter().enumerate() {
        while runs.get(run + 1).is_some_and(|r| r.0 <= k + 1) {
            run += 1;
        }
        let mut at = *place;
        for _ in 0..runs.get(run)?.1 {
            if out.len() == count {
                break 'all;
            }
            let size = if same == 0 {
                u32_at(sizes, 12 + 4 * out.len())?
            } else {
                same
            };
            out.push(Sample {
                at,
                size,
                time: 0,
                key: false,
            });
            at = at.checked_add(size as u64)?;
        }
    }
    let n = out.len();
    let mut time = 0i64;
    let mut each = rows(stbl, b"stts", 8)?.flat_map(|b| {
        let (n, d) = (u32_at(b, 0).unwrap_or(0), u32_at(b, 4).unwrap_or(0));
        std::iter::repeat_n(d as i64, n as usize)
    });
    for s in &mut out {
        s.time = time;
        time = time.checked_add(each.next().unwrap_or(0))?;
    }
    if let Some(late) = rows(stbl, b"ctts", 8) {
        let late = late.flat_map(|b| {
            let (n, d) = (u32_at(b, 0).unwrap_or(0), u32_at(b, 4).unwrap_or(0));
            std::iter::repeat_n(d as i32 as i64, n as usize)
        });
        for (s, late) in out.iter_mut().zip(late) {
            s.time += late;
        }
    }
    match rows(stbl, b"stss", 4) {
        Some(keys) => {
            for k in keys {
                let k = u32_at(k, 0).unwrap_or(0) as usize;
                if (1..=n).contains(&k) {
                    out[k - 1].key = true;
                }
            }
        }
        None => out.iter_mut().for_each(|s| s.key = true),
    }
    Some(out)
}

/// The most of a file's index this reads: hours of video come to a few megabytes.
const INDEX_MOST: u64 = 256 << 20;

/// A file's index (its `moov` box).
pub fn index(f: &mut (impl Read + Seek)) -> Option<Vec<u8>> {
    index_at(f).map(|i| i.0)
}

/// A file's index, and where in the file it is.
pub fn index_at(f: &mut (impl Read + Seek)) -> Option<(Vec<u8>, u64)> {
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

/// A file's first sound track, where its sound is AAC: each sample a packet of it.
#[derive(Debug)]
pub struct SoundTrack {
    /// what the decoder is told first (an AudioSpecificConfig, ISO/IEC 14496-3)
    pub setup: Vec<u8>,
    clock: u32,
    samples: Vec<Sample>,
    /// where the sound begins in what the track decodes to, and how long it lasts, in seconds (`sound_span`)
    pub span: (f64, Option<f64>),
}

/// None: the file has no sound track. An error says what its sound is.
pub fn sound_track(f: &mut (impl Read + Seek)) -> Result<Option<SoundTrack>, String> {
    let moov = index(f).ok_or("it is not an MP4 or MOV file, or it was cut short")?;
    let track = boxes(&moov).filter(|(n, _)| n == b"trak").find_map(|(_, t)| {
        let media = child(t, b"mdia")?;
        (child(media, b"hdlr")?.get(8..12)? == b"soun").then_some(media)
    });
    let Some(media) = track else { return Ok(None) };
    let read = || {
        let stbl = child(child(media, b"minf")?, b"stbl")?;
        let (kind, entry) = boxes(child(stbl, b"stsd")?.get(8..)?).next()?;
        let head = child(media, b"mdhd")?;
        let clock = u32_at(head, if *head.first()? == 1 { 20 } else { 12 }).filter(|c| *c > 0)?;
        Some((kind, aac(&kind, entry), clock, samples(stbl)?))
    };
    let (kind, setup, clock, samples) = read().ok_or("its index is damaged")?;
    let Some(setup) = setup else {
        let kind = String::from_utf8_lossy(&kind).trim().to_string();
        return Err(format!("its sound is not AAC (it is {kind:?})"));
    };
    Ok(Some(SoundTrack {
        setup,
        clock,
        samples,
        span: sound_span(f).unwrap_or((0.0, None)),
    }))
}

/// The AudioSpecificConfig in a sound track's description, if its sound is AAC.
fn aac(kind: &[u8; 4], entry: &[u8]) -> Option<Vec<u8>> {
    if kind != b"mp4a" {
        return None;
    }
    // (its own fields, more of them in QuickTime's later versions, which may put its boxes in one of their own)
    let own = match u16_at(entry, 8)? {
        1 => 44,
        2 => 64,
        _ => 28,
    };
    let inside = entry.get(own..)?;
    let esds = child(inside, b"esds").or_else(|| child(child(inside, b"wave")?, b"esds"))?;
    // descriptors, one within the other: a tag, a length in groups of 7 bits, and what it holds
    fn open(b: &[u8], tag: u8) -> Option<&[u8]> {
        let b = b.strip_prefix(&[tag])?;
        let n = b.iter().take(4).take_while(|v| **v & 0x80 != 0).count() + 1;
        let long = b.get(..n)?.iter().fold(0usize, |l, v| l << 7 | (*v & 0x7f) as usize);
        b.get(n..)?.get(..long)
    }
    let stream = open(esds.get(4..)?, 3)?;
    let flags = *stream.get(2)?;
    let mut at = 3;
    if flags & 0x80 != 0 {
        at += 2;
    }
    if flags & 0x40 != 0 {
        at += 1 + *stream.get(at)? as usize;
    }
    if flags & 0x20 != 0 {
        at += 2;
    }
    let decoder = open(stream.get(at..)?, 4)?;
    // (0x40: AAC; its bit rates and more follow)
    (*decoder.first()? == 0x40).then(|| open(decoder.get(13..)?, 5).map(<[u8]>::to_vec))?
}

impl SoundTrack {
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// When packet `k` begins, in seconds of the track.
    pub fn time(&self, k: usize) -> f64 {
        self.samples[k].time as f64 / self.clock as f64
    }

    /// The packet that sounds at a time of the track (the last where the track is over by then).
    pub fn at(&self, seconds: f64) -> usize {
        let n = self
            .samples
            .partition_point(|s| s.time as f64 <= seconds * self.clock as f64);
        n.saturating_sub(1)
    }

    /// Packet `k`. None where the file ends before it.
    pub fn read(&self, f: &mut (impl Read + Seek), k: usize) -> std::io::Result<Option<Vec<u8>>> {
        let s = self.samples[k];
        f.seek(SeekFrom::Start(s.at))?;
        let mut b = Vec::new();
        f.take(s.size as u64).read_to_end(&mut b)?;
        Ok((b.len() == s.size as usize).then_some(b))
    }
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
pub fn boxes(mut b: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(b.get(..4)?.try_into().ok()?) as usize;
        let name = b.get(4..8)?.try_into().ok()?;
        let inside = b.get(8..size)?;
        b = &b[size..];
        Some((name, inside))
    })
}

pub fn child<'a>(b: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(b).find(|(n, _)| n == name).map(|(_, b)| b)
}

/// The rates videos are made at.
const RATES: [(u32, u32); 12] = [
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (48, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (100, 1),
    (120000, 1001),
    (120, 1),
];

/// `rate` as a fraction: one videos are made at where it is as good as that, else to a thousandth.
fn fraction(rate: f64) -> (u32, u32) {
    let off = |r: &(u32, u32)| (r.0 as f64 / r.1 as f64 / rate - 1.0).abs();
    let near = RATES.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
    match near {
        Some(r) if off(r) < 4e-4 => *r,
        _ => reduced((rate * 1000.0).round().clamp(1.0, 1e6) as u32, 1000),
    }
}

fn reduced(a: u32, b: u32) -> (u32, u32) {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x, b / x)
}

impl Track {
    /// How many samples it has: a frame each.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// The sample to decode from for the frame shown at `time`: the last key frame shown no later, and before it in the
    /// file.
    fn key_before(&self, time: i64) -> usize {
        (0..=self.samples.iter().position(|s| s.time == time).unwrap_or(0))
            .rev()
            .find(|k| self.samples[*k].key && self.samples[*k].time <= time)
            .unwrap_or(0)
    }

    /// The samples to decode for the frames `plan` shows from its `i`th on.
    pub fn decode_from(&self, plan: &Plan, i: usize) -> usize {
        plan.show.get(i).map_or(plan.decode.1, |t| self.key_before(*t))
    }

    /// The frames shown from `start` seconds on, for `length` seconds (none: to the end).
    pub fn plan(&self, start: f64, length: Option<f64>) -> Result<Plan, String> {
        let clock = self.clock as f64;
        let mut times: Vec<i64> = self.samples.iter().map(|s| s.time).collect();
        times.sort_unstable();
        times.dedup();
        // half of what a frame usually lasts: a time that close to a frame's is the frame's
        let mut steps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        steps.sort_unstable();
        let usual = steps.get(steps.len() / 2).copied().unwrap_or(self.clock as i64).max(1);
        let from = self.first + (start * clock).round() as i64;
        let mut to = self.lasts.map_or(i64::MAX, |l| self.first.saturating_add(l));
        if let Some(l) = length {
            to = to.min(from + (l * clock).round() as i64);
        }
        let begin = times.partition_point(|t| *t < from - usual / 2);
        let end = if to == i64::MAX {
            times.len()
        } else {
            times.partition_point(|t| *t < to - usual / 2)
        };
        if begin >= end {
            let last = times.last().map_or(0, |t| t + usual);
            let long = self.lasts.unwrap_or(last - self.first) as f64 / clock;
            return Err(format!("it is {long:.2} seconds long, and no frame of it is asked for"));
        }
        let times = &times[begin..end];
        // the mean step, where every frame is within half of one of its place
        let n = times.len();
        let span = (times[n - 1] - times[0]) as f64;
        let mean = if n > 1 { span / (n - 1) as f64 } else { usual as f64 };
        let steady = |step: f64| {
            (times.iter().enumerate()).all(|(k, t)| ((t - times[0]) as f64 - k as f64 * step).abs() <= step / 2.0)
        };
        let (fps, show) = if times.windows(2).all(|w| w[1] - w[0] == usual) && usual <= u32::MAX as i64 {
            (reduced(self.clock, usual as u32), times.to_vec())
        } else if steady(mean) {
            (fraction(clock / mean), times.to_vec())
        } else {
            let fps = fraction(clock / usual as f64);
            let step = clock * fps.1 as f64 / fps.0 as f64;
            // (no more frames than one for every step the file could have)
            let count = (span / step).round() as usize + 1;
            if count > 100 * n + 1000 {
                return Err("its frames are too far apart in time to be a video".into());
            }
            let mut k = 0;
            let show = (0..count).map(|i| {
                let at = times[0] as f64 + (i as f64 + 0.5) * step;
                while k + 1 < n && (times[k + 1] as f64) < at {
                    k += 1;
                }
                times[k]
            });
            (fps, show.collect())
        };
        let (first, last) = (times[0], times[n - 1]);
        let whole = self.samples.len();
        let decode = (
            self.key_before(first),
            (self.samples.iter().rposition(|s| s.time <= last)).map_or(whole, |k| k + 1),
        );
        Ok(Plan { fps, show, decode })
    }

    /// The data of sample `k` as the decoder takes them, and when it is shown. None where the file ends before it.
    pub fn read(&self, f: &mut (impl Read + Seek), k: usize) -> std::io::Result<Option<(Vec<u8>, i64)>> {
        let s = self.samples[k];
        f.seek(SeekFrom::Start(s.at))?;
        let mut b = Vec::new();
        f.take(s.size as u64).read_to_end(&mut b)?;
        if b.len() < s.size as usize {
            return Ok(None);
        }
        if self.lengths == 0 {
            return Ok(Some((b, s.time)));
        }
        // a start code in the place of each unit's length
        let mut out = Vec::with_capacity(b.len() + 64);
        let mut b = &b[..];
        while b.len() > self.lengths {
            let n = b[..self.lengths].iter().fold(0usize, |n, v| n << 8 | *v as usize);
            b = &b[self.lengths..];
            // (a damaged length: what there is, for the decoder to make of it what it can)
            let n = n.min(b.len());
            out.extend(START);
            out.extend(&b[..n]);
            b = &b[n..];
        }
        Ok(Some((out, s.time)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track_of(clock: u32, times: &[i64], keys: &[usize]) -> Track {
        Track {
            codec: Codec::H264,
            setup: vec![],
            lengths: 4,
            clock,
            samples: (times.iter().enumerate())
                .map(|(k, t)| Sample {
                    at: 0,
                    size: 0,
                    time: *t,
                    key: keys.contains(&k),
                })
                .collect(),
            first: *times.iter().min().unwrap(),
            lasts: None,
            turn: 0,
            colour: None,
        }
    }

    #[test]
    fn a_part_starts_at_the_key_frame_before_it() {
        // two groups of four, the third frame of each shown before the second
        let order = [0, 2, 1, 3, 4, 6, 5, 7].map(|k| k * 1001 + 2002);
        let t = track_of(30000, &order, &[0, 4]);
        let all = t.plan(0.0, None).unwrap();
        assert_eq!((all.fps, all.decode), ((30000, 1001), (0, 8)));
        assert_eq!(all.show, (2..10).map(|k| k * 1001).collect::<Vec<_>>());
        let p = t.plan(5.0 * 1001.0 / 30000.0, None).unwrap();
        assert_eq!((p.show[0], p.show.len(), p.decode), (7 * 1001, 3, (4, 8)));
        let p = t.plan(0.0, Some(0.1)).unwrap();
        assert_eq!((p.show.len(), p.decode), (3, (0, 3)));
        // (within a frame of a frame's time is the frame)
        let p = t.plan(0.03, Some(0.07)).unwrap();
        assert_eq!(p.show, [3 * 1001, 4 * 1001]);
        assert!(t.plan(3.0, None).is_err());
    }

    #[test]
    fn times_told_in_thousandths_are_a_steady_rate() {
        let times: Vec<i64> = (0..100).map(|k| (k as f64 * 1000.0 / 30.0).round() as i64).collect();
        let p = track_of(1000, &times, &[0]).plan(0.0, None).unwrap();
        assert_eq!((p.fps, &p.show), ((30, 1), &times));
        let times: Vec<i64> = (0..100).map(|k| (k as f64 * 1001.0 / 24.0).round() as i64).collect();
        assert_eq!(track_of(1000, &times, &[0]).plan(0.0, None).unwrap().fps, (24000, 1001));
    }

    #[test]
    fn an_unsteady_video_lasts_as_long() {
        // a second at 30 a second, a second with every other frame missing, and two frames nearly together
        let mut times: Vec<i64> = (0..30).map(|k| k * 20).collect();
        times.extend((15..30).map(|k| k * 40));
        times.extend([1200, 1201, 1220]);
        let p = track_of(600, &times, &[0]).plan(0.0, None).unwrap();
        assert_eq!((p.fps, p.show.len()), ((30, 1), 62));
        assert_eq!(p.show[..30], times[..30]);
        assert_eq!(p.show[30..34], [600, 600, 640, 640]);
        assert_eq!(p.show[60..], [1201, 1220]);
        assert!(p.show.windows(2).all(|w| w[0] <= w[1]));
        // (two frames a day apart)
        assert!(
            track_of(600, &[0, 20, 40, 60, 600 * 86400], &[0])
                .plan(0.0, None)
                .is_err()
        );
    }

    #[test]
    fn rates_are_the_ones_videos_are_made_at() {
        assert_eq!(fraction(23.9761), (24000, 1001));
        assert_eq!(fraction(24.0001), (24, 1));
        assert_eq!(fraction(15.0), (15, 1));
        assert_eq!(fraction(12.5), (25, 2));
        assert_eq!(reduced(12800, 512), (25, 1));
    }
}
