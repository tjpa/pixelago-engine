//! Sound files: reading a WAV, reading the compressed kinds with the `symphonia` crate, and taking a sound to another
//! rate.

use std::borrow::Cow;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use symphonia::core::errors::Error as Coded;
use symphonia::core::formats::TrackType;
use symphonia::core::io::{MediaSource, MediaSourceStream};

use crate::error::{Error, Result};
use crate::video::Audio;

/// What a file that begins with `head` is, as a sound: the extension it is kept under (none: no sound read here).
pub fn kind(head: &[u8]) -> Option<&'static str> {
    match head {
        h if is_wav(h) => Some("wav"),
        h if h.starts_with(b"fLaC") => Some("flac"),
        h if h.starts_with(b"OggS") => Some("ogg"),
        h if h.get(4..8) == Some(b"ftyp") => Some(if h.get(8..11) == Some(b"M4A") { "m4a" } else { "mp4" }),
        // (tags, or a frame of layer III)
        h if h.starts_with(b"ID3") => Some("mp3"),
        [0xff, b, ..] if b & 0xe6 == 0xe2 => Some("mp3"),
        _ => None,
    }
}

/// The sound in a file: a WAV, MP3, FLAC or Ogg Vorbis, or the AAC in an M4A or a video.
pub fn read(path: &Path) -> Result<Audio> {
    let fail = |e: std::io::Error| Error::Shape(e.to_string());
    let mut f = std::fs::File::open(path).map_err(fail)?;
    let mut head = Vec::new();
    f.by_ref().take(12).read_to_end(&mut head).map_err(fail)?;
    f.seek(SeekFrom::Start(0)).map_err(fail)?;
    if is_wav(&head) {
        return read_wav(&std::fs::read(path).map_err(fail)?);
    }
    decode(f, &head, MOST)
}

/// Why `bytes` are not a sound file this engine reads, if they are not (a compressed one is decoded only to its first
/// samples).
pub fn check(bytes: Vec<u8>) -> Result<()> {
    if is_wav(&bytes) {
        return read_wav(&bytes).map(|_| ());
    }
    let head = bytes[..bytes.len().min(12)].to_vec();
    decode(Cursor::new(bytes), &head, 1).map(|_| ())
}

/// The most samples taken from a compressed file, all its channels' together: 2 GB of them, 90 minutes in stereo at
/// 48 kHz.
const MOST: usize = 512 << 20;

/// A compressed file's sound, decoded until there are `most` samples.
fn decode(mut f: impl MediaSource + 'static, head: &[u8], most: usize) -> Result<Audio> {
    let bad = |why: &str| Error::Shape(format!("not a sound this engine reads: {why}"));
    let Some(kind) = kind(head) else {
        return Err(bad("it is not a WAV, MP3, FLAC, Ogg or MP4 file"));
    };
    let (span, hidden, length) = match kind {
        "mp4" | "m4a" => (
            crate::video::sound_span(&mut f),
            crate::video::other_tracks(&mut f),
            crate::video::told_length(&mut f),
        ),
        _ => (None, vec![], None),
    };
    f.seek(SeekFrom::Start(0)).map_err(|e| bad(&e.to_string()))?;
    let f = Hiding {
        f,
        hidden,
        length,
        at: 0,
    };
    let stream = MediaSourceStream::new(Box::new(f), Default::default());
    let mut file = symphonia::default::get_probe()
        .probe(&Default::default(), stream, Default::default(), Default::default())
        .map_err(|e| bad(&e.to_string()))?;
    let track = file
        .default_track(TrackType::Audio)
        .ok_or_else(|| bad("there is no sound in it"))?;
    let id = track.id;
    let coded = (track.codec_params.as_ref())
        .and_then(|p| p.audio())
        .ok_or_else(|| bad("its sound is of an unknown kind"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(coded, &Default::default())
        .map_err(|_| bad("its sound is compressed in a way that is not read here (Opus, for one)"))?;
    let (mut rate, mut channels, mut part) = (0, Vec::<Vec<f32>>::new(), Vec::new());
    loop {
        let packet = match file.next_packet() {
            Ok(Some(p)) => p,
            // (a file cut short: what there is)
            Ok(None) | Err(Coded::IoError(_) | Coded::DecodeError(_) | Coded::ResetRequired) => break,
            Err(e) => return Err(bad(&e.to_string())),
        };
        if packet.track_id != id {
            continue;
        }
        let sound = match decoder.decode(&packet) {
            Ok(s) => s,
            // (a damaged packet is left out)
            Err(Coded::DecodeError(_) | Coded::IoError(_)) => continue,
            Err(e) => return Err(bad(&e.to_string())),
        };
        if sound.frames() == 0 {
            continue;
        }
        sound.copy_to_vecs_planar::<f32>(&mut part);
        if channels.is_empty() {
            rate = sound.spec().rate();
            channels = vec![vec![]; part.len()];
        } else if channels.len() != part.len() || rate != sound.spec().rate() {
            return Err(bad("its rate or its channels change on the way"));
        }
        for (all, new) in channels.iter_mut().zip(&part) {
            all.extend(new.iter().map(|v| finite(*v)));
        }
        if channels.len() * channels[0].len() >= most {
            if most == MOST {
                return Err(bad("it is too long: at most 90 minutes in stereo"));
            }
            break;
        }
    }
    if let (Some((start, lasts)), false) = (span, most < MOST) {
        let at = |s: f64| (s * rate as f64).round() as usize;
        for c in &mut channels {
            c.truncate(lasts.map_or(c.len(), |l| at(start + l)));
            c.drain(..at(start).min(c.len()));
        }
    }
    if channels.is_empty() || channels[0].is_empty() || !(1..=MAX_RATE).contains(&rate) {
        return Err(bad("it has no samples"));
    }
    Ok(Audio { rate, channels })
}

/// A file with some of its boxes' names read as "free", which says there is nothing in them: a video's picture track, so
/// that nothing about it can keep its sound from being read. And one cut short is as long as its boxes say it is, with
/// zeros where it ends: the reader takes a box that does not end for no box at all.
struct Hiding<F> {
    f: F,
    /// where the names are
    hidden: Vec<u64>,
    /// of a file cut short, the length it should have
    length: Option<u64>,
    at: u64,
}

impl<F: Read> Read for Hiding<F> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let mut n = self.f.read(b)?;
        if let (0, Some(length)) = (n, self.length) {
            n = (length.saturating_sub(self.at)).min(b.len() as u64) as usize;
            b[..n].fill(0);
        }
        for name in &self.hidden {
            for (at, c) in (*name..).zip(b"free") {
                if let Some(o) = at.checked_sub(self.at).and_then(|k| b[..n].get_mut(k as usize)) {
                    *o = *c;
                }
            }
        }
        self.at += n as u64;
        Ok(n)
    }
}

impl<F: Seek> Seek for Hiding<F> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let to = match (to, self.length) {
            (SeekFrom::End(k), Some(n)) => SeekFrom::Start(n.saturating_add_signed(k)),
            (to, _) => to,
        };
        self.at = self.f.seek(to)?;
        Ok(self.at)
    }
}

impl<F: MediaSource> MediaSource for Hiding<F> {
    fn is_seekable(&self) -> bool {
        self.f.is_seekable()
    }
    fn byte_len(&self) -> Option<u64> {
        self.length.or_else(|| self.f.byte_len())
    }
}

/// Whether a file begins as a WAV does (RF64 is the same file made for more than 4 GB).
pub fn is_wav(bytes: &[u8]) -> bool {
    matches!(bytes.get(..4), Some(b"RIFF" | b"RF64")) && bytes.get(8..12) == Some(b"WAVE")
}

/// The samples of a WAV file, each channel's in -1 .. 1: whole numbers of 8 to 32 bits, or floats.
pub fn read_wav(bytes: &[u8]) -> Result<Audio> {
    let bad = |why: &str| Error::Shape(format!("not a WAV file this engine reads: {why}"));
    if !is_wav(bytes) {
        return Err(bad("it does not begin as one"));
    }
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let (mut at, mut format) = (12, None);
    while let Some(head) = bytes.get(at..at + 8) {
        let body = &bytes[at + 8..];
        // (a length that is not known, or past the end of a file cut short: what there is)
        let len = (u32_at(head, 4) as usize).min(body.len());
        let chunk = &body[..len];
        match &head[..4] {
            b"fmt " if len >= 16 => {
                let tag = match u16_at(chunk, 0) {
                    // (the extended form: the real tag begins its last field)
                    0xfffe if len >= 26 => u16_at(chunk, 24),
                    t => t,
                };
                format = Some((
                    tag,
                    u16_at(chunk, 2) as usize,
                    u32_at(chunk, 4),
                    u16_at(chunk, 12) as usize,
                ));
            }
            b"data" => {
                let (tag, n, rate, block) = format.ok_or_else(|| bad("its samples come before their format"))?;
                if n == 0 || block == 0 || block % n != 0 || !(1..=MAX_RATE).contains(&rate) {
                    return Err(bad(&format!("{n} channels, {rate} samples a second")));
                }
                // (a streamed file may tell its length as 0)
                let data = if len == 0 { body } else { chunk };
                let value: fn(&[u8]) -> f32 = match (tag, block / n) {
                    (1, 1) => |b| (b[0] as f32 - 128.0) / 128.0,
                    (1, 2) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                    (1, 3) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
                    (1, 4) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
                    (3, 4) => |b| finite(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    (3, 8) => |b| finite(f64::from_le_bytes(std::array::from_fn(|i| b[i])) as f32),
                    (1 | 3, k) => return Err(bad(&format!("samples of {} bits", 8 * k))),
                    (t, _) => return Err(bad(&format!("its samples are compressed (format {t})"))),
                };
                let size = block / n;
                let channels: Vec<Vec<f32>> = (0..n)
                    .map(|c| {
                        data.chunks_exact(block)
                            .map(|b| value(&b[c * size..][..size]))
                            .collect()
                    })
                    .collect();
                if channels[0].is_empty() {
                    return Err(bad("it has no samples"));
                }
                return Ok(Audio { rate, channels });
            }
            _ => {}
        }
        // (a chunk of an odd length is followed by a byte of nothing)
        at = at.saturating_add(8 + len + len % 2);
    }
    Err(bad("it has no samples"))
}

/// The WAV file of a sound: its samples as they are (32-bit floats), and `text` in a chunk of its own, which players
/// pass over. None past the 4 GB its lengths can tell.
pub fn write_wav(a: &Audio, text: &str) -> Option<Vec<u8>> {
    let (n, len) = (a.channels.len(), a.channels[0].len());
    let data = 4 * n * len;
    let text = text.as_bytes();
    let pad = text.len() % 2;
    // (after RIFF and its length: WAVE, the format, how many samples, the text, the samples)
    let whole = 4 + 26 + 12 + 8 + text.len() + pad + 8 + data;
    u32::try_from(whole).ok()?;
    let mut b = Vec::with_capacity(8 + whole);
    b.extend(b"RIFF");
    b.extend((whole as u32).to_le_bytes());
    b.extend(b"WAVE");
    b.extend(b"fmt ");
    b.extend(18u32.to_le_bytes());
    b.extend(3u16.to_le_bytes());
    b.extend((n as u16).to_le_bytes());
    b.extend(a.rate.to_le_bytes());
    b.extend((a.rate.wrapping_mul(4 * n as u32)).to_le_bytes());
    b.extend((4 * n as u16).to_le_bytes());
    b.extend(32u16.to_le_bytes());
    b.extend(0u16.to_le_bytes());
    b.extend(b"fact");
    b.extend(4u32.to_le_bytes());
    b.extend((len as u32).to_le_bytes());
    b.extend(pixelago_protocol::sound_text::CHUNK);
    b.extend((text.len() as u32).to_le_bytes());
    b.extend(text);
    b.extend(&[0][..pad]);
    b.extend(b"data");
    b.extend((data as u32).to_le_bytes());
    for i in 0..len {
        for c in &a.channels {
            b.extend(c[i].to_le_bytes());
        }
    }
    Some(b)
}

/// The highest rate read.
const MAX_RATE: u32 = 768_000;

fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// How many zero crossings of the filter lie on either side of a sample, and its cut-off as a share of the lower rate's
/// half.
const CROSSINGS: f64 = 6.0;
const CUT: f64 = 0.99;

/// `x` at `from` samples a second as samples at `to`, the last begun one included: each the sum of those around it
/// under a sinc with a Hann window, which leaves out what the lower rate cannot hold.
pub fn resample(x: &[f32], from: u32, to: u32) -> Cow<'_, [f32]> {
    assert!(from > 0 && to > 0);
    if from == to || x.is_empty() {
        return Cow::Borrowed(x);
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(from, to);
    let (down, up) = ((from / g) as usize, (to / g) as usize);
    // output i lies at i down / up inputs: a whole input, and one of `up` parts of one
    let pass = down.min(up) as f64 * CUT / down as f64;
    let half = (CROSSINGS / pass).ceil() as usize;
    let taps = 2 * half + 1;
    let n = (x.len() * up).div_ceil(down);
    let filter = |part: usize| {
        (0..taps).map(move |k| {
            let t = (k as f64 - half as f64 - part as f64 / up as f64) * pass;
            if t.abs() >= CROSSINGS {
                return 0.0;
            }
            let a = t * std::f64::consts::PI;
            let sinc = if a == 0.0 { 1.0 } else { a.sin() / a };
            (sinc * (a / CROSSINGS / 2.0).cos().powi(2) * pass) as f32
        })
    };
    let filters: Vec<f32> = (0..up.min(n)).flat_map(|i| filter(i * down % up)).collect();
    let out = (0..n).map(|i| {
        let mid = i * down / up;
        let f = &filters[i % up * taps..][..taps];
        // (nothing sounds before the first sample or after the last)
        let first = half.saturating_sub(mid);
        let last = taps.min((x.len() + half).saturating_sub(mid));
        (first..last).map(|k| f[k] * x[mid + k - half]).sum()
    });
    Cow::Owned(out.collect())
}

impl Audio {
    /// Its left and right at `rate` samples a second: the first two of its channels, or its one for both.
    pub fn ears(&self, rate: u32) -> [Cow<'_, [f32]>; 2] {
        let left = resample(&self.channels[0], self.rate, rate);
        let right = match self.channels.get(1) {
            Some(r) => resample(r, self.rate, rate),
            None => left.clone(),
        };
        [left, right]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV of `data` in the given format, with a chunk before it that means nothing here.
    pub(crate) fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block = channels * bits / 8;
        let mut b = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
        b.extend(tag.to_le_bytes());
        b.extend(channels.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend((rate * block as u32).to_le_bytes());
        b.extend(block.to_le_bytes());
        b.extend(bits.to_le_bytes());
        b.extend(b"data");
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        b
    }

    #[test]
    fn a_wav_reads_in_every_size_of_sample() {
        let half = [0.5, -0.5];
        let cases: [(u16, u16, Vec<u8>); 6] = [
            (1, 8, vec![192, 64]),
            (1, 16, [16384i16, -16384].iter().flat_map(|v| v.to_le_bytes()).collect()),
            (1, 24, vec![0, 0, 0x40, 0, 0, 0xc0]),
            (
                1,
                32,
                [1i32 << 30, -(1 << 30)].iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (3, 32, half.iter().flat_map(|v: &f32| v.to_le_bytes()).collect()),
            (3, 64, half.iter().flat_map(|v| (*v as f64).to_le_bytes()).collect()),
        ];
        for (tag, bits, data) in cases {
            let a = read_wav(&wav(tag, 2, 48000, bits, &data)).unwrap();
            assert_eq!(
                (a.rate, a.channels),
                (48000, vec![vec![0.5], vec![-0.5]]),
                "{tag} {bits}"
            );
            let a = read_wav(&wav(tag, 1, 48000, bits, &data)).unwrap();
            assert_eq!(a.channels, [half], "{tag} {bits}");
        }
    }

    #[test]
    fn a_file_is_known_by_how_it_begins() {
        let of = |head: &[u8]| kind(head);
        assert_eq!(of(b"RIFF\0\0\0\0WAVEfmt "), Some("wav"));
        assert_eq!(of(b"RIFF\0\0\0\0WEBPVP8 "), None);
        assert_eq!(of(b"\0\0\0\x20ftypM4A "), Some("m4a"));
        assert_eq!(of(b"\0\0\0\x20ftypisom"), Some("mp4"));
        assert_eq!((of(b"ID3\x04"), of(&[0xff, 0xfb, 0x90])), (Some("mp3"), Some("mp3")));
        // (a JPEG, and AAC without a file around it)
        assert_eq!(
            (of(&[0xff, 0xd8, 0xff]), of(&[0xff, 0xf1, 0x50]), of(&[])),
            (None, None, None)
        );
        for ext in ["wav", "mp3", "flac", "ogg", "m4a", "mp4"] {
            assert!(pixelago_protocol::is_sound_file(&format!("a.{ext}")), "{ext}");
        }
    }

    /// A compressed file that is not one, or stops early, is an error or a shorter sound.
    #[test]
    fn a_compressed_sound_that_is_none_is_refused() {
        for b in [
            &b"ID3\x04\0\0\0\0\0\0"[..],
            b"fLaC",
            b"OggS\0\x02",
            b"\0\0\0\x10ftypM4A \0\0\0\0",
            b"text",
        ] {
            assert!(check(b.to_vec()).is_err(), "{b:?}");
        }
    }

    #[test]
    fn a_wav_cut_short_or_wrong_is_no_panic() {
        let whole = wav(1, 2, 44100, 16, &[1, 2, 3, 4, 5, 6, 7, 8]);
        for n in 0..whole.len() {
            if let Ok(a) = read_wav(&whole[..n]) {
                assert_eq!(a.channels[0].len(), a.channels[1].len());
            }
        }
        // (a stream's length is told as 0, or as the most it can be)
        for len in [0, u32::MAX] {
            let mut b = whole.clone();
            let at = b.len() - 12;
            b[at..at + 4].copy_from_slice(&len.to_le_bytes());
            assert_eq!(read_wav(&b).unwrap().channels[0].len(), 2);
        }
        for (tag, n, rate, bits) in [(1, 0, 44100, 16), (1, 2, 0, 16), (1, 1, 44100, 40), (85, 1, 44100, 16)] {
            assert!(read_wav(&wav(tag, n, rate, bits, &[0; 40])).is_err());
        }
        assert!(read_wav(b"ID3 an MP3 with a long enough beginning").is_err());
    }

    /// A tone keeps its pitch and size at another rate, one the lower rate cannot hold goes, and no sample is lost.
    #[test]
    fn a_sound_is_itself_at_another_rate() {
        let tone = |hz: f64, rate: u32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin() as f32)
                .collect()
        };
        for (from, to) in [
            (44100, 32000),
            (48000, 32000),
            (8000, 32000),
            (22050, 32000),
            (32000, 48000),
        ] {
            let x = tone(1000.0, from, from as usize / 4);
            let y = resample(&x, from, to);
            assert_eq!(y.len(), (x.len() * to as usize).div_ceil(from as usize));
            let want = tone(1000.0, to, y.len());
            // (its ends lack what lies past them)
            let worst = (100..y.len() - 100).map(|i| (y[i] - want[i]).abs()).fold(0.0, f32::max);
            assert!(worst < 0.01, "{from} to {to}: {worst}");
        }
        let high = resample(&tone(20000.0, 48000, 12000), 48000, 32000).into_owned();
        assert!(high[100..high.len() - 100].iter().all(|v| v.abs() < 0.02));
        assert_eq!(resample(&[0.5], 768_000, 32000).len(), 1);
    }

    #[test]
    fn one_channel_is_heard_by_both_ears() {
        let a = |channels| Audio { rate: 10, channels };
        assert_eq!(a(vec![vec![0.5]]).ears(10), [vec![0.5], vec![0.5]]);
        assert_eq!(
            a(vec![vec![0.5], vec![0.1], vec![0.9]]).ears(10),
            [vec![0.5], vec![0.1]]
        );
    }
}
