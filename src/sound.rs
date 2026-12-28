//! Sound files: reading a WAV, and taking a sound to another rate.

use std::borrow::Cow;

use crate::error::{Error, Result};
use crate::video::Audio;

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
