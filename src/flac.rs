//! Writing FLAC: a sound's samples as whole numbers of 24 bits, kept without loss. Each block of 4096 samples is told by
//! one of FLAC's fixed predictors (each sample guessed from the 0 to 4 before it) and what it missed by, Rice coded.
//! Two channels are told as themselves or by their middle and their difference, whichever is shorter.

/// Samples a channel in a block.
const BLOCK: usize = 4096;
/// Bits of a sample.
const DEPTH: u32 = 24;
/// The most channels a FLAC file holds.
pub const MOST_CHANNELS: usize = 8;
/// The highest rate its header holds.
pub const MOST_RATE: u32 = (1 << 20) - 1;

/// Bits, the highest of each byte first.
#[derive(Default, Clone)]
struct Bits {
    bytes: Vec<u8>,
    /// bits in the last byte still free
    free: u32,
}

impl Bits {
    /// The lowest `n` bits of `v` (n up to 64).
    fn put(&mut self, v: u64, n: u32) {
        let mut left = n;
        while left > 0 {
            if self.free == 0 {
                self.bytes.push(0);
                self.free = 8;
            }
            let k = left.min(self.free);
            let part = (v >> (left - k)) & ((1 << k) - 1);
            *self.bytes.last_mut().expect("a byte was just made") |= (part << (self.free - k)) as u8;
            self.free -= k;
            left -= k;
        }
    }

    /// `n` zeros and a one.
    fn unary(&mut self, n: u64) {
        let mut left = n;
        while left >= 32 {
            self.put(0, 32);
            left -= 32;
        }
        self.put(1, left as u32 + 1);
    }

    fn len(&self) -> usize {
        self.bytes.len() * 8 - self.free as usize
    }

    fn append(&mut self, o: &Bits) {
        let whole = o.len() / 8;
        for b in &o.bytes[..whole] {
            self.put(*b as u64, 8);
        }
        let rest = (o.len() % 8) as u32;
        if rest > 0 {
            self.put((o.bytes[whole] >> (8 - rest)) as u64, rest);
        }
    }
}

/// A sample as a whole number of 24 bits.
pub fn whole(v: f32) -> i32 {
    let v = (v as f64 * 8_388_608.0 + 0.5).floor();
    // (what is no number is silence)
    if v.is_nan() {
        0
    } else {
        v.clamp(-8_388_608.0, 8_388_607.0) as i32
    }
}

/// What the predictor of `order` misses each sample by, from the sample `order` on.
fn missed(x: &[i64], order: usize) -> Vec<i64> {
    let mut d = x.to_vec();
    for _ in 0..order {
        d = d.windows(2).map(|w| w[1] - w[0]).collect();
    }
    d
}

/// The bits `u` takes at the best of the Rice parameters, reckoned from its sum, and that parameter.
fn rice(sum: u64, n: usize) -> (u64, u32) {
    (0..=30)
        .map(|k| (n as u64 * (k as u64 + 1) + (sum >> k), k))
        .min()
        .expect("there are parameters")
}

/// One channel's block of samples of `depth` bits.
fn subframe(x: &[i64], depth: u32) -> Bits {
    let mut b = Bits::default();
    if x.iter().all(|v| *v == x[0]) {
        b.put(0, 8);
        b.put(x[0] as u64, depth);
        return b;
    }
    // zeros at the end of every sample (a sound that was of 16 bits) are told once
    let idle = x.iter().fold(0, |a, v| a | v).trailing_zeros();
    let x: Vec<i64> = x.iter().map(|v| v >> idle).collect();
    let (depth, n) = (depth - idle, x.len());
    let head = |b: &mut Bits, kind: u64| {
        b.put(kind << 1 | (idle > 0) as u64, 8);
        if idle > 0 {
            b.unary(idle as u64 - 1);
        }
    };
    let best = (0..=4.min(n - 1))
        .map(|order| {
            let m = missed(&x, order);
            // (over the samples every order tells, so that they are compared alike)
            let size: u64 = m[(4 - order).min(m.len() - 1)..].iter().map(|v| v.unsigned_abs()).sum();
            (size, order, m)
        })
        .min_by_key(|(size, order, _)| (*size, *order))
        .expect("there are orders");
    let (_, order, m) = best;
    let u: Vec<u64> = m.iter().map(|v| ((v << 1) ^ (v >> 63)) as u64).collect();
    // the block cut in 2^p parts, each with a parameter of its own
    let parts = |p: u32| -> Vec<&[u64]> {
        let each = n >> p;
        (0..1usize << p)
            .map(|i| &u[(i * each).saturating_sub(order)..(i + 1) * each - order])
            .collect()
    };
    let (bits, p) = (0..=n.trailing_zeros().min(8))
        .filter(|p| n >> p > order)
        .map(|p| {
            let bits: u64 = parts(p).iter().map(|u| 5 + rice(u.iter().sum(), u.len()).0).sum();
            (bits, p)
        })
        .min()
        .expect("the whole block is a part");
    if bits + order as u64 * depth as u64 >= n as u64 * depth as u64 {
        head(&mut b, 1);
        for v in &x {
            b.put(*v as u64, depth);
        }
        return b;
    }
    head(&mut b, 8 | order as u64);
    for v in &x[..order] {
        b.put(*v as u64, depth);
    }
    b.put(1, 2);
    b.put(p as u64, 4);
    for part in parts(p) {
        let k = rice(part.iter().sum(), part.len()).1;
        b.put(k as u64, 5);
        for v in part {
            b.unary(v >> k);
            b.put(*v, k);
        }
    }
    b
}

/// The check of `bytes` by the polynomial `poly` of `n` bits.
fn check(bytes: &[u8], poly: u32, n: u32) -> u64 {
    let top = 1 << (n - 1);
    let all = bytes.iter().fold(0u32, |mut c, b| {
        c ^= (*b as u32) << (n - 8);
        for _ in 0..8 {
            c = if c & top != 0 { c << 1 ^ poly } else { c << 1 };
        }
        c & ((top << 1) - 1)
    });
    all as u64
}

/// The block numbered `k`: every channel's samples from the same moment.
fn frame(k: u64, channels: &[Vec<i64>], rate: u32) -> Vec<u8> {
    let n = channels[0].len();
    let (kind, parts) = match channels {
        [l, r] => {
            let mid: Vec<i64> = l.iter().zip(r).map(|(l, r)| (l + r) >> 1).collect();
            let side: Vec<i64> = l.iter().zip(r).map(|(l, r)| l - r).collect();
            let (l, r) = (subframe(l, DEPTH), subframe(r, DEPTH));
            let (mid, side) = (subframe(&mid, DEPTH), subframe(&side, DEPTH + 1));
            let ways = [(1, &l, &r), (8, &l, &side), (9, &side, &r), (10, &mid, &side)];
            let (kind, a, b) = ways
                .into_iter()
                .min_by_key(|(_, a, b)| a.len() + b.len())
                .expect("there are ways");
            (kind, vec![a.clone(), b.clone()])
        }
        _ => {
            let parts = channels.iter().map(|c| subframe(c, DEPTH)).collect();
            (channels.len() as u64 - 1, parts)
        }
    };
    let mut b = Bits::default();
    b.put(0xfff8, 16);
    b.put(if n == BLOCK { 12 } else { 7 }, 4);
    // (a rate with no number of its own is the file's)
    let rates = [
        88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
    ];
    b.put(rates.iter().position(|r| *r == rate).map_or(0, |i| i as u64 + 1), 4);
    b.put(kind, 4);
    b.put(6 << 1, 4);
    // the block's number, as UTF-8 has a character's
    if k < 0x80 {
        b.put(k, 8);
    } else {
        let more = (1..6).find(|m| k < 1 << (5 * m + 6)).unwrap_or(6);
        b.put((0xff00 >> (more + 1)) & 0xff | k >> (6 * more), 8);
        for i in (0..more).rev() {
            b.put(0x80 | (k >> (6 * i)) & 0x3f, 8);
        }
    }
    if n != BLOCK {
        b.put(n as u64 - 1, 16);
    }
    b.put(check(&b.bytes, 0x07, 8), 8);
    for p in &parts {
        b.append(p);
    }
    b.put(0, b.free);
    b.put(check(&b.bytes, 0x8005, 16), 16);
    b.bytes
}

/// The FLAC file of a sound (1 to 8 channels of the same length, at a rate up to `MOST_RATE`), with `text` in its
/// comments as `pixelago`.
pub fn encode(channels: &[Vec<f32>], rate: u32, text: &str) -> Vec<u8> {
    let n = channels[0].len();
    let mut b = Bits::default();
    b.put(u32::from_be_bytes(*b"fLaC") as u64, 32);
    // the stream: its blocks' sizes, their bytes (not told), its rate, channels, depth and length, and the samples'
    // sum (not told)
    b.put(34, 32);
    b.put(BLOCK as u64, 16);
    b.put(BLOCK as u64, 16);
    b.put(0, 48);
    b.put(rate as u64, 20);
    b.put(channels.len() as u64 - 1, 3);
    b.put(DEPTH as u64 - 1, 5);
    b.put(n as u64, 36);
    b.put(0, 64);
    b.put(0, 64);
    let mut out = b.bytes;
    // the comments: who wrote it, then the workflow
    let comment = format!("pixelago={text}");
    let mut c = Vec::new();
    for part in ["Pixelago", ""] {
        c.extend((part.len() as u32).to_le_bytes());
        c.extend(part.as_bytes());
    }
    let count = c.len() - 4;
    c[count..].copy_from_slice(&1u32.to_le_bytes());
    c.extend((comment.len() as u32).to_le_bytes());
    c.extend(comment.as_bytes());
    // (a block's length has 24 bits: a workflow past that is left out)
    if c.len() >= 1 << 24 {
        c.truncate(count);
        c.extend(0u32.to_le_bytes());
    }
    out.extend((0x8400_0000 | c.len() as u32).to_be_bytes());
    out.extend(c);
    for (k, at) in (0..n).step_by(BLOCK).enumerate() {
        let part: Vec<Vec<i64>> = channels
            .iter()
            .map(|c| c[at..(at + BLOCK).min(n)].iter().map(|v| whole(*v) as i64).collect())
            .collect();
        out.extend(frame(k as u64, &part, rate));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::read;

    /// Sounds of several kinds come back as they were, to the 24 bits kept: noise, a tone, silence, a sound of 16 bits,
    /// one past the loudest, and few samples.
    #[test]
    fn a_sound_comes_back_as_it_was() {
        let path = std::env::temp_dir().join(format!("pixelago-flac-{}.flac", std::process::id()));
        let mut seed = 5u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 / 2_147_483_648.0
        };
        let n = 3 * BLOCK + 77;
        let tone = |f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin() * 0.7).collect() };
        let coarse = |x: &[f32]| x.iter().map(|v| (v * 32767.0).round() / 32768.0).collect::<Vec<f32>>();
        let loud: Vec<f32> = (0..n).map(|_| noise() * 1.5).collect();
        let cases = [
            (vec![tone(0.05), tone(0.051)], 48000),
            (vec![loud.clone(), tone(0.3)], 44100),
            (vec![vec![0.0; n], vec![-0.25; n]], 32000),
            (vec![coarse(&tone(0.02))], 24000),
            (vec![tone(0.01)[..1].to_vec()], 8000),
            (vec![tone(0.01)[..3].to_vec(); 2], 12345),
            (
                vec![tone(0.1), loud, tone(0.7), vec![0.0; n], coarse(&tone(0.2)), tone(1.0)],
                96000,
            ),
        ];
        for (channels, rate) in cases {
            let file = encode(&channels, rate, "{\"nodes\":[]}");
            std::fs::write(&path, &file).unwrap();
            let got = read(&path).unwrap();
            assert_eq!((got.rate, got.channels.len()), (rate, channels.len()));
            for (a, b) in got.channels.iter().zip(&channels) {
                let want: Vec<i32> = b.iter().map(|v| whole(*v)).collect();
                assert_eq!(a.iter().map(|v| whole(*v)).collect::<Vec<_>>(), want);
            }
            let text = pixelago_protocol::sound_text::read(&mut std::io::Cursor::new(&file));
            assert_eq!(text.as_deref(), Some("{\"nodes\":[]}"));
        }
        // (a sound of 16 bits takes no room for the 8 it has not)
        let x = coarse(&tone(0.02));
        assert!(encode(&[x], 24000, "").len() < 2 * n);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_blocks_number_and_checks_are_as_the_format_has_them() {
        assert_eq!(check(b"123456789", 0x07, 8), 0xf4);
        assert_eq!(check(b"123456789", 0x8005, 16), 0xfee8);
        let one = vec![vec![0i64; 16]];
        for (k, want) in [
            (0x7f, &b"\x7f"[..]),
            (0x80, b"\xc2\x80"),
            (0xffff, b"\xef\xbf\xbf"),
            (0x10000, b"\xf0\x90\x80\x80"),
        ] {
            assert_eq!(&frame(k, &one, 48000)[4..][..want.len()], want);
        }
        assert_eq!((whole(1.0), whole(-1.0), whole(f32::NAN)), (8_388_607, -8_388_608, 0));
    }
}
