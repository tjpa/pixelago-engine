//! The workflow inside a sound that Save audio wrote: a FLAC's comment `pixelago`, or a WAV's chunk `pxlo`.

use std::io::{Read, Seek, SeekFrom};

/// The chunk of a WAV that holds the workflow.
pub const CHUNK: [u8; 4] = *b"pxlo";

/// The most bytes taken for a workflow.
const MOST: u64 = 64 << 20;

/// The workflow's JSON, if the file is a sound with one.
pub fn read(f: &mut (impl Read + Seek)) -> Option<String> {
    f.seek(SeekFrom::Start(0)).ok()?;
    match &take::<4>(f)? {
        b"fLaC" => flac(f),
        b"RIFF" => wav(f),
        _ => None,
    }
}

fn take<const N: usize>(f: &mut impl Read) -> Option<[u8; N]> {
    let mut b = [0; N];
    f.read_exact(&mut b).ok()?;
    Some(b)
}

fn take_long(f: &mut impl Read, n: u64) -> Option<Vec<u8>> {
    let mut b = Vec::new();
    (n <= MOST && f.take(n).read_to_end(&mut b).ok()? as u64 == n).then_some(b)
}

/// The next text of a comment block: its length, then its bytes.
fn part<'a>(b: &mut &'a [u8]) -> Option<&'a [u8]> {
    let n = u32::from_le_bytes(b.get(..4)?.try_into().ok()?) as usize;
    let p = b.get(4..4usize.checked_add(n)?)?;
    *b = &b[4 + n..];
    Some(p)
}

fn flac(f: &mut (impl Read + Seek)) -> Option<String> {
    loop {
        let head = u32::from_be_bytes(take(f)?);
        let (last, kind, len) = (head >> 31 == 1, head >> 24 & 0x7f, head & 0xff_ffff);
        if kind == 4 {
            let b = take_long(f, len as u64)?;
            let mut rest = &b[..];
            part(&mut rest)?;
            let count = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
            rest = &rest[4..];
            for _ in 0..count {
                let c = part(&mut rest)?;
                if c.len() > 9 && c[..9].eq_ignore_ascii_case(b"pixelago=") {
                    return String::from_utf8(c[9..].to_vec()).ok();
                }
            }
        } else {
            f.seek(SeekFrom::Current(len as i64)).ok()?;
        }
        if last {
            return None;
        }
    }
}

fn wav(f: &mut (impl Read + Seek)) -> Option<String> {
    f.seek(SeekFrom::Start(12)).ok()?;
    loop {
        let name: [u8; 4] = take(f)?;
        let len = u32::from_le_bytes(take(f)?) as u64;
        if name == CHUNK {
            return String::from_utf8(take_long(f, len)?).ok();
        }
        f.seek(SeekFrom::Current((len + len % 2) as i64)).ok()?;
    }
}
