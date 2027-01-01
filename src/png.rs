//! Reading a PNG into 8-bit RGB and its alpha (read_rgb, read_rgba), and writing an 8-bit RGB or RGBA PNG, the deflate
//! stream compressed by 16 threads at once (pigz-style): zlib level 6 on 16 chunks of rows, each flushed to a byte
//! boundary, joined into one zlib stream. The zlib calls are fixed, so a picture's file is the same bytes every time.

use std::ffi::c_int;
use std::io::Write;
use std::path::Path;

use libz_sys as z;

use crate::error::{Error, Result};

const PARTS: usize = 16;

fn deflate_part(input: &[u8], last: bool) -> Option<Vec<u8>> {
    let n = input.len();
    let cap = n + n / 1000 + 64 + 6 * (n / 16000 + 1);
    let mut out = vec![0u8; cap];
    unsafe {
        // zlib takes a zeroed stream (null allocators: its defaults); Rust's z_stream has non-null function pointer
        // fields, so it stays a MaybeUninit and is only touched through raw pointers
        let mut ms = std::mem::MaybeUninit::<z::z_stream>::zeroed();
        let s = ms.as_mut_ptr();
        let ver = z::zlibVersion();
        if z::deflateInit2_(
            s,
            6,
            z::Z_DEFLATED,
            -15,
            8,
            0,
            ver,
            std::mem::size_of::<z::z_stream>() as c_int,
        ) != z::Z_OK
        {
            return None;
        }
        (*s).next_in = input.as_ptr() as *mut u8;
        (*s).avail_in = n as u32;
        (*s).next_out = out.as_mut_ptr();
        (*s).avail_out = cap as u32;
        let r = z::deflate(s, if last { z::Z_FINISH } else { z::Z_FULL_FLUSH });
        let ok = if last {
            r == z::Z_STREAM_END
        } else {
            r == z::Z_OK && (*s).avail_in == 0
        };
        let len = cap - (*s).avail_out as usize;
        z::deflateEnd(s);
        if !ok {
            return None;
        }
        out.truncate(len);
    }
    Some(out)
}

fn crc(c: u64, data: &[u8]) -> u64 {
    let mut c = c;
    for chunk in data.chunks(1 << 30) {
        c = unsafe { z::crc32(c as z::uLong, chunk.as_ptr(), chunk.len() as z::uInt) } as u64;
    }
    c
}

fn chunk(f: &mut impl Write, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    f.write_all(&(data.len() as u32).to_be_bytes())?;
    f.write_all(kind)?;
    f.write_all(data)?;
    let c = crc(crc(0, kind), data);
    f.write_all(&(c as u32).to_be_bytes())
}

/// Writes `rgb` (w x h pixels, RGB interleaved, rows top to bottom) as a PNG at `path`.
pub fn write_rgb(path: &Path, rgb: &[u8], w: u32, h: u32) -> Result<()> {
    let png = encode_rgb(rgb, w, h)?;
    std::fs::write(path, png)?;
    Ok(())
}

/// `rgb` (w x h pixels, RGB interleaved, rows top to bottom) as PNG bytes.
pub fn encode_rgb(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    encode_rgb_text(rgb, w, h, &[])
}

/// As `encode_rgb`, with texts as iTXt chunks (UTF-8, uncompressed), `(keyword, text)`, after the header.
pub fn encode_rgb_text(rgb: &[u8], w: u32, h: u32, texts: &[(&str, &str)]) -> Result<Vec<u8>> {
    encode_text(rgb, 3, w, h, texts)
}

/// A picture of 3 (RGB) or 4 (RGBA, alpha not premultiplied) interleaved channels as PNG bytes, with texts as
/// iTXt chunks.
pub fn encode_text(px: &[u8], channels: usize, w: u32, h: u32, texts: &[(&str, &str)]) -> Result<Vec<u8>> {
    if !(channels == 3 || channels == 4) || px.len() != w as usize * h as usize * channels {
        return Err(Error::Shape(format!(
            "{} bytes are not a {w} x {h} image of {channels} channels",
            px.len()
        )));
    }
    // the filtered rows: a 0 (no filter) before each row
    let row = w as usize * channels + 1;
    let mut raw = vec![0u8; row * h as usize];
    for y in 0..h as usize {
        raw[y * row + 1..(y + 1) * row].copy_from_slice(&px[y * (row - 1)..(y + 1) * (row - 1)]);
    }
    let rows_per = (h as usize).div_ceil(PARTS);
    let parts: Vec<Option<Vec<u8>>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        let mut y0 = 0;
        while y0 < h as usize {
            let y1 = (y0 + rows_per).min(h as usize);
            let input = &raw[y0 * row..y1 * row];
            let last = y1 == h as usize;
            hs.push(s.spawn(move || deflate_part(input, last)));
            y0 = y1;
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut adler: u64 = 1;
    for c in raw.chunks(1 << 30) {
        adler = unsafe { z::adler32(adler as z::uLong, c.as_ptr(), c.len() as z::uInt) } as u64;
    }
    let mut idat = vec![0x78u8, 0x9c];
    for p in parts {
        idat.extend_from_slice(&p.ok_or_else(|| Error::Cuda("PNG: deflate failed".into()))?);
    }
    idat.extend_from_slice(&(adler as u32).to_be_bytes());
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, if channels == 4 { 6 } else { 2 }, 0, 0, 0]);
    let mut f = Vec::with_capacity(idat.len() + 64);
    f.write_all(b"\x89PNG\r\n\x1a\n")?;
    chunk(&mut f, b"IHDR", &ihdr)?;
    for (key, text) in texts {
        // keyword, NUL, compression flag 0, method 0, empty language tag and translated keyword (each NUL-ended)
        let mut d = Vec::with_capacity(key.len() + text.len() + 5);
        d.extend_from_slice(key.as_bytes());
        d.extend_from_slice(&[0, 0, 0, 0, 0]);
        d.extend_from_slice(text.as_bytes());
        chunk(&mut f, b"iTXt", &d)?;
    }
    chunk(&mut f, b"IDAT", &idat)?;
    chunk(&mut f, b"IEND", &[])?;
    Ok(f)
}

/// `rgb` (w x h) shrunk so neither side exceeds `max` (box filter; an image that fits is returned as it is).
pub fn shrink_rgb(rgb: &[u8], w: u32, h: u32, max: u32) -> (Vec<u8>, u32, u32) {
    shrink(rgb, 3, w, h, max)
}

/// `shrink_rgb` for pictures of `C` interleaved channels (an RGBA picture's alpha averaged as its colours are).
pub fn shrink(rgb: &[u8], ch: usize, w: u32, h: u32, max: u32) -> (Vec<u8>, u32, u32) {
    if w <= max && h <= max || max == 0 {
        return (rgb.to_vec(), w, h);
    }
    let s = max as f64 / w.max(h) as f64;
    let (nw, nh) = (
        ((w as f64 * s).round() as u32).max(1),
        ((h as f64 * s).round() as u32).max(1),
    );
    let mut out = vec![0u8; (nw * nh) as usize * ch];
    for y in 0..nh {
        let (y0, y1) = (
            (y as u64 * h as u64 / nh as u64) as u32,
            (((y + 1) as u64 * h as u64).div_ceil(nh as u64) as u32).max(1),
        );
        for x in 0..nw {
            let (x0, x1) = (
                (x as u64 * w as u64 / nw as u64) as u32,
                (((x + 1) as u64 * w as u64).div_ceil(nw as u64) as u32).max(1),
            );
            let mut acc = [0u64; 4];
            for yy in y0..y1.min(h) {
                for xx in x0..x1.min(w) {
                    let i = (yy * w + xx) as usize * ch;
                    for c in 0..ch {
                        acc[c] += rgb[i + c] as u64;
                    }
                }
            }
            let n = ((y1.min(h) - y0) * (x1.min(w) - x0)).max(1) as u64;
            let o = (y * nw + x) as usize * ch;
            for c in 0..ch {
                out[o + c] = ((acc[c] + n / 2) / n) as u8;
            }
        }
    }
    (out, nw, nh)
}

/// zlib-inflates `data` into exactly `size` bytes.
fn inflate_exact(data: &[u8], size: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; size];
    let mut len = size as z::uLongf;
    let r = unsafe { z::uncompress(out.as_mut_ptr(), &mut len, data.as_ptr(), data.len() as z::uLong) };
    if r != z::Z_OK || len as usize != size {
        return Err(Error::Shape(format!(
            "PNG: the image data does not inflate to {size} bytes (zlib {r})"
        )));
    }
    Ok(out)
}

/// The text of a PNG's uncompressed iTXt or tEXt chunk with this keyword, if it has one.
pub fn read_text(bytes: &[u8], keyword: &str) -> Option<String> {
    let mut i = 8;
    while i + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[i..i + 4].try_into().ok()?) as usize;
        let kind = &bytes[i + 4..i + 8];
        let data = bytes.get(i + 8..i + 8 + len)?;
        if kind == b"iTXt" || kind == b"tEXt" {
            let k = data.iter().position(|b| *b == 0)?;
            if &data[..k] == keyword.as_bytes() {
                let rest = &data[k + 1..];
                let text = if kind == b"tEXt" {
                    rest
                } else {
                    // compression flag (only 0 read), method, then language tag and translated keyword, NUL-ended
                    if rest.first() != Some(&0) {
                        return None;
                    }
                    let mut r = &rest[2..];
                    for _ in 0..2 {
                        let z = r.iter().position(|b| *b == 0)?;
                        r = &r[z + 1..];
                    }
                    r
                };
                return String::from_utf8(text.to_vec()).ok();
            }
        }
        if kind == b"IEND" {
            break;
        }
        i += 12 + len;
    }
    None
}

/// The most pixels `read_rgb` decodes (8192 x 8192: 1.3 GB of memory while a 16-bit RGBA image of that size is read).
pub const MAX_PIXELS: u64 = 8192 * 8192;

/// Reads a PNG into 8-bit RGB (alpha dropped, grey spread to three channels, palettes looked up, 16-bit samples cut
/// to their high byte), with its width and height. Images of more than `MAX_PIXELS` are refused.
pub fn read_rgb(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    let (rgb, _, w, h) = read_rgba(bytes)?;
    Ok((rgb, w, h))
}

/// The passes of an interlaced PNG: first column, first row, step across, step down.
const ADAM7: [[usize; 4]; 7] = [
    [0, 0, 8, 8],
    [4, 0, 8, 8],
    [0, 4, 4, 8],
    [2, 0, 4, 4],
    [0, 2, 2, 4],
    [1, 0, 2, 2],
    [0, 1, 1, 2],
];

/// Undoes the filters of rows of `stride` bytes, each after its filter's number. `bpp`: bytes a pixel, at least one.
fn unfilter(raw: &[u8], stride: usize, bpp: usize) -> Result<Vec<u8>> {
    let h = raw.len() / (stride + 1);
    let mut img = vec![0u8; h * stride];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (prev, cur) = img.split_at_mut(y * stride);
        let up = if y > 0 { &prev[(y - 1) * stride..] } else { &[][..] };
        let cur = &mut cur[..stride];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] as i32 } else { 0 };
            let b = if y > 0 { up[x] as i32 } else { 0 };
            let c = if x >= bpp && y > 0 { up[x - bpp] as i32 } else { 0 };
            let pred = match f {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => return Err(Error::Shape(format!("PNG: row filter {f}"))),
            };
            cur[x] = (src[x] as i32 + pred) as u8;
        }
    }
    Ok(img)
}

/// A picture's RGB, its alpha plane if any, its width and height.
pub type Rgba = (Vec<u8>, Option<Vec<u8>>, u32, u32);

/// As `read_rgb`, with the alpha as a plane of its own (8-bit, one byte a pixel) when the file has an alpha channel,
/// or says which colours are clear, and is not opaque everywhere.
pub fn read_rgba(bytes: &[u8]) -> Result<Rgba> {
    let bad = |why: &str| Error::Shape(format!("PNG: {why}"));
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(bad("not a PNG file"));
    }
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0u32, 0u32, 0u8, 0u8, 0u8);
    let (mut idat, mut plte, mut clear) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 8;
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind = &bytes[at + 4..at + 8];
        let data = bytes
            .get(at + 8..at + 8 + len)
            .ok_or_else(|| bad("a chunk runs past the end"))?;
        match kind {
            b"IHDR" if len >= 13 => {
                w = u32::from_be_bytes(data[0..4].try_into().unwrap());
                h = u32::from_be_bytes(data[4..8].try_into().unwrap());
                (depth, ctype, interlace) = (data[8], data[9], data[12]);
            }
            b"PLTE" => plte = data.to_vec(),
            b"tRNS" => clear = data.to_vec(),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    if w == 0 || h == 0 || w > 32768 || h > 32768 {
        return Err(bad(&format!("size {w} x {h}")));
    }
    // (decoding holds the inflated rows, the image and its RGB at once: up to 19 bytes a pixel, whatever the file's
    // size, so a few MB of deflated zeros would otherwise ask for 20 GB)
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(bad(&format!(
            "{w} x {h} is {} megapixels; the most read is {}",
            (w as u64 * h as u64).div_ceil(1_000_000),
            MAX_PIXELS / 1_000_000
        )));
    }
    if interlace > 1 {
        return Err(bad(&format!("interlace method {interlace}")));
    }
    let channels = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(bad(&format!("colour type {ctype}"))),
    };
    let known = match ctype {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !known {
        return Err(bad(&format!("bit depth {depth} with colour type {ctype}")));
    }
    let bits = channels * depth as usize;
    // the picture at once, or seven coarse ones that fill it between them: each one's first column and row, and its steps
    let passes: &[[usize; 4]] = if interlace == 0 { &[[0, 0, 1, 1]] } else { &ADAM7 };
    let (wide, high) = (w as usize, h as usize);
    let size = |p: &[usize; 4]| {
        (
            wide.saturating_sub(p[0]).div_ceil(p[2]),
            high.saturating_sub(p[1]).div_ceil(p[3]),
        )
    };
    let all = passes.iter().map(|p| match size(p) {
        (0, _) => 0,
        (pw, ph) => ((pw * bits).div_ceil(8) + 1) * ph,
    });
    let raw = inflate_exact(&idat, all.sum())?;
    // (samples of fewer bits take a byte each from here on: a grey spread to 255, a palette's entry as it is)
    let (bpp, spread) = (
        (bits / 8).max(1),
        if ctype == 0 && depth < 8 {
            255 / ((1 << depth) - 1)
        } else {
            1
        },
    );
    let mut img = vec![0u8; high * wide * bpp];
    let mut from = 0;
    for p in passes {
        let (pw, ph) = size(p);
        let stride = (pw * bits).div_ceil(8);
        if pw == 0 || ph == 0 {
            continue;
        }
        let rows = unfilter(&raw[from..from + ph * (stride + 1)], stride, bpp)?;
        from += ph * (stride + 1);
        for (y, row) in rows.chunks_exact(stride).enumerate() {
            let at = (p[1] + y * p[3]) * wide * bpp;
            if depth < 8 {
                let d = depth as usize;
                for x in 0..pw {
                    let v = row[x * d / 8] >> (8 - d - x * d % 8) & ((1 << d) - 1) as u8;
                    img[at + p[0] + x * p[2]] = v * spread as u8;
                }
            } else if p[2] == 1 {
                img[at..at + stride].copy_from_slice(row);
            } else {
                for (x, px) in row.chunks_exact(bpp).enumerate() {
                    let to = at + (p[0] + x * p[2]) * bpp;
                    img[to..to + bpp].copy_from_slice(px);
                }
            }
        }
    }
    let n = (w * h) as usize;
    let mut rgb = vec![0u8; n * 3];
    let sample = |p: usize, ch: usize| img[p * bpp + ch * (depth as usize / 8).max(1)];
    for p in 0..n {
        let px = match ctype {
            0 | 4 => [sample(p, 0); 3],
            3 => {
                let i = img[p] as usize * 3;
                let e = plte
                    .get(i..i + 3)
                    .ok_or_else(|| bad("palette index past the palette"))?;
                [e[0], e[1], e[2]]
            }
            _ => [sample(p, 0), sample(p, 1), sample(p, 2)],
        };
        rgb[p * 3..p * 3 + 3].copy_from_slice(&px);
    }
    let alpha = match ctype {
        4 => Some((0..n).map(|p| sample(p, 1)).collect::<Vec<u8>>()),
        6 => Some((0..n).map(|p| sample(p, 3)).collect()),
        // a palette's entries each with their alpha (those past the list are opaque), or the one colour that is clear
        3 if !clear.is_empty() => Some(
            img.iter()
                .map(|&i| clear.get(i as usize).copied().unwrap_or(255))
                .collect(),
        ),
        0 | 2 if clear.len() == channels * 2 => {
            let key: Vec<u8> = match depth {
                16 => clear,
                _ => clear.chunks(2).map(|c| c[1].wrapping_mul(spread as u8)).collect(),
            };
            Some(
                img.chunks_exact(bpp)
                    .map(|px| if px == key { 0 } else { 255 })
                    .collect(),
            )
        }
        _ => None,
    }
    .filter(|a| a.iter().any(|&v| v != 255));
    Ok((rgb, alpha, w, h))
}

#[cfg(test)]
mod tests {
    #[test]
    fn text_chunks_round_trip() {
        let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| i as u8 * 7).collect();
        let png =
            super::encode_rgb_text(&rgb, 4, 3, &[("pixelago", "{\"nodes\": [], \"note\": \"ünïcode\"}")]).unwrap();
        assert_eq!(
            super::read_text(&png, "pixelago").as_deref(),
            Some("{\"nodes\": [], \"note\": \"ünïcode\"}")
        );
        assert_eq!(super::read_text(&png, "other"), None);
        assert_eq!(super::read_rgb(&png).unwrap(), (rgb, 4, 3), "the image reads as before");
    }

    /// An RGBA picture written and read back: its colours and its alpha as they were; an opaque one reads with none.
    #[test]
    fn rgba_round_trips() {
        let px: Vec<u8> = (0..5 * 2 * 4).map(|i| (i * 13) as u8).collect();
        let png = super::encode_text(&px, 4, 5, 2, &[]).unwrap();
        let (rgb, alpha, w, h) = super::read_rgba(&png).unwrap();
        assert_eq!((w, h), (5, 2));
        let back: Vec<u8> = (0..10)
            .flat_map(|p| [rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2], alpha.as_ref().unwrap()[p]])
            .collect();
        assert_eq!(back, px);
        let opaque: Vec<u8> = (0..10).flat_map(|p| [p as u8, 1, 2, 255]).collect();
        assert_eq!(
            super::read_rgba(&super::encode_text(&opaque, 4, 5, 2, &[]).unwrap())
                .unwrap()
                .1,
            None
        );
        let (small, sw, sh) = super::shrink(&px, 4, 5, 2, 2);
        assert_eq!((small.len(), sw, sh), (8, 2, 1));
    }

    /// Every colour type and depth, whole and interlaced, some with clear colours: made by another writer, and read as another
    /// reader reads them (`tests/png_kinds.txt`: what it is, its size, the file, its RGBA).
    #[test]
    fn every_kind_is_read() {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len() / 2)
                .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
                .collect()
        };
        let mut n = 0;
        for line in include_str!("../tests/png_kinds.txt").lines() {
            let [what, size, file, want] = line.split('|').collect::<Vec<_>>()[..] else {
                panic!("{line}")
            };
            let (rgb, alpha, w, h) = super::read_rgba(&hex(file)).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(format!("{w}x{h}"), size, "{what}");
            let got: Vec<u8> = (0..rgb.len() / 3)
                .flat_map(|p| {
                    let a = alpha.as_ref().map_or(255, |a| a[p]);
                    [rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2], a]
                })
                .collect();
            assert!(got == hex(want), "{what} {size}");
            n += 1;
        }
        assert_eq!(n, 72);
    }

    /// A header that claims a huge image is refused before anything is allocated for it, however small the file.
    #[test]
    fn a_huge_image_is_refused_by_its_header() {
        let mut png = super::encode_rgb(&[0u8; 3], 1, 1).unwrap();
        // IHDR's data starts after the signature, the chunk's length and its name: width, height, depth, colour type
        let set = |png: &mut Vec<u8>, w: u32, h: u32, depth: u8, ctype: u8| {
            png[16..20].copy_from_slice(&w.to_be_bytes());
            png[20..24].copy_from_slice(&h.to_be_bytes());
            (png[24], png[25]) = (depth, ctype);
        };
        set(&mut png, 32768, 32768, 16, 6);
        let e = super::read_rgb(&png).unwrap_err().to_string();
        assert!(e.contains("megapixels"), "{e}");
        set(&mut png, 8193, 8192, 8, 2);
        assert!(super::read_rgb(&png).unwrap_err().to_string().contains("megapixels"));
        // (at the limit the size is taken: this file's data is then what does not fit it)
        set(&mut png, 8192, 8192, 8, 2);
        assert!(super::read_rgb(&png).unwrap_err().to_string().contains("inflate"));
    }
}
