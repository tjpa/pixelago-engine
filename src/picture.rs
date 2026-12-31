//! Picture files: PNG (the `png` module's own reader and writer), JPEG (the `image` crate's decoder and encoder), WebP
//! (image-webp's), TIFF and QOI (read and written), and GIF, BMP, TGA and PNM (read; the `image` crate's). A picture is
//! turned upright by its orientation (a JPEG's or WebP's EXIF, a TIFF's tag) as it is read; an animated GIF or WebP
//! gives its first frame. A JPEG has no alpha; the others keep it.
//!
//! The graph that made a picture goes inside it: a JPEG's comment segments (COM), each `pixelago:` and a part of the
//! graph's JSON, in order (a segment holds at most 64 KB); a WebP's or TIFF's XMP metadata, the JSON as the text of a
//! `pixelago:graph` element. A QOI has no place for it.

use crate::error::{Error, Result};
use crate::png::{MAX_PIXELS, Rgba};

/// A picture file's kind, from its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Png,
    Jpeg,
    Webp,
    Tiff,
    Qoi,
    Gif,
    Bmp,
    Pnm,
    /// (no signature: a file whose header reads as a TGA's)
    Tga,
}

impl Kind {
    pub fn of(bytes: &[u8]) -> Option<Kind> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Kind::Png)
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(Kind::Jpeg)
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Some(Kind::Webp)
        } else if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
            Some(Kind::Tiff)
        } else if bytes.starts_with(b"qoif") {
            Some(Kind::Qoi)
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            Some(Kind::Gif)
        } else if bytes.starts_with(b"BM") {
            Some(Kind::Bmp)
        } else if bytes.len() >= 3
            && bytes[0] == b'P'
            && (b'1'..=b'7').contains(&bytes[1])
            && bytes[2].is_ascii_whitespace()
        {
            Some(Kind::Pnm)
        } else if image::codecs::tga::TgaDecoder::new(std::io::Cursor::new(bytes)).is_ok() {
            Some(Kind::Tga)
        } else {
            None
        }
    }

    /// Its file extension.
    pub fn ext(self) -> &'static str {
        match self {
            Kind::Png => "png",
            Kind::Jpeg => "jpg",
            Kind::Webp => "webp",
            Kind::Tiff => "tif",
            Kind::Qoi => "qoi",
            Kind::Gif => "gif",
            Kind::Bmp => "bmp",
            Kind::Pnm => "pnm",
            Kind::Tga => "tga",
        }
    }

    /// The `image` crate's name for it (the kinds it reads).
    fn format(self) -> image::ImageFormat {
        match self {
            Kind::Png => image::ImageFormat::Png,
            Kind::Jpeg => image::ImageFormat::Jpeg,
            Kind::Webp => image::ImageFormat::WebP,
            Kind::Tiff => image::ImageFormat::Tiff,
            Kind::Qoi => image::ImageFormat::Qoi,
            Kind::Gif => image::ImageFormat::Gif,
            Kind::Bmp => image::ImageFormat::Bmp,
            Kind::Pnm => image::ImageFormat::Pnm,
            Kind::Tga => image::ImageFormat::Tga,
        }
    }
}

/// The extensions of the picture files the engine reads.
pub const EXTENSIONS: [&str; 15] = pixelago_protocol::IMAGE_EXTENSIONS;

/// Reads a picture file (any kind `Kind` names) into 8-bit RGB, its alpha plane (when not opaque everywhere), width
/// and height.
pub fn read_rgba(bytes: &[u8]) -> Result<Rgba> {
    match Kind::of(bytes) {
        Some(Kind::Png) => crate::png::read_rgba(bytes),
        Some(Kind::Jpeg) => {
            let (rgb, w, h) = read_jpeg(bytes)?;
            Ok((rgb, None, w, h))
        }
        Some(Kind::Webp) => read_webp(bytes),
        Some(k) => read_other(bytes, k),
        None => Err(Error::Shape(
            "not an image file this engine reads (PNG, JPEG, WebP, TIFF, QOI, GIF, BMP, TGA or PNM)".into(),
        )),
    }
}

/// Reads the picture file `name` for a node: one that cannot be read is named, as the person's file and not a fault of
/// the engine. (The name may have its stamp, which is not said.)
pub(crate) fn read_named(name: &str, bytes: &[u8]) -> Result<Rgba> {
    let name = crate::folder::file_name(name);
    read_rgba(bytes).map_err(|e| Error::Node(format!("the image \"{name}\" cannot be read: {}", e.why())))
}

/// Reads a TIFF, QOI, GIF (its first frame), BMP, PNM or TGA through the `image` crate, upright; a 16-bit picture is
/// cut to 8 bits.
fn read_other(bytes: &[u8], kind: Kind) -> Result<Rgba> {
    use image::ImageDecoder;
    let name = kind.ext().to_uppercase();
    let bad = |e: image::ImageError| Error::Shape(format!("{name}: {e}"));
    let mut dec = image::ImageReader::with_format(std::io::Cursor::new(bytes), kind.format())
        .into_decoder()
        .map_err(bad)?;
    let (w, h) = dec.dimensions();
    if w == 0 || h == 0 {
        return Err(Error::Shape(format!("{name}: a picture of {w} x {h} has no pixels")));
    }
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(Error::Shape(format!(
            "{name}: {w} x {h} is more pixels than the engine reads ({MAX_PIXELS})"
        )));
    }
    let turn = dec.orientation().map_err(bad)?;
    let mut img = image::DynamicImage::from_decoder(dec).map_err(bad)?;
    img.apply_orientation(turn);
    let (w, h) = (img.width(), img.height());
    if img.color().has_alpha() {
        let px = img.into_rgba8().into_raw();
        let alpha: Vec<u8> = px.chunks(4).map(|c| c[3]).collect();
        let rgb: Vec<u8> = px.chunks(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
        let alpha = alpha.iter().any(|&a| a != 255).then_some(alpha);
        Ok((rgb, alpha, w, h))
    } else {
        Ok((img.into_rgb8().into_raw(), None, w, h))
    }
}

/// An 8-bit RGB (`channels` 3) or RGBA (4) picture as a TIFF (deflate-compressed), with `text` (the graph) in its XMP
/// metadata.
pub fn encode_tiff(px: &[u8], channels: usize, w: u32, h: u32, text: &str) -> Result<Vec<u8>> {
    use tiff::encoder::{Compression, TiffEncoder, colortype};
    let bad = |e: tiff::TiffError| Error::Shape(format!("TIFF: {e}"));
    let mut out = std::io::Cursor::new(Vec::new());
    let mut enc = TiffEncoder::new(&mut out)
        .map_err(bad)?
        .with_compression(Compression::Deflate(Default::default()));
    /// TIFF's XMP tag (XMLPacket)
    const XMP: tiff::tags::Tag = tiff::tags::Tag::Unknown(700);
    let packet = xmp(text).into_bytes();
    if channels == 4 {
        let mut img = enc.new_image::<colortype::RGBA8>(w, h).map_err(bad)?;
        if !text.is_empty() {
            img.encoder().write_tag(XMP, &packet[..]).map_err(bad)?;
        }
        img.write_data(px).map_err(bad)?;
    } else {
        let mut img = enc.new_image::<colortype::RGB8>(w, h).map_err(bad)?;
        if !text.is_empty() {
            img.encoder().write_tag(XMP, &packet[..]).map_err(bad)?;
        }
        img.write_data(px).map_err(bad)?;
    }
    Ok(out.into_inner())
}

/// An 8-bit RGB (`channels` 3) or RGBA (4) picture as a QOI (which has no place for the graph).
pub fn encode_qoi(px: &[u8], channels: usize, w: u32, h: u32) -> Result<Vec<u8>> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    let color = if channels == 4 {
        image::ExtendedColorType::Rgba8
    } else {
        image::ExtendedColorType::Rgb8
    };
    image::codecs::qoi::QoiEncoder::new(&mut out)
        .write_image(px, w, h, color)
        .map_err(|e| Error::Shape(format!("QOI: {e}")))?;
    Ok(out)
}

/// The text a TIFF Pixelago saved carries (its XMP's `pixelago:graph`), if any.
pub fn read_tiff_text(bytes: &[u8]) -> Option<String> {
    use image::ImageDecoder;
    let mut dec = image::codecs::tiff::TiffDecoder::new(std::io::Cursor::new(bytes)).ok()?;
    xmp_text(&String::from_utf8(dec.xmp_metadata().ok()??).ok()?)
}

/// `pixelago:graph`'s text in an XMP packet.
fn xmp_text(x: &str) -> Option<String> {
    let a = x.find("<pixelago:graph>")? + "<pixelago:graph>".len();
    let b = a + x[a..].find("</pixelago:graph>")?;
    Some(x[a..b].replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
}

/// Reads a JPEG into 8-bit RGB, upright (its EXIF orientation applied), with its width and height.
pub fn read_jpeg(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    use image::ImageDecoder;
    let bad = |e: image::ImageError| Error::Shape(format!("JPEG: {e}"));
    let mut dec = image::codecs::jpeg::JpegDecoder::new(std::io::Cursor::new(bytes)).map_err(bad)?;
    let (w, h) = dec.dimensions();
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(Error::Shape(format!(
            "JPEG: {w} x {h} is more pixels than the engine reads ({MAX_PIXELS})"
        )));
    }
    let turn = dec.orientation().map_err(bad)?;
    let mut img = image::DynamicImage::from_decoder(dec).map_err(bad)?;
    img.apply_orientation(turn);
    let rgb = img.into_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((rgb.into_raw(), w, h))
}

/// Reads a WebP (its first frame, if animated) into 8-bit RGB and its alpha plane (when not opaque everywhere), upright.
pub fn read_webp(bytes: &[u8]) -> Result<Rgba> {
    let bad = |e: image_webp::DecodingError| Error::Shape(format!("WebP: {e}"));
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).map_err(bad)?;
    let (w, h) = dec.dimensions();
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(Error::Shape(format!(
            "WebP: {w} x {h} is more pixels than the engine reads ({MAX_PIXELS})"
        )));
    }
    let turn = dec
        .exif_metadata()
        .ok()
        .flatten()
        .and_then(|x| image::metadata::Orientation::from_exif_chunk(&x))
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut buf = vec![
        0u8;
        dec.output_buffer_size()
            .ok_or_else(|| Error::Shape("WebP: too large".into()))?
    ];
    dec.read_image(&mut buf).map_err(bad)?;
    let mut img = if dec.has_alpha() {
        image::DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(w, h, buf).ok_or_else(|| Error::Shape("WebP: size".into()))?,
        )
    } else {
        image::DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(w, h, buf).ok_or_else(|| Error::Shape("WebP: size".into()))?,
        )
    };
    img.apply_orientation(turn);
    let (w, h) = (img.width(), img.height());
    match img {
        image::DynamicImage::ImageRgba8(px) => {
            let px = px.into_raw();
            let alpha: Vec<u8> = px.chunks(4).map(|c| c[3]).collect();
            let rgb: Vec<u8> = px.chunks(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
            // (an alpha that is opaque everywhere is none, as a PNG's)
            let alpha = alpha.iter().any(|&a| a != 255).then_some(alpha);
            Ok((rgb, alpha, w, h))
        }
        other => Ok((other.into_rgb8().into_raw(), None, w, h)),
    }
}

/// An 8-bit RGB (`channels` 3) or RGBA (4) picture as a lossless WebP, with `text` (the graph) in its XMP metadata.
/// (Not lossy: image-webp's lossy encoder gives larger files than a JPEG at the same fidelity.)
pub fn encode_webp(px: &[u8], channels: usize, w: u32, h: u32, text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut enc = image_webp::WebPEncoder::new(&mut out);
    if !text.is_empty() {
        enc.set_xmp_metadata(xmp(text).into_bytes());
    }
    let color = if channels == 4 {
        image_webp::ColorType::Rgba8
    } else {
        image_webp::ColorType::Rgb8
    };
    enc.encode(px, w, h, color)
        .map_err(|e| Error::Shape(format!("WebP: {e}")))?;
    Ok(out)
}

/// An XMP packet holding `text` as the `pixelago:graph` element's (XML-escaped).
fn xmp(text: &str) -> String {
    let esc = text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?><x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" xmlns:pixelago=\"https://pixelago.com/ns/1.0/\"><pixelago:graph>{esc}</pixelago:graph></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    )
}

/// The text a WebP Pixelago saved carries (its XMP's `pixelago:graph`), if any.
pub fn read_webp_text(bytes: &[u8]) -> Option<String> {
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).ok()?;
    xmp_text(&String::from_utf8(dec.xmp_metadata().ok()??).ok()?)
}

/// The keyword of the comment segments a JPEG's graph is in.
const KEY: &[u8] = b"pixelago:";

/// An 8-bit RGB picture as a JPEG of `quality` (1-100), with `text` (the graph) in comment segments: how JPEGs an
/// earlier Pixelago saved carry their graph (none is saved now; the tests make them to read back).
#[cfg(test)]
pub fn encode_jpeg(rgb: &[u8], w: u32, h: u32, quality: u8, text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100))
        .encode(rgb, w, h, image::ExtendedColorType::Rgb8)
        .map_err(|e| Error::Shape(format!("JPEG: {e}")))?;
    // the comments after the start and the JFIF segment (which must come first)
    let mut at = 2;
    if out.get(2..4) == Some(&[0xff, 0xe0]) {
        at = 4 + u16::from_be_bytes([out[4], out[5]]) as usize;
    }
    let mut com = Vec::new();
    for part in text.as_bytes().chunks(65533 - KEY.len()) {
        com.extend([0xff, 0xfe]);
        com.extend(((2 + KEY.len() + part.len()) as u16).to_be_bytes());
        com.extend(KEY);
        com.extend(part);
    }
    out.splice(at..at, com);
    Ok(out)
}

/// The text a JPEG Pixelago saved carries (its comment segments' parts, joined), if any.
pub fn read_jpeg_text(bytes: &[u8]) -> Option<String> {
    let mut text = Vec::new();
    let mut at = 2;
    // the segments before the scan (each a marker and a length)
    while at + 4 <= bytes.len() && bytes[at] == 0xff {
        let marker = bytes[at + 1];
        if marker == 0xda || marker == 0xd9 {
            break;
        }
        let len = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]) as usize;
        let data = bytes.get(at + 4..at + 2 + len)?;
        if marker == 0xfe
            && let Some(part) = data.strip_prefix(KEY)
        {
            text.extend(part);
        }
        at += 2 + len;
    }
    (!text.is_empty()).then(|| String::from_utf8(text).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: u32, h: u32) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x * 255 / w) as u8, (y * 255 / h) as u8, 128]
            })
            .collect()
    }

    #[test]
    fn a_damaged_picture_is_the_file_s_fault() {
        let png = crate::png::encode_rgb(&[7; 48], 4, 4).unwrap();
        for (bytes, why) in [(&png[..40], "PNG: "), (&b"words"[..], "not an image file")] {
            let e = read_named("a b.png\0now/40", bytes).unwrap_err();
            assert_eq!(e.code(), pixelago_protocol::code::NODE);
            let said = e.to_string();
            assert!(
                said.starts_with(&format!("the image \"a b.png\" cannot be read: {why}")),
                "{said}"
            );
        }
    }

    #[test]
    fn a_jpeg_reads_back_with_its_graph() {
        let (w, h) = (96, 64);
        let rgb = picture(w, h);
        // a graph longer than one comment segment holds
        let graph = format!("{{\"nodes\":[],\"pad\":\"{}\"}}", "x".repeat(150_000));
        let jpeg = encode_jpeg(&rgb, w, h, 95, &graph).unwrap();
        assert_eq!(Kind::of(&jpeg), Some(Kind::Jpeg));
        assert_eq!(read_jpeg_text(&jpeg).as_deref(), Some(graph.as_str()));
        let (back, alpha, bw, bh) = read_rgba(&jpeg).unwrap();
        assert_eq!((bw, bh, alpha), (w, h, None));
        // (a smooth picture at quality 95: within a few levels)
        let worst = back.iter().zip(&rgb).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 12, "a level off by {worst}");
    }

    #[test]
    fn a_jpeg_is_turned_upright_by_its_orientation() {
        let (w, h) = (64, 32);
        let jpeg = encode_jpeg(&picture(w, h), w, h, 90, "").unwrap();
        // an EXIF segment saying "rotate 90 degrees clockwise to view" (orientation 6), after the JFIF one
        let at = 4 + u16::from_be_bytes([jpeg[4], jpeg[5]]) as usize;
        let tiff: &[u8] = &[
            b'M', b'M', 0, 42, 0, 0, 0, 8, // big-endian, the first directory at 8
            0, 1, // one entry
            0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, // orientation (SHORT, 1 value): 6
            0, 0, 0, 0, // no next directory
        ];
        let mut app1 = vec![0xff, 0xe1];
        app1.extend(((2 + 6 + tiff.len()) as u16).to_be_bytes());
        app1.extend(b"Exif\0\0");
        app1.extend(tiff);
        let mut turned = jpeg.clone();
        turned.splice(at..at, app1);
        let (_, _, tw, th) = read_rgba(&turned).unwrap();
        assert_eq!((tw, th), (h, w));
    }

    #[test]
    fn a_lossless_webp_reads_back_exactly_with_its_alpha_and_graph() {
        let (w, h) = (80, 48);
        let rgb = picture(w, h);
        let graph = r#"{"nodes":[{"id":1,"type":"SaveImage","inputs":{"filename_prefix":"a<b>&c"}}]}"#;
        // lossless, opaque: exact
        let webp = encode_webp(&rgb, 3, w, h, graph).unwrap();
        assert_eq!(Kind::of(&webp), Some(Kind::Webp));
        assert_eq!(read_webp_text(&webp).as_deref(), Some(graph));
        assert_eq!(read_rgba(&webp).unwrap(), (rgb.clone(), None, w, h));
        // lossless with an alpha: exact, the alpha kept
        let alpha: Vec<u8> = (0..w * h).map(|i| (i % 256) as u8).collect();
        let px: Vec<u8> = rgb
            .chunks(3)
            .zip(&alpha)
            .flat_map(|(c, &a)| [c[0], c[1], c[2], a])
            .collect();
        let webp = encode_webp(&px, 4, w, h, "").unwrap();
        let (_, back_alpha, ..) = read_rgba(&webp).unwrap();
        assert_eq!(back_alpha.as_deref(), Some(&alpha[..]));
        assert_eq!(read_webp_text(&webp), None);
    }

    #[test]
    fn tiff_and_qoi_read_back_exactly() {
        let (w, h) = (72, 40);
        let rgb = picture(w, h);
        let alpha: Vec<u8> = (0..w * h).map(|i| (i % 256) as u8).collect();
        let rgba: Vec<u8> = rgb
            .chunks(3)
            .zip(&alpha)
            .flat_map(|(c, &a)| [c[0], c[1], c[2], a])
            .collect();
        let graph = r#"{"nodes":[{"id":1,"type":"SaveImage","inputs":{"filename_prefix":"a<b>&c"}}]}"#;
        for (px, ch, want_alpha) in [(&rgb, 3, None), (&rgba, 4, Some(alpha.clone()))] {
            let tif = encode_tiff(px, ch, w, h, graph).unwrap();
            assert_eq!(Kind::of(&tif), Some(Kind::Tiff));
            assert_eq!(read_tiff_text(&tif).as_deref(), Some(graph));
            assert_eq!(read_rgba(&tif).unwrap(), (rgb.clone(), want_alpha.clone(), w, h));
            let qoi = encode_qoi(px, ch, w, h).unwrap();
            assert_eq!(Kind::of(&qoi), Some(Kind::Qoi));
            assert_eq!(read_rgba(&qoi).unwrap(), (rgb.clone(), want_alpha, w, h));
        }
    }

    #[test]
    fn the_read_only_kinds_read() {
        let (w, h) = (24, 16);
        let rgb = picture(w, h);
        let img = image::RgbImage::from_raw(w, h, rgb.clone()).unwrap();
        for (fmt, kind, exact) in [
            (image::ImageFormat::Bmp, Kind::Bmp, true),
            (image::ImageFormat::Tga, Kind::Tga, true),
            (image::ImageFormat::Pnm, Kind::Pnm, true),
            (image::ImageFormat::Gif, Kind::Gif, false),
        ] {
            let mut b = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut b), fmt).unwrap();
            assert_eq!(Kind::of(&b), Some(kind), "{fmt:?}");
            let (back, alpha, bw, bh) = read_rgba(&b).unwrap();
            assert_eq!((bw, bh), (w, h), "{fmt:?}");
            // (a GIF has 256 colours, and may carry a transparent one)
            if exact {
                assert_eq!((back, alpha), (rgb.clone(), None), "{fmt:?}");
            }
        }
    }

    #[test]
    fn a_picture_of_no_pixels_is_refused() {
        for b in [&b"P6\n0 4\n255\n"[..], b"P5\n4 0\n255\n"] {
            assert!(read_rgba(b).is_err());
        }
    }

    #[test]
    fn what_is_neither_is_refused() {
        assert!(read_rgba(b"not a picture at all").is_err());
        assert_eq!(Kind::of(b"\x89PNG\r\n\x1a\nrest"), Some(Kind::Png));
    }
}
