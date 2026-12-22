//! The tokenizers, built into the engine. The text encoders and language models it runs are all Qwen's, and read text
//! with one of two: Qwen3's (which Qwen3-VL shares, and so MiniMax-H3's text encoder) and Qwen3.5's. They are kept
//! gzipped (`tokenizers/`) and unpacked each time a model that needs one loads, so an idle engine holds neither.

use std::path::{Path, PathBuf};

use libz_sys as z;
use tokenizers::Tokenizer;

use crate::error::{Error, Result, ensure};

static QWEN3: &[u8] = include_bytes!("../tokenizers/qwen3.json.gz");
static QWEN35: &[u8] = include_bytes!("../tokenizers/qwen3.5.json.gz");

/// Which tokenizer a model takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// Qwen3's and Qwen3-VL's: MiniMax-H3, Z-Image, FLUX.2 Klein, Krea 2, Qwen-Image 2.1 and Ideogram 4.6.
    Qwen3,
    /// Qwen3.5's: MOSS-Image and the language models.
    Qwen35,
    /// A tokenizer.json of one's own (the checks in `examples/`, and tests).
    File(PathBuf),
}

impl<P: AsRef<Path>> From<P> for Source {
    fn from(p: P) -> Source {
        Source::File(p.as_ref().to_path_buf())
    }
}

impl Source {
    pub fn load(&self) -> Result<Tokenizer> {
        let built_in = |name: &str, gz: &[u8]| {
            Tokenizer::from_bytes(gunzip(gz)?)
                .map_err(|err| Error::Checkpoint(format!("the built-in {name} tokenizer: {err}")))
        };
        match self {
            Source::Qwen3 => built_in("Qwen3", QWEN3),
            Source::Qwen35 => built_in("Qwen3.5", QWEN35),
            Source::File(p) => {
                Tokenizer::from_file(p).map_err(|err| Error::Checkpoint(format!("tokenizer {}: {err}", p.display())))
            }
        }
    }
}

/// Unpacks a gzip file of one member (its last four bytes are its size unpacked).
fn gunzip(gz: &[u8]) -> Result<Vec<u8>> {
    ensure!(gz.len() > 18, "gzip: {} bytes is too short", gz.len());
    let size = u32::from_le_bytes(gz[gz.len() - 4..].try_into().unwrap()) as usize;
    let mut out = vec![0u8; size];
    let mut s = std::mem::MaybeUninit::<z::z_stream>::zeroed();
    // SAFETY: a zeroed z_stream is what inflateInit2 takes (no allocator of our own); the input and output lengths are
    // the slices', which outlive the calls; inflateEnd frees what a successful init allocated.
    let (r, wrote) = unsafe {
        let s = s.as_mut_ptr();
        // (window bits 15, and 16 more for gzip's header and checksum)
        let r = z::inflateInit2_(s, 15 + 16, z::zlibVersion(), std::mem::size_of::<z::z_stream>() as _);
        ensure!(r == z::Z_OK, "gzip: zlib {r}");
        (*s).next_in = gz.as_ptr() as *mut _;
        (*s).avail_in = gz.len() as _;
        (*s).next_out = out.as_mut_ptr();
        (*s).avail_out = out.len() as _;
        let r = z::inflate(s, z::Z_FINISH);
        let wrote = out.len() - (*s).avail_out as usize;
        z::inflateEnd(s);
        (r, wrote)
    };
    ensure!(
        r == z::Z_STREAM_END && wrote == size,
        "gzip: it does not unpack to {size} bytes (zlib {r})"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(t: &Tokenizer, s: &str) -> Vec<u32> {
        t.encode(s, false).unwrap().get_ids().to_vec()
    }

    /// Both unpack and load, give back the text they are given, and know their models' special tokens.
    #[test]
    fn the_built_in_tokenizers_load_and_give_text_back() {
        let text = "A café at dusk, 夕焼けの富士山 🦊\n\n  \"OPEN\" 1234567";
        for (source, im_start) in [(Source::Qwen3, 151_644), (Source::Qwen35, 248_045)] {
            let t = source.load().unwrap();
            assert_eq!(t.decode(&ids(&t, text), false).unwrap(), text, "{source:?}");
            assert_eq!(ids(&t, "<|im_start|>"), [im_start], "{source:?}");
        }
    }

    #[test]
    fn a_damaged_gzip_file_is_refused() {
        let mut gz = QWEN3.to_vec();
        gz[100_000] ^= 0xff;
        assert!(gunzip(&gz).is_err());
        assert!(gunzip(&QWEN3[..QWEN3.len() / 2]).is_err());
        assert!(gunzip(b"x").is_err());
    }
}
