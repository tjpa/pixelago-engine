//! Reading a .safetensors file's header: each tensor's dtype, shape and byte range. The bytes themselves are read by
//! the weight store, straight from the file into pinned memory.
//!
//! Format: an 8-byte little-endian header length N, then N bytes of JSON mapping each tensor's name to
//! `{"dtype", "shape", "data_offsets": [begin, end]}` (offsets from the end of the header), and an optional
//! `"__metadata__"` entry.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// A tensor's dtype as the file stores it. Only the dtypes the engine reads are named; others are kept by name so a
/// header with them still opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileDType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    I64,
    /// fp8 e4m3fn
    F8E4M3,
    Other(String),
}

impl FileDType {
    fn parse(s: &str) -> FileDType {
        match s {
            "F32" => FileDType::F32,
            "F16" => FileDType::F16,
            "BF16" => FileDType::BF16,
            "I8" => FileDType::I8,
            "U8" => FileDType::U8,
            "I32" => FileDType::I32,
            "I64" => FileDType::I64,
            "F8_E4M3" => FileDType::F8E4M3,
            o => FileDType::Other(o.to_string()),
        }
    }

    /// Bytes an element takes, for the dtypes the engine reads.
    fn size(&self) -> Option<u64> {
        Some(match self {
            FileDType::I64 => 8,
            FileDType::F32 | FileDType::I32 => 4,
            FileDType::F16 | FileDType::BF16 => 2,
            FileDType::I8 | FileDType::U8 | FileDType::F8E4M3 => 1,
            FileDType::Other(_) => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: FileDType,
    pub shape: Vec<usize>,
    /// Byte offset of the tensor in the file (header included).
    pub offset: u64,
    pub bytes: u64,
}

pub struct Checkpoint {
    pub path: PathBuf,
    pub tensors: BTreeMap<String, TensorInfo>,
    /// The header's `__metadata__` strings.
    pub metadata: BTreeMap<String, String>,
}

impl Checkpoint {
    pub fn open(path: impl AsRef<Path>) -> Result<Checkpoint> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)?;
        let file_len = f.metadata()?.len();
        let mut len8 = [0u8; 8];
        f.read_exact(&mut len8)?;
        let n = u64::from_le_bytes(len8);
        let bad = |why: &str| Error::Checkpoint(format!("{}: {why}", path.display()));
        if n > file_len - 8 || n > 512 << 20 {
            return Err(bad("header length past the end of the file"));
        }
        let mut header = vec![0u8; n as usize];
        f.read_exact(&mut header)?;
        let json: serde_json::Value = serde_json::from_slice(&header).map_err(|e| bad(&format!("header JSON: {e}")))?;
        let obj = json.as_object().ok_or_else(|| bad("header is not a JSON object"))?;
        let base = 8 + n;
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (k, val) in m {
                        if let Some(s) = val.as_str() {
                            metadata.insert(k.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = v["dtype"].as_str().ok_or_else(|| bad(&format!("{name}: no dtype")))?;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| bad(&format!("{name}: no shape")))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| bad(&format!("{name}: bad shape")))?;
            let offs = v["data_offsets"]
                .as_array()
                .ok_or_else(|| bad(&format!("{name}: no data_offsets")))?;
            let (b, e) = match (
                offs.first().and_then(|x| x.as_u64()),
                offs.get(1).and_then(|x| x.as_u64()),
            ) {
                (Some(b), Some(e)) if b <= e && base.checked_add(e).is_some_and(|end| end <= file_len) => (b, e),
                _ => return Err(bad(&format!("{name}: data_offsets outside the file"))),
            };
            // a tensor's bytes are its shape's: what reads it by its shape (a row of a table at its offset, a kernel
            // over its rows and columns) then stays inside it, and no product of its sizes overflows
            let dtype = FileDType::parse(dtype);
            if let Some(size) = dtype.size() {
                let filled = shape.iter().try_fold(size, |n, &d| n.checked_mul(d as u64));
                if filled != Some(e - b) {
                    return Err(bad(&format!(
                        "{name}: {} bytes do not fill a {dtype:?} tensor of shape {shape:?}",
                        e - b
                    )));
                }
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offset: base + b,
                    bytes: e - b,
                },
            );
        }
        Ok(Checkpoint {
            path,
            tensors,
            metadata,
        })
    }

    /// A tensor's raw bytes, read on the host (for small tensors: norm weights, scales, tables).
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        use crate::fileio::ReadAt;
        let info = self.get(name)?;
        let mut buf = vec![0u8; info.bytes as usize];
        File::open(&self.path)?.read_exact_at(&mut buf, info.offset)?;
        Ok(buf)
    }

    /// A tensor's values as F32 on the host: F32 as stored, BF16 and F16 widened exactly.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.get(name)?;
        let b = self.read_bytes(name)?;
        Ok(match info.dtype {
            FileDType::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            FileDType::BF16 => b
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            FileDType::F16 => b
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            ref d => return Err(Error::Checkpoint(format!("{name}: {d:?} is not a float tensor"))),
        })
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::Checkpoint(format!("{}: no tensor {name}", self.path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, header: &str, data: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!("pixelago-safetensors-{}-{name}", std::process::id()));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// A tensor's bytes are its shape's: a header whose shape says more (or less) than its bytes hold, or whose sizes
    /// multiply past what a number holds, is refused as the file is opened, so nothing reads a tensor by a shape it
    /// does not have.
    #[test]
    fn a_tensors_bytes_must_fill_its_shape() {
        let open = |name: &str, header: &str, n: usize| {
            let p = file(name, header, &vec![0u8; n]);
            let r = Checkpoint::open(&p).map(|c| c.tensors.len());
            std::fs::remove_file(&p).unwrap();
            r
        };
        let t = |dtype: &str, shape: &str, end: usize| {
            format!(r#"{{"w":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,{end}]}}}}"#)
        };
        assert_eq!(open("whole", &t("F32", "[2,3]", 24), 24).unwrap(), 1);
        assert_eq!(open("scalar", &t("BF16", "[]", 2), 2).unwrap(), 1);
        assert_eq!(open("empty", &t("I8", "[0,4]", 0), 0).unwrap(), 1);
        for (name, header, n) in [
            ("short", t("F32", "[2,3]", 20), 24),
            ("long", t("F32", "[2,3]", 24 + 4), 28),
            ("dtype", t("BF16", "[2,3]", 24), 24),
            // sizes whose product wraps to the bytes there are
            ("wraps", t("I8", "[4611686018427387904,4]", 0), 0),
            ("wraps-to-8", t("F32", "[4611686018427387906,1]", 8), 8),
            ("past-the-file", t("I8", "[8]", 8), 4),
        ] {
            let e = open(name, &header, n).unwrap_err().to_string();
            assert!(e.contains("w:"), "{name}: {e}");
        }
        // a dtype the engine does not read is kept by name, its bytes as they are
        assert_eq!(open("other", &t("F64", "[2]", 16), 16).unwrap(), 1);
    }
}
