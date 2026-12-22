//! The engine's folders (models, input, output, graphs), and the one way from a name someone sent to a path in one.
//!
//! A graph or a client names files: a loader's model, Load image's picture, Save image's prefix, a graph to save, an
//! image to show. A `Folder` gives a path only for a name that stays inside it (`file`), so no such name reaches the
//! file system unchecked: the folder's own path is not something a name can be joined to (`path` is for making,
//! listing and showing the folder).
//!
//! A file a graph reads is known to the graph core by its name and a stamp (`stamp`: the file's modification time
//! and size after a NUL), so a file that changed is another argument and nothing made from the old one is reused.
//! `stamped_file` takes such a text back to the file.

use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Folder(PathBuf);

impl Folder {
    pub fn new(path: impl Into<PathBuf>) -> Folder {
        Folder(path.into())
    }

    /// The folder itself: to make it, list it or show it. (A name is never joined to this: `file`.)
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// The file `name` in the folder, if the name stays inside it (pixelago_protocol::plain_name: relative, no `..`,
    /// no backslash or NUL; on Windows no drive, device or stream either).
    pub fn file(&self, name: &str) -> Result<PathBuf> {
        if pixelago_protocol::plain_name(name) {
            Ok(self.0.join(name))
        } else {
            Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{name:?} is not a file name inside {}", self.0.display()),
            )))
        }
    }

    /// A file's name as the graph core sees it: with its modification time and size after a NUL (nothing after it
    /// for a file that is not there, or a name outside the folder).
    pub fn stamp(&self, name: &str) -> String {
        let stamp = self
            .file(name)
            .and_then(|p| Ok(std::fs::metadata(p)?))
            .map(|m| format!("{:?}/{}", m.modified().ok(), m.len()))
            .unwrap_or_default();
        format!("{name}\0{stamp}")
    }

    /// The file a text `stamp` made names (a text without a stamp is the name).
    pub fn stamped_file(&self, text: &str) -> Result<PathBuf> {
        self.file(file_name(text))
    }
}

impl<P: Into<PathBuf>> From<P> for Folder {
    fn from(path: P) -> Folder {
        Folder(path.into())
    }
}

/// The file's name in a text `Folder::stamp` made (a text without a stamp is the name).
pub fn file_name(text: &str) -> &str {
    text.split('\0').next().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A name from a graph stays inside the folder it is joined to: SaveImage's `<prefix>_<number>.png` too.
    #[test]
    fn a_name_stays_inside_its_folder() {
        let out = Folder::new("/data/out");
        let saved = |prefix: &str| out.file(&format!("{prefix}_00001.png"));
        assert_eq!(saved("pixelago").unwrap(), out.path().join("pixelago_00001.png"));
        assert_eq!(saved("").unwrap(), out.path().join("_00001.png"));
        assert_eq!(
            saved("portraits/a b").unwrap(),
            out.path().join("portraits/a b_00001.png")
        );
        // (a prefix of dots alone only names a file: `.._00001.png`)
        assert_eq!(saved("..").unwrap(), out.path().join(".._00001.png"));
        for bad in ["/tmp/x", "../x", "a/../../x", "a\\..\\x", "/", "a\0b"] {
            assert!(saved(bad).is_err(), "{bad:?}");
        }
        assert!(out.file("").is_err());
    }

    /// A file's name carries its stamp: the same name is another text once the file has changed, so nothing made from
    /// the old file is reused; and the stamped text leads back to the file.
    #[test]
    fn a_changed_file_is_another_text() {
        let dir = std::env::temp_dir().join(format!("pixelago-stamp-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("loras")).unwrap();
        let f = Folder::new(&dir);
        let name = "loras/style.safetensors";
        let gone = f.stamp(name);
        assert_eq!(gone, format!("{name}\0"), "no file: no stamp");
        std::fs::write(dir.join(name), b"first").unwrap();
        let first = f.stamp(name);
        assert_eq!(first, f.stamp(name), "an unchanged file is the same text");
        std::fs::write(dir.join(name), b"retrained").unwrap();
        let second = f.stamp(name);
        assert!(first != gone && second != first, "{first:?} {second:?}");
        for t in [&gone, &first, &second] {
            assert_eq!(file_name(t), name);
            assert_eq!(f.stamped_file(t).unwrap(), dir.join(name));
            assert!(f.file(t).is_err(), "a stamped text is not itself a name");
        }
        assert_eq!(file_name("plain.safetensors"), "plain.safetensors");
        assert_eq!(f.stamp("../x"), "../x\0", "a name outside the folder is not looked at");
        assert!(f.stamped_file("../x\0").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
