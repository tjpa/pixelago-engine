//! The access token: what a connection must show before the engine does anything for it, unless it comes from the
//! engine's own machine (and `--require-token` was not given). Made from the system's randomness, and kept in a file
//! only its owner may read.

use std::io::Write;
use std::path::Path;

/// A new token: 128 random bits from the system, as 32 hexadecimal digits.
pub fn new_token() -> Result<String, String> {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).map_err(|e| format!("the system gave no random bytes: {e}"))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Whether two tokens are equal, in a time that does not depend on where they differ.
pub fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// The token in a file: its first line (None: the file is not there, or has none).
pub fn read(path: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(t.lines().next().map(|l| l.trim().to_string()).filter(|l| !l.is_empty())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("reading the access token in {}: {e}", path.display())),
    }
}

/// Keeps a token in a file only its owner may read: written whole beside it, then renamed over it.
pub fn write(path: &Path, token: &str) -> Result<(), String> {
    let part = path.with_file_name(format!(
        "{}.part",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let put = || -> std::io::Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        // (made anew, so its permissions are the ones asked for here)
        match std::fs::remove_file(&part) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let mut f = o.open(&part)?;
        writeln!(f, "{token}")?;
        f.sync_all()?;
        std::fs::rename(&part, path)
    };
    put().map_err(|e| format!("keeping the access token in {}: {e}", path.display()))
}

/// The token kept in `path`, or a new one kept there (`renew`: a new one whatever is there). One kept by an engine
/// that let others read it is closed to them.
pub fn kept(path: &Path, renew: bool) -> Result<String, String> {
    if !renew && let Some(t) = read(path)? {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("closing {} to other users: {e}", path.display()))?;
        }
        return Ok(t);
    }
    let t = new_token()?;
    write(path, &t)?;
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_kept_for_its_owner_only_and_renewed_when_asked() {
        let d = std::env::temp_dir().join(format!("pixelago-access-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let f = d.join("graphs/.token");
        let a = kept(&f, false).unwrap();
        assert!(a.len() == 32 && a.bytes().all(|c| c.is_ascii_hexdigit()), "{a}");
        assert_eq!(kept(&f, false).unwrap(), a);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = || std::fs::metadata(&f).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(), 0o600);
            // one an earlier engine left open
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(kept(&f, false).unwrap(), a);
            assert_eq!(mode(), 0o600);
        }
        let b = kept(&f, true).unwrap();
        assert_ne!(a, b);
        assert_eq!(read(&f).unwrap(), Some(b));
        // a place it cannot be kept is an error, not a token nobody can read
        std::fs::write(d.join("file"), "x").unwrap();
        assert!(kept(&d.join("file/.token"), false).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn tokens_are_equal_only_whole() {
        assert!(same_token("abc", "abc"));
        assert!(!same_token("abc", "abd") && !same_token("abc", "ab") && !same_token("", "a"));
    }
}
