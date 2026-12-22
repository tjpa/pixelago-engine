//! Positional file reads (`read_exact_at`) on every platform: Unix has them in `FileExt`; Windows reads at an offset
//! with `seek_read`, which may return fewer bytes, so it loops. Model code imports `ReadAt` in place of `FileExt`.

use std::fs::File;
use std::io;

pub trait ReadAt {
    /// Fills `buf` from the file's bytes at `offset`, without using the file's own position (Unix) or whatever it
    /// was (Windows moves it; no caller relies on it).
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
}

impl ReadAt for File {
    #[cfg(unix)]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(self, buf, offset)
    }

    #[cfg(windows)]
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match self.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer",
                    ));
                }
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

/// Tells the system the file's bytes `offset .. offset + len` will not be read again soon, so it drops them from its
/// page cache (Linux: `posix_fadvise` DONTNEED, from the C library the standard library links; elsewhere nothing). For
/// bytes the caller has copied into memory of its own: kept cached they are a second copy, and they push out files
/// that are read again (a LoRA, a model's head).
pub fn drop_cached(f: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        // (advice only: a failure leaves the cache as it was)
        let _ = unsafe { posix_fadvise(f.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, offset, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_at_offsets_whatever_the_position() {
        let path = std::env::temp_dir().join(format!("pixelago-fileio-{}", std::process::id()));
        let bytes: Vec<u8> = (0..=255u8).cycle().take(10_000).collect();
        std::fs::write(&path, &bytes).unwrap();
        let f = File::open(&path).unwrap();
        let mut a = [0u8; 100];
        f.read_exact_at(&mut a, 9_000).unwrap();
        assert_eq!(&a[..], &bytes[9_000..9_100]);
        let mut b = [0u8; 10];
        f.read_exact_at(&mut b, 3).unwrap();
        assert_eq!(&b[..], &bytes[3..13]);
        let mut past = [0u8; 10];
        assert_eq!(
            f.read_exact_at(&mut past, 9_995).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        drop(f);
        let _ = std::fs::remove_file(path);
    }
}
