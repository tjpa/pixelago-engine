//! H.264 encoding with NVENC, the video encoder on the graphics card. The NVIDIA driver carries its library, opened at
//! run time as NVML is (`system.rs`), so the engine links nothing.
//!
//! The library takes pointers to large versioned structures, of which this sets a few fields each; they are written
//! here as zeroed blocks with the fields at their offsets (`Block`) in version 13.0's 64-bit layout, which NVIDIA's
//! nvEncodeAPI.h defines and every later driver keeps reading.
//!
//! Frames go in as NV12 through the library's own input buffers and come out one at a time, in order: no frame
//! refers to a later one, so a frame's place in the file is its time.

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use cudarc::driver::CudaContext;

use crate::error::{Error, Result};

const API: u32 = 13;

/// A structure's version field: its own version, the API's and, for some, a flag at the top.
const fn version(v: u32) -> u32 {
    API | v << 16 | 7 << 28
}
const FLAG: u32 = 1 << 31;

/// A structure of the library's: `size` bytes, zero but for the fields set.
struct Block(Vec<u64>);

impl Block {
    fn new(size: usize, version: u32) -> Block {
        let mut b = Block(vec![0; size.div_ceil(8)]);
        b.set(0, version);
        b
    }

    fn at<T>(&mut self, offset: usize) -> *mut T {
        assert!(
            offset + size_of::<T>() <= self.0.len() * 8 && offset.is_multiple_of(align_of::<T>()),
            "NVENC: no such field"
        );
        // SAFETY: inside the block, as just checked
        unsafe { self.0.as_mut_ptr().cast::<u8>().add(offset).cast() }
    }

    fn set<T: Copy>(&mut self, offset: usize, v: T) {
        // SAFETY: `at` checks the place and its alignment
        unsafe { self.at::<T>(offset).write(v) }
    }

    /// (T is a plain number or pointer: any bytes are one)
    fn get<T: Copy>(&mut self, offset: usize) -> T {
        // SAFETY: as `set`
        unsafe { self.at::<T>(offset).read() }
    }

    fn ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Guid(u32, u16, u16, [u8; 8]);

const H264: Guid = Guid(
    0x6bc82762,
    0x4e63,
    0x4ca4,
    [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
);
const HIGH_PROFILE: Guid = Guid(
    0xe7cbc309,
    0x4f7a,
    0x4b89,
    [0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10],
);
/// The sixth of seven presets, fastest to best.
const PRESET_6: Guid = Guid(
    0x8e75c279,
    0x6299,
    0x4ab6,
    [0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5],
);
const TUNING_HIGH_QUALITY: u32 = 1;
const NV12: u32 = 1;
const RATE_VBR: u32 = 1;
const FRAME_PICTURE: u32 = 1;
const DEVICE_CUDA: u32 = 1;
/// The sizes the encoder takes, by their places in the header's list of capabilities.
const CAP_MOST: [u32; 2] = [16, 17];
const CAP_LEAST: [u32; 2] = [45, 46];

const ERR_OUT_OF_MEMORY: i32 = 10;
const ERR_INVALID_VERSION: i32 = 15;

type Session = *mut c_void;
type Status = i32;
/// A function of the session and one structure or buffer.
type WithOne = unsafe extern "system" fn(Session, *mut c_void) -> Status;

/// The library's functions, by their places in the list it fills in.
struct Api {
    _lib: libloading::Library,
    list: Block,
}

impl Api {
    fn open() -> Result<Api> {
        let name = if cfg!(windows) {
            "nvEncodeAPI64.dll"
        } else {
            "libnvidia-encode.so.1"
        };
        let missing = |why: String| {
            Error::Node(format!(
                "Save video needs the video encoder of an NVIDIA card (NVENC), and its library did not open: {why}. It \
                 comes with the NVIDIA driver; some Linux packages leave it out (libnvidia-encode)."
            ))
        };
        // SAFETY: the driver's own library; the entry point has the header's signature, and fills in a list of the
        // size its version says
        unsafe {
            let lib = libloading::Library::new(name).map_err(|e| missing(e.to_string()))?;
            let create: libloading::Symbol<unsafe extern "system" fn(*mut c_void) -> Status> = lib
                .get(b"NvEncodeAPICreateInstance\0")
                .map_err(|e| missing(e.to_string()))?;
            let mut list = Block::new(2552, version(2));
            let r = create(list.ptr());
            if r == ERR_INVALID_VERSION {
                return Err(missing("the driver is too old for it".into()));
            }
            if r != 0 {
                return Err(missing(format!("error {r}")));
            }
            Ok(Api { _lib: lib, list })
        }
    }

    /// The function at `offset` of the list, as an `F` (a function pointer type).
    ///
    /// # Safety
    /// `F` is that function's type.
    unsafe fn f<F: Copy>(&mut self, offset: usize) -> Result<F> {
        assert_eq!(size_of::<F>(), size_of::<usize>());
        if self.list.get::<usize>(offset) == 0 {
            return Err(Error::Internal("NVENC: the driver leaves out a function".into()));
        }
        Ok(self.list.get(offset))
    }
}

/// What to encode.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// even, both
    pub w: u32,
    pub h: u32,
    pub fps: (u32, u32),
    /// the constant quality aimed at, 1 (best) to 51
    pub quality: u8,
}

/// An encoder running: a session of the library's on the engine's GPU, with one buffer in and one out.
pub struct Encoder {
    api: Api,
    ctx: Arc<CudaContext>,
    session: Session,
    input: *mut c_void,
    output: *mut c_void,
    set: Settings,
    frame: u32,
}

impl Encoder {
    pub fn new(ctx: &Arc<CudaContext>, set: Settings) -> Result<Encoder> {
        ctx.bind_to_thread()?;
        let mut api = Api::open()?;
        let mut open = Block::new(1552, version(1));
        open.set(4, DEVICE_CUDA);
        open.set(8, ctx.cu_ctx());
        open.set(24, API);
        let mut session: Session = std::ptr::null_mut();
        // SAFETY: the list's functions at the header's places, given blocks of the header's sizes and versions; the
        // CUDA context outlives the session (`ctx` is kept)
        let r = unsafe {
            let f: unsafe extern "system" fn(*mut c_void, *mut Session) -> Status = api.f(240)?;
            f(open.ptr(), &mut session)
        };
        // (the session is closed by Drop from here on, also one that failed to open, as the library asks)
        let mut e = Encoder {
            api,
            ctx: ctx.clone(),
            session,
            input: std::ptr::null_mut(),
            output: std::ptr::null_mut(),
            set,
            frame: 0,
        };
        match r {
            0 => {}
            1 | 2 => {
                return Err(Error::Node(
                    "Save video needs a card with a video encoder (NVENC), and this one has none. Get video frame \
                     still works."
                        .into(),
                ));
            }
            r => e.check(r, "opening the encoder")?,
        }
        let most = [e.cap(CAP_MOST[0])?, e.cap(CAP_MOST[1])?];
        let least = [e.cap(CAP_LEAST[0])?, e.cap(CAP_LEAST[1])?];
        if set.w > most[0] || set.h > most[1] || set.w < least[0] || set.h < least[1] {
            return Err(Error::Node(format!(
                "Save video: the video is {} x {}, and this card's H.264 encoder takes {} x {} to {} x {}",
                set.w, set.h, least[0], least[1], most[0], most[1]
            )));
        }
        e.start()?;
        Ok(e)
    }

    /// `r`, a call's answer, as an error saying what was being done.
    fn check(&mut self, r: Status, doing: &str) -> Result<()> {
        if r == 0 {
            return Ok(());
        }
        // SAFETY: the library's text for the session's last error, valid until its next call
        let why = unsafe {
            let f: unsafe extern "system" fn(Session) -> *const c_char = self.api.f(304)?;
            let p = if self.session.is_null() {
                std::ptr::null()
            } else {
                f(self.session)
            };
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().trim().to_string()
            }
        };
        let m = format!(
            "the video encoder: {doing}: error {r}{}{why}",
            if why.is_empty() { "" } else { ": " }
        );
        Err(match r {
            ERR_OUT_OF_MEMORY => Error::OutOfMemory(m),
            _ => Error::Cuda(m),
        })
    }

    /// Calls the function at `offset`, which takes the session and one structure.
    fn call(&mut self, offset: usize, b: &mut Block, doing: &str) -> Result<()> {
        // SAFETY: only functions of this shape are called so, with their own structure
        let r = unsafe { self.api.f::<WithOne>(offset)?(self.session, b.ptr()) };
        self.check(r, doing)
    }

    fn cap(&mut self, cap: u32) -> Result<u32> {
        let mut p = Block::new(256, version(1));
        p.set(4, cap);
        let mut v = 0i32;
        // SAFETY: the header's signature
        let r = unsafe {
            let f: unsafe extern "system" fn(Session, Guid, *mut c_void, *mut i32) -> Status = self.api.f(64)?;
            f(self.session, H264, p.ptr(), &mut v)
        };
        self.check(r, "asking what it can do")?;
        Ok(v.max(0) as u32)
    }

    fn start(&mut self) -> Result<()> {
        let Settings { w, h, fps, quality } = self.set;
        const CONFIG: usize = 8;
        const CONFIG_BYTES: usize = 3584;
        let mut preset = Block::new(5128, version(5) | FLAG);
        preset.set(CONFIG, version(9) | FLAG);
        // SAFETY: the header's signature
        let r = unsafe {
            let f: unsafe extern "system" fn(Session, Guid, Guid, u32, *mut c_void) -> Status = self.api.f(320)?;
            f(self.session, H264, PRESET_6, TUNING_HIGH_QUALITY, preset.ptr())
        };
        self.check(r, "reading its preset")?;

        // the preset's configuration, changed: a key frame every two seconds (where players can seek to), no frame
        // that refers to a later one, and a constant quality
        let mut c = Block::new(CONFIG_BYTES, 0);
        c.0.copy_from_slice(&preset.0[CONFIG / 8..(CONFIG + CONFIG_BYTES) / 8]);
        let gop = (2 * fps.0).div_ceil(fps.1).max(1);
        c.set(4, HIGH_PROFILE);
        c.set(20, gop);
        c.set(24, 1i32);
        const RC: usize = 40;
        c.set(RC + 4, RATE_VBR);
        // (no average, no ceiling: the quality alone decides)
        c.set(RC + 20, 0u32);
        c.set(RC + 24, 0u32);
        // spatial adaptive quantisation (bit 3): flat areas, where banding shows, get more bits; no lookahead (bit 5),
        // so each frame comes out as it goes in
        let bits: u32 = c.get(RC + 36);
        c.set(RC + 36, (bits | 1 << 3) & !(1 << 5));
        c.set(RC + 88, quality);
        c.set(RC + 90, 0u16);
        const CODEC: usize = 168;
        // the stream's parameters go in the file's header, not in the stream (bit 7), and not again at each key frame
        let bits: u32 = c.get(CODEC);
        c.set(CODEC, (bits | 1 << 7) & !(1 << 12));
        c.set(CODEC + 8, gop);
        // the colours: BT.709, limited range, as `nv12` makes them
        const VUI: usize = CODEC + 72;
        c.set(VUI + 8, 1u32);
        c.set(VUI + 12, 5u32);
        c.set(VUI + 16, 0u32);
        c.set(VUI + 20, 1u32);
        for k in [24, 28, 32] {
            c.set(VUI + k, 1u32);
        }

        let mut init = Block::new(1800, version(7) | FLAG);
        init.set(4, H264);
        init.set(20, PRESET_6);
        for (k, v) in [
            (36, w),
            (40, h),
            (44, w),
            (48, h),
            (52, fps.0),
            (56, fps.1),
            // (frames answered in the call, their types chosen by the encoder)
            (60, 0),
            (64, 1),
            (136, TUNING_HIGH_QUALITY),
        ] {
            init.set(k, v);
        }
        init.set(88, c.ptr());
        self.call(96, &mut init, "starting")?;

        let mut b = Block::new(776, version(2));
        b.set(4, w);
        b.set(8, h);
        b.set(16, NV12);
        self.call(104, &mut b, "making its input buffer")?;
        self.input = b.get(24);
        let mut b = Block::new(776, version(1));
        self.call(120, &mut b, "making its output buffer")?;
        self.output = b.get(16);
        Ok(())
    }

    /// The stream's parameter sets (SPS and PPS), each after a start code.
    pub fn parameters(&mut self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; 1024];
        let mut n = 0u32;
        let mut b = Block::new(1544, version(1));
        b.set(4, out.len() as u32);
        b.set(16, out.as_mut_ptr());
        b.set(24, &mut n as *mut u32);
        self.call(184, &mut b, "reading the stream's parameters")?;
        out.truncate(n as usize);
        Ok(out)
    }

    /// Encodes the next frame, `w` x `h` 8-bit RGB: its NAL units, each after a start code.
    pub fn encode(&mut self, rgb: &[u8]) -> Result<Vec<u8>> {
        let Settings { w, h, .. } = self.set;
        assert_eq!(rgb.len(), w as usize * h as usize * 3);
        self.ctx.bind_to_thread()?;

        let mut lock = Block::new(1544, version(1));
        lock.set(8, self.input);
        self.call(160, &mut lock, "opening its input buffer")?;
        let (p, pitch): (*mut u8, u32) = (lock.get(16), lock.get(24));
        // SAFETY: a locked NV12 buffer: h rows of luma and h / 2 of chroma, `pitch` bytes apart
        let buf = unsafe { std::slice::from_raw_parts_mut(p, pitch as usize * h as usize * 3 / 2) };
        nv12(rgb, w as usize, h as usize, buf, pitch as usize);
        // SAFETY: the header's signature, for the buffer just locked
        let r = unsafe { self.api.f::<WithOne>(168)?(self.session, self.input) };
        self.check(r, "closing its input buffer")?;

        let mut pic = Block::new(3360, version(7) | FLAG);
        for (k, v) in [
            (4, w),
            (8, h),
            (12, pitch),
            (20, self.frame),
            (64, NV12),
            (68, FRAME_PICTURE),
        ] {
            pic.set(k, v);
        }
        pic.set(24, self.frame as u64);
        pic.set(40, self.input);
        pic.set(48, self.output);
        self.call(136, &mut pic, "encoding a frame")?;
        self.frame += 1;

        let mut lock = Block::new(1544, version(2) | FLAG);
        lock.set(8, self.output);
        self.call(144, &mut lock, "reading a frame back")?;
        let (n, p): (u32, *const u8) = (lock.get(36), lock.get(56));
        // SAFETY: the locked bitstream, `n` bytes
        let bytes = unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec();
        // SAFETY: as above
        let r = unsafe { self.api.f::<WithOne>(152)?(self.session, self.output) };
        self.check(r, "closing its output buffer")?;
        Ok(bytes)
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.session.is_null() {
            return;
        }
        let _ = self.ctx.bind_to_thread();
        // SAFETY: the session's own buffers, then the session, each let go once
        unsafe {
            for (offset, h) in [(112, self.input), (128, self.output)] {
                if !h.is_null()
                    && let Ok(f) = self.api.f::<WithOne>(offset)
                {
                    f(self.session, h);
                }
            }
            if let Ok(f) = self.api.f::<unsafe extern "system" fn(Session) -> Status>(224) {
                f(self.session);
            }
        }
    }
}

/// `w` x `h` RGB (both even) as NV12 in `out`, rows `pitch` apart: BT.709 in limited range, chroma at half size where
/// H.264 takes it to be by default (level with the left column of each pair, between its rows).
fn nv12(rgb: &[u8], w: usize, h: usize, out: &mut [u8], pitch: usize) {
    // (16.16 fixed point: 219/255 and 224/255 of BT.709's weights; each chroma row sums to 0, so grey stays grey)
    const Y: [i32; 3] = [11966, 40254, 4064];
    const U: [i32; 3] = [-6596, -22189, 28785];
    const V: [i32; 3] = [28785, -26145, -2640];
    let dot = |k: [i32; 3], p: [i32; 3]| k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
    let px = |x: usize, y: usize| {
        let i = (y * w + x) * 3;
        [rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32]
    };
    let (luma, chroma) = out.split_at_mut(pitch * h);
    let pairs = h / 2;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let band = pairs.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (k, (l, c)) in luma
            .chunks_mut(2 * band * pitch)
            .zip(chroma.chunks_mut(band * pitch))
            .enumerate()
        {
            let px = &px;
            s.spawn(move || {
                let top = 2 * k * band;
                for (y, row) in l.chunks_mut(pitch).enumerate() {
                    for (x, o) in row[..w].iter_mut().enumerate() {
                        *o = (16 + ((dot(Y, px(x, top + y)) + (1 << 15)) >> 16)) as u8;
                    }
                }
                for (y, row) in c.chunks_mut(pitch).enumerate() {
                    let y = top + 2 * y;
                    for (i, o) in row[..w].chunks_exact_mut(2).enumerate() {
                        let x = 2 * i;
                        let mut sum = [0i32; 3];
                        for (x, weight) in [(x.saturating_sub(1), 1), (x, 2), (x + 1, 1)] {
                            for y in [y, y + 1] {
                                let p = px(x, y);
                                for (s, p) in sum.iter_mut().zip(p) {
                                    *s += weight * p;
                                }
                            }
                        }
                        // (eight parts in all: 3 bits more)
                        o[0] = (128 + ((dot(U, sum) + (1 << 18)) >> 19)) as u8;
                        o[1] = (128 + ((dot(V, sum) + (1 << 18)) >> 19)) as u8;
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv12_has_bt709s_values() {
        // white, black, and the primaries (their BT.709 limited-range values)
        for (rgb, want) in [
            ([255, 255, 255], [235, 128, 128]),
            ([0, 0, 0], [16, 128, 128]),
            ([128, 128, 128], [126, 128, 128]),
            ([255, 0, 0], [63, 102, 240]),
            ([0, 255, 0], [173, 42, 26]),
            ([0, 0, 255], [32, 240, 118]),
        ] {
            let (w, h, pitch) = (6, 4, 8);
            let px: Vec<u8> = rgb.iter().copied().cycle().take(w * h * 3).collect();
            let mut out = vec![0; pitch * h * 3 / 2];
            nv12(&px, w, h, &mut out, pitch);
            for y in 0..h {
                assert_eq!(out[y * pitch..][..w], [want[0]; 6], "{rgb:?}");
            }
            for y in 0..h / 2 {
                let row = &out[(h + y) * pitch..][..w];
                assert_eq!(row, [want[1], want[2]].repeat(3), "{rgb:?}");
            }
        }
    }

    #[test]
    fn the_structures_versions_are_the_headers() {
        assert_eq!(version(1), 0x7001_000d);
        assert_eq!(version(7) | FLAG, 0xf007_000d);
    }
}
