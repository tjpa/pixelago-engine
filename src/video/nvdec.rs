//! Decoding video with NVDEC, the video decoder on the graphics card. As the encoder's (`nvenc.rs`), its library is the
//! NVIDIA driver's own, opened at run time.
//!
//! The library reads the stream itself (`cuvidParseVideoData`): it calls back with the stream's format, with each
//! picture to decode, and with each to show, in the order they are shown. A shown picture is on the GPU as luma and
//! chroma; a kernel makes it RGB there (`video.cu`), and it comes to the host as `Frames` keeps it.

use std::ffi::{c_int, c_short, c_uint, c_ulong, c_void};

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Error, Result};
use crate::launch::{arg, launch};
use crate::tensor::{DType, Tensor};

use super::demux::{Codec, Colour};

pub(crate) static VIDEO: KernelSource = KernelSource {
    name: "video",
    src: include_str!("../../kernels/video.cu"),
    no_fma: false,
};

// ---- the library's structures (nvcuvid.h and cuviddec.h, Video Codec SDK 12 and later) ----

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Rect<T> {
    left: T,
    top: T,
    right: T,
    bottom: T,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Format {
    codec: c_uint,
    rate: [c_uint; 2],
    progressive: u8,
    luma_bits_past_8: u8,
    chroma_bits_past_8: u8,
    surfaces: u8,
    coded: [c_uint; 2],
    shown: Rect<c_int>,
    chroma: c_uint,
    bitrate: c_uint,
    aspect: [c_int; 2],
    /// the video format in 3 bits, then whether the range is full
    signal: u8,
    primaries: u8,
    transfer: u8,
    matrix: u8,
    header_bytes: c_uint,
}

#[repr(C)]
#[derive(Default)]
struct Caps {
    codec: c_uint,
    chroma: c_uint,
    bits_past_8: c_uint,
    _reserved: [c_uint; 3],
    supported: u8,
    decoders: u8,
    outputs: u16,
    most: [c_uint; 2],
    most_blocks: c_uint,
    least: [u16; 2],
    histogram: u8,
    histogram_bits: u8,
    histogram_bins: u16,
    _reserved3: [c_uint; 10],
}

#[repr(C)]
struct Create {
    size: [c_ulong; 2],
    surfaces: c_ulong,
    codec: c_uint,
    chroma: c_uint,
    flags: c_ulong,
    bits_past_8: c_ulong,
    intra_only: c_ulong,
    most: [c_ulong; 2],
    _reserved1: c_ulong,
    shown: Rect<c_short>,
    output: c_uint,
    deinterlace: c_uint,
    target: [c_ulong; 2],
    outputs: c_ulong,
    lock: *mut c_void,
    target_rect: Rect<c_short>,
    histogram: c_ulong,
    _reserved2: [c_ulong; 4],
}

#[repr(C)]
struct Show {
    picture: c_int,
    progressive: c_int,
    top_first: c_int,
    repeat: c_int,
    time: i64,
}

#[repr(C)]
struct Process {
    progressive: c_int,
    second_field: c_int,
    top_first: c_int,
    unpaired: c_int,
    _flags: [c_uint; 2],
    raw_in: u64,
    raw_in_layout: [c_uint; 2],
    raw_out: u64,
    raw_out_layout: [c_uint; 2],
    stream: *mut c_void,
    _reserved: [c_uint; 46],
    histogram: *mut u64,
    _reserved2: *mut c_void,
}

#[repr(C)]
struct Packet {
    flags: c_ulong,
    bytes: c_ulong,
    data: *const u8,
    time: i64,
}
const PACKET_END: c_ulong = 1;
const PACKET_TIME: c_ulong = 2;
const PACKET_WHOLE_PICTURE: c_ulong = 8;

type Callback<T> = unsafe extern "system" fn(*mut c_void, *mut T) -> c_int;

#[repr(C)]
struct Parser {
    codec: c_uint,
    surfaces: c_uint,
    clock: c_uint,
    error_threshold: c_uint,
    display_delay: c_uint,
    _annex_b: c_uint,
    _reserved: [c_uint; 4],
    user: *mut c_void,
    sequence: Option<Callback<Format>>,
    decode: Option<Callback<c_void>>,
    display: Option<Callback<Show>>,
    operating_point: Option<Callback<c_void>>,
    message: Option<Callback<c_void>>,
    _reserved2: [*mut c_void; 5],
    extended: *mut c_void,
}

type Status = c_int;

/// The library's functions this calls.
struct Api {
    caps: unsafe extern "system" fn(*mut Caps) -> Status,
    create: unsafe extern "system" fn(*mut *mut c_void, *mut Create) -> Status,
    destroy: unsafe extern "system" fn(*mut c_void) -> Status,
    decode: unsafe extern "system" fn(*mut c_void, *mut c_void) -> Status,
    map: unsafe extern "system" fn(*mut c_void, c_int, *mut u64, *mut c_uint, *mut Process) -> Status,
    unmap: unsafe extern "system" fn(*mut c_void, u64) -> Status,
    parser: unsafe extern "system" fn(*mut *mut c_void, *mut Parser) -> Status,
    parse: unsafe extern "system" fn(*mut c_void, *mut Packet) -> Status,
    destroy_parser: unsafe extern "system" fn(*mut c_void) -> Status,
    _lib: libloading::Library,
}

impl Api {
    fn open() -> Result<Api> {
        let name = if cfg!(windows) {
            "nvcuvid.dll"
        } else {
            "libnvcuvid.so.1"
        };
        let missing = |e: libloading::Error| {
            Error::Node(format!(
                "Load video needs the video decoder of an NVIDIA card (NVDEC), and its library did not open: {e}. It \
                 comes with the NVIDIA driver; some Linux packages leave it out (libnvcuvid, libnvidia-decode)."
            ))
        };
        // SAFETY: the driver's own library, and the header's signatures
        unsafe {
            let lib = libloading::Library::new(name).map_err(missing)?;
            macro_rules! f {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes()).map_err(missing)?
                };
            }
            Ok(Api {
                caps: f!("cuvidGetDecoderCaps"),
                create: f!("cuvidCreateDecoder"),
                destroy: f!("cuvidDestroyDecoder"),
                decode: f!("cuvidDecodePicture"),
                map: f!("cuvidMapVideoFrame64"),
                unmap: f!("cuvidUnmapVideoFrame64"),
                parser: f!("cuvidCreateVideoParser"),
                parse: f!("cuvidParseVideoData"),
                destroy_parser: f!("cuvidDestroyVideoParser"),
                _lib: lib,
            })
        }
    }
}

fn check(r: Status, doing: &str) -> Result<()> {
    match r {
        0 => Ok(()),
        // (CUDA_ERROR_OUT_OF_MEMORY)
        2 => Err(Error::OutOfMemory(format!("the video decoder: {doing}: out of memory"))),
        r => Err(Error::Cuda(format!("the video decoder: {doing}: error {r}"))),
    }
}

/// The kernel's `Look`, field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Look {
    pitch: u32,
    rows: u32,
    left: i32,
    top: i32,
    w: i32,
    h: i32,
    sub_x: i32,
    sub_y: i32,
    apart: i32,
    wide: i32,
    turn: i32,
    curve: i32,
    gbr: i32,
    wide_primaries: i32,
    y0: f32,
    ys: f32,
    cs: f32,
    rv: f32,
    gu: f32,
    gv: f32,
    bu: f32,
}

/// What a stream's colours mean, `by` the file where the stream leaves it out, and guessed by size where both do: the
/// matrix's red and blue weights (none: the planes are green, blue and red), and the numbers.
fn colours(f: &Format, by: Option<Colour>) -> (Option<(f32, f32)>, Colour) {
    let own = Colour {
        primaries: f.primaries,
        transfer: f.transfer,
        matrix: f.matrix,
        full: f.signal >> 3 & 1 == 1,
    };
    // (2: not told; 0 is one only for a matrix, of a picture whose chroma is whole)
    let told = |v: u8| v != 2 && v != 0;
    let whole = f.chroma == 3;
    let pick = |a: u8, b: Option<u8>| if told(a) { a } else { b.unwrap_or(a) };
    let c = Colour {
        primaries: pick(own.primaries, by.map(|b| b.primaries)),
        transfer: pick(own.transfer, by.map(|b| b.transfer)),
        matrix: if whole && own.matrix == 0 && told(own.primaries) {
            0
        } else {
            pick(own.matrix, by.map(|b| b.matrix))
        },
        full: own.full || by.is_some_and(|b| b.full),
    };
    let weights = match c.matrix {
        0 if whole && told(own.primaries) => None,
        1 => Some((0.2126, 0.0722)),
        4 => Some((0.30, 0.11)),
        5 | 6 => Some((0.299, 0.114)),
        7 => Some((0.212, 0.087)),
        9 | 10 => Some((0.2627, 0.0593)),
        // (HD video is BT.709, smaller video BT.601)
        _ if f.coded[0].max(f.coded[1]) >= 1280 || f.coded[0].min(f.coded[1]) >= 720 => Some((0.2126, 0.0722)),
        _ => Some((0.299, 0.114)),
    };
    (weights, c)
}

/// The decoder's chroma formats as (samples each way, the output's number for 8 bits, one plane or two).
fn layout(chroma: u32) -> (i32, i32, u32, bool) {
    match chroma {
        2 => (2, 1, 4, false),
        3 => (1, 1, 2, true),
        // (a grey picture comes with chroma that says grey)
        _ => (2, 2, 0, false),
    }
}

/// What to decode, and what to do with each frame.
pub struct Job<'a> {
    pub codec: Codec,
    pub turn: u8,
    /// what the file says of the colours
    pub colour: Option<Colour>,
    /// whether the frame shown at a time is wanted
    pub wanted: &'a dyn Fn(i64) -> bool,
    /// takes each frame wanted, in the order they are shown: its time, its width and height upright, its RGB
    pub frame: &'a mut dyn FnMut(i64, (u32, u32), Vec<u8>) -> Result<()>,
}

struct State<'a, 'b> {
    e: &'a Engine,
    api: &'a Api,
    job: &'a mut Job<'b>,
    decoder: *mut c_void,
    format: Option<Format>,
    look: Option<Look>,
    /// the first thing that went wrong in a callback
    failed: Option<Error>,
}

impl Drop for State<'_, '_> {
    fn drop(&mut self) {
        if !self.decoder.is_null() {
            // SAFETY: made by the library, let go once
            unsafe { (self.api.destroy)(self.decoder) };
        }
    }
}

impl State<'_, '_> {
    /// Makes the decoder for the stream's format, or finds the one there is still right. Answers its surfaces.
    fn start(&mut self, f: &Format) -> Result<c_int> {
        let surfaces = f.surfaces.max(1) as c_int;
        if let Some(old) = &self.format {
            let same = (old.coded, old.shown, old.chroma, old.luma_bits_past_8, old.surfaces)
                == (f.coded, f.shown, f.chroma, f.luma_bits_past_8, f.surfaces);
            if !same {
                return Err(Error::Node(
                    "Load video: the video changes its size or its kind on the way, which is not read here".into(),
                ));
            }
            return Ok(surfaces);
        }
        let bits = 8 + f.luma_bits_past_8.max(f.chroma_bits_past_8) as u32;
        let (sub_x, sub_y, output, apart) = layout(f.chroma);
        let output = output + (bits > 8) as u32;
        let mut caps = Caps {
            codec: f.codec,
            chroma: f.chroma,
            bits_past_8: bits - 8,
            ..Caps::default()
        };
        // SAFETY: the header's structure
        check(unsafe { (self.api.caps)(&mut caps) }, "asking what it can do")?;
        let [w, h] = f.coded;
        let what = format!(
            "{}, {bits} bits a channel, {}",
            self.job.codec.name(),
            ["grey", "4:2:0", "4:2:2", "4:4:4"][f.chroma.min(3) as usize]
        );
        if caps.supported == 0 || caps.outputs >> output & 1 == 0 {
            return Err(Error::Node(format!(
                "Load video: this graphics card does not decode this kind of video ({what}). Saved again as H.264, \
                 8 bits, 4:2:0, it loads."
            )));
        }
        if w > caps.most[0] || h > caps.most[1] || w < caps.least[0] as u32 || h < caps.least[1] as u32 {
            return Err(Error::Node(format!(
                "Load video: the video is {w} x {h}, and this card decodes {what} of {} x {} to {} x {}",
                caps.least[0], caps.least[1], caps.most[0], caps.most[1]
            )));
        }
        // (the surfaces have even sides)
        let (tw, th) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let whole = Rect {
            left: 0,
            top: 0,
            right: tw as c_short,
            bottom: th as c_short,
        };
        let mut create = Create {
            size: [w as c_ulong, h as c_ulong],
            surfaces: surfaces as c_ulong,
            codec: f.codec,
            chroma: f.chroma,
            // (the decoder's own circuits)
            flags: 4,
            bits_past_8: (bits - 8) as c_ulong,
            intra_only: 0,
            most: [w as c_ulong, h as c_ulong],
            _reserved1: 0,
            shown: whole,
            output,
            // (interlaced video: each frame made whole from its two halves)
            deinterlace: if f.progressive != 0 { 0 } else { 2 },
            target: [tw as c_ulong, th as c_ulong],
            outputs: 1,
            lock: std::ptr::null_mut(),
            target_rect: Rect::default(),
            histogram: 0,
            _reserved2: [0; 4],
        };
        // SAFETY: the header's structure; the decoder is let go by Drop
        check(unsafe { (self.api.create)(&mut self.decoder, &mut create) }, "starting")?;

        let (weights, c) = colours(f, self.job.colour);
        // (in units of an 8-bit value: a 10-bit value's top 8 bits, then a fraction)
        let peak = ((1u32 << bits) - 1) as f32 / (1u32 << (bits - 8)) as f32;
        let (y0, ys, cs) = if c.full {
            (0.0, 1.0 / peak, 1.0 / peak)
        } else {
            (16.0, 1.0 / 219.0, 1.0 / 224.0)
        };
        let (kr, kb) = weights.unwrap_or((0.0, 0.0));
        let kg = 1.0 - kr - kb;
        self.look = Some(Look {
            pitch: 0,
            rows: th,
            left: f.shown.left,
            top: f.shown.top,
            w: f.shown.right - f.shown.left,
            h: f.shown.bottom - f.shown.top,
            sub_x,
            sub_y,
            apart: apart as i32,
            wide: (bits > 8) as i32,
            turn: self.job.turn as i32,
            curve: match c.transfer {
                16 => 1,
                18 => 2,
                _ => 0,
            },
            gbr: weights.is_none() as i32,
            wide_primaries: (c.primaries == 9) as i32,
            y0,
            ys,
            cs,
            rv: 2.0 * (1.0 - kr),
            gu: 2.0 * kb * (1.0 - kb) / kg,
            gv: 2.0 * kr * (1.0 - kr) / kg,
            bu: 2.0 * (1.0 - kb),
        });
        let l = self.look.as_ref().expect("just set");
        if l.w < 1 || l.h < 1 || l.left < 0 || l.top < 0 || f.shown.right > tw as i32 || f.shown.bottom > th as i32 {
            return Err(Error::Node(
                "Load video: the video's own size is not one it can have".into(),
            ));
        }
        self.format = Some(*f);
        Ok(surfaces)
    }

    fn show(&mut self, s: &Show) -> Result<()> {
        if !(self.job.wanted)(s.time) {
            return Ok(());
        }
        let Some(mut look) = self.look else {
            return Err(Error::Internal("the video decoder shows a frame of no format".into()));
        };
        let dev = &self.e.dev;
        // SAFETY: a plain structure, for which zeros are "nothing asked"
        let mut p: Process = unsafe { std::mem::zeroed() };
        p.progressive = s.progressive;
        p.top_first = s.top_first;
        p.unpaired = (s.repeat < 0) as c_int;
        p.stream = dev.cu_stream().cast();
        let (mut at, mut pitch) = (0u64, 0u32);
        // SAFETY: the decoder this made, a picture it says is ready
        check(
            unsafe { (self.api.map)(self.decoder, s.picture, &mut at, &mut pitch, &mut p) },
            "reading a frame",
        )?;
        look.pitch = pitch;
        let rgb = (|| {
            let n = look.w as usize * look.h as usize;
            let out = Tensor::alloc(dev, DType::U8, [n * 3])?;
            let (op, count) = (out.ptr(), n as u32);
            launch(
                dev,
                &dev.function(&VIDEO, "v_rgb")?,
                (n.div_ceil(256) as u32, 1, 1),
                256,
                0,
                &mut [arg(&at), arg(&op), arg(&look), arg(&count)],
            )?;
            // (done with the frame when it returns)
            out.to_bytes()
        })();
        // SAFETY: the frame mapped above, once
        let unmapped = check(unsafe { (self.api.unmap)(self.decoder, at) }, "letting a frame go");
        let rgb = rgb?;
        unmapped?;
        let (w, h) = (look.w as u32, look.h as u32);
        let size = if look.turn & 1 == 1 { (h, w) } else { (w, h) };
        (self.job.frame)(s.time, size, rgb)
    }

    /// A callback's answer: `ok`, or 0 for an error, which is kept.
    fn answer(&mut self, r: Result<c_int>) -> c_int {
        match r {
            Ok(v) => v,
            Err(e) => {
                self.failed.get_or_insert(e);
                0
            }
        }
    }
}

/// The state behind a callback, and `f` run on it: nothing more once something failed, and no panic goes through C.
///
/// # Safety
/// `user` is the `State` that `decode` gave the parser, which nothing else uses while the library runs.
unsafe fn with(user: *mut c_void, f: impl FnOnce(&mut State) -> Result<c_int>) -> c_int {
    // SAFETY: the caller's
    let s = unsafe { &mut *user.cast::<State>() };
    if s.failed.is_some() {
        return 0;
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(s)))
        .unwrap_or_else(|_| Err(Error::Internal("reading a video panicked".into())));
    s.answer(r)
}

unsafe extern "system" fn on_sequence(user: *mut c_void, f: *mut Format) -> c_int {
    // SAFETY: the library's format, for this call
    unsafe { with(user, |s| s.start(&*f)) }
}

unsafe extern "system" fn on_decode(user: *mut c_void, picture: *mut c_void) -> c_int {
    // SAFETY: the library's own structure, handed back to it
    unsafe {
        with(user, |s| {
            check((s.api.decode)(s.decoder, picture), "decoding a frame").map(|_| 1)
        })
    }
}

unsafe extern "system" fn on_display(user: *mut c_void, show: *mut Show) -> c_int {
    if show.is_null() {
        return 1;
    }
    // SAFETY: as `on_sequence`
    unsafe { with(user, |s| s.show(&*show).map(|_| 1)) }
}

/// Decodes a stream: `next` gives its packets in order, each with the time its frame is shown at, until None.
pub fn decode(e: &Engine, job: &mut Job, next: &mut dyn FnMut() -> Result<Option<(Vec<u8>, i64)>>) -> Result<()> {
    e.dev.ctx.bind_to_thread()?;
    let api = Api::open()?;
    let codec = match job.codec {
        Codec::H264 => 4,
        Codec::Hevc => 8,
        Codec::Vp9 => 10,
        Codec::Av1 => 11,
    };
    let mut state = State {
        e,
        api: &api,
        job,
        decoder: std::ptr::null_mut(),
        format: None,
        look: None,
        failed: None,
    };
    let state: *mut State = &mut state;
    let mut p = Parser {
        codec,
        // (the stream's own number, once its format is known)
        surfaces: 1,
        clock: 0,
        error_threshold: 0,
        display_delay: 0,
        _annex_b: 0,
        _reserved: [0; 4],
        user: state.cast(),
        sequence: Some(on_sequence),
        decode: Some(on_decode),
        display: Some(on_display),
        operating_point: None,
        message: None,
        _reserved2: [std::ptr::null_mut(); 5],
        extended: std::ptr::null_mut(),
    };
    let mut parser = std::ptr::null_mut();
    // SAFETY: the header's structure
    check(unsafe { (api.parser)(&mut parser, &mut p) }, "reading the stream")?;
    let feed = |data: &[u8], time: Option<i64>| -> Result<()> {
        let mut packet = Packet {
            flags: time.map_or(PACKET_END, |_| PACKET_TIME | PACKET_WHOLE_PICTURE),
            bytes: data.len() as c_ulong,
            data: data.as_ptr(),
            time: time.unwrap_or(0),
        };
        // SAFETY: the bytes live through the call, in which the callbacks run, with `state` theirs alone
        let r = unsafe { (api.parse)(parser, &mut packet) };
        // SAFETY: the library is not running
        if let Some(e) = unsafe { (*state).failed.take() } {
            return Err(e);
        }
        check(r, "reading the stream")
    };
    let r = (|| {
        while let Some((data, time)) = next()? {
            feed(&data, Some(time))?;
        }
        feed(&[], None)
    })();
    // SAFETY: made above, let go once; the decoder goes with `state`, after it
    unsafe { (api.destroy_parser)(parser) };
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_structures_are_the_headers() {
        assert_eq!(size_of::<Format>(), 64);
        assert_eq!(size_of::<Caps>(), 88);
        if !cfg!(windows) {
            assert_eq!(size_of::<Create>(), 176);
            assert_eq!(size_of::<Packet>(), 32);
        }
        assert_eq!(size_of::<Process>(), 264);
        assert_eq!(size_of::<Parser>(), 136);
        assert_eq!(size_of::<Look>(), 84);
    }
}
