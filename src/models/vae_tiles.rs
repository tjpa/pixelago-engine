//! Tiling a VAE (FLUX.1's, FLUX.2's and SeedVR2's; Wan 2.1's and Qwen-Image 2.1's) so that a tiled pass gives the
//! picture a whole pass would, in a tile's memory.
//!
//! Tiles differ from a whole pass in three ways, each handled on its own:
//! - Attention (the middle block's, at the latent's resolution) sees every pixel. Those layers run whole, where they
//!   are small; only the layers above the latent's resolution are tiled.
//! - A convolution near a tile's edge sees zeros where the whole pass sees neighbours. The tiled layers run a stage
//!   at a time (with GroupNorm, a resnet, or an up- or downsampler with the resnet after it; without, a resolution's
//!   layers), the activation between stages kept whole; each stage runs over tiles of it that carry a halo as wide
//!   as the stage reaches, and keeps only each tile's core. A stage's reach is a few cells, so the halo costs little
//!   and leaves no seam.
//! - GroupNorm (the FLUX and SeedVR2 VAEs') normalizes by its group's statistics over the whole picture (the Wan VAEs'
//!   RMS norms are each pixel's own, so their stages need nothing more). Within a stage, each norm's statistics
//!   are measured over the tiles' cores before they are used: a sweep over the tiles per norm, each running the
//!   stage only as far as that norm (the norms before it normalizing by the statistics already measured), then a
//!   last sweep running it all.
//!
//! So a tiled pass computes what the whole pass does, in another order: they agree to float rounding. With GroupNorm
//! it costs about one and a half times the whole pass's work (each resnet's first convolution runs twice, the tiles'
//! halos a little more), without about the whole pass's and the halos'; and it holds two of the stages' activations:
//! on the GPU when they fit there beside a tile's work, else in the host's memory.
//!
//! The host's memory is the limit: a stage's activations at full resolution are several GB for a large picture
//! (FLUX.1's first encoder stage at 4096 x 4096 pixels, 128 channels: 8.6 GB in F32, and a stage holds its input and
//! its output). So before a pass starts, `Shared::choose` weighs the most two stages' activations hold against the
//! host's available memory, and the pass is tiled one of three ways (`Tiling`): exact, with the activations kept in
//! F32; near-exact, with those kept in the host's memory rounded to BF16 (half the memory; the picture differs from
//! the whole pass's by that rounding only); or, when neither fits, blended (`tiles`), whose memory is a tile's
//! whatever the picture's size, and whose picture moves a little at the seams.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::Engine;
use crate::error::{Result, ensure};
use crate::models::tiles::Tile;
use crate::ops;
use crate::tensor::{DType, Pinned, Tensor};

/// How a tiled pass is tiled (`Shared::choose`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiling {
    /// in exact stages, the activations between them kept in F32: the whole pass's picture, to float rounding
    Exact,
    /// in exact stages, the activations between them kept in the host's memory in BF16: the whole pass's picture
    /// but for that rounding
    NearExact,
    /// in blended tiles (`tiles`): a tile's memory whatever the picture's size; the picture moves a little at the
    /// seams
    Blended,
}

impl Tiling {
    fn code(t: Option<Tiling>) -> u8 {
        match t {
            None => 0,
            Some(Tiling::Exact) => 1,
            Some(Tiling::NearExact) => 2,
            Some(Tiling::Blended) => 3,
        }
    }

    fn of(c: u8) -> Option<Tiling> {
        match c {
            1 => Some(Tiling::Exact),
            2 => Some(Tiling::NearExact),
            3 => Some(Tiling::Blended),
            _ => None,
        }
    }
}

/// What a tiled pass keeps aside in the host's memory beyond its activations: the engine's other needs while it
/// runs, a GB and a tenth of the machine's memory.
const HOST_MARGIN: f64 = 0.1;
const HOST_MARGIN_BYTES: u64 = 1 << 30;

/// The norms' statistics a stage's tiles share, by norm (in the order a tile's run calls them); and how the passes
/// are tiled.
pub(crate) struct Shared {
    state: Mutex<State>,
    /// the norms' groups
    groups: usize,
    /// the tiling the current (or last) tiled pass chose (`Tiling::code`)
    tiling: AtomicU8,
    /// a tiling every pass takes instead of choosing one (for tests)
    forced: AtomicU8,
    /// the plan every pass takes instead of choosing one (`choose_plan`; usize::MAX: none; for tests)
    forced_plan: AtomicUsize,
}

impl Shared {
    pub(crate) fn new(groups: usize) -> Shared {
        Shared {
            state: Mutex::default(),
            groups,
            tiling: AtomicU8::new(0),
            forced: AtomicU8::new(0),
            forced_plan: AtomicUsize::new(usize::MAX),
        }
    }

    /// The tiling the last tiled pass took.
    pub(crate) fn tiling(&self) -> Option<Tiling> {
        Tiling::of(self.tiling.load(Ordering::Relaxed))
    }

    /// Makes every tiled pass take `t` (None: choose as the host's memory allows), its stages' activations kept in the
    /// host's memory however much the GPU has: for testing each tiling.
    pub(crate) fn force(&self, t: Option<Tiling>) {
        self.forced.store(Tiling::code(t), Ordering::Relaxed);
    }

    /// A pass's tiling, recorded for `tiling` and for its stages: its input `in_c` channels, `h` x `w`, then
    /// `stages` in turn. The most two consecutive activations hold (a stage's input and output, the host's memory
    /// holding both at worst) against the host's available memory less a margin: exact when that fits in F32,
    /// near-exact when it fits in BF16, else blended.
    pub(crate) fn choose(&self, in_c: usize, h: usize, w: usize, stages: &[Cut]) -> Tiling {
        self.choose_plan(in_c, h, w, &[stages.to_vec()]).0
    }

    /// `choose` among plans of the same pass (`plans`, its stages cut differently), in the order they are preferred:
    /// the first plan that is not blended, and its tiling (exact, or near-exact); blended, with the first plan, when
    /// none fits. A later plan runs some stages as one, so it holds less at once (the activations between those
    /// stages are never whole, only a tile's) for more work (the fused stage's wider halo, and with GroupNorm a sweep
    /// over its tiles for each norm): worth it to avoid blended tiles' seams, but not to make a near-exact pass exact,
    /// as near-exact pictures are a step of 255 at most from exact ones (`examples/tiling_compare`), where fusing
    /// would cost up to 40 % of a decode's time.
    pub(crate) fn choose_plan(&self, in_c: usize, h: usize, w: usize, plans: &[Vec<Cut>]) -> (Tiling, usize) {
        let forced_plan = match self.forced_plan.load(Ordering::Relaxed) {
            usize::MAX => None,
            i => Some(i.min(plans.len() - 1)),
        };
        let room = crate::system::memory()
            .map(|(used, total)| (total - used).saturating_sub(HOST_MARGIN_BYTES + (total as f64 * HOST_MARGIN) as u64))
            .unwrap_or(u64::MAX);
        let fits = |stages: &[Cut]| {
            let peak = peak_elements(in_c, h, w, stages) as u64;
            if 4 * peak <= room {
                Tiling::Exact
            } else if 2 * peak <= room {
                Tiling::NearExact
            } else {
                Tiling::Blended
            }
        };
        let (t, i) = match (Tiling::of(self.forced.load(Ordering::Relaxed)), forced_plan) {
            (Some(t), i) => (t, i.unwrap_or(0)),
            (None, Some(i)) => (fits(&plans[i]), i),
            (None, None) => pick(plans.iter().map(|p| fits(p))),
        };
        self.tiling.store(Tiling::code(Some(t)), Ordering::Relaxed);
        (t, i)
    }

    /// Makes every pass that chooses among plans (`choose_plan`) take plan `i` (None: choose): for testing each.
    pub(crate) fn force_plan(&self, i: Option<usize>) {
        self.forced_plan.store(i.unwrap_or(usize::MAX), Ordering::Relaxed);
    }

    /// Whether activations kept in the host's memory are kept in BF16 (the pass chose `Tiling::NearExact`).
    fn bf16(&self) -> bool {
        self.tiling() == Some(Tiling::NearExact)
    }

    /// Whether a tiling is forced (`force`), its activations then kept in the host's memory.
    fn forced(&self) -> bool {
        self.forced.load(Ordering::Relaxed) != 0
    }
}

/// The plan `choose_plan` takes, given each plan's tiling in turn: the first not blended, else blended with the first.
fn pick(tilings: impl Iterator<Item = Tiling>) -> (Tiling, usize) {
    tilings
        .enumerate()
        .map(|(i, t)| (t, i))
        .find(|&(t, _)| t != Tiling::Blended)
        .unwrap_or((Tiling::Blended, 0))
}

/// The most elements two consecutive activations of a pass hold: its input `in_c` channels, `h` x `w`, then each of
/// `stages`' outputs.
pub(crate) fn peak_elements(in_c: usize, h: usize, w: usize, stages: &[Cut]) -> usize {
    let (mut sh, mut sw, mut prev, mut peak) = (h, w, in_c * h * w, 0);
    for c in stages {
        (sh, sw) = (sh * c.up / c.down, sw * c.up / c.down);
        let out = c.out_c * sh * sw;
        peak = peak.max(prev + out);
        prev = out;
    }
    peak
}

#[derive(Default)]
struct State {
    on: bool,
    /// the norm this sweep measures
    measure: Option<usize>,
    /// the tile's core, (y0, x0, y1, x1), and its size, (h, w), in the stage's input's units
    core: (usize, usize, usize, usize),
    size: (usize, usize),
    /// the tile's next norm
    next: usize,
    /// the measured norm's moments over the cores so far: per group, the sum and the sum of squares; and the count
    sums: Vec<(f64, f64)>,
    count: f64,
    /// each norm's statistics measured so far (per group: the mean, and 1 / sqrt(var + eps))
    given: Vec<(Vec<f32>, Vec<f32>)>,
}

/// How a norm normalizes a tile.
pub(crate) enum Norm {
    /// by the tile's own statistics (outside a tiled stage, or a norm not yet measured, whose result is not used)
    Own,
    /// by the given means and 1 / sqrt(var + eps), per group
    Given(Vec<f32>, Vec<f32>),
}

impl Shared {
    /// A norm over a tile's activation of `c` channels, `h` x `w`, in `groups` groups (`moments` of a window: y, x,
    /// height, width): its moments over the tile's core summed when this sweep measures it, and how it normalizes.
    pub(crate) fn norm(
        &self,
        (c, h, w): (usize, usize, usize),
        groups: usize,
        moments: impl FnOnce((usize, usize, usize, usize)) -> Result<Vec<(f64, f64)>>,
    ) -> Result<Norm> {
        let mut s = self.state.lock().unwrap();
        if !s.on {
            return Ok(Norm::Own);
        }
        let i = s.next;
        s.next += 1;
        if s.measure == Some(i) {
            let ((y0, x0, y1, x1), (th, tw)) = (s.core, s.size);
            ensure!(
                (y0 * h).is_multiple_of(th)
                    && (y1 * h).is_multiple_of(th)
                    && (x0 * w).is_multiple_of(tw)
                    && (x1 * w).is_multiple_of(tw),
                "tiled VAE: a tile's core {y0},{x0} to {y1},{x1} of {th}x{tw} does not fall on whole cells of {h}x{w}"
            );
            let win = (y0 * h / th, x0 * w / tw, (y1 - y0) * h / th, (x1 - x0) * w / tw);
            let m = moments(win)?;
            if s.sums.is_empty() {
                s.sums = vec![(0.0, 0.0); groups];
            }
            for (a, b) in s.sums.iter_mut().zip(&m) {
                a.0 += b.0;
                a.1 += b.1;
            }
            s.count += ((c / groups) * win.2 * win.3) as f64;
        }
        Ok(match s.given.get(i) {
            Some((m, r)) => Norm::Given(m.clone(), r.clone()),
            None => Norm::Own,
        })
    }
}

/// Leaves the norms to themselves when a stage ends, however it ends.
struct On<'a>(&'a Shared);

impl Drop for On<'_> {
    fn drop(&mut self) {
        *self.0.state.lock().unwrap() = State::default();
    }
}

/// An activation between stages, [c][h][w]: on the GPU (F32) when it fits there beside a stage's tiles, else in the
/// host's memory (F32, or BF16 in a near-exact pass).
pub(crate) enum Act {
    Gpu(Tensor),
    Host { c: usize, h: usize, w: usize, v: Host },
}

/// An activation's values in the host's memory.
pub(crate) enum Host {
    F32(Pinned<f32>),
    /// BF16, as its bits
    Bf16(Pinned<u16>),
}

/// BF16 bits as f32.
fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

impl Act {
    pub(crate) fn dims(&self) -> Result<(usize, usize, usize)> {
        match self {
            Act::Gpu(t) => {
                let [c, h, w] = t.shape.dims3("activation")?;
                Ok((c, h, w))
            }
            Act::Host { c, h, w, .. } => Ok((*c, *h, *w)),
        }
    }

    /// It on the GPU.
    pub(crate) fn tensor(self, e: &Engine) -> Result<Tensor> {
        match self {
            Act::Gpu(t) => Ok(t),
            Act::Host {
                c,
                h,
                w,
                v: Host::F32(v),
            } => Tensor::from_f32(&e.dev, [c, h, w], &v),
            Act::Host {
                c,
                h,
                w,
                v: Host::Bf16(v),
            } => {
                // (u16 has no padding, and its bytes are BF16's)
                let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
                ops::cast(
                    e,
                    &Tensor::from_bytes(&e.dev, DType::BF16, [c, h, w], bytes)?,
                    DType::F32,
                )
            }
        }
    }

    /// A tile of it, on the GPU.
    fn tile(&self, e: &Engine, t: Tile) -> Result<Tensor> {
        match self {
            Act::Gpu(x) => {
                let [c, _, _] = x.shape.dims3("activation")?;
                let o = Tensor::alloc(&e.dev, DType::F32, [c, t.h, t.w])?;
                ops::copy_window(e, x, (t.y, t.x), &o, (0, 0), (t.h, t.w))?;
                Ok(o)
            }
            Act::Host {
                c,
                h,
                w,
                v: Host::F32(v),
            } => {
                let o = Tensor::alloc(&e.dev, DType::F32, [*c, t.h, t.w])?;
                o.window_from_host((0, 0), v, (*h, *w), (t.y, t.x), (t.h, t.w))?;
                Ok(o)
            }
            Act::Host {
                c,
                h,
                w,
                v: Host::Bf16(v),
            } => {
                let o = Tensor::alloc(&e.dev, DType::BF16, [*c, t.h, t.w])?;
                o.window_from_host((0, 0), v, (*h, *w), (t.y, t.x), (t.h, t.w))?;
                ops::cast(e, &o, DType::F32)
            }
        }
    }

    /// Per group of `groups` channels, the sum and the sum of squares of all its values.
    fn moments(&self, e: &Engine, groups: usize) -> Result<Vec<(f64, f64)>> {
        match self {
            Act::Gpu(x) => {
                let [_, h, w] = x.shape.dims3("activation")?;
                ops::group_moments(e, x, groups, (0, 0, h, w))
            }
            Act::Host { c, h, w, v } => {
                let mut m = vec![(0f64, 0f64); groups];
                let n = c / groups * h * w;
                let add = |(a, b): (f64, f64), x: f32| (a + x as f64, b + x as f64 * x as f64);
                std::thread::scope(|sc| {
                    for (g, out) in m.iter_mut().enumerate() {
                        let r = g * n..(g + 1) * n;
                        match v {
                            Host::F32(v) => {
                                let vs = &v[r];
                                sc.spawn(move || *out = vs.iter().fold((0.0, 0.0), |s, &x| add(s, x)));
                            }
                            Host::Bf16(v) => {
                                let vs = &v[r];
                                sc.spawn(move || *out = vs.iter().fold((0.0, 0.0), |s, &x| add(s, bf16(x))));
                            }
                        }
                    }
                });
                Ok(m)
            }
        }
    }
}

/// A tiled pass's tiles hold about as much as a whole pass over a picture the size of the tile asked for: that holds
/// about six activations' elements a pixel for each of its widest layer's channels (`tiles::pass_bytes`' 24 bytes),
/// a stage's tile about three of its largest; so a stage's tile holds up to this many elements for each that one
/// layer of the whole pass over the tile would.
pub(crate) const TILE_WORK: usize = 2;

/// A side of `n` cut into cores of at most `core`, each a multiple of `align` long (the last ending at `n`), as
/// equal as that allows.
fn cores(n: usize, core: usize, align: usize) -> Vec<(usize, usize)> {
    let cells = n.div_ceil(align);
    let k = cells.div_ceil((core / align).max(1)).max(1);
    (0..k)
        .map(|j| ((cells * j / k * align).min(n), (cells * (j + 1) / k * align).min(n)))
        .collect()
}

/// A stage's tiles over an input `h` x `w`, each with its core (y0, x0, y1, x1): cores of at most `tile` less the
/// halo on both sides (multiples of `align`; but at least twice the halo, so a small tile does not become mostly
/// halo), each tile its core with the halo (`halo`, rounded up to `align`) around it within the input.
fn plan(h: usize, w: usize, tile: usize, halo: usize, align: usize) -> Vec<(Tile, (usize, usize, usize, usize))> {
    let halo = halo.div_ceil(align) * align;
    let core = tile.saturating_sub(2 * halo).max(2 * halo).max(align);
    let (ys, xs) = (cores(h, core, align), cores(w, core, align));
    let mut out = Vec::new();
    for &(cy0, cy1) in &ys {
        for &(cx0, cx1) in &xs {
            let (ry0, rx0) = (cy0.saturating_sub(halo), cx0.saturating_sub(halo));
            let (ry1, rx1) = ((cy1 + halo).min(h), (cx1 + halo).min(w));
            let t = Tile {
                y: ry0,
                x: rx0,
                h: ry1 - ry0,
                w: rx1 - rx0,
            };
            out.push((t, (cy0, cx0, cy1, cx1)));
        }
    }
    out
}

/// How a stage is cut: its tiles' side in its input's units, the halo (the stage's reach, in its input's units), the
/// cores' alignment, its norms, and its output's size against its input's (`up` times, then `1 / down`).
#[derive(Clone, Copy)]
pub(crate) struct Cut {
    pub tile: usize,
    pub halo: usize,
    pub align: usize,
    pub norms: usize,
    pub up: usize,
    pub down: usize,
    /// the output's channels
    pub out_c: usize,
    /// whether its first norm takes its input as it is (so that norm's statistics are the input's)
    pub input_norm: bool,
}

impl Cut {
    /// The runs this stage takes over an input `h` x `w`: a sweep for each norm and the last, over every tile (one
    /// run when the input is one tile).
    pub(crate) fn runs(&self, h: usize, w: usize) -> usize {
        match plan(h, w, self.tile, self.halo, self.align).len() {
            1 => 1,
            n => (self.norms + 1 - (self.input_norm && self.norms > 0) as usize) * n,
        }
    }
}

/// Consecutive stages run as one (`Shared::choose_plan`): the cut of `cuts` in turn, in the first's input's units.
/// Its tiles are as small as the smallest stage's, scaled to the first's input; its halo is the stages' reaches added
/// up, each scaled likewise; its cores fall on whole cells of every stage's input; its norms are theirs in turn.
pub(crate) fn fuse(cuts: &[Cut]) -> Cut {
    let (mut up, mut down, mut tile, mut halo, mut align) = (1usize, 1usize, usize::MAX, 0f64, 1usize);
    for c in cuts {
        // (this stage's input cells per first input cell)
        let r = up as f64 / down as f64;
        tile = tile.min((c.tile as f64 / r) as usize);
        halo += c.halo as f64 / r;
        align = align.max((c.align as f64 / r).ceil() as usize);
        (up, down) = (up * c.up, down * c.down);
    }
    Cut {
        tile: tile.max(1),
        halo: halo.ceil() as usize,
        align,
        norms: cuts.iter().map(|c| c.norms).sum(),
        up,
        down,
        out_c: cuts.last().expect("a stage").out_c,
        input_norm: cuts[0].input_norm,
    }
}

/// `stages` with the last `k` + 1 run as one (`fuse`): each its stages with their norms, and its cut.
#[allow(clippy::type_complexity)]
pub(crate) fn fuse_tail<S>(stages: Vec<(S, Cut)>, k: usize) -> Vec<(Vec<(S, usize)>, Cut)> {
    let at = stages.len() - (k + 1).min(stages.len());
    let mut out: Vec<(Vec<(S, usize)>, Cut)> = Vec::new();
    let mut tail = Vec::new();
    for (i, (s, c)) in stages.into_iter().enumerate() {
        if i < at {
            out.push((vec![(s, c.norms)], c));
        } else {
            tail.push((s, c));
        }
    }
    let cut = fuse(&tail.iter().map(|(_, c)| *c).collect::<Vec<_>>());
    out.push((tail.into_iter().map(|(s, c)| (s, c.norms)).collect(), cut));
    out
}

/// `stages` with the first `k` + 1 run as one (`fuse`), as `fuse_tail`.
#[allow(clippy::type_complexity)]
pub(crate) fn fuse_head<S>(stages: Vec<(S, Cut)>, k: usize) -> Vec<(Vec<(S, usize)>, Cut)> {
    let n = (k + 1).min(stages.len());
    let mut it = stages.into_iter();
    let head: Vec<(S, Cut)> = it.by_ref().take(n).collect();
    let cut = fuse(&head.iter().map(|(_, c)| *c).collect::<Vec<_>>());
    let mut out = vec![(head.into_iter().map(|(s, c)| (s, c.norms)).collect::<Vec<_>>(), cut)];
    out.extend(it.map(|(s, c)| (vec![(s, c.norms)], c)));
    out
}

/// A run of one of a fused stage's parts on a tile, as `TileRun`.
pub(crate) type PartRun<'a, S> = dyn FnMut(&S, &Tensor, Option<usize>) -> Result<Option<Tensor>> + 'a;

/// A fused stage's run on a tile (`TileRun`): its stages in turn (`f` running one, with its norms), as far as norm
/// `upto` of them all (giving None) or all of them.
pub(crate) fn run_fused<S>(
    subs: &[(S, usize)],
    t: &Tensor,
    upto: Option<usize>,
    f: &mut PartRun<'_, S>,
) -> Result<Option<Tensor>> {
    let mut x = t.clone();
    let mut first = 0;
    for (s, norms) in subs {
        if let Some(u) = upto
            && u < first + norms
        {
            return f(s, &x, Some(u - first));
        }
        x = f(s, &x, None)?
            .ok_or_else(|| crate::Error::Internal("tiled VAE: a fused stage's part gave no output".into()))?;
        first += norms;
    }
    ensure!(upto.is_none(), "tiled VAE: a fused stage has no norm {upto:?}");
    Ok(Some(x))
}

/// A stage's run on a tile: as far as a norm (giving None), or all of it (giving the tile's output).
pub(crate) type TileRun<'a> = dyn FnMut(&Tensor, Option<usize>) -> Result<Option<Tensor>> + 'a;

/// One stage over `x` in tiles (`cut`): for each norm a sweep measuring it (but a first norm of the input as it is,
/// measured on the input whole), then the last sweep, whose cores make the output. `run(tile, upto)` runs the stage
/// on a tile ([c][th][tw] on the GPU): with `Some(j)`, as far as norm `j` (giving None); with None, all of it, giving
/// the tile's output. `eps` is the norms'. `progress` is told each run. Input no larger than a tile runs whole, once,
/// its norms by their own statistics (the whole's).
pub(crate) fn stage(
    e: &Engine,
    shared: &Shared,
    x: &Act,
    cut: Cut,
    eps: f64,
    progress: &mut dyn FnMut(),
    run: &mut TileRun<'_>,
) -> Result<Act> {
    let (xc, h, w) = x.dims()?;
    let tiles = plan(h, w, cut.tile, cut.halo, cut.align);
    let scale = |n: usize| n * cut.up / cut.down;
    let last = |t: &Tensor, run: &mut TileRun<'_>| {
        run(t, None)?.ok_or_else(|| crate::Error::Internal("tiled VAE: a stage's last run gave no output".into()))
    };
    if tiles.len() == 1 {
        let out = last(&x.tile(e, tiles[0].0)?, run)?;
        progress();
        return Ok(Act::Gpu(out));
    }
    let stats = |m: &[(f64, f64)], n: f64| -> (Vec<f32>, Vec<f32>) {
        m.iter()
            .map(|&(sum, sq)| {
                let mean = sum / n;
                let var = (sq / n - mean * mean).max(0.0);
                (mean as f32, (1.0 / (var + eps).sqrt()) as f32)
            })
            .unzip()
    };
    let _on = On(shared);
    let first = if cut.input_norm && cut.norms > 0 {
        let groups = shared.groups;
        let n = (xc / groups * h * w) as f64;
        let given = stats(&x.moments(e, groups)?, n);
        shared.state.lock().unwrap().given.push(given);
        1
    } else {
        0
    };
    shared.state.lock().unwrap().on = true;
    let start = |t: Tile, (cy0, cx0, cy1, cx1): (usize, usize, usize, usize)| {
        let mut s = shared.state.lock().unwrap();
        s.core = (cy0 - t.y, cx0 - t.x, cy1 - t.y, cx1 - t.x);
        s.size = (t.h, t.w);
        s.next = 0;
    };
    for j in first..cut.norms {
        {
            let mut s = shared.state.lock().unwrap();
            s.measure = Some(j);
            s.sums.clear();
            s.count = 0.0;
        }
        for &(t, core) in &tiles {
            start(t, core);
            run(&x.tile(e, t)?, Some(j))?;
            progress();
        }
        let mut s = shared.state.lock().unwrap();
        ensure!(!s.sums.is_empty(), "tiled VAE: norm {j} of a stage was not reached");
        let n = s.count;
        let given = stats(&s.sums, n);
        s.given.push(given);
    }
    shared.state.lock().unwrap().measure = None;
    // the output on the GPU when it fits there with room for a tile's work (its input and output many times over)
    let (oh, ow, oc) = (scale(h), scale(w), cut.out_c);
    let biggest = tiles.iter().map(|(t, _)| scale(t.h) * scale(t.w)).max().unwrap_or(0);
    let tile_bytes = 4 * xc.max(oc) * biggest;
    let out_bytes = 4 * oc * oh * ow;
    // (the driver's free memory and what the engine's pool holds unused)
    let room = e.dev.available_memory()? as usize;
    let mut out = if !shared.forced() && out_bytes + 16 * tile_bytes + (512 << 20) <= room {
        Act::Gpu(Tensor::alloc(&e.dev, DType::F32, [oc, oh, ow])?)
    } else {
        let n = oc * oh * ow;
        Act::Host {
            c: oc,
            h: oh,
            w: ow,
            v: if shared.bf16() {
                Host::Bf16(Pinned::zeros(n))
            } else {
                Host::F32(Pinned::zeros(n))
            },
        }
    };
    for &(t, core) in &tiles {
        start(t, core);
        let v = last(&x.tile(e, t)?, run)?;
        progress();
        let [c, th, tw] = v.shape.dims3("a tile's output")?;
        ensure!(
            c == oc && th == scale(t.h) && tw == scale(t.w),
            "tiled VAE: a tile of {}x{} gave {c}x{th}x{tw}, expected {oc} channels",
            t.h,
            t.w
        );
        let (cy0, cx0, cy1, cx1) = core;
        let (sy, sx) = (scale(cy0 - t.y), scale(cx0 - t.x));
        let (dy, dx, ny, nx) = (scale(cy0), scale(cx0), scale(cy1 - cy0), scale(cx1 - cx0));
        match &mut out {
            Act::Gpu(o) => ops::copy_window(e, &v, (sy, sx), o, (dy, dx), (ny, nx))?,
            Act::Host { v: Host::F32(o), .. } => {
                v.window_to_host((sy, sx), &mut o[..], (oh, ow), (dy, dx), (ny, nx))?
            }
            Act::Host { v: Host::Bf16(o), .. } => {
                ops::cast(e, &v, DType::BF16)?.window_to_host((sy, sx), &mut o[..], (oh, ow), (dy, dx), (ny, nx))?
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass fuses stages only to avoid blended tiles: the first plan that is exact or near-exact, not a later exact
    /// one; blended with no stages fused when no plan avoids it.
    #[test]
    fn plans_fuse_only_to_avoid_blending() {
        use Tiling::*;
        assert_eq!(pick([NearExact, Exact, Exact].into_iter()), (NearExact, 0));
        assert_eq!(pick([Exact, Exact].into_iter()), (Exact, 0));
        assert_eq!(pick([Blended, NearExact, Exact].into_iter()), (NearExact, 1));
        assert_eq!(pick([Blended, Blended, Exact].into_iter()), (Exact, 2));
        assert_eq!(pick([Blended, Blended].into_iter()), (Blended, 0));
    }

    #[test]
    fn the_peak_is_the_largest_two_consecutive_activations() {
        let cut = |out_c, up, down| Cut {
            tile: 64,
            halo: 2,
            align: 1,
            norms: 2,
            up,
            down,
            out_c,
            input_norm: false,
        };
        // 3 x 8 x 8 in; 16 x 8 x 8; 16 x 8 x 8; 32 x 4 x 4
        let stages = [cut(16, 1, 1), cut(16, 1, 1), cut(32, 1, 2)];
        assert_eq!(peak_elements(3, 8, 8, &stages), 2 * 16 * 64);
        // a decoder's: 8 x 4 x 4 in, 4 x 8 x 8, 3 x 8 x 8
        assert_eq!(peak_elements(8, 4, 4, &[cut(4, 2, 1), cut(3, 1, 1)]), 4 * 64 + 3 * 64);
    }

    #[test]
    fn cores_cover_the_side_in_aligned_pieces() {
        for (n, core, align) in [
            (100, 30, 1),
            (512, 192, 8),
            (64, 64, 8),
            (8, 192, 8),
            (1000, 7, 1),
            (96, 20, 2),
        ] {
            let c = cores(n, core, align);
            assert_eq!(c[0].0, 0);
            assert_eq!(c.last().unwrap().1, n);
            for p in c.windows(2) {
                assert_eq!(p[0].1, p[1].0);
            }
            for &(a, b) in &c {
                assert!(b > a && b - a <= core.max(align), "{n} {core} {align}: {a}..{b}");
                assert!(a.is_multiple_of(align));
            }
        }
    }

    #[test]
    fn tiles_hold_their_cores_with_the_halo_within_the_side() {
        for (h, w, tile, halo, align) in [
            (56usize, 76, 20, 2usize, 1usize),
            (256, 384, 64, 3, 2),
            (10, 10, 64, 2, 1),
        ] {
            let halo = halo.div_ceil(align) * align;
            for (t, (cy0, cx0, cy1, cx1)) in plan(h, w, tile, halo, align) {
                assert!(t.y <= cy0 && t.x <= cx0 && cy1 <= t.y + t.h && cx1 <= t.x + t.w);
                assert!(t.y + t.h <= h && t.x + t.w <= w);
                assert_eq!(cy0 - t.y, halo.min(cy0));
                assert_eq!(cx0 - t.x, halo.min(cx0));
                assert!(t.y.is_multiple_of(align) && t.x.is_multiple_of(align));
                assert!(t.h <= tile.max(align + 4 * halo) && t.w <= tile.max(align + 4 * halo));
            }
        }
    }
}
