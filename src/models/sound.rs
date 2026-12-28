//! What the sound models share: a vocoder of BigVGAN's design, from a spectrogram or a latent to samples. Stages that each
//! lengthen the signal and halve its channels, a stage's three residual blocks (kernels of 3, 7 and 11) averaged; every
//! activation is x + sin^2(a x) / b, made at twice the rate and filtered back, so it adds nothing above what the rate
//! holds. In F32, its weights in host memory: they are small, and go to the GPU for a decode only.

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, launch};
use crate::ops::gemm_f32_strided;
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};

pub(crate) static SOUND: KernelSource = KernelSource {
    name: "sound",
    src: include_str!("../../kernels/sound.cu"),
    no_fma: false,
};

const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];

/// A 1D convolution as a product: a row of the weight an output channel, over the inputs' channels and taps.
pub struct Conv {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    i: usize,
    o: usize,
    taps: usize,
    /// the spacing of a convolution's taps, or a transposed one's stride (`up`)
    step: usize,
    up: bool,
    /// how many inputs apart the outputs are (1 but in an encoder), and the zeros before the first
    down: usize,
    pad: usize,
}

/// The most a convolution's inputs take on the GPU at once, laid out for its product: a longer signal goes in runs.
const UNFOLDED: usize = 512 << 20;

/// An activation: each channel's alpha and beta (their logarithms), and the filters up and down.
struct Snake {
    alpha: Vec<f32>,
    beta: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct Stage {
    up: Conv,
    /// [kernel][layer]: activation, dilated convolution, activation, convolution
    blocks: Vec<Vec<(Snake, Conv, Snake, Conv)>>,
}

/// How a file names a vocoder's parts: stage s's upsampling, a block's activation k of layer l, and the last one.
pub struct Names {
    pub up: fn(usize) -> String,
    pub snake: fn(usize, usize) -> String,
    pub last: &'static str,
}

/// The vocoder: [time, channels in] to [samples, channels out].
pub struct Vocoder {
    first: Conv,
    stages: Vec<Stage>,
    snake: Snake,
    last: Conv,
}

impl Vocoder {
    /// `pre` is what its tensors' names begin with; `rates` each stage's (rate, taps); `out` the channels it makes.
    pub fn load(ck: &Checkpoint, pre: &str, names: &Names, rates: &[(usize, usize)], out: usize) -> Result<Vocoder> {
        let shape = &ck.get(&format!("{pre}.conv_pre.weight"))?.shape;
        ensure!(shape.len() == 3, "{pre}.conv_pre.weight is {shape:?}");
        let (wide, mut ch) = (shape[1], shape[0]);
        let first = Conv::load(ck, &format!("{pre}.conv_pre"), [ch, wide, 7], 1, false, true)?;
        let mut stages = Vec::new();
        for (s, (rate, taps)) in rates.iter().copied().enumerate() {
            let name = format!("{pre}.ups.{}", (names.up)(s));
            let up = Conv::load(ck, &name, [ch / 2, ch, taps], rate, true, true)?;
            ch /= 2;
            let mut blocks = Vec::new();
            for (j, taps) in KERNELS.into_iter().enumerate() {
                let pre = format!("{pre}.resblocks.{}", s * KERNELS.len() + j);
                let mut layers = Vec::new();
                for (l, dil) in DILATIONS.into_iter().enumerate() {
                    let conv =
                        |n: &str, dil| Conv::load(ck, &format!("{pre}.{n}.{l}"), [ch, ch, taps], dil, false, true);
                    let snake = |k: usize| Snake::load(ck, &format!("{pre}.{}", (names.snake)(l, k)), ch);
                    layers.push((snake(0)?, conv("convs1", dil)?, snake(1)?, conv("convs2", 1)?));
                }
                blocks.push(layers);
            }
            stages.push(Stage { up, blocks });
        }
        Ok(Vocoder {
            first,
            stages,
            snake: Snake::load(ck, &format!("{pre}.{}", names.last), ch)?,
            last: Conv::load(ck, &format!("{pre}.conv_post"), [out, ch, 7], 1, false, false)?,
        })
    }

    pub fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let mut x = self.first.run(e, x)?;
        for s in &self.stages {
            x = s.up.run(e, &x)?;
            let sum = Tensor::alloc(&e.dev, DType::F32, x.shape.clone())?;
            for (j, layers) in s.blocks.iter().enumerate() {
                let mut y = x.clone();
                for (a1, c1, a2, c2) in layers {
                    let r = c2.run(e, &a2.run(e, &c1.run(e, &a1.run(e, &y)?)?)?)?;
                    add(e, &r, &y, 1.0, false)?;
                    y = r;
                }
                add(e, &sum, &y, 1.0 / s.blocks.len() as f32, j == 0)?;
            }
            x = sum;
        }
        self.last.run(e, &self.snake.run(e, &x)?)
    }
}

impl Conv {
    pub fn load(
        ck: &Checkpoint,
        name: &str,
        [o, i, taps]: [usize; 3],
        step: usize,
        up: bool,
        bias: bool,
    ) -> Result<Conv> {
        let weight = format!("{name}.weight");
        // (a transposed convolution's weight has its inputs first)
        let want = if up { [i, o, taps] } else { [o, i, taps] };
        let shape = &ck.get(&weight)?.shape;
        ensure!(shape == &want, "{weight} is {shape:?}, expected {want:?}");
        let mut w = ck.read_f32(&weight)?;
        if up {
            let v = w;
            w = Vec::with_capacity(v.len());
            for c in 0..o {
                for k in 0..i {
                    w.extend(&v[(k * o + c) * taps..][..taps]);
                }
            }
        }
        let b = if bias {
            Some(channels(ck, &format!("{name}.bias"), o)?)
        } else {
            None
        };
        Ok(Conv {
            w,
            b,
            i,
            o,
            taps,
            step,
            up,
            down: 1,
            // (an output as long as the input, or `step` times it)
            pad: if up { (taps - step) / 2 } else { (taps - 1) / 2 * step },
        })
    }

    /// A convolution of 2 x `stride` taps giving one output for `stride` inputs.
    pub fn load_down(ck: &Checkpoint, name: &str, [o, i]: [usize; 2], stride: usize) -> Result<Conv> {
        let c = Conv::load(ck, name, [o, i, 2 * stride], 1, false, true)?;
        Ok(Conv {
            down: stride,
            pad: stride.div_ceil(2),
            ..c
        })
    }

    /// A layer of `o` outputs over each row's `i` values, its weight [o, i].
    pub fn linear(w: Vec<f32>, b: Option<Vec<f32>>, [o, i]: [usize; 2]) -> Result<Conv> {
        ensure!(
            w.len() == o * i && b.as_ref().is_none_or(|b| b.len() == o),
            "a layer of {o} x {i}: {} values",
            w.len()
        );
        Ok(Conv {
            w,
            b,
            i,
            o,
            taps: 1,
            step: 1,
            up: false,
            down: 1,
            pad: 0,
        })
    }

    /// The convolution of x ([time, i]): [time, o], a transposed one's [step x time, o], or [time / stride, o].
    pub fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let (len, k) = (x.shape.0[0], self.i * self.taps);
        ensure!(
            len >= self.down && x.shape.0[1] == self.i,
            "a signal of {:?} for {} channels",
            x.shape,
            self.i
        );
        let (n, dil, stride) = if self.up {
            (len * self.step, 1, self.step)
        } else {
            (len / self.down, self.step, 1)
        };
        let w = Tensor::from_f32(&e.dev, [self.o, k], &self.w)?;
        let y = Tensor::alloc(&e.dev, DType::F32, [n, self.o])?;
        let run = (UNFOLDED / (4 * k)).clamp(1, n);
        let u = Tensor::alloc(&e.dev, DType::F32, [run, k])?;
        let (xp, up) = (x.ptr(), u.ptr());
        let (lu, iu, tu) = (len as u32, self.i as u32, self.taps as u32);
        let (pad, dil, stride, down) = (self.pad as i32, dil as i32, stride as i32, self.down as i32);
        for at in (0..n).step_by(run) {
            let rows = run.min(n - at);
            let (first, vals) = (at as u64, (rows * k) as u64);
            go(
                e,
                "a_unfold",
                rows * k,
                &mut [
                    arg(&xp),
                    arg(&up),
                    arg(&lu),
                    arg(&iu),
                    arg(&tu),
                    arg(&pad),
                    arg(&dil),
                    arg(&stride),
                    arg(&down),
                    arg(&first),
                    arg(&vals),
                ],
            )?;
            gemm_f32_strided(
                e,
                true,
                false,
                self.o,
                rows,
                k,
                (&w, k, 0, 0),
                (&u, k, 0, 0),
                (&y, self.o, 0, at * self.o),
                1,
                false,
            )?;
        }
        if let Some(b) = &self.b {
            let b = Tensor::from_f32(&e.dev, [self.o], b)?;
            let (yp, bp, ch, vals) = (y.ptr(), b.ptr(), self.o as u32, (n * self.o) as u64);
            go(e, "a_bias", n * self.o, &mut [arg(&yp), arg(&bp), arg(&ch), arg(&vals)])?;
        }
        Ok(y)
    }
}

pub fn channels(ck: &Checkpoint, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = ck.read_f32(name)?;
    ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
    Ok(v)
}

impl Snake {
    fn load(ck: &Checkpoint, name: &str, ch: usize) -> Result<Snake> {
        Ok(Snake {
            alpha: channels(ck, &format!("{name}.act.alpha"), ch)?,
            beta: channels(ck, &format!("{name}.act.beta"), ch)?,
            up: channels(ck, &format!("{name}.upsample.filter"), 12)?,
            down: channels(ck, &format!("{name}.downsample.lowpass.filter"), 12)?,
        })
    }

    fn run(&self, e: &Engine, x: &Tensor) -> Result<Tensor> {
        let [len, ch] = x.shape.dims2("a signal")?;
        let o = Tensor::alloc(&e.dev, DType::F32, [len, ch])?;
        let up = |v: &[f32]| Tensor::from_f32(&e.dev, [v.len()], v);
        let ts = [up(&self.alpha)?, up(&self.beta)?, up(&self.up)?, up(&self.down)?];
        let ptrs = [x, &ts[0], &ts[1], &ts[2], &ts[3], &o].map(Tensor::ptr);
        let (lu, cu, n) = (len as u32, ch as u32, (len * ch) as u64);
        let mut args: Vec<_> = ptrs.iter().map(arg).collect();
        args.extend([arg(&lu), arg(&cu), arg(&n)]);
        go(e, "a_snake", len * ch, &mut args)?;
        Ok(o)
    }
}

pub(crate) fn go(e: &Engine, name: &str, n: usize, args: &mut [*mut std::ffi::c_void]) -> Result<()> {
    launch(
        &e.dev,
        &e.dev.function(&SOUND, name)?,
        (n.div_ceil(256) as u32, 1, 1),
        256,
        0,
        args,
    )
}

/// o = (o, or 0) + x f
pub(crate) fn add(e: &Engine, o: &Tensor, x: &Tensor, f: f32, fresh: bool) -> Result<()> {
    let (op, xp, fr, n) = (o.ptr(), x.ptr(), fresh as u32, o.numel() as u64);
    go(
        e,
        "a_add",
        o.numel(),
        &mut [arg(&op), arg(&xp), arg(&f), arg(&fr), arg(&n)],
    )
}
