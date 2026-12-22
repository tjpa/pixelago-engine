//! Qwen-Image 2.1's diffusion model: the latent ([64, h, w], a token a latent cell) embedded by `img_in`; the text
//! encoder's output (Qwen3-VL 8B's last hidden state, [tokens, 4096]) through `txt_in` (a zero-centred RMSNorm, a
//! linear, tanh GELU, a linear); then the blocks on [text, image].
//!
//! A block: `x += tanh(gate1) * attn((1 + scale1) * LayerNorm(x))`, the same for the SwiGLU MLP (`out(silu(gate) * up)`,
//! gate and up one fused product) with scale2 and gate2. One modulation for the whole model (`modulation` of
//! silu(the timestep's embedding)): the image's rows take the step's timestep, the text's timestep 0. Attention: q, k,
//! v and the output linear, q/k RMSNorm per head (eps 1e-6), RoPE on adjacent pairs over three axes (16, 56, 56; theta
//! 10000): text token i at (i, i, i), image cell (r, c) at (text length, r - ceil(h / 2), c - ceil(w / 2)). The text
//! attends causally to itself; the image to the text and to itself. So the text's rows never depend on the image or
//! the step: they run once per sampling run (`Prefix`), and each step runs the image's rows against the text's cached
//! keys and values (lossless).
//!
//! The last layer: `(1 + scale) * LayerNorm(x)`, scale `norm_out.linear` of silu(the timestep's embedding), then
//! `proj_out` to the latent's channels. The timestep is sigma rounded in bf16 (sigma * 1000 and its thousandth),
//! embedded at * 1000 (FLUX's convention); the output is the velocity, so the denoised latent is x - sigma * out.
//!
//! Every linear goes through the shared linear (models::linear): the blocks' in any format it reads, the small ones as
//! the file stores them. The blocks' weights may be parked and streamed a block at a time, as the other models' are.

use std::path::Path;

use crate::Engine;
use crate::device::KernelSource;
use crate::error::{Result, ensure};
use crate::launch::{arg, blocks_for, launch};
use crate::models::linear::{ALL, Linear, Product, bf16_round};
use crate::ops::{self, AttnMode, AttnOpts, OutLayout};
use crate::safetensors::Checkpoint;
use crate::tensor::{DType, Tensor};
use crate::weights::{Residence, Residency, Weight};

pub(crate) static QI21: KernelSource = KernelSource {
    name: "qi21",
    src: include_str!("../../../kernels/qi21.cu"),
    no_fma: false,
};

/// The int8 convrot blocks' fused kernels, after the int8 helpers and Z-Image's kernels they use (kernels/fx_kernels.cu,
/// kernels/zimage_i8.cu).
pub(crate) static QI21_I8: KernelSource = KernelSource {
    name: "qi21_i8",
    src: concat!(
        include_str!("../../../kernels/fx_kernels.cu"),
        "\n",
        include_str!("../../../kernels/zimage_i8.cu"),
        "\n",
        include_str!("../../../kernels/qi21_i8.cu")
    ),
    no_fma: false,
};

const HD: usize = 128;
/// latent channels
pub const CH: usize = 64;
const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;
const AXES: [usize; 3] = [16, 56, 56];
const T_DIM: usize = 256;
/// The text encoder's width.
pub const TXT_DIM: usize = 4096;
const WHO: &str = "Qwen-Image 2.1";

fn load_lin(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency) -> Result<Linear> {
    Linear::load(e, ck, pre, res, &ALL, Product::Native, WHO)
}

/// A file's small tensor of `len` values, F32 on the GPU (`plus` added to each: a zero-centred norm's 1).
fn values(e: &Engine, ck: &Checkpoint, name: &str, len: usize, plus: f32) -> Result<Tensor> {
    let v: Vec<f32> = ck.read_f32(name)?.into_iter().map(|w| w + plus).collect();
    ensure!(v.len() == len, "{WHO}: {name} has {} values, expected {len}", v.len());
    Tensor::from_f32(&e.dev, [len], &v)
}

fn kfn(e: &Engine, name: &str) -> Result<cudarc::driver::CudaFunction> {
    e.dev.function(&QI21, name)
}

/// An elementwise kernel on `x` in place (qi_gelu_tanh, qi_tanh).
fn in_place(e: &Engine, name: &str, x: &Tensor) -> Result<()> {
    let (xp, n) = (x.ptr(), x.numel() as u64);
    launch(
        &e.dev,
        &kfn(e, name)?,
        (blocks_for(x.numel()), 1, 1),
        256,
        0,
        &mut [arg(&xp), arg(&n)],
    )
}

/// The MLP's gate and up: one fused product (`gate_up`, the gate first) or two (`gate_layer`, `proj`).
#[derive(Clone)]
enum GateUp {
    Fused(Linear),
    Split { gate: Linear, up: Linear },
}

#[derive(Clone)]
struct Block {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qn: Tensor,
    kn: Tensor,
    gate_up: GateUp,
    out: Linear,
    /// the file asks for int8 attention in this block (its `attn.comfy_attention.config`, as Turbo's files have it
    /// from the second block on)
    int8_attn: bool,
}

impl Block {
    fn load(e: &Engine, ck: &Checkpoint, pre: &str, res: Residency, d: usize) -> Result<Block> {
        let lin = |n: &str| load_lin(e, ck, &format!("{pre}.{n}"), res);
        let gate_up = if ck.tensors.contains_key(&format!("{pre}.img_mlp.gate_up.weight")) {
            GateUp::Fused(lin("img_mlp.gate_up")?)
        } else {
            GateUp::Split {
                gate: lin("img_mlp.gate_layer")?,
                up: lin("img_mlp.proj")?,
            }
        };
        let b = Block {
            q: lin("attn.to_q")?,
            k: lin("attn.to_k")?,
            v: lin("attn.to_v")?,
            o: lin("attn.to_out.0")?,
            qn: values(e, ck, &format!("{pre}.attn.norm_q.weight"), HD, 0.0)?,
            kn: values(e, ck, &format!("{pre}.attn.norm_k.weight"), HD, 0.0)?,
            gate_up,
            out: lin("img_mlp.out")?,
            int8_attn: {
                let name = format!("{pre}.attn.comfy_attention.config");
                ck.tensors.contains_key(&name)
                    && String::from_utf8_lossy(&ck.read_bytes(&name)?).contains("comfy_kitchen_int8")
            },
        };
        let what = |n: &str| format!("{WHO}: {pre}.{n}");
        let f = b.out.dims()[1];
        for (l, n) in [
            (&b.q, "attn.to_q"),
            (&b.k, "attn.to_k"),
            (&b.v, "attn.to_v"),
            (&b.o, "attn.to_out.0"),
        ] {
            l.expect(d, d, &what(n))?;
        }
        match &b.gate_up {
            GateUp::Fused(l) => l.expect(2 * f, d, &what("img_mlp.gate_up"))?,
            GateUp::Split { gate, up } => {
                gate.expect(f, d, &what("img_mlp.gate_layer"))?;
                up.expect(f, d, &what("img_mlp.proj"))?;
            }
        }
        b.out.expect(d, f, &what("img_mlp.out"))?;
        Ok(b)
    }

    /// Its linears' int8 convrot weights and row scales, when all are int8 convrot and gate and up one product (the
    /// fused path): q, k, v, the output, gate_up, out.
    fn int8(&self) -> Option<[(&Weight, &Tensor); 6]> {
        let GateUp::Fused(gu) = &self.gate_up else { return None };
        let v: Vec<(&Weight, &Tensor)> = [&self.q, &self.k, &self.v, &self.o, gu, &self.out]
            .iter()
            .filter_map(|l| l.int8())
            .collect();
        v.try_into().ok()
    }

    fn lins(&self) -> Vec<&Linear> {
        let mut v = vec![&self.q, &self.k, &self.v, &self.o];
        match &self.gate_up {
            GateUp::Fused(l) => v.push(l),
            GateUp::Split { gate, up } => v.extend([gate, up]),
        }
        v.push(&self.out);
        v
    }
}

#[derive(Clone)]
pub struct Dit {
    d: usize,
    heads: usize,
    blocks: Vec<Block>,
    img_in: Linear,
    t1: Linear,
    t2: Linear,
    txt_norm: Tensor,
    txt_in: Linear,
    txt_out: Linear,
    modulation: Linear,
    last: Linear,
    proj_out: Linear,
    res: Residence,
    attn: Option<AttnMode>,
    /// the weights a LoRA merge made (none for a file's model)
    owned: crate::models::lora::Owned,
}

/// Where a block's image pass writes: its queries (`q`, [heads, q_rows, 128], the image's from row `off`), the keys and
/// values ([heads, text + image rows, 128]) and the attention's output (`a`, [q_rows, d], the image's from row `off`).
struct Rows<'a> {
    q: &'a Tensor,
    q_rows: usize,
    off: usize,
    k: &'a Tensor,
    v: &'a Tensor,
    a: &'a Tensor,
}

/// The text's keys and values at every block, for one conditioning: what each step's image rows attend to.
pub struct Prefix {
    /// [heads, tokens, 128] each, a block at a time
    kv: Vec<(Tensor, Tensor)>,
    tokens: usize,
    /// the target's position on the first RoPE axis (the text's tokens and each reference's longer side before it)
    pos: usize,
    /// the target latent's size the references' positions were centred on (none without references)
    target: Option<(usize, usize)>,
}

/// The timestep as the model takes it: sigma * 1000 and its thousandth each rounded to bf16 (the model's compute
/// dtype); then * 1000 for the embedding.
fn timestep(sigma: f32) -> f32 {
    bf16_round(bf16_round(sigma * 1000.0) / 1000.0) * 1000.0
}

/// RoPE angles for positions `pos` (each three axes): a row of 64 (cos, sin) pairs, axis by axis (8, 28, 28
/// frequencies: theta^(-2k / axis)), in f64 rounded to f32 (FLUX's EmbedND).
fn rope_rows(pos: impl Iterator<Item = [f64; 3]>) -> Vec<f32> {
    let mut t = vec![];
    for p in pos {
        for (x, &dim) in p.iter().zip(&AXES) {
            for k in 0..dim / 2 {
                let a = x / THETA.powf((2 * k) as f64 / dim as f64);
                t.push(a.cos() as f32);
                t.push(a.sin() as f32);
            }
        }
    }
    t
}

/// The text's RoPE table: token i at (i, i, i).
pub fn text_rope(nt: usize) -> Vec<f32> {
    rope_rows((0..nt).map(|i| [i as f64; 3]))
}

/// The image's RoPE table after `nt` text tokens: cell (r, c) at (nt, r - ceil(h / 2), c - ceil(w / 2)).
pub fn image_rope(nt: usize, h: usize, w: usize) -> Vec<f32> {
    let (h0, w0) = (h.div_ceil(2) as f64, w.div_ceil(2) as f64);
    rope_rows((0..h * w).map(|i| [nt as f64, (i / w) as f64 - h0, (i % w) as f64 - w0]))
}

/// A reference latent's positions (`h` x `w`, a target of `th` x `tw`) at `pos` on the first axis: centred as the
/// target's are, with half a cell where its side and the target's differ in parity, so that it centres on the target.
fn reference_positions(pos: usize, h: usize, w: usize, th: usize, tw: usize) -> impl Iterator<Item = [f64; 3]> {
    let half = |a: usize, b: usize| 0.5 * ((a % 2) as f64 - (b % 2) as f64);
    let (h0, w0) = (h.div_ceil(2) as f64 - half(h, th), w.div_ceil(2) as f64 - half(w, tw));
    (0..h * w).map(move |i| [pos as f64, (i / w) as f64 - h0, (i % w) as f64 - w0])
}

impl Dit {
    /// Opens the checkpoint: the blocks' weights with residency `res` (`Park`: streamed a block at a time unless made
    /// resident), the rest loaded.
    pub fn load_as(e: &Engine, path: impl AsRef<Path>, res: Residency) -> Result<Dit> {
        let ck = Checkpoint::open(path)?;
        let iw = ck.get("img_in.weight")?.shape.clone();
        ensure!(
            iw.len() == 2 && iw[1] == CH,
            "{WHO}: img_in takes {iw:?}, expected {CH} latent channels"
        );
        let d = iw[0];
        ensure!(d > 0 && d % HD == 0, "{WHO}: width {d} is not whole heads of {HD}");
        let n = (0..)
            .take_while(|i| {
                ck.tensors
                    .contains_key(&format!("transformer_blocks.{i}.attn.norm_q.weight"))
            })
            .count();
        ensure!(n > 0, "{WHO}: no blocks");
        let blocks = (0..n)
            .map(|i| Block::load(e, &ck, &format!("transformer_blocks.{i}"), res, d))
            .collect::<Result<Vec<_>>>()?;
        let small = |pre: &str, rows: usize, cols: usize| -> Result<Linear> {
            let l = load_lin(e, &ck, pre, Residency::Load)?;
            l.expect(rows, cols, &format!("{WHO}: {pre}"))?;
            Ok(l)
        };
        Ok(Dit {
            d,
            heads: d / HD,
            blocks,
            img_in: small("img_in", d, CH)?,
            t1: small("time_text_embed.timestep_embedder.linear_1", d, T_DIM)?,
            t2: small("time_text_embed.timestep_embedder.linear_2", d, d)?,
            txt_norm: values(e, &ck, "txt_in.text_norm.weight", TXT_DIM, 1.0)?,
            txt_in: small("txt_in.in_layer", d, TXT_DIM)?,
            txt_out: small("txt_in.out_layer", d, d)?,
            modulation: small("modulation.1", 4 * d, d)?,
            last: small("norm_out.linear", d, d)?,
            proj_out: small("proj_out", CH, d)?,
            res: Residence::new(res),
            attn: None,
            owned: vec![],
        })
    }

    /// The modules a LoRA may name, by the file's names (every linear of the model's state dict): each block's
    /// attn.to_q, to_k, to_v, to_out.0, img_mlp.gate_up (or its halves, img_mlp.gate_layer and img_mlp.proj, mapped
    /// onto a fused file's gate_up) and img_mlp.out, and the small layers.
    fn lora_modules(&self) -> Vec<crate::models::lora::Module> {
        let mut v = vec![];
        let mut plain = |name: String, l: &Linear| {
            let [rows, k] = l.dims();
            v.push((name.clone(), name, 0, rows, rows, k));
        };
        for (i, b) in self.blocks.iter().enumerate() {
            let p = format!("transformer_blocks.{i}");
            for (n, l) in [
                ("attn.to_q", &b.q),
                ("attn.to_k", &b.k),
                ("attn.to_v", &b.v),
                ("attn.to_out.0", &b.o),
                ("img_mlp.out", &b.out),
            ] {
                plain(format!("{p}.{n}"), l);
            }
            match &b.gate_up {
                GateUp::Fused(l) => plain(format!("{p}.img_mlp.gate_up"), l),
                GateUp::Split { gate, up } => {
                    plain(format!("{p}.img_mlp.gate_layer"), gate);
                    plain(format!("{p}.img_mlp.proj"), up);
                }
            }
        }
        for (n, l) in self.small() {
            plain(n.to_string(), l);
        }
        for (i, b) in self.blocks.iter().enumerate() {
            if let GateUp::Fused(l) = &b.gate_up {
                let [rows, k] = l.dims();
                let target = format!("transformer_blocks.{i}.img_mlp.gate_up");
                for (j, n) in ["gate_layer", "proj"].iter().enumerate() {
                    v.push((
                        format!("transformer_blocks.{i}.img_mlp.{n}"),
                        target.clone(),
                        j * rows / 2,
                        rows / 2,
                        rows,
                        k,
                    ));
                }
            }
        }
        v
    }

    /// The small layers by the file's names.
    fn small(&self) -> [(&'static str, &Linear); 8] {
        [
            ("img_in", &self.img_in),
            ("time_text_embed.timestep_embedder.linear_1", &self.t1),
            ("time_text_embed.timestep_embedder.linear_2", &self.t2),
            ("txt_in.in_layer", &self.txt_in),
            ("txt_in.out_layer", &self.txt_out),
            ("modulation.1", &self.modulation),
            ("norm_out.linear", &self.last),
            ("proj_out", &self.proj_out),
        ]
    }

    /// This model with a LoRA file merged at `strength` (a new model; this one is unchanged and shares its unpatched
    /// weights): a patched linear as models::linear merges it (bf16 and int8 become bf16, NVFP4 is requantized; with
    /// `keep`, an int8 one stays int8, and a block whose linears all stay int8 keeps the fused path). The model must
    /// have been loaded parked (`Residency::Park`), as the engine loads it: the merged weights are parked too.
    pub fn with_lora(&self, e: &Engine, path: impl AsRef<Path>, strength: f32, keep: bool) -> Result<Dit> {
        ensure!(self.res.parked(), "{WHO}: a LoRA merges into a parked model");
        let f = crate::models::lora::read_modules(path.as_ref(), strength, &self.lora_modules(), &[], "the layers")?;
        let mut d = Dit {
            res: Residence::new(Residency::Park),
            ..self.clone()
        };
        let not = |what: &str, t: &str| crate::Error::Checkpoint(format!("LoRA target {t}: {what}"));
        for (target, p) in &f.patches {
            let lin = match target.strip_prefix("transformer_blocks.") {
                Some(rest) => {
                    let (i, n) = rest.split_once('.').ok_or_else(|| not("not a layer", target))?;
                    let b = i
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| d.blocks.get_mut(i))
                        .ok_or_else(|| not("no such block", target))?;
                    match (n, &mut b.gate_up) {
                        ("attn.to_q", _) => &mut b.q,
                        ("attn.to_k", _) => &mut b.k,
                        ("attn.to_v", _) => &mut b.v,
                        ("attn.to_out.0", _) => &mut b.o,
                        ("img_mlp.out", _) => &mut b.out,
                        ("img_mlp.gate_up", GateUp::Fused(l)) => l,
                        ("img_mlp.gate_layer", GateUp::Split { gate, .. }) => gate,
                        ("img_mlp.proj", GateUp::Split { up, .. }) => up,
                        _ => return Err(not("not a linear", target)),
                    }
                }
                None => match target.as_str() {
                    "img_in" => &mut d.img_in,
                    "time_text_embed.timestep_embedder.linear_1" => &mut d.t1,
                    "time_text_embed.timestep_embedder.linear_2" => &mut d.t2,
                    "txt_in.in_layer" => &mut d.txt_in,
                    "txt_in.out_layer" => &mut d.txt_out,
                    "modulation.1" => &mut d.modulation,
                    "norm_out.linear" => &mut d.last,
                    "proj_out" => &mut d.proj_out,
                    _ => return Err(not("not a layer", target)),
                },
            };
            *lin = lin.merge(e, p, keep, &mut d.owned)?;
        }
        Ok(d)
    }

    /// This model running the attention `mode` (the Attention node's choice).
    pub fn with_attention(&self, mode: AttnMode) -> Dit {
        Dit {
            attn: Some(mode),
            ..self.clone()
        }
    }

    fn block_weights(&self) -> Vec<Weight> {
        self.blocks
            .iter()
            .flat_map(|b| b.lins().into_iter().flat_map(|l| l.weights()))
            .collect()
    }

    /// Whether the blocks pass through the GPU a forward at a time (parked and not resident).
    pub fn streams(&self) -> bool {
        self.res.streams()
    }

    pub fn make_resident(&self, e: &Engine) -> Result<()> {
        self.res.make_resident(&e.weights, self.block_weights()).map(|_| ())
    }

    pub fn evict(&self, e: &Engine) -> Result<()> {
        self.res.evict(&e.weights).map(|_| ())
    }

    fn opts(&self, causal: bool) -> AttnOpts {
        AttnOpts {
            scale: 1.0 / (HD as f32).sqrt(),
            kv_group: 1,
            causal,
            int8: false,
            int8_pv: false,
            keys: None,
        }
    }

    /// A block's attention for the image's rows: the Attention node's choice, or the file's (int8 where it asks for
    /// int8 attention, as Turbo's files do from the second block on; the standard one elsewhere). The text's causal
    /// pass keeps the standard one.
    fn image_opts(&self, b: &Block) -> AttnOpts {
        let o = self.opts(false);
        match (self.attn, b.int8_attn) {
            (Some(m), _) => m.apply(o),
            (None, true) => AttnMode::Int8.apply(o),
            (None, false) => o,
        }
    }

    /// The timestep's embedding ([1, d]) for `t` (already * 1000).
    fn temb(&self, e: &Engine, t: f32) -> Result<Tensor> {
        let h = self.t1.mm(e, &ops::timestep_embedding(e, t, T_DIM)?)?;
        let h = ops::silu(e, &h)?;
        self.t2.mm(e, &h)
    }

    /// The shared modulation for a timestep embedding: scale1, tanh(gate1), scale2, tanh(gate2) ([4 d]).
    fn modulation(&self, e: &Engine, temb: &Tensor) -> Result<Tensor> {
        let m = self.modulation.mm(e, &ops::silu(e, temb)?)?;
        let d = self.d;
        for g in [1, 3] {
            in_place(e, "qi_tanh", &m.reshape([4 * d])?.slice0(g * d, d)?)?;
        }
        m.reshape([4 * d])
    }

    /// LayerNorm(x) * (1 + scale) into a new tensor.
    fn ln_mod(&self, e: &Engine, x: &Tensor, scale: Option<&Tensor>) -> Result<Tensor> {
        let [rows, d] = x.shape.dims2("Qwen-Image 2.1 norm")?;
        let o = Tensor::alloc(&e.dev, DType::F32, [rows, d])?;
        let (xp, sp, op, di, eps) = (x.ptr(), scale.map_or(0u64, |s| s.ptr()), o.ptr(), d as i32, EPS);
        launch(
            &e.dev,
            &kfn(e, "qi_ln_mod")?,
            (rows as u32, 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&sp), arg(&op), arg(&di), arg(&eps)],
        )?;
        Ok(o)
    }

    /// A projection's rows ([t, heads * 128]) as heads into `o` ([heads, to, 128]) from row `off`, normed and rotated.
    #[allow(clippy::too_many_arguments)]
    fn heads_into(
        &self,
        e: &Engine,
        src: &Tensor,
        w: Option<&Tensor>,
        pe: Option<&Tensor>,
        o: &Tensor,
        to: usize,
        off: usize,
    ) -> Result<()> {
        let [t, _] = src.shape.dims2("heads")?;
        let (sp, wp, pp, op) = (
            src.ptr(),
            w.map_or(0u64, |w| w.ptr()),
            pe.map_or(0u64, |p| p.ptr()),
            o.ptr(),
        );
        let (hi, ti, toi, offi, eps) = (self.heads as i32, t as i32, to as i32, off as i32, EPS);
        launch(
            &e.dev,
            &kfn(e, "qi_heads")?,
            (t as u32, self.heads as u32, 1),
            HD as u32,
            0,
            &mut [
                arg(&sp),
                arg(&wp),
                arg(&pp),
                arg(&op),
                arg(&hi),
                arg(&ti),
                arg(&toi),
                arg(&offi),
                arg(&eps),
            ],
        )
    }

    /// x[r][c] += gate[c] * y[r][c]
    fn gated_add(&self, e: &Engine, x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<()> {
        let (xp, yp, gp, di, n) = (x.ptr(), y.ptr(), gate.ptr(), self.d as i32, x.numel() as u64);
        launch(
            &e.dev,
            &kfn(e, "qi_gated_add")?,
            (blocks_for(x.numel()), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&yp), arg(&gp), arg(&di), arg(&n)],
        )
    }

    /// The MLP's input `hn` through gate and up, SwiGLU and `out`.
    fn mlp(&self, e: &Engine, b: &Block, hn: &Tensor) -> Result<Tensor> {
        let mid = match &b.gate_up {
            GateUp::Fused(l) => {
                let gu = l.mm(e, hn)?;
                let [rows, f2] = gu.shape.dims2("gate_up")?;
                let f = f2 / 2;
                let o = Tensor::alloc(&e.dev, DType::F32, [rows, f])?;
                let (gp, op, fi, n) = (gu.ptr(), o.ptr(), f as i32, (rows * f) as u64);
                launch(
                    &e.dev,
                    &kfn(e, "qi_swiglu")?,
                    (blocks_for(rows * f), 1, 1),
                    256,
                    0,
                    &mut [arg(&gp), arg(&op), arg(&fi), arg(&n)],
                )?;
                o
            }
            GateUp::Split { gate, up } => ops::mul(e, &ops::silu(e, &gate.mm(e, hn)?)?, &up.mm(e, hn)?)?,
        };
        b.out.mm(e, &mid)
    }

    /// The text's keys and values at every block for the conditioning `ctx` ([tokens, 4096] F32): its rows through the
    /// blocks at timestep 0, attending causally to themselves.
    pub fn prefix(&self, e: &Engine, ctx: &Tensor) -> Result<Prefix> {
        self.prefix_traced(e, ctx, &mut |_, _| Ok(()))
    }

    /// `prefix`, `trace` seeing txt_in's output.
    pub fn prefix_traced(
        &self,
        e: &Engine,
        ctx: &Tensor,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Prefix> {
        self.prefix_with(e, ctx, &[], &[], (0, 0), trace)
    }

    /// The prefix with reference latents (an edit's pictures, each [64, h, w] as the model takes latents) spliced into
    /// the text at their slots (`slots[i]`: the conditioning's rows before reference i; past the text, or missing, at
    /// its end): the text's rows attend causally (to the text and references
    /// before them), each reference's rows to everything up to its own end; all at timestep 0. Positions: a text token
    /// at its place on all three axes, a reference at the place after the rows before it, centred on the target
    /// (`target`: its latent's height and width), the first axis then moving on by its longer side.
    pub fn prefix_with(
        &self,
        e: &Engine,
        ctx: &Tensor,
        refs: &[Tensor],
        slots: &[usize],
        target: (usize, usize),
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Prefix> {
        let dev = &e.dev;
        let [nt, cw] = ctx.shape.dims2("text states")?;
        ensure!(
            nt > 0 && cw == TXT_DIM && ctx.dt == DType::F32,
            "{WHO}: text states {:?} {:?}, expected F32 [tokens, {TXT_DIM}]",
            ctx.dt,
            ctx.shape
        );
        let (d, heads) = (self.d, self.heads);
        let _pass = self.res.stream(&e.weights, self.block_weights())?;
        let stream = _pass.is_some();
        // txt_in: zero-centred RMSNorm, linear, tanh GELU, linear
        let tn = ops::rms_norm(e, ctx, Some(&self.txt_norm), EPS)?;
        let h = self.txt_in.mm(e, &tn)?;
        in_place(e, "qi_gelu_tanh", &h)?;
        let txt = self.txt_out.mm(e, &h)?;
        trace("txt_in", &txt)?;
        // the sequence: the text with each reference at its slot; its positions; each reference's rows
        let mut cuts: Vec<usize> = (0..refs.len())
            .map(|i| slots.get(i).copied().unwrap_or(nt).min(nt))
            .collect();
        for i in 1..cuts.len() {
            cuts[i] = cuts[i].max(cuts[i - 1]);
        }
        let mut parts: Vec<Tensor> = Vec::new();
        let (mut pos, mut rows, mut at) = (0usize, 0usize, 0usize);
        let mut positions: Vec<[f64; 3]> = Vec::new();
        let mut segments = Vec::new();
        for (r, &cut) in refs.iter().zip(&cuts) {
            if cut > at {
                parts.push(txt.slice0(at, cut - at)?);
                positions.extend((pos..pos + cut - at).map(|p| [p as f64; 3]));
                pos += cut - at;
                rows += cut - at;
                at = cut;
            }
            let [c, rh, rw] = r.shape.dims3("reference latent")?;
            ensure!(
                c == CH && r.dt == DType::F32,
                "{WHO}: a reference latent {:?}, expected F32 [{CH}, h, w]",
                r.shape
            );
            let tokens = Tensor::alloc(dev, DType::F32, [rh * rw, CH])?;
            let (xp, op, ci, hw) = (r.ptr(), tokens.ptr(), CH as i32, (rh * rw) as i32);
            launch(
                dev,
                &kfn(e, "qi_to_tokens")?,
                (blocks_for(rh * rw * CH), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&op), arg(&ci), arg(&hw)],
            )?;
            parts.push(self.img_in.mm(e, &tokens)?);
            positions.extend(reference_positions(pos, rh, rw, target.0, target.1));
            segments.push((rows, rows + rh * rw));
            pos += rh.max(rw);
            rows += rh * rw;
        }
        if nt > at {
            parts.push(txt.slice0(at, nt - at)?);
            positions.extend((pos..pos + nt - at).map(|p| [p as f64; 3]));
            pos += nt - at;
            rows += nt - at;
        }
        let np = rows;
        let x = if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            let x = Tensor::alloc(dev, DType::F32, [np, d])?;
            let mut to = 0;
            for p in &parts {
                let n = p.shape.0[0];
                ops::copy_cols(e, p, &x.slice0(to, n)?, 0)?;
                to += n;
            }
            x
        };
        let m = self.modulation(e, &self.temb(e, timestep(0.0))?)?;
        let pe = Tensor::from_f32(dev, [np, 64, 2], &rope_rows(positions.into_iter()))?;
        let mut kv = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let hn = self.ln_mod(e, &x, Some(&m.slice0(0, d)?))?;
            let (qh, kh, vh) = (
                Tensor::alloc(dev, DType::F32, [heads, np, HD])?,
                Tensor::alloc(dev, DType::F32, [heads, np, HD])?,
                Tensor::alloc(dev, DType::F32, [heads, np, HD])?,
            );
            self.heads_into(e, &b.q.mm(e, &hn)?, Some(&b.qn), Some(&pe), &qh, np, 0)?;
            self.heads_into(e, &b.k.mm(e, &hn)?, Some(&b.kn), Some(&pe), &kh, np, 0)?;
            self.heads_into(e, &b.v.mm(e, &hn)?, None, None, &vh, np, 0)?;
            let a = Tensor::alloc(dev, DType::F32, [np, d])?;
            // every row causally (the text's are right; a reference's are redone)
            ops::attention_into(e, &qh, &kh, &vh, &a, OutLayout::rows(heads, HD), self.opts(true))?;
            // each reference's rows: to every row up to its end (the attention run on the rows up to there, the
            // reference's kept)
            for &(s0, s1) in &segments {
                let take = |t: &Tensor| -> Result<Tensor> {
                    if s1 == np {
                        return Ok(t.clone());
                    }
                    let o = Tensor::alloc(dev, DType::F32, [heads, s1, HD])?;
                    let total = heads * s1 * HD;
                    let (sp, op, ni, ci, tot) = (t.ptr(), o.ptr(), np as i32, s1 as i32, total as u64);
                    launch(
                        dev,
                        &kfn(e, "qi_take_rows")?,
                        (blocks_for(total), 1, 1),
                        256,
                        0,
                        &mut [arg(&sp), arg(&op), arg(&ni), arg(&ci), arg(&tot)],
                    )?;
                    Ok(o)
                };
                let seg = Tensor::alloc(dev, DType::F32, [s1, d])?;
                ops::attention_into(
                    e,
                    &take(&qh)?,
                    &take(&kh)?,
                    &take(&vh)?,
                    &seg,
                    OutLayout::rows(heads, HD),
                    self.image_opts(b),
                )?;
                ops::copy_cols(e, &seg.slice0(s0, s1 - s0)?, &a.slice0(s0, s1 - s0)?, 0)?;
            }
            self.gated_add(e, &x, &b.o.mm(e, &a)?, &m.slice0(d, d)?)?;
            let hn = self.ln_mod(e, &x, Some(&m.slice0(2 * d, d)?))?;
            self.gated_add(e, &x, &self.mlp(e, b, &hn)?, &m.slice0(3 * d, d)?)?;
            kv.push((kh, vh));
            if stream {
                for w in b.lins().into_iter().flat_map(|l| l.weights()) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        Ok(Prefix {
            kv,
            tokens: np,
            pos,
            target: (!refs.is_empty()).then_some(target),
        })
    }

    /// The text's cached keys and values (`pk`, `pv`: [heads, nt, 128]) into rows 0 .. nt of `kh` and `vh` ([heads, n,
    /// 128]).
    #[allow(clippy::too_many_arguments)]
    fn put_prefix(
        &self,
        e: &Engine,
        pk: &Tensor,
        pv: &Tensor,
        kh: &Tensor,
        vh: &Tensor,
        nt: usize,
        n: usize,
    ) -> Result<()> {
        for (src, dst) in [(pk, kh), (pv, vh)] {
            let total = self.heads * nt * HD;
            let (sp, dp, ti, toi, tot) = (src.ptr(), dst.ptr(), nt as i32, n as i32, total as u64);
            launch(
                &e.dev,
                &kfn(e, "qi_put_rows")?,
                (blocks_for(total), 1, 1),
                256,
                0,
                &mut [arg(&sp), arg(&dp), arg(&ti), arg(&toi), arg(&tot)],
            )?;
        }
        Ok(())
    }

    /// A block on the image's rows (`x`, [ni, d], updated in place) when its linears are all int8 convrot, fused: each
    /// product's input normed, modulated, rotated and quantized in one pass (q, k and v share one), the heads straight
    /// from the int32 products into the image's rows of `dst`, the residuals taking the int32 products as they
    /// are.
    #[allow(clippy::too_many_arguments)]
    fn image_block_i8(
        &self,
        e: &Engine,
        b: &Block,
        w8: [(&Weight, &Tensor); 6],
        x: &Tensor,
        m: &Tensor,
        pe: &Tensor,
        dst: &Rows<'_>,
        (pk, pv): (&Tensor, &Tensor),
        nt: usize,
        opts: AttnOpts,
    ) -> Result<()> {
        use crate::ops::Precision;
        let dev = &e.dev;
        let (qh, kh, vh, a) = (dst.q, dst.k, dst.v, dst.a);
        let [ni, d] = x.shape.dims2("Qwen-Image 2.1 block")?;
        let (heads, n) = (self.heads, nt + ni);
        let k = |name: &str| dev.function(&QI21_I8, name);
        let (rows, smem) = (ni as u32, (d * 4) as u32);
        let mpart = |i: usize| m.ptr() + (i * d * 4) as u64;
        let gemm = |q8: &Tensor, i: usize| ops::matmul(e, q8, w8[i].0, Precision::F32);
        // q, k and v's input
        let (q8, xs) = (
            Tensor::alloc(dev, DType::I8, [ni, d])?,
            Tensor::alloc(dev, DType::F32, [ni])?,
        );
        {
            let (xp, sc, qp, sp, di) = (x.ptr(), mpart(0), q8.ptr(), xs.ptr(), d as i32);
            launch(
                dev,
                &k("qi8_lnq")?,
                (rows, 1, 1),
                256,
                smem,
                &mut [arg(&xp), arg(&sc), arg(&qp), arg(&sp), arg(&di), arg(&EPS)],
            )?;
        }
        let (cq, ck, cv) = (gemm(&q8, 0)?, gemm(&q8, 1)?, gemm(&q8, 2)?);
        drop(q8);
        // the heads, dequantized, normed and rotated from the int32 products, into the image's rows
        let qk = k("zi8_qk")?;
        let null = 0u64;
        for (c, ws, norm, rope, out, at, all) in [
            (&cq, w8[0].1, b.qn.ptr(), pe.ptr(), qh, dst.off, dst.q_rows),
            (&ck, w8[1].1, b.kn.ptr(), pe.ptr(), kh, nt, n),
            (&cv, w8[2].1, null, null, vh, nt, n),
        ] {
            let (cp, sp, wsp, ld, col, op, nall) = (
                c.ptr(),
                xs.ptr(),
                ws.ptr(),
                (heads * HD) as i64,
                0i32,
                out.ptr() + (at * HD * 4) as u64,
                all as i32,
            );
            launch(
                dev,
                &qk,
                (rows, heads as u32, 1),
                64,
                0,
                &mut [
                    arg(&cp),
                    arg(&sp),
                    arg(&wsp),
                    arg(&ld),
                    arg(&col),
                    arg(&norm),
                    arg(&EPS),
                    arg(&rope),
                    arg(&op),
                    arg(&nall),
                ],
            )?;
        }
        drop((cq, ck, cv, xs));
        self.put_prefix(e, pk, pv, kh, vh, nt, n)?;
        ops::attention_into(e, qh, kh, vh, a, OutLayout::rows(heads, HD), opts)?;
        // to_out's input: the image's rows of the attention's output
        let (q8, xs2) = (
            Tensor::alloc(dev, DType::I8, [ni, d])?,
            Tensor::alloc(dev, DType::F32, [ni])?,
        );
        {
            let (ap, qp, sp, di) = (a.ptr() + (dst.off * d * 4) as u64, q8.ptr(), xs2.ptr(), d as i32);
            launch(
                dev,
                &k("qi8_q")?,
                (rows, 1, 1),
                256,
                smem,
                &mut [arg(&ap), arg(&qp), arg(&sp), arg(&di)],
            )?;
        }
        let co = gemm(&q8, 3)?;
        drop(q8);
        // the attention's residual, then the MLP's input
        let (q8, xs3) = (
            Tensor::alloc(dev, DType::I8, [ni, d])?,
            Tensor::alloc(dev, DType::F32, [ni])?,
        );
        {
            let (xp, cp, sp, wsp, gp, sc, qp, s3p, di) = (
                x.ptr(),
                co.ptr(),
                xs2.ptr(),
                w8[3].1.ptr(),
                mpart(1),
                mpart(2),
                q8.ptr(),
                xs3.ptr(),
                d as i32,
            );
            launch(
                dev,
                &k("qi8_res_lnq")?,
                (rows, 1, 1),
                256,
                smem,
                &mut [
                    arg(&xp),
                    arg(&cp),
                    arg(&sp),
                    arg(&wsp),
                    arg(&gp),
                    arg(&sc),
                    arg(&qp),
                    arg(&s3p),
                    arg(&di),
                    arg(&EPS),
                ],
            )?;
        }
        drop((co, xs2));
        // the MLP: silu(gate) * up from the one product, rotated and quantized for out in one pass
        let cgu = gemm(&q8, 4)?;
        drop(q8);
        let f = cgu.shape.0[1] / 2;
        let (q8f, xsf) = (
            Tensor::alloc(dev, DType::I8, [ni, f])?,
            Tensor::alloc(dev, DType::F32, [ni])?,
        );
        {
            let swiq = k("qi8_swiq")?;
            crate::launch::allow_smem(&swiq, (f * 4) as u32)?;
            let (cp, sp, wsp, qp, s2p, fi) = (cgu.ptr(), xs3.ptr(), w8[4].1.ptr(), q8f.ptr(), xsf.ptr(), f as i32);
            launch(
                dev,
                &swiq,
                (rows, 1, 1),
                256,
                (f * 4) as u32,
                &mut [arg(&cp), arg(&sp), arg(&wsp), arg(&qp), arg(&s2p), arg(&fi)],
            )?;
        }
        drop((cgu, xs3));
        let cd = gemm(&q8f, 5)?;
        drop(q8f);
        let (xp, cp, sp, wsp, gp, di, total) = (
            x.ptr(),
            cd.ptr(),
            xsf.ptr(),
            w8[5].1.ptr(),
            mpart(3),
            d as i32,
            (ni * d) as u64,
        );
        launch(
            dev,
            &k("qi8_res")?,
            (blocks_for(ni * d), 1, 1),
            256,
            0,
            &mut [arg(&xp), arg(&cp), arg(&sp), arg(&wsp), arg(&gp), arg(&di), arg(&total)],
        )
    }

    /// The model's output for latent `x` ([64, h, w] F32) at `sigma`, the text's keys and values in `prefix`: the
    /// velocity (denoised = x - sigma * out).
    pub fn forward(&self, e: &Engine, x: &Tensor, sigma: f32, prefix: &Prefix) -> Result<Tensor> {
        self.forward_traced(e, x, sigma, prefix, &mut |_, _| Ok(()))
    }

    /// `forward`, `trace` seeing each stage's output by its module name in the checkpoint (img_in, time_text_embed,
    /// modulation, transformer_blocks.i (the image's rows), norm_out, proj_out).
    pub fn forward_traced(
        &self,
        e: &Engine,
        x: &Tensor,
        sigma: f32,
        prefix: &Prefix,
        trace: &mut dyn FnMut(&str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let dev = &e.dev;
        let [c, h, w] = x.shape.dims3("latent")?;
        ensure!(
            c == CH && x.dt == DType::F32,
            "{WHO}: latent {:?} {:?}, expected F32 [{CH}, h, w]",
            x.dt,
            x.shape
        );
        ensure!(
            prefix.kv.len() == self.blocks.len(),
            "{WHO}: a text prefix of {} blocks for a model of {}",
            prefix.kv.len(),
            self.blocks.len()
        );
        let (d, heads, nt, ni) = (self.d, self.heads, prefix.tokens, h * w);
        let n = nt + ni;
        let _pass = self.res.stream(&e.weights, self.block_weights())?;
        let stream = _pass.is_some();

        let tokens = Tensor::alloc(dev, DType::F32, [ni, CH])?;
        {
            let (xp, op, ci, hw) = (x.ptr(), tokens.ptr(), CH as i32, ni as i32);
            launch(
                dev,
                &kfn(e, "qi_to_tokens")?,
                (blocks_for(ni * CH), 1, 1),
                256,
                0,
                &mut [arg(&xp), arg(&op), arg(&ci), arg(&hw)],
            )?;
        }
        let mut xi = self.img_in.mm(e, &tokens)?;
        trace("img_in", &xi)?;
        let temb = self.temb(e, timestep(sigma))?;
        trace("time_text_embed", &temb)?;
        let m = self.modulation(e, &temb)?;
        trace("modulation", &m)?;
        if let Some(t) = prefix.target {
            ensure!(
                t == (h, w),
                "{WHO}: a prefix made for a latent of {} x {}, sampling one of {h} x {w}",
                t.0,
                t.1
            );
        }
        let pe = Tensor::from_f32(dev, [ni, 64, 2], &image_rope(prefix.pos, h, w))?;
        // keys and values: the text's cached rows, then the image's. Queries: the image's alone where the attention
        // takes more keys than queries (the int8 one); otherwise for every row, the text's left zero and their outputs
        // unused
        let (kh, vh) = (
            Tensor::alloc(dev, DType::F32, [heads, n, HD])?,
            Tensor::alloc(dev, DType::F32, [heads, n, HD])?,
        );
        let opts: Vec<AttnOpts> = self.blocks.iter().map(|b| self.image_opts(b)).collect();
        let all = if opts.iter().any(|o| !o.int8_pv) {
            Some((
                Tensor::zeros(dev, DType::F32, [heads, n, HD])?,
                Tensor::alloc(dev, DType::F32, [n, d])?,
            ))
        } else {
            None
        };
        let own = if opts.iter().any(|o| o.int8_pv) {
            Some((
                Tensor::alloc(dev, DType::F32, [heads, ni, HD])?,
                Tensor::alloc(dev, DType::F32, [ni, d])?,
            ))
        } else {
            None
        };
        for (i, (b, (pk, pv))) in self.blocks.iter().zip(&prefix.kv).enumerate() {
            let rows = match (opts[i].int8_pv, &own, &all) {
                (true, Some((q, a)), _) | (false, _, Some((q, a))) => {
                    let off = if opts[i].int8_pv { 0 } else { nt };
                    Rows {
                        q,
                        q_rows: off + ni,
                        off,
                        k: &kh,
                        v: &vh,
                        a,
                    }
                }
                _ => unreachable!("a block's query rows are allocated"),
            };
            if let Some(w8) = b.int8() {
                self.image_block_i8(e, b, w8, &xi, &m, &pe, &rows, (pk, pv), nt, opts[i])?;
            } else {
                let hn = self.ln_mod(e, &xi, Some(&m.slice0(0, d)?))?;
                let (q, a) = (rows.q, rows.a);
                self.heads_into(e, &b.q.mm(e, &hn)?, Some(&b.qn), Some(&pe), q, rows.q_rows, rows.off)?;
                self.heads_into(e, &b.k.mm(e, &hn)?, Some(&b.kn), Some(&pe), &kh, n, nt)?;
                self.heads_into(e, &b.v.mm(e, &hn)?, None, None, &vh, n, nt)?;
                self.put_prefix(e, pk, pv, &kh, &vh, nt, n)?;
                ops::attention_into(e, q, &kh, &vh, a, OutLayout::rows(heads, HD), opts[i])?;
                self.gated_add(e, &xi, &b.o.mm(e, &a.slice0(rows.off, ni)?)?, &m.slice0(d, d)?)?;
                let hn = self.ln_mod(e, &xi, Some(&m.slice0(2 * d, d)?))?;
                self.gated_add(e, &xi, &self.mlp(e, b, &hn)?, &m.slice0(3 * d, d)?)?;
            }
            if i == 0 || i + 1 == self.blocks.len() {
                trace(&format!("transformer_blocks.{i}"), &xi)?;
            }
            // (a middle block's attention inputs, for an attention check)
            if i == self.blocks.len() / 3 {
                trace("attn.q", rows.q)?;
                trace("attn.k", &kh)?;
                trace("attn.v", &vh)?;
            }
            if stream {
                for w in b.lins().into_iter().flat_map(|l| l.weights()) {
                    e.weights.drop_gpu(&w)?;
                }
            }
        }
        // the last layer
        let scale = self.last.mm(e, &ops::silu(e, &temb)?)?;
        let hn = self.ln_mod(e, &xi, Some(&scale.reshape([d])?))?;
        trace("norm_out", &hn)?;
        xi = self.proj_out.mm(e, &hn)?;
        trace("proj_out", &xi)?;
        let o = Tensor::alloc(dev, DType::F32, [CH, h, w])?;
        let (tp, op, ci, hw) = (xi.ptr(), o.ptr(), CH as i32, ni as i32);
        launch(
            dev,
            &kfn(e, "qi_from_tokens")?,
            (blocks_for(ni * CH), 1, 1),
            256,
            0,
            &mut [arg(&tp), arg(&op), arg(&ci), arg(&hw)],
        )?;
        Ok(o)
    }
}
