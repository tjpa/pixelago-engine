//! LTX-2.5's duration model: how long a video of a prompt would naturally be. It reads the prompt as the diffusion
//! model's blocks see it (`dit::Prompt`), a row a token, for the picture and for the sound.
//!
//! Every row goes through a linear layer of its stream to 256 values, one learnt query attends to them all with four
//! heads, and a small MLP makes the logarithm of the seconds from what it finds. With a single query, a head's score of a
//! row is linear in the row, so it is one dot product with a vector worked out from the weights; and what a head finds is
//! the layers' output for the mean of the rows, each weighted by its share. So 2048 rows take a few milliseconds on the
//! processor, and nothing of it goes to the GPU.

use super::dit::FRAMES;
use crate::error::{Error, Result, ensure};
use crate::safetensors::Checkpoint;

/// The width the rows are brought to, and the attention's heads.
const D: usize = 256;
const HEADS: usize = 4;
const HD: usize = D / HEADS;

/// A linear layer: `out` rows of `d` weights, and its bias.
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    d: usize,
}

impl Linear {
    fn new(w: Vec<f32>, b: Vec<f32>, d: usize) -> Result<Linear> {
        ensure!(
            w.len() == b.len() * d,
            "a layer of {} weights and {} biases, for {d} inputs",
            w.len(),
            b.len()
        );
        Ok(Linear { w, b, d })
    }

    fn of(&self, x: &[f64]) -> Vec<f64> {
        let rows = self.w.chunks_exact(self.d).zip(&self.b);
        rows.map(|(w, b)| w.iter().zip(x).map(|(w, x)| *w as f64 * x).sum::<f64>() + *b as f64)
            .collect()
    }
}

/// A stream's way in: its layer, whose bias has the stream's own embedding in it.
struct Side {
    into: Linear,
    /// a head's scores: the vector a row is multiplied by, and what is added
    score: [(Vec<f32>, f64); HEADS],
}

pub struct Duration {
    video: Side,
    sound: Side,
    value: Linear,
    out: Linear,
    mlp: [Linear; 2],
}

/// Where the model's weights are in a file: alone, or under a name a whole model's file gives it.
fn root(ck: &Checkpoint) -> Option<&'static str> {
    ["", "duration_head.", "model.diffusion_model.duration_head."]
        .into_iter()
        .find(|r| ck.get(&format!("{r}attention_pooler.query_tokens")).is_ok())
}

impl Duration {
    pub fn load(ck: &Checkpoint) -> Result<Duration> {
        let Some(root) = root(ck) else {
            return Err(Error::Checkpoint(
                "this file is not LTX-2.5's duration model (ltx-2.5-duration-head)".into(),
            ));
        };
        let read = |n: &str| ck.read_f32(&format!("{root}{n}"));
        let query = read("attention_pooler.query_tokens")?;
        ensure!(
            query.len() == D,
            "the duration model has {} query values, expected {D}",
            query.len()
        );
        let linear = |n: &str, d: usize| Linear::new(read(&format!("{n}.weight"))?, read(&format!("{n}.bias"))?, d);
        // (queries, keys and values in one layer, in that order)
        let attn = "attention_pooler.cross_attn";
        let (w, b) = (
            read(&format!("{attn}.in_proj_weight"))?,
            read(&format!("{attn}.in_proj_bias"))?,
        );
        ensure!(
            w.len() == 3 * D * D && b.len() == 3 * D,
            "the duration model's attention has {} weights",
            w.len()
        );
        let part = |i: usize| Linear::new(w[i * D * D..][..D * D].to_vec(), b[i * D..][..D].to_vec(), D);
        let (q, key, value) = (part(0)?, part(1)?, part(2)?);
        let query = q.of(&query.iter().map(|v| *v as f64).collect::<Vec<_>>());
        let side = |name: &str, d: usize| -> Result<Side> {
            let mut into = linear(&format!("{name}_input_proj"), d)?;
            let own = read(&format!("{name}_modality_emb"))?;
            ensure!(
                into.b.len() == D && own.len() == D,
                "the duration model's {name} layer has {} outputs, expected {D}",
                into.b.len()
            );
            into.b.iter_mut().zip(&own).for_each(|(b, o)| *b += o);
            Ok(Side {
                score: std::array::from_fn(|h| score(&query, &key, &into, h)),
                into,
            })
        };
        Ok(Duration {
            video: side("video", 4096)?,
            sound: side("audio", 2048)?,
            value,
            out: linear(&format!("{attn}.out_proj"), D)?,
            mlp: [linear("mlp_hidden", D)?, linear("mlp_out", D)?],
        })
    }

    /// The seconds a video of a prompt would last, from the prompt's rows for the picture and for the sound.
    pub fn seconds(&self, video: &[f32], sound: &[f32]) -> Result<f64> {
        let sides = [(&self.video, video), (&self.sound, sound)];
        for (s, x) in sides {
            ensure!(
                !x.is_empty() && x.len() % s.into.d == 0,
                "{} prompt values, for rows of {}",
                x.len(),
                s.into.d
            );
        }
        let mut found = vec![0f64; D];
        for h in 0..HEADS {
            let scores = sides.map(|(s, x)| {
                let (v, more) = &s.score[h];
                let rows = x.chunks_exact(s.into.d);
                rows.map(|r| dot(r, v) + more).collect::<Vec<f64>>()
            });
            let top = scores.iter().flatten().copied().fold(f64::MIN, f64::max);
            let shares = scores.map(|s| s.iter().map(|s| (s - top).exp()).collect::<Vec<f64>>());
            let all: f64 = shares.iter().flatten().sum();
            // (the layer on the mean row of each stream, its bias by the stream's share of the whole)
            let mut mean = vec![0f64; D];
            for ((s, x), shares) in sides.iter().zip(&shares) {
                let mut row = vec![0f64; s.into.d];
                for (r, p) in x.chunks_exact(s.into.d).zip(shares) {
                    let p = p / all;
                    row.iter_mut().zip(r).for_each(|(m, v)| *m += p * *v as f64);
                }
                let own = shares.iter().sum::<f64>() / all;
                for ((m, v), b) in mean.iter_mut().zip(s.into.of(&row)).zip(&s.into.b) {
                    *m += v - *b as f64 * (1.0 - own);
                }
            }
            let values = self.value.of(&mean);
            found[h * HD..][..HD].copy_from_slice(&values[h * HD..][..HD]);
        }
        let mut x = self.mlp[0].of(&self.out.of(&found));
        x.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let seconds = self.mlp[1].of(&x)[0].exp();
        ensure!(
            seconds.is_finite(),
            "the duration model gives no length for this prompt"
        );
        Ok(seconds)
    }
}

/// Head `h`'s score of a row that goes in by `into`: the vector the row is multiplied by, and what is added.
fn score(query: &[f64], key: &Linear, into: &Linear, h: usize) -> (Vec<f32>, f64) {
    let scale = 1.0 / (HD as f64).sqrt();
    let mut more = 0.0;
    let mut mid = vec![0f64; D];
    for i in h * HD..(h + 1) * HD {
        let q = query[i] * scale;
        more += q * key.b[i] as f64;
        let row = &key.w[i * D..][..D];
        mid.iter_mut().zip(row).for_each(|(m, w)| *m += q * *w as f64);
    }
    let mut v = vec![0f64; into.d];
    for ((m, row), b) in mid.iter().zip(into.w.chunks_exact(into.d)).zip(&into.b) {
        more += m * *b as f64;
        v.iter_mut().zip(row).for_each(|(v, w)| *v += m * *w as f64);
    }
    (v.into_iter().map(|v| v as f32).collect(), more)
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum()
}

fn gelu_tanh(x: f64) -> f64 {
    let y = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + y.tanh())
}

/// The frames of a video of about `seconds`, kept from `least` to `most` seconds: the last 8 k + 1 that is no longer,
/// or the next one when that would fall under the least.
pub fn frames_within(seconds: f64, fps: f64, least: f64, most: f64) -> usize {
    let at = |s: f64| (s * fps).round().max(1.0) as usize;
    let frames = at(seconds.min(most).max(least));
    let down = (frames - 1) / FRAMES * FRAMES + 1;
    if down < at(least) { down + FRAMES } else { down }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights with no pattern, small enough that no head sees one row alone.
    fn some(n: usize, seed: u64, size: f32) -> Vec<f32> {
        crate::torch_rng::randn(seed, n).iter().map(|v| v * size).collect()
    }

    fn layer(out: usize, d: usize, seed: u64) -> Linear {
        let size = 1.0 / (d as f32).sqrt();
        Linear::new(some(out * d, seed, size), some(out, seed + 1, 0.1), d).unwrap()
    }

    /// The short way to a head's scores and to what it finds, against the attention written out row by row.
    #[test]
    fn the_short_way_is_the_attention() {
        let query = some(D, 1, 1.0).iter().map(|v| *v as f64).collect::<Vec<_>>();
        let key = layer(D, D, 2);
        let side = |d, seed| {
            let into = layer(D, d, seed);
            Side {
                score: std::array::from_fn(|h| score(&query, &key, &into, h)),
                into,
            }
        };
        let m = Duration {
            video: side(48, 4),
            sound: side(24, 6),
            value: layer(D, D, 8),
            out: layer(D, D, 10),
            mlp: [layer(D, D, 12), layer(1, D, 14)],
        };
        let (video, sound) = (some(48 * 5, 16, 1.0), some(24 * 3, 17, 1.0));

        let mut rows = vec![];
        for (s, x) in [(&m.video, &video), (&m.sound, &sound)] {
            for r in x.chunks_exact(s.into.d) {
                rows.push(s.into.of(&r.iter().map(|v| *v as f64).collect::<Vec<_>>()));
            }
        }
        let keys: Vec<_> = rows.iter().map(|r| key.of(r)).collect();
        let values: Vec<_> = rows.iter().map(|r| m.value.of(r)).collect();
        let mut found = vec![0f64; D];
        for h in 0..HEADS {
            let of = |k: &Vec<f64>| (h * HD..(h + 1) * HD).map(|i| k[i] * query[i]).sum::<f64>();
            let p: Vec<f64> = keys.iter().map(|k| (of(k) / (HD as f64).sqrt()).exp()).collect();
            for (p1, v) in p.iter().zip(&values) {
                for i in h * HD..(h + 1) * HD {
                    found[i] += p1 / p.iter().sum::<f64>() * v[i];
                }
            }
        }
        let x: Vec<f64> = m.mlp[0].of(&m.out.of(&found)).into_iter().map(gelu_tanh).collect();
        let want = m.mlp[1].of(&x)[0].exp();
        let got = m.seconds(&video, &sound).unwrap();
        assert!((got / want - 1.0).abs() < 1e-6, "{got} for {want}");
        assert!(m.seconds(&video[1..], &sound).is_err());
    }

    #[test]
    fn a_length_stays_within_its_limits() {
        let f = |s| frames_within(s, 24.0, 1.0, 20.0);
        // (8 k + 1 frames: the one before, but not under the least)
        assert_eq!((f(5.1), f(5.0), f(0.1), f(1.0)), (121, 113, 25, 25));
        // 20 seconds are 480 frames
        assert_eq!((f(20.0), f(300.0)), (473, 473));
        assert_eq!(frames_within(3.0, 30.0, 5.0, 5.0), 153);
        assert_eq!(frames_within(9.0, 1.0, 0.0, 0.1), 1);
    }
}
