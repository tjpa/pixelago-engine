//! Checks MiniMax-H3's video model and its two decoders against a recorded run (raw F32 files and manifest.json): the
//! refined text, single calls on the recorded inputs, a whole sampling from the recorded noise, the frames decoded from
//! the recorded latent, and the sound.
//! Usage: h3_video_check <recording dir> <video model> <video VAE> <audio VAE> [part ...]
//! (parts: calls, sample, video, audio; all of them without any. For a recording with held frames also `frames`, their
//! latents, with reference clips `clips`, theirs, with reference sounds `sounds`, their latents, and `te=<text encoder>`, what it sees of them and the prompt's states. `own` samples from these states and
//! latents, not the recorded ones. `lora=<file>`: a LoRA the recording has.)
use std::path::Path;
use std::time::Instant;

use pixelago_engine::models::minimax::audio_encoder::AudioEncoder;
use pixelago_engine::models::minimax::audio_vae::AudioVae;
use pixelago_engine::models::minimax::frame_encoder::FrameEncoder;
use pixelago_engine::models::minimax::sampler::Sampler;
use pixelago_engine::models::minimax::video::{
    Cond, Held, HeldSound, Label, Ref, SHIFT, VideoShape, noise, prompt_ids, seen_frames, split,
};
use pixelago_engine::models::minimax::video_vae::VideoVae;
use pixelago_engine::sampling::schedule::{ModelSampling, schedule};
use pixelago_engine::sampling::solvers::{self, Pred};
use pixelago_engine::{Engine, Residency, Tensor};

fn read(dir: &Path, name: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).unwrap_or_else(|e| panic!("{name}: {e}"));
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        n += (*a as f64 - *b as f64).powi(2);
        d += (*b as f64).powi(2);
    }
    (n / d).sqrt()
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(&a[1]);
    let on = |part: &str| a.len() < 6 || a[5..].iter().any(|p| p == part);
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let num = |k: &str| m[k].as_u64().unwrap() as usize;
    let frames = m["frames_shape"].as_array().unwrap();
    let frames = frames[frames.len() - 4].as_u64().unwrap() as usize;
    let shape = VideoShape::of(num("width"), num("height"), frames);
    println!("{shape:?}, {} values", shape.values());
    let e = Engine::new(0).unwrap();
    let peak = |what: &str| {
        println!("{what}: {} MB at the most", e.dev.peak_memory().unwrap() >> 20);
        e.dev.reset_peak_memory().unwrap();
    };
    let sync = || e.dev.synchronize().unwrap();
    let up = |v: &[f32], s: &[usize]| Tensor::from_f32(&e.dev, s.to_vec(), v).unwrap();
    let pictures = (0..9).take_while(|i| dir.join(format!("key{i}.f32")).exists()).count();
    // (references have sizes of their own, held frames the video's)
    let referred = m.get("ref_sizes").is_some();
    let size = |i: usize| match m.get("ref_sizes") {
        Some(s) => {
            let side = |k: usize| s[i][k].as_u64().unwrap() as usize;
            (side(0), side(1))
        }
        None => (num("width"), num("height")),
    };
    // (each clip's width, height and frames)
    let clips: Vec<[usize; 3]> = (m.get("clip_sizes").and_then(|s| s.as_array()).into_iter().flatten())
        .map(|s| [0, 1, 2].map(|k| s[k].as_u64().unwrap() as usize))
        .collect();
    let with_sound = |i: usize| dir.join(format!("cakey{i}.f32")).exists();
    // (the tag of a picture's rows, its opening and closing tokens among them, is 0)
    let mut spans: Vec<(usize, usize)> = vec![];
    if pictures > 0 || !clips.is_empty() {
        for (i, tag) in read(dir, "tags").iter().enumerate() {
            match spans.last_mut() {
                _ if *tag != 0.0 => {}
                Some((at, n)) if *at + *n == i => *n += 1,
                _ => spans.push((i, 1)),
            }
        }
        println!("pictures' rows: {spans:?}");
    }
    let mut held: Vec<Held> = (0..pictures)
        .map(|i| Held {
            // (two are the first and last frames; one alone is taken as the first)
            frame: if i == 0 { 0 } else { frames - 1 },
            latent: up(&read(dir, &format!("key{i}")), &[24, 1, size(i).1 / 16, size(i).0 / 16]),
        })
        .collect();
    // (and what a Frame guide holds, wherever it is: a picture, a clip, a sound, or the last two together)
    let guides: Vec<usize> = (m.get("guide_frames").and_then(|s| s.as_array()).into_iter().flatten())
        .map(|f| f.as_u64().unwrap() as usize)
        .collect();
    let there = |name: &str| dir.join(format!("{name}.f32")).exists();
    let (gw, gh) = (num("width"), num("height"));
    let mut guided: Vec<(usize, Held)> = (guides.iter().enumerate())
        .filter(|(i, _)| there(&format!("gkey{i}")))
        .map(|(i, frame)| {
            let z = read(dir, &format!("gkey{i}"));
            let latent = up(&z, &[24, z.len() * 256 / 24 / gw / gh, gh / 16, gw / 16]);
            (i, Held { frame: *frame, latent })
        })
        .collect();
    let mut heard: Vec<(usize, HeldSound)> = (guides.iter().enumerate())
        .filter(|(i, _)| there(&format!("gakey{i}")))
        .map(|(i, frame)| {
            let z = read(dir, &format!("gakey{i}"));
            let latent = up(&z, &[32, 2, z.len() / 64]);
            (i, HeldSound { frame: *frame, latent })
        })
        .collect();
    let mut text =
        (referred || !guides.is_empty() || pictures > 0 || !clips.is_empty() || m.get("wav_rates").is_some())
            .then(|| read(dir, "cond"));
    if a[5..].iter().any(|p| p == "frames") {
        let enc = FrameEncoder::load(&e, &a[3], false).unwrap();
        for (i, k) in held.iter_mut().enumerate() {
            let t = Instant::now();
            let (w, h) = size(i);
            let own = enc.encode(&e, &read(dir, &format!("pic{i}")), w, h).unwrap();
            println!(
                "frame {i}'s latent: {:.3e} in {:.2} s",
                error(&own.to_f32().unwrap(), &read(dir, &format!("key{i}"))),
                t.elapsed().as_secs_f64()
            );
            if a[5..].iter().any(|p| p == "own") {
                k.latent = own;
            }
        }
        for (i, k) in &mut guided {
            let px = read(dir, &format!("gpic{i}"));
            let n = px.len() / (3 * gw * gh);
            let own = match n {
                1 => enc.encode(&e, &px, gw, gh).unwrap(),
                _ => {
                    let clips = FrameEncoder::load(&e, &a[3], true).unwrap();
                    let mut frame = |f: usize| Ok(px[f * 3 * gw * gh..][..3 * gw * gh].to_vec());
                    (clips.encode_clip(&e, n, &mut frame, (gw, gh), &mut |_, _| Ok(()))).unwrap()
                }
            };
            println!(
                "the latent of {n} held at frame {}: {:.3e}",
                k.frame,
                error(&own.to_f32().unwrap(), &read(dir, &format!("gkey{i}")))
            );
            if a[5..].iter().any(|p| p == "own") {
                k.latent = own;
            }
        }
        for (i, k) in &mut heard {
            let wav = read(dir, &format!("gwav{i}"));
            let n = m["tensors"][format!("gwav{i}")][1].as_u64().unwrap() as usize;
            let sound = pixelago_engine::video::Audio {
                rate: m["guide_rates"][*i].as_u64().unwrap() as u32,
                channels: wav.chunks(n).map(<[f32]>::to_vec).collect(),
            };
            let [l, r] = sound.ears(32_000);
            // (the recording leaves out what is not a whole latent frame, half of it at each end)
            let (off, whole) = (l.len() % 800 / 2, l.len() / 800 * 800);
            let all = AudioEncoder::load(&a[4]).unwrap();
            let all = all.encode(&e, [&l[off..][..whole], &r[off..][..whole]]).unwrap();
            let own = HeldSound::cut(&e, k.frame, &all, k.latent.shape.0[2]).unwrap();
            println!(
                "the sound held at frame {} ({} latent frames of {}): {:.3e}",
                k.frame,
                k.latent.shape.0[2],
                all.shape.0[2],
                error(&own.latent.to_f32().unwrap(), &read(dir, &format!("gakey{i}")))
            );
            if a[5..].iter().any(|p| p == "own") {
                *k = own;
            }
        }
        peak("encoding frames");
    }
    let mut moving: Vec<(Tensor, Option<Tensor>)> = (clips.iter().enumerate())
        .map(|(i, [w, h, _])| {
            let (z, plane) = (read(dir, &format!("ckey{i}")), h / 16 * (w / 16));
            let heard = with_sound(i).then(|| {
                let z = read(dir, &format!("cakey{i}"));
                up(&z, &[32, 2, z.len() / 64])
            });
            (up(&z, &[24, z.len() / 24 / plane, h / 16, w / 16]), heard)
        })
        .collect();
    if a[5..].iter().any(|p| p == "clips") {
        let t = Instant::now();
        let enc = FrameEncoder::load(&e, &a[3], true).unwrap();
        println!("the encoder's file read in {:.2} s", t.elapsed().as_secs_f64());
        for (i, &[w, h, n]) in clips.iter().enumerate() {
            let px = read(dir, &format!("clip{i}"));
            let mut frame = |k: usize| Ok(px[k * 3 * w * h..][..3 * w * h].to_vec());
            let t = Instant::now();
            let own = (enc.encode_clip(&e, n, &mut frame, (w, h), &mut |_, _| Ok(()))).unwrap();
            let taken = t.elapsed().as_secs_f64();
            let (got, want) = (own.to_f32().unwrap(), read(dir, &format!("ckey{i}")));
            println!(
                "clip {i}'s latent ({n} frames of {w} x {h}): {:.3e} in {taken:.2} s; recorded in {:.2} s",
                error(&got, &want),
                m["seconds"][format!("encode_clip{i}")].as_f64().unwrap()
            );
            // (frame by frame, across the channels)
            let (count, plane) = (own.shape.0[1], h / 16 * (w / 16));
            let of = |v: &[f32], f: usize| -> Vec<f32> {
                (0..24)
                    .flat_map(|c| v[(c * count + f) * plane..][..plane].to_vec())
                    .collect()
            };
            let by: Vec<String> = (0..count)
                .map(|f| format!("{:.1e}", error(&of(&got, f), &of(&want, f))))
                .collect();
            println!("  by latent frame: {}", by.join(" "));
            if a[5..].iter().any(|p| p == "own") {
                moving[i].0 = own;
            }
        }
        drop(enc);
        peak("encoding clips");
    }
    let count = m.get("wav_rates").map_or(0, |r| r.as_array().unwrap().len());
    let mut sounds: Vec<Tensor> = (0..count)
        .map(|i| {
            let z = read(dir, &format!("akey{i}"));
            up(&z, &[32, 2, z.len() / 64])
        })
        .collect();
    if a[5..].iter().any(|p| p == "sounds") {
        let t = Instant::now();
        let enc = AudioEncoder::load(&a[4]).unwrap();
        println!("the sound encoder's file read in {:.2} s", t.elapsed().as_secs_f64());
        for (i, z) in sounds.iter_mut().enumerate() {
            let shape = &m["tensors"][format!("wav{i}")];
            let n = shape[1].as_u64().unwrap() as usize;
            let heard = pixelago_engine::video::Audio {
                rate: m["wav_rates"][i].as_u64().unwrap() as u32,
                channels: read(dir, &format!("wav{i}")).chunks(n).map(<[f32]>::to_vec).collect(),
            };
            let want = read(dir, &format!("wav{i}_32k"));
            let t = Instant::now();
            let [l, r] = heard.ears(32_000);
            let taken = t.elapsed().as_secs_f64();
            println!(
                "sound {i} at 32 kHz: {:.3e} in {taken:.3} s",
                error(&l, &want[..l.len()])
            );
            // (the recording leaves out what is not a whole latent frame, half of it at each end; the engine keeps it)
            let (off, whole) = (l.len() % 800 / 2, l.len() / 800 * 800);
            let [l, r] = [&l[off..][..whole], &r[off..][..whole]];
            let t = Instant::now();
            let own = enc.encode(&e, [l, r]).unwrap();
            println!(
                "sound {i}'s latent: {:.3e} in {:.2} s",
                error(&own.to_f32().unwrap(), &read(dir, &format!("akey{i}"))),
                t.elapsed().as_secs_f64()
            );
            if i == 0 {
                // (a minute of it, for the time and memory a long one takes; and, but near its end, the same start)
                let long: Vec<f32> = l.iter().copied().cycle().take(60 * 32_000).collect();
                let t = Instant::now();
                let z = enc.encode(&e, [&long, &long]).unwrap().to_f32().unwrap();
                let whole = own.to_f32().unwrap();
                let (n, f) = (l.len() / 800, l.len().div_ceil(800));
                let start: Vec<f32> = (0..32).flat_map(|c| z[c * 2 * 2400..][..n - 16].to_vec()).collect();
                let want: Vec<f32> = (0..32).flat_map(|c| whole[c * 2 * f..][..n - 16].to_vec()).collect();
                println!(
                    "a minute (one ear) in {:.2} s, its start {:.3e}",
                    t.elapsed().as_secs_f64(),
                    error(&start, &want)
                );
            }
            if a[5..].iter().any(|p| p == "own") {
                *z = own;
            }
        }
        peak("encoding sounds");
    }
    if let Some(te) = a[5..].iter().find_map(|p| p.strip_prefix("te=")) {
        use pixelago_engine::models::minimax::te::TextEncoder;
        let te = TextEncoder::load(&e, te).unwrap();
        let tower = te.vision(&e).unwrap();
        let mut seen = vec![];
        for i in 0..pictures {
            let (w, h) = size(i);
            let s = tower
                .see(&e, &read(dir, &format!("pic{i}")), w, h, &mut |_, _| Ok(()))
                .unwrap();
            let ds: Vec<String> = (s.deepstack.iter().enumerate())
                .map(|(j, d)| {
                    format!(
                        "{:.2e}",
                        error(&d.to_f32().unwrap(), &read(dir, &format!("see{i}_ds{j}")))
                    )
                })
                .collect();
            let rows = error(&s.tokens.to_f32().unwrap(), &read(dir, &format!("see{i}")));
            println!("picture {i} seen: {rows:.3e}, deepstack {ds:?}");
            // (H3_SEEN: what the recorded run saw, each value moved by up to this share of it)
            let s = match std::env::var("H3_SEEN") {
                Ok(by) => {
                    let by: f32 = by.parse().unwrap();
                    let mut k = 1u32;
                    let mut take = |name: String, like: &Tensor| {
                        let v: Vec<f32> = (read(dir, &name).iter())
                            .map(|v| {
                                k = k.wrapping_mul(1664525).wrapping_add(1013904223);
                                v * (1.0 + by * (k as f32 / 2f32.powi(31) - 1.0))
                            })
                            .collect();
                        up(&v, &like.shape.0)
                    };
                    let tokens = take(format!("see{i}"), &s.tokens);
                    let deepstack = (s.deepstack.iter().enumerate())
                        .map(|(j, d)| take(format!("see{i}_ds{j}"), d))
                        .collect();
                    pixelago_engine::models::qwen3::vision::Seen {
                        tokens,
                        deepstack,
                        grid: s.grid,
                    }
                }
                Err(_) => s,
            };
            seen.push(s);
        }
        for (i, &[w, h, n]) in clips.iter().enumerate() {
            let px = read(dir, &format!("clip{i}"));
            let frame = |k: usize| &px[k * 3 * w * h..][..3 * w * h];
            for pair in seen_frames(n).collect::<Vec<_>>().chunks(2) {
                let pair = [pair[0], *pair.last().unwrap()];
                let s = tower.see_pair(&e, pair.map(frame), w, h).unwrap();
                let rows = error(&s.tokens.to_f32().unwrap(), &read(dir, &format!("see{}", seen.len())));
                println!("clip {i}'s frames {pair:?} seen: {rows:.3e}");
                seen.push(s);
            }
        }
        drop(tower);
        let tok = pixelago_engine::tokenizer::Source::Qwen3.load().unwrap();
        let mut labels = vec![Label::Picture; pictures];
        labels.extend((clips.iter().enumerate()).map(|(i, c)| Label::Clip {
            frames: c[2],
            sound: with_sound(i),
        }));
        labels.extend(sounds.iter().map(|_| Label::Sound));
        let ids = prompt_ids(&tok, m["prompt"].as_str().unwrap(), &labels).unwrap();
        let want: Vec<i64> = m["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let same = ids.len() == want.len() && ids.iter().zip(&want).all(|(a, b)| *b == -1 || *a as i64 == *b);
        println!("tokens the same: {same}");
        let t = Instant::now();
        let (own, at) = te.encode_pictures(&e, &ids, &seen).unwrap();
        let own = own.to_f32().unwrap();
        println!(
            "text states: {:.3e} in {:.1} s; rows as recorded: {}",
            error(&own, &read(dir, "cond")),
            t.elapsed().as_secs_f64(),
            Cond::with_frames(up(&[0.0], &[1]), &at, vec![]).pictures == spans
        );
        // (row by row, the middle one of each kind: a few rows are much larger than the rest)
        let want = read(dir, "cond");
        let mut by: [Vec<f64>; 2] = [vec![], vec![]];
        for (i, (g, w)) in own.chunks(5120).zip(want.chunks(5120)).enumerate() {
            if std::env::var("H3_ROWS").is_ok() && error(g, w) > 0.05 {
                println!(
                    "  row {i}: {:.3} (size {:.1}, recorded {:.1})",
                    error(g, w),
                    norm(g),
                    norm(w)
                );
            }
            by[spans.iter().any(|(at, n)| (*at..at + n).contains(&i)) as usize].push(error(g, w));
        }
        for (name, v) in ["text", "picture"].iter().zip(&mut by) {
            v.sort_by(f64::total_cmp);
            if let (Some(mid), Some(worst)) = (v.get(v.len() / 2), v.last()) {
                println!("  {name} rows: {mid:.3e} in the middle, {worst:.3e} at worst");
            }
        }
        if a[5..].iter().any(|p| p == "own") {
            text = Some(own);
        }
        drop(te);
        peak("the text encoder");
    }
    if on("calls") || on("sample") {
        let lora = a[5..].iter().find_map(|p| p.strip_prefix("lora="));
        let mut sm = match lora {
            // (`park`: streamed, for a GPU the model does not fit on)
            None if a[5..].iter().any(|p| p == "park") => {
                Sampler::load_as(&e, &a[2], Residency::Park, Residency::Park).unwrap()
            }
            None => Sampler::load(&e, &a[2]).unwrap(),
            Some(l) => {
                let base = Sampler::load_as(&e, &a[2], Residency::Park, Residency::Park).unwrap();
                let t = Instant::now();
                let m = base.with_lora(&e, l, 1.0).unwrap();
                println!("LoRA on in {:.1} s", t.elapsed().as_secs_f64());
                // (room for the model, its LoRA and the refiner's weights, which are fetched as they are used)
                e.weights.set_budget(27 << 30);
                // (how much of the recording's change to the refined text the LoRA's is: 1 along it, 0 across it)
                let rows = read(dir, "cond");
                let rows = up(&rows, &[rows.len() / 5120, 5120]);
                let [with, without] = [&m, &base].map(|m| m.refine(&e, &rows).unwrap().to_f32().unwrap());
                let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                for ((w, o), r) in with.iter().zip(&without).zip(&read(dir, "refined")) {
                    let (x, y) = ((w - o) as f64, (r - o) as f64);
                    (ab, aa, bb) = (ab + x * y, aa + x * x, bb + y * y);
                }
                println!(
                    "refined text's change: {:.3} of the recording's size, {:.3} along it",
                    (aa / bb).sqrt(),
                    ab / (aa * bb).sqrt()
                );
                m.make_resident(&e).unwrap();
                m
            }
        };
        if a[5..].iter().any(|x| x == "fp16") {
            sm = sm.with_attention(pixelago_engine::ops::AttnMode::Fp16);
        }
        e.weights.ready().unwrap();
        let text = text.unwrap_or_else(|| read(dir, "cond"));
        let mut refs: Vec<Ref> = match referred {
            true => held.drain(..).map(|k| Ref::Picture(k.latent)).collect(),
            false => vec![],
        };
        refs.extend(moving.into_iter().map(|(video, sound)| Ref::Clip { video, sound }));
        // (H3_NO_SOUNDS: without them, for how much of a call they are)
        if std::env::var("H3_NO_SOUNDS").is_err() {
            refs.extend(sounds.into_iter().map(Ref::Sound));
        }
        held.extend(guided.into_iter().map(|(_, k)| k));
        let heard = heard.into_iter().map(|(_, k)| k).collect();
        let cond = Cond {
            text: up(&text, &[text.len() / 5120, 5120]),
            pictures: spans,
            held,
            heard,
            refs,
        };
        let refined = sm.refine(&e, &cond.text).unwrap();
        println!(
            "refined text: {:.3e}",
            error(&refined.to_f32().unwrap(), &read(dir, "refined"))
        );
        let prompt = sm.video_prompt(&e, &cond, &shape, num("seed") as u64).unwrap();
        let run = sm.video_run(&e, &prompt, shape).unwrap();
        let steps = num("steps");
        if on("calls") {
            for i in [0, steps / 2, steps - 1] {
                let s = read(dir, &format!("call{i}_t"))[0] / 1000.0;
                let base = s / (12.0 - 11.0 * s);
                let sa = 3.0 * base / (1.0 + 2.0 * base);
                let (mut x, xa) = (read(dir, &format!("call{i}_xv")), read(dir, &format!("call{i}_xa")));
                x.extend(xa.iter().map(|v| v * s / sa));
                let got = run.velocity(&e, &up(&x, &[x.len()]), s).unwrap().to_f32().unwrap();
                // (what a change of a thousandth in the input does: the int8 activations' own noise)
                let mut k = 0u32;
                let near: Vec<f32> = (x.iter())
                    .map(|v| {
                        k = k.wrapping_mul(1664525).wrapping_add(1013904223);
                        v * (1.0 + 1e-3 * (k as f32 / 2f32.powi(31) - 1.0))
                    })
                    .collect();
                let near = run.velocity(&e, &up(&near, &[x.len()]), s).unwrap().to_f32().unwrap();
                let nv = shape.video_values();
                println!(
                    "  its own noise: video {:.3e}, sound {:.3e}",
                    error(&near[..nv], &got[..nv]),
                    error(&near[nv..], &got[nv..])
                );
                let (gv, ga) = got.split_at(shape.video_values());
                let ga: Vec<f32> = (ga.iter().zip(&xa))
                    .map(|(v, x)| (v + 3.0 * x) / (1.0 + 3.0 * sa))
                    .collect();
                println!(
                    "call {i} (sigma {s:.4}): video {:.3e}, sound {:.3e}",
                    error(gv, &read(dir, &format!("call{i}_outv"))),
                    error(&ga, &read(dir, &format!("call{i}_outa")))
                );
            }
        }
        if on("sample") {
            let x = noise(&e, &shape, num("seed") as u64).unwrap();
            if dir.join("noise_v.f32").exists() {
                let mut want = read(dir, "noise_v");
                want.extend(read(dir, "noise_a"));
                println!("noise the same: {}", x.to_f32().unwrap() == want);
            }
            let ms = ModelSampling::DiscreteFlow {
                shift: SHIFT,
                multiplier: 1000.0,
            };
            let sig = schedule("simple", &ms, steps, 0).unwrap();
            let want: Vec<f32> = m["sigmas"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            println!("sigmas: {:.3e}", error(&sig, &want));
            let kind = solvers::SAMPLERS.iter().find(|s| s.0 == m["sampler"]).unwrap().1;
            sync();
            let t = Instant::now();
            solvers::sample(
                &e,
                kind,
                &ms,
                &x,
                &sig,
                None,
                &mut |x, s| {
                    Ok(Pred {
                        vc: run.velocity(&e, x, s)?,
                        vu: None,
                        cfg: 1.0,
                    })
                },
                &mut |_| unreachable!(),
                &mut |_, _, _| Ok(()),
            )
            .unwrap();
            sync();
            println!("sampled in {:.2} s", t.elapsed().as_secs_f64());
            peak("sampling");
            let (v, s) = split(&e, &x, &shape).unwrap();
            println!(
                "final latents: video {:.3e}, sound {:.3e}",
                error(&v.to_f32().unwrap(), &read(dir, "final_v")),
                error(&s.to_f32().unwrap(), &read(dir, "final_a"))
            );
        }
    }
    if on("video") {
        let vae = VideoVae::load(&e, &a[3], Residency::Load).unwrap();
        e.weights.ready().unwrap();
        let lat = up(&read(dir, "final_v"), &[24, shape.frames, shape.h, shape.w]);
        let want = dir.join("frames.f32").exists().then(|| read(dir, "frames"));
        let (mut sq, mut worst) = (0f64, 0f64);
        for pass in 0..2 {
            sync();
            let t = Instant::now();
            let mut k = 0;
            (sq, worst) = (0.0, 0.0);
            vae.decode(&e, &lat, &mut |rgb| {
                if let (Some(want), 1) = (&want, pass) {
                    let n = rgb.len();
                    let s: f64 = (rgb.iter().zip(&want[k * n..(k + 1) * n]))
                        .map(|(a, b)| (*a as f64 / 255.0 - *b as f64).powi(2))
                        .sum();
                    sq += s;
                    worst = worst.max(s / n as f64);
                }
                k += 1;
                Ok(())
            })
            .unwrap();
            println!("decoded {k} frames in {:.2} s", t.elapsed().as_secs_f64());
            peak("the video VAE");
        }
        if let Some(w) = &want {
            println!(
                "frames: {:.1} dB (the worst {:.1})",
                -10.0 * (sq / w.len() as f64).log10(),
                -10.0 * worst.log10()
            );
        }
    }
    if on("audio") {
        let vae = AudioVae::load(&a[4]).unwrap();
        let lat = up(&read(dir, "final_a"), &[32, 2, shape.audio]);
        for _ in 0..2 {
            sync();
            let t = Instant::now();
            let s = vae.decode(&e, &lat).unwrap().concat();
            println!(
                "decoded {} samples an ear in {:.2} s",
                s.len() / 2,
                t.elapsed().as_secs_f64()
            );
            if dir.join("sound.f32").exists() {
                println!("sound: {:.3e}", error(&s, &read(dir, "sound")));
            }
        }
    }
}
