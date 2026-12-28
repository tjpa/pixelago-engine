//! A prompt to a video with LTX-2.5, as its published workflow does it: half the size in eight steps, the latent upscaled,
//! three steps more at the full size, then the frames and the sound.
//! Usage: ltx_video <models folder> <out.mp4> <prompt> [<width>x<height>x<frames>] [seed=<n>] [park] [once] [frames=<dir>]
//! (`park`: weights streamed; `once`: the full size in one pass, to compare; `frames`: every 24th as a PNG)
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use pixelago_engine::Engine;
use pixelago_engine::models::ltx::dit::{Dit, Video as Shape};
use pixelago_engine::models::ltx::latent_upscaler::LatentUpscaler;
use pixelago_engine::models::ltx::sampler::{Guidance, Start, distilled, noise, refine, sample};
use pixelago_engine::models::ltx::sound_vae::{RATE, SoundVae};
use pixelago_engine::models::ltx::te::TextEncoder;
use pixelago_engine::models::ltx::video_decoder::VideoDecoder;
use pixelago_engine::safetensors::Checkpoint;
use pixelago_engine::sampling::solvers::{Sampler, lincomb};
use pixelago_engine::tensor::{DType, Tensor};
use pixelago_engine::video::{Audio, Frames, QUALITIES, Video, save};
use pixelago_engine::weights::Residency;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let has = |w: &str| a[4..].iter().any(|v| v == w);
    let opt = |k: &str| a[4..].iter().find_map(|v| v.strip_prefix(k));
    let file = |p: &str| Path::new(&a[1]).join(p);
    let size = a[4..]
        .iter()
        .find(|v| v.split('x').count() == 3 && !v.contains('='))
        .map_or("1280x704x121", |v| v);
    let s: Vec<usize> = size.split('x').map(|v| v.parse()).collect::<Result<_, _>>()?;
    let seed: u64 = opt("seed=").map_or(Ok(42), |v| v.parse())?;
    let res = if has("park") { Residency::Park } else { Residency::Load };
    const FPS: f32 = 24.0;

    let e = Engine::new(0)?;
    let start = Instant::now();
    let mut t = Instant::now();
    let mut told = |what: &str| -> Result<(), Box<dyn std::error::Error>> {
        e.dev.synchronize()?;
        println!(
            "{what}: {:.2} s, {} MB at the most",
            t.elapsed().as_secs_f64(),
            e.dev.peak_memory()? >> 20
        );
        e.dev.reset_peak_memory()?;
        t = Instant::now();
        Ok(())
    };
    let te = TextEncoder::load(
        &e,
        file("text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"),
        res,
    )?;
    let text = te.encode(&e, &a[3])?;
    te.free(&e)?;
    told("text")?;
    let dit = Dit::load(
        &e,
        file("diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
        res,
    )?;
    let prompt = dit.prompt(&e, &text)?;
    told("the model's loading")?;
    let vae = Checkpoint::open(file("vae/ltx-2.5-video-vae-bf16.safetensors"))?;
    let part = if has("once") { 1 } else { 2 };
    let shape = |part: usize| Shape::of(s[0] / part, s[1] / part, s[2], FPS);
    let guided = Guidance {
        cond: &prompt,
        uncond: None,
        cfg: 1.0,
        sound_cfg: 1.0,
    };
    let pass = |v: &Shape, from: (&Tensor, &Tensor), sigmas: &[f32], seed: u64| {
        let start = Start::new(&e, v, from, &[], &[])?;
        let x = noise(&e, v, seed)?;
        let s0 = sigmas[0] as f64;
        lincomb(&e, &x, &[(s0, &x), (1.0 - s0, &start.latents)])?;
        sample(
            &e,
            &dit,
            &guided,
            &start,
            Sampler::EulerAncestral,
            &x,
            sigmas,
            seed,
            &mut |_, _, _| Ok(()),
        )?;
        start.split(&e, &x)
    };
    let v = shape(part);
    let none = (
        &Tensor::zeros(&e.dev, DType::F32, [128, v.frames, v.h, v.w])?,
        &Tensor::zeros(&e.dev, DType::F32, [8, v.sound, 16])?,
    );
    let (mut video, mut sound) = pass(&v, none, &distilled(8), seed)?;
    told("the first pass")?;
    if !has("once") {
        let up = file("latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors");
        let up = LatentUpscaler::load(&e, &Checkpoint::open(up)?, res)?;
        let stat = |n: &str| vae.read_f32(&format!("per_channel_statistics.{n}"));
        video = up.upscale(&e, &video, &stat("mean-of-means")?, &stat("std-of-means")?)?;
        drop(up);
        told("the latent's upscaling")?;
        (video, sound) = pass(&shape(1), (&video, &sound), &refine(3), seed.wrapping_add(1))?;
        told("the second pass")?;
    }
    dit.free(&e)?;
    let dec = VideoDecoder::load(&e, &vae, res)?;
    let mut frames = Frames::new(s[0] as u32, s[1] as u32);
    dec.decode(&e, &video, &mut |f| frames.push(f))?;
    dec.free(&e)?;
    told("the frames")?;
    let ears =
        SoundVae::load(&Checkpoint::open(file("vae/ltx-2.5-audio-vae-bf16.safetensors"))?)?.decode(&e, &sound)?;
    told("the sound")?;
    if let Some(dir) = opt("frames=") {
        std::fs::create_dir_all(dir)?;
        for k in (0..frames.len()).step_by(24) {
            let png = pixelago_engine::png::encode_rgb(&frames.get(k)?, s[0] as u32, s[1] as u32)?;
            std::fs::write(Path::new(dir).join(format!("{k:04}.png")), png)?;
        }
    }
    let made = Video {
        frames: Arc::new(frames),
        fps: (FPS as u32, 1),
        audio: Some(Arc::new(Audio {
            rate: RATE,
            channels: ears,
        })),
    };
    let bytes = save(&e, &made, QUALITIES[0].1, "", a[2].as_ref(), &mut |_| Ok(()))?;
    told("saving")?;
    println!(
        "{size}: {:.1} MB in {:.1} s in all",
        bytes as f64 / 1e6,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
