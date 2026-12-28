# Video (design, 2026-12-27; stages 1 to 5 built)

Built so far: the video wire, Get video frame, Save video and protocol 25 (`src/video/`), and MiniMax-H3's video model
from a prompt (`src/models/minimax/video.rs`, `video_vae.rs`, `audio_vae.rs`): Empty video latent, Encode video prompt,
Decode video, and types of the loaders, Attention, LoRA and Sample; then the first and last frame (`frame_encoder.rs`)
and the turbo LoRAs; then playing in the frontend. [Stage 2](#stage-2-as-built), [stage 3](#stage-3-as-built), [stage
4](#stage-4-as-built) and [stage 5](#stage-5-as-built) (LTX-2.5) have the measurements and what was learnt.

Two video models with sound, MiniMax-H3 (video) and LTX-2.5, on one set of nodes. H3 comes first. The nodes are designed
against both, so that adding LTX-2.5 adds a family and no node a workflow has to be rebuilt around.

## The two models

| | MiniMax-H3 video | LTX-2.5 |
| --- | --- | --- |
| Diffusion model | 50 blocks, 5376 wide: H3-Image's architecture with an audio stream. One file for first and last frames (`fl2va`), one for references (`ref2va`), with the same tensors | 22B, new to the engine; a dev and a distilled file |
| Text encoder | Qwen3-VL 32B, the file H3-Image uses; it also sees the frames | Gemma 4 12B with a projection for each stream, new to the engine; text only |
| Video latent | 24 channels, 16× down, 5 latents for every 17 frames | 128 channels, 32× down, 1 latent for every 8 frames |
| Frames | 17k + 5, at 24 a second | 8k + 1, at a rate the model is told |
| Audio latent | 32 channels × 2 (stereo), 40 a second; 32 kHz | its own VAE and vocoder; the rates are in the file |
| Schedules | video shift 12, audio shift 3 | one for both streams; the distilled model has published sigmas |
| Guidance | none in the usual workflow | a scale for each stream; 1 and 1 for the distilled model |
| Usual workflow | one pass: 20 steps of `res_multistep`, or 4 to 8 with a turbo LoRA | two passes: 8 steps at half size, the latent upscaled 2×, 3 more steps |
| Sides | multiples of 32 | multiples of 32 (64 for the final size, as the first pass is half of it) |

## Workflows

First and last frame, H3:

```
Load text encoder ─┐
Load VAE (video) ──┼─ Encode video prompt ── Sample ── Decode video ── Save video
Load image ────────┤          │                │            │
Empty video latent ┴──────────┴────────────────┘     Load VAE (audio, video)
```

LTX-2.5's second pass goes between Sample and Decode video:

```
Sample ── Upscale video latent ── Sample (refine) ── Decode video
                   └─ Frame guide ──┘      (only with a first or last frame)
```

## Nodes

### Existing nodes

| Node | Change |
| --- | --- |
| Load diffusion model, Attention | a type for each video family |
| Load text encoder | none for H3: H3-Image's type and port serve both, as Qwen3 4B's do for Klein 4B and Z-Image. One for LTX-2.5 |
| Load VAE | a type for each video VAE and each audio VAE; the file says which it is |
| LoRA | a type for each video family. H3's turbo LoRAs need it (H3-Image has none today) |
| Sample | a type for each video family (below) |

Encode text, Empty latent and Decode get no video types. Encode video prompt without frames does Encode text's work.
Keeping H3 video out of Encode text also keeps its family clear: H3-Image and H3 video share a text encoder port, so
an Encode text would no longer know its family from its encoder alone.

### New nodes for both models

Inputs marked ? are optional.

| Node | Inputs | Outputs |
| --- | --- | --- |
| `EmptyVideoLatent` | `width`, `height`, `seconds` (hundredths; default 5.00), `fps` (LTX only; default 24) | `latent` |
| `EncodeVideo` (Encode video prompt) | `text_encoder`, `prompt`, `prompt_text`?, `latent`?, `vae`?, `first_frame`?, `last_frame`?, `strength` (LTX only) | `conditioning` |
| `FrameGuide` | `conditioning`, `latent`, `vae`, `image`, `frame` (negative: from the end), `strength` (LTX only), `video`?, `audio`?, `audio_vae`? (`image` is optional too) | `conditioning` |
| `UpscaleVideoLatent` | `latent_upscaler`, `latent`, `vae` (H3 does not need it), `width`, `height` (H3 only) | `latent` |
| `LoadLatentUpscaler` | `file`, from `latent_upscale_models` | `latent_upscaler` |
| `DecodeVideo` | `vae`, `latent`, `audio_vae`? (without it: no sound) | `video` |
| `GetVideoFrame` | `video`, `frame` (negative: from the end) | `image` |
| `SaveVideo` | `video`, `filename_prefix`, `quality` | none (an output node) |

- **Empty video latent** takes seconds, not frames, because the frame grids differ. It rounds up to the model's grid (5
  s is 124 frames for H3, 121 for LTX at 24 fps) and the node shows the result. H3 is trained on about 124 to 362
  frames; outside that it runs and says so.
- **Encode video prompt** needs `latent` and `vae` once a frame is wired: the frame is scaled to the video's size, and
  the last one's place is its last frame. A missing one is a problem on the node, before anything runs.
  - H3: the text encoder sees each frame, after a `<Picture n>` label, and the VAE's latent of it is held as a keyframe.
    The first frame is stretched to the size; the last is cut to its shape.
  - LTX: the text encoder sees only the prompt. The first frame takes the place of the first latent; the last is a guide
    with its own position.
- **Frame guide** holds an image at any frame. It is also how the second pass gets its frames at the new size without
  running the text encoder again. A guide already at that frame, or at another size than `latent`, is dropped, and the
  node says which. The image is cut to the video's shape. It also holds a clip or a sound that begins at the frame.
- **Upscale video latent** passes the audio through. LTX's upscaler is a fixed 2×. H3's takes any size, so its type
  has `width` and `height` as well.
- **Get video frame** makes a still, or the first frame of a video that carries on from this one.

### Sample

| Input | H3 video | LTX-2.5 |
| --- | --- | --- |
| `diffusion_model`, `positive`, `negative`?, `latent`, `seed`, `steps`, `cfg`, `sampler`, `scheduler`, `denoise` | yes | yes |
| `audio_cfg` | no | yes |
| Defaults | 20 steps, CFG 1, `res_multistep`, `simple` | 8 steps, CFG 1, `euler_ancestral`, `distilled` |

- LTX has three schedules of its own: `distilled` (1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0),
  `distilled refine` (0.85, 0.725, 0.4219, 0) for the second pass, and `ltx` for the dev model, whose shift follows the
  latent's size. Fixed sigmas follow `turbo`'s rule: another number of steps interpolates between them.
- `euler_ancestral` is a new sampler, in its form for flow models.
- H3's two shifts need no second schedule. The audio is carried scaled onto the video's schedule, and the model undoes
  the scale, so every sampler works as it is.
- The preview is one frame, from the middle of the video, through the existing `preview` message.

### For one model only

- **H3 references** (`EncodeH3References`): up to 9 images, 3 videos (each with its sound) and 3 sounds, which the
  prompt names as `<Picture 1>`, `<Video 1>`, `<Audio 1>`. Its order and labels are H3's own. Built (see "Stage 6, as
  built"); sounds come from Load audio and videos from Load video.
- **LTX duration** (`SuggestLength`): a small model that suggests a length for a prompt. The node takes an empty latent
  and gives one of the suggested length, so no number has to be wired. Built (see "Stage 6, as built").

The `fl2va` and `ref2va` files cannot be told apart by their tensors. The engine cannot refuse the wrong one; the node's
help and the templates name the right one.

## In the engine

### Wires and values

New ports, after 45: a diffusion model, conditioning, latent, video VAE and audio VAE for each family; LTX's text
encoder; the latent upscaler of each family; `PORT_VIDEO`, which every family shares. The generic types use the existing
"any" ports, and a latent upscaler one of its own.

```rust
/// a video's latent: both streams on one wire
VideoLatent { video: Tensor, audio: Tensor, frames: u32, fps: Fps }
/// decoded: 8-bit RGB frames, and the sound
Video { frames: Arc<Frames>, w: u32, h: u32, fps: Fps, audio: Option<Arc<Audio>> }
```

One wire for both streams, because the models denoise them together and neither latent is any use to the other's
nodes. The frame rate travels with the latent, so nobody sets it twice: LTX's Sample reads it there, and Save video
gets it from the video.

`Frames` keeps frames in memory up to a budget and in an unlinked temporary file past it. 5 s of H3 at 1344 × 768 is
384 MB and 15 s is 1.1 GB, too much to hold in the cache of a machine with 16 GB.

### Families and files

- The H3 video model is told by its `audio_patch_proj`: the family `MiniMax-H3 Video`. Its audio VAE is a family of its
  own, `MiniMax-H3 Audio`.
- H3-Image's VAE and the *video* VAE have the same tensor names. They are told apart by width
  (`decoder.norm_out.weight`: 1024 for the image, 2048 for the video).
- The LTX entries now listed as known but not run are for LTX-2's files. LTX-2.5's own rules wait for its files.

### Memory

- 5 s of H3 at 1344 × 768 is 37,296 video tokens and about 400 for audio. LTX at 1280 × 704 is 14,080.
- Both diffusion models stream like today's, and the text encoder is released before sampling where it has to be.
- Decode video runs in pieces and hands over frames as they come. H3's decoder works on short overlapping runs of
  frames and 256-pixel tiles by design, so its memory does not grow with length. LTX's decoder needs time tiles with a
  blended overlap.
- Audio is decoded after the video VAE has left the GPU, on a card that cannot hold both.

## Saving: MP4

H.264 video and AAC sound in an MP4 play everywhere, which is what a saved video is for.

| Part | Choice | Why | Instead |
| --- | --- | --- | --- |
| Video | **NVENC**, the encoder on the graphics card | no new dependency: the driver has it and `libloading` opens it. Bindings written by hand; NVIDIA's header is MIT-style | `openh264`: compiles C. `rav1e`: Rust, but AV1 only and on the CPU |
| Container | **a small writer of our own** | a progressive MP4 with two tracks is a few hundred lines | `muxide`, `shiguredo_mp4` |
| Sound | **`oxideav-aac`**, in pure Rust (decision 1) | phones, editors and sites expect AAC | FLAC in MP4 (`flacenc`): lossless, but many apps don't play it |

- Some data-centre cards have no NVENC. There Save video fails with a message that says so, and Get video frame still
  works.
- `quality` is `high` (default), `very high` or `small file`: constant quality 19, 14 and 26. A detailed picture panned
  across at 1344 x 768 comes to 1.6, 2.8 and 0.7 Mb/s, at 51, 54 and 48 dB against the frames as 4:2:0. To be looked at
  again with a model's own videos.
- No frame refers to a later one, so the file needs no reordering and a frame's place is its time.
- Sound is 128 kb/s a channel. The file skips the encoder's first 1,024 samples, so sound and picture start together.
- The workflow goes inside the file, as it does in images, so a video opens as its workflow.
- The file is written as a temporary name and renamed when complete.

## Protocol 25 and the frontend

- A new message, `video`: `node`, `path`, `name`, `size`, `w`, `h`, `frames`, `fps`, `sound`, and a JPEG of the first frame as
  its binary frame (`bytes` long). The video itself is fetched with `get_file`, in pieces, only when it is played or
  downloaded.
- `list_files` takes `latent_upscale_models` (with the loader that needs it).
- A run's summary gets `videos` beside `images`.

| | Browser | Native app |
| --- | --- | --- |
| On the node and in Outputs | the first frame, with its length | the same |
| Playing it | a `<video>` element over the page, with sound | in the image viewer too, with sound, or in the system's player if preferred (see "Stage 6, as built") |

## Order of work

Each stage ends in something that runs.

1. **The nodes, without a model:** ports, types, values, graph core tests, Get video frame, and Save video with a
   test pattern and tone. Done when the file plays in browsers and on a phone.
2. **H3, text to video:** the audio stream and positions over time in the model, the video VAE's decoder, the audio
   VAE's decoder. int8 files first. Done when a template runs on the 5090 and on the 12 GB card.
3. **H3, first and last frame:** the VAE's encoder, and pictures in the text encoder (its int8 path takes only text
   today; the vision tower's code exists for the other Qwen3-VL sizes). Then the turbo LoRAs.
4. **The frontend:** the `video` message, posters, playing in the browser, templates.
5. **LTX-2.5:** Gemma 4 12B, the diffusion model, both VAEs, the latent upscaler, the second pass.
6. **Later:** H3's references with Load audio and Load video, and its latent upscaler, LTX's duration model,
   and playing inside the native app (built).

### Checks

- Each part against recordings of a full-precision run: text states, single model calls, both latents, frames, sound.
- Quantised files meet the existing bar: √2 × the authors' own bf16 error a call. The W4A8 H3 video files are not
  assumed to pass; W4A8 failed that bar on H3-Image.
- Time and peak memory for the same workflow at the same size, on both machines. A run too large for the card must
  finish slowly, not fail.
- Sound and picture together: a clip with a visible beat stays within one frame of its sound to the end.

## Stage 2, as built

Measured on an RTX 5090 with the int8 diffusion model and text encoder, at 1344 × 768 and 124 frames (5.17 s) unless
said otherwise. The diffusion model is compared a call at a time with a recording of another implementation that runs
the same int8 file.

| | Result |
| --- | --- |
| Noise and sigmas | identical |
| A call of the diffusion model | 1.4–1.6 % from the recording. An input changed by a thousandth moves the int8 model by 1.0 % |
| Video VAE, fp16 file | 57.9 dB from the recording's frames |
| Audio VAE | within 1e-5 |
| 20 steps | 225 s (the recording: 272 s) |
| Decoding, fp16 file | 12.6–12.9 s (the recording: 12.1–12.5 s) |
| The template, from a cold start | 251 s: text 10 s, sampling 231 s, decoding with sound 9 s (int8 VAE), saving 0.4 s |

The √2 bar is not measured: it needs the authors' bf16 file (40 GB).

**Memory.** Attention's queries, keys and values are the largest buffers of a call: 4.3 GB for 5 s of video, 12.5 GB
for 15 s. A call therefore attends the heads in as many parts as the free memory asks for (1 to 56), with the same
result to the bit. A streamed call that still finds the GPU full runs again with more parts. With other programs holding
the rest of the 5090's memory:

| Free on the GPU | Video | Parts | A step |
| --- | --- | --- | --- |
| 29 GB | 5 s | 1 | 13 s |
| 8.5 GB | 5 s | 2 | 14 s |
| 6.9 GB | 5 s | 2, then 4 | 15 s |
| 5.0 GB | 5 s | 14 | 24 s |
| 11.3 GB | 15 s (362 frames) | 8 | 98 s |

Each run was three steps (one at 15 s of video). The time is the whole node's over its steps, so it includes loading;
over 20 steps the first row is 11 s. The 11.3 GB run also had its system memory held to about 12.5 GB.

**A real 12 GB card.** The template (5 s of video, 20 steps) on an RTX 4070 with 16 GB of system memory and a SATA SSD,
from a cold start: 1,073 s, with 52 s for the text, 986 s for sampling (49 s a step) and 32 s for decoding with sound.
It used at most 11.9 GB of the GPU and left 1.7 GB of system memory free. Most of the model is read from the disk again
at each step, as the system memory does not hold it. A call there is 2.2 to 4.1 % from the recording for the picture
and 1.3 to 4.3 % for the sound, on a small video whose own noise is 1.8 to 3.4 %.

## Stage 3, as built

Measured on the RTX 5090 with the same files, against recordings of the same implementation as in stage 2.

**First and last frame.** On a small video (512 × 320, 22 frames) with both frames:

| | Result |
| --- | --- |
| A frame's latent, from the VAE's encoder (0.4 GB on the GPU while it runs) | 0.8–0.9 % from the recording |
| What the text encoder's vision tower sees of a frame | 0.9–1.2 % |
| The prompt's states | the middle row 1.5 % for text, 1.8 % for pictures (1.3 % for a prompt alone) |
| A call of the diffusion model | 2.1–4.3 % for the picture, 3.0–4.2 % for the sound; its own noise is 1.5–3.4 % |

A few of the states' rows are far larger than the rest, and there the int8 text encoder turns on very small
differences: moving what it sees of the pictures by a thousandth takes one such row from 6,100 to 200. They are not
compared one by one.

At 1344 × 768 and 5 s the held frames add a tenth to the rows of a call: 271 s for 20 steps, 290 s for the whole
workflow from a cold start.

**The turbo LoRAs** change a weight by 0.01 to 0.2 %, where an int8 step's rounding is 4 to 220 times that. Merged into
int8 weights and rounded to the nearest, most of the change would be gone. The blocks' part therefore runs beside each
int8 product, as two small bf16 products, and nothing of it is rounded away. That takes the LoRA's own size (2 GB)
instead of a second copy of the model (21 GB). The token refiner's part is merged, as its weights are kept in F32.

| | 8-step LoRA, 6 steps | 4-step LoRA, 4 steps |
| --- | --- | --- |
| A call, from the recording: picture | 4.1–5.7 % | 7.7–9.8 % |
| A call, from the recording: sound | 3.8–7.5 % | 5.1–12.9 % |
| Its own noise | 3.1–4.4 % | 5.3–8.2 % |

Without the LoRA a call is about 30 % from the 4-step recording. The recordings merge the LoRA and round, so part of
what is left is theirs: with the refiner's merged weights rounded to bf16 as well, its text is 0.9 % from the recording,
and unrounded 2.2 % and 5.3 %.

The template (first and last frame, 8-step LoRA, 6 steps, 1344 × 768, 5 s) takes 121 s from a cold start: text and
frames 8 s, the LoRA 6 s, sampling 91 s, decoding with sound 9 s.

On the machine with an RTX 4070 (12 GB) and 16 GB of memory the same template takes 504 s: text and frames 64 s, the
LoRA 12 s, sampling 394 s, decoding with sound 30 s. The GPU held at most 11.9 GB, and at least 1.7 GB of memory stayed
free. A step takes 66 s, against 49 s from a prompt alone without a LoRA; what each of the two adds was not measured
there.

## Stage 4, as built

- **Posters.** Save video puts its first frame inside the file as well, a JPEG of at most 640 a side, under the key
  players look for a video's picture (`com.apple.quicktime.artwork`). `get_image` answers with it, so Outputs and
  Queue show videos as they show images, and neither side needs a video decoder for that. A video saved before this, or
  made elsewhere, has none and is shown as an icon.
- **In the browser** a video plays in the image viewer, by a `<video>` element laid over the canvas, looping, with the
  browser's controls and its sound. It opens from the node, Outputs, Inputs and Queue, and the arrow keys go between
  recent videos and images. Space stops and starts it; Esc closes it, whichever of the two has the keys. The file is
  got whole first (`get_file`): 7 MB for 5 s at 1344 x 768. What a browser cannot play is said, with Download beside.
- **The native app** gets the file into its cache folder and opens it in the desktop's video player (since stage 6 it
  plays it itself). The copies are deleted a day later, when the next video is played.
- **A video dropped on the window** opens the workflow that made it, as an image does.
- A filename prefix may name a folder that is not there yet: it is made. Before, the run failed at its last node, for
  images too.

### Stage 5, as built

- **The files** are read: the video VAE to run is the default one (a convolutional encoder, and a decoder with one
  denoising step and attention over local windows), which the published workflows use, not `conv`.
- **The text encoder** is built (`src/models/ltx/te.rs`). It is a Gemma 4 12B read at every layer.
  Its file carries its tokenizer, so the engine builds none in. Against the same weights multiplied exactly in f32 it is
  1e-5 off after a layer and 4e-4 off in the features (`examples/ltx_te_check.rs`), for prompts of 23 and 1,369 tokens.
- The padding the model was trained with is not run: it is masked, and RoPE only knows distances.
- **The diffusion model** is built (`src/models/ltx/dit.rs`): 48 blocks that carry a video stream and a
  sound stream, and the two connectors that ready a prompt for them.
  - Its two streams attend to each other from a snapshot taken before either is written, as the authors' code does.
    Writing the video first moves the sound by about 5 %.
  - The int8 file's velocity is 2.5e-2 to 3.4e-2 off the same file's run in f32 for the video, and 5e-3 to 8e-3 for the
    sound, at three noise levels (`examples/ltx_dit_check.rs`). It meets the √2 bar (see "Stage 6, as built").
  - A call takes 0.32 s for 121 frames at 640×352 and 1.46 s at 1280×704, on 24 GB. With its weights streamed from host
    memory, 1280×704 takes 1.51 s a call in 6.3 GiB. It has not been run on a smaller card.
  - A frame held at strength s has a noise level of its own, 1 - s of the video's, and is sampled from there: at 1 it is
    the picture's latent throughout. A guide's strength does the same and nothing else; its attention is not weakened,
    as the authors' default leaves it.
  - A LoRA runs beside the products, as H3's do. Merged into the int8 weights, one of rank 111 held 51.9 GB of host
    memory; beside them, 15.9 GB, and its small changes are not rounded away. It was tried with a LoRA made for LTX-2.3,
    whose layers have the same names; there was none for 2.5 to try.
- **The video VAE** is built (`examples/ltx_vae_check.rs`).
  - The decoder (`src/models/ltx/video_decoder.rs`) is a transformer whose rows attend to a window of the video, 11
    frames long at most. Each block goes through the video 8 frames at a time, with a ring of the frames its windows
    reach, so nothing is tiled and there are no seams.
  - Its pixels are 7.5e-4 off a run in f32 (74.5 dB). A run of the model in bf16 is 3.4e-3 off.
  - Its rows can also lie in the host's memory, and a video can be made in stretches with 40 frames more on either side.
    Each gives the same bytes. The decoder picks what fits.

    | 121 frames | Time | GPU memory |
    | --- | --- | --- |
    | 640×352 | 0.88 s | 1.7 GB |
    | 1280×704 | 3.5 s | 6.5 GB |
    | 1280×704, rows in the host's memory | 5.5 s | 3.1 GB |
    | 1920×1088 | 8.4 s | 14.5 GB |

  - The encoder (`src/models/ltx/frame_encoder.rs`) takes one picture, which is all the published workflows encode. Its
    3D convolutions then come to 2D ones. The latent is 8e-4 off the f32 run, and 512×320 takes 10 ms.
- **The sound VAE** is built (`src/models/ltx/sound_vae.rs`, `examples/ltx_sound_check.rs`).
  - A decoder makes a spectrogram, one vocoder sound at 16 kHz, and a second what 48 kHz holds above it. The vocoders are
    of H3's design, so both models use `src/models/sound.rs`.
  - It must run in full f32. Its sound is 3e-6 off a run in f64; a run with tensor-core f32 convolutions is 4e-3 off.
  - 5 s of sound takes 0.13 s and 0.4 GB, 20 s takes 0.4 s and 1.4 GB, the weights' upload included.
  - Its encoder came later (see "Stage 6, as built").
- **The latent upscaler** is built (`src/models/ltx/latent_upscaler.rs`,
  `examples/ltx_upscale_check.rs`). Its products read fp16 and sum in f32. The latent is 7.8e-4 off a run in f64; a run
  of the model in bf16, its file's type, is 9e-2 off. 960×544×121 takes 0.17 s, and 0.7 GB beside its 1 GB of weights.
- **The second pass** works (`src/models/ltx/sampler.rs`, `examples/ltx_video.rs`: a prompt to an MP4). It mixes noise into
  the upscaled latent and the first pass's sound up to sigma 0.85, and samples both for three steps more.
  `euler_ancestral` is in Sample's list for every model.

    | 1280×704, 121 frames, with sound | Weights on the GPU | Weights streamed |
    | --- | --- | --- |
    | Text | 1.6 s | 4.9 s |
    | First pass, at 640×352, with the model's loading | 4.6 s | 11.4 s |
    | Upscaling | 0.2 s | 0.4 s |
    | Second pass | 4.4 s | 4.6 s |
    | Frames | 3.9 s | 5.2 s |
    | Sound | 0.4 s | 0.4 s |
    | In all, with saving | 15.4 s | 27.2 s |

- **The nodes** are the table's, with types for LTX-2.5. Through the engine, from files read before (1280×704, 121
  frames, with sound):

    | | Time |
    | --- | --- |
    | Two passes from a prompt | 21 s |
    | Two passes from a first frame | 19 s |
    | One full-size pass between a first and a last frame | 25 s |
    | From a first frame, planned for a GPU with 11.5 GB free | 30 s |

  The last one's frames are the same, byte for byte, as the second's. No smaller card has run it yet.
- **The downloads** are listed, and all are gated: the app links them, and the person fetches them. The repository's
  listing hides its checksums, so the ones pinned are of the files as downloaded. There are three templates: text to
  video and image to video in two passes, and first and last frame in one.

**A real 12 GB card.** The templates on an RTX 4070 with 16 GB of system memory and a SATA SSD, from a cold start, with
the whole diffusion model streamed: 323 s for text to video (first pass 202 s, second 71 s), 321 s for image to video,
258 s for a first and a last frame in one pass. They used at most 9.0 GB of the GPU and left 1.5 GB of system memory.
The disk gives about 0.5 GB/s, and a step waits for it. With part of the model kept on the GPU
(docs/partial-residency.md) the same runs take:

| | Streamed whole | Part kept |
| --- | --- | --- |
| Text to video, cold | 323 s | 224 s |
| Text to video, a second run | | 120 s |
| Image to video, cold | 321 s | 227 s |
| First and last frame, cold | 258 s | 184 s |

The video and its sound are the same, byte for byte. At least 1.6 GB of system memory stays free.

## Stage 6, as built

**H3 reference images** (`EncodeH3References`). Each picture is scaled down to the video's area, or to 2048 pixels on its
short side, and rounded to multiples of 32. The text encoder sees it, and the VAE's latent of it goes between the text
and the sound with the held frames' trace of noise. Each takes one unit of time, and the video begins after them. On a
small video (512 × 320, 22 frames) with two pictures, against a recording:

| | Result |
| --- | --- |
| A picture's latent | 0.6–1.3 % |
| What the vision tower sees | 0.8–1.1 % |
| A call of the diffusion model | 3.4–7.2 % for the picture, 3.0–4.0 % for the sound; its own noise is 2.8–5.9 % |

The template (two pictures, 20 steps, 1344 × 768, 5 s) takes 297 s from a cold start on the RTX 5090, 278 s of it
sampling (the recording: 307 s). Two pictures at 2048 pixels make 60,000 rows a call, and run with 11.5 GB free.

**Load audio and H3's reference sounds.** Load audio reads WAV (whole numbers of 8 to 32 bits, or floats) by
its own code, and MP3, FLAC, Ogg Vorbis, and the AAC in an M4A, MP4 or MOV by the `symphonia` crates (MPL-2.0, pure
Rust, without its optional speed-up). An MP4's edit list is ours to apply (`sound_span`): it leaves out the encoder's own
beginning and end. Against another decoder every kind starts at the same sample and is at most 2e-6 off, and five
minutes of MP3 take 0.1 s. Opus is not read. `EncodeH3References` takes up to three sounds after its pictures, which are now optional. A sound is taken to
32 kHz (`src/sound.rs`), its first two channels are the ears (one channel is both), and the audio VAE's encoder makes
its latent (`audio_encoder.rs`), 40 frames a second. The prompt has a label for it and the text encoder does not hear
it. In the model its rows go between the pictures' and the video's own sound, as they are, with no noise and at the time
of a finished sound; each takes as much time as it lasts, one after the other.

The encoder's convolutions see 13 latent frames to each side, so a long sound goes through them 5 s at a time with 16
frames on either side: the result is that of the whole, and the memory does not grow with the length. On a small video
(512 × 320, 22 frames) with a picture and two sounds, against a recording:

| | Result |
| --- | --- |
| The sounds at 32 kHz | 0.0005 % |
| Their latents | 0.03 % and 0.0002 % |
| A call of the diffusion model | 3.2–8.8 % for the picture (its own noise 2.6–7.4 %), 4.4–11.8 % for the sound (2.3–16.4 %) |
| The same without the sounds | 8–24 % and 28–46 % |

A minute of sound takes 0.5 s to encode, and the sounds above 0.45 GB. A sound whose length is not a whole number of
latent frames is filled up with silence; the recording cuts it at both ends instead, by at most 12 ms each. With one
prompt and seed, a low voice as the reference gives speech at 235 Hz and a high one at 464 Hz (the references: 244 and
432 Hz).

**Load video.** It reads the H.264, H.265, VP9 and AV1 in an MP4 or MOV: the file by our own code (`src/video/demux.rs`),
the frames by the graphics card's decoder (`nvdec.rs`), their colours by a kernel (`video.cu`), and the sound as Load
audio does. Rotated phone videos come out upright, HDR ones (PQ and HLG) are brought to the ordinary range, and an uneven
frame rate is made even. It can take a part of a video, and leave its sound out. H.264 with full colour (4:4:4) is beyond
the decoder; ProRes and fragmented MP4 are refused with a message that says so. Against another decoder the colours are
at most 1 of 255 off. 90 frames of 642 × 362 take 0.07 to 0.11 s, and 360 of 3840 × 2160 take 4.3 s.

**H3's reference clips.** Up to three, each with its own sound when the audio VAE is wired in. The frames are taken at 24 a
second, for as long as the video lasts at most, down to a length the model makes (17 k + 5). `image_size` sets their
size: at most the video's area, or 768 × 1344 at most for *large*, which is what the recording takes. The text encoder
sees two frames a second in pairs, each pair after the time it shows. The VAE's encoder takes a clip a frame at a time and
carries only what each frame adds to the next two outputs (`frame_encoder.rs`), so its memory does not grow with the
length. In the model a clip and its sound begin together and take the longer's time.

On a small video (512 × 320, 39 frames) with a picture and two clips with sound, against a recording:

| | Result |
| --- | --- |
| The clips' latents | 0.7 % |
| What the vision tower sees of them | 1.0–3.7 % |
| The prompt's tokens and rows | the same |
| A call of the diffusion model | 1.5–6.1 % for the picture (its own noise 1.0–5.7 %), 3.6–7.1 % for the sound (2.1–12.1 %) |
| Encoding 39 frames of 1344 × 768 | 9.9 s (the recording: 12.2 s), in 2.2 GB with the encoder |

A clip shorter than the video may be played again at its start before the scene the prompt asks for; the recording does
the same with the same prompt and seed. A clip of 5.2 s at 1344 × 768 makes 81,577 rows a call for a video of that size and
length, and ran with 7 GB of the GPU free.

**H3's latent upscaler** (`src/models/minimax/latent_upscaler.rs`, `examples/h3_upscale_check.rs`). Load latent upscaler
and Upscale video latent take it as they take LTX's, but it goes to any width and height, so the node has both. Twelve
residual blocks at the latent's size, a bilinear resize of each frame, twelve more at the new one; the sound goes through
unchanged. On a video of 1344 × 768 and 124 frames, against recordings:

| | 1920 × 1088 | 2560 × 1440 |
| --- | --- | --- |
| Off a run in f32 | 0.007 % | 0.007 % |
| The recording in fp16, off the engine's | 0.11 % | 0.13 % |
| Time | 1.4 s (the recording: 1.0 s) | 2.1 s (1.5 s) |
| Memory | 2.4 GB | 4.2 GB (4.3 GB) |

An upscaled video is soft as it is. A second pass of Sample on it, 4 steps at denoise 0.2, adds detail (tried once, from
832 × 480 to 1664 × 960).

**Frame guide for H3.** It holds an image at any frame, beside the first and last frames and the references a prompt
already has. The VAE encodes it at the latent's size, and its rows go with the other held frames', at the time of its
frame. The text encoder does not see it, so describe it in the prompt too. H3 has no strength for it: the image is kept
as it is. Against two recordings at 512 × 320, one with a first frame and guides at frames 20 and 55 of 56, the other with two
reference pictures and a guide at frame 10 of 22:

| | Result |
| --- | --- |
| The held images' latents | 0.2–1.1 % |
| A call of the diffusion model | 2.2–7.7 % for the picture (its own noise 1.7–6.7 %), 1.6–4.3 % for the sound (0.9–7.2 %) |

A second pass at 1664 × 960 after the latent upscaler takes two Frame guides to hold a first frame and a middle one at
the new size, 0.8 s each; the text encoder does not run again.

**Clips and sounds held in H3's video.** The same node takes a clip instead of the image, a sound, or both. As much of the
clip's start is held as fits between its frame and the video's end, down to a length the model makes (17 k + 5 frames at
24 a second), and its own sound with it when the audio VAE is wired in; a sound wired in is held instead of that one, for
as long as the video lasts at most. What a clip or a sound overlaps with gives way to it. A sound is encoded with a little
of what follows, then cut, so the cut leaves no silence at its end. A held sound stays when the video's size changes.

Against a recording at 512 × 320 and 56 frames, with a clip of 22 frames and its sound at frame 0, a voice at frame 30 and an
image at the last frame:

| | Result |
| --- | --- |
| The clip's latent | 0.7 % |
| The sounds' latents | 0.001 % |
| A call of the diffusion model | 1.3–4.2 % for the picture (its own noise 0.9–3.2 %), 1.1–3.6 % for the sound (1.1–1.5 %) |

This carries a video on: its last second, taken with Load video, held at frame 0 of the next. Tried once, at 832 × 480: the
held frames come out at 30 to 34 dB of the clip's, and the picture changes no more at the seam than between other
frames. The model says a held sound again, close to it but not the same (its spectrum over time correlates 0.61 with the
clip's, in the recording too), so join the two videos after the held part.

**Sounds held in LTX's video.** Its Frame guide takes a sound too, with an image or without one, from any frame on. It is
held for as long as the video lasts at most, and the model makes the rest of the sound and a picture that goes with it.
The held part of the latent stays as it is and tells the model it is finished, as a held frame does. A held sound stays
when the video's size changes, so one Frame guide serves both passes.

The encoder (`src/models/ltx/sound_encoder.rs`) makes a spectrogram at 16 kHz and halves it twice, to 25 latent frames a
second. Later sound never changes earlier latents. A sound that starts late is encoded with silence before it.

Against recordings, the model's at 512 × 320 and 49 frames with the whole sound held:

| | Result |
| --- | --- |
| The sound's latent | 2.6e-5 off a run in f64 |
| A call of the diffusion model, against f32 | 2.2–4.5e-2 for the picture, 5.4–5.6e-3 for the sound |
| Encoding 5 s / 20 s / 60 s | 0.02 / 0.04 / 0.10 s, and 0.2 / 0.6 / 1.2 GB |

Tried with a voice at 1280 × 704 and 121 frames in two passes: held at frame 0, and at frame 48, where the speaker keeps
quiet until the voice starts. The sound that comes out correlates 0.97 with the one held, over the spectrum and time.

**Clips held in LTX's video.** Its Frame guide takes a clip instead of the image, at the video's own frame rate, with its
own sound when the audio VAE is wired in. A clip begins and ends with latent frames of the video: 8 k + 1 frames from frame
0, or 8 k from frame 1, 9, 17... on. Another frame asked for goes back to the one before it, and the node says so. Its
latent takes the place of the video's own there.

A clip that begins later can also be added as frames beside the video's own. Both ways were tried in four pairs of videos:
in place, the held frames came out 0.3 to 1.3 dB nearer to the clip, the seams were alike, and the calls were no longer.

The encoder (`src/models/ltx/frame_encoder.rs`) takes a clip a frame at a time, so its length costs no memory. Its products
read fp16 and sum in f32.

| | Result |
| --- | --- |
| The latent of 25 frames at 512 × 320 | 2.7e-4 off a run in f32 |
| A call of the diffusion model with a clip held at frame 0, against f32 | 2.1–2.7e-2 for the picture, 5.3e-3–7.2e-2 for the sound |
| Encoding 25 / 121 frames at 1280 × 704 | 0.63 / 3.0 s (the recording: 0.48 / 2.1 s) |
| Memory for it | 1.4 GB (the recording: 9.5 / 11.8 GB) |

Tried over two passes at 1280 × 704 and 121 frames. A clip's last second at frame 0 comes out at 31.6 dB and carries on:
the picture changes no more at the seam than between other frames. A clip held from frame 49 comes out at 30.9 dB. The
picture before it can be almost still, whichever way it is held.

**The √2 bar for LTX.** The int8 file meets it. The error a call against the authors' bf16 file run in f32, over 56 calls:
all 8 steps of five clips at 640 × 352 (one upright, one of 97 frames), one with its first frame held, and one at
1280 × 704 with 121 frames. Every run gets the same inputs, and readies the prompt with its own connectors.

| | Picture | Sound |
| --- | --- | --- |
| The authors' bf16 | 5.30 % | 2.18 % |
| The bar, × √2 | 7.49 % | 3.08 % |
| The int8 file here | 5.58 % (1.05 ×) | 1.57 % (0.72 ×) |
| Its weights alone, the rest in f32 | 2.71 % | 0.86 % |

No case is past 1.16 × the bf16 model's own error for the picture. `examples/ltx_bar_check.rs` measures it. It covers the
diffusion model only: every run has the same text features, from the int8 text encoder.

**LTX's duration model** (`src/models/ltx/duration.rs`, `examples/ltx_duration_check.rs`). It reads the prompt as the
diffusion model's blocks see it, after the connectors, and gives seconds. With its one learnt query a head's score of a
row is one dot product, so it runs on the processor: 7 ms to load, 20 to 33 ms a prompt, and no GPU memory. The node
**Suggest video length** (`SuggestLength`) takes an empty latent and gives one of that length, at the same size and frame
rate, kept between a shortest and a longest (1 and 20 seconds at first).

From the recorded rows it is 6e-9 off a run in f64, with the same number of frames. Through our own connectors it is 1 to
3e-3 off, which is a few hundredths of a second. Some of what it suggests:

| Prompt | Seconds |
| --- | --- |
| A match struck in the dark | 4.8 |
| A dog running along a beach | 5.1 |
| A cook's work from the onion to the plate, step by step | 10.7 |
| A speech of five sentences | 24.4 |

A last frame's place depends on the length. So hold it with a Frame guide after this node, not with Encode video prompt.

**Playing in the native app** (the app's `src/clip.rs`). A video plays in the image viewer, over and over, with a button
to stop it, its time, a bar to move through it, and its volume (kept). One thread decodes the pictures, up to six
ahead; another decodes the sound. The sound device's clock says which picture to show. With no sound, or no device, the
computer's clock does. After a move the clock waits for the first picture. The app reads MP4 files with the engine's
own reader (`protocol/src/mp4.rs`).

It plays H.264 at 8 bits with AAC sound, which is what Save video makes. HDR, H.265 and other formats open in the
system's player, and the status line says why. **Preferences > Interface > Videos** sends every video there.

| | Result |
| --- | --- |
| Pictures, 10 videos | the same bytes as a common decoder's |
| Decoding 1280 × 704 | 73–86 pictures a second on one thread, 270–307 on four |
| Decoding a hard 1080p clip | 14 on one thread, 54 on four |
| Sound against picture, as recorded from the screen and the device | 10 to 54 ms ahead |
| Going back to the start | 50 ms |

## Not settled

- **LTX and still images.** A first frame moves well without it (a dog trotting out of the picture, one try). Its
  published workflow compresses the first frame as video at a low quality before encoding it. NVENC would need a decoder
  beside it to do the same. Measure what leaving it out does, and whether JPEG does as well.

## Decisions

1. **The AAC encoder.** `oxideav-aac` 0.2.0 (MIT, pure Rust, first published 2026-04). Measured as noise against what
   the ear masks, on 24 s of synthetic sound at 256 kb/s: better than a common encoder on instruments, level on noise,
   worse on sharp clicks. It passed a listening test. It needs Rust 1.95, so the engine pins its compiler. `fdk-aac`
   and `ferrite-aac` are out: the FDK licence is generally held to be incompatible with the GPL.
2. **Playing in the native app.** `cpal` for sound, `oxideav-h264` for the pictures and `symphonia` for AAC, all chosen
   once the rest worked. The system's player stays as a preference, and for what these don't play.
3. **LTX-2.5's download,** 39.7 GB for the int8 set the published workflows use. Done.
