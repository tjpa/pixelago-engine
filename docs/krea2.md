# Krea 2

Plan drafted 2026-12-03.

## What it is

Krea 2 Turbo is a text-to-image model: a single-stream diffusion transformer with its own text adapter, conditioned on a
Qwen3-VL 4B language model, decoding through the Wan 2.1 VAE. Its template runs it with Euler, the simple schedule, 8
steps, CFG 1 (no negative prompt), at 1024 × 1024.

| Part | What it is | Files here |
| --- | --- | --- |
| Text encoder | Qwen3-VL 4B's language half (36 layers, 2560 wide). Krea 2 takes the hidden states after 12 of its layers (2, 5, 8, … 35), not one | `qwen3vl_4b_bf16` (8.9 GB), `qwen3vl_4b_fp8_scaled` (5.2 GB) |
| Diffusion model | 28 blocks, 6144 wide, 48 query and 12 key/value heads, a sigmoid gate on attention, SwiGLU, one shared modulation (AdaLN-single), RoPE over three axes. Before them a text adapter: 2 blocks across the 12 layers of each token, a learned mix of the 12, 2 more blocks across the tokens | `krea2_turbo_bf16` (26.3 GB), `krea2_turbo_nvfp4` (7.7 GB, no input scales) |
| VAE | The Wan 2.1 VAE, 16 latent channels, 8× down. It is a video VAE; for one picture its 3D convolutions reduce to 2D ones | `qwen_image_vae` (also Qwen-Image's) |

The model is also published in fp8 and int8 convrot, which this folder does not have.

## Steps

1. **The recordings**: the 12 tapped text encoder layers
   and the conditioning, every diffusion call's input and output, each step's latent and the decoded picture, at the
   template's settings, for two prompts.
2. **The text encoder.** The generic Qwen3 encoder runs Qwen3-VL already (MiniMax-H3's 32B). Krea 2 needs its settings,
   the 12 taps stacked, and the model's prompt template with its prefix cut off. Recognition: Qwen3-VL 4B moves from
   "known, not run" to Krea 2's text encoder, in both its layouts.
   - Check: each tapped layer against the recording, as the Qwen3 encoder is checked now.
3. **The diffusion model** (`models/krea2`), every linear through the shared linear, so it reads bf16, fp8, int8
   convrot and NVFP4 from the start. The bf16 file is larger than what is left of the GPU beside the encoder, so it
   streams, as MiniMax-H3's bf16 does.
   - Check: each call against the recording; then 8 steps against the recorded latents.
4. **The Wan 2.1 VAE decoder,** for one picture. It is new work, and it also serves Qwen-Image later.
   - Check: the decoded picture against the recording's, from the recorded latent.
5. **Pixelago's nodes:** the Krea 2 family on the generic nodes (Load diffusion model, Load text encoder, Load VAE,
   Encode text, Empty latent, Sample, Decode), the sampler's schedule (shift 1.15), a template workflow, the preview's
   colour factors.
   - Check: the template picture against the recorded one at the same seed, and its time against the benchmark's.
6. **Later, not in this plan:** LoRAs (the folder has one), image edit and the style reference, fused kernels for speed.

## Done 2026-12-03

All five steps. Against the recordings (the template's martini prompt, seed 42):

| Part | Check | Result |
| --- | --- | --- |
| Text encoder | each of the 12 tapped layers, bf16 file | within 0.23 %, tokens identical, 66 ms |
| Diffusion model | the first block on the recorded inputs, against an f32 benchmark run | 0.48 % (the benchmark's own bf16 run: 1.53 %) |
| | a call, against the bf16 recording | about 5 % (int8 and bf16 alike: the recording's bf16 rounding over 28 blocks) |
| VAE | the recorded final latent decoded, against an f32 decode | 67.5 dB, 170 ms at 1024 x 1024 |

The whole pipeline, picture against picture (8-bit PSNR):

| Pictures | dB |
| --- | --- |
| ours int8 against the benchmark's int8 | 15.5 |
| ours bf16 against the benchmark's bf16 | 16.8 |
| the benchmark's int8 against its own bf16 | 16.3 |
| ours int8 against ours bf16 | 17.8 |

Ours differ from the benchmark's by about as much as the benchmark's two formats differ from each other: eight Turbo
steps from noise to ink doodles are sensitive to any rounding. The pictures are the same composition.

Time (RTX 5090, 1024 x 1024, 8 steps): int8 3.4 s warm (sampling 3.2 s: 400 ms a call), 4.9 s cold; bf16 15 s (the
model streams). The template is the int8 file with the bf16 text encoder and qwen_image_vae.

**Fused int8 blocks (2026-12-03, later):** a block whose linears are all int8 convrot runs fused (kernels/krea2_i8.cu,
with Z-Image's zi8_qk and zi8_swiq): one normed, modulated, rotated and quantized input for q, k, v and the gate; the
heads straight from the int32 products; the gate, the residuals and the MLP's SwiGLU each fused with the next product's
rotation and quantization. Attention also takes its fast kernel now (every format). A call 400 ms -> 258 ms; the
template 3.4 s -> 2.4 s warm (sampling 3.2 -> 2.2 s; the benchmark's, the same file on the same GPU: 2.46 s). The first
block's output is 0.1 % from the unfused path's, both 0.48 % from the f32 benchmark run; over 28 blocks that grows as
any rounding does, and the calls' errors against the recording come out the same either way (lower on some calls, higher
on others, over two prompts). The picture: 15.4 dB from the benchmark's int8 (unfused 15.5).

**LoRAs (2026-12-03, later):** the LoRA node takes Krea 2's in both naming schemes, the checkpoint's own
(`diffusion_model.blocks.N.attn.wq`) and diffusers' (`transformer.transformer_blocks.N.attn.to_q`, `ff.*`, and the small
layers those also patch: `img_in`, the time and text MLPs, `time_mod_proj`, the projector, `final_layer`). Checked with
darkbrush at 0.8 on the int8 file, against a benchmark run with the same LoRA: the first call 4.6 % merged into bf16,
5.1 % kept int8, where the LoRA itself moves that call 60 %. The template's picture: 15.0 dB from the benchmark's merged
into bf16, 15.4 dB kept int8. Merged into bf16 the model is 26 GB and streams on a 32 GB card (sampling 6.6 s); kept
int8 it keeps the fused path (2.25 s). So the LoRA node keeps the model's format (for every family, since 2026-12-04).

Not yet: image edit and the style reference, fused NVFP4 blocks (that file has no input scales), and fetching the files
from the missing-models window (Z-Image and Klein are not listed there either).

## Plan: the style reference (drafted 2026-12-03)

The workflow ("Image Style Reference (Krea-2 Turbo)"): the `krea2_style_reference` LoRA at 1.0; one to three pictures
and a prompt through an edit text encode; the reference latents appended to the model's sequence (modulated as at
timestep 0); CFG 1, euler, simple, 8 steps. The pictures reach the model two ways, and both are new to the engine:

- **Seen by the text encoder.** Each picture, scaled to about 384 x 384, goes through Qwen3-VL 4B's vision tower (24
  blocks, 1024 wide, 16 x 16 patches, two frames a patch); its tokens take the place of `<|image_pad|>` in "Picture 1:
  ...", and three deepstack mergers add the tower's layers 5, 11 and 17 into the language model's first three layers at
  those tokens. The positions become three-axis (Qwen3-VL's interleaved MRoPE), which text alone never needed. The
  template is the edit one ("Describe the key features of the input image ...").
- **As reference latents.** Each picture, scaled to about 1024 x 1024, is encoded by the Wan 2.1 VAE (its encoder: only
  the decoder runs today) and appended to the model's sequence after the image tokens, at RoPE index 1, 2, 3, modulated
  as at timestep 0.

Steps, each checked against recordings:

1. Record the workflow (one and two pictures).
2. The Wan 2.1 VAE's encoder, for one picture.
3. The vision tower and the deepstack mergers; the three-axis positions in the text encoder.
4. Reference latents in the model (modulated as at timestep 0), in the fused and unfused paths.
5. An Encode edit node for Krea 2 (text encoder, VAE, prompt, up to three pictures) and a template.

The vision tower is the largest part. It also serves any later Qwen3-VL model that looks at pictures (Qwen-Image 2.1,
Ideogram 4), and the identity-edit LoRA in the models folder likely takes the same path.

**Done 2026-12-03.** Against the recordings (a fox in a snowy forest, the doodled martini as the style; with one picture
and with two):

| Part | Result |
| --- | --- |
| The pictures' scaling (about 384 x 384 and 1024 x 1024) and patches | exact |
| The Wan 2.1 VAE's encoder | 0.55 % from the recorded latent (encoded in bf16) |
| The vision tower's tokens | 0.29 % from the tower run in F32; the benchmark's own run is 1.6 % from that |
| The conditioning with pictures | 0.43 % given the recorded tower output; 2.1 % (one picture) and 3.2 % (two) with ours |
| The model with reference latents, a call | 4.8 % (one) and 9.2 % (two) on the first, 0.7 % on the last: as text alone |
| The picture | 16.1 dB from the recorded one, the same scene and style |

The tower multiplies in F32 (its weights widened, about 1.6 GB): rounding its rows to bf16 put the tokens 1.7 % from the
F32 tower. It is loaded with the text encoder the first time an Encode edit needs it. Sampling with one picture takes
5.5 s (its latent doubles the model's sequence); text alone is unchanged, and so are the other families' template
pictures (pixel-identical).

The schedule's shift follows the image's size with style pictures, as the style workflow sets it (max 1.15 and base 0.5:
1.15 at 1024 x 1024, 0.85 at 768 x 768); the text-to-image templates keep the model's own 1.15 at every size, and so
does the engine without them. At 768 x 768 the picture is 25.0 dB from the recorded one (24.6 with the fixed shift).
Empty latent with a picture wired takes its shape at about 1 MP; a reference latent of odd sides is padded to whole
patches (circularly).

## Krea 2's text encoder in F32

Krea 2's text encoder multiplies a bf16 file's linears in F32 (the weight widened, the input as it is): text alone 0.053
% from the recording (rounding the input to bf16 first gave 0.23 %), 102 ms an encode (was 66). The other families'
encoders are unchanged.

Supported: text to image, LoRAs and the style reference. LoRAs that need a third-party node pack's own way of reading
pictures (as the Krea 2 Identity Edit does) are not.

## Rules

- A part is done when it matches the recording within the precision of its format; the whole pipeline when its
  picture is as close to the recorded one as the other families' are.
- Nothing that runs today changes: every template picture stays as it is.

## NVFP4: the published file and our own conversion (2026-12-04)

The published `krea2_turbo_nvfp4` has no input scales, and its header's `_quantization_metadata` chooses each layer's
product: a block's wq, wk, wv and MLP gate and up run on the FP4 tensor cores, each input's scale worked out from its
largest value (max |x| / (6 x 448)) for every product; its attention gate, wo and MLP down (inputs after a gate or a
nonlinearity: outliers FP4 handles badly) are marked `full_precision_matrix_mult`, their weights expanded and multiplied
in bf16. The engine now reads a layer's settings from its `comfy_quant` tag or the header alike and does the same (an
fp8 layer tagged with no input scale too, as Ideogram 4's file has them); before, it expanded every layer of that file.
Our own NVFP4 files (calibrated on six prompts, rounded to nearest or by GPTQ) carry
input scales and quantize all eight of a block's linears.

Against the benchmark's bf16 run of the eight eval prompts (seed 42), through the engine on an RTX 5090 at 1024 x 1024:

| File | Size | Call error (mean / max) | ms a call | Template warm | dB | LPIPS |
| --- | --- | --- | --- | --- | --- | --- |
| bf16 (the floor: the engine against the benchmark, same weights) | 26.3 GB | 4.3 % / 10 % | 615 | 6.5 s | 25.2 | 0.109 |
| int8 convrot (the published file; fused) | 13.5 GB | 4.8 % / 12 % | 269 | 2.4 s | 24.1 | 0.129 |
| NVFP4, published (5 of 8 linears in FP4, as its header chooses) | 7.7 GB | 15.3 % / 45 % | 421 | 3.6 s | 19.5 | 0.233 |
| NVFP4, ours, rounded to nearest (all 8) | 8.3 GB | 16.2 % / 42 % | 233 | 2.1 s | 19.1 | 0.251 |
| NVFP4, ours, GPTQ (all 8) | 8.3 GB | 16.4 % / 39 % | 236 | 2.1 s | 19.4 | 0.246 |
| NVFP4, ours, GPTQ, the published file's split (5 of 8 in FP4) | 8.3 GB | 13.8 % / 33 % | 402 | 3.4 s | 19.5 | 0.233 |

(Before following the file's choices the engine ran the published file at 667 ms a call, every layer expanded; with
every layer's input scale worked out, 254 ms, LPIPS 0.248.) Every NVFP4 file is about twice int8's distance from the
bf16 pictures; the published file's mix of FP4 and full-precision layers is a little nearer than all-FP4, and slower.
The engine's run of the published file against the benchmark's run of it: the portrait 32.1 dB; the bakery's composition
tips one way in one and the other in the other (each is as near its bf16 picture as FP4 leaves it). Ours are 8.3 GB
because they keep the model's F32 norms and modulation as they are.

The last row is our GPTQ file with the published file's split: the same weights, the attention gate, wo and MLP down
marked `full_precision_matrix_mult` (convert `--full-precision '\.(attn\.(gate|wo)|mlp\.down)$'`). Their inputs left
unquantized take the calls' error from 16.4 % to 13.8 %, the lowest of the NVFP4 files, but the pictures only come to
the published file's (19.5 dB, LPIPS 0.233) and a call is 70 % slower. The FP4 weights themselves cost most of the
distance: int8 stays the better file for a card that holds it.
