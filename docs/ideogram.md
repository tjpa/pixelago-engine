# Ideogram 4.6

Done 2026-12-09.

## What it is

Ideogram 4.6 dev makes images from a prompt and edits images by instruction. It is strong at lettering. Its
template runs Euler with the model's own `ideogram` schedule for 12 steps, at CFG 1 (no negative prompt).

| Part | What it is | Files |
| --- | --- | --- |
| Text encoder | Qwen3-VL 8B's language half, the same file as Qwen-Image 2.1's. Ideogram takes the hidden states after 13 of its 36 layers (0, 3, … 33, 35), interleaved per unit | `qwen3vl_8b_int8_convrot` (9.4 GB), `qwen3vl_8b_fp8_scaled` (10.6 GB) |
| Diffusion model | 34 blocks, 4608 wide, 18 heads of 256, a SwiGLU MLP of 12288, AdaLN through a 512-wide projection, a tanh gate and a second RMSNorm on each residual, RoPE over three axes (theta 5e6). The sequence is [text, references, image] with no mask | `ideogram_4.6_bf16` (18.6 GB, fused q/k/v), `ideogram_4.6_int8_convrot_gptq` (9.9 GB). Both the release's split q/k/v layout and the fused one load |
| VAE | FLUX.2's VAE: the full `flux2-vae` (the templates'), or `flux2-vae_small` (`full_encoder_small_decoder`), whose encoder and latent statistics are the same and whose decoder is narrower (384 wide against 512). The model takes its latent in its own normalization: the release VAE's batch-norm statistics, which the engine maps to and from FLUX.2's per channel | |

Its pieces in the engine:

- **The schedule** `ideogram` is the model's own logit-normal in time. Its mean is shifted by the log of the image's
  size: 1.25 + 0.25 ln(pixels / 512²), with std 2.25, clamped to log-SNR [-15, 18]. The last sigma is about 5.5e-4,
  not 0.
- **Encode text** wraps the prompt in the model's chat template; the assistant turn is opened only when there are no
  images. It allows at most 2048 tokens.
- **Encode edit** takes up to three images. Each is resized to multiples of 32 (lanczos, at most 4096 × 4096) and
  encoded by the VAE. They enter the sequence as 4 × 4 latent patches, at most 20480 tokens in all, each grid placed
  after the text. **Empty latent** wired to an image takes its size as Encode edit does (multiples of 32, at most
  4096 × 4096), so an edit is made at the image's own detail (until 2026-12-10 it was scaled to about 1 MP).
- **Attention** heads of 256 run in their own kernel (`attn256_kernel.cu`): K and V converted to FP16 once a call, tiles
  of 32 keys streamed in double-buffered, the scores computed once for all 256 output columns. The Attention node's
  int8 choices run S = Q K^T in int8 (`attn_h256_i8`; P V stays FP16); the default stays FP16 (see below).

## Checks

These are against recordings of the authors' model in f32, 1024 × 1024,
12 steps:

| Part | Check | Result |
| --- | --- | --- |
| Schedule | 12 steps at 1 MP, against the recorded times | within 1e-7 |
| Text encoder | the 13 taps' conditioning | fp8 file 0.47 %, int8 file 2.4 %; tokens identical |
| Diffusion model, bf16 | each call, 8 eval prompts (96 calls) | mean 0.50 %; 0.84 s a call (streamed from the host) |
| Diffusion model, with a reference | each call of an edit recording | 0.3-1.4 % |
| Diffusion model, int8 GPTQ | the same 96 calls | mean 1.67 %; 0.56 s a call |

The int8 text encoder moves the template's image only in details (mean pixel difference 5 / 255, the same
composition), so the templates use it.

## The int8 file and the √2 bar

The authors' bf16 model is 1.58 % per call from their f32 model over the 96 eval calls, so the bar is 2.24 %. The int8
convrot files were scored with their weights quantized and
their activations in float:

| File | Mean error a call |
| --- | --- |
| rounded to nearest | 1.28 % |
| GPTQ, calibrated on 6 prompts (seed 7, none of the eval prompts) | 0.94 % |
| GPTQ, through the engine (activations int8 too) | 1.67 % |

The shipped file is the GPTQ one. Through the engine it is under the bar and close to the authors' own bf16 model.

## The published int8 file

The authors also publish an int8 convrot file (`ideogram_4.6_int8_convrot`, 9.6 GB), rounded without calibration. It
also quantizes each block's AdaLN modulation, and asks for int8 attention in 27 of the 34 blocks (all but 22-24 and
29-32). The engine reads the file but not that request: its attention stays exact everywhere. On the same 96 eval
calls:

| File | Scorer (activations in float) | Through the engine |
| --- | --- | --- |
| ours, GPTQ | 0.94 % | 1.67 % |
| published | 1.67 % (worse than ours on all 96 calls) | 2.18 % |

Both pass the 2.24 % bar; the published one only just, before any int8 attention.

The 8 eval prompts end to end from the recorded noise (`examples/ideogram_sample_check.rs`: 12 Euler steps, the
engine's VAE), each image against the authors' f32 one. The authors' own bf16 pipeline is the bar for images:

| Images | dB | LPIPS | DreamSim |
| --- | --- | --- | --- |
| the f32 latent through the engine's VAE (the decoder alone) | 39.7 | 0.006 | 0.0004 |
| the authors' bf16 pipeline | 31.0 | 0.037 | 0.0065 |
| the engine, bf16 file | 32.4 | 0.028 | 0.0038 |
| the engine, ours (int8 GPTQ) | 28.5 | 0.041 | 0.0058 |
| the engine, published int8 | 26.0 | 0.070 | 0.0129 |

Ours is about as far from the f32 images as the authors' bf16 pipeline: slightly further by LPIPS (1.1 times),
slightly closer by DreamSim. The published file is about twice as far by both. Its images are as good, but they
drift further from the f32 ones: on the poster the paper's colour changes, and at the lighthouse a building changes.

## Speed and memory

The two templates on both machines (the int8 text encoder), seconds. Warm is a second run with the models loaded;
cold is the first run, its loading included. On the 5090's machine the page cache hides most disk
reads.

| File | RTX 5090: text to image, warm | 5090: edit, warm | RTX 4070 12 GB / 16 GB RAM: text to image, warm (cold) | 4070: edit, warm (cold) |
| --- | --- | --- | --- | --- |
| ours int8 GPTQ (9.9 GB) | 3.6 | 4.4 | 12.2 (48); a new prompt 13.2 | 16.0 (50); a new prompt 17.8 |
| published int8 (9.6 GB) | 3.5 | 4.4 | 13.6 (48) | 17.8 (49) |
| bf16 (18.6 GB) | 5.9 | 7.5 | 181 (214) | 234 (275) |

Text to image is 832 x 1216, 12 steps; the edit is 1024 x 1024 with one 1024 x 1024 reference. On the 5090 the model
and the text encoder both stay on the GPU (17 GB). On the 4070 the int8 model stays on the GPU between jobs while the
prompt stays (10 GB with the VAE; per-step budgets, docs/partial-residency.md): a step is 0.85 s for text to image,
1.16 s for the edit, whose sequence carries the reference too, and Decode tiles beside it (1.9 s in tiles of 512
pixels with the small VAE; 2.2 s in tiles of 256 with the full one, whose wider decoder the templates now use: 12.4 s
for text to image, 16.9 s for the edit). When the prompt changes every job, the text encoder stays on the GPU and the model streams from pinned host
memory: 16 GB of RAM cannot hold copies of both, and the one evicted would be read from disk every job. The published int8 and bf16 rows were
measured before that, with the int8 model streamed from pinned host memory every step. The bf16 file is larger than
the host's memory, so it streams from disk every step. Use it only on large cards. The edit's time includes Preserve
unchanged (0.24 s). (4070 times measured 2026-12-11.)

**Faster (2026-12-10):** a call of the int8 file at 1024 x 1024 went from 390 to 278 ms on the 5090, with the same
results (the 96 eval calls' errors unchanged, 1.67 % and bf16's 0.50 %):

| Part | Before | After |
| --- | --- | --- |
| attention, 34 blocks | 166 ms (two kernels a head, each recomputing the scores, from F32 inputs) | about 72 ms (`attn_h256`) |
| w2's SwiGLU input | 3 passes over the 4150 x 12288 rows and a global scratch row | one pass in shared memory (`moss_rq_swiglu`), 26 ms less |

What is left a call: the linears about 150 ms (near the card's int8 rate), attention about 72 ms, the norms, heads and
the layers outside the blocks about 55 ms.

## int8 attention (2026-12-10)

`attn_h256_i8`: Q and K rotated by the 256-point Hadamard matrix (K smoothed first) and quantized with a scale a row,
S on int8 tensor cores, P V in FP16 as before. 18 heads x 4352 rows: 1.69 ms against 2.12 (`examples/attn_bench.rs`).

| bakery, 12 calls | FP16 attention | int8 Q K |
| --- | --- | --- |
| bf16 file, per-call error | 0.54 % | 0.76 % |
| GPTQ file, per-call error | 1.76 % | 1.84 % |
| GPTQ file, a call | 265 ms | 248 ms |

The per-call error stays inside the 2.24 % bar, but the images do not stay inside theirs (the 8 eval prompts, as
above):

| Images | dB | LPIPS | DreamSim |
| --- | --- | --- | --- |
| the authors' bf16 pipeline (the bar) | 31.0 | 0.037 | 0.0065 |
| GPTQ, FP16 attention | 28.5 | 0.041 | 0.0058 |
| GPTQ, int8 Q K | 27.8 | 0.051 | 0.0084 |

Five prompts barely move; the lighthouse's cliff grows a large rock, the poster loses the banner behind its title.
For about 0.2 s an image, the default stays FP16; int8 is the Attention node's choice.

## Magic prompt (2026-12-10)

The Magic prompt node turns a short request into the structured caption the model was trained on, with Ideogram's
magic-prompt LoRA (`loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, rank 128, 840 MB) on the
text encoder itself, so no second language model is loaded.

- **Text to image** asks twice, each with its own system prompt: first a brief (the request rewritten for the aspect
  ratio, from the wired latent's size, or `auto`), then the caption from the brief. The caption loses its aspect ratio
  and its elements' boxes, and its elements' keys are put in order (type, bbox, text, desc, color palette).
- **An edit** asks once, with up to three reference images (shrunk to at most 1024 on the long side) and each one's
  aspect ratio; the answer is an instruction caption (what changes and what stays).
- Sampling: temperature 0.7, top-k 20, top-p 0.8, the node's seed for each generation.
- The LoRA is not merged: each patched linear adds x·Aᵀ·Bᵀ·0.25 beside the int8 weight, so the encoder stays as it is
  for encoding and the LoRA costs 840 MB, not a second 9 GB copy. It is loaded for the node and freed after.
- Generation keeps a bf16 KV cache (about 0.15 MB a token), made for the prompt and the most tokens an answer may
  take: 8192 by default, about 1.4 GB with a 1000-token prompt. A step reads only the rows written, so the limit costs
  memory, not time (the 4070's magic prompt 40.3 to 41.6 s at 8192, 41.2 to 41.4 s at 2048). The prompt is
  prefilled with the encoder's own path; each step after it runs the new token, and up to three
  drafted from the text so far, through one int8 GEMV per linear.
- Speed on the 5090: about 106 tokens/s without the LoRA, 89 with it. The poster template's two answers take about
  17 s; the night-bakery edit's about 5 s.
- Check (`examples/magic_prompt_check.rs`, greedy, against the same LoRA in bf16 elsewhere): the first 98 characters
  agree; they split at a near-tie (" just" 26.58 against " at" 26.53 in the logits), as int8 weights may.

Templates in the frontend: "Text to image, magic prompt" and "Edit an image, magic prompt".

On the RTX 4070 (12 GB, 16 GB of RAM), the int8 GPTQ file and the int8 text encoder, seconds warm (cold), measured
2026-12-11 (the warm run a new seed, so the magic prompt runs again):

| Template | Magic prompt | The image | All |
| --- | --- | --- | --- |
| Text to image, magic prompt (832 x 1216) | 27 | 16 | 43 (75) |
| Edit an image, magic prompt (1024 x 1024) | 15 | 19 | 33 (65) |

Its peak use is 11.9 GB of the card and 10.6 GB of RAM. Two things make the edit fit there:

- The images go through a vision tower loaded for them and freed before the generation (the encoder's own, if it
  has one loaded). An encoder kept a tower it loaded (on a card with less than 16 GB for models it now lets go of it
  after the node), 2.3 GB on the GPU, which left the encode after it no room
  beside the encoder and the VAE: they streamed, the encoder's 9.3 GB host copy pushed the diffusion model out of RAM,
  and sampling read it from disk (145 s instead of 17).
- When the head and the LoRA find no room beside a resident encoder, the encoder streams for the generation and is made
  resident again after the node.

## LoRAs (2026-12-10)

The LoRA node (Lora·Ideogram 4.6) applies a LoRA beside the model's linears instead of merging it: each patched
linear's output gains x·Aᵀ·Bᵀ times the LoRA's scale (A and B in bf16, the products summed in F32, the second added
into the output as cuBLAS computes it). The file's weights stay as they are, an int8 file's GPTQ rounding included,
and the LoRA costs its own size on the GPU (212 MB at rank 32). A merge would have needed a second 9.6 GB copy of the
model in RAM, and re-rounding the merged weights to int8 would have lost the calibration. LoRAs stack.

It reads the names of the fused layout (`diffusion_model.layers.<i>.attention.qkv`, `.o`, `feed_forward.w1`/`w2`/`w3`,
`adaln_modulation`, and the small linears) and diffusers' attention names (`to_q`, `to_k`, `to_v`: rows of qkv;
`to_out.0`), as `lora_A`/`lora_B` or `lora_down`/`lora_up` with an optional `.alpha` (scale alpha / rank, else 1). A
model with q, k and v apart takes its rows of a fused LoRA. LoKr files are not read.

Checked against the authors' model in f32 with the LoRA applied in f32,
on the bakery edit's first 4 calls. The control row is the engine without the LoRA against the LoRA reference:

| File | Without LoRA | + 3dhardware (0.8) | + 4-step turbo | Control |
| --- | --- | --- | --- | --- |
| bf16 | 0.32–0.42 % | 0.27–0.30 % | 0.31–0.40 % | 18–28 % |
| int8 GPTQ | 1.17–1.38 % | 1.04–1.15 % | 1.12–1.40 % | 18–28 % |

Cost, warm sampling with and without a rank-32 LoRA:

| | RTX 5090 | RTX 4070 |
| --- | --- | --- |
| Edit, 12 steps, 1024 x 1024 | 4.4 s to 5.3 s | 16.1 s to 18.9 s |
| Text to image, 4 steps, 832 x 1216 | 1.17 s to 1.41 s | 4.2 s to 5.1 s |

Most of the cost is the B products reading and writing each linear's whole output. Parked and streamed with the
blocks instead of held on the GPU, the A and B weights cost 0.7 s more a step on the 4070: a block's dozen small
fetches from the weight store take about 1.7 ms each, whatever their size.

## Preserving unchanged areas after an edit (2026-12-10)

An edit drifts where it was not asked to change anything: colours shift a little, detail softens, and a model may
nudge the framing. Over repeated edits this builds up. Preserve unchanged (`src/unchanged.rs`, any family's
node) puts the pixels an edit did not change back from the image edited. The two edit templates end with it.

- The difference between the edit and the image, the mean over RGB on 0..255, is blurred (Gaussian, sigma 8
  pixels, the image reflected past its edges). A pixel counts as changed from 15. An optional mask always counts as
  changed.
- Each pixel's exact distance to the changed areas gives the edit's share: a smoothstep from 1 at the changed areas
  to 0 at 60 pixels.
- With shade match, the edit's colours are shifted in CIELAB by its mean difference from the image in the 60-pixel
  band around the changed areas (when there are more than 50 such pixels), so the edit meets the restored pixels
  without an edge.
- An edit within 64 pixels a side of the image's shape at some scale is first scaled back to the image's size
  (bicubic). Edit models round an image's sides to multiples of 16 to 64 or scale it to about a megapixel, keeping
  its shape. An edit of another shape passes through unchanged.

Checked against the authors' snapback, run on the same decoded edits:

| Edit | Image | Edit decoded at | Off by more than 1/255 | Pixels kept from the image |
| --- | --- | --- | --- | --- |
| A red umbrella by the door | 1024 x 1024 | 1024 x 1024 | none | 97.4 % |
| A straw hat on the man | 1456 x 816 | 1360 x 752 | none | 86.7 % |

The hat's edit was made at about 1 MP then (Empty latent's size before it kept the image's), and was compared after
scaling it to the image's size the same way on both sides; the authors' node only scales an edit at the image's size
rounded down to multiples of 32. Made at the image's size (1440 x 800), the same edit matches the authors' node,
scaling included, to 1/255. The node takes 34 ms at 1 megapixel and 71 ms
at 1.2 megapixels, on the CPU.

## Large edits on a small machine (2026-12-11)

An edit at the image's own size of 2048 x 2048 is 20,502 tokens (16,384 image, 4,096 reference). On the RTX 4070
(12 GB, 16 GB of RAM) its nodes need, beside the models' weights (`PIXELAGO_NEED_LOG` logs each node's): Encode edit
11.1 GB (the VAE encoding the whole image at once), Decode 9.4 GB, Sample 7.7 to 8.7 GB. The diffusion model
streams. A step is 8.3 s of compute, attention 5.2 s of it.

The text encoder, sent off the GPU when Encode edit found it full, kept a 9.4 GB copy in host memory, which left no
room for the diffusion model's: 9 GB of it was read from disk at every step. A text encoder in host memory whose last
use in the job is past is now released when host memory cannot hold it beside the models the rest of the job streams
(the prompts it encoded stay cached). One still on the GPU is kept, as before.

| 12 steps, RTX 4070 | Before | Released |
| --- | --- | --- |
| 2048 x 2048 edit, Sample (warm) | 164 to 171 s | 104 to 105 s |
| 1024 x 1024 edit, Sample (warm) | 16.1 s | 16.4 s (text encoder kept on the GPU) |

## Not done

- A LoRA's B product fused into the int8 product's output stage, which would remove most of the LoRA's cost.
- LoKr and LoHa files.
- int8 attention by default: it moves the images past the bar (above). Keeping it out of the most sensitive blocks,
  as the published file does, is untried.
- On a 12 GB card, Decode tiles beside the resident model: 1.9 s at 832 x 1216 in tiles of 512 pixels, where a whole
  pass takes 0.67 s and needs about 350 MB more than is free. Holding the model in part for the decode would give the
  whole pass (and take back Klein's text to image, 0.2 s slower on the 4070 for the same reason).
- The int8 linears on Ada: about 550 ms of an 838 ms call at 832 x 1216 on the 4070, about 40 % more than CUTLASS
  int8 kernels take for the same products (393 ms).
- A new prompt every job on 16 GB of RAM: the text encoder stays on the GPU and the model streams (13.2 s against
  12.2 s with the prompt kept), because host memory holds a copy of only one of them. Evicting one weight at a time
  as the other's copies free would let them trade places in host memory.
- 2048 x 2048 on the 4070: the first run runs out of memory in Sample and recovers by streaming the model; a graph
  not yet measured could be planned from its size instead. Its warm run is 1 s slower than before the per-step
  budgets (77.8 s against 76.8), not yet explained. The tiled decode's estimate is 7 % under in tiles of 48 cells at
  that size.
