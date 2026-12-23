# One linear layer for every format

Planned and done 2026-12-03. "Why" and the steps are the plan as it was; each step says what came of it.

## Why

When this was planned, the engine read four weight formats through one shared linear layer (`src/models/linear.rs`): bf16, fp8, int8
convrot and NVFP4. Z-Image, FLUX.2 Klein and the Qwen3 text encoder used it, so they read all four, mixed layer by
layer. MiniMax-H3 and MOSS-Image did not. Their products sat inside larger kernels that also did the rotation,
quantisation, norms, RoPE and SwiGLU around them. Those kernels are fast, but they took int8 convrot only, so a
MiniMax-H3 file in any other format had nowhere to go.

A kernel library can fuse per format, not per model. Each weight format implements one operation, "a linear with an
optional step before it", and model code never names a format:
- where a fused kernel exists for that format and step, it runs;
- otherwise the step runs on its own, then the plain product.

This plan gives the engine that shape. The work then splits into two tracks:
- **Formats:** written once, read by every model;
- **Models:** each architecture written once, in every format.

## Steps

1. **The input step in the shared linear.** `Linear::mm_step(x, step)`, where the step comes before the product:
   SwiGLU first (the Qwen3 text encoder's MLP). A norm shared by several linears (q, k and v) comes with step 2, where
   MiniMax-H3's fused int8 kernels need it. int8 convrot fuses SwiGLU with its input's
   quantisation; the other formats run the step on its own. The layer also reads AWQ's per-input-channel scale (`pre_quant_scale`), which multiplies the input
   before the product, in every format. The accessors that fused model code uses (`int8`, `fp4`) refuse a linear
   with such a scale, so that code falls back to the shared path instead of skipping the scale.
   - Check: Z-Image, Klein and the Qwen3 text encoder give unchanged pictures and conditioning.
2. **MiniMax-H3's text encoder on the shared layer.** Its language model is Qwen3's architecture, so the generic
   Qwen3 text encoder runs it with MiniMax's settings: 50 layers, RoPE base 5,000,000, output after layer 50. Its int8
   fused kernels become the int8 format's fused steps.
   - Check: the int8 file gives the same conditioning at the same speed.
   - Then the NVFP4 file is read and measured against the bar with our conversion tools (not published).

   **Done 2026-12-03.** An all-int8-convrot file keeps the fused kernels (its release check bit for bit as before);
   any other format runs on the shared path. The int8 kernels themselves have not moved yet: they move with step 3,
   where the model's fused kernels need the same shape.

   Text encoder alone, 8 eval prompts against the authors' model's f32 output:

   | Path | Error | One encode |
   | --- | --- | --- |
   | int8, fused | 1.46 % | 26 ms |
   | int8, shared | 1.45 % (0.16 % from fused) | 26 ms |
   | NVFP4 AWQ, shared | 1.22 % | 127 ms (each weight expanded to bf16) |
   | authors' bf16 | 1.25 % | |

   Whole pipeline, the 24 pictures of the int8 release (the shipping int8 model and VAE):

   | Text encoder | Per-call error | LPIPS | dB |
   | --- | --- | --- | --- |
   | int8 | 2.14 % | 0.113 | 22.39 |
   | NVFP4 AWQ | 3.54 % | 0.171 | 20.16 |
   | authors' bf16 model | 2.67 % (bar 3.77 %) | 0.135 | 21.63 |

   The NVFP4 file passes the per-call bar but fails the picture gate, so it runs but is not recommended. Its text
   encoder error is the lowest, yet the pictures are worse: relative L2 over the whole hidden state is dominated by a
   few very large channels, and says little about the ones the model reads. Judge a text encoder by the pipeline.
3. **MiniMax-H3's model, then MOSS-Image's,** the same way, each with a picture check and a speed check: the int8
   times must hold.

   **MiniMax-H3's model: done 2026-12-03.** Its fused kernels (nq, qkv, rnq, sq, res) take a last `f32` parameter:
   for linears in another format they read the products as F32 and write the rows for the next product in F32,
   unrotated, and the shared linear makes the products. The kernels' norms, modulation, RoPE and residuals are the
   same code either way. An all-int8 file runs as before: its release check bit for bit as stored, 2.86 s of
   sampling against 2.97 s.

   On the fox prompt (seed 42), against an f32 run of the authors' model, with the int8 text encoder and the f16 VAE:

   | Model file | Size | Per-call error | Picture | Sampling |
   | --- | --- | --- | --- | --- |
   | int8 GPTQ (shipping) | 21.0 GB | 1.73 % | 29.9 dB | 3.0 s |
   | bf16 | 40.2 GB | 1.33 % | 25.7 dB | 8.2 s (streamed: larger than the GPU) |
   | NVFP4, rounded to nearest, input scales on the 6 calibration prompts | 12.5 GB | 13.9 % | 13.5 dB | 2.4 s |
   | the same NVFP4 weights, bf16 activations | 12.5 GB | 10.0 % | 16.0 dB | 6.2 s |
   | NVFP4, GPTQ on the 6 calibration prompts  | 12.5 GB | 10.3 % | 17.1 dB | 2.4 s |
   | the same GPTQ weights, bf16 activations | 12.5 GB | 6.6 % | 17.7 dB | 6.5 s |

   bf16 runs right through the shared path. NVFP4 runs, fast, but is far from the bar (3.77 %): its 4-bit weights
   rounded to nearest cost 10 % alone (as a simulation of 4-bit weights found, 9.6 %), and its 4-bit
   activations the rest. Calibrated weights (GPTQ, each block's scale chosen as it is reached) take a third off both,
   but not enough: 6.6 % from the weights alone and 4 more points from the activations, still nearly three times the
   bar. NVFP4 for this model needs more than calibration, such as its most sensitive linears in a wider format.

   **MOSS-Image's model: done 2026-12-03,** the same way: its kernels (moss_mnq, moss_qkv2, moss_rnq, moss_situq,
   moss_res) take a last `f32` parameter, and a file whose blocks are not all int8 convrot runs them in F32 mode with
   the shared linear's products. A LoRA merges into a shared linear in its own format, its copy parked. The int8
   template picture is pixel-identical before and after (sampling 6.67 s before, 6.62 s after).

   No MOSS-Image file in another format exists (it was released in int8 alone), so the check used the int8 file
   rewritten as the same model: each block weight times its row scales, out of the rotated basis, in bf16 (10.2 GB),
   and that rounded to fp8 (5.4 GB). Against the recorded calls (four, at sigma 1 and 0.99):

   | File | Denoised error, calls 0 to 3 | A call |
   | --- | --- | --- |
   | int8 (released) | 0.399, 0.494, 0.364, 0.324 | 125 ms |
   | the same weights in bf16 | 0.399, 0.496, 0.361, 0.327 | 265 ms |
   | rounded to fp8 (no input scale: expanded to bf16) | 0.388, 0.492, 0.361, 0.334 | 280 ms |

   The formats agree call by call. A file without input scales multiplies in bf16, about twice the int8 time. With
   a LoRA merged, bf16 and int8 still agree to 3.0 % on one step (3.1 % without it), and the LoRA moves
   both alike (15.2 % and 15.7 %).
4. **Recognition per architecture.** `formats.rs` accepts a model in any format the shared layer reads, instead of
   naming one per model.

   **Done 2026-12-03.** One header-only reader (`linear::format_of`) says a linear's format for loading and for
   recognition alike. Each model on the shared linear is recognised by its architecture and lists where its linears
   are (`Model::linears`); every quantized weight there must be one the shared linear reads, and a file with one it
   does not is refused naming it ("a MiniMax-H3 diffusion model, but blocks.1.mlp.fc1 is W4A8: Pixelago reads its
   linears in bf16, fp8, int8 convrot or NVFP4"). An int8 weight without its format tag is not read: whether it is
   rotated is not known (every released and converted int8 file carries its tags). Every shared-linear model now
   loads all four formats, FLUX.2 Klein included (it took fp8 and bf16), and a file without input scales multiplies
   in bf16 in the shared linear itself rather than in each model's loader.

   Klein 4B, its fp8 release rewritten in the other formats, against the recorded calls (four):

   | File | Denoised error, calls 0 to 3 | A call |
   | --- | --- | --- |
   | fp8 (released) | 0.076, 0.131, 0.130, 0.078 | 126 ms |
   | bf16 (expanded) | 0.074, 0.142, 0.120, 0.070 | 209 ms |
   | int8 convrot (rounded to nearest) | 0.078, 0.148, 0.120, 0.072 | 145 ms |
   | NVFP4 (rounded to nearest, input scales the fp8 ones / 6) | 0.311, 0.440, 0.330, 0.201 | 97 ms |

   bf16 and int8 read right. NVFP4 runs, natively and fastest, but its weights rounded to nearest (from fp8, twice
   rounded) cost 0.20 to 0.33 alone: a format that needs calibrated weights, as with MiniMax-H3. Two faults these files
   found are fixed: Klein read its MLP width from a raw shape (half of it for NVFP4: `linear::dims_of`), and the shared
   int8 path's 48 KiB shared-memory row left no room for its reduction cells at exactly 12,288 wide (Klein's single
   blocks). The Z-Image, Klein 4B and Klein 9B template pictures are pixel-identical before and after.

## Where this leaves things

Every diffusion model, and every Qwen3 and Qwen3-VL text encoder, now reads bf16, fp8, int8 convrot and NVFP4, mixed as
a file likes. (Qwen3.5 has its own loader: int8, NVFP4 and W4A8.) A new
format is one more `Format` in `models/linear.rs`, read by all of them; a new architecture reads all four from its
first day. The formats' quality is the converter's work: NVFP4 rounded to nearest is too coarse for these models, and needs
calibrated weights before any file in it is recommended.

## Rules

- No step may slow an int8 path: its time is measured before and after.
- Pictures and conditioning from files that ran before must stay as they were (bit-identical where the arithmetic is
  unchanged).
- A format reading correctly is not the same as passing the bar. Whole pictures measured against the bar
  still decide which files are recommended.
