# Known quirks

What looks like a bug and isn't, and what is one but has been left. Look here before you spend time on a difference
between two computers, or between this engine and another program. If you find another, add it.

## When two pictures differ

Check these first:

1. **How much memory was free.** With less of it, a VAE runs in tiles. That is the same sum in another order, so about
   one value in 100,000 may be one level (of 255) off. When comparing two engines on one card, run each alone:
   the memory one holds changes what the other does.
2. **The GPU.** Another generation picks other kernels. The smoke tests allow for that: they ask for 30 dB, not the same bytes.
3. **The operating system.** Since 30 December 2026 there should be no difference. Before that, SeedVR2, bislerp, and the karras and
   exponential schedules could differ between Linux and Windows. So pictures made then with them may not come out
   exactly the same now.
4. **The number format of a file.** bf16, fp8, int8 and NVFP4 files of one model give different pictures.

## The C library is not the same everywhere

Windows builds use MinGW, whose C library rounds sines, exponentials and fused multiply-adds differently from Linux's.
Rust's `f32::sin`, `exp`, `tanh` and `mul_add` go through it. One last bit in a noise level is enough to change a picture.
`src/fma.rs` has versions that give the same bits everywhere. Use them in anything that reaches a picture.

PyTorch has the same trouble: on a CPU with AVX-512 its noise can differ in the last bits from the noise here, which is
what PyTorch gives on a CPU with only AVX2.

## Differences between cards

- **fp8 products are less exact on RTX 40 cards.** On an RTX 4070 they are about 2.6e-4 from the exact result, and on an
  RTX 5090 under 1e-6. That's the card, and far less than bf16 loses anyway. `tests/fp8.rs` has a limit for each.
- **RTX 30 cards have no fp8 product, and only RTX 50 cards have an NVFP4 one.** Others expand the weights to bf16 for each
  product: right, but slower. Set `PIXELAGO_FP8_BF16=1` or `PIXELAGO_NVFP4_BF16=1` to try that path on a newer card.
- **cuBLAS refuses a few small int8 products on an RTX 4070,** such as 52 outputs of 96 numbers. No model has one.
- **NVML and CUDA number GPUs differently,** so the engine finds its card in NVML by its bus address (`src/system.rs`).

## Reading files

These are faults in the libraries the engine uses. They are rare in practice, and were left:

| File | What happens |
| --- | --- |
| AAC with pulses, MP3 with mixed blocks, Ogg Vorbis with 4 channels, 32-bit stereo FLAC with a side channel | the sound is read wrong |
| A sound file with a broken text tag | the whole file is refused |
| A TIFF whose fourth sample has no stated meaning, with a predictor | the picture is garbled |
| A damaged JPEG, or a TIFF with damaged JPEG or fax data | what is left of it is often read, without a warning |

PNGs that are interlaced, or have fewer than 8 bits a sample, are refused. That's a limit of the engine's own reader.

## Things in the code that look odd

- **The graph core's requests can be written as a line of numbers** (`Request::line`, `Answer::decode`), beside types that serde could
  write. The engine calls the core directly and doesn't use this form; it's for recording requests and answers, to compare
  one planner with another.
- **A test reads the source of `src/exec/run.rs`.** It checks that each input a node's function names exists in the
  catalog, so input names there must be plain string literals.
- **A test reads `docs/protocol.md`,** and fails when the protocol's number changes and the page doesn't.
- **Some files' keys carry another program's name,** such as `comfy_quant`. They're what published model files use, and can't be
  renamed.
- **A cached kernel file ends in `.cubin2`.** Older versions wrote `.cubin` without a checksum, and the two mustn't mix.
- **`cfg`, strengths and seconds are hundredths** in a graph.

## Things that look slow

- **The first start takes minutes** on a slow CPU, while kernels compile. An update that changes a kernel compiles
  it again.
- **The first run of a large model reads its file.** On a computer with little RAM, so does every pass.
- **A second run may be much faster only because the file is still in the system's cache.** Compare times with care.

## Switches for looking closer

Set these in the engine's environment. They're for development and may change.

| Variable | What it does |
| --- | --- |
| `PIXELAGO_NEED_LOG` | logs the memory each node needed beside the models |
| `PIXELAGO_DIT_PROFILE`, `PIXELAGO_GEN_PROFILE` | times the parts of Ideogram's model, or of writing text. Both slow it down |
| `PIXELAGO_NO_PIN=1` | acts as if the system locks no memory, as Windows often does |
| `PIXELAGO_RAM_RESERVE_MB` | leaves that much RAM free; a large number acts like a small computer |
| `PIXELAGO_NO_GPU=1` | skips the tests that need a GPU |
