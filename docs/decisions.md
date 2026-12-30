# Decisions

What was chosen, why, and what that rules out. Longer reasoning is on the pages linked to. When you change one of these,
change it here too.

## What the engine is for

**A picture first, then speed.** A slow run on a small card is fine and a failed run isn't. So a model that doesn't fit is
streamed from RAM, and one that doesn't fit in RAM is read from disk at each pass. A speed-up that risks running out of
memory isn't taken.

**Quality has a bar, not exactness.** A quantised diffusion model must be within √2 times the error for each call of
its authors' bf16 model. A format that reads correctly may still fail the bar: NVFP4 rounded to nearest does, and needs
calibrated weights ([linear-formats.md](linear-formats.md)).

**A seed gives the same picture everywhere, as far as the GPU allows.** The starting noise is PyTorch's CPU noise, bit
for bit (`src/torch_rng.rs`), so seeds shared elsewhere work. What is computed on the CPU for a
picture is meant to be the same on Linux and Windows. GPUs of different generations use different kernels, so their pictures may differ slightly.

## How jobs run

**One job at a time, on one GPU.** Everyone connected shares one queue. For more GPUs, run more engines.

**The graph is planned before anything runs.** A mistake in planning is hard to see: a stale cache hit is a wrong picture.
So the planner is one pure piece of code, with its rules written as laws and tested on random graphs, and with planted
bugs that prove the tests work ([development.md](development.md#the-graph-cores-laws)).

**App and engine share the graph core,** so the app can't show other problems than the engine would.

**A failed job keeps what finished.** Running it again starts from there.

**Evict or stream, whichever moves less.** Loading a model again costs its size once, and streaming costs its size at each
pass. Loading costs it once as well, so a step evicts others only if they're no bigger together than the model times its
passes after the first. A text encoder, which is passed through once, evicts nothing. Each step has its own
budget, from what its node was measured to need ([partial-residency.md](partial-residency.md#per-step-budgets-2026-12-11)).

**A model that streams keeps its first layers on the GPU while it samples,** as many as free room has space for. Nothing
leaves the GPU for them. Making room for them was tried too: on a 12 GB card it saved a second or two an image while the
prompt stayed the same, and cost about 13 when it changed. So that is off, except for LTX-2.5 where RAM can't hold it
([partial-residency.md](partial-residency.md)).

**RAM is given only to what streams.** A model that stays on the GPU is read straight to it and has no second copy
(`src/weights.rs`).

**VAEs are tiled exactly where possible.** Tiles overlap by as much as a layer reaches, and share one set of
statistics, so there are no seams. Blended tiles, which do move the picture a little, are the last resort when RAM is short (`src/models/vae_tiles.rs`).

## Models and files

**A file is judged by its header, not its name.** So a file that someone puts in the
models folder works under any name, and a wrong one is refused before the run, with a reason (`src/formats.rs`).

**One linear layer for every format.** bf16, fp8, int8 and NVFP4 are read in one place, so a new model gets all four at once
([linear-formats.md](linear-formats.md)). MOSS-Image's and MiniMax-H3's int8 layers are apart, as their products are
fused into larger kernels.

**Diffusion models multiply quantised weights as they are; text encoders expand fp8 and NVFP4 to bf16.** int8 is always
multiplied in int8 (`src/models/linear.rs`).

**Kernels are compiled on the user's computer,** by NVRTC, and cached. One build serves every supported GPU,
and the CUDA toolkit isn't needed. The price is a slow first start.

## The graph format

**Whole numbers in the engine's units, choices by name, unknown inputs refused, missing values filled from the catalog.**
Each came from a problem that people had with the first draft
([graph-format.md](graph-format.md#3-how-version-1-was-decided)). So `"cfg": 350` is a guidance of 3.5.

**Pictures carry their graph.** Input pictures are named, never embedded.

**Only lossless pictures and sounds are saved.** A saved picture is often the input of the next edit, and a JPEG would
lose a little each time round. So Save image has no JPEG, and Save audio writes FLAC and WAV but no MP3. JPEGs are read,
and a video's own compression is the exception: a lossless one would be far too large.

## The server

**After a restart the queue waits.** The jobs are kept, but someone has to resume them, so that opening the app doesn't start
hours of work by itself. `--resume-queue` is for servers that nobody watches.


**A token, no accounts.** Whoever has it can use everything. Connections from the engine's own computer don't need it, unless
`--require-token` says so ([running-a-server.md](running-a-server.md)).

**Paths from clients stay inside their folder.** They're relative, with no `..`, backslash, part that starts with a dot, or
link that leads out (`src/files.rs`).

**The engine downloads models itself,** so a download goes on when the app closes. Files are checked before they get
their real name (`src/fetch.rs`).

## Dependencies

**Pure Rust where there's a choice,** and new crates are discussed first. The AAC encoder is `oxideav-aac` because the
better-known FDK's licence doesn't go with the GPL ([video.md](video.md#decisions)).
