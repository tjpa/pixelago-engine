# Partial residency (design, 2026-12-10; on only for LTX-2.5 where host memory cannot hold it), per-step budgets (2026-12-11) and layers that stay for a step (2026-12-30)

"Why" describes the engine before any of them. The per-step budgets and the layers that stay, at the end, are what the
engine runs now.

A model bigger than the room the plan has for it streams in full: every pass fetches all of its weights from
host memory, however much of the card is free. Partial residency keeps as much of such a model on the GPU as fits, and
streams only the rest.

## Why

On the RTX 4070 (12 GB, 16 GB of RAM), Ideogram 4.6's sampler takes 1.2 s a step (14.5 s for 12 steps at 832 x 1216),
where a step's compute alone should take about 0.7 to 0.9 s (not yet measured there). The models' budget there is 7.0 to 7.4 GB: free memory (11.4 GB)
less the streaming window (1 GB) and what the graph needs beside its weights. That need was measured at 2.5
to 3.0 GB. The int8 diffusion model is 9.4 GB on the GPU, so it never fits: it streams all
9.4 GB every step. Meanwhile the text encoder (6.7 GB), which nothing uses after the encode, stays resident through
the whole sampling.

## What changes

### The plan (`protocol/src/graph_core`)

A fourth memory action beside load, keep and stream: **part(model, mb)**, the model held in part (mb of it) and the
rest streamed.

- A model that fits the room left (after the evictions the rules allow) is loaded as today.
- A model that does not fit even then is no longer just streamed: if the room left after those evictions is at least
  a floor (1 GB, so a part is worth its bookkeeping), it is held in part, the part being all the room left.
- A part leaves room for the models later steps of the same job load (not resident, shared, each no bigger than
  the budget), so a small model loaded after it, such as a decoder after the sampler, does not evict it.
- A part counts as a resident of its size (`res`), in the same least-recently-used order: a later step may keep it
  or evict it, like any resident. A part keeps the size it was held at; it does not grow when room frees later (a
  later job that wants it bigger evicts it and holds it again).
- A job-local model is never held in part (as never loaded).

New laws, replayed like the others:

1. The residents, parts included, fit the budget after every step.
2. A model is held in part only if it does not fit whole after the evictions its step may make, and its part is the
   room left (no smaller, so nothing is wasted; no larger, by law 1).
3. A part is only of a model the step needs, never job-local, and never below the floor.
4. The old laws stand with "loaded" reading "loaded or held in part".

The mutant script (`protocol/examples/mutants.rs`) gets mutants for each: a part one MB too big, a part taken when the whole
fits, a part under the floor, a part of a job-local model.

### What a step may evict for a part (chosen: B, with copy-back)

Today a step evicts only to load a model whole. For a part, three policies:

- **A. Only free room.** Nothing is evicted for a part. Safe and changes nothing for the text encoder, but on the 4070
  there is no free room while the text encoder is resident, so it helps only graphs that release their text encoder
  (the "release text encoders" setting) or have none.
- **B. Evict what this job does not use again** (the residents no later step of the job needs, latest next use first,
  as for a load). On the 4070 the text encoder leaves before sampling and the diffusion model gets about 7 GB. The
  next job's encode then fetches the text encoder again. A resident model keeps no host copy, so that fetch reads its
  file: about 9 GB from disk, 3 to 5 s on the 4070's machine, unless evicting copies it back to host memory first
  (below).
- **C. B, but only for a model that runs many passes.** Each node type says how many passes its model makes (a
  sampler: its steps; an encoder: 1), and a step evicts for a part only when the passes' streaming saved outweighs
  the reload. The most precise, and a new number every node type must give.

Chosen: **B with evicted weights copied back to host memory** when there is RAM for them: a GPU to host copy
of 6.7 GB takes about 0.3 s, and the next fetch from pinned memory about the same, against 5 s or more of streaming
saved an image. Where RAM is short, the copy is skipped and the next fetch reads the file, as today.

### The engine

- `Residence` may hold a prefix of a model's weights, in the order the model gives them (its blocks first to last,
  so the first blocks run from the GPU while the stream window fetches the next). `WeightStore::limit_next_hold(bytes)`
  caps the next `make_resident`, which holds weights until the next would pass the cap. `streams()` is true unless the
  whole model is held. A streamed pass already queues fetches only for weights not on the GPU, and a held weight
  already survives the pass's drop, so the pass itself does not change, and no model kind needs code of its own.
- `Executor::steps` applies part actions as it applies loads, and the out-of-memory retry sheds parts as it sheds
  residents.
- Host memory: a model held in part keeps no host copy of its held weights (as a resident one), so the 4070's host
  holds the text encoder's copy (9.3 GB) and the diffusion model's streamed part (about 2.4 GB), 11.7 GB, instead of
  the diffusion model's whole copy (9.9 GB) beside it. That also takes away the case that read the diffusion model
  from disk every step when RAM ran out.

## What it should give

On the 4070, with about 7 GB of the diffusion model held: 2.4 GB streamed a step instead of 9.4, at PCIe 4 x16
speed about 0.1 s, mostly hidden behind the blocks held. Sampling from about 1.2 s to about 0.8 s a step: 14.5 to
about 10 s at 832 x 1216, 12 steps; more at larger sizes and more steps. Large cards do not change: their models fit
whole.

## Order of work

1. The plan's part action, its laws and mutants (`cargo test -p pixelago-protocol`, `protocol/examples/mutants.rs`).
2. `Residence` and `Model` partial holds; the Ideogram 4.6 diffusion model first, then the other kinds.
3. The eviction policy chosen above, and the copy back to host memory.
4. The measured budget merged with it: every GB it frees is then a GB less streamed a step.
5. Timings on the 4070 (all four templates of Ideogram 4.6, and MOSS-Image and Krea 2, whose models also stream
   there), and a check on the 5090 that nothing changed.

## Results so far

On the 5090, planning as if 11.4 GB were free (`graph_file --free-mb 11429`, the RTX 4070's free memory), Ideogram
4.6 with magic prompt at 832 x 1216, 12 steps; sampler time in seconds, cold run then warm run:

| Graph | Whole model streamed | Held in part |
| --- | --- | --- |
| Text to image | 6.6 / 4.5 | 4.8 / 4.1 |
| Edit | 7.0 / 4.9 | 5.4 / 4.5 |

The part is the models' budget less what else stays resident: 6.6 to 7.2 GB of the diffusion model's 9.4 GB.

The 5090's PCIe 5 link hides most streaming, so these show the plan working, not what the 4070 gains.

On the RTX 4070 (16 GB of RAM), same graphs, the second (warm) run; sampler time, then the whole job, in seconds:

| Graph | Whole model streamed | Held in part |
| --- | --- | --- |
| Magic text to image | 14.7 / 69.6 | 13.2 / 79.9 |
| Magic edit | 16.9 / 32.9 | 15.3 / 45.7 |
| Plain edit | 16.2 / 16.9 | 14.7 / 15.4 |

Sampling gains only about 10 %: on the 4070 a step is mostly compute, not streaming, so the estimate above (about
0.8 s a step) was wrong. And a graph that uses its text encoder every job loses 10 to 13 s a job: the text encoder is
evicted for the part, 16 GB of RAM has no room to copy it back, and the next job reads it (and some of the diffusion
model) from disk. Only a graph whose text encoder stays cached gains, 1.5 s an image.

Found on the way:

- The measured need was taken at the job's end, against the weights held then. A part evicted later in the job (to
  load the decoder) then counted as need, and the next job's budget fell to 1.2 GB. The need is now taken after each
  node, against the weights held during it, and from the pool's peak in use rather than its reserve (which keeps what
  streamed layers freed until it is trimmed).
- Text to image loads the decoder after sampling, and the planner used to evict the part to make room for it: with
  copy-back a 7 GB copy to host memory and back each image, or, where RAM had no room, a read from disk. A part now
  leaves room for the models later steps of the job load (`later_loads` in the core, with its law and mutants), and the
  decoder loads beside it.
- Copy-back raises the peak of host memory (17.4 GB here against 10.7 GB): the text encoder is copied back before
  holding the part frees the diffusion model's host copies of the weights it holds. On a 16 GB machine the copy is
  refused for want of room (the weight store checks first), and the next job reads the text encoder from disk.

## Measured again (2026-12-11)

On the RTX 4070, after the speed-ups and the release of a text encoder that crowds host memory (docs/ideogram.md), the
plain templates (int8 GPTQ, 12 steps), the whole job in seconds, the second and third runs. A same-prompt run changes
only the seed, so the encoded prompt comes from the cache; a new-prompt run (`graph_file --new-prompt`) adds the run's
number to the prompt, so the text encoder runs again, as it does when a person changes the prompt:

| Graph | Whole model streamed (the default) | Held in part | Held in part, text encoders released |
| --- | --- | --- | --- |
| Text to image, same prompt | 13.4 | 11.5 | 11.5 |
| Text to image, new prompt | 13.4 | 26.1 to 26.5 | 30.6 to 31.4 |
| Edit, same prompt | 17.1 | 15.7 | 15.6 |
| Edit, new prompt | 17.8 | 28.0 to 31.2 | 34.2 to 35.0 |

The part is 7.3 GB of the diffusion model's 9.9 GB. It saves 1.4 to 1.9 s an image when the prompt stays, and costs
about 13 s a job when it changes: the text encoder comes back to the GPU from disk (16 GB of RAM holds no copy of it
beside the diffusion model), and the part is held again from its file. The default stays.

## Decision

Partial residency ships off (`Executor::hold_in_part`, `graph_file --parts`): the plan, its laws and the engine's
partial holds stay, with the part floor at 0 so no model is held in part. The measured budget and the per-node need
measure ship on. Worth turning on only where sampling is bound by streaming, not compute, and RAM can hold the
evicted model's copy.

## Per-step budgets (2026-12-11)

The 4070's room was set by the graph's largest need: Decode's 2.4 GB whole pass left the models 7 to 7.4 GB in every
step, so the 9.4 GB diffusion model never fitted, even in the steps that need far less beside it. The plan now gives
each step its own budget:

- **A step's budget** is the card's room less what its own node was measured to need beside the weights
  (`Request::need_mb`, by node), not the graph's most. While a step streams, the streaming window (`stream_mb`) comes
  off it too.
- **Residents over a step's budget** that the step does not need leave first, in eviction order, so its node never
  finds the card full.
- **Evicting costs a reload; streaming costs the model's size every pass.** Each node says how many passes it makes
  (`Request::passes`: a sampler's steps, a generation's most tokens, else 1). A step evicts residents to load a model
  only when the victims are no bigger in all than the model times its passes (since 2026-12-30, its passes after the
  first: see the end); otherwise the model streams and the residents stay. A text encoder run once a prompt streams beside the resident diffusion model; the sampler's 12 steps
  evict the encoder. A part follows the same rule.
- **Evicting needs room for the copy.** An evicted model is copied back to host memory and comes back from there;
  with no room it comes back from its file, every job. So a step evicts models an earlier step of the job used, to
  load or hold another, only when their copies fit the host memory still free (`Request::host_mb`, less what the
  job's evictions before took). A model the job has not used, such as a text encoder whose prompt came from the
  cache, needs no copy.
  On 16 GB of RAM the magic prompt holds the text encoder for its generation, and the sampler then streams the
  diffusion model past it rather than evict it: both copies do not fit, and the text encoder would be read from disk
  every job (the magic edit's third run 46.2 s against 29.9).
- **VAE passes tile instead.** Decode, Encode image and an edit's Encode edit (FLUX.2's VAE: Ideogram 4.6 and Klein)
  are planned at 1 GB beside the weights at most, and tile to fit what the residents leave
  (`run::untiled_or_tiled`; the tiles give the same image). MiniMax-H3's and SeedVR2's VAEs do not. Only a pass whose smallest tiles find the card full is
  answered by sending models off. A tiled decode's estimate counts what it keeps for the whole image (each stage's
  output stays on the GPU for the next), so the first tile size tried fits.

New laws in `protocol/src/graph_core/laws.rs`: residents fit each step's budget or are all the step's own; a load's
victims are taken in eviction order and are no bigger than the model times its passes, and those the job used fit
the host memory left; a model streams only when it is job-local or no such victims exist; the window's evictions happen only in a
streaming step and stay within the window. `protocol/examples/mutants.rs` has a mutant for each (42 in all, all caught).

On the 4070 (16 GB of RAM) the int8 diffusion model now stays on the GPU between jobs while the prompt stays; when it
changes every job, the text encoder stays and the diffusion model streams, as before. The whole job in seconds, warm
runs (Ideogram 4.6's magic templates write a new caption every job):

| Graph | Before | Per-step budgets |
| --- | --- | --- |
| Ideogram 4.6, text to image, same prompt | 13.4 | 12.2 |
| Ideogram 4.6, text to image, new prompt | 13.4 | 13.2 |
| Ideogram 4.6, edit, same prompt | 17.1 | 16.0 |
| Ideogram 4.6, edit, new prompt | 17.8 | 17.8 |
| Ideogram 4.6, magic prompt | 43.2 to 43.7 | 40.7 to 41.0 |
| Ideogram 4.6, magic edit | 29.9 to 33.6 | 27.9 to 30.6 |
| Ideogram 4.6, text to image, 2048 x 2048 | 76.8 | 77.8 |
| Klein 9B, text to image | 5.3 | 5.5 |
| Klein 9B, edit | 9.9 to 10.9 | 9.9 |
| Qwen-Image 2.1 turbo, edit | 8.0 (the first run ran out of memory) | 8.0 |
| Krea 2, text to image | 12.2 to 20.3 | 10.1 |

The 5090 is unchanged (every template within 0.1 s; MOSS-Image's edit 0.9 s faster), its models fitting whole.

Left: Decode tiles beside the resident diffusion model (1.9 s for Ideogram 4.6 at 832 x 1216, where a whole pass
takes 0.67 s and needs about 350 MB more than is free). That is also why Klein's text to image is 0.2 s slower: its
4 steps would rather stream than pay for the tiles. Holding the diffusion model in part for the decode would give the
whole pass.

## On for LTX-2.5 where host memory cannot hold it (2026-12-28)

LTX-2.5's diffusion model is 22 GB. A machine with 16 GB of RAM reads what it has no room for from disk at every step,
while the GPU has gigabytes free. So a job whose LTX-2.5 model is bigger than the host's room (`WeightStore::host_room`)
may hold models in part whatever `hold_in_part` says. On the RTX 4070 with 16 GB of RAM and a SATA SSD (0.5 GB/s), cold:

| | Streamed whole | Held in part |
| --- | --- | --- |
| LTX-2.5, first pass (8 steps) | 202 s | 115 to 133 s |
| LTX-2.5, second pass (3 steps) | 71 s | 39 to 43 s |
| MiniMax-H3 video (21 GB), 4 steps | 176 s | 204 s |

MiniMax-H3 stays streamed: its steps compute for longer than the disk reads, the two run at once, and the part takes
room its attention needs (`WAITS_FOR_DISK`). Two rules came with it:

- **A step of one pass holds no part.** It would save nothing, and a text encoder's would stand in the sampler's way.
  This is in the plan, its laws and its mutants.
- **A part leaves the GPU after the job's last step that uses it,** if later steps have models. LTX-2.5's video decoder,
  beside a 4 GB part, worked out of host memory instead.

That decoder used to take the least it needs of host memory even when there was none to spare, and lock it: nearly 3 GB,
which froze the 16 GB machine. It now lets go of copies of weights that their files still hold
(`WeightStore::make_host_room`), and does not lock what would take the system below its reserve.

## A single pass evicts nothing, and layers stay for a step (2026-12-30)

Two changes, and neither changes an image.

**Loading saves only the passes after the first.** Loading a model moves all of it once, as streaming it for one pass
does. The rule above left that out. So with a new prompt and too little room for both, the text encoder sent the diffusion
model off the GPU to be loaded whole for its one pass, and the sampler then sent the text encoder off: up to 14 GB moved,
and copied back to host memory, for a pass that streaming does at the cost of one read. Now a step evicts others only if
they are no bigger in all than the model times its passes after the first, so for a text encoder never. Its laws and
mutants say the same.

That makes the number of passes matter where a node's inputs don't give it (`Executor::passes`): MiniMax-H3's image sampler
makes six, SeedVR2's one a tile, and a VAE's goes by its tiles or chunks.

**The first layers of a model that streams stay on the GPU while it samples** (`Executor::stay`): as many as fit in what
the step's node, the window and the other models leave, if that is 1 GB or more. This is a part, as above, without what made
parts slow:

- No model leaves for it. It takes only room that nothing has.
- It lasts for one step, so nothing later has to make it leave, and the plan needn't know of it.
- What stays keeps the copy it has in host memory, for the next job. Where host memory can't hold the whole model, the
  weights that have no copy there stay before the others, because they would come from disk at every step. The first
  version let the copies of what stayed go instead, and a 12 GB card with 16 GB of RAM then read them again for each
  image: Krea 2 took 19 to 23 s where it had taken 14. 768 MB of host memory is left free then (`SPARED_HOST`): filled to
  the reserve, Windows compressed some of the copies, and the next two images took twice as long, with nothing read from
  disk.

MiniMax-H3's videos are left out, for the reason given above. So are the language models' texts, which hold what fits
themselves (`hold_groups`).

Seconds an image on an RTX 4070 (12 GB) with 16 GB of RAM, for the second and third image after the engine starts:

| | Before | Now |
| --- | --- | --- |
| MiniMax-H3, 2048 x 2048, same prompt | 161, 161 | 81, 80 |
| MOSS-Image, new prompts | 41, 38 | 22, 22 |
| Z-Image, new prompts | 15.1, 9.7 | 5.9, 5.9 |
| FLUX.2 Klein 4B, new prompts | 9.0, 3.1 | 3.1, 3.1 |
| Krea 2, same prompt | 14.4, 14.4 | 13.4, 9.4 |
| Krea 2, new prompts | 35 to 38, then 14 to 20 | 36, then 12 to 19 |
| Ideogram 4.6, new prompts | 38, 15 | 33, 16 |

Ideogram 4.6 with the same prompt (16 s), Klein 9B (5 to 6 s) and Qwen-Image 2.1's turbo (26 s, then 8.5) take what
they took. So does everything on a card with room for its models.

## Getting through with little memory (2026-12-30)

With about 9 GB of the card free, 5 of the app's 24 image templates ran out of memory. Now none do, and their images are
the ones a card with room makes. What was wrong:

- **A language model's hold left no room for the window.** It counted what was free less what the text needs, and the
  layers that stream then took a gigabyte more (`hold_groups`).
- **A node that ran again could fill the card again.** Its models had left, but its layers were still fetched as far ahead
  as the whole budget let. They now keep to the window, and a node whose model only streams gets its second try too.
- **Vision towers stayed on the card for good,** widened to F32: 3 GB with a language model's and a text encoder's. On a
  card with less than 16 GB for models they leave after the node that used them, and on any card when a node runs out.
- **An int8 product was there twice,** as int32 and as F32. It is now scaled where it is (`int8_mm`). Rows of 12,288 and
  wider were rotated in a buffer as large as the input, and now are in shared memory.
- **SeedVR2's attention kept its input and its product** until it was done, 3 GB for an image of 4096x4096.
