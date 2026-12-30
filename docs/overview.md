# Overview

Start here if you're new to the code. This page says how the parts fit together, which rules cross them, and where to
read more. [Decisions](decisions.md) has the reasons, and [known quirks](known-quirks.md) what looks wrong but isn't.

## The parts

- **The app** ([pixelago](https://github.com/tjpa/pixelago)) is the window with the node canvas. It runs on the desktop
  and in a browser. It never touches a model or the GPU's compute side.
- **The engine** (this repository) has the models, the files and the GPU. It works without the app.
- **The protocol crate** (`protocol/`) is shared by both: the messages, the graph format and the graph core. The app
  needs this repository beside its own to build.

In the engine, one worker thread owns the GPU, apart from the threads that serve connections. Jobs run one at a time, in
the order they were queued. [Development](development.md) maps the folders.

## A job, from click to picture

1. The app checks the graph as it's edited, with the graph core. On Run it sends the graph as JSON.
2. The engine works out each model file's family from the file's header (`src/formats.rs`), which turns general nodes
   such as Sample into those of that family (`graph_core::resolve`).
3. The graph core gives every problem in the graph, or a plan: what runs, what the cache has, and where each model is at
   each step.
4. The executor (`src/exec.rs`) carries out the plan. Results stay cached, also after a failure.
5. Progress, previews and pictures go back to the connection that sent the job. If it has gone, the job still runs and
   its pictures are saved.

The GPU isn't touched until the first job, so an idle engine takes none of its memory.

## What the app expects of its engine

The desktop app starts the engine it carries when none answers at its address. Anything that takes the engine's place
must keep to this:

| | |
| --- | --- |
| Where it is | `engine/pixelago-server` (`engine\pixelago-server.exe` beside the app on Windows, `usr/lib/pixelago/engine/` on Linux), with the browser build in `web/` next to that folder |
| First it runs | `--check-driver`. An exit code of 0 is good; otherwise the app shows what was printed to standard output |
| Then | `--exit-with-parent --listen 127.0.0.1:<port> --models <folder> --out <folder> --input <folder> --graphs <folder> [--web <folder>]` |
| The port | the address's own (8190 by default), or the next free one |
| The current folder | whatever the app's is, so the engine mustn't look for its own files there |
| CUDA's libraries | cuBLAS, cuBLASLt and NVRTC, in a folder the app puts first on `LD_LIBRARY_PATH` (`PATH` on Windows). They may be the user's, or ones the app downloaded |
| Starting | the app waits 2 minutes for an answer, or 10 where no compiled kernels are cached |
| Stopping | the app kills the engine as it quits. `--exit-with-parent` covers an app that was killed itself |
| If it stops by itself | a sentence that says why, in the file that `PIXELAGO_EXIT_REASON` names. Without one the app shows the log's last line |

The app's side is `src/bundle.rs`, `src/engine_proc.rs` and `start_bundled` in `src/app/shell.rs`.

App and engine needn't be the same version. Each protocol only adds to the last. The app refuses engines from before
request ids (protocol 13), and uses newer ones with the features it knows.

## Files the engine keeps

| File | What it is |
| --- | --- |
| `history.jsonl`, in the output folder | past runs |
| `queue.jsonl`, in the output folder | the jobs waiting, while there are any |
| `.token`, in the graphs folder | the access token |
| `.variables.json`, `.files.json`, `.fetches.json`, in the graphs folder | the variables library, the trash's settings, and downloads that wait or were stopped |
| `.trash/`, in each folder | what was deleted, with `index.json` saying where it came from |
| `.<name>.part` | a file still coming in |
| `~/.cache/pixelago/kernels` (`%LOCALAPPDATA%\pixelago\cache\kernels` on Windows) | compiled kernels. They can be deleted at any time |

No client can name a file that starts with a dot.

## Read more

| About | Page |
| --- | --- |
| Talking to the engine | [protocol.md](protocol.md), and [protocol-history.md](protocol-history.md) for what each version added and why |
| Workflows as JSON | [graph-format.md](graph-format.md) |
| Options, tokens, TLS, memory | [running-a-server.md](running-a-server.md) |
| Building, tests, the graph core's laws | [development.md](development.md) |
| Number formats of weights | [linear-formats.md](linear-formats.md) |
| Which models are on the GPU, and when | [partial-residency.md](partial-residency.md) |
| Single models | [krea2.md](krea2.md), [qi21.md](qi21.md), [ideogram.md](ideogram.md), [video.md](video.md) |

The pages on models and designs are records: a plan as it was written, then what came of it, with dates. Where a page and
the code differ, the code is right.

## Before you change something

- **The graph core:** change its law first ([why](development.md#the-graph-cores-laws)).
- **A message:** add, never change. A test fails until [protocol.md](protocol.md) names the new version.
- **A node's inputs:** a new one needs a default, or old workflows with that node stop working.
- **A kernel or an operation:** pictures should stay the same, bit for bit, unless they're meant to change. The smoke
  tests with `PIXELAGO_SMOKE_DUMP` give the pictures of two builds to compare.
- **Anything in floating point on the CPU:** use `src/fma.rs`, not the C library
  ([why](known-quirks.md#the-c-library-is-not-the-same-everywhere)).
- **How memory is used:** a change that's fine on a large card can fail on a small one. Try `--budget-mb 1024`, and a
  computer with 16 GB of RAM if you can. A computer with a lot of RAM hides what reading from disk costs.
