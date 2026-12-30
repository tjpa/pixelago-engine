# Development

New here? Read the [overview](overview.md) first, and look in [known quirks](known-quirks.md) before chasing a difference.

## How it fits together

1. A client sends a graph. The **graph core** checks it and plans the run: which nodes, in what order, what the cache
   already has, and which models to load, evict or stream.
2. The **executor** runs the plan, node by node.
3. **Models** do their arithmetic with the engine's own **ops** and CUDA kernels, plus cuBLAS. The kernels are compiled
   on the computer they run on, with NVRTC, and cached on disk.

| Path | What's there |
| --- | --- |
| `protocol/` | the `pixelago-protocol` crate, shared with clients: messages, graph types and the graph core |
| `protocol/src/graph_core/` | the graph core (`core.rs`) and its laws (`laws.rs`) |
| `protocol/src/models.rs` | the model files the app can download, with their sizes and checksums |
| `src/server.rs`, `src/access.rs`, `src/tls.rs` | the WebSocket server, its token and encryption |
| `src/nodes.rs` | the node catalog |
| `src/exec.rs`, `src/exec/` | the executor: one function for each kind of node |
| `src/formats.rs` | which model files the engine can run, judged from their headers |
| `src/models/` | the models, a folder each; `linear.rs` is the layer that reads every weight format |
| `src/sampling/` | samplers and schedules |
| `src/ops/`, `src/tensor.rs`, `src/device.rs` | GPU maths, memory and kernel compiling |
| `src/weights.rs` | loading and streaming weights |
| `kernels/` | the CUDA kernels |
| `src/tokenizer.rs`, `tokenizers/` | the two tokenizers, built into the engine |
| `examples/` | benchmarks, clients, and checks against recorded values |
| `tools/web/` | the test page |

Notes on single models and designs are beside this file, such as [ideogram.md](ideogram.md) and
[partial-residency.md](partial-residency.md).

## Tests

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets
cargo test --workspace
```

These need no model files. They do need an NVIDIA GPU: without one, set `PIXELAGO_NO_GPU=1` and the GPU tests are
skipped, each saying so.

The smoke tests run every model on its real files, at small sizes, and compare the images with references. They take
about two minutes on an RTX 5090.

```sh
PIXELAGO_MODELS=<models folder> cargo test --release --test smoke -- --ignored --nocapture
```

- A model whose files you don't have is skipped by name.
- `PIXELAGO_SMOKE=<case,case>` runs only those cases.
- `PIXELAGO_SMOKE_UPDATE=1` writes new references. Use it only for a change that's meant to alter images, and look
  at them first.

Many programs in `examples/` compare one part of a model with values recorded from another implementation. The
recordings aren't published, so those can't be run from this repository alone.

## The graph core's laws

Mistakes in planning are hard to spot: a stale cache hit gives a wrong image, and a bad memory plan runs out of
memory. So the graph core's rules are written down as laws, in
[`laws.rs`](../protocol/src/graph_core/laws.rs). For example, only needed nodes run, a plan is refused exactly when
the graph has an error, and the memory plan stays within its budget. `cargo test` checks every law on 20,000 random
graphs, in a few seconds.

The laws are tested too. `mutants` puts known bugs into copies of the core, one at a time, and checks that a law catches
each. It takes about a minute.

```sh
cd protocol
cargo test laws
cargo run --example mutants
```

To change what the core does, change its law first. Then both commands must pass again.

The app runs the same core, so what it marks while someone edits is what the engine would say.

## Windows

From Linux, with MinGW-w64 (`gcc-mingw-w64-x86-64` on Debian and Ubuntu):

```sh
rustup target add x86_64-pc-windows-gnu
cargo build --release --target x86_64-pc-windows-gnu --bin pixelago-server
```

The engine loads `nvcuda.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` and `nvrtc64_130_0.dll` from `PATH`.
