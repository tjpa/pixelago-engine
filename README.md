# Pixelago Engine

> **Looking for the app?** Go to [Pixelago](https://github.com/tjpa/pixelago). Its downloads
> include this engine, so you don't need anything from here.

This is the engine behind Pixelago, a node-based image generator. It loads the models, runs workflows on an NVIDIA
GPU and talks to its clients over a WebSocket. It's written in Rust and CUDA.

This repository is for you if you want to:

- **run the engine on a server** and use it from other computers;
- **build your own client** such as a script, a bot or a mobile app;
- **work on the engine itself.**

## What it does

- **Runs nine image models**: MOSS-Image, MiniMax-H3, Z-Image, FLUX.2 Klein (4B and 9B), Krea 2, Qwen-Image 2.1,
  Ideogram 4.6 and SeedVR2. It also runs the Qwen3.5-family language models used to expand prompts and for the app's
  Assistant.
- **Makes video with sound** from a prompt, from its first and last frames, or from reference images, with
  MiniMax-H3's video model and LTX-2.5.
- **Checks a workflow before running it** and says which node and input each problem is on.
- **Reuses finished work.** Only the nodes a change affects run again.
- **Fits models to the card.** What doesn't fit in GPU memory is streamed from RAM, or from disk when RAM is short.
- **Reads common formats**: bf16, fp8, int8 (convrot) and NVFP4 safetensors, and LoRAs.

## Run it

You need:

- An NVIDIA GPU, RTX 30 series or newer. No RTX 30 card has been tested: they have no fp8 product, so fp8 diffusion
  models are multiplied in bf16 there, which is slower. That path was tested on an RTX 5090, with `PIXELAGO_FP8_BF16=1`;
- NVIDIA driver 580 or newer, and CUDA 13's cuBLAS and NVRTC libraries on the library path. The rest of the CUDA
  toolkit isn't needed;
- Rust 1.95 or newer (rustup fetches the version in `rust-toolchain.toml` by itself), and a C compiler;
- Models ([which files and where to get them](https://github.com/tjpa/pixelago/blob/main/docs/models.md)).

```sh
cargo run --release --bin pixelago-server -- --models <models folder> --out <images folder>
```

Then connect the [Pixelago app](https://github.com/tjpa/pixelago) to `ws://127.0.0.1:8190`. Opening
<http://127.0.0.1:8190/> in a browser shows whether the engine is running.

The engine only accepts connections from its own computer until you say otherwise.
[Running a server](docs/running-a-server.md) covers every option, access from other computers, encryption and memory.

## Build your own client

Any language with WebSockets and JSON will do. Connect and the engine sends its catalog of nodes. Send it a
workflow and it sends back progress, previews and the finished images.

- [The protocol](docs/protocol.md): connecting and every message. It starts with a complete example.
- [The graph format](docs/graph-format.md): how a workflow is written as JSON.
- [`protocol/`](protocol): the same messages as Rust types. The crate also builds for WebAssembly.

The protocol still changes between versions. The engine sends its version when you connect and
[the history](docs/protocol-history.md) lists what each one added.

## Work on the engine

```sh
cargo test    # no model files needed
```

[The overview](docs/overview.md) says how the engine and the app fit together, with the reasons in
[decisions](docs/decisions.md) and the traps in [known quirks](docs/known-quirks.md).
[Development](docs/development.md) explains how the code is laid out, how it's tested and how to build it for Windows.

Found a bug? [Open an issue](https://github.com/tjpa/pixelago-engine/issues).

## Credits and licence

Pixelago is free software under the [GNU General Public License, version 3 or later](LICENSE).
[CREDITS](CREDITS.md) lists the papers, methods and projects the engine builds on. The models aren't part of it and
each has its own licence.
