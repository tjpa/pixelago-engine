# Pixelago's graph format, version 1

A graph is what the engine runs: nodes of the engine's types, their values, and the wires between them. The same
JSON is what a frontend submits, what a graph file holds, what the clipboard carries, and what a saved image keeps.

Version 1 was adopted on 2026-11-15.

The types are in `protocol/src/lib.rs` (`Graph`, `GraphNode`, `Input`, `FORMAT`); reading a graph into the graph core's
request in `protocol/src/graph_core/` (`node_args`, tested in `src/exec.rs`); the checks in the core
(`protocol/src/graph_core/core.rs`, each rule a law checked by `laws.rs`); the file,
clipboard and run parts in the frontend's `src/editor.rs` and `src/editor/`.

## 1. The format

### A graph

```json
{
  "pixelago": 1,
  "nodes": [
    {"id": 1, "type": "LoadTextEncoder", "inputs": {"file": "text_encoders/qwen3.5_9b_int8_convrot.safetensors"}},
    {"id": 7, "type": "LoadDiffusionModel", "inputs": {"file": "diffusion_models/moss_image_base_int8_convrot.safetensors"}},
    {"id": 8, "type": "LoadVAE", "inputs": {"file": "vae/flux2-vae_small.safetensors"}},
    {"id": 2, "type": "EncodeText", "inputs": {"text_encoder": [1, 0], "prompt": "a lighthouse at dusk"}},
    {"id": 3, "type": "EmptyLatent", "inputs": {"width": 1024, "height": 1024}},
    {"id": 4, "type": "Sample", "inputs": {"diffusion_model": [7, 0], "positive": [2, 0], "latent": [3, 0],
      "seed": 42, "steps": 25, "cfg": 250, "skip_layer_guidance": "on", "sampler": "er_sde", "scheduler": "simple"}},
    {"id": 5, "type": "Decode", "inputs": {"vae": [8, 0], "latent": [4, 0]}},
    {"id": 6, "type": "SaveImage", "inputs": {"image": [5, 0], "filename_prefix": "pixelago"}}
  ],
  "layout": {"1": [0, 0], "7": [0, 120], "8": [0, 240], "2": [330, 0], "3": [0, 360], "4": [660, 0], "5": [990, 0], "6": [1320, 0]}
}
```

- **`pixelago`**: the format's version, 1. A graph without it is draft 0 (section 2). An engine refuses a version
  newer than it reads, saying so.
- **`nodes`**: a list; its order does not matter (the engine orders the work by the wires).
- **`id`**: a whole number from 0 to 2³²−1, unique in the graph. Ids name nodes in wires, progress and errors; they
  carry no other meaning, and pasting renumbers them.
- **`type`**: the name of a node type in the engine's catalog (sent in `hello`, with each type's inputs, outputs and
  hints).
- **`inputs`**: an object from input name to value. A value is one of three JSON forms:
  - **a wire**, `[node, output]`: output number `output` (counted from 0, in the catalog's order) of node `node`;
  - **a number**, a whole number, which may be negative;
  - **a text**, a JSON string: a text input's value, a file's name, or a choice's name.
- **`layout`** (frontends): each node's position, `"<id>": [x, y]`, top-left corner in canvas units. A graph without a
  full layout is laid out by the frontend.
- **`editor`** (Pixelago's frontend): what only the editor uses. `nodes` holds, by node id, a node's `mode`
  (`"bypass"` or `"mute"`), `collapsed`, and `seed` (by input name, what the seed does after each run: `"random"`,
  `"increment"`, `"decrement"`), `size`, `[w, h]`, when it was resized, and its `title`, `color`, `locked`, `sockets` (fields shown as
  sockets) and `boxes` (text boxes' heights) when changed; `reroutes` holds dots by id, `"<id>": [x, y]`; `wires` the dots each wire passes
  through, by the input it goes into, `"<node>:<input>": [dot ids]`; `groups` holds `{title, rect: [x, y, w, h],
  color}` and `notes` holds `{text, rect, color}`;
  `values` and `value_wires` hold value nodes and their wires, `vars` the workflow's variables, `choices` how a text's
  choices are picked and `runs` how many runs it has had. A graph file runs as it is, bypassed and muted nodes included.
- **`source`** (Pixelago's frontend): what a run carries. The frontend submits the graph with bypassed nodes passed
  through and muted ones (and the nodes needing them) left out, and the whole file as `source`; a frontend opening the
  graph (from a saved image) reads `source` instead. `variables` holds the names its texts used, with the values put in.
- **`targets`**: a list of node ids. Only those nodes, and what they need, are run.
- **Any other key** is kept as it came and ignored by the engine: frontends may add their own without a new version.
  The engine passes the whole graph, these keys included, into the images it saves.

Object keys have no order: frontends write them in any order.

### Names

A node type's name and its inputs' names are what a saved graph keeps, so once released they stay: a graph any
earlier engine saved reads and checks on every later one. A type or input that has to change is added beside the old
one, which stays; a name is never reused for something else. `tests/golden.rs` holds saved graphs (the built-in
templates as they were) that every engine must still read and check without a problem.

- **A built-in node type**: letters and digits, each word capitalised (`SaveImage`, `LoadDiffusionModel`).
- **A type resolved for a model family**: the generic type, `·`, and the family (`Sample·FLUX.2 Klein`). The engine
  makes these; a graph never names them.
- **A plugin's node type** (plugins are to come): the plugin's name, `/`, and the type (`some-plugin/Blur`). A
  built-in name never has a `/`, so a plugin's types never meet Pixelago's or another plugin's.
- **An input**: lower-case words joined by `_` (`filename_prefix`), unique within its type.

### What values mean

**Numbers** are in the engine's units for that input, which are whole numbers; the catalog's hints say how to show
them (`decimals: 2` on `cfg`: 250 is shown as 2.50). Each number input has a range, `lo..=hi`, which may go below 0 (a
LoRA's strength is −10.00 to 10.00, sent as −1000 to 1000) and spans fewer than 2³² values (a seed is 0 to
4294967294).

**Choices** are written by name, `"sampler": "er_sde"`, from the catalog's `choices`. The engine also reads a choice's
index (draft 0); frontends write names.

**Files** are named by their path under one of the engine's folders, with forward slashes: model files under the
models folder (`"diffusion_models/moss_image_base_int8_convrot.safetensors"`), images under the input folder (an
uploaded image has its own name, `"fox.png"`; one from an older app is `"uploads/<hash>.<ext>"`). The graph holds the name, never the file; the catalog's `folder` hint says
which folder an input lists.

**A value left out** takes the catalog's default for that input, the one a new node starts with (a choice without a
default of its own takes its first). So a node type can gain an input without breaking saved graphs. An input with no
default (a prompt, a LoRA's file) is required, and wires are never filled in. Frontends fill the defaults in when they
read a graph, so what they show is what runs.

### What the engine checks

The engine reports problems before anything runs, each at a node and input where one applies (`rejected`, with
`problems`): all those on the nodes an output depends on, or on every node when the graph has no output. The graph core checks the graph's structure and values; the host checks what the
core cannot see: input names (the core sees inputs by position), file names, the files themselves, and the version.

| Problem | Meaning |
| --- | --- |
| newer version | `pixelago` above what the engine reads |
| no such input | an input name the node's type does not have, named in the message, with the family for a model's node and "delete the wire into it" for a wire (the host) |
| not a file name | a model, LoRA or image name that would leave its folder: a leading `/`, a `..`, a `\`; on Windows also a drive (`C:`), a device name (`CON`, `NUL`...) or a character no name has there (`< > : " \| ? *`). A save node's `filename_prefix` too (the host) |
| no file | a required file not chosen (the host) |
| missing file | a file that is not in its folder (the host) |
| model file | a file that is no model or LoRA the engine runs (the host) |
| wrong model | models of families that do not go together (the host) |
| unsupported model | a family the engine has no such node for (the host) |
| resolved type | a type the engine puts in a generic loader's or node's place, named in the graph (the host) |
| no output | no node of an output type (Save image, Save video, Compare images, Show text) and no `targets` |
| no type | a type the catalog does not have |
| duplicate | a second node with the same id |
| dangling | a wire from a node not in the graph |
| slot | a wire from an output the source does not have |
| port | a wire of the wrong type (a MOSS latent into a MiniMax node) |
| missing | a required input with no wire or value |
| kind | a value of the wrong form (a number where a text goes, a wire into a value input) |
| range | a number outside the input's range; for a choice, a name it does not have |
| cycle | a node that depends on itself |

Two things are not checked there:

- **A number that is not whole** (2.5), or past ±2⁶³, makes the whole message unreadable: it is refused before the
  check, with a message that names no node.
- **Rules within a node's own work** (MOSS sides a multiple of 16, MiniMax-H3 square, its video a multiple of 32) fail when the node runs,
  naming the node.

How numbers reach the core: the core works on unsigned 32-bit numbers, so the host sends a range `lo..=hi` as
`0..=hi−lo` and a value `v` as `v−lo` (a value outside the range as `hi−lo+1`, which the core reports as out of range),
and a choice as its index. The core's laws are unchanged by version 1.

**Model loaders.** A model comes from a generic loader (`LoadDiffusionModel`, `LoadTextEncoder`, `LoadVAE`) whose
one input, `file`, names a file in its models folder. The engine reads the file's header to tell its family
(MOSS-Image, FLUX.2 Klein, Z-Image and so on, by their tensor names) and checks the loader as
that family's, so its output carries the family's port. A VAE's family is its latents' family: MOSS-Image, FLUX.2
Klein and Ideogram 4.6 share the FLUX.2 VAE, so a VAE file is "FLUX.2" (`LoadVAE·FLUX.2`, `Decode·FLUX.2`), and these families' samplers
and empty latents carry FLUX.2's latent port. The other generic nodes (`EncodeText`, `EncodeEdit`,
`EmptyLatent`, `Sample`, `Decode`, `Lora`, `EncodeImage` and so on) take their family from what is wired into them, by ports: a node takes the family
whose type takes, at its first wired input, the port its source gives (Encode text and Encode edit from their text
encoder, Sample from its model, Decode from
its VAE or from a FLUX.2 latent); failing that, the family whose type gives the port the node it feeds takes there
(an empty latent from its sampler). A file two families read (Qwen3-VL 8B: Qwen-Image 2.1's and Ideogram 4.6's text
encoder) takes the one that fits what its loader feeds. A port several families share settles nothing by itself (an image; a FLUX.2
latent feeding a generic node), except that a node feeding one family's node takes that family. Each becomes its
family's type, with its inputs: MOSS-Image's Sample has steps, CFG and the rest, FLUX.2 Klein's the same but
skip-layer guidance, MiniMax-H3's only a seed. A value for an input the family's node does not have is
left out (it stays in the file); a MiniMax-H3 model wired into a sampler fed MOSS-Image conditioning is a port error.
A file
that is not a model the engine runs is a problem on the loader's `file`, saying what it is (another part, another
family's or format, a LoRA); the wires from that loader are then not also called wrong. The catalog lists the types
the loaders resolve to (`LoadDiffusionModel·MOSS-Image`... with `resolves` and `family`): a graph never names them.
The file lists (`files`) give each model file's family, so a frontend checks the same way.

Results are reused by content: a node whose type, values and inputs' results are unchanged since the last job is not
run again. Ids play no part in that.

### Files, the clipboard, images

A **graph file** is the graph with its `layout`, kept by the engine in its graphs folder as `<name>.json`
(`save_graph`, `load_graph`); a `.json` dropped on the frontend opens the same way.

The **clipboard** holds the same form with only the copied nodes and the wires between them; pasting gives the nodes
new ids and leaves out wires from nodes that were not copied.

An **image** saved by Save image carries the graph that made it, as submitted (layout included): a PNG in an
uncompressed iTXt chunk with the keyword `pixelago`, a WebP or TIFF in its XMP as `<pixelago:graph>` (QOI carries
none). The frontend's `tests/golden` holds one of each, which it must always open. The frontend opens it from the Image tab ("Open its workflow") or
from a saved image dropped on the canvas (on a Load image node, it is uploaded as the node's image instead).

A **video** saved by Save video carries it in the MP4's metadata (`moov/meta`, of handler `mdta`) under the key
`pixelago`.

## 2. Draft 0

What engines and frontends wrote before version 1, and still read:

- no `pixelago` key;
- numbers from 0 to 2³²−1 only;
- choices by index (`"sampler": 1`);
- an input name the type does not have was ignored, and a value left out was missing;
- images carried no graph.

A draft-0 graph means the same under version 1, except that a value it leaves out now takes its default, and an
input name its type does not have is now an error.

## 3. How version 1 was decided

Building and running MOSS-Image and MiniMax-H3 graphs from the palette, saving and opening them, copying and undoing
(frontend F2 to F4) showed:

1. **One form for the engine, files and the clipboard works.** Frontends write the same JSON they submit; the
   layout rides beside it and the engine ignores it. Copy, paste, undo and files reuse one serializer.
2. **Ids as plain numbers work.** Uniqueness is the only rule, so pasting and merging only renumber.
3. **Whole numbers in engine units keep the core exact, but could not be negative.** A LoRA at negative strength
   could not be written.
4. **Choices by index were fragile.** `"sampler": 1` meant er_sde only while er_sde stayed second.
5. **Ignoring unknown inputs hid mistakes.** A renamed input, or a typo in a hand-written graph, was dropped without
   a word.
6. **A node type that gained an input broke old files.** A new required value input made every saved graph with that
   node fail "missing".
7. **Files name, never hold, their inputs.** A graph moves between machines only with its model files and uploaded
   images; a missing one shows in red in the frontend's drop-down, and the engine refuses the run,
   naming it. Kept as it is.
8. **Nothing said which format a file was.**
9. **An image did not know its graph.**

The six changes, each adopted as recommended:

| | Change | Instead of |
| --- | --- | --- |
| V1 | a version mark, `"pixelago": 1` | changing carefully without one |
| V2 | signed whole numbers, shifted for the core | decimals in files, which depend on the hints and round |
| V3 | choices by name | indexes, only ever adding at the end |
| V4 | unknown inputs are an error | ignoring them |
| V5 | values left out take the catalog's default | version numbers per node type |
| V6 | saved images carry their graph | images and graphs kept apart |

Not part of version 1: embedding input images in graph files; subgraphs. Groups, notes, node colours, reroutes, bypass,
mute, collapse and seed control came later in `editor`, with no new version.
