# How the protocol came to be

What each version added, in order, with why, what was measured and which tests cover it. Each version only added to
the one before. [protocol.md](protocol.md) describes the protocol as it is now; this is for people working on the engine.

## Protocol 1 (the frontend's F3)

Protocol 1 adds to protocol 0 without changing it (new fields are optional, new messages new types):

- **UI hints in the catalog**: each node type's title, palette category and description; each input's label, help,
  default, decimals (CFG 250 is shown as 2.50), step, slider, multiline, choice names, the folder a file input
  lists, and the wire whose connection makes a value unused (`unused_when`: Empty latent's width and height while an
  image is wired; `nodes::type_ui`, `nodes::input_ui`).
- **File lists**: `list_files` answers the `.safetensors` files under a models folder (diffusion_models,
  text_encoders, vae, loras), named as the loaders take them, or the PNGs in the input folder.
- **Uploads**: an `upload` message and the PNG as the next binary frame; the engine checks it decodes, keeps it as
  `uploads/<hash>.png` in the input folder (equal images share a file), and answers the name LoadImage takes.
- **Live previews**: after each MOSS-Image sampler step, the denoised estimate turned to RGB with FLUX.2's latent-to-RGB
  factors (1/8 of the image's sides; the `moss_preview` kernel), sent as a `preview` message and the raw RGB as a binary
  frame. `tests/ops.rs` checks the kernel against a CPU version of the formula.
- **Problems by node**: `rejected` carries each problem as `{node, input, message}` beside the text, and `failed`
  names the node that was running.

`tests/server.rs` covers the hints, file lists, uploads (a repeated image, a non-PNG, a short frame) and previews.

## Protocol 2 (the frontend's F4)

Two more additions:

- **Images by name**: `get_image` answers a PNG from the output or input folder (names outside the folder refused),
  scaled down by a box filter so neither side exceeds `max` when asked (`png::shrink_rgb`, `png::encode_rgb`); the
  gallery and the Load image nodes' images use it. `list_files` lists "output" newest first.
- **Graph files**: `save_graph` and `load_graph` keep any JSON as `<name>.json` in the graphs folder
  (`--graphs <dir>`, default `graphs`; names of letters, digits, spaces, `-`, `_` and `.`, not first), and
  `list_files` lists "graphs" by name. The frontend's files are the graph JSON with a `layout` beside it, which the
  engine ignores when it runs one.

`tests/server.rs` covers both, including refused names and paths.

## Protocol 3: graph format version 1

The graph format (docs/graph-format.md) was fixed as version 1: a version mark (`"pixelago": 1`; a newer one is
refused), signed numbers (shifted into the core's unsigned range by the host, so the core's laws are unchanged; a
LoRA's strength now goes to −10.00), choices by name, input names a type does not have reported as problems, values
left out taking the catalog's defaults (a choice without one takes its first), and the graph, with any keys a frontend
adds, written into each saved PNG as an iTXt chunk (`png::encode_rgb_text`, `png::read_text`). Draft-0 graphs are
still read. `node_args` holds the reading rules, with unit tests (then in `exec.rs`; since the check in the frontend,
`pixelago_protocol::graph_core::node_args`); `tests/server.rs`, the protocol crate and
`png.rs` test the rest.

## Protocol 4

Each node type in the catalog carries its kind (`NodeTypeSpec::kind`: loader, conditioning, sampling, image, modifier
or output; `nodes::type_kind`), which frontends colour its header by. Optional, like every addition.

## Protocol 5: the queue and the history (the frontend's V4)

- **The queue is shared**: one queue for every connection, as before, but now any connection can see it and act on
  it. `watch_queue` is answered `queue` (the running job and the waiting ones, in order, each with its label, when it
  was submitted, and `mine` for the connection's own) now and whenever the queue changes, and `ran` as each run ends.
  `move_job` puts a waiting job at a position among the waiting; `cancel` takes any connection's job, and the job's
  own connection hears `cancelled` or `stopping` too (before, only the owner could cancel). `submit` may carry a
  `label`. A connection that does not watch hears exactly what it did under protocol 4.
- **The history**: each run that ends (done, failed, stopped or rejected) is kept with its graph, label, times and the
  images it saved (as names in the output folder) in `<output>/history.jsonl`, one JSON line a run, the last 500
  (`server::HISTORY_KEEP`; the file is rewritten when it holds a fifth more). `list_history` answers the summaries,
  newest first; `get_run` one run with its graph. Job numbers carry on from the history after a restart, so they never
  repeat in it.

`tests/server.rs` covers the queue (five jobs: one moved, one cancelled from another connection, the rest run in the
new order, each reported, then listed and fetched) and the changed cancel rule; a unit test in `server.rs` covers the
history file (the cap, the rewrite, reopening, a bad line skipped, job numbers).

## The check in the frontend (the frontend's V5)

The frontends now show a graph's problems while it is edited, as the engine would report them after Run:

- **The core's `check`**: the errors of a request, found as the planner finds them but without making a plan. Law
  `check_agrees`: for every request the check's errors are exactly the planner's, in the same order, and none when
  the planner makes a plan.
- **Reading a graph is shared**: the request types, their line format, `node_args` (now over the catalog the
  frontends get, `NodeTypeSpec`), the problems found reading a graph and the core's errors in words
  (`describe`) moved from `graph.rs` and `exec.rs` into `pixelago_protocol::graph_core`, which the engine re-exports.
  The engine adds only what checking does not need: model sizes, image files' stamps, the cache and the residents.
- `tests/check.rs` runs the shared request through the core's check on a valid graph, an unknown input, and a graph with
  five problems whose answer is the engine's own, word for word. The server now serves `.mjs` as JavaScript.

## Protocol 6: cache marks (what a run would reuse, before Run)

The frontends mark, while a graph is edited, the nodes the engine would take from its cache, as the engine marks
them once a run is accepted ("cached").

- **Cache keys by content.** The core's keys (type, literals, sources' keys) hold texts as the engine's interned ids,
  which a frontend cannot know. `watch_cache` is answered `cache` now and after each run (anyone's, before that job's
  last message): the keys the cache holds, with each text token an index into a `texts` list sent alongside
  (`graph_core::share_cache`, from `Executor::shared_cache`). A frontend reads its graph against them
  (`graph_core::marks_request`): a text the cache holds gets its index, any other a new one past them, so the keys
  match exactly when the engine's would. An input image's text carries the file's modification time and size after
  a NUL, matched by the name before it; a file changed on disk since the last run therefore still shows as cached
  until the next run sees the new stamp. Each catalog type now says if it is `volatile` (none are yet).
- **The core's `reuse`**: the nodes the planner would reuse, computed as it computes them but without planning memory
  (sizes and budget do not change what is reused). Law `reuse_agrees`: for every request, `reuse` names exactly the
  plan's reuse steps, in step order, and none when the planner refuses the request. `graph_core::Marks` holds the
  check's answer and the reused nodes (their positions in the request).
- **What is marked**: the nodes a run takes from the cache, which are the frontier nearest the changed node. After a
  run, editing only Save image's prefix marks Decode: the nodes behind it are not needed at all, so they are neither
  run nor reused (law steps_only_live) and get no mark, as after Run.
- `tests/cache_marks.rs` runs the frontend's request through the core's check and reuse, and the engine's (its own
  text ids, its cache kept as the executor keeps it) through the planner: after a run, a changed prefix, a changed prompt, a text
  the engine saw before, and an input image, the nodes marked are exactly those the next plan reuses.
  `tests/server.rs` covers `watch_cache`. The law tests check `reuse_agrees` on their random requests, which include
  refused graphs against a useful cache (an output node's id repeated).

## Protocols 7 to 10

- **Protocol 7, the machine's load**: `watch_system` is answered `system` once a second: CPU, memory, and the GPU's
  load, memory and temperature where NVML is there (`src/system.rs`).
- **Protocol 8, running up to chosen nodes**: a submitted graph may carry `targets` (node ids), which count as outputs
  for that run; the frontend sends only them and the nodes they need.
- **Protocol 9, generic loaders and model families**: a graph names the generic loaders (LoadDiffusionModel...), and
  checking or running it puts in its place the type its file's family resolves to (`graph_core::resolve`); a catalog
  type says which generic loader it `resolves` and for which `family`, and `files` for a model folder carries each
  file's family, or why the engine does not run it (`src/formats.rs`).
- **Protocol 10, the engine's log**: `watch_log` is answered `log` with the last 500 lines the engine logged, then with
  each new line, so a frontend that did not start the engine shows them too.

## Protocol 11: freeing memory

`free_memory` unloads the models the engine holds, from GPU memory and from host memory: at once when no job runs,
else when the queue has emptied. The resident models are evicted and every model is dropped from the executor's
cache (its weights go with their last handle), the GPU memory pool's cache goes back to the driver, and on Linux
glibc's freed heap goes back to the system (`malloc_trim`). What the models made (encoded prompts, latents, images)
stays cached, so the next run loads only the models. The connection that asked is answered `unloaded` (how many
models, and the MB of host and GPU memory the weights held before and after); watchers of the cache hear the new
cache. `memory_settings` sets the rest, one setting for the engine (the last connection to send it sets it; the
app sends its own as it connects: Preferences > Engine): `idle_unload`, seconds, unloads the same way once no job has
run for that long since the last ended (once: not again until a job runs; 0, the default, never); and
`release_text_encoders` (off by default) has each job release a text encoder after the last node that uses it (its
loader's output leaves the cache, it leaves the GPU, and its weights go): less memory while sampling, the prompts it
encoded reused from the cache, a new prompt loading it again. Images are unchanged either way. On the RTX 5090 a
run then holds 4.5 GB of GPU memory after Z-Image Turbo nvfp4 instead of 11.6, 9.4 instead of 15.9 after Klein 9B's
edit; as on a 12 GB card with 16 GB of RAM (`examples/ballast`, `PIXELAGO_RAM_RESERVE_MB`), 8.7 GB of RAM instead of
11.2 after Klein 9B's edit (peak 9.4 instead of 11.8), 4.8 instead of 10.2 after MOSS-Image's edit (whose peak is
while encoding, unchanged), none instead of 7.1 after Z-Image; a first run 0.2 to 1 s slower, a warm one the same. Idle unloading, on the RTX
5090 after a Z-Image Turbo run: 17.8 GB of GPU memory before, 0.7 GB after (the CUDA context).

## Protocol 12: notices and texts

A job may send `notice` (something about a node's run the person should know while it runs: a generation that is
slow on this machine, and why) and `text` (a text a node shows: Show text), each naming its node.

## Protocol 13: request ids

A message may carry `"id"` beside its `"type"` (a number of the client's choosing), and each message the engine
sends in answer to it carries `"re"` with that number: `queued` for a `submit`, the one answer of `list_files`,
`upload`, `get_image`, `save_graph`, `load_graph`, `list_history`, `get_run`, `free_memory`, `cancel` and
`move_job`, the first `queue`, `cache` or `log` after asking to watch, and the `error` that refuses any of them (a
message that cannot be read included, when its id can). What a job sends after `queued`, and what goes to every
watcher, carries none. So a client matches an answer or a refusal to what it asked by number, not by a name both
might share or by the error's wording. A message without an id is answered as before.

## Protocol 14: chat

`chat` asks a language model (a Qwen3.5-family file in the models folder, named as Load text encoder names it) to
answer a conversation: its `messages` (each with a `role`: system, user, assistant or tool; its `content`; an
assistant's `thinking` and `calls`; a user's `images`, file names in the input folder, or the output folder after "output/"), the
`tools` it may call (each a JSON text, `{"type": "function", "function": {...}}`, its key order kept) and `options`
(`thinking`, on by default; `effort`, xhigh, medium or low, for a model whose template takes one; `max_tokens`, 8,192
by default; `temperature`, `top_k`, `top_p`, 1.0, 20 and 0.95 by default; `seed`). It is queued like a job:
`queued`, `started`, `chat_delta` as the answer is written (its `text`, and whether it is `thinking`; a tool call's
text comes as the model writes it), then `chat_done` with the whole answer: its `thinking`, its `content` (the text
before any call), its `calls` (each a `name` and its `arguments` as [name, value] pairs in the order written, a value
that is not text read as JSON), whether it `finished` by itself, its tokens (`prompt_tokens`, `prompt_run`,
`generated`) and its `ms`; then `done`. `cancel` stops it (`interrupted`). A chat is not kept in the history.

The conversation is written as the model's release writes it: the file's `chat_template` metadata says which way
(Qwen3.8's, with a reasoning effort and every turn's thinking kept, or Qwen3.5's, the default). The answer is held to
the tool-call format while it is generated: each token must keep it a beginning of an answer that holds to it (calls
of the tools there are, with their own parameters, the required ones given, nothing after the calls), and the turn
may end only where it is complete. The graph's resident models leave the GPU first; the model holds what fits of
itself. The state after the conversation so far is kept, so a turn that continues it runs only what it adds; images
it has already seen are not seen again. On the RTX 5090, Qwen3.8-27B W4A8: about 85 tokens a second with its MTP layer
drafting; a turn after tool results runs 200 to 300 of its 2,000 prompt tokens in about 1 s.

## Protocol 15: the variables library

`watch_variables` is answered `variables` with the library the engine keeps (`null` before any was saved), and again
whenever another connection saves it; `save_variables` keeps a new one (any JSON: its form is the frontends', the
engine never reads inside it) and is answered `variables` with it. It is kept in the graphs folder as
`.variables.json`, written beside and then moved over the old; files whose names start with a dot are left out of
the graphs' list. So the browser and the native app, on one engine, share the person's global variables and
environments.

## Protocol 16: managing files

The graphs folder can be managed from any frontend, including one on another machine: `watch_folder` is answered
`folder` with its tree (every file and folder, a folder's size the sum of what it holds), and again whenever it
changes, by the engine or not (the `notify` crate's file-system notices, gathered for 200 ms; a 2 s poll where
notices are not to be had). `move_files`, `rename_file`, `new_folder`, `duplicate_file` and `delete_files` change it
and are answered `moved`, `made` or `deleted`; moves and deletes are told to every connection watching it, so open
tabs follow their files. Graphs may now live in folders: a graph's name is its path without ".json" (`animals/fox`).
Names are checked part by part (letters, digits, spaces, `-`, `_` and `.`; not starting with a dot; no Windows device
names), and nothing leaves the folder, through `..` or a link.

Deleting goes to a trash, `.trash` in the folder (each item under its own id, with an index of where it came from),
or at once, as the file settings say; `watch_trash` is answered `trash` (the items, newest first, and the settings)
whenever either changes, `restore_trash` puts items back (beside, as "name restored", if their place is taken),
`empty_trash` deletes them for good, and `set_file_settings` chooses between the trash and deleting at once, and how
many days the trash keeps things (checked hourly). The settings are kept in the graphs folder as `.files.json`.

The models folder is managed the same way (root `models`), within its model folders (`diffusion_models`,
`text_encoders`, `vae`, `loras`), which stay where they are and hold only `.safetensors` files; its `folder` entries
carry each model's family when it can be read. A model that a running or waiting job uses is not moved, renamed or
deleted (the answer says which job); one that is moved or deleted is let go from the cache, the results made from it
with it. `model_uses` is answered `model_uses`, each model path with the saved graphs that name it. A move or rename
with `rewrite` also rewrites the saved graphs that name the model, each written whole and then swapped in, and `moved`
lists them in `rewritten`.

The input and output folders are managed the same way (roots `input` and `output`): they list the images, sounds and
videos `file_kind` knows (by extension), and a name keeps one of those extensions. `copy_files` copies outputs into a
folder of the input folder (answered `copied`, each `[from, to]`; a file of the same name and content there is used as
it is, another goes beside it as "name copy"); it is the one copy between roots. `upload` with `to` keeps a file under
its own name in that folder of the input folder, which needs the right to change files. An input a running or waiting
job loads is not moved, renamed or deleted, and one moved or deleted is let go from the cache. In every root, a folder
holding only files the root does not list (another program's, in a folder they share) is left out of the tree, and a
folder holding any is not deleted.

A connection from the engine's own machine may change files; one from elsewhere only after `access` with the engine's
token (answered `access`, with `write` and `local`). Reading the folders, running jobs and seeing images are as
before. An engine listening beyond its own machine makes a token at its first start and keeps it in the graphs folder
as `.token` (its log names the file, never the token); `--token <file>` reads it from a file instead.

## Protocol 17: large files

Files of any size can be put into the models and input folders and got from every root, a piece at a time
(`PIECE`, 8 MiB). `put_file` (root, path, size) is answered `put_at` with how much of it has already come: what comes
is kept in a hidden `.name.part` beside the file, which no list shows, so a put cut off by a lost connection or a
stopped app carries on from where it ended, from any connection. Each piece is `put_chunk` (its offset, length and
SHA-256) followed by the bytes as a binary frame; it is written only where the part ends and only if its SHA-256
matches, then flushed to disk, and answered `put_at`. Once whole, a model is opened as one and deleted if it is not;
then the part is renamed into place, and the folder's watchers are told. A put that would not fit on the disk, or
whose file is there already, is refused; `cancel_put` stops one, and with `forget` deletes what came. Putting needs
the right to change files.

`get_file` (root, path, offset) is answered `file_data` (the file's size, the offset and the piece's length) and the
piece as a binary frame, for any file the root lists; getting needs no more than reading. `folder` now carries `free`,
the bytes free on the folder's disk, where the engine can tell.

## Protocol 18: fetching models

The engine fetches model files from an address itself, so a remote app need not pass them through. `fetch` (path in
the models folder, url, and the size and SHA-256 when known) queues one; the address must be https, or plain http to
the engine's own machine. Fetches run one at a time, in order, into the same hidden `.name.part` a put uses, asking
for only the rest of a part already there, so a fetch cut off by a lost connection or a stopped engine carries on.
The queue is kept in the graphs folder as `.fetches.json`. Room is checked when the size is known and again when the
answer's headers come; once whole, the size and SHA-256 are checked and the file is opened as a model, then the part
is renamed into place and the folder's watchers are told. Only `.safetensors` files are fetched, into a model folder.

`watch_fetches` is answered `fetches` (each item's path, url, size, bytes done, rate, state and error), and again as
they change, at most twice a second while one runs. `stop_fetch` stops a waiting or running one (it can be fetched
again, carrying on), takes an ended one off the list, and with `forget` also deletes its part. Fetching needs the
right to change files.

## Protocol 19: the token for any use

A connection from another machine is sent `hello` and answered `error` (`no_access`) to anything but `access` until it
has shown the token; before, it could run jobs and read files without it.

## Protocol 20: error codes

`error`, `failed` and each problem of `rejected` may carry a `code`, a stable name beside the English message.

## Protocol 21: error lines

An error's line in the log is marked `<source>: error: <text>`, in `log` and in the log file alike.

## Protocol 22: replacing the token

`new_token`, from the engine's own machine, replaces the token the engine made and closes the connections from other
machines, whatever still holds their channels (a job running, the log watched). `access` says with `renew` whether it
may be asked for. With it came TLS (`--tls-cert`, `--tls-key`: `src/tls.rs`), `--new-token` and `--require-token`, the
token's file readable by its owner only, and tokens drawn from the system's random source directly (`src/access.rs`).
`tests/server.rs` covers replacing a token, a given token, proxies and TLS.

## Protocol 23: images shown, not saved

Compare images sends its two images as `image` messages with an `input` (`image_a`, then `image_b`) and an empty `path`:
each a PNG at its own size, with its transparency, for the node to show. Nothing is written to the output folder, and a
run's history lists only what it saved. A frontend that doesn't know `input` shows the last of the two as the node's
image.

## Protocol 24: an image's own size

`image_data` says the image's own width and height as `full`, however small it was asked for, so a frontend can say how
large a file is beside its thumbnail.

## Protocol 25: videos

`video` tells of a video a node saved: its path, size on disk, sides, frames, frame rate and whether it has sound. What
follows it is a JPEG of the first frame, not the file, which can be hundreds of megabytes and is wanted only when
someone plays or keeps it: `get_file` gets it in pieces, by the `name` it has in the output folder. The file carries a
small JPEG of that frame too, which `get_image` answers with, so a folder of videos is shown without a video decoder
on either side; a video that has none is the error `no_picture`. A run's summary lists its `videos` beside its `images`.

An input may carry `needed_with`, the names of other inputs: an optional wire that has to be connected once one of them
is (Encode video prompt's latent and VAE, with a first or last frame wired).

## Protocol 26: pausing the queue

`pause_queue` holds back the graphs that wait, and `queue` says so with `paused`. A conversation still runs, since
someone is waiting for its answer, and memory asked for is freed although jobs wait: a pause is often for something else
to have the card.

The jobs waiting are kept in `<output>/queue.jsonl` (`src/queue_file.rs`): a line for each change, so that adding a job
costs one line however many wait, rewritten when it has grown well past what it says and deleted when nothing waits. A
line cut short is skipped. An engine that finds jobs there starts paused: someone who opens the app the next day should
not find the card at work on what they had left. `--resume-queue` is for an engine nobody watches; it counts how often a
job was started, and gives one up after two stops, as a job that ends the engine would otherwise do so for ever.

## Protocol 27: sounds and texts

`output_file` tells of a file that is neither an image nor a video: Save audio's and Save text's. Nothing follows it, as
there is no picture to show; `get_file` gets the file. A run's summary lists them as `files`, and the output folder's
tree shows `.txt` files.

A FLAC has its workflow in the comment `pixelago`, and a WAV in a chunk `pxlo` before its samples
(`protocol/src/sound_text.rs` reads both).

## Protocol 28: large files under their own names

A file given to a node used to be named by a hash of its content, in `uploads`. People then could not tell their files
apart, in the node or in the list. `upload` with `to` already kept a file's own name; `put_file` refused one that was
taken, and only the engine can choose another without two frontends choosing the same.

`ends` has two hashes, not one, so that the first tells whether the hidden part of an earlier put is of this file: if not,
that part stays and the file goes beside it. Hashing a whole file of some gigabytes before it is sent would take as long as
sending it over a fast network. Two files of the same name and size that differ only in the middle are taken for one.

`upload` without `to` still names by content: it is for a frontend that may not change files. Workflows that name a file in
`uploads` go on working.

`src/files.rs` and `tests/server.rs` cover the names, a file found again and one carried on.
