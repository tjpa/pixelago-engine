# The Pixelago protocol

How a client talks to a Pixelago engine: a frontend, a script, or an app of your own. It describes protocol 28.

A client opens a WebSocket, receives the engine's catalog of node types, submits graphs built from them, and hears
about each run as it happens. The graph itself is described in [graph-format.md](graph-format.md).

In Rust, the `pixelago-protocol` crate (`protocol/`) has every message as a serde type, and it also builds for
WebAssembly. In any other language, the JSON below is all you need.

## A first run

Connect to `ws://127.0.0.1:8190/`. The engine speaks first (`←` is the engine, `→` the client):

```
← {"type":"hello","protocol":25,"engine":"pixelago-engine 0.2.12","catalog":[...]}
→ {"type":"submit","id":1,"label":"lighthouse","graph":{"pixelago":1,"nodes":[...]}}
← {"type":"queued","re":1,"job":7,"ahead":0}
← {"type":"started","job":7}
← {"type":"accepted","job":7,"run":[1,2,4,5,6],"reused":[3]}
← {"type":"node_start","job":7,"node":4}
← {"type":"progress","job":7,"node":4,"step":1,"of":8}
← {"type":"preview","job":7,"node":4,"step":1,"w":128,"h":128}
← (binary: 128 x 128 x 3 bytes of RGB)
← {"type":"node_done","job":7,"node":4,"ms":2140}
← {"type":"image","job":7,"node":6,"path":"...","bytes":1532211}
← (binary: the image file, 1532211 bytes)
← {"type":"done","job":7,"ms":2980}
```

A graph with mistakes is answered `rejected` in place of `accepted`, naming the node and input of each problem.

## Connecting

### Addresses and TLS

The engine listens on one port, `127.0.0.1:8190` unless `--listen` says otherwise. The same port answers plain HTTP
requests with the browser frontend, when the engine was started with one (`--web`).

An engine started with a certificate (`--tls-cert`, `--tls-key`) takes `wss://` and `https://`. Connections from other
machines must then use TLS; connections from its own machine may also use `ws://`. Without a certificate nothing is
encrypted, the access token included, so use such an engine from other machines only over a network that encrypts,
such as a VPN.

### The access token

A connection from the engine's own machine may do anything. A connection from another machine receives `hello`, and
is then refused everything with the error code `no_access` until it shows the engine's access token:

```
→ {"type":"access","token":"..."}
← {"type":"access","write":true,"local":false}
```

- `write`: this connection may use the engine. False: the token was missing or wrong; you may try again.
- `local`: this connection is from the engine's own machine.
- `renew`: this connection may replace the token (below). Left out when false.

Any client may send `access` with an empty token to find out where it stands.

An engine that listens beyond its own machine makes a token at its first start and keeps it in its graphs folder as
`.token`, readable only by its owner. `--token <file>` uses the first line of a file instead. `--new-token` replaces
the kept token as the engine starts.

From the engine's own machine, `new_token` replaces the token at once, and is answered `token` with the new one. Every
connection from another machine is closed, after an `error` with the code `no_access`. It is refused when the token
came from `--token`. Jobs those connections had queued still run.

### Behind a proxy

A proxy on the engine's machine makes every connection look local. Start such an engine with `--require-token`: every
connection then needs the token, `local` is always false, and the token can only be replaced with `--new-token`. The
engine also treats a connection that carries a proxy's header (`Forwarded`, `X-Forwarded-For`, `X-Real-IP` or `Via`) as
one from another machine, but not every proxy adds one.

The proxy must pass WebSocket upgrades and the original `Host` header on.

### Web pages

A browser sends the page's `Origin` with a WebSocket, and the engine accepts only pages from its own address, so
another site open in the browser cannot use it. On a loopback address the page's host must also be a local name, unless
`--require-token` is on. A client that is not a browser sends no `Origin` and is not affected.

## Messages

Each text frame is one JSON object with a `type`. Three rules make a client last:

- **Ignore what you do not know:** message types and fields alike. New versions add; they do not change or remove.
- **Fields left out have a default:** mostly false, empty or zero. The tables mark optional fields with `?`.
- **Read codes, not wording:** `message` texts are English for people and may change.

### Matching answers to requests

Give a message an `id`, any whole number of your choosing, and the message that answers it carries `re` with that
number. That is its one answer, the first state after asking to watch something, or the `error` that refuses it.
What a job sends after `queued`, and later updates to whatever is watched, carry no `re`.

### Binary frames

Some messages announce a binary frame that follows.

- **From the engine** (`preview`, `image`, `video`, `image_data`, `file_data`): other text messages can come between
  the announcement and its frame. Keep a queue of announcements, give each binary frame to the oldest, and check its
  length.
- **To the engine** (`upload`, `put_chunk`): send the frame directly after its message. Its length must be the
  `bytes` announced. A frame may hold at most 64 MiB.

### Errors

A request the engine cannot act on is answered with an `error`: its `message`, and a `code` where there is one for it.

| Code | Meaning |
| --- | --- |
| `no_access` | the access token is needed, or this may only be done from the engine's machine |
| `unreadable_message` | malformed JSON, an unknown type, or a binary frame nothing announced |
| `no_folder` | the engine has no such folder |
| `not_found` | the job, run, graph or file is not there |
| `bad_name` | a name or path the engine does not take |
| `too_big` | more bytes than one message may carry |
| `unreadable_file` | the file is not what it was sent as |
| `no_picture` | (protocol 25) a video has no picture inside to show in its place (`get_image`) |

### Versions

`hello` carries the protocol's number. Each version only adds to the one before, so an engine at 27 has everything
that came earlier. Check the number before using something newer than you can rely on; the table at the end says which
version added what.

## The catalog

`hello` lists every node type the engine offers. A type has:

| Field | Meaning |
| --- | --- |
| `type` | the name a graph uses |
| `inputs`, `outputs` | in order; a wire names an output by its place in the list |
| `output` | the node is an end of the graph, such as Save image |
| `title`?, `category`?, `help`?, `kind`? | how to show it; `kind` is `loader`, `conditioning`, `sampling`, `image`, `modifier`, `text`, `output` or a later one |
| `volatile`? | its results are never reused from the cache |
| `resolves`?, `family`? | the engine puts this type in place of the generic loader `resolves` for files of `family`. Do not offer it as a node, or name it in a graph |

An output has a `name` and a `port`, a number for its type of wire. A wire may join an output and an input of the same
port.

An input has a `name` and a `kind`, with that kind's own fields:

| `kind` | Fields | Value in a graph |
| --- | --- | --- |
| `wire` | `port`, `required` | `[node id, output number]` |
| `num` | `lo`, `hi` | a whole number |
| `text` | | a string |
| `enum` | `n`; its names in `choices` | a choice's name |

The rest of an input's fields are hints for showing it, all optional: `label`, `help`, `default`, `decimals` (a value
of 250 with 2 decimals is shown as 2.50, and still sent as 250), `step`, `slider`, `multiline`, `choices`, `folder`
(the value names a file `list_files` gives for this folder), `image` (it names an image in the input folder),
`unused_when` (the value has no effect while the named input is wired), and `only_when` (`[input, [choice numbers]]`:
it has an effect only with one of those choices). `needed_with` is more than a hint: an optional wire with it has to be
connected once any input it names is, or the graph has a `missing_input` problem there.

## Running graphs

### Requests

| Message | Fields | Answer |
| --- | --- | --- |
| `submit` | `graph`, `label`? | `queued`, then the job's messages |
| `cancel` | `job` (any connection's) | `cancelled` if it was waiting; `stopping` if it is running, and later `interrupted` |
| `watch_queue` | | `queue` now and at every change, and `ran` as each run ends |
| `pause_queue` | `paused` | `queue` (protocol 26) |
| `move_job` | `job`, `to` (its place among the waiting, from 0) | `queue` |
| `list_history` | | `history`: the last 500 runs, newest first |
| `get_run` | `job` | `run_graph` |

Jobs from all connections share one queue and run one at a time. A job's messages go only to the connection that
submitted it. If that connection closes, the job still runs and its images are still saved.

A graph may carry `targets`, a list of node ids: only those nodes, and what they need, are then run.

### A job's messages

Each carries `job`. A job ends with exactly one of the last four.

| Message | Fields | Meaning |
| --- | --- | --- |
| `queued` | `ahead` | jobs waiting before it, not counting a running one |
| `started` | | its turn came |
| `accepted` | `run`, `reused` | the ids of the nodes that will run, and of those taken from the cache |
| `node_start` | `node` | |
| `progress` | `node`, `step`, `of` | |
| `preview` | `node`, `step`, `w`, `h` | the image so far; a frame of `w * h * 3` bytes of RGB follows |
| `notice` | `node`, `text` | something the person should know while it runs |
| `text` | `node`, `text` | a text the node shows |
| `image` | `node`, `path`, `bytes`, `input`? | an image was saved; its file follows as a frame. With `input` (protocol 23) it is only shown, not saved: Compare images' two, as PNG, by the input each came in by (`image_a`, `image_b`), and `path` is empty |
| `video` | `node`, `path`, `name`, `bytes`, `size`, `w`, `h`, `frames`, `fps`, `sound`? | a video was saved (protocol 25); its first frame, a JPEG of `bytes`, follows as a frame. The file is an MP4 of `size` bytes, `name` in the output folder: get it with `get_file` when it is wanted |
| `output_file` | `node`, `path`, `name`, `size` | a sound or a text was saved (protocol 27). `get_file` gets it from the output folder by its `name` |
| `node_done` | `node`, `ms` | |
| `stopping` | | it will stop before its next node or sampler step |
| `rejected` | `errors`, `problems`? | the graph has problems and nothing runs; `done` follows |
| `done` | `ms` | |
| `failed` | `error`, `node`?, `code`? | `node`: the one that was running |
| `interrupted` | | it was stopped; what it had finished stays in the cache |
| `cancelled` | | it was cancelled before it started |

`failed` has one of these codes: `out_of_memory`, `gpu`, `node` (inputs the node cannot run with), `model_file`,
`file` (reading or writing one failed) or `internal` (a bug in the engine).

Each of `problems` is `{node?, input?, message, code?}`:

| Code | Problem |
| --- | --- |
| `no_output` | the graph has no output node |
| `unknown_type`, `resolved_type` | a type the engine does not offer; one it resolves itself, where the generic loader belongs |
| `duplicate_id` | two nodes share an id |
| `wrong_inputs`, `unknown_input` | inputs that are not the type's |
| `missing_input` | a required input has no wire |
| `dangling_wire`, `no_such_output`, `wrong_wire` | a wire from a missing node, from a missing output, or between different ports |
| `cycle` | the wires go round in a loop |
| `wrong_value`, `out_of_range` | a value of the wrong kind; one outside its range |
| `no_file`, `missing_file` | no file chosen; the file is not there |
| `model_file` | the file is no model or LoRA the engine runs |
| `wrong_model`, `unsupported_model` | models that do not go together; one the engine has no such node for |
| `newer_format` | the graph's format is newer than the engine reads |

### The queue and the history

- `queue`: `running`? and `waiting`, each job as `{job, label?, mine?, submitted}`, and `paused`?.
- `ran`: `run`, a run's summary.
- `history`: `runs`, a list of summaries.
- `run_graph`: `run` and the `graph` it ran.

A summary is `{job, label?, submitted, ms, outcome, error?, images?, videos?, files?}`. `outcome` is `done`, `failed`, `interrupted` or
`rejected`, and `images`, `videos` and `files` (sounds and texts) are names in the output folder. Times called `submitted` are milliseconds since 1970.

`pause_queue` with `paused` true starts no more graphs until it is sent with false. The running job ends as it would,
new jobs join the queue, `chat` is still answered, and `free_memory` acts once nothing runs.

Waiting jobs outlive the engine. When it starts again they wait in the same order, with the job that was running first,
and the queue is paused if there are any. An engine started with `--resume-queue` goes on by itself instead, unless
the queue was paused; a job it has stopped on twice is then not started again, but fails. These jobs belong to no
connection, so what they save is found through `ran`, the history and the output folder. A `chat` is not kept.

### What a run would reuse

`watch_cache` is answered `cache` now and after each run: `{keys, texts}`, what the engine has cached. A frontend can
use it to mark the nodes a run would not have to repeat. Matching a graph against the keys takes the graph core
(`pixelago_protocol::graph_core`), so this is practical only for clients that can use the Rust crate.

## Images and graph files

| Message | Fields | Answer |
| --- | --- | --- |
| `list_files` | `folder` | `files`: `folder`, `names`, `families`? |
| `upload` + frame | `name`, `bytes`, `to`? | `uploaded`: `name`, and `file`, the name Load image or Load audio takes |
| `get_image` | `folder` (`input` or `output`), `name`, `max`? | `image_data` + frame: `folder`, `name`, `max`, `w`, `h`, `bytes`, `full` (the image's own `[width, height]`, protocol 24) |
| `save_graph` | `name`, `graph` | `saved`: `name` |
| `load_graph` | `name` | `graph_file`: `name`, `graph` |

- **`list_files`** takes a model folder (`diffusion_models`, `text_encoders`, `vae`, `loras`), `input`, `sounds`
  (the input folder's sounds that Load audio reads), `videos` (its videos that Load video reads), `output` (newest first) or `graphs`. Model files are named with their folder, as a graph
  names them: `vae/x.safetensors`. For a model folder, `families` says for each file `{"Ok": family}`, `{"Err": why it does
  not run}` or null.
- **`upload`** without `to` keeps an image, a sound or a video (a file Load audio or Load video reads) under a name made from its content. With `to`, a folder in the input folder
  ("" is the top), the file keeps its own name. If a different file has that name, it goes beside it as `name copy`,
  `name copy 2`...; if the same file is there under one of those, that one is used. `file` says which it is.
- **`get_image`** shrinks the image so that neither side exceeds `max`; 0 sends it as it is. For a video it sends the
  picture Save video puts inside the file (its first frame, at most 640 a side), with `full` the video's own size; a
  video without one is answered with the error `no_picture`.
- **`save_graph`** replaces a graph of the same name. A graph's name is its path in the graphs folder without `.json`,
  such as `animals/fox`.

## Managing files

The engine has four folders, called roots: `graphs`, `models`, `input` and `output`. A path is relative to its root,
with `/` between parts. Parts hold letters, digits, spaces, `-`, `_` and `.`, and do not start with a dot. Nothing
reaches outside a root.

| Message | Fields | Answer |
| --- | --- | --- |
| `watch_folder` | `root` | `folder` now and at every change: `root`, `entries`, `free`? |
| `move_files` | `root`, `paths`, `to`, `rewrite`? | `moved`: `root`, `moves` (`[from, to]` pairs), `rewritten`? |
| `rename_file` | `root`, `path`, `name`, `rewrite`? | `moved` |
| `new_folder` | `root`, `path` | `made`: `root`, `path` |
| `duplicate_file` | `root`, `path` | `made` |
| `copy_files` | `from_root` (`output`), `paths`, `root` (`input`), `to` | `copied`: `root`, `copies` (`[from, to]` pairs) |
| `delete_files` | `root`, `paths` | `deleted`: `root`, `paths`, `trash`? |
| `model_uses` | | `model_uses`: `uses`, the saved graphs that name each model |
| `watch_trash` | | `trash` now and at every change: `items`, `settings` |
| `restore_trash` | `ids` | `trash` |
| `empty_trash` | `ids`? (none: everything) | `trash` |
| `set_file_settings` | `settings`: `{trash, keep_days}` | `trash` |

- An entry is `{path, dir?, size, modified, family?}`. `free` is the bytes left on the disk.
- `moved` and `deleted` also go to every connection watching the root, so each can follow its open files.
- With `rewrite`, saved graphs that name a moved model (in an input that takes a model file) are changed to its new name;
  `rewritten` lists them.
- A file that a waiting or running job needs is not moved or deleted.
- If one of several files cannot be moved or deleted, none is, and the answer is `error`. Should the disk fail part way
  and some have gone for good, the watchers (the asker too) are sent `moved` or `deleted` for those, before the `error`.
- A trash item is `{id, root, path, dir?, size, trashed}`. With `trash` false in the settings, files are deleted at
  once. `keep_days` 0 keeps them until the trash is emptied.

### Large files

Files of any size go in pieces of at most 8 MiB, and can carry on after a lost connection.

**To the engine** (into `models` or `input`): `put_file` (`root`, `path`, `size`) is answered `put_at` (`root`, `path`,
`offset`, `size`, `done`?). Send the piece that starts at `offset`: `put_chunk` (`root`, `path`, `size`, `offset`,
`bytes`, and `sha256` of the piece in lowercase hex) and its frame. Each is answered `put_at` with the next offset,
until `done`. `cancel_put` (`root`, `path`, `forget`?) stops; with `forget`, what came is deleted.

A `path` that is taken is refused. To have the file kept in any case, add `ends` to `put_file` (protocol 28): the SHA-256
of its first and of its last MiB, in lowercase hex (of all of it, twice, if it has no more). `put_at` then says in `path`
what the file is called: another name beside it if a different file has the one asked for, as with `upload`. A file of that
size with those ends is taken to be the same: `put_at` is `done` at once and nothing needs to be sent.

**From the engine:** `get_file` (`root`, `path`, `offset`?) is answered `file_data` (`root`, `path`, `size`, `offset`,
`bytes`) and the piece. Ask again from the next offset until you have `size` bytes.

### Fetching models

The engine can download a model file itself. `fetch` takes `path` in the models folder (a `.safetensors` file), `url`
(https, or http on the engine's own machine), `size`? and `sha256`?. Fetches run one at a time and carry on after a
restart.

`fetch`, `stop_fetch` (`path`, `forget`?) and `watch_fetches` are answered `fetches`: `items`, each `{path, url, size?,
sha256?, done, rate, state, error?}`. `state` is `waiting`, `resuming`, `fetching`, `stopped`, `done` or `failed`.
After `watch_fetches` it comes again as they change. `stop_fetch` for a `path` not on the list changes nothing.

## Chat with a language model

`chat` asks a language model in the models folder for the next turn of a conversation. It waits in the same queue as
graphs, and is not kept in the history.

| Field | Meaning |
| --- | --- |
| `model` | the file, such as `text_encoders/x.safetensors` |
| `messages` | each `{role, content?, thinking?, calls?, images?}`; `role` is `system`, `user`, `assistant` or `tool` |
| `tools`? | each a JSON text: `{"type":"function","function":{"name","description","parameters"}}` |
| `options`? | `thinking`, `effort` (`low`, `medium`, `xhigh`), `max_tokens`, `temperature`, `top_k`, `top_p`, `seed` |
| `label`? | what the queue calls it |

`images` are names in the input folder, or in the output folder after `output/`.

It is answered `queued` and `started`, then `chat_delta` (`job`, `thinking`, `text`) as the turn is written, then
`chat_done` with the whole of it: `thinking`, `content`, `calls`? (each `{name, arguments}`, the arguments as `[name,
value]` pairs), `finished` (false: it reached its length), `prompt_tokens`, `prompt_run`, `generated` and `ms`. `done`
ends the job, as `failed` or `interrupted` may. To carry on after `calls`, send the conversation again with the
assistant's turn and a `tool` message for each call, in order.

## The engine itself

| Message | Fields | Answer |
| --- | --- | --- |
| `watch_system` | | `system` every second: `cpu`, `ram_used`, `ram_total`, `gpu`?, `vram_used`?, `vram_total`?, `gpu_temp`? |
| `watch_log` | | `log`: `lines`, the last 500, then each new one |
| `free_memory` | | `unloaded` once no job is left: `models`, `host_mb`, `gpu_mb` (each `[before, after]`) |
| `memory_settings` | `idle_unload`?, `release_text_encoders`? | none |
| `watch_variables` | | `variables` now and when another connection saves: `library` |
| `save_variables` | `library` | `variables` |
| `access` | `token`? | `access`; see [The access token](#the-access-token) |
| `new_token` | | `token`; see [The access token](#the-access-token) |

- Loads are in percent and memory in bytes.
- An error's line in the log reads `<source>: error: <text>`.
- `idle_unload` is the seconds without a job after which models are unloaded (0: never). `release_text_encoders`
  unloads each text encoder after its last use in a job. Both are one setting for the whole engine.
- The variables library is one JSON document the frontends share. The engine keeps it and never reads inside it.

## What each version added

| Protocol | Added |
| --- | --- |
| 1 | the catalog's hints, `list_files`, `upload`, `preview`, `problems` |
| 2 | `get_image`, `save_graph`, `load_graph` |
| 3 | graph format 1 |
| 4 | a node type's `kind` |
| 5 | the shared queue and the history |
| 6 | `watch_cache` |
| 7 | `watch_system` |
| 8 | a graph's `targets` |
| 9 | generic loaders and model families |
| 10 | `watch_log` |
| 11 | `free_memory`, `memory_settings` |
| 12 | `notice`, `text` |
| 13 | `id` and `re` |
| 14 | `chat` |
| 15 | the variables library |
| 16 | `access`, managing files, the trash, `upload`'s `to` |
| 17 | large files in pieces |
| 18 | fetching models |
| 19 | the token needed for any use from another machine, not only for changing files |
| 20 | error codes |
| 21 | error lines marked in the log |
| 22 | `new_token`, and `renew` in `access` |
| 23 | `input` in `image`: images shown and not saved |
| 24 | `full` in `image_data`: the image's own size |
| 25 | `video`, and `videos` in a run's summary |
| 26 | `pause_queue`, `paused` in `queue`, and jobs that wait through a restart |
| 27 | `output_file`, and `files` in a run's summary |
| 28 | `ends` in `put_file`: a large file kept beside another of its name, or found there already |

How each came about, with measurements and the tests that cover it, is in [protocol-history.md](protocol-history.md).
