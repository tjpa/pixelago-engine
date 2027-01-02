//! The messages between Pixelago's engine and its frontends, as serde types: both sides compile against this one
//! definition. JSON text frames over a WebSocket; an image's PNG follows its `Image` message as one binary frame.
//!
//! Protocol 28 (`PROTOCOL`; see below for what each added). Client to server: `Submit` a graph (answered `Queued`), `Cancel` a job (`Cancelled`
//! if it was waiting, `Stopping` then `Interrupted` if it runs), `ListFiles` in a folder (`Files`), `Upload` an image
//! (its bytes follow as one binary frame; answered `Uploaded` with the name LoadImage takes), `GetImage` from the
//! output or input folder (`ImageData`, then the PNG), `SaveGraph` and `LoadGraph` in the graphs folder (`Saved`,
//! `GraphFile`). Server to client: `Hello`
//! (the protocol number and the node catalog, with UI hints) on connecting, then for each job `Started`, `Accepted`
//! (the node ids that run and those reused from the cache) or `Rejected` (the graph's problems), `NodeStart`,
//! `Progress`, `Preview` (then the RGB bytes), `NodeDone`, `Image` (then the PNG), and `Done`, `Failed` or
//! `Interrupted`. A message the server cannot act on gets `Error`.
//!
//! Each protocol only adds to the last: new fields are optional (left out when empty) and new messages are new types.
//! What a newer engine adds that this crate does not know is read, not refused: a message type as
//! `ServerMsg::Unknown`, an input kind as `InputKind::Unknown`, a fetch state as `FetchState::Unknown`; node kinds and
//! palette categories are plain names already.
//! `Feature` names what each protocol added; a frontend asks `supports(protocol, feature)` rather than comparing
//! numbers.
//! Protocol 1 added the catalog's UI hints, file lists, uploads, previews and problems by node; protocol 2 images by
//! name and graph files; protocol 3 graph format version 1 (docs/graph-format.md): the version mark, signed numbers,
//! choices by name, and the graph's other keys (a frontend's layout) kept, so a saved image carries them; protocol 4
//! each node type's kind (`NodeTypeSpec::kind`); protocol 5 the queue and the history: a job's label, `WatchQueue`
//! (then `Queue` whenever the queue changes, and `Ran` as each run ends), `MoveJob` among the waiting jobs, `Cancel` of
//! any connection's job (its owner hears too), `ListHistory` (`History`, newest first) and `GetRun` (`RunGraph`);
//! protocol 6 the engine's cache, so a frontend can mark before Run the nodes the engine would reuse: `WatchCache`
//! (then `Cache` now and after each run), and each node type's `volatile` flag; protocol 7 the engine machine's load:
//! `WatchSystem` (then `System` once a second); protocol 8 runs up to chosen nodes: a submitted graph may carry
//! `"targets": [node ids]`, which count as outputs for that run (send only them and the nodes they need); protocol 9
//! generic loaders resolved by their file's family (`NodeTypeSpec::resolves` and `family`, and `Files::families`);
//! protocol 10 the engine's log: `WatchLog` (then `Log`, its last lines now and each new one as it is logged); protocol
//! 11 freeing memory: `FreeMemory` (the models the engine holds unloaded, answered `Unloaded`) and `MemorySettings`
//! (unloading them after a time with no job; releasing text encoders after encoding); protocol 12 a job's `Notice`
//! (something about a node's run the person should know while it runs) and `Text` (a text a node shows); protocol 13
//! request ids: a client message may carry `"id"` (a number of the client's choosing, beside `"type"`), and each
//! message the server sends in answer to it carries `"re"` with that number (see `Request` and `Reply`); protocol 14
//! chat with a language model: `Chat` (a conversation, with the tools the model may call) is queued like a job and
//! answered `Queued`, then `Started`, `ChatDelta` as the answer is written, `ChatDone` and `Done` (or `Failed`,
//! or `Interrupted` after a `Cancel`); protocol 15 a variables library: `WatchVariables` (then `Variables` now and
//! whenever it changes) and `SaveVariables`, one JSON document of the frontends' choosing kept by the engine, so
//! every frontend of it shares the person's variables; protocol 16 managing the engine's files: `Access` (whether
//! this connection may change files: one from the engine's own machine may, one from elsewhere with the engine's
//! access token), `WatchFolder` (then `Folder`, a folder's tree, now and whenever it changes), `MoveFiles`,
//! `RenameFile`, `NewFolder`, `DuplicateFile`, `DeleteFiles` (to the trash, or at once, as `SetFileSettings` chose),
//! and the trash: `WatchTrash` (then `Trash` now and whenever it changes), `RestoreTrash` and `EmptyTrash`. Moves and
//! deletes are told to every connection watching the folder (`Moved`, `Deleted`), so each can follow its open files.
//! The folders are the graphs, the models (its model folders: a model's entry carries its family), the input and
//! the output (the files `file_kind` knows; `CopyFiles` copies outputs into the input folder, and `Upload` may keep a
//! file under its own name there); a model a job
//! waiting or running loads is not moved or deleted, a move may `rewrite` the saved workflows that name it, and
//! `ModelUses` tells which workflows name each model. Protocol 17 files of any size put and got in pieces
//! (`PutFile`, `PutChunk`, `GetFile`); 18 model files fetched by the engine from an address (`Fetch`, `StopFetch`,
//! `WatchFetches`); 19 the access token for any use from another machine: until it shows it (`Access`), such a
//! connection is sent its `Hello` and answered `Error` to anything else; 20 error codes: `Error`, `Failed` and each
//! `Problem` may carry a `code` (see `code`), a stable name for what went wrong beside the English message; 21 the
//! log's error lines marked (`log_line`, `is_error_line`), in `Log` and in the engine's log file alike; 22 a new
//! access token (`NewToken`, answered `Token`), from the engine's own machine only; 23 images shown and not saved: an
//! `Image` with `input`, the input of the node it came in by (Compare images' two), and no path; 24 an
//! image's own size, `full` in `ImageData`; 25 videos: `Video` when a node saves one (then its first frame, a JPEG, as a
//! binary frame; the file itself is got with `GetFile`), and `videos` in a run's summary; 26 pausing the queue (`PauseQueue`, answered
//! `Queue`, which says whether it is `paused`), and jobs that wait through a restart of the engine; 27 sounds and texts
//! saved: `OutputFile` when a node saves one (the file is got with `GetFile`), and `files` in a run's summary; 28 a file put
//! in pieces kept under its own name, or a free one beside it, or found there already (`PutFile`'s `ends`).

use std::collections::{BTreeMap, HashMap};

pub mod graph_core;
pub mod models;
pub mod mp4;
pub mod sound_text;

use serde::{Deserialize, Serialize};

/// The protocol version this crate describes.
pub const PROTOCOL: u32 = 28;

/// What each protocol added, by name: a frontend asks `supports(protocol, Feature::...)` (with the protocol the
/// engine's `Hello` announced) instead of comparing numbers, so the number each feature needs is written once, here.
/// Each protocol added one; the newest is `PROTOCOL`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    /// 1: the catalog's UI hints, file lists, uploads, live previews, problems by node.
    CatalogHints,
    /// 2: images by name (`GetImage`) and graph files (`SaveGraph`, `LoadGraph`).
    ImagesByName,
    /// 3: graph format version 1: the version mark, signed numbers, choices by name, a frontend's layout kept.
    GraphFormat1,
    /// 4: each node type's kind (`NodeTypeSpec::kind`).
    NodeKinds,
    /// 5: the shared queue and the history (`WatchQueue`, `MoveJob`, `ListHistory`, `GetRun`; `Cancel` of any job).
    Queue,
    /// 6: the engine's cache, for marking before Run what a run would reuse (`WatchCache`).
    Cache,
    /// 7: the engine machine's load (`WatchSystem`).
    SystemLoad,
    /// 8: running up to chosen nodes (a graph's `targets`).
    RunTo,
    /// 9: generic loaders resolved by their file's family.
    GenericLoaders,
    /// 10: the engine's log (`WatchLog`).
    EngineLog,
    /// 11: freeing memory and the memory settings (`FreeMemory`, `MemorySettings`).
    FreeMemory,
    /// 12: a job's `Notice` and `Text`.
    Notices,
    /// 13: a client message's `id`, echoed as `re` by its answers (`Request`, `Reply`).
    RequestIds,
    /// 14: chat with a language model, with tools it may call (`Chat`, `ChatDelta`, `ChatDone`).
    Chat,
    /// 15: a variables library shared by the engine's frontends (`WatchVariables`, `SaveVariables`, `Variables`).
    VariablesLibrary,
    /// 16: managing the engine's files (`Access`, `WatchFolder`, moves, renames, folders, the trash).
    Files,
    /// 17: files of any size put on the engine and got from it in pieces (`PutFile`, `PutChunk`, `GetFile`).
    Transfers,
    /// 18: model files fetched by the engine itself from an address (`Fetch`, `StopFetch`, `WatchFetches`).
    Fetch,
    /// 19: the access token for any use from another machine (before, only to change files).
    TokenForAll,
    /// 20: error codes (`code` on `Error`, `Failed` and `Problem`).
    ErrorCodes,
    /// 21: the log's error lines marked (`is_error_line`).
    ErrorLines,
    /// 22: replacing the access token (`NewToken`, `Token`).
    NewToken,
    /// 23: images a node shows without saving them (`Image` with `input`: Compare images).
    ShownImages,
    /// 24: the own size of an image sent small (`ImageData`'s `full`).
    ImageSizes,
    /// 25: videos saved (`Video`, and `RunSummary::videos`).
    Videos,
    /// 26: pausing the queue (`PauseQueue`, and `Queue`'s `paused`), and jobs that wait through a restart.
    PauseQueue,
    /// 27: sounds and texts saved (`OutputFile`, and `RunSummary::files`).
    OutputFiles,
    /// 28: a file put in pieces kept beside another of its name, or found there already (`PutFile`'s `ends`).
    PutBeside,
}

impl Feature {
    /// Every feature, oldest first.
    pub const ALL: [Feature; 28] = [
        Feature::CatalogHints,
        Feature::ImagesByName,
        Feature::GraphFormat1,
        Feature::NodeKinds,
        Feature::Queue,
        Feature::Cache,
        Feature::SystemLoad,
        Feature::RunTo,
        Feature::GenericLoaders,
        Feature::EngineLog,
        Feature::FreeMemory,
        Feature::Notices,
        Feature::RequestIds,
        Feature::Chat,
        Feature::VariablesLibrary,
        Feature::Files,
        Feature::Transfers,
        Feature::Fetch,
        Feature::TokenForAll,
        Feature::ErrorCodes,
        Feature::ErrorLines,
        Feature::NewToken,
        Feature::ShownImages,
        Feature::ImageSizes,
        Feature::Videos,
        Feature::PauseQueue,
        Feature::OutputFiles,
        Feature::PutBeside,
    ];

    /// The protocol that added it.
    pub const fn since(self) -> u32 {
        match self {
            Feature::CatalogHints => 1,
            Feature::ImagesByName => 2,
            Feature::GraphFormat1 => 3,
            Feature::NodeKinds => 4,
            Feature::Queue => 5,
            Feature::Cache => 6,
            Feature::SystemLoad => 7,
            Feature::RunTo => 8,
            Feature::GenericLoaders => 9,
            Feature::EngineLog => 10,
            Feature::FreeMemory => 11,
            Feature::Notices => 12,
            Feature::RequestIds => 13,
            Feature::Chat => 14,
            Feature::VariablesLibrary => 15,
            Feature::Files => 16,
            Feature::Transfers => 17,
            Feature::Fetch => 18,
            Feature::TokenForAll => 19,
            Feature::ErrorCodes => 20,
            Feature::ErrorLines => 21,
            Feature::NewToken => 22,
            Feature::ShownImages => 23,
            Feature::ImageSizes => 24,
            Feature::Videos => 25,
            Feature::PauseQueue => 26,
            Feature::OutputFiles => 27,
            Feature::PutBeside => 28,
        }
    }

    /// What it is, in a few words, for messages ("This engine does not ...: it speaks protocol N").
    pub const fn describe(self) -> &'static str {
        match self {
            Feature::CatalogHints => "the catalog's hints, file lists and uploads",
            Feature::ImagesByName => "images by name and workflow files",
            Feature::GraphFormat1 => "workflow format 1",
            Feature::NodeKinds => "node kinds",
            Feature::Queue => "the shared queue and the history",
            Feature::Cache => "the cache marks",
            Feature::SystemLoad => "the machine's load",
            Feature::RunTo => "running part of a workflow",
            Feature::GenericLoaders => "generic model loaders",
            Feature::EngineLog => "the engine's log",
            Feature::FreeMemory => "freeing memory",
            Feature::Notices => "notices and texts from nodes",
            Feature::RequestIds => "numbered requests",
            Feature::Chat => "chat with a language model",
            Feature::VariablesLibrary => "a shared variables library",
            Feature::Files => "managing files",
            Feature::Transfers => "putting and getting large files",
            Feature::Fetch => "fetching models from an address",
            Feature::TokenForAll => "the access token for any use from another machine",
            Feature::ErrorCodes => "error codes",
            Feature::ErrorLines => "error lines marked in the log",
            Feature::NewToken => "replacing the access token",
            Feature::ShownImages => "comparing images",
            Feature::ImageSizes => "image sizes",
            Feature::Videos => "videos",
            Feature::PauseQueue => "pausing the queue",
            Feature::OutputFiles => "saving sounds and texts",
            Feature::PutBeside => "keeping a large file beside another of its name",
        }
    }
}

/// Whether an engine speaking `protocol` has `f`. (Each protocol only adds to the last, so a newer one has it too.)
pub const fn supports(protocol: u32, f: Feature) -> bool {
    protocol >= f.since()
}

// ---- graphs ----

/// One input's value: a wire `[node id, output slot]`, a whole number (signed), or a text (a choice is its name).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Wire([u32; 2]),
    Num(i64),
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: u32,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub inputs: HashMap<String, Input>,
}

/// The graph format's version this crate writes (docs/graph-format.md).
pub const FORMAT: u32 = 1;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    /// The format's version: `"pixelago": 1`; left out, draft 0.
    #[serde(rename = "pixelago", default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    pub nodes: Vec<GraphNode>,
    /// Every other key (a frontend's `layout`): kept as it came, ignored by the engine.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Graph {
    pub fn new(nodes: Vec<GraphNode>) -> Graph {
        Graph {
            version: Some(FORMAT),
            nodes,
            extra: Default::default(),
        }
    }
}

// ---- the catalog ----

/// What an input takes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputKind {
    /// A wire from an output of this port type.
    Wire { port: u32, required: bool },
    /// A whole number in lo..=hi (spanning fewer than 2^32 values).
    Num { lo: i64, hi: i64 },
    #[default]
    Text,
    /// One of n choices: its name (`InputUi::choices`), or (draft 0) its index 0..n.
    Enum { n: u32 },
    /// A kind this crate does not know (from a newer engine): never sent; a frontend shows the input as one it
    /// cannot edit, and the node keeps the input's default.
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InputSpec {
    pub name: String,
    #[serde(flatten)]
    pub kind: InputKind,
    #[serde(flatten)]
    pub ui: InputUi,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

/// How a frontend shows an input. Every field is optional: without hints an input is shown by its kind alone.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InputUi {
    /// The name to show (else the input's name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// A sentence on what the input does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// The value a new node starts with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Input>,
    /// A number is shown divided by 10^decimals: cfg 250 with decimals 2 is shown as 2.50.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub decimals: u32,
    /// How much a drag or an arrow changes a number, in sent units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    /// A slider rather than a number field (for a small range).
    #[serde(default, skip_serializing_if = "is_false")]
    pub slider: bool,
    /// A text of several lines (a prompt).
    #[serde(default, skip_serializing_if = "is_false")]
    pub multiline: bool,
    /// The choices' names, for an enum (sent as their index).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
    /// A text that names a file: the folder `ListFiles` lists for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    /// A text that names an image under the input folder, which a frontend may upload.
    #[serde(default, skip_serializing_if = "is_false")]
    pub image: bool,
    /// The value is not used while this input (a wire) is connected (Empty latent's width and height, with an image
    /// wired: the size is the image's); a frontend shows it greyed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unused_when: Option<String>,
    /// The value is used only while this input (a choice) has one of these choices (Save image's quality: a JPEG's); a frontend shows it greyed otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only_when: Option<(String, Vec<u32>)>,
    /// An optional wire that has to be connected once any of these inputs (wires) is (Encode video prompt's latent and
    /// VAE, with a frame wired): without it the graph has a problem there (`code::MISSING_INPUT`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub needed_with: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputSpec {
    pub name: String,
    pub port: u32,
}

/// A node type the engine offers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeTypeSpec {
    #[serde(rename = "type")]
    pub name: String,
    pub inputs: Vec<InputSpec>,
    pub outputs: Vec<OutputSpec>,
    /// Output nodes always run and seed the graph.
    pub output: bool,
    /// The name to show (else the type's name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Where the palette files it: "MOSS-Image", "image", ...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// What kind of node it is, for frontends to colour it by: "loader", "conditioning", "sampling", "image",
    /// "modifier", "text" or "output" (others will come; an unknown kind is shown neutral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// (protocol 6) Its outputs are never reused from the cache, nor those of any node downstream of it.
    #[serde(default, skip_serializing_if = "is_false")]
    pub volatile: bool,
    /// (protocol 9) The generic loader this type is, for files of `family`: a graph names the generic loader
    /// (LoadDiffusionModel...), and checking or running it puts this type in its place (graph_core::resolve), whose
    /// outputs carry the family's ports. Frontends do not offer it as a node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolves: Option<String>,
    /// (protocol 9) The model family of a resolved loader ("MOSS-Image", "MiniMax-H3").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
}

impl NodeTypeSpec {
    pub fn title(&self) -> &str {
        self.title.as_deref().unwrap_or(&self.name)
    }
}

impl InputSpec {
    pub fn label(&self) -> &str {
        self.ui.label.as_deref().unwrap_or(&self.name)
    }
}

/// A problem with a graph, at a node (by id) and one of its inputs (by name) where it applies; `message` says what
/// is wrong there (without naming the node or input).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Problem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    pub message: String,
    /// (protocol 20) What is wrong, as a stable name (`code::MISSING_INPUT`...); the message says it in English.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// (protocol 20) The codes an `Error`, a `Failed` or a `Problem` may carry: stable names for what went wrong, for a
/// frontend to act on or to say in its own words (the message beside each says it in English). A code is a plain
/// name, so one this crate does not know (from a newer engine) still reads: show the message.
pub mod code {
    // ---- a request refused (`Error`) ----
    /// Using the engine from another machine needs its access token.
    pub const NO_ACCESS: &str = "no_access";
    /// The message could not be read (malformed, or a binary frame nothing announced).
    pub const UNREADABLE_MESSAGE: &str = "unreadable_message";
    /// The engine has no such folder (or none of that kind configured).
    pub const NO_FOLDER: &str = "no_folder";
    /// What the request names is not there: a job, a run, a graph, a file.
    pub const NOT_FOUND: &str = "not_found";
    /// A name or path the engine does not take (outside its folder, or not a valid name).
    pub const BAD_NAME: &str = "bad_name";
    /// More bytes than the engine takes in one message.
    pub const TOO_BIG: &str = "too_big";
    /// A file is not one the engine can read as what it was sent as (an upload that is no picture).
    pub const UNREADABLE_FILE: &str = "unreadable_file";
    /// (protocol 25) A video has no picture inside to show in its place (`GetImage`).
    pub const NO_PICTURE: &str = "no_picture";

    // ---- a run that failed (`Failed`) ----
    /// The GPU's memory ran out, even after the engine made room.
    pub const OUT_OF_MEMORY: &str = "out_of_memory";
    /// A GPU call failed.
    pub const GPU: &str = "gpu";
    /// A node's inputs are not ones it can run with (a size its model does not take...).
    pub const NODE: &str = "node";
    /// A model file is missing a tensor, or is not a model file.
    pub const MODEL_FILE: &str = "model_file";
    /// Reading or writing a file failed.
    pub const FILE: &str = "file";
    /// The engine's own fault (a bug): the message is for a report.
    pub const INTERNAL: &str = "internal";

    // ---- a graph's problems (`Rejected`'s `Problem`s) ----
    /// The graph has no output node.
    pub const NO_OUTPUT: &str = "no_output";
    /// A node's type is not one the engine offers.
    pub const UNKNOWN_TYPE: &str = "unknown_type";
    /// Two nodes share an id.
    pub const DUPLICATE_ID: &str = "duplicate_id";
    /// A node's inputs are not its type's.
    pub const WRONG_INPUTS: &str = "wrong_inputs";
    /// A wire comes from a node that is not in the graph.
    pub const DANGLING_WIRE: &str = "dangling_wire";
    /// A wire comes from an output its node does not have.
    pub const NO_SUCH_OUTPUT: &str = "no_such_output";
    /// A wire joins an output and an input of different types.
    pub const WRONG_WIRE: &str = "wrong_wire";
    /// A required input has no wire.
    pub const MISSING_INPUT: &str = "missing_input";
    /// An input has a value of the wrong kind (a wire for a value, a text for a number...).
    pub const WRONG_VALUE: &str = "wrong_value";
    /// A number or a choice out of its range.
    pub const OUT_OF_RANGE: &str = "out_of_range";
    /// The wires go round in a loop.
    pub const CYCLE: &str = "cycle";
    /// The graph is of a newer format than the engine reads.
    pub const NEWER_FORMAT: &str = "newer_format";
    /// A file an input names is not there.
    pub const MISSING_FILE: &str = "missing_file";
    /// An input the node's type does not have.
    pub const UNKNOWN_INPUT: &str = "unknown_input";
    /// An input that names a file has none chosen yet.
    pub const NO_FILE: &str = "no_file";
    /// A type the engine resolves itself by its model's family: the graph should name the generic loader.
    pub const RESOLVED_TYPE: &str = "resolved_type";
    /// Models wired together are of families that do not go together.
    pub const WRONG_MODEL: &str = "wrong_model";
    /// A model of a family the engine has no node of that kind for.
    pub const UNSUPPORTED_MODEL: &str = "unsupported_model";
}

// ---- the log (protocol 10) ----

/// (protocol 21) A line of the engine's log, `<source>: <text>` (`pixelago-server: job 3: started`), as it is written:
/// an error's marked `<source>: error: <text>`, in the log file and in `Log` alike, so a frontend tells errors by the
/// mark and not by their words.
pub fn log_line(line: &str, error: bool) -> String {
    match (error, line.split_once(": ")) {
        (false, _) => line.to_string(),
        (true, Some((source, text))) => format!("{source}: {ERROR_MARK}{text}"),
        (true, None) => format!("{ERROR_MARK}{line}"),
    }
}

/// (protocol 21) Whether a line of the engine's log is an error's (`log_line`).
pub fn is_error_line(line: &str) -> bool {
    line.starts_with(ERROR_MARK)
        || line
            .split_once(": ")
            .is_some_and(|(_, text)| text.starts_with(ERROR_MARK))
}

const ERROR_MARK: &str = "error: ";

// ---- the queue and the history (protocol 5) ----

/// A job waiting or running.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueuedJob {
    pub job: u64,
    /// what the client called it when it submitted it (a graph's name), or empty
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// submitted by the connection this message goes to
    #[serde(default, skip_serializing_if = "is_false")]
    pub mine: bool,
    /// when it was submitted, ms since the Unix epoch
    pub submitted: u64,
}

/// A run that ended, as the history keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub job: u64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// when it was submitted, ms since the Unix epoch
    pub submitted: u64,
    /// how long it ran, ms
    pub ms: u64,
    /// "done", "failed", "interrupted" or "rejected"
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// the images it saved, as names in the output folder
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// (protocol 25) the videos it saved, as names in the output folder
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub videos: Vec<String>,
    /// (protocol 27) the sounds and texts it saved, as names in the output folder
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

// ---- chat (protocol 14) ----

/// A turn of a conversation with a language model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// "system" (only first), "user", "assistant" or "tool" (a tool's result, answering the assistant's calls in order)
    pub role: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    /// An assistant turn's thinking, as `ChatDone` gave it (the model sees its earlier thinking again).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    /// An assistant turn's tool calls, as `ChatDone` gave them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<ToolCall>,
    /// Pictures the model sees before the text (a user or tool turn), as names in the input folder (`Upload`'s) or,
    /// beginning "output/", in the output folder. A model without a vision tower refuses them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

/// A call of a tool: its name and its arguments in the order written. A parameter the tool's schema types "string"
/// is a JSON string; any other is the JSON the model wrote, or a string when that is not JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Vec<(String, serde_json::Value)>,
}

/// How a chat's next turn is written. Left out: thinking on, the model's own default effort, the model card's
/// sampling for thinking (temperature 1.0, top k 20, top p 0.95), up to 8,192 tokens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    /// false: answer without thinking
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    /// "low", "medium" or "xhigh", for a model that takes a reasoning effort (Qwen3.8; others ignore it)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// 0: the most likely token each time
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

// ---- messages ----

/// A client message as it is sent (protocol 13): the message, and beside its `"type"` an `"id"` if the client wants
/// to know which of the server's messages answer it. The ids are the client's own (any numbers; one connection's do
/// not meet another's).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(flatten)]
    pub msg: ClientMsg,
}

/// A server message as it is sent (protocol 13): the message, and `"re"` when it answers a client message that had
/// an id. What carries it: the one answer of a message that has one (`Queued` for `Submit`; `Files`, `Uploaded`,
/// `ImageData`, `Saved`, `GraphFile`, `History`, `RunGraph`, `Unloaded`; `Stopping` or `Cancelled` for `Cancel`;
/// `Queue` for `MoveJob`), the first `Queue`, `Cache` or `Log` after asking to watch, and the `Error` that refuses
/// any of them. What a job sends after `Queued`, and what goes to every watcher, carries none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub re: Option<u64>,
    #[serde(flatten)]
    pub msg: ServerMsg,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    /// `label` (protocol 5): what the queue and the history call it.
    Submit {
        graph: Graph,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        label: String,
    },
    /// Cancels a job, any connection's (protocol 5; before, only this connection's).
    Cancel { job: u64 },
    /// Answered `Queue` now and whenever the queue changes; `Ran` as each run ends.
    WatchQueue,
    /// (protocol 26) No waiting graph starts until the queue goes on (`paused` false); the running job ends as it would,
    /// and conversations are still answered. Answered `Queue`.
    PauseQueue { paused: bool },
    /// Moves a waiting job to position `to` among the waiting jobs (0: next; past the end: last). Answered `Queue`.
    MoveJob { job: u64, to: u64 },
    /// Answered `History`: the runs kept, newest first, without their graphs.
    ListHistory,
    /// Answered `RunGraph`: a run and the graph it ran.
    GetRun { job: u64 },
    /// Answered `Cache` now and after each run (protocol 6).
    WatchCache,
    /// Answered `System` once a second from now on (protocol 7).
    WatchSystem,
    /// Answered `Log` with the engine's last lines, then with each new line (protocol 10).
    WatchLog,
    /// Unloads the models the engine holds, from GPU memory and from host memory (protocol 11): at once if no job runs,
    /// else when the queue empties. What the models made (encoded prompts, latents, images) stays cached, so the next
    /// run loads only the models. Answered `Unloaded`.
    FreeMemory,
    /// How the engine spends memory (protocol 11), one setting for the engine (the last connection to send it sets
    /// it): `idle_unload`, the seconds with no job after which it unloads its models (0, the default: never);
    /// `release_text_encoders`, each text encoder released after its last use in a job (its GPU memory and RAM free
    /// before sampling; the prompts it encoded stay cached, a new prompt loads it again; off by default).
    MemorySettings {
        #[serde(default)]
        idle_unload: u32,
        #[serde(default)]
        release_text_encoders: bool,
    },
    /// The files in a folder an input names (`InputUi::folder`): answered `Files`.
    ListFiles { folder: String },
    /// An image to keep in the input folder: its bytes (a PNG) follow as the next binary frame, `bytes` long.
    /// Answered `Uploaded` with the name to give LoadImage (`name` is the client's, for its own records).
    /// (protocol 16) With `to`, a file of any kind `file_kind` knows, kept under its own name (`name`, one part) in
    /// that folder of the input folder ("": the top; a free name beside it if another file has that one), which needs
    /// the right to change files; without, an image kept by its content as `uploads/<hash>.<ext>`.
    Upload {
        name: String,
        bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to: Option<String>,
    },
    /// An image from the output or input folder: answered `ImageData` and the PNG, shrunk so neither side exceeds
    /// `max` (0: as it is).
    GetImage {
        folder: String,
        name: String,
        #[serde(default)]
        max: u32,
    },
    /// Keeps a graph file (any JSON; frontends add their layout) in the graphs folder as `name`.json: answered
    /// `Saved`. A file of that name is replaced.
    SaveGraph { name: String, graph: serde_json::Value },
    /// A graph file from the graphs folder: answered `GraphFile`. (`ListFiles` with folder "graphs" lists them.)
    LoadGraph { name: String },
    /// (protocol 14) The next assistant turn of a conversation, by the language model `model` (a file in the models
    /// folder, as a loader names it: "text_encoders/x.safetensors"). Queued like a job (answered `Queued`, then
    /// `Started`, `ChatDelta`s and `ChatDone`; `Cancel` stops it). `tools`: each tool the model may call, as the JSON
    /// text the model is shown (`{"type": "function", "function": {"name", "description", "parameters"}}`: the
    /// text's key order is kept); its calls are then held to the tools' names and parameters. `label`: what the
    /// queue calls it.
    Chat {
        model: String,
        messages: Vec<ChatMessage>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tools: Vec<String>,
        #[serde(default)]
        options: ChatOptions,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        label: String,
    },
    /// (protocol 15) Answered `Variables` now, and again whenever any connection saves the library.
    WatchVariables,
    /// (protocol 15) Keeps the variables library (any JSON: the frontends' own format), replacing the one kept; every
    /// connection watching it is sent `Variables`.
    SaveVariables { library: serde_json::Value },
    /// (protocol 16) Asks what this connection may do, with the engine's access token (empty: none). A connection
    /// from the engine's own machine may do anything without one; from another machine, it may change files (from
    /// protocol 19, do anything at all) once it has shown it. Answered `Access`.
    Access {
        #[serde(default)]
        token: String,
    },
    /// (protocol 22) Replaces the engine's access token with a new one, answered `Token`; every connection that is not
    /// from the engine's own machine is closed. Only from the engine's own machine, and only when the engine made the
    /// token itself (one given with `--token` is changed in its file); refused with `Error` otherwise.
    NewToken,
    /// (protocol 16) Answered `Folder` with the tree of `root` ("graphs", "models"), and again whenever it changes.
    WatchFolder { root: String },
    /// (protocol 16) Moves files and folders of `root` into its folder `to` ("": the top), each keeping its name.
    /// Answered `Moved` (told to every connection watching the root). Models: with `rewrite`, the saved workflows
    /// that name them are changed to name them where they went.
    MoveFiles {
        root: String,
        paths: Vec<String>,
        to: String,
        #[serde(default, skip_serializing_if = "is_false")]
        rewrite: bool,
    },
    /// (protocol 16) Renames a file or folder in place: `name` is its new name (no `/`). Answered `Moved`; `rewrite`
    /// as for `MoveFiles`.
    RenameFile {
        root: String,
        path: String,
        name: String,
        #[serde(default, skip_serializing_if = "is_false")]
        rewrite: bool,
    },
    /// (protocol 16) Answered `ModelUses`: the saved workflows that name each model.
    ModelUses,
    /// (protocol 16) Makes the folder `path` in `root`. Answered `Made`.
    NewFolder { root: String, path: String },
    /// (protocol 16) Copies a file or folder beside itself ("name copy"). Answered `Made` with the copy's path.
    DuplicateFile { root: String, path: String },
    /// (protocol 16) Copies files and folders of `from_root` into the folder `to` of `root`, each keeping its name (a
    /// free name beside it if another file has it; a file already there with the same content is used as it is).
    /// Only from "output" to "input". Answered `Copied`.
    CopyFiles {
        from_root: String,
        paths: Vec<String>,
        root: String,
        to: String,
    },
    /// (protocol 16) Deletes files and folders: to the trash, or at once if the file settings say so. Answered
    /// `Deleted` (told to every connection watching the root).
    DeleteFiles { root: String, paths: Vec<String> },
    /// (protocol 17) Starts, or carries on, putting a file of `size` bytes at `path` in `root` (a model, an input...),
    /// sent in pieces (`PutChunk`). Answered `PutAt`: where to carry on (what an earlier put, cut short, left). Needs
    /// the right to change files; refused if the file is there already, or would not fit.
    /// (protocol 28) With `ends`, the SHA-256 (lowercase hex) of its first and of its last `ENDS` bytes (all of it, if it
    /// has no more), `path` is the name wished for: `PutAt` says which it has. That is another beside it ("name copy")
    /// if a different file has that one, and a file of this size with these ends is used as it is (`done` at once).
    PutFile {
        root: String,
        path: String,
        size: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ends: Option<[String; 2]>,
    },
    /// (protocol 17) The next piece of a put, from `offset`: its bytes (at most `PIECE`) follow as one binary frame,
    /// `sha256` theirs (lowercase hex), checked before they are kept. Answered `PutAt`, `done` once the file is whole,
    /// checked (a model's header read) and in place.
    PutChunk {
        root: String,
        path: String,
        size: u64,
        offset: u64,
        bytes: u64,
        sha256: String,
    },
    /// (protocol 17) Stops a put: what came stays, to carry on later, or (`forget`) is deleted. Answered `PutAt`.
    CancelPut {
        root: String,
        path: String,
        #[serde(default, skip_serializing_if = "is_false")]
        forget: bool,
    },
    /// (protocol 17) A file of `root` as it is, from `offset`: answered `FileData` and at most `PIECE` bytes of it as
    /// the next binary frame.
    GetFile {
        root: String,
        path: String,
        #[serde(default)]
        offset: u64,
    },
    /// (protocol 18) Fetches a model file from `url` (https; plain http only from this machine) into `path` of the
    /// models folder, in the engine's queue of fetches: answered `Fetches`. With `size` and `sha256` the file must be
    /// exactly that. It is checked to be a model before it is put in place.
    Fetch {
        path: String,
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sha256: Option<String>,
    },
    /// (protocol 18) Stops the fetch of `path` (a waiting or running one stops, and what came stays, to carry on from;
    /// one that has ended leaves the list); with `forget`, it leaves the list and what came is deleted. Answered
    /// `Fetches`.
    StopFetch {
        path: String,
        #[serde(default, skip_serializing_if = "is_false")]
        forget: bool,
    },
    /// (protocol 18) Answered `Fetches` now, and again whenever they change (their progress at most twice a second).
    WatchFetches,
    /// (protocol 16) Answered `Trash` now, and again whenever the trash or the file settings change.
    WatchTrash,
    /// (protocol 16) Puts trashed items back where they were (beside, as "name restored", if that place is taken).
    /// Answered `Trash`.
    RestoreTrash { ids: Vec<String> },
    /// (protocol 16) Deletes trashed items for good (`ids` empty: all of them). Answered `Trash`.
    EmptyTrash {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ids: Vec<String>,
    },
    /// (protocol 16) How the engine deletes (kept by the engine). Answered `Trash`, to every connection watching it.
    SetFileSettings { settings: FileSettings },
}

/// (protocol 16) A file or folder in one of the engine's folders: its path in the folder (`/` between parts), its
/// size in bytes (a folder's: what it holds) and when it last changed (milliseconds since 1970).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub dir: bool,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub modified: u64,
    /// A model's family, from its header ("MOSS-Image"...; none if it is not one Pixelago knows, or not a model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
}

/// (protocol 18) Where a fetch stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FetchState {
    #[default]
    Waiting,
    /// reading back what an earlier fetch left, to carry on from it
    Resuming,
    Fetching,
    /// stopped; what came stays, to carry on from
    Stopped,
    /// fetched, checked and in place
    Done,
    /// refused or broken off (`FetchItem::error` says why)
    Failed,
    /// a state this crate does not know (from a newer engine): never sent
    #[serde(other)]
    Unknown,
}

/// (protocol 18) A fetch in the engine's queue: what it fetches, and how far it has come (`done` of `size` bytes, at
/// `rate` bytes a second).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchItem {
    pub path: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub rate: u64,
    #[serde(default)]
    pub state: FetchState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// (protocol 16) Something in the trash: its id, the folder (`root`) and path it was deleted from, and when
/// (milliseconds since 1970).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrashItem {
    pub id: String,
    pub root: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "is_false")]
    pub dir: bool,
    #[serde(default)]
    pub size: u64,
    pub trashed: u64,
}

/// (protocol 16) How the engine deletes: to the trash (`trash`), whose items are deleted for good after `keep_days`
/// (0: only when emptied), or at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSettings {
    pub trash: bool,
    #[serde(default)]
    pub keep_days: u32,
}

impl Default for FileSettings {
    fn default() -> FileSettings {
        FileSettings {
            trash: true,
            keep_days: 0,
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    Hello {
        protocol: u32,
        engine: String,
        catalog: Vec<NodeTypeSpec>,
    },
    /// `ahead`: jobs waiting before this one (not counting a running one).
    Queued {
        job: u64,
        ahead: u64,
    },
    Started {
        job: u64,
    },
    Accepted {
        job: u64,
        run: Vec<u32>,
        reused: Vec<u32>,
    },
    /// `errors` as text; `problems` the same, with the node and input each is about.
    Rejected {
        job: u64,
        errors: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        problems: Vec<Problem>,
    },
    NodeStart {
        job: u64,
        node: u32,
    },
    Progress {
        job: u64,
        node: u32,
        step: u32,
        of: u32,
    },
    NodeDone {
        job: u64,
        node: u32,
        ms: u64,
    },
    /// What a sampling node's image looks like so far: w x h 8-bit RGB (w * h * 3 bytes) follows as the next binary
    /// frame.
    Preview {
        job: u64,
        node: u32,
        step: u32,
        w: u32,
        h: u32,
    },
    /// (protocol 12) Something about a node's run the person should know while it runs (a generation that is
    /// slow on this machine, and why).
    Notice {
        job: u64,
        node: u32,
        text: String,
    },
    /// (protocol 12) A text a node shows (Show text).
    Text {
        job: u64,
        node: u32,
        text: String,
    },
    /// The PNG follows as the next (binary) frame, `bytes` long.
    Image {
        job: u64,
        node: u32,
        path: String,
        bytes: u64,
        /// (protocol 23) The input of the node the image came in by, for one the node shows and does not save (Compare
        /// images: `image_a`, `image_b`); its path is empty.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input: Option<String>,
    },
    /// (protocol 25) A video was saved. Its first frame follows as the next (binary) frame, a JPEG `bytes` long, to
    /// show in the video's place; the file, `size` bytes of MP4, is got with `GetFile` when it is played or kept.
    Video {
        job: u64,
        node: u32,
        path: String,
        /// its name in the output folder, for `GetFile`
        #[serde(default)]
        name: String,
        bytes: u64,
        size: u64,
        w: u32,
        h: u32,
        frames: u32,
        /// frames a second
        fps: f64,
        /// whether it has sound
        #[serde(default, skip_serializing_if = "is_false")]
        sound: bool,
    },
    /// (protocol 27) A sound or a text was saved: its file, `size` bytes, is got with `GetFile` when it is wanted.
    OutputFile {
        job: u64,
        node: u32,
        path: String,
        /// its name in the output folder, for `GetFile`
        name: String,
        size: u64,
    },
    Stopping {
        job: u64,
    },
    Cancelled {
        job: u64,
    },
    Done {
        job: u64,
        ms: u64,
    },
    /// `node`: the node that was running, if one was.
    Failed {
        job: u64,
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node: Option<u32>,
        /// (protocol 20) What went wrong, as a stable name (`code::OUT_OF_MEMORY`...).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
    },
    Interrupted {
        job: u64,
    },
    /// `families` (protocol 9, model folders): for each name, the model family its header shows (Ok), or why it is
    /// not a model this engine runs (Err); None where the engine could not tell.
    Files {
        folder: String,
        names: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        families: Vec<Option<Result<String, String>>>,
    },
    /// `file`: the name LoadImage takes for the image uploaded as `name`.
    Uploaded {
        name: String,
        file: String,
    },
    /// An image asked for with `GetImage`: its size as sent, and the PNG (`bytes` long) as the next binary frame.
    ImageData {
        folder: String,
        name: String,
        max: u32,
        w: u32,
        h: u32,
        bytes: u64,
        /// (protocol 24) The image's own width and height, before it was shrunk to `max`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        full: Option<[u32; 2]>,
    },
    Saved {
        name: String,
    },
    GraphFile {
        name: String,
        graph: serde_json::Value,
    },
    /// (protocol 15) The variables library as kept (`null` before any was saved).
    Variables {
        library: serde_json::Value,
    },
    /// (protocol 16) What this connection may do: change files (`write`; from protocol 19, anything: without it, a
    /// connection from another machine may only send `Access`), and whether it is on the engine's own machine
    /// (`local`).
    Access {
        write: bool,
        local: bool,
        /// (protocol 22) This connection may replace the access token (`NewToken`).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        renew: bool,
    },
    /// (protocol 22) The engine's new access token.
    Token {
        token: String,
    },
    /// (protocol 16) A watched folder's tree: every file and folder in it, folders first by path.
    Folder {
        root: String,
        entries: Vec<FileEntry>,
        /// (protocol 17) The bytes free on the disk the folder is on (none: not known).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        free: Option<u64>,
    },
    /// (protocol 17) How far a put of `path` in `root` has come: `offset` of its `size` bytes are there; `done` once
    /// it is whole and in place.
    PutAt {
        root: String,
        path: String,
        offset: u64,
        size: u64,
        #[serde(default, skip_serializing_if = "is_false")]
        done: bool,
    },
    /// (protocol 18) The engine's fetches, in order (`Fetch`, `StopFetch`, `WatchFetches`).
    Fetches {
        items: Vec<FetchItem>,
    },
    /// (protocol 17) A piece of a file asked for with `GetFile`: the file's `size`, and `bytes` of it from `offset` as
    /// the next binary frame.
    FileData {
        root: String,
        path: String,
        size: u64,
        offset: u64,
        bytes: u64,
    },
    /// (protocol 16) Files or folders moved or renamed in `root`: each `[from, to]`; the saved workflows changed to
    /// name the models where they went, when that was asked (`rewrite`).
    Moved {
        root: String,
        moves: Vec<[String; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rewritten: Option<Vec<String>>,
    },
    /// (protocol 16) The saved workflows (graph names) that name each model (its path in the models folder).
    ModelUses {
        uses: BTreeMap<String, Vec<String>>,
    },
    /// (protocol 16) What `CopyFiles` copied into `root`: each `[from, to]`, `from` in the root copied from.
    Copied {
        root: String,
        copies: Vec<[String; 2]>,
    },
    /// (protocol 16) A file or folder made in `root` (a new folder, a copy).
    Made {
        root: String,
        path: String,
    },
    /// (protocol 16) Files or folders deleted from `root`, and the ids of the trash items they became (none if
    /// deleted at once).
    Deleted {
        root: String,
        paths: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        trash: Vec<String>,
    },
    /// (protocol 16) The trash, newest first, and how the engine deletes.
    Trash {
        items: Vec<TrashItem>,
        settings: FileSettings,
    },
    /// The queue: the running job and those waiting, in the order they will run.
    Queue {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        running: Option<QueuedJob>,
        waiting: Vec<QueuedJob>,
        /// (protocol 26) no waiting graph starts until the queue goes on
        #[serde(default, skip_serializing_if = "is_false")]
        paused: bool,
    },
    /// A run ended (to connections watching the queue).
    Ran {
        run: RunSummary,
    },
    History {
        runs: Vec<RunSummary>,
    },
    RunGraph {
        run: RunSummary,
        graph: serde_json::Value,
    },
    /// The engine's cache (protocol 6): what it holds now, as the core's keys (see `CacheKeys`).
    Cache {
        #[serde(flatten)]
        cache: CacheKeys,
    },
    /// The engine machine's load (protocol 7, to connections watching it).
    System {
        #[serde(flatten)]
        system: SystemStats,
    },
    /// Lines of the engine's log (protocol 10: the last ones kept, then each new one). From protocol 21 an error's
    /// line is marked (`is_error_line`).
    Log {
        lines: Vec<String>,
    },
    /// The models were unloaded (protocol 11, to the connection that asked with `FreeMemory`): how many, and the memory
    /// the engine's weights held before and after (MB of host memory, MB of GPU memory).
    Unloaded {
        models: u32,
        host_mb: [u64; 2],
        gpu_mb: [u64; 2],
    },
    /// (protocol 14) More of a chat's turn as it is written: `text` follows what came before, in the thinking while
    /// `thinking`, else in the answer.
    ChatDelta {
        job: u64,
        thinking: bool,
        text: String,
    },
    /// (protocol 14) A chat's turn, whole: its thinking, its answer's text (before any tool call), its tool calls,
    /// whether it ended by itself (false: it reached its length), and its tokens: the prompt's, those generated and
    /// the prompt's that were run (the rest came from the state kept from the last turn). `Done` follows.
    ChatDone {
        job: u64,
        thinking: String,
        content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        calls: Vec<ToolCall>,
        finished: bool,
        prompt_tokens: u32,
        prompt_run: u32,
        generated: u32,
        ms: u64,
    },
    Error {
        message: String,
        /// (protocol 20) Why, as a stable name (`code::NO_ACCESS`...); absent where the engine names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
    },
    /// A message this crate does not know (from a newer engine): never sent; a frontend ignores it.
    #[serde(other)]
    Unknown,
}

/// The load of the machine the engine runs on, sampled once a second. The GPU's figures are those of the GPU the
/// engine uses, absent where the engine cannot read them (no NVIDIA management library).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemStats {
    /// CPU busy over the last second, percent of all cores
    pub cpu: f32,
    /// memory in use (total less available) and total, bytes
    pub ram_used: u64,
    pub ram_total: u64,
    /// GPU busy over the last sample period, percent
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<f32>,
    /// GPU memory in use and total, bytes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_total: Option<u64>,
    /// the GPU's temperature, °C
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_temp: Option<u32>,
}

/// The keys of the engine's cache in a form a frontend can match: the core's keys (graph_core::Key), with each text
/// literal's token an index into `texts` rather than the engine's own id. A text that names an input image carries,
/// after a NUL, the file's modification time and size as the engine last read them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CacheKeys {
    pub keys: Vec<Vec<u32>>,
    pub texts: Vec<String>,
}

impl ServerMsg {
    /// The job a message is about, if any.
    pub fn job(&self) -> Option<u64> {
        use ServerMsg::*;
        match self {
            Hello { .. }
            | Error { .. }
            | Unknown
            | Cache { .. }
            | System { .. }
            | Log { .. }
            | Unloaded { .. }
            | Files { .. }
            | Uploaded { .. }
            | ImageData { .. }
            | Saved { .. }
            | GraphFile { .. }
            | Variables { .. }
            | Access { .. }
            | Token { .. }
            | Folder { .. }
            | PutAt { .. }
            | FileData { .. }
            | Fetches { .. }
            | Moved { .. }
            | ModelUses { .. }
            | Copied { .. }
            | Made { .. }
            | Deleted { .. }
            | Trash { .. }
            | Queue { .. }
            | Ran { .. }
            | History { .. }
            | RunGraph { .. } => None,
            Queued { job, .. }
            | Started { job }
            | Accepted { job, .. }
            | Rejected { job, .. }
            | NodeStart { job, .. }
            | Progress { job, .. }
            | NodeDone { job, .. }
            | Preview { job, .. }
            | Text { job, .. }
            | Notice { job, .. }
            | Image { job, .. }
            | Video { job, .. }
            | OutputFile { job, .. }
            | Stopping { job }
            | Cancelled { job }
            | Done { job, .. }
            | Failed { job, .. }
            | ChatDelta { job, .. }
            | ChatDone { job, .. }
            | Interrupted { job } => Some(*job),
        }
    }

    /// Whether this message ends its job.
    pub fn ends_job(&self) -> bool {
        matches!(
            self,
            ServerMsg::Done { .. }
                | ServerMsg::Failed { .. }
                | ServerMsg::Interrupted { .. }
                | ServerMsg::Cancelled { .. }
        )
    }
}

/// A name Windows keeps for a device (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`), with or without an
/// extension: no file can have it there, and opening one opens the device.
pub fn reserved_name(part: &str) -> bool {
    let stem = part
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    let numbered = (stem.starts_with("COM") || stem.starts_with("LPT"))
        && stem.len() == 4
        && matches!(stem.as_bytes()[3], b'1'..=b'9');
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || numbered
}

/// (protocol 17) The most a piece of a put or a get holds: 8 MiB.
pub const PIECE: u64 = 8 << 20;

/// (protocol 28) How much of a file's beginning and end `PutFile`'s `ends` tell of: 1 MiB.
pub const ENDS: u64 = 1 << 20;

/// The file kinds the input and output folders list, by extension (lower case): pictures Pixelago reads, and the
/// audio and video it will.
pub const IMAGE_EXTENSIONS: [&str; 15] = [
    "png", "jpg", "jpeg", "webp", "tif", "tiff", "qoi", "gif", "bmp", "tga", "pnm", "ppm", "pgm", "pbm", "pam",
];
pub const AUDIO_EXTENSIONS: [&str; 6] = ["wav", "flac", "mp3", "ogg", "opus", "m4a"];
/// What Save text writes, which only the output folder lists.
pub const TEXT_EXTENSIONS: [&str; 1] = ["txt"];
pub const VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "webm", "mov", "mkv", "avi"];

/// The folder an input that names a sound lists: the sounds in the input folder, which its names are of.
pub const SOUNDS: &str = "sounds";

/// The extensions of the files Load audio reads: sounds, and the videos whose sound it takes.
pub const SOUND_FILES: [&str; 7] = ["wav", "mp3", "flac", "ogg", "m4a", "mp4", "mov"];

/// Whether Load audio reads a file of this name.
pub fn is_sound_file(name: &str) -> bool {
    (name.rsplit_once('.')).is_some_and(|(_, ext)| SOUND_FILES.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// The folder an input that names a video lists: the videos in the input folder, which its names are of.
pub const VIDEOS: &str = "videos";

/// The extensions of the files Load video reads.
pub const VIDEO_FILES: [&str; 2] = ["mp4", "mov"];

/// Whether Load video reads a file of this name.
pub fn is_video_file(name: &str) -> bool {
    (name.rsplit_once('.')).is_some_and(|(_, ext)| VIDEO_FILES.iter().any(|e| ext.eq_ignore_ascii_case(e)))
}

/// Whether an input's folder (`InputUi::folder`) is the input folder, whole or by one kind of file: not a models folder.
pub fn in_input(folder: &str) -> bool {
    folder == "input" || folder == SOUNDS || folder == VIDEOS
}

/// A file's kind by its extension: "image", "audio", "video" or "text" (none: not a kind the input and output folders
/// list; a text only the output folder does).
pub fn file_kind(name: &str) -> Option<&'static str> {
    let (stem, ext) = name.rsplit('/').next()?.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    let ext = ext.to_ascii_lowercase();
    let has = |l: &[&str]| l.contains(&ext.as_str());
    if has(&IMAGE_EXTENSIONS) {
        Some("image")
    } else if has(&AUDIO_EXTENSIONS) {
        Some("audio")
    } else if has(&VIDEO_EXTENSIONS) {
        Some("video")
    } else if has(&TEXT_EXTENSIONS) {
        Some("text")
    } else {
        None
    }
}

/// Whether `name` is a plain relative path that stays inside the folder it is joined to: not empty, no root, no `..`,
/// no backslash or NUL. On Windows also no `:` (a drive, which `join` would go to, or an alternate stream), nothing
/// else that no file's name has there, no device name as any part, and no part ending in a dot or space (which Windows
/// drops).
pub fn plain_name(name: &str) -> bool {
    plain_name_on(name, cfg!(windows))
}

/// What `plain_name` asks of a name, for a message.
pub const NAME_RULE: &str = if cfg!(windows) {
    "no leading /, no .., none of \\ : * ? \" < > |, no dot or space at the end, not CON, NUL or another device"
} else {
    "no leading /, no .., no \\"
};

/// The input with how a saved file's name begins. The engine adds `_`, a number and the ending.
pub const FILENAME_PREFIX: &str = "filename_prefix";

/// Whether files saved under `prefix` have a name and stay inside their folder.
pub fn plain_prefix(prefix: &str) -> bool {
    plain_prefix_on(prefix, cfg!(windows))
}

fn plain_prefix_on(prefix: &str, win: bool) -> bool {
    plain_name_on(&format!("{prefix}_"), win)
}

fn plain_name_on(name: &str, win: bool) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && !(win && name.contains(|c: char| c < ' ' || ":*?\"<>|".contains(c)))
        && name
            .split('/')
            .all(|p| !p.is_empty() && p != ".." && !(win && (reserved_name(p) || p.ends_with(['.', ' ']))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_protocol_added_one_feature_and_the_newest_is_protocols() {
        // ALL is in order, one feature per protocol from 1, so a new protocol needs its feature named here
        let since: Vec<u32> = Feature::ALL.iter().map(|f| f.since()).collect();
        assert_eq!(since, (1..=PROTOCOL).collect::<Vec<_>>());
        assert_eq!(Feature::ALL.last().map(|f| f.since()), Some(PROTOCOL));
        for f in Feature::ALL {
            assert!(!f.describe().is_empty());
        }
    }

    #[test]
    fn a_feature_is_supported_from_its_protocol_on() {
        assert!(!supports(0, Feature::CatalogHints));
        assert!(!supports(4, Feature::Queue));
        assert!(supports(5, Feature::Queue));
        assert!(!supports(10, Feature::FreeMemory));
        assert!(supports(11, Feature::FreeMemory));
        // a newer engine has every feature this crate knows
        for f in Feature::ALL {
            assert!(supports(PROTOCOL, f) && supports(PROTOCOL + 1, f));
            assert!(!supports(f.since() - 1, f));
        }
    }

    #[test]
    fn names_stay_inside_their_folder() {
        for ok in [
            "model.safetensors",
            "sub/dir/m.safetensors",
            "a fox.png",
            "uploads/0123.png",
        ] {
            assert!(plain_name(ok), "{ok}");
        }
        for bad in ["", "/etc/passwd", "../x", "a/../../x", "a//b", "a\\b", "x\0y"] {
            assert!(!plain_name(bad), "{bad:?}");
        }
        for name in [
            "a<b.png",
            "a>b",
            "a\"b",
            "a|b",
            "what?",
            "a*",
            "a:b",
            "a\tb",
            "dir?/x.png",
        ] {
            assert!(plain_name_on(name, false), "{name:?}");
            assert!(!plain_name_on(name, true), "{name:?}");
        }
        assert_eq!(plain_name("C:/x"), !cfg!(windows), "a drive is refused on Windows");
        assert_eq!(
            plain_name("dir/NUL.png"),
            !cfg!(windows),
            "a device name is refused on Windows"
        );
        for r in ["CON", "con", "nul.txt", "COM1", "lpt9.json", "AUX "] {
            assert!(reserved_name(r), "{r}");
        }
        for r in ["CONSOLE", "COM0", "COM10", "icon", "nullable"] {
            assert!(!reserved_name(r), "{r}");
        }
    }

    #[test]
    fn a_prefix_is_judged_as_the_start_of_a_name() {
        // (what follows makes a whole name of the first, and no device of the second)
        for ok in ["", "con", "pixelago", "clips/a", "clips/", "a. "] {
            assert!(plain_prefix_on(ok, true) && plain_prefix_on(ok, false), "{ok:?}");
        }
        for bad in ["/a", "../a", "a/../b", "a\\b"] {
            assert!(!plain_prefix_on(bad, true) && !plain_prefix_on(bad, false), "{bad:?}");
        }
        for bad in ["a<b", "12:30", "con/a", "dir /a"] {
            assert!(!plain_prefix_on(bad, true) && plain_prefix_on(bad, false), "{bad:?}");
        }
    }

    #[test]
    fn a_graph_naming_a_file_outside_its_folder_has_a_problem() {
        let ui = InputUi {
            folder: Some("vae".into()),
            ..Default::default()
        };
        let cat = vec![NodeTypeSpec {
            name: "Load".into(),
            inputs: vec![
                InputSpec {
                    name: "vae".into(),
                    kind: InputKind::Text,
                    ui,
                },
                InputSpec {
                    name: FILENAME_PREFIX.into(),
                    kind: InputKind::Text,
                    ui: InputUi::default(),
                },
            ],
            outputs: vec![],
            output: true,
            title: None,
            category: None,
            help: None,
            kind: None,
            volatile: false,
            resolves: None,
            family: None,
        }];
        let g = |name: &str| -> Graph {
            serde_json::from_value(serde_json::json!({"nodes": [{"id": 1, "type": "Load", "inputs": {"vae": name}}]}))
                .unwrap()
        };
        let problems = |name: &str| graph_core::read_nodes(&cat, &g(name), &mut |_, _, _| 0).1;
        assert!(problems("ae.safetensors").is_empty());
        let p = problems("../../../etc/passwd");
        assert_eq!((p.len(), p[0].node, p[0].input.as_deref()), (1, Some(1), Some("vae")));
        assert_eq!(problems("/etc/passwd").len(), 1);
        // a name no file can be saved under is told before the run too, not after the work is done
        let saves = |prefix: &str| {
            let mut g = g("ae.safetensors");
            g.nodes[0]
                .inputs
                .insert(FILENAME_PREFIX.into(), Input::Text(prefix.into()));
            graph_core::read_nodes(&cat, &g, &mut |_, _, _| 0).1
        };
        assert!(saves("clips/a").is_empty() && saves("").is_empty());
        let p = saves("../a");
        assert_eq!((p.len(), p[0].input.as_deref()), (1, Some(FILENAME_PREFIX)));
        assert_eq!(p[0].code.as_deref(), Some(code::BAD_NAME));
        assert_eq!(
            p[0].message,
            format!("not a file name inside the output folder ({NAME_RULE})")
        );
    }

    #[test]
    fn file_lists_carry_families_from_protocol_9() {
        // an engine before protocol 9 sends none: the list reads, with no families
        let old: ServerMsg =
            serde_json::from_str(r#"{"type": "files", "folder": "vae", "names": ["vae/a.safetensors"]}"#).unwrap();
        assert_eq!(
            old,
            ServerMsg::Files {
                folder: "vae".into(),
                names: vec!["vae/a.safetensors".into()],
                families: vec![]
            }
        );
        let new = ServerMsg::Files {
            folder: "vae".into(),
            names: vec!["vae/a.safetensors".into(), "vae/b.safetensors".into()],
            families: vec![Some(Ok("MOSS-Image".into())), Some(Err("not a VAE".into()))],
        };
        let text = serde_json::to_string(&new).unwrap();
        assert!(
            text.contains(r#""families":[{"Ok":"MOSS-Image"},{"Err":"not a VAE"}]"#),
            "{text}"
        );
        assert_eq!(serde_json::from_str::<ServerMsg>(&text).unwrap(), new);
    }

    #[test]
    fn wire_format() {
        let g: Graph = serde_json::from_str(
            r#"{"nodes":[{"id":5,"type":"SampleMOSS","inputs":{"latent":[4,0],"seed":42,"prompt":"a fox"}}]}"#,
        )
        .unwrap();
        assert_eq!(g.nodes[0].inputs["latent"], Input::Wire([4, 0]));
        assert_eq!(g.nodes[0].inputs["seed"], Input::Num(42));
        assert_eq!(g.nodes[0].inputs["prompt"], Input::Text("a fox".into()));
        let m: ClientMsg = serde_json::from_str(r#"{"type":"cancel","job":3}"#).unwrap();
        assert_eq!(m, ClientMsg::Cancel { job: 3 });
        let s = serde_json::to_value(ServerMsg::NodeDone { job: 1, node: 2, ms: 3 }).unwrap();
        assert_eq!(
            s,
            serde_json::json!({"type": "node_done", "job": 1, "node": 2, "ms": 3})
        );
        let spec = NodeTypeSpec {
            name: "X".into(),
            inputs: vec![InputSpec {
                name: "seed".into(),
                kind: InputKind::Num { lo: 0, hi: 9 },
                ui: InputUi::default(),
            }],
            outputs: vec![],
            output: true,
            title: None,
            category: None,
            help: None,
            kind: None,
            volatile: false,
            resolves: None,
            family: None,
        };
        let v = serde_json::to_value(&spec).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"type": "X", "inputs": [{"name": "seed", "kind": "num", "lo": 0, "hi": 9}], "outputs": [], "output": true})
        );
        assert_eq!(serde_json::from_value::<NodeTypeSpec>(v).unwrap(), spec);
        // hints ride beside the kind
        let cfg: InputSpec = serde_json::from_value(serde_json::json!(
            {"name": "cfg", "kind": "num", "lo": 0, "hi": 3000, "label": "CFG", "default": 250, "decimals": 2}
        ))
        .unwrap();
        assert_eq!(cfg.kind, InputKind::Num { lo: 0, hi: 3000 });
        assert_eq!(
            (cfg.label(), cfg.ui.default.clone(), cfg.ui.decimals),
            ("CFG", Some(Input::Num(250)), 2)
        );
        let r: ServerMsg = serde_json::from_str(r#"{"type":"rejected","job":1,"errors":["x"]}"#).unwrap();
        assert_eq!(
            r,
            ServerMsg::Rejected {
                job: 1,
                errors: vec!["x".into()],
                problems: vec![]
            }
        );
        // format 1: the version mark and other keys kept, signed numbers
        let text = r#"{"pixelago":1,"nodes":[{"id":1,"type":"Lora","inputs":{"strength":-50,"sampler":"er_sde"}}],"layout":{"1":[0,0]}}"#;
        let g: Graph = serde_json::from_str(text).unwrap();
        assert_eq!((g.version, &g.nodes[0].inputs["strength"]), (Some(1), &Input::Num(-50)));
        assert_eq!(g.extra["layout"], serde_json::json!({"1": [0, 0]}));
        assert_eq!(
            serde_json::to_value(&g).unwrap(),
            serde_json::from_str::<serde_json::Value>(text).unwrap()
        );
        let old: Graph = serde_json::from_str(r#"{"nodes":[]}"#).unwrap();
        assert_eq!(old.version, None, "draft 0 has no mark");
        // protocol 5: a submit without a label is as before; the queue's messages
        let m: ClientMsg = serde_json::from_str(r#"{"type":"submit","graph":{"nodes":[]}}"#).unwrap();
        assert!(matches!(m, ClientMsg::Submit { ref graph, ref label } if graph.nodes.is_empty() && label.is_empty()));
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"watch_queue"}"#).unwrap(),
            ClientMsg::WatchQueue
        );
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"watch_log"}"#).unwrap(),
            ClientMsg::WatchLog
        );
        assert_eq!(
            serde_json::to_value(ServerMsg::Log {
                lines: vec!["a".into()]
            })
            .unwrap(),
            serde_json::json!({"type": "log", "lines": ["a"]})
        );
        // protocol 11: freeing memory
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"free_memory"}"#).unwrap(),
            ClientMsg::FreeMemory
        );
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"memory_settings","idle_unload":1800}"#).unwrap(),
            ClientMsg::MemorySettings {
                idle_unload: 1800,
                release_text_encoders: false
            }
        );
        assert_eq!(
            serde_json::to_value(ServerMsg::Unloaded {
                models: 3,
                host_mb: [100, 0],
                gpu_mb: [9000, 500]
            })
            .unwrap(),
            serde_json::json!({"type": "unloaded", "models": 3, "host_mb": [100, 0], "gpu_mb": [9000, 500]})
        );
        let q = ServerMsg::Queue {
            running: None,
            waiting: vec![QueuedJob {
                job: 2,
                label: "fox".into(),
                mine: true,
                submitted: 5,
            }],
            paused: false,
        };
        assert_eq!(
            serde_json::to_value(&q).unwrap(),
            serde_json::json!({"type": "queue", "waiting": [{"job": 2, "label": "fox", "mine": true, "submitted": 5}]})
        );
        let f: ServerMsg = serde_json::from_str(r#"{"type":"failed","job":1,"error":"e","node":4}"#).unwrap();
        assert_eq!(
            f,
            ServerMsg::Failed {
                job: 1,
                error: "e".into(),
                node: Some(4),
                code: None
            }
        );
        // protocol 6: the cache
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"watch_cache"}"#).unwrap(),
            ClientMsg::WatchCache
        );
        assert_eq!(
            serde_json::from_str::<ClientMsg>(r#"{"type":"watch_system"}"#).unwrap(),
            ClientMsg::WatchSystem
        );
        let s = ServerMsg::System {
            system: SystemStats {
                cpu: 12.5,
                ram_used: 8,
                ram_total: 64,
                gpu: Some(90.0),
                vram_used: Some(20),
                vram_total: Some(32),
                gpu_temp: Some(61),
            },
        };
        let j = serde_json::to_string(&s).unwrap();
        assert_eq!(
            j,
            r#"{"type":"system","cpu":12.5,"ram_used":8,"ram_total":64,"gpu":90.0,"vram_used":20,"vram_total":32,"gpu_temp":61}"#
        );
        assert_eq!(serde_json::from_str::<ServerMsg>(&j).unwrap(), s);
        // without the GPU's figures
        let s = ServerMsg::System {
            system: SystemStats {
                cpu: 1.0,
                ram_used: 1,
                ram_total: 2,
                ..Default::default()
            },
        };
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            r#"{"type":"system","cpu":1.0,"ram_used":1,"ram_total":2}"#
        );
        let c = ServerMsg::Cache {
            cache: CacheKeys {
                keys: vec![vec![1, 1, 2, 0]],
                texts: vec!["fox".into()],
            },
        };
        assert_eq!(
            serde_json::to_value(&c).unwrap(),
            serde_json::json!({"type": "cache", "keys": [[1, 1, 2, 0]], "texts": ["fox"]})
        );
        assert_eq!(
            serde_json::from_value::<ServerMsg>(serde_json::to_value(&c).unwrap()).unwrap(),
            c
        );
    }

    /// docs/protocol.md, which clients in other languages are written from, names every message and every error code,
    /// and the protocol it describes is this one.
    #[test]
    fn the_protocols_document_names_every_message_and_code() {
        let (source, doc) = (include_str!("lib.rs"), include_str!("../../docs/protocol.md"));
        let mut names = vec![];
        for e in ["ClientMsg", "ServerMsg"] {
            let body = source.split_once(&format!("pub enum {e} {{\n")).unwrap().1;
            let body = body.split_once("\n}\n").unwrap().0;
            let of: Vec<&str> = body
                .lines()
                .filter_map(|l| l.strip_prefix("    ").filter(|l| l.starts_with(char::is_uppercase)))
                .map(|l| l.split([' ', ',', '{']).next().unwrap())
                .filter(|n| *n != "Unknown")
                .collect();
            assert!(of.len() > 30, "{e}: {of:?}");
            // (as serde names them: snake_case)
            names.extend(of.iter().map(|n| {
                n.char_indices()
                    .flat_map(|(i, c)| {
                        (i > 0 && c.is_uppercase())
                            .then_some('_')
                            .into_iter()
                            .chain(c.to_lowercase())
                    })
                    .collect::<String>()
            }));
        }
        let codes = source
            .split_once("pub mod code {")
            .unwrap()
            .1
            .split_once("\n}\n")
            .unwrap()
            .0;
        names.extend(
            codes
                .lines()
                .filter_map(|l| l.split_once("&str = \"")?.1.split('"').next().map(str::to_string)),
        );
        for n in names {
            assert!(
                doc.contains(&format!("`{n}`")) || doc.contains(&format!("\"type\":\"{n}\"")),
                "docs/protocol.md does not name {n}"
            );
        }
        assert!(doc.contains(&format!("It describes protocol {PROTOCOL}.")));
        assert!(
            doc.contains(&format!("\n| {PROTOCOL} | ")),
            "what protocol {PROTOCOL} added"
        );
    }

    /// A request's id and a reply's `re` sit beside the message's own fields, and a message without one reads and
    /// writes as it did before protocol 13.
    #[test]
    fn a_request_carries_its_id_and_its_answer_carries_it_back() {
        let r: Request = serde_json::from_str(r#"{"type":"cancel","job":3}"#).unwrap();
        assert_eq!((r.id, &r.msg), (None, &ClientMsg::Cancel { job: 3 }));
        assert_eq!(serde_json::to_string(&r).unwrap(), r#"{"type":"cancel","job":3}"#);
        let r: Request = serde_json::from_str(r#"{"id":7,"type":"watch_queue"}"#).unwrap();
        assert_eq!((r.id, &r.msg), (Some(7), &ClientMsg::WatchQueue));
        assert_eq!(serde_json::to_string(&r).unwrap(), r#"{"id":7,"type":"watch_queue"}"#);
        // every shape a message has: a graph of mixed inputs, any JSON, ids past 32 bits
        let graph: Graph = serde_json::from_str(
            r#"{"version":1,"nodes":[{"id":5,"type":"X","inputs":{"a":[4,0],"n":-42,"t":"a fox"}}],"layout":{"5":[1.5,2]}}"#,
        )
        .unwrap();
        for msg in [
            ClientMsg::Submit {
                graph,
                label: "mine".into(),
            },
            ClientMsg::SaveGraph {
                name: "g".into(),
                graph: serde_json::json!({"nodes": [], "view": [0.5, -1, null], "big": u64::MAX}),
            },
            ClientMsg::MemorySettings {
                idle_unload: 60,
                release_text_encoders: true,
            },
            ClientMsg::WatchVariables,
            ClientMsg::SaveVariables {
                library: serde_json::json!({"global": [{"name": "a", "value": "x"}], "environments": []}),
            },
            ClientMsg::Access { token: "t".into() },
            ClientMsg::NewToken,
            ClientMsg::WatchFolder { root: "graphs".into() },
            ClientMsg::CopyFiles {
                from_root: "output".into(),
                paths: vec!["a/x.png".into()],
                root: "input".into(),
                to: "".into(),
            },
            ClientMsg::MoveFiles {
                root: "graphs".into(),
                paths: vec!["a.json".into(), "b".into()],
                to: "c".into(),
                rewrite: false,
            },
            ClientMsg::RenameFile {
                root: "models".into(),
                path: "vae/a.safetensors".into(),
                name: "z.safetensors".into(),
                rewrite: true,
            },
            ClientMsg::ModelUses,
            ClientMsg::NewFolder {
                root: "graphs".into(),
                path: "n".into(),
            },
            ClientMsg::DuplicateFile {
                root: "graphs".into(),
                path: "a.json".into(),
            },
            ClientMsg::DeleteFiles {
                root: "graphs".into(),
                paths: vec!["a.json".into()],
            },
            ClientMsg::WatchTrash,
            ClientMsg::PutFile {
                root: "models".into(),
                path: "vae/a.safetensors".into(),
                size: 3 * PIECE,
                ends: None,
            },
            ClientMsg::PutFile {
                root: "input".into(),
                path: "a.wav".into(),
                size: 3 * PIECE,
                ends: Some(["ab".into(), "cd".into()]),
            },
            ClientMsg::PutChunk {
                root: "models".into(),
                path: "vae/a.safetensors".into(),
                size: 3 * PIECE,
                offset: PIECE,
                bytes: PIECE,
                sha256: "ab".into(),
            },
            ClientMsg::CancelPut {
                root: "models".into(),
                path: "vae/a.safetensors".into(),
                forget: true,
            },
            ClientMsg::GetFile {
                root: "output".into(),
                path: "a.webp".into(),
                offset: 0,
            },
            ClientMsg::Fetch {
                path: "vae/a.safetensors".into(),
                url: "https://example.com/a.safetensors".into(),
                size: Some(10),
                sha256: Some("ab".repeat(32)),
            },
            ClientMsg::StopFetch {
                path: "vae/a.safetensors".into(),
                forget: true,
            },
            ClientMsg::WatchFetches,
            ClientMsg::RestoreTrash { ids: vec!["1".into()] },
            ClientMsg::EmptyTrash { ids: vec![] },
            ClientMsg::SetFileSettings {
                settings: FileSettings {
                    trash: false,
                    keep_days: 30,
                },
            },
        ] {
            let r = Request {
                id: Some(u64::MAX),
                msg,
            };
            let j = serde_json::to_string(&r).unwrap();
            assert_eq!(serde_json::from_str::<Request>(&j).unwrap(), r, "{j}");
        }
        for msg in [
            ServerMsg::Hello {
                protocol: PROTOCOL,
                engine: "e".into(),
                catalog: vec![],
            },
            ServerMsg::Files {
                folder: "unet".into(),
                names: vec!["a".into(), "b".into(), "c".into()],
                families: vec![Some(Ok("MOSS-Image".into())), Some(Err("not a model".into())), None],
            },
            ServerMsg::Cache {
                cache: CacheKeys {
                    keys: vec![vec![1, 2]],
                    texts: vec!["fox\0".into()],
                },
            },
            ServerMsg::System {
                system: SystemStats {
                    cpu: 12.5,
                    ram_used: 8,
                    ram_total: 64,
                    gpu: Some(90.0),
                    ..Default::default()
                },
            },
            ServerMsg::GraphFile {
                name: "g".into(),
                graph: serde_json::json!({"nodes": [{"id": 1}], "x": -1.25}),
            },
            ServerMsg::Variables {
                library: serde_json::Value::Null,
            },
            ServerMsg::Access {
                write: true,
                local: true,
                renew: true,
            },
            ServerMsg::Token { token: "t".into() },
            ServerMsg::Folder {
                root: "graphs".into(),
                entries: vec![
                    FileEntry {
                        path: "sub".into(),
                        dir: true,
                        size: 10,
                        modified: 1,
                        family: None,
                    },
                    FileEntry {
                        path: "sub/a.json".into(),
                        dir: false,
                        size: 10,
                        modified: u64::MAX,
                        family: Some("MOSS-Image".into()),
                    },
                ],
                free: Some(12 << 30),
            },
            ServerMsg::PutAt {
                root: "models".into(),
                path: "vae/a.safetensors".into(),
                offset: PIECE,
                size: 3 * PIECE,
                done: false,
            },
            ServerMsg::FileData {
                root: "output".into(),
                path: "a.webp".into(),
                size: 10,
                offset: 0,
                bytes: 10,
            },
            ServerMsg::Fetches {
                items: vec![
                    FetchItem {
                        path: "vae/a.safetensors".into(),
                        url: "https://example.com/a.safetensors".into(),
                        size: Some(10),
                        done: 4,
                        rate: 1 << 20,
                        state: FetchState::Fetching,
                        ..Default::default()
                    },
                    FetchItem {
                        path: "loras/b.safetensors".into(),
                        url: "https://example.com/b".into(),
                        state: FetchState::Failed,
                        error: Some("no room".into()),
                        ..Default::default()
                    },
                ],
            },
            ServerMsg::Moved {
                root: "graphs".into(),
                moves: vec![["a.json".into(), "sub/a.json".into()]],
                rewritten: None,
            },
            ServerMsg::Moved {
                root: "models".into(),
                moves: vec![["vae/a.safetensors".into(), "vae/b.safetensors".into()]],
                rewritten: Some(vec!["fox".into()]),
            },
            ServerMsg::ModelUses {
                uses: [("vae/a.safetensors".to_string(), vec!["fox".to_string()])].into(),
            },
            ServerMsg::Copied {
                root: "input".into(),
                copies: vec![["a/x.png".into(), "x.png".into()]],
            },
            ServerMsg::Made {
                root: "graphs".into(),
                path: "a copy.json".into(),
            },
            ServerMsg::Deleted {
                root: "graphs".into(),
                paths: vec!["a.json".into()],
                trash: vec!["17".into()],
            },
            ServerMsg::Trash {
                items: vec![TrashItem {
                    id: "17".into(),
                    root: "graphs".into(),
                    path: "a.json".into(),
                    dir: false,
                    size: 3,
                    trashed: 5,
                }],
                settings: FileSettings::default(),
            },
            ServerMsg::Rejected {
                job: 1,
                errors: vec!["e".into()],
                problems: vec![Problem {
                    node: Some(2),
                    input: None,
                    message: "m".into(),
                    code: Some(code::CYCLE.into()),
                }],
            },
            ServerMsg::Error {
                message: "no".into(),
                code: None,
            },
            ServerMsg::Error {
                message: "no".into(),
                code: Some(code::NO_ACCESS.into()),
            },
        ] {
            for re in [None, Some(9)] {
                let r = Reply { re, msg: msg.clone() };
                let j = serde_json::to_string(&r).unwrap();
                assert_eq!(serde_json::from_str::<Reply>(&j).unwrap(), r, "{j}");
                // and a reader that knows no `re` reads the message all the same
                assert_eq!(serde_json::from_str::<ServerMsg>(&j).unwrap(), msg, "{j}");
            }
        }
        let j = serde_json::to_string(&Reply {
            re: Some(4),
            msg: ServerMsg::Saved { name: "g".into() },
        })
        .unwrap();
        assert_eq!(j, r#"{"re":4,"type":"saved","name":"g"}"#);
    }

    #[test]
    fn what_a_newer_engine_adds_is_read_as_unknown_not_refused() {
        // a message type this crate does not know, with or without a request's number
        let r: Reply = serde_json::from_str(r#"{"re":3,"type":"video_frame","job":1,"bytes":9}"#).unwrap();
        assert_eq!((r.re, r.msg), (Some(3), ServerMsg::Unknown));
        let m: ServerMsg = serde_json::from_str(r#"{"type":"video_frame"}"#).unwrap();
        assert_eq!(m, ServerMsg::Unknown);
        // an input kind this crate does not know: the rest of the hello still reads
        let hello = r#"{"type":"hello","protocol":99,"engine":"e","catalog":[{"type":"N","output":false,
            "inputs":[{"name":"a","kind":"colour","alpha":true},{"name":"b","kind":"num","lo":0,"hi":3}],
            "outputs":[]}]}"#;
        let ServerMsg::Hello { catalog, .. } = serde_json::from_str(hello).unwrap() else {
            panic!()
        };
        assert_eq!(catalog[0].inputs[0].kind, InputKind::Unknown);
        assert_eq!(catalog[0].inputs[1].kind, InputKind::Num { lo: 0, hi: 3 });
        // ...and the core refuses a graph that uses it rather than checking it as something else
        assert!(matches!(
            graph_core::spec(&InputKind::Unknown),
            graph_core::Spec::Wire { required: true, .. }
        ));
        // a fetch state this crate does not know
        let f: FetchState = serde_json::from_str(r#""paused""#).unwrap();
        assert_eq!(f, FetchState::Unknown);
        // (protocol 21) the log's error lines are marked after their source, and told by the mark alone
        let e = log_line("pixelago-server: job 3: failed: out of memory", true);
        assert_eq!(e, "pixelago-server: error: job 3: failed: out of memory");
        assert!(is_error_line(&e) && is_error_line(&log_line("no source", true)));
        for line in [
            "pixelago-server: job 3: done",
            "pixelago-server: 0 errors, cannot fail",
            "weight store: failed? no",
        ] {
            assert_eq!(log_line(line, false), line);
            assert!(!is_error_line(line), "{line}");
        }
        // (protocol 20) an error from before codes reads without one; a code this crate does not name still reads
        let e: ServerMsg = serde_json::from_str(r#"{"type":"error","message":"no"}"#).unwrap();
        assert_eq!(
            e,
            ServerMsg::Error {
                message: "no".into(),
                code: None
            }
        );
        let e: ServerMsg = serde_json::from_str(r#"{"type":"error","message":"no","code":"disk_full"}"#).unwrap();
        assert!(matches!(e, ServerMsg::Error { code: Some(c), .. } if c == "disk_full"));
    }
}
