//! What the engine's tests share: the published checkpoints they read, the size a load chooses, and
//! how a size refuses another size's config.
//!
//! - A published checkpoint is a folder of a Hugging Face hub repository at a pinned commit, its
//!   config and its safetensors headers, fetched once into the hub's cache.
//! - The cache is `$HF_HOME`, else `~/.cache/huggingface`, as the hub's own tools find it; a folder's
//!   files sit under `assets/furiosa-opt-engine/<org>--<name>/<revision>`, each safetensors file cut
//!   to its header, so no tensor value is fetched or kept.
//! - A later run reads the cache and opens no connection; a gated repository is read with the token
//!   the hub's login stores in the cache.

#![allow(
    dead_code,
    reason = "each test file compiles this module and calls what it reads"
)]

use std::borrow::Cow;
use std::io::{self, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{HbmTensor, Keep, Request};
use furiosa_opt_engine::{Checkpoint, LoadError, LoadOptions};
use furiosa_opt_models::models::Family;
use furiosa_opt_std::prelude::Device;
use serde_json::Value;

/// The weights of a model folder stored whole, and the index of weights stored in shards, as
/// Transformers names them.
const WEIGHTS: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";

/// Tokens for "Instruct: Given a web search query, retrieve relevant passages that answer the
/// query. Query: What is the capital of China?" shared by the Qwen3 fixtures.
pub const QWEN3_INSTRUCT_PROMPT: [i32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

/// The greedy continuation of Qwen3-0.6B's shared instruct prompt.
pub const QWEN3_0_6B_CONTINUATION: [i32; 8] = [576, 3482, 2711, 3239, 374, 330, 22282, 594];

/// Llama's tokens for "Instruct: Given a web search query, retrieve relevant passages that answer
/// the query. Query: What is the capital of China?", shared by its FP8 and NVFP4 fixtures.
pub const LLAMA3_1_INSTRUCT_PROMPT: [i32; 27] = [
    128000, 644, 1257, 25, 16644, 264, 3566, 2778, 3319, 11, 17622, 9959, 47869, 430, 4320, 279,
    3319, 198, 2929, 25, 3923, 374, 279, 6864, 315, 5734, 30,
];

/// The directory of a hub checkpoint's files matching `include`, fetched at a pinned commit.
pub fn hub_snapshot(repository: &str, revision: &str, include: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repository, "--revision", revision, "--quiet"]);
    for pattern in include {
        command.args(["--include", pattern]);
    }
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx downloads the test checkpoint");
    assert!(output.status.success(), "the {repository} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}

/// A hub checkpoint at a pinned commit, with only the requested files downloaded.
pub fn hub_checkpoint(repository: &str, revision: &str, include: &[&str]) -> Checkpoint {
    Checkpoint::new(hub_snapshot(repository, revision, include), None).unwrap()
}

/// A current-thread runtime for the engine's asynchronous integration tests.
pub fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// Upload nonnegative test token IDs and build their decoder request.
pub async fn request_from_i32(
    device: &mut Device,
    token_ids: &[i32],
    rows: Vec<Vec<u32>>,
    cached: usize,
    keep: Keep,
) -> Request {
    let token_ids: Vec<u32> = token_ids
        .iter()
        .map(|&token| u32::try_from(token).unwrap())
        .collect();
    Request::from_token_ids(device, &token_ids, rows, cached, keep)
        .await
        .unwrap()
}

/// The one I32 token returned by a completed decoder call.
pub async fn read_token(device: &mut Device, tokens: HbmTensor) -> i32 {
    read_tokens(device, tokens)
        .await
        .into_iter()
        .next()
        .expect("the output holds one token")
}

/// The I32 tokens returned by a completed decoder call.
pub async fn read_tokens(device: &mut Device, tokens: HbmTensor) -> Vec<i32> {
    let mut bytes = vec![0; tokens.buffer.size()];
    tokens
        .buffer
        .to_host(&mut device.pdma)
        .output(&mut bytes[..])
        .await
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

/// A folder of a hub repository at a commit.
#[derive(Debug)]
pub struct Published {
    repo: Cow<'static, str>,
    revision: Cow<'static, str>,
    folder: Cow<'static, str>,
}

impl Published {
    /// The root folder of `repo` at the commit `revision`.
    pub const fn new(repo: &'static str, revision: &'static str) -> Self {
        Self {
            repo: Cow::Borrowed(repo),
            revision: Cow::Borrowed(revision),
            folder: Cow::Borrowed(""),
        }
    }

    /// A checkpoint whose pinned identity was read from a fixture manifest.
    pub fn from_owned(repo: String, revision: String) -> Self {
        Self {
            repo: Cow::Owned(repo),
            revision: Cow::Owned(revision),
            folder: Cow::Borrowed(""),
        }
    }

    /// The folder `folder` of this repository, as a pipeline holds a component.
    pub fn folder(self, folder: &'static str) -> Self {
        Self {
            folder: Cow::Borrowed(folder),
            ..self
        }
    }

    /// The tokenizer files of this pinned checkpoint, fetched without its model weights.
    pub fn tokenizer_snapshot(&self) -> PathBuf {
        let directory = self.directory();
        std::fs::create_dir_all(&directory).unwrap();
        let fast = directory.join("tokenizer.json");
        if !fast.exists() {
            if let Some(bytes) = self.get("tokenizer.json", None) {
                self.store("tokenizer.json", &bytes);
            }
        }
        if !fast.exists() {
            for file in ["tokenizer.model", "sentencepiece.bpe.model", "spiece.model"] {
                let path = directory.join(file);
                if path.exists() {
                    break;
                }
                if let Some(bytes) = self.get(file, None) {
                    self.store(file, &bytes);
                    break;
                }
            }
            if !fast.exists()
                && !["tokenizer.model", "sentencepiece.bpe.model", "spiece.model"]
                    .into_iter()
                    .any(|file| directory.join(file).exists())
            {
                panic!(
                    "{} holds no tokenizer.json or SentencePiece model",
                    self.repo
                );
            }
        }
        let config = directory.join("tokenizer_config.json");
        if !config.exists()
            && let Some(bytes) = self.get("tokenizer_config.json", None)
        {
            self.store("tokenizer_config.json", &bytes);
        }
        let template = directory.join("chat_template.jinja");
        if !template.exists()
            && let Some(bytes) = self.get("chat_template.jinja", None)
        {
            self.store("chat_template.jinja", &bytes);
        }
        directory
    }

    /// The folder's config.
    pub fn config(&self) -> serde_json::Value {
        let path = self.cached("config.json", || self.get("config.json", None));
        Checkpoint::parse_config(&std::fs::read(path).unwrap()).unwrap()
    }

    /// The folder's checkpoint of its config alone, holding no tensor: what a choice of model reads.
    pub fn checkpoint(&self) -> Checkpoint {
        let empty = tempfile::tempdir().unwrap();
        Checkpoint::new(empty.path(), Some(self.config())).unwrap()
    }

    /// The folder's checkpoint without values: its config, and the name, dtype and shape of every
    /// tensor of the files its index names, else of its `model.safetensors`, read from the headers.
    pub fn declared(&self) -> Checkpoint {
        self.cached("config.json", || self.get("config.json", None));
        let cached = |file| self.directory().join(file).exists();
        if !cached(INDEX) && !cached(WEIGHTS) {
            match self.get(INDEX, None) {
                // The index is stored last: a cached one means every file it names is cached.
                Some(index) => {
                    let document = Checkpoint::parse_config(&index).unwrap();
                    let files = document["weight_map"].as_object().unwrap().values();
                    let mut files: Vec<&str> = files.map(|file| file.as_str().unwrap()).collect();
                    files.sort_unstable();
                    files.dedup();
                    for file in files {
                        self.cached(file, || self.header(file));
                    }
                    self.store(INDEX, &index);
                }
                None => {
                    self.cached(WEIGHTS, || self.header(WEIGHTS));
                }
            }
        }
        Checkpoint::declared(self.directory()).unwrap()
    }

    /// The hub's cache.
    fn home() -> PathBuf {
        let home = std::env::var_os("HF_HOME").map(PathBuf::from);
        home.unwrap_or_else(|| std::env::home_dir().unwrap().join(".cache/huggingface"))
    }

    /// The folder's directory in the cache.
    fn directory(&self) -> PathBuf {
        let repo = self.repo.replace('/', "--");
        Self::home()
            .join("assets/furiosa-opt-engine")
            .join(repo)
            .join(self.revision.as_ref())
            .join(self.folder.as_ref())
    }

    /// The cached `file` of the folder, stored from `fetch` when the cache lacks it.
    fn cached(&self, file: &str, fetch: impl FnOnce() -> Option<Vec<u8>>) -> PathBuf {
        let path = self.directory().join(file);
        if !path.exists() {
            let bytes = fetch().unwrap_or_else(|| panic!("{} holds no {file}", self.repo));
            self.store(file, &bytes);
        }
        path
    }

    /// `bytes` stored as the folder's `file`, whole or not at all, so a reader never sees a part.
    fn store(&self, file: &str, bytes: &[u8]) {
        let path = self.directory().join(file);
        let folder = path.parent().unwrap();
        std::fs::create_dir_all(folder).unwrap();
        let mut written = tempfile::NamedTempFile::new_in(folder).unwrap();
        written.write_all(bytes).unwrap();
        written.persist(&path).unwrap();
    }

    /// The safetensors header of the folder's `file`: its length, then the JSON it measures.
    fn header(&self, file: &str) -> Option<Vec<u8>> {
        let length = self.get(file, Some(0..8))?;
        let size = u64::from_le_bytes(length.as_slice().try_into().unwrap());
        let json = self.get(file, Some(8..8 + size))?;
        Some([length, json].concat())
    }

    /// The bytes `range` of the folder's `file` on the hub, or all of them; `None` when the
    /// commit holds no such file.
    fn get(&self, file: &str, range: Option<Range<u64>>) -> Option<Vec<u8>> {
        let path = Path::new(self.folder.as_ref()).join(file);
        let path = path.to_str().unwrap();
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{path}",
            self.repo.as_ref(),
            self.revision.as_ref()
        );
        let config = ureq::Agent::config_builder()
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .build();
        let mut request = ureq::Agent::new_with_config(config).get(&url);
        if let Ok(token) = std::fs::read_to_string(Self::home().join("token")) {
            request = request.header("Authorization", format!("Bearer {}", token.trim()));
        }
        let limit = match &range {
            Some(range) => {
                let bytes = format!("bytes={}-{}", range.start, range.end - 1);
                request = request.header("Range", bytes);
                // The reader refuses to read on once it took the limit, even at the body's end.
                range.end - range.start + 1
            }
            None => u64::MAX,
        };
        match request.call() {
            Ok(mut response) => {
                let body = response.body_mut().with_config().limit(limit);
                Some(
                    body.read_to_vec()
                        .unwrap_or_else(|error| panic!("{url}: {error}")),
                )
            }
            Err(ureq::Error::StatusCode(404)) => None,
            Err(error) => panic!("{url}: {error}"),
        }
    }
}

/// The size of the implementation a load of `checkpoint` chooses under `architecture`.
pub fn size(architecture: &str, checkpoint: &Checkpoint) -> Result<&'static str, LoadError> {
    Ok(LoadOptions::new()
        .architecture(architecture)?
        .parse(checkpoint)?
        .size())
}

/// `S` parses `config`, the parsed size dropped.
pub fn parse<S: Family>(config: &Value) -> io::Result<()> {
    S::parse(config).map(drop)
}

/// That `error`, a size's refusal of `config`, names a field where `config` differs from `own`, the
/// size's own config, with both values.
pub fn refuses_by_difference(error: &io::Error, config: &Value, own: &Value) {
    let reason = error.to_string();
    let text = |value: &Value| value.as_str().map_or(value.to_string(), str::to_owned);
    let field = reason
        .split_once(": ")
        .map_or(reason.as_str(), |(field, _)| field);
    let (found, held) = (text(&config[field]), text(&own[field]));
    assert_ne!(found, held, "{reason}");
    let named = reason.starts_with(&format!("{field}: {found}, ")) && reason.ends_with(&held);
    assert!(named, "{reason}");
}
