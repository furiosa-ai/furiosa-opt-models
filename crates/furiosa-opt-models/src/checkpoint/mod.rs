//! Read a model's or a pipeline's checkpoint from its directory: [`Checkpoint::open`] composes its
//! JSON documents, [`configs`], with its mapped tensors, [`tensors`].
//!
//! - [`configs`] reads documents under the names a Hugging Face repository gives their files, as
//!   they are, and opens no weight file; [`tensors`] maps weights and reads no config.
//! - A model's folder holds `config.json` or `adapter_config.json`, `tokenizer.json`, and the files
//!   its `model.safetensors.index.json` names, else its `.safetensors` files.
//! - A pipeline's folder holds `model_index.json` and a folder per component, nested or not, each
//!   with its `config.json`, `metadata.json` and weights: a tensor's name is its folder's path,
//!   dotted, then its own (`video_vae.source.decoder..`).
//!
//! Inside the crate, this module also loads weight trees from a checkpoint:
//!
//! - [`Load`] parses a [`View`] of a checkpoint into a tree in [`host::Storage`], or one of tensors
//!   alone into an update, whose tree lacks the leaves they leave out, without a device. It checks names, dtypes and shapes and copies no
//!   weight bytes: a leaf holds a [`Reader`] of them.
//! - Of the values, a parse reads the scales of one element and compares a stored copy of a tied
//!   weight. Every other refusal of a value, such as a scale that is not finite, is the transfer's.
//! - [`tree`] moves trees between `host::Storage`, [`host::Dram`], `Dram` and `&Dram`. It converts,
//!   quantizes, splits and packs a leaf when it moves it, so a load onto a device holds the host
//!   copies of one layer of one leaf at a time.

mod loader;
mod tuple;

pub(crate) mod codec;
pub(crate) mod config;
pub(crate) mod load;
pub(crate) mod pipeline;
pub(crate) mod tree;

pub(crate) use furiosa_opt_kernels::tensor::memory::Transfer;
pub(crate) use furiosa_opt_kernels::tensor::quantization::Quantization;
pub(crate) use loader::{Loader, Reader};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use safetensors::SafeTensors;
use serde_json::Value;

use crate::Error;
use crate::tensor::{Dtype, Tensor, TensorView, host};
use load::quantization::online::Online;

/// The configs and stored tensors of one model or pipeline, as plain data.
#[derive(Clone, Default)]
pub struct Checkpoint {
    /// Each JSON document by its file's path in the checkpoint, such as `config.json` or
    /// `transformer/config.json`.
    pub configs: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor<host::Storage>>,
}

/// Names the documents and counts the tensors, which run to thousands.
impl fmt::Debug for Checkpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Checkpoint")
            .field("configs", &self.configs.keys())
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    /// The checkpoint of a model's or a pipeline's directory `dir`: its [`configs`] and
    /// [`tensors`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self {
            configs: configs(&dir)?,
            tensors: tensors(&dir)?,
        })
    }
}

/// The JSON documents of a model's or a pipeline's directory `dir` by their paths in it, those it
/// lacks left out; opens no weight file.
///
/// - A model's are `config.json`, `adapter_config.json` and `tokenizer.json`.
/// - A pipeline's are `model_index.json` and each folder's `config.json` and `metadata.json`.
///
/// A malformed document is [`Error::InvalidData`]; [`Error::Io`] is a failure to read a file.
pub fn configs(dir: impl AsRef<Path>) -> Result<BTreeMap<String, Value>, Error> {
    let dir = dir.as_ref();
    fs::metadata(dir)?;
    let names = match components(dir)? {
        None => ["config.json", "adapter_config.json", "tokenizer.json"]
            .map(str::to_owned)
            .to_vec(),
        Some(folders) => folders
            .iter()
            .flat_map(|folder| {
                ["config.json", "metadata.json"].map(|name| format!("{folder}/{name}"))
            })
            .chain([pipeline::INDEX.to_owned()])
            .collect(),
    };
    names
        .into_iter()
        .filter_map(|name| {
            let document = parse(&dir.join(&name)).transpose()?;
            Some(document.map(|document| (name, document)))
        })
        .collect()
}

/// The tensors of a model's or a pipeline's directory `dir` by name, their bytes mapped; reads no
/// config.
///
/// A malformed file, a dtype no tensor stores, a name in two files and an index that names a file
/// outside the checkpoint are [`Error::InvalidData`]; [`Error::Io`] is a failure to open or map a
/// file.
pub fn tensors(dir: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor<host::Storage>>, Error> {
    let dir = dir.as_ref();
    let places: Vec<(PathBuf, String)> = match components(dir)? {
        None => vec![(dir.to_owned(), String::new())],
        Some(folders) => folders
            .iter()
            .map(|folder| (dir.join(folder), folder.replace('/', ".") + "."))
            .collect(),
    };
    let invalid = |path: &Path, reason: String| Error::InvalidData {
        name: path.display().to_string(),
        reason,
    };
    let mut tensors = BTreeMap::new();
    for (place, prefix) in places {
        // A hub snapshot may also hold the indexed weights under another layout, which Transformers
        // does not read (`consolidated.safetensors`).
        let index = place.join("model.safetensors.index.json");
        // The files the index names, each inside the checkpoint, else all the folder holds.
        let shards: BTreeSet<PathBuf> = match parse(&index)? {
            None => {
                let entries = fs::read_dir(place)?.map(|entry| Ok(entry?.path()));
                entries
                    .filter(|path: &io::Result<PathBuf>| {
                        path.as_ref().map_or(true, |path| {
                            path.extension().is_some_and(|e| e == "safetensors")
                        })
                    })
                    .collect::<io::Result<_>>()?
            }
            Some(document) => {
                let map = document["weight_map"].as_object().ok_or_else(|| {
                    invalid(&index, "holds no weight_map of names to files".into())
                })?;
                let root = dir.canonicalize()?;
                // The Hugging Face cache keeps the files that a snapshot,
                // `<cache>/<repository>/snapshots/<revision>`, links to in the `blobs` of its
                // repository, and those its repositories share in the cache's.
                let snapshots = root.parent().filter(|folder| folder.ends_with("snapshots"));
                let blobs: Vec<PathBuf> = (snapshots.into_iter())
                    .flat_map(|snapshots| snapshots.ancestors().skip(1).take(2))
                    .filter_map(|folder| folder.join("blobs").canonicalize().ok())
                    .collect();
                let files: BTreeSet<&str> = map
                    .values()
                    .map(|file| {
                        file.as_str()
                            .ok_or_else(|| invalid(&index, format!("{file} is no file name")))
                    })
                    .collect::<Result<_, _>>()?;
                files
                    .into_iter()
                    .map(|file| {
                        let outside =
                            || invalid(&index, format!("{file:?} is outside the checkpoint"));
                        let mut parts = Path::new(file).components().peekable();
                        if parts.peek().is_none()
                            || !parts.all(|part| matches!(part, Component::Normal(_)))
                        {
                            return Err(outside());
                        }
                        let shard = place.join(file).canonicalize()?;
                        let inside = |folder: &PathBuf| shard.starts_with(folder);
                        match inside(&root) || blobs.iter().any(inside) {
                            true => Ok(shard),
                            false => Err(outside()),
                        }
                    })
                    .collect::<Result<_, Error>>()?
            }
        };
        for path in shards {
            // SAFETY: nothing writes the checkpoint's files while it is open.
            let mapping = Arc::new(unsafe { Mmap::map(&File::open(&path)?)? });
            let file = SafeTensors::deserialize(&mapping[..])
                .map_err(|error| invalid(&path, error.to_string()))?;
            for (name, view) in file.tensors() {
                let start = view.data().as_ptr().addr() - mapping.as_ptr().addr();
                let dtype = Dtype::from_safetensors(view.dtype())
                    .map_err(|error| invalid(&path, format!("{name}: {error}")))?;
                let stored = Tensor::from_mapped(
                    dtype,
                    view.shape().to_vec(),
                    mapping.clone(),
                    start..start + view.data().len(),
                );
                let name = format!("{prefix}{name}");
                if tensors.insert(name.clone(), stored).is_some() {
                    return Err(invalid(&path, format!("{name} is in another file too")));
                }
            }
        }
    }
    Ok(tensors)
}

/// The JSON document at `path`, if there is a file.
fn parse(path: &Path) -> Result<Option<Value>, Error> {
    match fs::read(path) {
        Ok(bytes) => parse_json(&bytes)
            .map(Some)
            .map_err(|error| Error::InvalidData {
                name: path.display().to_string(),
                reason: error.to_string(),
            }),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// The folders below a pipeline's directory `dir`, hidden ones left out, by their paths in it with
/// `/` between names; none for a model's directory.
fn components(dir: &Path) -> Result<Option<Vec<String>>, Error> {
    fn below(place: &Path, prefix: &str) -> Result<Vec<String>, Error> {
        let mut entries = fs::read_dir(place)?
            .map(|entry| Ok(entry?.path()))
            .collect::<io::Result<Vec<PathBuf>>>()?;
        entries.sort();
        let hidden = |path: &PathBuf| {
            path.file_name()
                .is_none_or(|name| name.as_encoded_bytes().starts_with(b"."))
        };
        entries.retain(|path| path.is_dir() && !hidden(path));
        let nested = entries.iter().map(|path| {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| Error::InvalidData {
                    name: path.display().to_string(),
                    reason: "a name not in UTF-8".into(),
                })?;
            let folder = format!("{prefix}{name}");
            let below = below(path, &format!("{folder}/"))?;
            Ok([vec![folder], below].concat())
        });
        Ok(nested.collect::<Result<Vec<_>, Error>>()?.concat())
    }
    match dir.join(pipeline::INDEX).try_exists()? {
        true => below(dir, "").map(Some),
        false => Ok(None),
    }
}

/// `bytes` parsed as the JSON Python's `json` writes, which spells an infinite float as a bare
/// `Infinity` or `-Infinity` outside strings; a bare `NaN` stays refused.
pub fn parse_json(bytes: &[u8]) -> serde_json::Result<Value> {
    let mut normalized = Vec::with_capacity(bytes.len());
    let (mut quoted, mut escaped, mut boundary, mut index) = (false, false, true, 0);
    while index < bytes.len() {
        let byte = bytes[index];
        if quoted {
            normalized.push(byte);
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
                boundary = false;
            }
            index += 1;
            continue;
        }
        // `1e9999` overflows to an infinite float, and arbitrary-precision numbers keep it as is.
        let infinity = [
            (b"-Infinity".as_slice(), b"-1e9999".as_slice()),
            (b"Infinity".as_slice(), b"1e9999".as_slice()),
        ]
        .into_iter()
        .find(|(spelling, _)| {
            bytes[index..].starts_with(spelling)
                && boundary
                && bytes[index + spelling.len()..]
                    .iter()
                    .copied()
                    .find(|v| !v.is_ascii_whitespace())
                    .is_none_or(|v| matches!(v, b',' | b']' | b'}'))
        });
        if let Some((spelling, number)) = infinity {
            normalized.extend_from_slice(number);
            boundary = false;
            index += spelling.len();
        } else {
            normalized.push(byte);
            quoted = byte == b'"';
            if !byte.is_ascii_whitespace() {
                boundary = matches!(byte, b':' | b'[' | b',');
            }
            index += 1;
        }
    }
    serde_json::from_slice(&normalized)
}

static NO_CONFIG: Value = Value::Null;

static NO_CONFIGS: BTreeMap<String, Value> = BTreeMap::new();

/// The documents and tensors one load borrows, with the quantization that load applies.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    configs: &'a BTreeMap<String, Value>,
    /// The document the load reads as its config.
    document: &'a str,
    tensors: &'a BTreeMap<String, Tensor<host::Storage>>,
    quantization: Option<Online>,
}

impl Checkpoint {
    /// This checkpoint as a load reads it, its weights as stored.
    pub(crate) fn view(&self) -> View<'_> {
        View {
            configs: &self.configs,
            ..View::from_tensors(&self.tensors)
        }
    }
}

impl<'a> View<'a> {
    /// `tensors` alone, with a null config.
    pub(crate) fn from_tensors(tensors: &'a BTreeMap<String, Tensor<host::Storage>>) -> Self {
        Self {
            configs: &NO_CONFIGS,
            document: "config.json",
            tensors,
            quantization: None,
        }
    }

    /// The same checkpoint, whose config is its document `name`, `Missing` when it holds none.
    pub(crate) fn configured(self, name: &str) -> Result<Self, Error> {
        let (document, _) = self
            .configs
            .get_key_value(name)
            .ok_or_else(|| Error::Missing(vec![name.into()]))?;
        Ok(Self { document, ..self })
    }

    /// The same checkpoint, whose BF16 projections the load quantizes as `quantization` says, if at
    /// all. A config that declares a quantization is refused then: such a checkpoint loads its own
    /// weights.
    pub(crate) fn quantized(self, quantization: Option<Quantization>) -> Result<Self, Error> {
        let Some(quantization) = quantization else {
            return Ok(self);
        };
        if self.declaration()?.is_some() {
            return Err(Error::InvalidData {
                name: "config.json:quantization_config".into(),
                reason: "the checkpoint is quantized already, so it loads its own weights".into(),
            });
        }
        Ok(Self {
            quantization: Some(quantization.try_into()?),
            ..self
        })
    }

    /// How the load quantizes the projections the checkpoint stores in BF16, if it does.
    pub(crate) fn quantization(self) -> Option<Online> {
        self.quantization
    }

    /// The quantization the config declares for the stored weights: none when its
    /// `quantization_config` is absent or null, as Transformers reads it. A declaration only where
    /// frameworks also look, which a load would take for BF16, is refused.
    pub(crate) fn declaration(self) -> Result<Option<&'a Value>, Error> {
        let config = self.config();
        let declared = |key: &str| config.pointer(key).filter(|found| !found.is_null());
        if let Some(declaration) = declared("/quantization_config") {
            return Ok(Some(declaration));
        }
        let misplaced = ["/text_config/quantization_config", "/compression_config"];
        match misplaced.into_iter().find(|key| declared(key).is_some()) {
            Some(key) => Err(Error::Unsupported {
                name: format!("config.json:{}", key[1..].replace('/', ".")),
                reason: "a quantization is read only from the top-level quantization_config".into(),
            }),
            None => Ok(None),
        }
    }

    /// The document the load reads as its config, null when the checkpoint holds none.
    pub(crate) fn config(self) -> &'a Value {
        self.document(self.document).unwrap_or(&NO_CONFIG)
    }

    /// The name of the document [`View::config`] reads.
    pub(crate) fn config_name(self) -> &'a str {
        self.document
    }

    /// The document `name`, if the checkpoint holds it.
    pub(crate) fn document(self, name: &str) -> Option<&'a Value> {
        self.configs.get(name)
    }

    /// The document `name`, refused unless it is an object.
    pub(crate) fn object(self, name: &str) -> Result<&'a Value, Error> {
        let document = self
            .document(name)
            .ok_or_else(|| Error::Missing(vec![name.to_owned()]))?;
        if !document.is_object() {
            return Err(Error::InvalidData {
                name: name.into(),
                reason: "expected a configuration object".into(),
            });
        }
        Ok(document)
    }

    /// The names of every tensor, in order.
    pub(crate) fn names(self) -> impl Iterator<Item = &'a str> {
        self.tensors.keys().map(String::as_str)
    }

    pub(crate) fn contains(self, name: &str) -> bool {
        self.header(name).is_some()
    }

    /// Another handle to tensor `name`.
    pub(crate) fn stored(self, name: &str) -> Option<Tensor<host::Storage>> {
        self.tensors.get(name).cloned()
    }

    /// Tensor `name`'s values, borrowed with their dtype and shape.
    pub(crate) fn tensor(self, name: &str) -> Option<TensorView<'a>> {
        self.tensors.get(name).map(Tensor::view)
    }

    /// Tensor `name`'s dtype and shape, read without its values.
    pub(crate) fn header(self, name: &str) -> Option<(Dtype, &'a [usize])> {
        let stored = self.tensors.get(name)?;
        Some((stored.dtype(), stored.shape()))
    }

    /// The architectures the checkpoint names: those of its config's `architectures` and `_class_name`, then
    /// the pipeline of its `model_index.json`.
    pub(crate) fn architectures(self) -> Result<Vec<&'a str>, Error> {
        let config = self.config();
        let index = self.document(pipeline::INDEX);
        let names: Vec<&str> = config["architectures"]
            .as_array()
            .into_iter()
            .flatten()
            .chain([&config["_class_name"]])
            .chain(index.map(|index| &index["_class_name"]))
            .filter_map(Value::as_str)
            .collect();
        if names.is_empty() {
            let name = match index {
                Some(_) => "model_index.json:_class_name",
                None => "config.json:architectures",
            };
            return Err(Error::InvalidData {
                name: name.into(),
                reason: "the config names no architecture".into(),
            });
        }
        Ok(names)
    }
}

/// A tree that parses itself from a checkpoint through a [`Loader`], without a device.
pub(crate) trait Load: Sized {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error>;
}

/// The reads of one node's children, in visit order. A non-`Missing` error ends traversal;
/// otherwise every missing checkpoint name across all children is reported together.
#[derive(Default)]
pub(crate) struct Children {
    missing: Vec<String>,
    /// The error that ended the traversal of a tree its [`Loader`] builds.
    failed: Option<Error>,
}

impl Children {
    /// Records missing names from `read` and returns `Ok(None)`, or propagates any other error.
    pub(crate) fn ask<T>(&mut self, read: Result<T, Error>) -> Result<Option<T>, Error> {
        match read {
            Ok(value) => Ok(Some(value)),
            Err(Error::Missing(names)) => {
                self.missing.extend(names);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the assembled node or `Missing` containing every absent name recorded.
    pub(crate) fn node<T>(self, node: Option<T>) -> Result<T, Error> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        node.ok_or_else(|| Error::missing(self.missing))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use serde_json::json;

    fn write(root: &Path, name: &str, bytes: impl AsRef<[u8]>) -> Result<(), Error> {
        let path = root.join(name);
        fs::create_dir_all(path.parent().expect("a file lies in a folder"))?;
        Ok(fs::write(path, bytes)?)
    }

    /// A safetensors file of one tensor `w`.
    fn weights() -> Vec<u8> {
        let view = TensorView::new(safetensors::Dtype::BF16, vec![1], &[0, 0]).unwrap();
        safetensors::serialize([("w", view)], &None).unwrap()
    }

    /// A model's directory gives the documents it holds under their file names, infinite floats
    /// included, without its weights' index or any file no load reads.
    #[test]
    fn reads_the_documents_of_a_model() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        let root = folder.path();
        assert!(configs(root)?.is_empty());
        write(root, "config.json", b"{\"a\": Infinity}")?;
        write(root, "tokenizer.json", b"{}")?;
        write(root, "generation_config.json", b"{}")?;
        write(root, "model.safetensors.index.json", b"{")?;
        write(root, "nested/config.json", b"{}")?;
        let found = configs(root)?;
        assert!(found.keys().eq(["config.json", "tokenizer.json"]));
        assert!(found["config.json"]["a"].is_number());
        Ok(())
    }

    /// A pipeline's directory gives its index and each folder's documents as their files hold
    /// them, and its tensors under their folders' dotted paths; hidden folders give nothing.
    #[test]
    fn keeps_the_documents_of_a_pipeline_apart() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        let root = folder.path();
        let documents = [
            ("model_index.json", json!({"vae": ["lib", "Vae"]})),
            ("vae/config.json", json!({"width": 8})),
            ("vae/metadata.json", json!({"at": "vae"})),
            ("vae/source/metadata.json", json!({"at": "source"})),
        ];
        for (name, document) in &documents {
            write(root, name, document.to_string())?;
        }
        write(root, ".cache/config.json", b"{")?;
        write(root, "vae/source/model.safetensors", weights())?;
        let expected = documents.map(|(name, document)| (name.to_owned(), document));
        let Checkpoint { configs, tensors } = Checkpoint::open(root)?;
        assert_eq!(configs, BTreeMap::from(expected));
        assert!(tensors.keys().eq(["vae.source.w"]));
        Ok(())
    }

    /// An index names files inside its checkpoint, or that a Hugging Face snapshot links to in its
    /// repository's or its cache's blobs; a path or a link that leaves them is refused.
    #[test]
    fn refuses_a_shard_outside_the_checkpoint() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        let repository = folder.path().join("models--a--b");
        let root = repository.join("snapshots/0");
        let index = |file: &str| {
            let document = json!({"weight_map": {"w": file}}).to_string();
            write(&root, "model.safetensors.index.json", document)
        };
        write(folder.path(), "outside.safetensors", weights())?;
        write(&repository, "blobs/1", weights())?;
        write(&root, "part/inside.safetensors", weights())?;
        std::os::unix::fs::symlink("../../blobs/1", root.join("blob.safetensors"))?;
        write(folder.path(), "blobs/ab/2", weights())?;
        std::os::unix::fs::symlink("../../blobs/ab/2", repository.join("blobs/2"))?;
        std::os::unix::fs::symlink("../../blobs/2", root.join("shared.safetensors"))?;
        std::os::unix::fs::symlink(
            folder.path().join("outside.safetensors"),
            root.join("link.safetensors"),
        )?;
        for file in [
            "part/inside.safetensors",
            "blob.safetensors",
            "shared.safetensors",
        ] {
            index(file)?;
            assert!(tensors(&root)?.keys().eq(["w"]), "{file}");
        }
        let absolute = root.join("part/inside.safetensors");
        let refused = [
            "../../../outside.safetensors",
            "part/../part/inside.safetensors",
            absolute.to_str().expect("a UTF-8 path"),
            "link.safetensors",
            "",
        ];
        for file in refused {
            index(file)?;
            let error = tensors(&root).unwrap_err();
            assert!(
                matches!(&error, Error::InvalidData { reason, .. } if reason.contains("outside")),
                "{file}: {error:?}"
            );
        }
        Ok(())
    }

    /// Malformed content is `InvalidData` by its file, whichever function meets it, and each
    /// ignores what the other reads; a missing directory or shard is `Io`.
    #[test]
    fn classifies_refusals_by_their_cause() -> Result<(), Error> {
        const INDEX: &str = "model.safetensors.index.json";
        let stored = weights();
        let header = br#"{"w": {"dtype": "C64", "shape": [1], "data_offsets": [0, 8]}}"#;
        let length = (header.len() as u64).to_le_bytes();
        let unserved = [&length[..], header, &[0; 8]].concat();
        let refused: [(&[(&str, &[u8])], &str); 6] = [
            (&[("a.safetensors", b"short")], "a.safetensors"),
            (&[("a.safetensors", &unserved)], "a.safetensors"),
            (
                &[("a.safetensors", &stored), ("b.safetensors", &stored)],
                "b.safetensors",
            ),
            (&[(INDEX, b"{")], INDEX),
            (&[(INDEX, b"{}")], INDEX),
            (&[(INDEX, br#"{"weight_map": {"w": 1}}"#)], INDEX),
        ];
        for (files, name) in refused {
            let folder = tempfile::tempdir()?;
            for (file, bytes) in files {
                write(folder.path(), file, bytes)?;
            }
            assert!(configs(folder.path())?.is_empty());
            let error = tensors(folder.path()).unwrap_err();
            assert!(
                matches!(&error, Error::InvalidData { name: found, .. } if found.ends_with(name)),
                "{name}: {error:?}"
            );
        }
        let folder = tempfile::tempdir()?;
        write(folder.path(), "config.json", b"{")?;
        assert!(tensors(folder.path())?.is_empty());
        for error in [
            configs(folder.path()).unwrap_err(),
            Checkpoint::open(folder.path()).unwrap_err(),
        ] {
            assert!(
                matches!(&error, Error::InvalidData { name, .. } if name.ends_with("config.json")),
                "{error:?}"
            );
        }
        write(folder.path(), INDEX, br#"{"weight_map": {"w": "gone"}}"#)?;
        let missing = folder.path().join("missing");
        for error in [
            tensors(folder.path()).unwrap_err(),
            tensors(&missing).unwrap_err(),
            configs(&missing).unwrap_err(),
        ] {
            assert!(
                matches!(&error, Error::Io(source) if source.kind() == io::ErrorKind::NotFound),
                "{error:?}"
            );
        }
        Ok(())
    }

    /// A bare infinity is an infinite float wherever a value stands, and one inside text or a
    /// longer word is no number; a bare `NaN` is refused.
    #[test]
    fn reads_the_infinities_python_writes() {
        let read = |text: &str| parse_json(text.as_bytes());
        let floats = |value: &Value| super::config::parse::<Vec<f64>>(value).unwrap();
        let found = read(r#"{"a": [-Infinity, 1.5, Infinity ], "b":Infinity}"#).unwrap();
        assert_eq!(floats(&found["a"]), [f64::NEG_INFINITY, 1.5, f64::INFINITY]);
        assert_eq!(super::config::parse::<f64>(&found["b"]), Ok(f64::INFINITY));
        let text = r#"{"Infinity": "-Infinity, \"Infinity\"", "b": ["Infinity"]}"#;
        let expected = json!({"Infinity": "-Infinity, \"Infinity\"", "b": ["Infinity"]});
        assert_eq!(read(text).unwrap(), expected);
        for refused in [
            "NaN",
            "[NaN]",
            "[Infinity2]",
            "[+Infinity]",
            "[--Infinity]",
            "{Infinity: 1}",
        ] {
            assert!(read(refused).is_err(), "{refused}");
        }
    }
}
