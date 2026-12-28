//! A checkpoint: its JSON documents by file and its tensors by name, mapped from a model's or a
//! pipeline's files or given in memory.
//!
//! - [`configs`] reads documents under the names a Hugging Face repository gives their files, as
//!   they are, and opens no weight file; [`tensors`] maps weights and reads no config.
//! - A model's folder holds `config.json` or `adapter_config.json`, `tokenizer.json`, and the files
//!   its `model.safetensors.index.json` names, else its `.safetensors` files.
//! - A pipeline's folder holds `model_index.json` and a folder per component, nested or not, each
//!   with its `config.json`, `metadata.json` and weights: a tensor's name is its folder's path,
//!   dotted, then its own (`video_vae.source.decoder..`).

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
use crate::tensor::{Dtype, Tensor, host};

/// The document that makes a folder a pipeline's.
const PIPELINE: &str = "model_index.json";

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
            .chain([PIPELINE.to_owned()])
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
    let mut tensors = BTreeMap::new();
    for (place, prefix) in places {
        for path in shards(dir, &place)? {
            for (name, stored) in map_tensors(&path)? {
                let name = format!("{prefix}{name}");
                if tensors.insert(name.clone(), stored).is_some() {
                    return Err(invalid(&path, format!("{name} is in another file too")));
                }
            }
        }
    }
    Ok(tensors)
}

/// The refusal of the file or folder at `path` for `reason`.
fn invalid(path: &Path, reason: impl fmt::Display) -> Error {
    Error::InvalidData {
        name: path.display().to_string(),
        reason: reason.to_string(),
    }
}

/// The JSON document at `path`, if there is a file.
fn parse(path: &Path) -> Result<Option<Value>, Error> {
    match fs::read(path) {
        Ok(bytes) => parse_json(&bytes)
            .map(Some)
            .map_err(|error| invalid(path, error)),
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
                .ok_or_else(|| invalid(path, "a name not in UTF-8"))?;
            let folder = format!("{prefix}{name}");
            let below = below(path, &format!("{folder}/"))?;
            Ok([vec![folder], below].concat())
        });
        Ok(nested.collect::<Result<Vec<_>, Error>>()?.concat())
    }
    match dir.join(PIPELINE).try_exists()? {
        true => below(dir, "").map(Some),
        false => Ok(None),
    }
}

/// The safetensors files of the folder `place` of the checkpoint `root`: those its index names, each
/// inside the checkpoint, else all it holds.
fn shards(root: &Path, place: &Path) -> Result<BTreeSet<PathBuf>, Error> {
    // A hub snapshot may also hold the indexed weights under another layout, which Transformers
    // does not read (`consolidated.safetensors`).
    let index = place.join("model.safetensors.index.json");
    let Some(document) = parse(&index)? else {
        let entries = fs::read_dir(place)?.map(|entry| Ok(entry?.path()));
        return entries
            .filter(|path: &io::Result<PathBuf>| {
                path.as_ref().map_or(true, |path| {
                    path.extension().is_some_and(|e| e == "safetensors")
                })
            })
            .collect::<io::Result<_>>()
            .map_err(Error::from);
    };
    let shards = document["weight_map"]
        .as_object()
        .ok_or_else(|| invalid(&index, "holds no weight_map of names to files"))?;
    let root = root.canonicalize()?;
    let blobs = blobs(&root);
    let files: BTreeSet<&str> = shards
        .values()
        .map(|file| {
            file.as_str()
                .ok_or_else(|| invalid(&index, format!("{file} is no file name")))
        })
        .collect::<Result<_, _>>()?;
    files
        .into_iter()
        .map(|file| {
            let outside = || invalid(&index, format!("{file:?} is outside the checkpoint"));
            let mut parts = Path::new(file).components().peekable();
            if parts.peek().is_none() || !parts.all(|part| matches!(part, Component::Normal(_))) {
                return Err(outside());
            }
            let shard = place.join(file).canonicalize()?;
            let inside = |folder: &PathBuf| shard.starts_with(folder);
            match inside(&root) || blobs.iter().any(inside) {
                true => Ok(shard),
                false => Err(outside()),
            }
        })
        .collect()
}

/// Where the Hugging Face cache keeps the files that the snapshot `root` links to: the `blobs` of its
/// repository, `<cache>/<repository>/snapshots/<revision>`, and those the cache's repositories share.
fn blobs(root: &Path) -> Vec<PathBuf> {
    let snapshots = root.parent();
    let Some(snapshots) = snapshots.filter(|folder| folder.ends_with("snapshots")) else {
        return Vec::new();
    };
    (snapshots.ancestors().skip(1).take(2))
        .filter_map(|folder| folder.join("blobs").canonicalize().ok())
        .collect()
}

/// The tensors of the safetensors file at `path` by name, their bytes mapped.
fn map_tensors(path: &Path) -> Result<Vec<(String, Tensor<host::Storage>)>, Error> {
    // SAFETY: nothing writes the checkpoint's files while it is open.
    let mapping = Arc::new(unsafe { Mmap::map(&File::open(path)?)? });
    let file = SafeTensors::deserialize(&mapping[..]).map_err(|error| invalid(path, error))?;
    let mapped = file.tensors().into_iter().map(|(name, view)| {
        let start = view.data().as_ptr().addr() - mapping.as_ptr().addr();
        let dtype = Dtype::from_safetensors(view.dtype())
            .map_err(|error| invalid(path, format!("{name}: {error}")))?;
        let stored = Tensor::from_mapped(
            dtype,
            view.shape().to_vec(),
            mapping.clone(),
            start..start + view.data().len(),
        );
        Ok((name, stored))
    });
    mapped.collect()
}

/// `bytes` parsed as the JSON Python's `json` writes, which spells an infinite float as a bare
/// `Infinity` or `-Infinity` outside strings; a bare `NaN` stays refused.
fn parse_json(bytes: &[u8]) -> serde_json::Result<Value> {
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
}
