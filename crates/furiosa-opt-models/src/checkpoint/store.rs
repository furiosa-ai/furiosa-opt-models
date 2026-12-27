//! A checkpoint: a config and tensors by name, mapped from a model's or a pipeline's files or given
//! in memory.
//!
//! - A model's folder holds the files its `model.safetensors.index.json` names, else its
//!   `.safetensors` files, and `config.json`.
//! - A pipeline's folder holds `model_index.json` and a folder per component, nested or not: a
//!   tensor's name is its folder's path, dotted, then its own (`video_vae.source.decoder..`), and
//!   the config is `model_index.json` with each folder's `config.json` at the folder's path.
//! - What a load reads of other files lies in the config too, under keys no published config has:
//!   `_model_index`, a pipeline's `model_index.json` before folders' configs replaced its entries;
//!   `_metadata` at a folder's path, its `metadata.json`; and `classifier_token_ids`, the IDs
//!   `tokenizer.json` gives the tokens of `classifier_from_token`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use safetensors::SafeTensors;
use serde_json::Value;

use crate::Error;
use crate::tensor::{Dtype, Tensor, host};

/// The config and stored tensors of one model or pipeline, as plain data.
#[derive(Clone, Default)]
pub struct Checkpoint {
    /// The parsed config, null when there is none.
    pub config: Value,
    pub tensors: BTreeMap<String, Tensor<host::Storage>>,
}

/// Counts the tensors, which run to thousands.
impl fmt::Debug for Checkpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Checkpoint")
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    /// The checkpoint of a model's or a pipeline's directory `dir`, its tensors mapped. A name in
    /// two files is refused; a model without `config.json` has a null config.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open(dir.as_ref()).map_err(Error::from)
    }

    fn open(directory: &Path) -> io::Result<Self> {
        fn folders(root: &Path, relative: &Path) -> io::Result<Vec<PathBuf>> {
            let mut entries = fs::read_dir(root.join(relative))?
                .map(|entry| Ok(relative.join(entry?.file_name())))
                .collect::<io::Result<Vec<PathBuf>>>()?;
            entries.sort();
            let hidden = |path: &PathBuf| {
                path.file_name()
                    .map(|name| name.as_encoded_bytes().starts_with(b"."))
            };
            entries.retain(|path| root.join(path).is_dir() && hidden(path) == Some(false));
            let nested = entries.into_iter().map(|folder| {
                let below = folders(root, &folder)?;
                Ok([vec![folder], below].concat())
            });
            Ok(nested.collect::<io::Result<Vec<_>>>()?.concat())
        }
        let invalid = |path: &Path, error: String| {
            let error = format!("{}: {error}", path.display());
            io::Error::new(io::ErrorKind::InvalidData, error)
        };
        let parse = |path: &Path| match fs::read(path) {
            Ok(bytes) => parse_json(&bytes)
                .map(Some)
                .map_err(|error| invalid(path, error.to_string())),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        };
        let index = directory.join("model_index.json");
        let pipeline = parse(&index)?;
        let folders = match &pipeline {
            Some(_) => folders(directory, Path::new(""))?,
            None => vec![PathBuf::new()],
        };
        let segments = |folder: &Path| {
            let segments: Option<Vec<String>> =
                folder.iter().map(|s| Some(s.to_str()?.into())).collect();
            segments.ok_or_else(|| invalid(&directory.join(folder), "a name not in UTF-8".into()))
        };
        let mut tensors = BTreeMap::new();
        for folder in &folders {
            let place = directory.join(folder);
            let prefix: String = segments(folder)?.into_iter().map(|s| s + ".").collect();
            // A hub snapshot may also hold the indexed weights under another layout, which
            // Transformers does not read (`consolidated.safetensors`).
            let index = place.join("model.safetensors.index.json");
            let mut files: Vec<_> = match parse(&index)? {
                Some(document) => {
                    let shards = document["weight_map"].as_object().ok_or_else(|| {
                        invalid(&index, "holds no weight_map of names to files".into())
                    })?;
                    let named = shards.values().map(|file| {
                        file.as_str()
                            .map(|file| place.join(file))
                            .ok_or_else(|| invalid(&index, format!("{file} is no file name")))
                    });
                    let named: io::Result<BTreeSet<_>> = named.collect();
                    named?.into_iter().collect()
                }
                None => fs::read_dir(&place)?
                    .map(|entry| Ok(entry?.path()))
                    .filter(|path| {
                        path.as_ref()
                            .is_ok_and(|path| path.extension().is_some_and(|e| e == "safetensors"))
                    })
                    .collect::<io::Result<_>>()?,
            };
            files.sort();
            for path in files {
                let named = |error: io::Error| match error.kind() {
                    io::ErrorKind::InvalidData => invalid(&path, error.to_string()),
                    _ => error,
                };
                for (name, stored) in map_tensors(&path).map_err(named)? {
                    let name = format!("{prefix}{name}");
                    if tensors.insert(name.clone(), stored).is_some() {
                        return Err(invalid(&path, format!("{name} is in another file too")));
                    }
                }
            }
        }
        let mut config = match &pipeline {
            None => parse(&directory.join("config.json"))?.unwrap_or_default(),
            Some(declared) => {
                let mut document = declared.clone();
                *entry(&mut document, &["_model_index".to_owned()])
                    .ok_or_else(|| invalid(&index, "is no JSON object".into()))? = declared.clone();
                for folder in &folders {
                    let mut place = segments(folder)?;
                    let path = directory.join(folder).join("config.json");
                    if let Some(component) = parse(&path)? {
                        *entry(&mut document, &place).ok_or_else(|| {
                            let nested = "nests in a component configured by no file";
                            invalid(&path, nested.into())
                        })? = component;
                    }
                    place.push("_metadata".into());
                    let metadata = parse(&directory.join(folder).join("metadata.json"))?;
                    // No load reads a component configured by no file: its declaration stays.
                    if let Some(metadata) = metadata
                        && let Some(place) = entry(&mut document, &place)
                    {
                        *place = metadata;
                    }
                }
                document
            }
        };
        if let Some(tokens) = config
            .get("classifier_from_token")
            .and_then(Value::as_array)
            && tokens.iter().all(Value::is_string)
            && let Some(tokenizer) = parse(&directory.join("tokenizer.json"))?
        {
            let tokens = tokens.iter().filter_map(Value::as_str);
            let ids: Vec<Value> = tokens.map(|token| token_id(&tokenizer, token)).collect();
            config["classifier_token_ids"] = ids.into();
        }
        Ok(Self { config, tensors })
    }
}

/// The tensors of the safetensors file at `path` by name, their bytes mapped.
fn map_tensors(path: &Path) -> io::Result<Vec<(String, Tensor<host::Storage>)>> {
    // SAFETY: nothing writes the checkpoint's files while it is open.
    let mapping = Arc::new(unsafe { Mmap::map(&File::open(path)?)? });
    let file = SafeTensors::deserialize(&mapping[..])
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    let mapped = file.tensors().into_iter().map(|(name, view)| {
        let start = view.data().as_ptr().addr() - mapping.as_ptr().addr();
        let stored = Tensor::from_mapped(
            Dtype::from_safetensors(view.dtype())?,
            view.shape().to_vec(),
            mapping.clone(),
            start..start + view.data().len(),
        );
        Ok((name, stored))
    });
    mapped.collect()
}

/// The value at `path` below `document`, null where nothing was; none below a value that is no
/// object.
fn entry<'a>(document: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    let mut place = document;
    for segment in path {
        if !(place.is_object() || place.is_null()) {
            return None;
        }
        place = &mut place[segment.as_str()];
    }
    Some(place)
}

/// The ID `tokenizer` gives `token`, an added token or one of its model's; for a token it does not
/// hold, the reason a load of its score head reports.
fn token_id(tokenizer: &Value, token: &str) -> Value {
    let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
    added
        .filter(|entry| entry["content"] == token)
        .find_map(|entry| entry["id"].as_u64())
        .or_else(|| tokenizer["model"]["vocab"][token].as_u64())
        .and_then(|id| u32::try_from(id).ok())
        .map_or_else(
            || format!("tokenizer.json holds no ID of {token:?}").into(),
            Value::from,
        )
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
    use serde_json::json;

    /// A directory gives its config, infinite floats included, or a null one.
    #[test]
    fn reads_the_config_of_a_directory() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        assert!(Checkpoint::from_dir(folder.path())?.config.is_null());
        fs::write(folder.path().join("config.json"), b"{\"a\": Infinity}")?;
        assert!(Checkpoint::from_dir(folder.path())?.config["a"].is_number());
        Ok(())
    }

    /// A pipeline's config keeps its index as declared and each folder's metadata at the folder's
    /// path, but none in place of a declaration no file configures.
    #[test]
    fn keeps_the_index_and_metadata_of_a_pipeline() -> Result<(), Error> {
        let root = tempfile::tempdir()?;
        let write = |name: &str, value: &Value| -> io::Result<()> {
            let path = root.path().join(name);
            fs::create_dir_all(path.parent().expect("a file lies in a folder"))?;
            fs::write(path, value.to_string())
        };
        let index = json!({"vae": ["lib", "Vae"], "scheduler": ["lib", "Scheduler"]});
        write("model_index.json", &index)?;
        write("vae/config.json", &json!({"width": 8}))?;
        write("vae/metadata.json", &json!({"at": "vae"}))?;
        write("vae/source/metadata.json", &json!({"at": "source"}))?;
        write("scheduler/metadata.json", &json!({"at": "scheduler"}))?;
        let expected = json!({
            "_model_index": index,
            "vae": {
                "width": 8,
                "_metadata": {"at": "vae"},
                "source": {"_metadata": {"at": "source"}},
            },
            "scheduler": ["lib", "Scheduler"],
        });
        assert_eq!(Checkpoint::from_dir(root.path())?.config, expected);
        Ok(())
    }

    /// The tokens a score head is read from take their IDs from `tokenizer.json`, an added token's
    /// first, and one it does not hold a reason instead.
    #[test]
    fn resolves_the_tokens_of_a_score_head() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        let write =
            |name: &str, value: Value| fs::write(folder.path().join(name), value.to_string());
        let config = json!({"classifier_from_token": ["no", "yes", "maybe"]});
        write("config.json", config.clone())?;
        assert_eq!(Checkpoint::from_dir(folder.path())?.config, config);
        write(
            "tokenizer.json",
            json!({
                "added_tokens": [{"id": 9, "content": "yes"}],
                "model": {"vocab": {"no": 2, "yes": 3}},
            }),
        )?;
        let config = Checkpoint::from_dir(folder.path())?.config;
        let ids = &config["classifier_token_ids"];
        assert_eq!((&ids[0], &ids[1]), (&json!(2), &json!(9)));
        assert!(
            ids[2]
                .as_str()
                .is_some_and(|reason| reason.contains("maybe"))
        );
        Ok(())
    }
}
