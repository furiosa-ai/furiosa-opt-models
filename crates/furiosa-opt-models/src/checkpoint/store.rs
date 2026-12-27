//! A checkpoint: tensors by name, mapped from a model's or a pipeline's files or given in memory,
//! its config, and the JSON files beside them.
//!
//! - A model's folder holds the files its `model.safetensors.index.json` names, else its
//!   `.safetensors` files, and `config.json`.
//! - A pipeline's folder holds `model_index.json` and a folder per component, nested or not: a
//!   tensor's name is its folder's path, dotted, then its own (`video_vae.source.decoder..`), and
//!   the config is `model_index.json` with each folder's `config.json` at the folder's path.
//! - The assets are `tokenizer.json`, `model_index.json` and each folder's `metadata.json`, those
//!   the folder holds, by their paths below it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use safetensors::SafeTensors;
use safetensors::tensor::Metadata;

use crate::Error;
use crate::tensor::{Dtype, StorageBytes, Tensor, TensorMeta};

/// Tensors by name, config and JSON assets of one model or pipeline: plain data, whose entries are
/// stored tensors or, as [`Checkpoint::headers`] reads them, their [`TensorMeta`] alone.
#[derive(Clone)]
pub struct Checkpoint<T = Tensor<StorageBytes>> {
    /// The parsed config, null when there is none.
    pub config: serde_json::Value,
    pub tensors: BTreeMap<String, T>,
    /// The files a load reads beside the weights, by their paths below the checkpoint's root.
    pub assets: BTreeMap<PathBuf, Arc<[u8]>>,
}

impl<T> Default for Checkpoint<T> {
    fn default() -> Self {
        Self {
            config: serde_json::Value::Null,
            tensors: BTreeMap::new(),
            assets: BTreeMap::new(),
        }
    }
}

/// Counts the tensors and names the assets, whose contents run to megabytes.
impl<T> fmt::Debug for Checkpoint<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Checkpoint")
            .field("tensors", &self.tensors.len())
            .field("assets", &self.assets.keys())
            .finish_non_exhaustive()
    }
}

impl Checkpoint<Tensor<StorageBytes>> {
    /// The checkpoint of a model's or a pipeline's directory `dir`, its tensors mapped. A name in
    /// two files is refused; a model without `config.json` has a null config.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open(dir.as_ref(), |path| {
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
        })
        .map_err(Error::from)
    }
}

impl Checkpoint<TensorMeta> {
    /// [`Checkpoint::from_dir`] reading only the header of each file, which may hold nothing else.
    pub fn headers(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open(dir.as_ref(), |path| {
            let mut file = File::open(path)?;
            let mut length = [0; 8];
            file.read_exact(&mut length)?;
            let mut header = Vec::new();
            file.take(u64::from_le_bytes(length))
                .read_to_end(&mut header)?;
            let header: Metadata = serde_json::from_slice(&header)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            let entries = header.tensors().into_iter().map(|(name, info)| {
                let dtype = Dtype::from_safetensors(info.dtype)?;
                let shape = info.shape.clone();
                Ok((name, TensorMeta { dtype, shape }))
            });
            entries.collect()
        })
        .map_err(Error::from)
    }
}

impl<T> Checkpoint<T> {
    /// A checkpoint of `tensors` alone, with a null config and no asset.
    pub fn from_tensors(tensors: BTreeMap<String, T>) -> Self {
        Self {
            tensors,
            ..Self::default()
        }
    }

    /// This checkpoint with each tensor replaced by what `f` makes of it.
    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> Checkpoint<U> {
        Checkpoint {
            config: self.config,
            tensors: self
                .tensors
                .into_iter()
                .map(|(name, tensor)| (name, f(tensor)))
                .collect(),
            assets: self.assets,
        }
    }

    /// This checkpoint with each tensor under the name `f` gives it, without those it gives none.
    /// Of tensors given one name, the last in the order of the old names stays.
    pub fn rekey(self, mut f: impl FnMut(&str) -> Option<String>) -> Self {
        let tensors = self.tensors.into_iter();
        Self {
            tensors: tensors
                .filter_map(|(name, tensor)| Some((f(&name)?, tensor)))
                .collect(),
            ..self
        }
    }

    /// This checkpoint overlaid with `overlay`: its tensors and assets win, and its config unless
    /// null.
    pub fn merge(mut self, overlay: Self) -> Self {
        self.tensors.extend(overlay.tensors);
        self.assets.extend(overlay.assets);
        if !overlay.config.is_null() {
            self.config = overlay.config;
        }
        self
    }

    pub fn with_config(mut self, config: serde_json::Value) -> Self {
        self.config = config;
        self
    }

    fn open(
        directory: &Path,
        read: impl Fn(&Path) -> io::Result<Vec<(String, T)>>,
    ) -> io::Result<Self> {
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
        let found = |path: &Path| match fs::read(path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        };
        let parse = |path: &Path| -> io::Result<Option<serde_json::Value>> {
            found(path)?
                .map(|bytes| parse_json(&bytes))
                .transpose()
                .map_err(|error| invalid(path, error.to_string()))
        };
        let pipeline = parse(&directory.join("model_index.json"))?;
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
                for (name, stored) in read(&path).map_err(named)? {
                    let name = format!("{prefix}{name}");
                    if tensors.insert(name.clone(), stored).is_some() {
                        return Err(invalid(&path, format!("{name} is in another file too")));
                    }
                }
            }
        }
        let config = match pipeline {
            None => parse(&directory.join("config.json"))?.unwrap_or_default(),
            Some(mut document) => {
                for folder in &folders {
                    let path = directory.join(folder).join("config.json");
                    let Some(component) = parse(&path)? else {
                        continue;
                    };
                    let mut place = &mut document;
                    for segment in segments(folder)? {
                        if !(place.is_object() || place.is_null()) {
                            let nested = "nests in a component configured by no file";
                            return Err(invalid(&path, nested.into()));
                        }
                        place = &mut place[segment.as_str()];
                    }
                    *place = component;
                }
                document
            }
        };
        let sidecars = ["tokenizer.json", "model_index.json"].map(PathBuf::from);
        let metadata = folders.iter().map(|folder| folder.join("metadata.json"));
        let assets = sidecars.into_iter().chain(metadata).filter_map(|path| {
            let bytes = found(&directory.join(&path)).transpose()?;
            Some(bytes.map(|bytes| (path, Arc::<[u8]>::from(bytes))))
        });
        Ok(Self {
            config,
            tensors,
            assets: assets.collect::<io::Result<_>>()?,
        })
    }
}

/// `bytes` parsed as the JSON Python's `json` writes, which spells an infinite float as a bare
/// `Infinity` or `-Infinity` outside strings; a bare `NaN` stays refused.
pub(super) fn parse_json(bytes: &[u8]) -> serde_json::Result<serde_json::Value> {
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

    fn entries(names: &[&str], shape: usize) -> BTreeMap<String, TensorMeta> {
        let meta = TensorMeta {
            dtype: Dtype::Bf16,
            shape: vec![shape],
        };
        let entries = names.iter().map(|&name| (name.to_owned(), meta.clone()));
        entries.collect()
    }

    /// A directory gives its config, infinite floats included, and the JSON assets it holds.
    #[test]
    fn reads_config_and_assets_of_a_directory() -> Result<(), Error> {
        let folder = tempfile::tempdir()?;
        assert!(Checkpoint::from_dir(folder.path())?.config.is_null());
        fs::write(folder.path().join("config.json"), b"{\"a\": Infinity}")?;
        fs::write(folder.path().join("tokenizer.json"), b"{}")?;
        let checkpoint = Checkpoint::from_dir(folder.path())?;
        assert!(checkpoint.config["a"].is_number());
        assert_eq!(&*checkpoint.assets[Path::new("tokenizer.json")], b"{}");
        assert_eq!(checkpoint.assets.len(), 1);
        Ok(())
    }

    /// An overlay's tensors win, and its config only when it has one.
    #[test]
    fn overlays_tensors_and_config() {
        let base = Checkpoint::from_tensors(entries(&["a", "b"], 1)).with_config(json!({"x": 1}));
        let merged = base.merge(Checkpoint::from_tensors(entries(&["b", "c"], 2)));
        let shapes: Vec<_> = merged
            .tensors
            .iter()
            .map(|(name, meta)| (name.as_str(), meta.shape[0]))
            .collect();
        assert_eq!(shapes, [("a", 1), ("b", 2), ("c", 2)]);
        assert_eq!(merged.config, json!({"x": 1}));
        let replaced = merged.merge(Checkpoint::default().with_config(json!({"x": 2})));
        assert_eq!(replaced.config, json!({"x": 2}));
    }

    /// A tensor keeps its entry under its new name, and one given no name is left out.
    #[test]
    fn rekeys_tensors_by_prefix() {
        let checkpoint = Checkpoint::from_tensors(entries(&["other.a", "vae.a"], 3));
        let stripped = checkpoint.rekey(|name| name.strip_prefix("vae.").map(str::to_owned));
        assert_eq!(stripped.tensors, entries(&["a"], 3));
    }
}
