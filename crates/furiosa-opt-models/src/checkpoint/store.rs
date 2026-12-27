//! A checkpoint: tensors by name, mapped from a model's or a pipeline's files or given in memory,
//! and its config.
//!
//! - A model's folder holds the files its `model.safetensors.index.json` names, else its
//!   `.safetensors` files, and `config.json`.
//! - A pipeline's folder holds `model_index.json` and a folder per component, nested or not: a
//!   tensor's name is its folder's path, dotted, then its own (`video_vae.source.decoder..`), and
//!   the config is `model_index.json` with each folder's `config.json` at the folder's path.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use safetensors::SafeTensors;
use safetensors::tensor::Metadata;

use super::{Load, Loader, Quantization};
use crate::Error;
use crate::tensor::{Dtype, Storage, Tensor, TensorView};

/// Tensors by name and the config of one model or pipeline. Stage 1 parses it into validated lazy
/// [`Storage`] or partial delta leaves without copying bytes or touching a device; an empty
/// checkpoint gathers the chunks of an update.
#[derive(Clone, Default)]
pub struct Checkpoint {
    pub(super) config: serde_json::Value,
    pub(super) tensors: BTreeMap<String, Tensor<Storage>>,
    /// The folder the checkpoint was opened from, which holds its tokenizer; empty in memory.
    pub(super) directory: PathBuf,
    /// How a load quantizes the projections the checkpoint stores in BF16, if it does.
    pub(super) quantization: Option<Quantization>,
}

impl fmt::Debug for Checkpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Checkpoint")
            .field("directory", &self.directory)
            .field("tensors", &self.tensors.len())
            .field("quantization", &self.quantization)
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    /// The checkpoint of a model's or a pipeline's `directory`, its tensors mapped, and `config`,
    /// or the directory's own when it is `None`. A name in two files is refused.
    pub fn open(
        directory: impl AsRef<Path>,
        config: Option<serde_json::Value>,
    ) -> Result<Self, Error> {
        Self::open_with(directory.as_ref(), config, |path| {
            // SAFETY: nothing writes the checkpoint's files while it is open.
            let mapping = Arc::new(unsafe { Mmap::map(&File::open(path)?)? });
            let file = SafeTensors::deserialize(&mapping[..])
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
            let mapped = file.tensors().into_iter().map(|(name, view)| {
                let start = view.data().as_ptr().addr() - mapping.as_ptr().addr();
                let stored = Tensor::<Storage>::from_mapped(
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

    /// [`Checkpoint::open`] with `config_json`, when given, parsed as the JSON Python's `json`
    /// writes, whose infinite floats are bare `Infinity`.
    pub fn open_with_json(
        directory: impl AsRef<Path>,
        config_json: Option<&[u8]>,
    ) -> Result<Self, Error> {
        let config = config_json
            .map(Self::parse_config)
            .transpose()
            .map_err(|error| Error::InvalidData {
                name: "config".into(),
                reason: error.to_string(),
            })?;
        Self::open(directory, config)
    }

    /// An in-memory checkpoint built from validated stored [`Tensor`]s, with no config.
    pub fn from_tensors(tensors: BTreeMap<String, Tensor<Storage>>) -> Self {
        Self {
            tensors,
            ..Self::default()
        }
    }

    /// This checkpoint with every tensor's bytes copied into host memory, where neither the page
    /// cache's eviction nor a later change to its files reaches them. A checkpoint declared without
    /// values is refused.
    pub fn read(&self) -> Result<Self, Error> {
        let read = |(name, stored): (&String, &Tensor<Storage>)| {
            let bytes = stored
                .bytes()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "cannot read tensors from a declared-only checkpoint".into(),
                    )
                })?
                .to_vec();
            let range = 0..bytes.len();
            let stored = Tensor::<Storage>::from_mapped(
                stored.dtype(),
                stored.shape().to_vec(),
                Arc::new(bytes),
                range,
            );
            Ok((name.clone(), stored))
        };
        Ok(Self {
            config: self.config.clone(),
            tensors: self
                .tensors
                .iter()
                .map(read)
                .collect::<Result<_, Error>>()?,
            directory: self.directory.clone(),
            quantization: self.quantization,
        })
    }

    /// The checkpoint of a model's or a pipeline's `directory` without values: its config, and each
    /// tensor's dtype and shape from the header of each of its files, as `open` finds them; a file
    /// may hold its header alone, and a load of values panics.
    #[doc(hidden)]
    pub fn declared(directory: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_with(directory.as_ref(), None, |path| {
            let mut file = File::open(path)?;
            let mut length = [0; 8];
            file.read_exact(&mut length)?;
            let mut header = Vec::new();
            file.take(u64::from_le_bytes(length))
                .read_to_end(&mut header)?;
            let header: Metadata = serde_json::from_slice(&header)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            let declared = header.tensors().into_iter().map(|(name, info)| {
                let dtype = Dtype::from_safetensors(info.dtype)?;
                Ok((name, Tensor::<Storage>::declared(dtype, info.shape.clone())))
            });
            declared.collect()
        })
        .map_err(Error::from)
    }

    /// The same tensors and config, read as a framework quantizes a BF16 checkpoint online: each
    /// projection that holds E4M3 codes quantizes its BF16 weight as `quantization` says. A config
    /// that declares a quantization is refused: such a checkpoint loads its own weights.
    #[doc(hidden)]
    pub fn quantized(&self, quantization: Quantization) -> Result<Self, Error> {
        if self.declaration()?.is_some() {
            return Err(Error::InvalidData {
                name: "config.json:quantization_config".into(),
                reason: "the checkpoint is quantized already, so it loads its own weights".into(),
            });
        }
        Ok(Self {
            config: self.config.clone(),
            tensors: self.tensors.clone(),
            directory: self.directory.clone(),
            quantization: Some(quantization),
        })
    }

    /// How a load quantizes the projections the checkpoint stores in BF16, if it does.
    pub(crate) fn quantization(&self) -> Option<Quantization> {
        self.quantization
    }

    /// The quantization the config declares for the stored weights: none when its
    /// `quantization_config` is absent or null, as Transformers reads it. A declaration only where
    /// frameworks also look, which a load would take for BF16, is refused.
    pub(crate) fn declaration(&self) -> Result<Option<&serde_json::Value>, Error> {
        let declared = |key: &str| self.config.pointer(key).filter(|found| !found.is_null());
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

    /// Parses this checkpoint strictly into `T` without copying bytes or touching a device.
    pub(crate) fn load<T: Load>(&self) -> Result<T, Error> {
        Loader::new(self).strict(T::load)
    }

    /// Parses this checkpoint as a partial delta into `T` without copying bytes or touching a
    /// device.
    pub(crate) fn load_delta<T: Load>(&self) -> Result<T, Error> {
        Loader::delta(self).strict(T::load)
    }

    /// The tensor `name`.
    pub(crate) fn get(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensors.get(name).map(|stored| stored.view(name))
    }

    /// Cloned handle to stored tensor `name`, sharing its backing bytes.
    pub fn tensor(&self, name: &str) -> Option<Tensor<Storage>> {
        self.tensors.get(name).cloned()
    }

    pub(super) fn stored(&self, name: &str) -> Option<&Tensor<Storage>> {
        self.tensors.get(name)
    }

    /// Tensor `name`'s header entry, its dtype and shape, read without its values.
    pub(crate) fn header(&self, name: &str) -> Option<(Dtype, &[usize])> {
        self.tensors
            .get(name)
            .map(|stored| (stored.dtype(), stored.shape()))
    }

    /// The names of every tensor, in order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    /// Whether the checkpoint holds a tensor `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the checkpoint holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn config(&self) -> &serde_json::Value {
        &self.config
    }

    /// Read a JSON document relative to the directory this checkpoint was opened from.
    ///
    /// Paths must be nonempty and root-relative, with normal components only. In-memory
    /// checkpoints have no document directory and refuse filesystem access.
    pub(crate) fn document(&self, relative: &Path) -> Result<serde_json::Value, Error> {
        let name = relative.to_string_lossy().into_owned();
        if relative.as_os_str().is_empty()
            || !relative
                .components()
                .all(|component| matches!(component, Component::Normal(_)))
        {
            return Err(Error::Unsupported {
                name,
                reason: "a checkpoint document requires a nonempty root-relative path".into(),
            });
        }
        if self.directory.as_os_str().is_empty() {
            return Err(Error::Unsupported {
                name,
                reason: "an in-memory checkpoint has no document directory".into(),
            });
        }
        let invalid = |reason: String| Error::InvalidData {
            name: name.clone(),
            reason,
        };
        let bytes = match fs::read(self.directory.join(relative)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Missing(vec![name]));
            }
            Err(error) => return Err(invalid(error.to_string())),
        };
        Self::parse_config(&bytes).map_err(|error| invalid(error.to_string()))
    }

    /// The id of the vocabulary entry `token` in the checkpoint's `tokenizer.json`, an added token
    /// or one of its model's.
    pub(crate) fn token(&self, token: &str) -> Result<u32, Error> {
        let name = format!("tokenizer.json:{token}");
        let path = self.directory.join("tokenizer.json");
        let invalid = |reason: String| Error::InvalidData {
            name: name.clone(),
            reason,
        };
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Missing(vec![name]));
            }
            Err(error) => return Err(invalid(error.to_string())),
        };
        let tokenizer: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|error| invalid(error.to_string()))?;
        let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
        let added = added
            .filter(|entry| entry["content"] == token)
            .find_map(|entry| entry["id"].as_u64());
        let id = added.or_else(|| tokenizer["model"]["vocab"][token].as_u64());
        let id = id.ok_or_else(|| invalid("the vocabulary holds no such token".into()))?;
        u32::try_from(id).map_err(|error| invalid(error.to_string()))
    }

    /// `bytes` parsed as a config, the JSON Python's `json` writes, which spells an infinite float
    /// as a bare `Infinity` or `-Infinity` outside strings; a bare `NaN` stays refused.
    pub(crate) fn parse_config(bytes: &[u8]) -> serde_json::Result<serde_json::Value> {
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

    /// Adds the tensor `name`; a second tensor of one name, or bytes that do not fill `shape`, are
    /// refused.
    #[doc(hidden)]
    pub fn insert(
        &mut self,
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        data: Vec<u8>,
    ) -> Result<(), Error> {
        let invalid = |reason: String| Error::InvalidData {
            name: name.into(),
            reason,
        };
        let stored = Tensor::<Storage>::from_bytes(dtype, shape.to_vec(), data)
            .map_err(|error| invalid(error.to_string()))?;
        if self.tensors.contains_key(name) {
            return Err(invalid("already in the checkpoint".into()));
        }
        self.tensors.insert(name.into(), stored);
        Ok(())
    }

    /// Removes the tensor `name`; whether the checkpoint held it.
    #[doc(hidden)]
    pub fn remove(&mut self, name: &str) -> bool {
        self.tensors.remove(name).is_some()
    }

    fn open_with(
        directory: &Path,
        config: Option<serde_json::Value>,
        read: impl Fn(&Path) -> io::Result<Vec<(String, Tensor<Storage>)>>,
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
        let parse = |path: &Path| -> io::Result<serde_json::Value> {
            Self::parse_config(&fs::read(path)?).map_err(|error| invalid(path, error.to_string()))
        };
        let model_index = directory.join("model_index.json");
        let pipeline = model_index.try_exists()?;
        let folders = match pipeline {
            true => folders(directory, Path::new(""))?,
            false => vec![PathBuf::new()],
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
            let mut files: Vec<_> = match fs::read(&index) {
                Ok(bytes) => {
                    let document = Self::parse_config(&bytes)
                        .map_err(|error| invalid(&index, error.to_string()))?;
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
                Err(error) if error.kind() == io::ErrorKind::NotFound => fs::read_dir(&place)?
                    .map(|entry| Ok(entry?.path()))
                    .filter(|path| {
                        path.as_ref()
                            .is_ok_and(|path| path.extension().is_some_and(|e| e == "safetensors"))
                    })
                    .collect::<io::Result<_>>()?,
                Err(error) => return Err(error),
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
        let config = match (config, pipeline) {
            (Some(config), _) => config,
            (None, false) => parse(&directory.join("config.json"))?,
            (None, true) => {
                let mut document = parse(&model_index)?;
                for folder in &folders {
                    let path = directory.join(folder).join("config.json");
                    if !path.try_exists()? {
                        continue;
                    }
                    let mut place = &mut document;
                    for segment in segments(folder)? {
                        if !(place.is_object() || place.is_null()) {
                            let nested = "nests in a component configured by no file";
                            return Err(invalid(&path, nested.into()));
                        }
                        place = &mut place[segment.as_str()];
                    }
                    *place = parse(&path)?;
                }
                document
            }
        };
        Ok(Self {
            config,
            tensors,
            directory: directory.into(),
            quantization: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checkpoint declared without values has none to copy into host memory.
    #[test]
    fn refuses_to_read_a_declared_checkpoint() {
        let stored = Tensor::<Storage>::declared(Dtype::Bf16, vec![2]);
        let checkpoint = Checkpoint::from_tensors([("weight".to_owned(), stored)].into());
        assert!(matches!(checkpoint.read(), Err(Error::InvalidInput(_))));
    }
}
