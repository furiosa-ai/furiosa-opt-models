//! What a load reads of a checkpoint: its config, assets and tensors, and the quantization the load
//! applies to them.
//!
//! - A [`View`] hides whether an entry is a stored tensor or a header alone, so one parser checks
//!   both; reading the values of a header fails.
//! - The checkpoint itself knows no quantization: [`View::quantized`] adds the one a load asks for.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::Quantization;
use super::store::{Checkpoint, parse_json};
use crate::Error;
use crate::tensor::{Dtype, StorageBytes, Tensor, TensorMeta, TensorView};

/// One checkpoint entry: a header, and the values it describes when the checkpoint holds them.
pub(crate) trait StoredEntry: Send + Sync + 'static {
    fn meta(&self) -> (Dtype, &[usize]);

    /// The entry's values, refused for a header; `name` is what the refusal calls it.
    fn view(&self, name: &str) -> Result<TensorView<'_>, Error>;

    /// Another handle to the same values, for a leaf that reads them after the parse.
    fn share(&self) -> Box<dyn StoredEntry>;
}

impl StoredEntry for Tensor<StorageBytes> {
    fn meta(&self) -> (Dtype, &[usize]) {
        (self.dtype(), self.shape())
    }

    fn view(&self, _: &str) -> Result<TensorView<'_>, Error> {
        Ok(Tensor::view(self))
    }

    fn share(&self) -> Box<dyn StoredEntry> {
        Box::new(self.clone())
    }
}

impl StoredEntry for TensorMeta {
    fn meta(&self) -> (Dtype, &[usize]) {
        (self.dtype, &self.shape)
    }

    fn view(&self, name: &str) -> Result<TensorView<'_>, Error> {
        Err(Error::InvalidInput(format!(
            "{name} is a header without values"
        )))
    }

    fn share(&self) -> Box<dyn StoredEntry> {
        Box::new(self.clone())
    }
}

trait Entries {
    fn find(&self, name: &str) -> Option<&dyn StoredEntry>;

    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_>;
}

impl<T: StoredEntry> Entries for BTreeMap<String, T> {
    fn find(&self, name: &str) -> Option<&dyn StoredEntry> {
        self.get(name).map(|entry| entry as &dyn StoredEntry)
    }

    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.keys().map(String::as_str))
    }
}

/// A checkpoint borrowed by one load, with the quantization that load applies.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    config: &'a serde_json::Value,
    assets: &'a BTreeMap<PathBuf, Arc<[u8]>>,
    entries: &'a dyn Entries,
    quantization: Option<Quantization>,
}

impl<T> Checkpoint<T> {
    /// This checkpoint as a load reads it, its weights as stored.
    pub(crate) fn view(&self) -> View<'_>
    where
        T: StoredEntry,
    {
        View {
            config: &self.config,
            assets: &self.assets,
            entries: &self.tensors,
            quantization: None,
        }
    }
}

impl<'a> View<'a> {
    /// The same checkpoint, whose BF16 projections the load quantizes as `quantization` says. A
    /// config that declares a quantization is refused: such a checkpoint loads its own weights.
    pub(crate) fn quantized(self, quantization: Quantization) -> Result<Self, Error> {
        if self.declaration()?.is_some() {
            return Err(Error::InvalidData {
                name: "config.json:quantization_config".into(),
                reason: "the checkpoint is quantized already, so it loads its own weights".into(),
            });
        }
        Ok(Self {
            quantization: Some(quantization),
            ..self
        })
    }

    /// How the load quantizes the projections the checkpoint stores in BF16, if it does.
    pub(crate) fn quantization(self) -> Option<Quantization> {
        self.quantization
    }

    /// The quantization the config declares for the stored weights: none when its
    /// `quantization_config` is absent or null, as Transformers reads it. A declaration only where
    /// frameworks also look, which a load would take for BF16, is refused.
    pub(crate) fn declaration(self) -> Result<Option<&'a serde_json::Value>, Error> {
        let config = self.config;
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

    pub(crate) fn config(self) -> &'a serde_json::Value {
        self.config
    }

    /// The names of every tensor, in order.
    pub(crate) fn names(self) -> impl Iterator<Item = &'a str> {
        self.entries.names()
    }

    pub(crate) fn contains(self, name: &str) -> bool {
        self.entry(name).is_some()
    }

    pub(crate) fn entry(self, name: &str) -> Option<&'a dyn StoredEntry> {
        self.entries.find(name)
    }

    /// Tensor `name`'s dtype and shape, read without its values.
    pub(crate) fn header(self, name: &str) -> Option<(Dtype, &'a [usize])> {
        self.entry(name).map(StoredEntry::meta)
    }

    /// Tensor `name` with its values.
    pub(crate) fn get(self, name: &str) -> Result<Option<TensorView<'a>>, Error> {
        self.entry(name).map(|entry| entry.view(name)).transpose()
    }

    /// The JSON asset at `relative`, a path below the checkpoint's root.
    pub(crate) fn document(self, relative: &Path) -> Result<serde_json::Value, Error> {
        let name = relative.to_string_lossy().into_owned();
        let Some(bytes) = self.assets.get(relative) else {
            return Err(Error::Missing(vec![name]));
        };
        parse_json(bytes).map_err(|error| Error::InvalidData {
            name,
            reason: error.to_string(),
        })
    }

    /// The id of the vocabulary entry `token` in the checkpoint's `tokenizer.json`, an added token
    /// or one of its model's.
    pub(crate) fn token(self, token: &str) -> Result<u32, Error> {
        let name = format!("tokenizer.json:{token}");
        let Some(bytes) = self.assets.get(Path::new("tokenizer.json")) else {
            return Err(Error::Missing(vec![name]));
        };
        let invalid = |reason: String| Error::InvalidData {
            name: name.clone(),
            reason,
        };
        let tokenizer: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|error| invalid(error.to_string()))?;
        let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
        let added = added
            .filter(|entry| entry["content"] == token)
            .find_map(|entry| entry["id"].as_u64());
        let id = added.or_else(|| tokenizer["model"]["vocab"][token].as_u64());
        let id = id.ok_or_else(|| invalid("the vocabulary holds no such token".into()))?;
        u32::try_from(id).map_err(|error| invalid(error.to_string()))
    }
}
