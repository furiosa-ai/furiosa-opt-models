//! What a load reads: documents and tensors by name, and the quantization the load applies to them.
//!
//! - A [`View`] hides which memory a tensor lies in and whether an entry is its header alone, so
//!   one parser checks all; reading the values of a header fails.
//! - A view reads one document as its config: `config.json` unless [`View::configured`] names
//!   another. A view of tensors alone, which update a loaded model, reads a null config.
//! - Neither knows a quantization: [`View::quantized`] adds the one a load asks for.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Checkpoint, Quantization};
use crate::Error;
#[cfg(test)]
use crate::tensor::TensorMeta;
use crate::tensor::{Dtype, HostMemory, Tensor, TensorView};

static NO_CONFIG: Value = Value::Null;

static NO_CONFIGS: BTreeMap<String, Value> = BTreeMap::new();

/// One checkpoint entry: a header, and the values it describes when the checkpoint holds them.
pub(crate) trait StoredEntry: Send + Sync + 'static {
    fn meta(&self) -> (Dtype, &[usize]);

    /// The entry's values, refused for a header; `name` is what the refusal calls it.
    fn view(&self, name: &str) -> Result<TensorView<'_>, Error>;

    /// Another handle to the same values, for a leaf that reads them after the parse.
    fn share(&self) -> Box<dyn StoredEntry>;
}

impl<M: HostMemory> StoredEntry for Tensor<M> {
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

#[cfg(test)]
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

/// The documents and tensors one load borrows, with the quantization that load applies.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    configs: &'a BTreeMap<String, Value>,
    /// The document the load reads as its config.
    document: &'a str,
    entries: &'a dyn Entries,
    quantization: Option<Quantization>,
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
    pub(crate) fn from_tensors<T: StoredEntry>(tensors: &'a BTreeMap<String, T>) -> Self {
        Self {
            configs: &NO_CONFIGS,
            document: "config.json",
            entries: tensors,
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
}
