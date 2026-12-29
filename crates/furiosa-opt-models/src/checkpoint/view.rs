//! What a load reads: documents and tensors by name, and the quantization the load applies to them.
//!
//! - A [`View`] hides which memory a tensor lies in, so one parser checks all.
//! - A view reads one document as its config: `config.json` unless [`View::configured`] names
//!   another. A view of tensors alone, which update a loaded model, reads a null config.
//! - Neither knows a quantization: [`View::quantized`] adds the one a load asks for.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Checkpoint, Quantization};
use crate::Error;
use crate::tensor::{Dtype, HostMemory, Tensor, TensorView, host};

static NO_CONFIG: Value = Value::Null;

static NO_CONFIGS: BTreeMap<String, Value> = BTreeMap::new();

/// Another handle to a stored tensor's values, for a leaf that reads them after the parse.
pub(crate) enum Stored {
    Storage(Tensor<host::Storage>),
    Dram(Tensor<host::Dram>),
}

impl Stored {
    pub(crate) fn view(&self) -> TensorView<'_> {
        match self {
            Self::Storage(tensor) => tensor.view(),
            Self::Dram(tensor) => tensor.view(),
        }
    }
}

/// Tensors by name, all in one memory the host reads.
#[derive(Clone, Copy)]
pub enum Entries<'a> {
    Storage(&'a BTreeMap<String, Tensor<host::Storage>>),
    Dram(&'a BTreeMap<String, Tensor<host::Dram>>),
}

impl<'a> Entries<'a> {
    fn stored(self, name: &str) -> Option<Stored> {
        match self {
            Self::Storage(tensors) => tensors.get(name).cloned().map(Stored::Storage),
            Self::Dram(tensors) => tensors.get(name).cloned().map(Stored::Dram),
        }
    }

    fn tensor(self, name: &str) -> Option<TensorView<'a>> {
        match self {
            Self::Storage(tensors) => tensors.get(name).map(Tensor::view),
            Self::Dram(tensors) => tensors.get(name).map(Tensor::view),
        }
    }

    fn header(self, name: &str) -> Option<(Dtype, &'a [usize])> {
        match self {
            Self::Storage(tensors) => tensors.get(name).map(|t| (t.dtype(), t.shape())),
            Self::Dram(tensors) => tensors.get(name).map(|t| (t.dtype(), t.shape())),
        }
    }

    fn names(self) -> impl Iterator<Item = &'a str> {
        let (storage, dram) = match self {
            Self::Storage(tensors) => (Some(tensors.keys()), None),
            Self::Dram(tensors) => (None, Some(tensors.keys())),
        };
        let storage = storage.into_iter().flatten();
        storage
            .chain(dram.into_iter().flatten())
            .map(String::as_str)
    }
}

/// The documents and tensors one load borrows, with the quantization that load applies.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    configs: &'a BTreeMap<String, Value>,
    /// The document the load reads as its config.
    document: &'a str,
    entries: Entries<'a>,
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
    pub(crate) fn from_tensors<X: HostMemory>(tensors: &'a BTreeMap<String, Tensor<X>>) -> Self {
        Self {
            configs: &NO_CONFIGS,
            document: "config.json",
            entries: X::entries(tensors),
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
        self.header(name).is_some()
    }

    /// Another handle to tensor `name`.
    pub(crate) fn stored(self, name: &str) -> Option<Stored> {
        self.entries.stored(name)
    }

    /// Tensor `name`'s values, borrowed with their dtype and shape.
    pub(crate) fn tensor(self, name: &str) -> Option<TensorView<'a>> {
        self.entries.tensor(name)
    }

    /// Tensor `name`'s dtype and shape, read without its values.
    pub(crate) fn header(self, name: &str) -> Option<(Dtype, &'a [usize])> {
        self.entries.header(name)
    }
}
