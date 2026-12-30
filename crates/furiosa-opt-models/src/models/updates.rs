//! The tensors that update a root's weights.

use crate::Error;
use crate::checkpoint::View;
use crate::tensor::{Tensor, host};
use std::collections::BTreeMap;

/// The tensors of a `replace` or an `overwrite` by their checkpoint names, in either host memory.
#[derive(Clone, Copy, Debug)]
pub enum HostTensors<'a> {
    Storage(&'a BTreeMap<String, Tensor<host::Storage>>),
    Dram(&'a BTreeMap<String, Tensor<host::Dram>>),
}

impl HostTensors<'_> {
    /// Reads the tensors as a checkpoint's, sharing their memory.
    pub(crate) fn read<T>(
        self,
        read: impl FnOnce(View<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        match self {
            Self::Storage(tensors) => read(View::from_tensors(tensors)),
            Self::Dram(tensors) => {
                let stored = (tensors.iter())
                    .map(|(name, tensor)| Ok((name.clone(), tensor.to_storage()?)))
                    .collect::<Result<BTreeMap<_, _>, Error>>()?;
                read(View::from_tensors(&stored))
            }
        }
    }
}

impl<'a> From<&'a BTreeMap<String, Tensor<host::Storage>>> for HostTensors<'a> {
    fn from(tensors: &'a BTreeMap<String, Tensor<host::Storage>>) -> Self {
        Self::Storage(tensors)
    }
}

impl<'a> From<&'a BTreeMap<String, Tensor<host::Dram>>> for HostTensors<'a> {
    fn from(tensors: &'a BTreeMap<String, Tensor<host::Dram>>) -> Self {
        Self::Dram(tensors)
    }
}
