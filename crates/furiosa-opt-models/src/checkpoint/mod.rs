//! Read a model's or a pipeline's checkpoint from its directory: [`Checkpoint::open`] composes its
//! JSON documents, [`configs`], with its mapped tensors, [`tensors`].
//!
//! Inside the crate, this module also loads weight trees from a checkpoint:
//!
//! - Stage 1 (`Load::load(&mut Loader<'_>)`) is host-only and device-free, parsing the `View` of a
//!   checkpoint into `Model<Lazy>` (strict full load) or `Model<Delta>` (partial update). It checks
//!   names, dtypes and shapes and copies no weight bytes: a leaf holds a [`Reader`] of them.
//! - Of the values, Stage 1 reads the scales of one element and compares a stored copy of a tied
//!   weight. Every other refusal of a value, such as a scale that is not finite, is Stage 2's.
//! - Stage 2 ([`transfer`]) moves trees between `Lazy`, `Staged`, `Dram` and `&Dram`. It converts,
//!   quantizes, splits and packs a leaf when it moves it, so `Lazy -> Dram` holds the host copies of
//!   one layer of one leaf at a time.

#[doc(hidden)]
pub use config::accepts;
pub use store::{Checkpoint, configs, tensors};

pub(crate) use loader::{Loader, Reader};
pub(crate) use quantization::{Quantization, precision, read_quantized};
pub(crate) use transfer::{
    borrow, clone_host, download, host_to_hbm, overwrite, overwrite_host, replace, replace_host,
    to_hbm, to_host, upload,
};
pub(crate) use view::{Entries, View};

pub(crate) use furiosa_opt_kernels::tensor::memory::Transfer;

use crate::Error;

pub(crate) mod config;
pub(crate) mod decode;
mod impls;
mod loader;
pub(crate) mod quantization;
mod store;
pub(crate) mod transfer;
mod tuple;
mod view;

/// Stage-1 single-direction, device-free parser from a checkpoint via [`Loader`].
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

/// Stage 1: parses `source` strictly into `T`, copying no weight bytes and using no device.
#[cfg(test)]
pub(crate) fn load<T: Load>(source: View<'_>) -> Result<T, Error> {
    Loader::new(source).strict(T::load)
}

/// Stage 1: parses `source` strictly under prefix `scope` into `T`.
pub(crate) fn load_at<T: Load>(source: View<'_>, scope: &str) -> Result<T, Error> {
    Loader::new(source).field("", scope, |l| l.strict(T::load))
}

/// Stage 1: parses the tensors of `updates`, a part of a checkpoint, under prefix `scope` into `T`.
pub(crate) fn load_delta_at<T: Load>(updates: View<'_>, scope: &str) -> Result<T, Error> {
    Loader::delta(updates).field("", scope, |l| l.strict(T::load))
}
