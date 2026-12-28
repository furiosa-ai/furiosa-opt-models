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
//! - Stage 2 (`Transfer` via `LeafOp`, `PatchOp`) streams leaves between `Lazy`, `Staged`, `Hbm`,
//!   and `&Hbm`. It converts, quantizes, splits and packs a leaf when it moves it, so `Lazy -> Hbm`
//!   holds the host copies of one leaf at a time.

pub use store::{Checkpoint, configs, tensors};

use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::{Device, M, MaterializableScalar};

pub(crate) use leaf::{
    TieCache, alias_hbm, hbm_to_host, host_to_hbm, lay_out, map_source, map_stacked_sources,
    write_hbm,
};
pub(crate) use loader::{Loader, Reader};
pub(crate) use quantization::{Quantization, precision, read_quantized};
pub(crate) use view::View;

use crate::Error;
use crate::tensor::{Delta, Lazy, Staged};

#[macro_use]
mod macros;

pub(crate) mod config;
pub(crate) mod decode;
mod impls;
mod leaf;
mod loader;
pub(crate) mod quantization;
mod store;
mod tuple;
mod view;

/// Stage-1 single-direction, device-free parser from a checkpoint via [`Loader`].
pub(crate) trait Load: Sized {
    /// True for scalar leaves (`Source`, `Option<Source>`) so `[T; N]` inside a rolled layer stack
    /// inserts its layer index at the stack's segment rather than appending it at the tail.
    const IS_LEAF: bool = false;

    fn load(loader: &mut Loader<'_>) -> Result<Self, Error>;
}

/// The reads of one node's children, in visit order. A non-`Missing` error ends traversal;
/// otherwise every missing checkpoint name across all children is reported together.
#[derive(Default)]
pub(crate) struct Children {
    missing: Vec<String>,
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
        node.ok_or_else(|| Error::missing(self.missing))
    }
}

/// Dotted tree path tracked during Stage-2 transfers for device error diagnostics.
#[derive(Default)]
pub(crate) struct Path {
    segments: Vec<String>,
}

impl Path {
    pub(crate) fn push<R>(&mut self, segment: &str, visit: impl FnOnce(&mut Self) -> R) -> R {
        self.segments.push(segment.into());
        let result = visit(self);
        self.segments.pop();
        result
    }

    pub(crate) fn join(&self) -> String {
        self.segments
            .iter()
            .filter(|segment| !segment.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(".")
    }

    pub(crate) fn layer(&self, index: usize) -> String {
        let base = self.join();
        match base.is_empty() {
            true => index.to_string(),
            false => format!("{base}.{index}"),
        }
    }
}

/// Visitor mapping single and stacked leaves from memory `From` to memory `To`.
pub(crate) trait LeafOp<'a, From: Memory, To: Memory> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a From::Tensor<D, C, S>,
        path: &Path,
    ) -> Result<To::Tensor<D, C, S>, Error>;

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a From::Layered<N, D, C, S>,
        path: &Path,
    ) -> Result<To::Layered<N, D, C, S>, Error>;
}

/// Visitor patching single and stacked leaves from `Patch` into `Target` in place.
pub(crate) trait PatchOp<'a, Target: Memory, Patch: Memory> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut Target::Tensor<D, C, S>,
        patch: &'a Patch::Tensor<D, C, S>,
        path: &Path,
    ) -> Result<(), Error>;

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut Target::Layered<N, D, C, S>,
        patch: &'a Patch::Layered<N, D, C, S>,
        path: &Path,
    ) -> Result<(), Error>;
}

/// Stage-2 structural leaf traversal on a canonical HBM weight tree type.
pub(crate) trait Transfer {
    type In<X: Memory>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, Error>;

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), Error>;
}

/// Stage 1: parses `source` strictly into `T`, copying no weight bytes and using no device.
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

/// Stage 2: materializes `Lazy` leaves into shared `Staged` tensors.
pub(crate) fn to_host<T: Transfer>(source: &T::In<Lazy>) -> Result<T::In<Staged>, Error> {
    T::map::<Lazy, Staged, _>(
        source,
        &mut leaf::StorageToHost::default(),
        &mut Path::default(),
    )
}

/// Stage 2: downloads `Hbm` leaves to shared `Staged` tensors via PDMA.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Hbm>,
    device: &mut Device,
) -> Result<T::In<Staged>, Error> {
    T::map::<Hbm, Staged, _>(
        source,
        &mut leaf::HbmToHost::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: streams `Lazy` leaves into `Hbm`, holding the host copies of one leaf at a time.
pub(crate) fn to_hbm<T: Transfer>(
    source: &T::In<Lazy>,
    device: &mut Device,
) -> Result<T::In<Hbm>, Error> {
    T::map::<Lazy, Hbm, _>(
        source,
        &mut leaf::StorageToHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: uploads already-packed `Staged` leaves into `Hbm`, repeating a replicated leaf's image
/// for its own upload alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<Staged>,
    device: &mut Device,
) -> Result<T::In<Hbm>, Error> {
    T::map::<Staged, Hbm, _>(
        source,
        &mut leaf::HostToHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: borrows every `Hbm` leaf in `tree` as `T<&Hbm>` with zero device work.
pub(crate) fn borrow<'a, T: Transfer>(tree: &'a T::In<Hbm>) -> T::In<&'a Hbm> {
    T::map::<Hbm, &'a Hbm, _>(tree, &mut leaf::BorrowOp, &mut Path::default())
        .expect("borrowing leaves is infallible")
}

/// Stage 2: borrows every `Staged` leaf in `tree` as `T<&Staged>`.
pub(crate) fn borrow_host<'a, T: Transfer>(tree: &'a T::In<Staged>) -> T::In<&'a Staged> {
    T::map::<Staged, &'a Staged, _>(tree, &mut leaf::BorrowHostOp, &mut Path::default())
        .expect("borrowing host leaves is infallible")
}

/// Stage 2: aliases every `Hbm` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn clone_hbm<T: Transfer>(tree: &T::In<Hbm>) -> T::In<Hbm> {
    T::map::<Hbm, Hbm, _>(tree, &mut leaf::CloneHbmOp, &mut Path::default())
        .expect("aliasing HBM leaves is infallible")
}

/// Stage 2: shares every `Staged` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn clone_host<T: Transfer>(tree: &T::In<Staged>) -> T::In<Staged> {
    T::map::<Staged, Staged, _>(tree, &mut leaf::CloneHostOp, &mut Path::default())
        .expect("cloning host leaves is infallible")
}

/// Stage 2: builds a new `Hbm` tree from `base` and `delta`. It visits every leaf: `None` aliases
/// in O(1), `Some` uploads, and a stack with any `Some` layer copies its other layers too.
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Hbm>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<T::In<Hbm>, Error> {
    let mut out = clone_hbm::<T>(base);
    T::patch::<Hbm, Delta, _>(
        &mut out,
        delta,
        &mut leaf::ReplaceHbm::new(device),
        &mut Path::default(),
    )?;
    Ok(out)
}

/// Stage 2: builds a new `Staged` tree from `base` and `delta`. It visits every leaf: `None` shares
/// in O(1), `Some` loads.
pub(crate) fn replace_host<T: Transfer>(
    base: &T::In<Staged>,
    delta: &T::In<Delta>,
) -> Result<T::In<Staged>, Error> {
    let mut out = clone_host::<T>(base);
    overwrite_host::<T>(&mut out, delta)?;
    Ok(out)
}

/// Stage 2: writes `Some` leaves from `delta` into `target`'s existing `Hbm` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Hbm>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<(), Error> {
    T::patch::<Hbm, Delta, _>(
        target,
        delta,
        &mut leaf::OverwriteHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: replaces `Some` leaves from `delta` in `target`'s `Staged` tree in place.
pub(crate) fn overwrite_host<T: Transfer>(
    target: &mut T::In<Staged>,
    delta: &T::In<Delta>,
) -> Result<(), Error> {
    T::patch::<Staged, Delta, _>(
        target,
        delta,
        &mut leaf::OverwriteHost::default(),
        &mut Path::default(),
    )
}
