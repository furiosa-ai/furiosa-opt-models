//! Stage-1 checkpoint parsing and Stage-2 leaf-level tier transfers.
//!
//! - Public surface exports only [`Checkpoint`] and [`LoadError`] (zero public traits).
//! - Stage 1 (`Load::load(&mut Loader<'_>)`) is host-only, 0-byte copy, and device-free, parsing a
//!   [`Checkpoint`] into `Model<Storage>` (strict full load) or `Model<Delta>` (partial update).
//! - Stage 2 (`Transfer` via `LeafOp`, `ZipOp`, `OverwriteOp`) streams leaves between `Storage`,
//!   `Host`, `Hbm`, `&Hbm`, and `Cells`, keeping peak host RAM to a single leaf during
//!   `Storage -> Hbm`.

pub use checkpoint::Checkpoint;
pub use error::LoadError;

use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::{Device, HostTensor, M, MaterializableScalar};

pub(crate) use leaf::{
    TieCache, alias_hbm, hbm_to_host, host_to_hbm, lay_out, map_source, map_stacked_sources,
    write_hbm,
};
pub(crate) use loader::Loader;

use crate::residency::Cells;
use crate::tensor::{Delta, Host, Source, Storage};

mod checkpoint;
mod error;
mod impls;
mod leaf;
mod loader;
pub(crate) mod quantization;
pub(crate) mod tensor;
mod tuple;

/// Stage-1 single-direction, device-free parser from a [`Checkpoint`] via [`Loader`].
pub(crate) trait Load: Sized {
    /// True for scalar leaves (`Source`, `Option<Source>`) so `[T; N]` inside a rolled layer stack
    /// inserts its layer index at the stack's segment rather than appending it at the tail.
    const IS_LEAF: bool = false;

    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError>;
}

/// The reads of one node's children, in visit order. A non-`Missing` error ends traversal;
/// otherwise every missing checkpoint name across all children is reported together.
#[derive(Default)]
pub(crate) struct Children {
    missing: Vec<String>,
}

impl Children {
    /// Records missing names from `read` and returns `Ok(None)`, or propagates any other error.
    pub(crate) fn ask<T>(&mut self, read: Result<T, LoadError>) -> Result<Option<T>, LoadError> {
        match read {
            Ok(value) => Ok(Some(value)),
            Err(LoadError::Missing(names)) => {
                self.missing.extend(names);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the assembled node or `Missing` containing every absent name recorded.
    pub(crate) fn node<T>(self, node: Option<T>) -> Result<T, LoadError> {
        node.ok_or_else(|| LoadError::missing(self.missing))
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

/// Visitor mapping single and stacked leaves from tier `From` to tier `To`.
pub(crate) trait LeafOp<'a, From: Memory, To: Memory> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a From::Tensor<D, C, S>,
        path: &Path,
    ) -> Result<To::Tensor<D, C, S>, LoadError>;

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a From::Layered<N, D, C, S>,
        path: &Path,
    ) -> Result<To::Layered<N, D, C, S>, LoadError>;
}

/// Visitor zipping single and stacked leaves from `Base` and `Patch` into `Out`.
pub(crate) trait ZipOp<'a, Base: Memory, Patch: Memory, Out: Memory> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        base: &'a Base::Tensor<D, C, S>,
        patch: &'a Patch::Tensor<D, C, S>,
        path: &Path,
    ) -> Result<Out::Tensor<D, C, S>, LoadError>;

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        base: &'a Base::Layered<N, D, C, S>,
        patch: &'a Patch::Layered<N, D, C, S>,
        path: &Path,
    ) -> Result<Out::Layered<N, D, C, S>, LoadError>;
}

/// Visitor writing single and stacked leaves from `Patch` into `Target` in place.
pub(crate) trait OverwriteOp<'a, Target: Memory, Patch: Memory> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut Target::Tensor<D, C, S>,
        patch: &'a Patch::Tensor<D, C, S>,
        path: &Path,
    ) -> Result<(), LoadError>;

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut Target::Layered<N, D, C, S>,
        patch: &'a Patch::Layered<N, D, C, S>,
        path: &Path,
    ) -> Result<(), LoadError>;
}

/// Stage-2 structural leaf traversal on a canonical HBM weight tree type.
pub(crate) trait Transfer {
    type In<X: Memory>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError>;

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError>;

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError>;
}

/// The bytes a tree's leaves take in HBM; tied leaves sharing storage are counted per occurrence.
pub(crate) trait Footprint {
    const SIZE: usize;
}

/// Stage 1: parses `checkpoint` strictly into `T` with zero byte copies and no device.
pub(crate) fn load<T: Load>(checkpoint: &Checkpoint) -> Result<T, LoadError> {
    checkpoint.load()
}

/// Stage 1: parses `checkpoint` strictly under prefix `scope` into `T`.
pub(crate) fn load_at<T: Load>(checkpoint: &Checkpoint, scope: &str) -> Result<T, LoadError> {
    Loader::new(checkpoint).field("", scope, |l| l.strict(T::load))
}

/// Stage 1: parses a partial `delta` checkpoint into `T` (e.g. `Model<Delta>`).
pub(crate) fn load_delta<T: Load>(delta: &Checkpoint) -> Result<T, LoadError> {
    delta.load_delta()
}

/// Stage 1: parses a partial `delta` checkpoint under prefix `scope` into `T`.
pub(crate) fn load_delta_at<T: Load>(delta: &Checkpoint, scope: &str) -> Result<T, LoadError> {
    Loader::delta(delta).field("", scope, |l| l.strict(T::load))
}

/// Applies a custom Stage-2 [`LeafOp`] across every leaf of `from`.
pub(crate) fn map_leaves<'a, T: Transfer, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
    from: &'a T::In<From>,
    op: &mut O,
) -> Result<T::In<To>, LoadError> {
    T::map::<From, To, O>(from, op, &mut Path::default())
}

/// Stage 2: materializes `Storage` leaves into shared `Host` tensors (`Arc<HostTensor>`).
pub(crate) fn to_host<T: Transfer>(source: &T::In<Storage>) -> Result<T::In<Host>, LoadError> {
    T::map::<Storage, Host, _>(
        source,
        &mut leaf::StorageToHost::default(),
        &mut Path::default(),
    )
}

/// Stage 2: downloads `Hbm` leaves to shared `Host` tensors via PDMA.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Hbm>,
    device: &mut Device,
) -> Result<T::In<Host>, LoadError> {
    T::map::<Hbm, Host, _>(
        source,
        &mut leaf::HbmToHost::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: streams `Storage` leaves into `Hbm` one leaf at a time (peak host RAM = 1 leaf).
pub(crate) fn to_hbm<T: Transfer>(
    source: &T::In<Storage>,
    device: &mut Device,
) -> Result<T::In<Hbm>, LoadError> {
    T::map::<Storage, Hbm, _>(
        source,
        &mut leaf::StorageToHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: uploads already-packed `Host` leaves into `Hbm` via direct PDMA.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<Host>,
    device: &mut Device,
) -> Result<T::In<Hbm>, LoadError> {
    T::map::<Host, Hbm, _>(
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

/// Stage 2: borrows every `Host` leaf in `tree` as `T<&Host>`.
pub(crate) fn borrow_host<'a, T: Transfer>(tree: &'a T::In<Host>) -> T::In<&'a Host> {
    T::map::<Host, &'a Host, _>(tree, &mut leaf::BorrowHostOp, &mut Path::default())
        .expect("borrowing host leaves is infallible")
}

/// Stage 2: aliases every `Hbm` leaf in `tree` in O(1).
pub(crate) fn clone_hbm<T: Transfer>(tree: &T::In<Hbm>) -> T::In<Hbm> {
    T::map::<Hbm, Hbm, _>(tree, &mut leaf::CloneHbmOp, &mut Path::default())
        .expect("aliasing HBM leaves is infallible")
}

/// Stage 2: clones every `Host` leaf's [`Arc`] in O(1).
pub(crate) fn clone_host<T: Transfer>(tree: &T::In<Host>) -> T::In<Host> {
    T::map::<Host, Host, _>(tree, &mut leaf::CloneHostOp, &mut Path::default())
        .expect("cloning host leaves is infallible")
}

/// Stage 2: zips `Hbm` leaves with a parsed `Delta` (`Some` uploads, `None` aliases O(1)).
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Hbm>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<T::In<Hbm>, LoadError> {
    T::zip::<Hbm, Delta, Hbm, _>(
        base,
        delta,
        &mut leaf::ReplaceHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: zips `Host` leaves with a parsed `Delta` (`Some` materializes, `None` clones `Arc`).
pub(crate) fn replace_host<T: Transfer>(
    base: &T::In<Host>,
    delta: &T::In<Delta>,
) -> Result<T::In<Host>, LoadError> {
    T::zip::<Host, Delta, Host, _>(
        base,
        delta,
        &mut leaf::ReplaceHost::default(),
        &mut Path::default(),
    )
}

/// Stage 2: writes `Some` leaves from `delta` into `target`'s existing `Hbm` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Hbm>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<(), LoadError> {
    T::overwrite::<Hbm, Delta, _>(
        target,
        delta,
        &mut leaf::OverwriteHbm::new(device),
        &mut Path::default(),
    )
}

/// Stage 2: replaces `Some` leaves from `delta` in `target`'s `Host` tree in place.
pub(crate) fn overwrite_host<T: Transfer>(
    target: &mut T::In<Host>,
    delta: &T::In<Delta>,
) -> Result<(), LoadError> {
    T::overwrite::<Host, Delta, _>(
        target,
        delta,
        &mut leaf::OverwriteHost::default(),
        &mut Path::default(),
    )
}
