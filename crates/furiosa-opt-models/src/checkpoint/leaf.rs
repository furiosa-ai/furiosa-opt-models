//! Stage-1 leaf parsers (`Source`, `Option<Source>`) and Stage-2 leaf & stacked-layer transfers.
//!
//! - Stage 1 validates checkpoint headers without copying bytes and records tie groups.
//! - Stage 2 streams `Storage -> Hbm` one leaf at a time, performs direct PDMA for `Host <-> Hbm`,
//!   deduplicates tied leaves through [`TieCache`], and manages contiguous `StackedTensor`
//!   backings for rolled layer stacks.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::future::IntoFuture;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::{Hbm, StackedTensor};
use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostTensor, M, MaterializableScalar, Pair, Scalar, m, same_layout,
};
use tokio::task;

use super::{Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp};
use crate::tensor::{Delta, Host, Source, Storage};

impl<D: Scalar, C: M, S: M> Footprint for HbmTensor<D, C, S> {
    const SIZE: usize = HbmTensor::<D, C, S>::size();
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Footprint
    for StackedTensor<D, C, S, N>
{
    const SIZE: usize = N * HbmTensor::<D, C, S>::size();
}

/// Stage 1: validates the tensor or config at `loader`'s current name and captures a lazy
/// [`Source`], resolving tied leaves through `loader`'s tie table.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Load for Source<D, C, S> {
    const IS_LEAF: bool = true;

    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.leaf_source(|l| l.source().source::<D, C, S>(l)))
    }
}

/// Stage 1 delta leaf: `Some(Source)` when present in the delta checkpoint, `None` when absent.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Load for Option<Source<D, C, S>> {
    const IS_LEAF: bool = true;

    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.optional(Source::<D, C, S>::load))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Source<D, C, S> {
    /// Materializes this leaf into a shared host tensor laid out as `m![{ C }, { S }]`.
    pub(crate) fn to_host(&self) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        self.read().map(Arc::new)
    }

    /// Streams this leaf (`mmap -> pack -> PDMA`) into a fresh HBM allocation and drops the
    /// temporary host buffer immediately.
    pub(crate) fn to_hbm(
        &self,
        device: &mut Device,
        path: &str,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        let host = self.read()?;
        host_to_hbm::<D, C, S>(&host, device, path)
    }

    /// Streams this leaf directly into `into`'s existing HBM storage and drops the temporary host
    /// buffer immediately.
    pub(crate) fn write_hbm(
        &self,
        into: &mut HbmTensor<D, C, S>,
        device: &mut Device,
        path: &str,
    ) -> Result<(), LoadError> {
        let host = self.read()?;
        write_hbm::<D, C, S>(&host, into, device, path)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Transfer for HbmTensor<D, C, S> {
    type In<X: Memory> = X::Tensor<D, C, S>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        op.leaf::<D, C, S>(from, path)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        op.leaf::<D, C, S>(base, patch, path)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        op.leaf::<D, C, S>(target, patch, path)
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize> Transfer
    for StackedTensor<D, C, S, N>
{
    type In<X: Memory> = X::Layered<N, D, C, S>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        op.stacked::<D, C, S, N>(from, path)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        op.stacked::<D, C, S, N>(base, patch, path)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        op.stacked::<D, C, S, N>(target, patch, path)
    }
}

/// Shared Stage-2 tie cache so tied leaves materialize or upload once and share one backing.
#[derive(Default)]
pub(crate) struct TieCache {
    shared: BTreeMap<(u64, TypeId), Box<dyn Any>>,
}

impl TieCache {
    pub(crate) fn get_or_try_init<V: Clone + 'static>(
        &mut self,
        group: u64,
        build: impl FnOnce() -> Result<V, LoadError>,
    ) -> Result<V, LoadError> {
        let key = (group, TypeId::of::<V>());
        if let Some(cached) = self.shared.get(&key) {
            let value = cached.downcast_ref::<V>().expect("kept under its type");
            return Ok(value.clone());
        }
        let value = build()?;
        self.shared.insert(key, Box::new(value.clone()));
        Ok(value)
    }

    fn get_or_try_hbm<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        group: u64,
        build: impl FnOnce() -> Result<HbmTensor<D, C, S>, LoadError>,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        let key = (group, TypeId::of::<HbmTensor<D, C, S>>());
        if let Some(cached) = self.shared.get(&key) {
            let tensor = cached
                .downcast_ref::<HbmTensor<D, C, S>>()
                .expect("kept under its type");
            return Ok(alias_hbm(tensor));
        }
        let tensor = build()?;
        self.shared.insert(key, Box::new(alias_hbm(&tensor)));
        Ok(tensor)
    }
}

/// Materializes `source` through `build`, deduplicating tied leaves via `ties` (used by `Cells`
/// residency loaders and custom Stage-2 host backends).
pub(crate) fn map_source<D, C, S, V>(
    source: &Source<D, C, S>,
    ties: &mut TieCache,
    build: impl FnOnce(HostTensor<D, m![{ C }, { S }]>) -> Result<V, LoadError>,
) -> Result<V, LoadError>
where
    D: MaterializableScalar,
    C: M + 'static,
    S: M + 'static,
    V: Clone + 'static,
{
    match source.tie_group() {
        Some(group) => ties.get_or_try_init(group, || build(source.read()?)),
        None => build(source.read()?),
    }
}

/// Materializes an `N`-layer stack of [`Source`] leaves one layer at a time through `build`.
pub(crate) fn map_stacked_sources<D, C, S, V, const N: usize>(
    sources: &[Source<D, C, S>; N],
    ties: &mut TieCache,
    mut build: impl FnMut(usize, HostTensor<D, m![{ C }, { S }]>) -> Result<V, LoadError>,
) -> Result<[V; N], LoadError>
where
    D: MaterializableScalar,
    C: M + 'static,
    S: M + 'static,
    V: Clone + 'static,
{
    let built = sources
        .iter()
        .enumerate()
        .map(|(layer, source)| map_source(source, ties, |host| build(layer, host)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(built.try_into().ok().expect("one value per layer"))
}

/// Uploads `host` into a fresh HBM allocation on `device`.
pub(crate) fn host_to_hbm<D: MaterializableScalar, C: M, S: M>(
    host: &HostTensor<D, m![{ C }, { S }]>,
    device: &mut Device,
    path: &str,
) -> Result<HbmTensor<D, C, S>, LoadError> {
    let transfer = host.to_hbm::<C, S>(&mut device.pdma).into_future();
    futures_executor::block_on(task::unconstrained(transfer)).map_err(|source| LoadError::Device {
        path: path.into(),
        source,
    })
}

/// Writes `host` into `into`'s existing HBM allocation via PDMA.
pub(crate) fn write_hbm<D: MaterializableScalar, C: M, S: M>(
    host: &HostTensor<D, m![{ C }, { S }]>,
    into: &mut HbmTensor<D, C, S>,
    device: &mut Device,
    path: &str,
) -> Result<(), LoadError> {
    let write = host
        .to_hbm::<C, S>(&mut device.pdma)
        .output(into)
        .into_future();
    futures_executor::block_on(task::unconstrained(write)).map_err(|source| LoadError::Device {
        path: path.into(),
        source,
    })
}

/// Downloads `hbm` into a shared host tensor laid out as `m![{ C }, { S }]`.
pub(crate) fn hbm_to_host<D: MaterializableScalar, C: M, S: M>(
    hbm: &HbmTensor<D, C, S>,
    device: &mut Device,
    path: &str,
) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
    let read = hbm
        .to_host::<m![{ C }, { S }]>(&mut device.pdma)
        .into_future();
    futures_executor::block_on(task::unconstrained(read))
        .map(Arc::new)
        .map_err(|source| LoadError::Device {
            path: path.into(),
            source,
        })
}

/// Aliases `tensor`'s read-only HBM backing in O(1).
pub(crate) fn alias_hbm<D: MaterializableScalar, C: M, S: M>(
    tensor: &HbmTensor<D, C, S>,
) -> HbmTensor<D, C, S> {
    // SAFETY: parameters are read-only; the alias names the same cells in the same order.
    unsafe { tensor.view().alias::<C, S>() }
}

/// Converts a host tensor in layout `E` into chip-major layout `m![{ C }, { S }]`.
pub(crate) fn lay_out<D: MaterializableScalar, C: M + 'static, S: M + 'static, E: M>(
    host: HostTensor<D, E>,
) -> HostTensor<D, m![{ C }, { S }]> {
    if same_layout::<E, Pair<C, S>>() {
        HostTensor::try_from(host.into_buffer())
            .expect("identical layouts have the same byte length")
    } else {
        host.into_inner().transpose::<m![{ C }, { S }]>(true).into()
    }
}

fn hbm_addr<D: MaterializableScalar, C: M, S: M>(tensor: &HbmTensor<D, C, S>) -> usize {
    alias_hbm(tensor).into_buffer().addr()
}

fn copy_hbm_into<D: MaterializableScalar, C: M, S: M>(
    src: &HbmTensor<D, C, S>,
    dst: &mut HbmTensor<D, C, S>,
    device: &mut Device,
    path: &str,
) -> Result<(), LoadError> {
    let transfer = async {
        let host = src.to_host::<m![{ C }, { S }]>(&mut device.pdma).await?;
        host.to_hbm::<C, S>(&mut device.pdma).output(dst).await
    };
    futures_executor::block_on(task::unconstrained(transfer)).map_err(|source| LoadError::Device {
        path: path.into(),
        source,
    })
}

fn stacked_slice<D: MaterializableScalar, C: M, S: M>(
    backing: &HbmBuffer,
    layer: usize,
    bytes: usize,
    path: &str,
) -> Result<HbmTensor<D, C, S>, LoadError> {
    let at = layer * bytes;
    backing
        .alias(at..at + bytes)
        .and_then(HbmTensor::try_from)
        .map_err(|source| LoadError::Device {
            path: path.into(),
            source,
        })
}

fn alloc_stacked<D: MaterializableScalar, C: M, S: M, const N: usize>(
    device: &Device,
    path: &str,
) -> Result<(HbmBuffer, usize), LoadError> {
    let bytes = HbmTensor::<D, C, S>::size() / C::SIZE;
    let backing = HbmBuffer::alloc(device, bytes * N).map_err(|source| LoadError::Device {
        path: path.into(),
        source,
    })?;
    Ok((backing, bytes))
}

#[derive(Default)]
pub(super) struct StorageToHost {
    ties: TieCache,
}

impl StorageToHost {
    fn materialize<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        source: &Source<D, C, S>,
    ) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        match source.tie_group() {
            Some(group) => self.ties.get_or_try_init(group, || source.to_host()),
            None => source.to_host(),
        }
    }
}

impl<'a> LeafOp<'a, Storage, Host> for StorageToHost {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Source<D, C, S>,
        _: &Path,
    ) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        self.materialize(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Source<D, C, S>; N],
        _: &Path,
    ) -> Result<[Arc<HostTensor<D, m![{ C }, { S }]>>; N], LoadError> {
        let layers = from
            .iter()
            .map(|source| self.materialize(source))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(layers.try_into().ok().expect("one host tensor per layer"))
    }
}

pub(super) struct StorageToHbm<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> StorageToHbm<'d> {
    pub(super) fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }

    fn stream<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        source: &Source<D, C, S>,
        path: &str,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        match source.tie_group() {
            Some(group) => self
                .ties
                .get_or_try_hbm(group, || source.to_hbm(self.device, path)),
            None => source.to_hbm(self.device, path),
        }
    }
}

impl<'a> LeafOp<'a, Storage, Hbm> for StorageToHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Source<D, C, S>,
        path: &Path,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        self.stream(from, &path.join())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Source<D, C, S>; N],
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, LoadError> {
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.device, &path.join())?;
        for (layer, source) in from.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut slice = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            source.write_hbm(&mut slice, self.device, &layer_path)?;
        }
        Ok(StackedTensor::from_backing(backing))
    }
}

pub(super) struct HostToHbm<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> HostToHbm<'d> {
    pub(super) fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> LeafOp<'a, Host, Hbm> for HostToHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
        path: &Path,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        let name = path.join();
        if Arc::strong_count(from) > 1 {
            let group = Arc::as_ptr(from).addr() as u64;
            return self
                .ties
                .get_or_try_hbm(group, || host_to_hbm(from, self.device, &name));
        }
        host_to_hbm(from, self.device, &name)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Arc<HostTensor<D, m![{ C }, { S }]>>; N],
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, LoadError> {
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.device, &path.join())?;
        for (layer, host) in from.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut slice = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            write_hbm(host, &mut slice, self.device, &layer_path)?;
        }
        Ok(StackedTensor::from_backing(backing))
    }
}

pub(super) struct HbmToHost<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> HbmToHost<'d> {
    pub(super) fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> LeafOp<'a, Hbm, Host> for HbmToHost<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, C, S>,
        path: &Path,
    ) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        let group = hbm_addr(from) as u64;
        let name = path.join();
        self.ties
            .get_or_try_init(group, || hbm_to_host(from, self.device, &name))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        path: &Path,
    ) -> Result<[Arc<HostTensor<D, m![{ C }, { S }]>>; N], LoadError> {
        let layers = (0..N)
            .map(|layer| {
                let slice = from.layer(layer);
                hbm_to_host(&slice, self.device, &path.layer(layer))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(layers.try_into().ok().expect("one host tensor per layer"))
    }
}

pub(super) struct BorrowOp;

impl<'a> LeafOp<'a, Hbm, &'a Hbm> for BorrowOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, C, S>,
        _: &Path,
    ) -> Result<&'a HbmTensor<D, C, S>, LoadError> {
        Ok(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        _: &Path,
    ) -> Result<&'a StackedTensor<D, C, S, N>, LoadError> {
        Ok(from)
    }
}

pub(super) struct BorrowHostOp;

impl<'a> LeafOp<'a, Host, &'a Host> for BorrowHostOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
        _: &Path,
    ) -> Result<&'a Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        Ok(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Arc<HostTensor<D, m![{ C }, { S }]>>; N],
        _: &Path,
    ) -> Result<&'a [Arc<HostTensor<D, m![{ C }, { S }]>>; N], LoadError> {
        Ok(from)
    }
}

pub(super) struct CloneHbmOp;

impl<'a> LeafOp<'a, Hbm, Hbm> for CloneHbmOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, C, S>,
        _: &Path,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        Ok(alias_hbm(from))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        _: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, LoadError> {
        Ok(StackedTensor::from_backing(from.backing()))
    }
}

pub(super) struct CloneHostOp;

impl<'a> LeafOp<'a, Host, Host> for CloneHostOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
        _: &Path,
    ) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        Ok(Arc::clone(from))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Arc<HostTensor<D, m![{ C }, { S }]>>; N],
        _: &Path,
    ) -> Result<[Arc<HostTensor<D, m![{ C }, { S }]>>; N], LoadError> {
        Ok(std::array::from_fn(|layer| Arc::clone(&from[layer])))
    }
}

pub(super) struct ReplaceHbm<'d> {
    upload: StorageToHbm<'d>,
}

impl<'d> ReplaceHbm<'d> {
    pub(super) fn new(device: &'d mut Device) -> Self {
        Self {
            upload: StorageToHbm::new(device),
        }
    }
}

impl<'a> ZipOp<'a, Hbm, Delta, Hbm> for ReplaceHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        base: &'a HbmTensor<D, C, S>,
        patch: &'a Option<Source<D, C, S>>,
        path: &Path,
    ) -> Result<HbmTensor<D, C, S>, LoadError> {
        match patch {
            Some(source) => self.upload.stream(source, &path.join()),
            None => Ok(alias_hbm(base)),
        }
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        base: &'a StackedTensor<D, C, S, N>,
        patch: &'a [Option<Source<D, C, S>>; N],
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, LoadError> {
        if patch.iter().all(Option::is_none) {
            return Ok(StackedTensor::from_backing(base.backing()));
        }
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.upload.device, &path.join())?;
        for (layer, delta) in patch.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut dst = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            match delta {
                Some(source) => source.write_hbm(&mut dst, self.upload.device, &layer_path)?,
                None => {
                    let src = base.layer(layer);
                    copy_hbm_into(&src, &mut dst, self.upload.device, &layer_path)?;
                }
            }
        }
        Ok(StackedTensor::from_backing(backing))
    }
}

#[derive(Default)]
pub(super) struct ReplaceHost {
    stage: StorageToHost,
}

impl<'a> ZipOp<'a, Host, Delta, Host> for ReplaceHost {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        base: &'a Arc<HostTensor<D, m![{ C }, { S }]>>,
        patch: &'a Option<Source<D, C, S>>,
        _: &Path,
    ) -> Result<Arc<HostTensor<D, m![{ C }, { S }]>>, LoadError> {
        match patch {
            Some(source) => self.stage.materialize(source),
            None => Ok(Arc::clone(base)),
        }
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        base: &'a [Arc<HostTensor<D, m![{ C }, { S }]>>; N],
        patch: &'a [Option<Source<D, C, S>>; N],
        _: &Path,
    ) -> Result<[Arc<HostTensor<D, m![{ C }, { S }]>>; N], LoadError> {
        let layers = base
            .iter()
            .zip(patch.iter())
            .map(|(old, delta)| match delta {
                Some(source) => self.stage.materialize(source),
                None => Ok(Arc::clone(old)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(layers.try_into().ok().expect("one host tensor per layer"))
    }
}

pub(super) struct OverwriteHbm<'d> {
    device: &'d mut Device,
    written: BTreeSet<(usize, TypeId)>,
}

impl<'d> OverwriteHbm<'d> {
    pub(super) fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            written: BTreeSet::new(),
        }
    }
}

impl<'a> OverwriteOp<'a, Hbm, Delta> for OverwriteHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, C, S>,
        patch: &'a Option<Source<D, C, S>>,
        path: &Path,
    ) -> Result<(), LoadError> {
        let Some(source) = patch else {
            return Ok(());
        };
        let key = (hbm_addr(target), TypeId::of::<(D, C, S)>());
        if !self.written.insert(key) {
            return Ok(());
        }
        source.write_hbm(target, self.device, &path.join())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut StackedTensor<D, C, S, N>,
        patch: &'a [Option<Source<D, C, S>>; N],
        path: &Path,
    ) -> Result<(), LoadError> {
        if patch.iter().all(Option::is_none) {
            return Ok(());
        }
        let backing = target.backing();
        let bytes = HbmTensor::<D, C, S>::size() / C::SIZE;
        let base = backing.addr();
        for (layer, delta) in patch.iter().enumerate() {
            let Some(source) = delta else {
                continue;
            };
            let key = (base + layer * bytes, TypeId::of::<(D, C, S)>());
            if !self.written.insert(key) {
                continue;
            }
            let layer_path = path.layer(layer);
            let mut slice = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            source.write_hbm(&mut slice, self.device, &layer_path)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct OverwriteHost {
    stage: StorageToHost,
}

impl<'a> OverwriteOp<'a, Host, Delta> for OverwriteHost {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut Arc<HostTensor<D, m![{ C }, { S }]>>,
        patch: &'a Option<Source<D, C, S>>,
        _: &Path,
    ) -> Result<(), LoadError> {
        if let Some(source) = patch {
            *target = self.stage.materialize(source)?;
        }
        Ok(())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut [Arc<HostTensor<D, m![{ C }, { S }]>>; N],
        patch: &'a [Option<Source<D, C, S>>; N],
        _: &Path,
    ) -> Result<(), LoadError> {
        for (slot, delta) in target.iter_mut().zip(patch.iter()) {
            if let Some(source) = delta {
                *slot = self.stage.materialize(source)?;
            }
        }
        Ok(())
    }
}
