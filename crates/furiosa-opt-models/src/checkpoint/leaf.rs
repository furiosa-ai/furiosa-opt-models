//! Stage-1 leaf parsers (`Source`, `Option<Source>`) and Stage-2 leaf & stacked-layer transfers.
//!
//! - Stage 1 validates checkpoint headers without copying bytes and records tie groups.
//! - Stage 2 streams `Lazy -> Hbm` one leaf at a time, performs direct PDMA for `Staged <-> Hbm`,
//!   deduplicates tied leaves through [`TieCache`], and manages contiguous `StackedTensor`
//!   backings for rolled layer stacks.
//! - A [`StagedTensor`] every chip replicates is repeated for its own upload and freed after it.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::future::IntoFuture;

use furiosa_opt_kernels::tensor::memory::{Hbm, StackedTensor};
use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostTensor, M, MaterializableScalar, Pair, m, same_layout,
};
use tokio::task;

use super::{LeafOp, Load, Loader, PatchOp, Path, Transfer};
use crate::Error;
use crate::tensor::{Delta, Lazy, Source, Staged, StagedTensor};
use crate::work::block_on;

/// Stage 1: validates the tensor or config at `loader`'s current name and captures a lazy
/// [`Source`], resolving tied leaves through `loader`'s tie table.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Load for Source<D, C, S> {
    const IS_LEAF: bool = true;

    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| l.leaf_source(|l| l.source().source::<D, C, S>(l)))
    }
}

/// Stage 1 delta leaf: `Some(Source)` when present in the delta checkpoint, `None` when absent.
impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Load for Option<Source<D, C, S>> {
    const IS_LEAF: bool = true;

    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| l.optional(Source::<D, C, S>::load))
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Source<D, C, S> {
    /// Materializes this leaf into shared host memory.
    pub(crate) fn to_host(&self) -> Result<StagedTensor<D, C, S>, Error> {
        self.read().map(StagedTensor::new)
    }

    /// Streams this leaf (`mmap -> pack -> PDMA`) into a fresh HBM allocation and drops the
    /// temporary host buffer immediately.
    pub(crate) fn to_hbm(
        &self,
        device: &mut Device,
        path: &str,
    ) -> Result<HbmTensor<D, C, S>, Error> {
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
    ) -> Result<(), Error> {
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
    ) -> Result<Self::In<To>, Error> {
        op.leaf::<D, C, S>(from, path)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), Error> {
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
    ) -> Result<Self::In<To>, Error> {
        op.stacked::<D, C, S, N>(from, path)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), Error> {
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
        build: impl FnOnce() -> Result<V, Error>,
    ) -> Result<V, Error> {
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
        build: impl FnOnce() -> Result<HbmTensor<D, C, S>, Error>,
    ) -> Result<HbmTensor<D, C, S>, Error> {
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

/// Materializes `source` through `build`, deduplicating tied leaves via `ties`.
pub(crate) fn map_source<D, C, S, V>(
    source: &Source<D, C, S>,
    ties: &mut TieCache,
    build: impl FnOnce(HostTensor<D, m![{ C }, { S }]>) -> Result<V, Error>,
) -> Result<V, Error>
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
    mut build: impl FnMut(usize, HostTensor<D, m![{ C }, { S }]>) -> Result<V, Error>,
) -> Result<[V; N], Error>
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
) -> Result<HbmTensor<D, C, S>, Error> {
    let transfer = host.to_hbm::<C, S>(&mut device.pdma).into_future();
    block_on(task::unconstrained(transfer)).map_err(|source| Error::Device {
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
) -> Result<(), Error> {
    let write = host
        .to_hbm::<C, S>(&mut device.pdma)
        .output(into)
        .into_future();
    block_on(task::unconstrained(write)).map_err(|source| Error::Device {
        path: path.into(),
        source,
    })
}

/// Downloads `hbm` into shared host memory.
pub(crate) fn hbm_to_host<D: MaterializableScalar, C: M, S: M>(
    hbm: &HbmTensor<D, C, S>,
    device: &mut Device,
    path: &str,
) -> Result<StagedTensor<D, C, S>, Error> {
    let read = hbm
        .to_host::<m![{ C }, { S }]>(&mut device.pdma)
        .into_future();
    block_on(task::unconstrained(read))
        .map(StagedTensor::new)
        .map_err(|source| Error::Device {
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
) -> Result<(), Error> {
    let transfer = async {
        let host = src.to_host::<m![{ C }, { S }]>(&mut device.pdma).await?;
        host.to_hbm::<C, S>(&mut device.pdma).output(dst).await
    };
    block_on(task::unconstrained(transfer)).map_err(|source| Error::Device {
        path: path.into(),
        source,
    })
}

fn stacked_slice<D: MaterializableScalar, C: M, S: M>(
    backing: &HbmBuffer,
    layer: usize,
    bytes: usize,
    path: &str,
) -> Result<HbmTensor<D, C, S>, Error> {
    let at = layer * bytes;
    backing
        .alias(at..at + bytes)
        .and_then(HbmTensor::try_from)
        .map_err(|source| Error::Device {
            path: path.into(),
            source,
        })
}

fn alloc_stacked<D: MaterializableScalar, C: M, S: M, const N: usize>(
    device: &Device,
    path: &str,
) -> Result<(HbmBuffer, usize), Error> {
    let bytes = HbmTensor::<D, C, S>::size() / C::SIZE;
    let backing = HbmBuffer::alloc(device, bytes * N).map_err(|source| Error::Device {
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
    ) -> Result<StagedTensor<D, C, S>, Error> {
        match source.tie_group() {
            Some(group) => self.ties.get_or_try_init(group, || source.to_host()),
            None => source.to_host(),
        }
    }
}

impl<'a> LeafOp<'a, Lazy, Staged> for StorageToHost {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Source<D, C, S>,
        _: &Path,
    ) -> Result<StagedTensor<D, C, S>, Error> {
        self.materialize(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Source<D, C, S>; N],
        _: &Path,
    ) -> Result<[StagedTensor<D, C, S>; N], Error> {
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
    ) -> Result<HbmTensor<D, C, S>, Error> {
        match source.tie_group() {
            Some(group) => self
                .ties
                .get_or_try_hbm(group, || source.to_hbm(self.device, path)),
            None => source.to_hbm(self.device, path),
        }
    }
}

impl<'a> LeafOp<'a, Lazy, Hbm> for StorageToHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a Source<D, C, S>,
        path: &Path,
    ) -> Result<HbmTensor<D, C, S>, Error> {
        self.stream(from, &path.join())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [Source<D, C, S>; N],
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, Error> {
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.device, &path.join())?;
        for (layer, source) in from.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut slice = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            source.write_hbm(&mut slice, self.device, &layer_path)?;
        }
        StackedTensor::try_from(backing).map_err(|source| Error::Device {
            path: path.join(),
            source,
        })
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

impl<'a> LeafOp<'a, Staged, Hbm> for HostToHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, C, S>,
        path: &Path,
    ) -> Result<HbmTensor<D, C, S>, Error> {
        let name = path.join();
        let device = &mut *self.device;
        let mut upload = || from.with_chips(|host| host_to_hbm(host, device, &name));
        match from.shared() {
            Some(group) => self.ties.get_or_try_hbm(group, upload),
            None => upload(),
        }
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [StagedTensor<D, C, S>; N],
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, Error> {
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.device, &path.join())?;
        for (layer, host) in from.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut slice = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            host.with_chips(|host| write_hbm(host, &mut slice, self.device, &layer_path))?;
        }
        StackedTensor::try_from(backing).map_err(|source| Error::Device {
            path: path.join(),
            source,
        })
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

impl<'a> LeafOp<'a, Hbm, Staged> for HbmToHost<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, C, S>,
        path: &Path,
    ) -> Result<StagedTensor<D, C, S>, Error> {
        let group = hbm_addr(from) as u64;
        let name = path.join();
        self.ties
            .get_or_try_init(group, || hbm_to_host(from, self.device, &name))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        path: &Path,
    ) -> Result<[StagedTensor<D, C, S>; N], Error> {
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
    ) -> Result<&'a HbmTensor<D, C, S>, Error> {
        Ok(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        _: &Path,
    ) -> Result<&'a StackedTensor<D, C, S, N>, Error> {
        Ok(from)
    }
}

pub(super) struct BorrowHostOp;

impl<'a> LeafOp<'a, Staged, &'a Staged> for BorrowHostOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, C, S>,
        _: &Path,
    ) -> Result<&'a StagedTensor<D, C, S>, Error> {
        Ok(from)
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [StagedTensor<D, C, S>; N],
        _: &Path,
    ) -> Result<&'a [StagedTensor<D, C, S>; N], Error> {
        Ok(from)
    }
}

pub(super) struct CloneHbmOp;

impl<'a> LeafOp<'a, Hbm, Hbm> for CloneHbmOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, C, S>,
        _: &Path,
    ) -> Result<HbmTensor<D, C, S>, Error> {
        Ok(alias_hbm(from))
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a StackedTensor<D, C, S, N>,
        path: &Path,
    ) -> Result<StackedTensor<D, C, S, N>, Error> {
        StackedTensor::try_from(from.backing()).map_err(|source| Error::Device {
            path: path.join(),
            source,
        })
    }
}

pub(super) struct CloneHostOp;

impl<'a> LeafOp<'a, Staged, Staged> for CloneHostOp {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, C, S>,
        _: &Path,
    ) -> Result<StagedTensor<D, C, S>, Error> {
        Ok(from.clone())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        from: &'a [StagedTensor<D, C, S>; N],
        _: &Path,
    ) -> Result<[StagedTensor<D, C, S>; N], Error> {
        Ok(from.clone())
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

impl<'a> PatchOp<'a, Hbm, Delta> for ReplaceHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, C, S>,
        patch: &'a Option<Source<D, C, S>>,
        path: &Path,
    ) -> Result<(), Error> {
        if let Some(source) = patch {
            *target = self.upload.stream(source, &path.join())?;
        }
        Ok(())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut StackedTensor<D, C, S, N>,
        patch: &'a [Option<Source<D, C, S>>; N],
        path: &Path,
    ) -> Result<(), Error> {
        if patch.iter().all(Option::is_none) {
            return Ok(());
        }
        let (backing, bytes) = alloc_stacked::<D, C, S, N>(self.upload.device, &path.join())?;
        for (layer, delta) in patch.iter().enumerate() {
            let layer_path = path.layer(layer);
            let mut dst = stacked_slice::<D, C, S>(&backing, layer, bytes, &layer_path)?;
            match delta {
                Some(source) => source.write_hbm(&mut dst, self.upload.device, &layer_path)?,
                None => {
                    let src = target.layer(layer);
                    copy_hbm_into(&src, &mut dst, self.upload.device, &layer_path)?;
                }
            }
        }
        *target = StackedTensor::try_from(backing).map_err(|source| Error::Device {
            path: path.join(),
            source,
        })?;
        Ok(())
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

impl<'a> PatchOp<'a, Hbm, Delta> for OverwriteHbm<'_> {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, C, S>,
        patch: &'a Option<Source<D, C, S>>,
        path: &Path,
    ) -> Result<(), Error> {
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
    ) -> Result<(), Error> {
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

impl<'a> PatchOp<'a, Staged, Delta> for OverwriteHost {
    fn leaf<D: MaterializableScalar, C: M + 'static, S: M + 'static>(
        &mut self,
        target: &mut StagedTensor<D, C, S>,
        patch: &'a Option<Source<D, C, S>>,
        _: &Path,
    ) -> Result<(), Error> {
        if let Some(source) = patch {
            *target = self.stage.materialize(source)?;
        }
        Ok(())
    }

    fn stacked<D: MaterializableScalar, C: M + 'static, S: M + 'static, const N: usize>(
        &mut self,
        target: &mut [StagedTensor<D, C, S>; N],
        patch: &'a [Option<Source<D, C, S>>; N],
        _: &Path,
    ) -> Result<(), Error> {
        for (slot, delta) in target.iter_mut().zip(patch.iter()) {
            if let Some(source) = delta {
                *slot = self.stage.materialize(source)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{hbm_addr, hbm_to_host};
    use crate::Error;
    use crate::checkpoint::{
        Children, Load, Loader, View, download, load, to_hbm, to_host, upload,
    };
    use crate::tensor::{Dtype, Source, StagedTensor, Tensor, host};
    use furiosa_opt_kernels::tensor::memory::StackedTensor;
    use furiosa_opt_kernels::tensor::parallel::Shard;
    use furiosa_opt_std::prelude::*;
    use std::collections::BTreeMap;

    axes![Out = 8, In = 6];

    type Stored = BTreeMap<String, Tensor<host::Storage>>;
    type One = m![1];
    type Table = m![Out, In];
    /// Rows padded to whole packets, as a kernel lays them out.
    type Padded = m![Out, In # 8];

    /// A table, a rolled stack of two layers, and a head tied to the table.
    struct Tree<T, L> {
        table: T,
        layers: L,
        head: T,
    }

    leaves! {
        Tree<T, L> { table: T, layers: L, head: T }
    }

    impl<T: Load, L: Load> Load for Tree<T, L> {
        fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
            loader.strict(|l| {
                l.ties(&["table"], |l| {
                    let mut children = Children::default();
                    let table = children.ask(l.field("table", "table", T::load))?;
                    let layers =
                        children.ask(l.layered("layers", "layers", |l| {
                            l.field("weight", "weight", L::load)
                        }))?;
                    let head = children.ask(l.tied("head", "head", "table", T::load))?;
                    let ((table, layers), head) = children.node(table.zip(layers).zip(head))?;
                    Ok(Self {
                        table,
                        layers,
                        head,
                    })
                })
            })
        }
    }

    type Resident = Tree<HbmTensor<bf16, One, Table>, StackedTensor<bf16, One, Padded, 2>>;
    type Sources = Tree<Source<bf16, One, Table>, [Source<bf16, One, Padded>; 2]>;

    /// A BF16 `[Out, In]` tensor whose element at `index` has the bits `first + index`.
    fn values(first: u16) -> Tensor<host::Storage> {
        let bits = first..first + (Out::SIZE * In::SIZE) as u16;
        let bytes = bits.flat_map(u16::to_le_bytes).collect();
        Tensor::from_bytes(bytes, vec![Out::SIZE, In::SIZE], Dtype::Bf16).unwrap()
    }

    fn stored() -> Stored {
        let entries = [
            ("table", 0),
            ("layers.0.weight", 100),
            ("layers.1.weight", 200),
        ];
        entries
            .map(|(name, first)| (name.to_owned(), values(first)))
            .into()
    }

    fn bytes<C: M, S: M>(tensor: &StagedTensor<bf16, C, S>) -> Vec<u8> {
        tensor.with_chips(|host| host.clone().into_buffer().into())
    }

    /// The bytes of a layer: each stored row, then the zeros that pad it to a packet.
    fn padded(layer: &Tensor<host::Storage>) -> Vec<u8> {
        let row = In::SIZE * size_of::<bf16>();
        let mut bytes = Vec::new();
        for row in layer.bytes().chunks_exact(row) {
            bytes.extend_from_slice(row);
            bytes.resize(bytes.len().next_multiple_of(8 * size_of::<bf16>()), 0);
        }
        bytes
    }

    /// Two padded layers and a tied pair keep their bytes from storage through the host to HBM and
    /// back; layers lie one after another in HBM, and the pair shares one backing in every memory.
    #[test]
    fn moves_stacked_and_tied_weights_between_memories() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = stored();
        let expected = ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored[name]));
        let sources = load::<Sources>(View::from_tensors(&stored))?;
        let staged = to_host::<Resident>(&sources)?;
        let uploaded = upload::<Resident>(&staged, &mut device)?;
        let streamed = to_hbm::<Resident>(&sources, &mut device)?;
        for resident in [&uploaded, &streamed] {
            assert_eq!(hbm_addr(&resident.table), hbm_addr(&resident.head));
            let first = hbm_addr(&resident.layers.layer(0));
            for (at, expected) in expected.iter().enumerate() {
                let layer = resident.layers.layer(at);
                assert_eq!(hbm_addr(&layer), first + at * expected.len());
                assert_eq!(
                    &bytes(&hbm_to_host(&layer, &mut device, "layer")?),
                    expected
                );
            }
        }
        for host in [&staged, &download::<Resident>(&uploaded, &mut device)?] {
            assert_eq!(bytes(&host.table), stored["table"].bytes());
            assert!(host.table.shared().is_some());
            assert_eq!(host.table.shared(), host.head.shared());
            assert_eq!([bytes(&host.layers[0]), bytes(&host.layers[1])], expected);
        }
        Ok(())
    }

    /// A load of a stack reports every absent layer together, and a stored copy of a tied weight
    /// loads only when it equals its target.
    #[test]
    fn refuses_missing_layers_and_conflicting_ties() {
        let mut missing = stored();
        missing.retain(|name, _| !name.starts_with("layers."));
        assert!(matches!(
            load::<Sources>(View::from_tensors(&missing)),
            Err(Error::Missing(names)) if names == ["layers.0.weight", "layers.1.weight"]
        ));

        let mut copied = stored();
        copied.insert("head".into(), values(0));
        assert!(load::<Sources>(View::from_tensors(&copied)).is_ok());
        copied.insert("head".into(), values(1));
        assert!(matches!(
            load::<Sources>(View::from_tensors(&copied)),
            Err(Error::InvalidData { name, .. }) if name == "head"
        ));
    }

    /// The host keeps one image of a weight four chips replicate and each chip's own of a sharded
    /// one, and both return from HBM as they were.
    #[test]
    fn keeps_one_host_image_of_a_replicated_weight() -> Result<(), Error> {
        fn moved<C: M + 'static, S: M + 'static>(
            stored: &Stored,
            device: &mut Device,
        ) -> Result<[StagedTensor<bf16, C, S>; 2], Error> {
            type Leaf<C, S> = HbmTensor<bf16, C, S>;
            let source = Loader::new(View::from_tensors(stored))
                .strict(|l| l.field("table", "table", Source::<bf16, C, S>::load))?;
            let staged = to_host::<Leaf<C, S>>(&source)?;
            let resident = upload::<Leaf<C, S>>(&staged, device)?;
            let returned = download::<Leaf<C, S>>(&resident, device)?;
            Ok([staged, returned])
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let mut stored = stored();
        stored.retain(|name, _| name == "table");
        let expected = stored["table"].bytes();
        for replicated in moved::<m![{ Symbol<Shard<4>> }], Table>(&stored, &mut device)? {
            assert!(matches!(
                &replicated,
                StagedTensor::Replicated(image) if ***image == *expected
            ));
            assert_eq!(bytes(&replicated), expected.repeat(4));
        }
        for sharded in moved::<m![Out / 2], m![Out % 2, In]>(&stored, &mut device)? {
            assert!(matches!(sharded, StagedTensor::Sharded(_)));
            assert_eq!(bytes(&sharded), expected);
        }
        Ok(())
    }
}
