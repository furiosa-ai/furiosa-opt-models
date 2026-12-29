//! Stage 2 of a load: moves weight trees between the memories they lie in.
//!
//! - [`Transfer`] visits the leaves of a tree with a [`Map`], which makes the tree in another memory,
//!   or a [`Patch`], which updates it in place.
//! - A leaf is its layers one after another, one unless it is a stack's. Each visitor moves the
//!   layers of either kind alike, one at a time, and an update moves only the layers it holds.
//! - `Lazy -> Dram` holds the host copies of one layer at a time, tied leaves share one backing
//!   ([`TieCache`]), and a [`StagedTensor`] every chip replicates is repeated for its own upload.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::future::IntoFuture;
use std::ops::Range;

use furiosa_opt_kernels::tensor::memory::{Dram, Memory};
use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostBuffer, HostTensor, M, MaterializableScalar, Pair, m,
};
use tokio::task;

use crate::Error;
use crate::tensor::{Delta, Image, Lazy, Source, Staged, StagedTensor, depth};
use crate::work::block_on;

/// Visitor mapping leaves from memory `Old` to memory `New`.
pub(crate) trait Map<'a, Old: Memory, New: Memory> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Old::Tensor<D, Chip, Element>,
        path: &Path,
    ) -> Result<New::Tensor<D, Chip, Element>, Error>;
}

/// Visitor patching leaves in memory `Old` with those in memory `New` in place.
pub(crate) trait Patch<'a, Old: Memory, New: Memory> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut Old::Tensor<D, Chip, Element>,
        update: &'a New::Tensor<D, Chip, Element>,
        path: &Path,
    ) -> Result<(), Error>;
}

/// Structural leaf traversal on a canonical [`Dram`] weight tree type.
pub(crate) trait Transfer {
    type In<X: Memory>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
        path: &mut Path,
    ) -> Result<Self::In<New>, Error>;

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
        path: &mut Path,
    ) -> Result<(), Error>;
}

/// A leaf, visited whole.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Transfer
    for HbmTensor<D, Chip, Element>
{
    type In<X: Memory> = X::Tensor<D, Chip, Element>;

    fn map<'a, Old: Memory, New: Memory, V: Map<'a, Old, New>>(
        from: &'a Self::In<Old>,
        visitor: &mut V,
        path: &mut Path,
    ) -> Result<Self::In<New>, Error> {
        visitor.leaf::<D, Chip, Element>(from, path)
    }

    fn patch<'a, Old: Memory, New: Memory, V: Patch<'a, Old, New>>(
        target: &mut Self::In<Old>,
        update: &'a Self::In<New>,
        visitor: &mut V,
        path: &mut Path,
    ) -> Result<(), Error> {
        visitor.leaf::<D, Chip, Element>(target, update, path)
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

/// Stage 2: materializes `Lazy` leaves into shared `Staged` tensors.
pub(crate) fn to_host<T: Transfer>(source: &T::In<Lazy>) -> Result<T::In<Staged>, Error> {
    T::map::<Lazy, Staged, _>(source, &mut StorageToHost::default(), &mut Path::default())
}

/// Stage 2: downloads `Dram` leaves to shared `Staged` tensors via PDMA.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Dram>,
    device: &mut Device,
) -> Result<T::In<Staged>, Error> {
    T::map::<Dram, Staged, _>(source, &mut HbmToHost::new(device), &mut Path::default())
}

/// Stage 2: streams `Lazy` leaves into `Dram`, holding the host copies of one leaf at a time.
pub(crate) fn to_hbm<T: Transfer>(
    source: &T::In<Lazy>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Lazy, Dram, _>(source, &mut StorageToHbm::new(device), &mut Path::default())
}

/// Stage 2: uploads already-packed `Staged` leaves into `Dram`, repeating a replicated leaf's image
/// for its own upload alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<Staged>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Staged, Dram, _>(source, &mut HostToHbm::new(device), &mut Path::default())
}

/// Stage 2: borrows every `Dram` leaf in `tree` as `T<&Dram>` with zero device work.
pub(crate) fn borrow<'a, T: Transfer>(tree: &'a T::In<Dram>) -> T::In<&'a Dram> {
    T::map::<Dram, &'a Dram, _>(tree, &mut Borrow, &mut Path::default())
        .expect("borrowing leaves is infallible")
}

/// Stage 2: aliases every `Dram` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
fn clone_hbm<T: Transfer>(tree: &T::In<Dram>) -> T::In<Dram> {
    T::map::<Dram, Dram, _>(tree, &mut Share, &mut Path::default())
        .expect("aliasing HBM leaves is infallible")
}

/// Stage 2: shares every `Staged` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn clone_host<T: Transfer>(tree: &T::In<Staged>) -> T::In<Staged> {
    T::map::<Staged, Staged, _>(tree, &mut Share, &mut Path::default())
        .expect("cloning host leaves is infallible")
}

/// Stage 2: builds a new `Dram` tree from `base` and `delta`. It visits every leaf: `None` aliases
/// in O(1), `Some` uploads, and a stack with any new layer copies its other layers too.
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Dram>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    let mut out = clone_hbm::<T>(base);
    T::patch::<Dram, Delta, _>(
        &mut out,
        delta,
        &mut ReplaceHbm::new(device),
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

/// Stage 2: writes `Some` leaves from `delta` into `target`'s existing `Dram` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Dram>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<(), Error> {
    T::patch::<Dram, Delta, _>(
        target,
        delta,
        &mut OverwriteHbm::new(device),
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
        &mut OverwriteHost::default(),
        &mut Path::default(),
    )
}

/// The leaf at `path` as an error names it: `layer` of it when it holds several.
fn name(path: &Path, layer: usize, layers: usize) -> String {
    match layers {
        1 => path.join(),
        _ => path.layer(layer),
    }
}

/// Shared tie cache so tied leaves materialize or upload once and share one backing.
#[derive(Default)]
struct TieCache {
    shared: BTreeMap<(u64, TypeId), Box<dyn Any>>,
}

impl TieCache {
    /// The leaf of tie `group`, whose other owner `share` makes, built by the first that asks.
    fn get<V: 'static>(
        &mut self,
        group: Option<u64>,
        share: impl Fn(&V) -> V,
        build: impl FnOnce() -> Result<V, Error>,
    ) -> Result<V, Error> {
        let Some(group) = group else {
            return build();
        };
        let key = (group, TypeId::of::<V>());
        if let Some(cached) = self.shared.get(&key) {
            return Ok(share(cached.downcast_ref().expect("kept under its type")));
        }
        let value = build()?;
        self.shared.insert(key, Box::new(share(&value)));
        Ok(value)
    }
}

/// The failure of the device work on the leaf at `path`.
fn refused(path: String) -> impl FnOnce(furiosa_opt_std::Error) -> Error {
    move |source| Error::Device { path, source }
}

/// Uploads `host` into a fresh HBM allocation on `device`.
pub(crate) fn host_to_hbm<D: MaterializableScalar, Chip: M, Element: M>(
    host: &HostTensor<D, m![{ Chip }, { Element }]>,
    device: &mut Device,
    path: &str,
) -> Result<HbmTensor<D, Chip, Element>, Error> {
    let transfer = host.to_hbm::<Chip, Element>(&mut device.pdma).into_future();
    block_on(task::unconstrained(transfer)).map_err(refused(path.into()))
}

/// Aliases `tensor`'s read-only HBM backing in O(1).
fn alias_hbm<D: MaterializableScalar, Chip: M, Element: M>(
    tensor: &HbmTensor<D, Chip, Element>,
) -> HbmTensor<D, Chip, Element> {
    // SAFETY: parameters are read-only; the alias names the same cells in the same order.
    unsafe { tensor.view().alias::<Chip, Element>() }
}

fn hbm_addr<D: MaterializableScalar, Chip: M, Element: M>(
    tensor: &HbmTensor<D, Chip, Element>,
) -> usize {
    alias_hbm(tensor).into_buffer().addr()
}

/// The bytes of layer `at` of the `layers` a chip's `buffer` holds one after another.
fn span(buffer: &HbmBuffer, at: usize, layers: usize) -> Range<usize> {
    let bytes = buffer.size() / layers;
    at * bytes..(at + 1) * bytes
}

/// Writes `image`, every chip's bytes in turn, over `span` of `buffer` on each chip.
fn write_span(
    image: &HostBuffer,
    buffer: &mut HbmBuffer,
    span: Range<usize>,
    device: &mut Device,
) -> Result<(), furiosa_opt_std::Error> {
    let target = buffer.slice_mut(.., span)?;
    let write = image.to_hbm(&mut device.pdma).output(target).into_future();
    block_on(task::unconstrained(write))
}

/// The leaf on `device` of the layers `source` holds and, for those it lacks, `base`'s.
fn fill<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
    source: &Source<D, Chip, Element>,
    base: Option<&HbmTensor<D, Chip, Element>>,
    device: &mut Device,
    path: &Path,
) -> Result<HbmTensor<D, Chip, Element>, Error> {
    let layers = source.layers();
    let mut buffer = HbmTensor::<D, Chip, Element>::alloc(device)
        .map_err(refused(path.join()))?
        .into_buffer();
    for (at, read) in layers.iter().enumerate() {
        let span = span(&buffer, at, layers.len());
        let moved = match read {
            Some(read) => write_span(&read()?, &mut buffer, span, device),
            None => {
                let base = alias_hbm(base.expect("a full load holds every layer")).into_buffer();
                base.slice(.., span.clone()).and_then(|kept| {
                    let target = buffer.slice_mut(.., span)?;
                    let copy = kept.copy(&mut device.pdma).output(target).into_future();
                    block_on(task::unconstrained(copy))
                })
            }
        };
        moved.map_err(refused(name(path, at, layers.len())))?;
    }
    HbmTensor::try_from(buffer).map_err(refused(path.join()))
}

/// The host leaf of the layers `source` holds and, for those it lacks, `base`'s, shared.
fn stage<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
    source: &Source<D, Chip, Element>,
    base: Option<&StagedTensor<D, Chip, Element>>,
) -> Result<StagedTensor<D, Chip, Element>, Error> {
    let layers = source.layers().iter().enumerate();
    let images = layers.map(|(at, read)| match read {
        Some(read) => read().map(|image| Image::new(image, Chip::SIZE)),
        None => Ok(base.expect("a full load holds every layer").layers()[at].clone()),
    });
    images.collect::<Result<_, _>>().map(StagedTensor::new)
}

#[derive(Default)]
struct StorageToHost {
    ties: TieCache,
}

impl<'a> Map<'a, Lazy, Staged> for StorageToHost {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
        _: &Path,
    ) -> Result<StagedTensor<D, Chip, Element>, Error> {
        self.ties
            .get(from.tie_group(), Clone::clone, || stage(from, None))
    }
}

struct StorageToHbm<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> StorageToHbm<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> Map<'a, Lazy, Dram> for StorageToHbm<'_> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
        path: &Path,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.ties.get(from.tie_group(), alias_hbm, || {
            fill(from, None, self.device, path)
        })
    }
}

struct HostToHbm<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> HostToHbm<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> Map<'a, Staged, Dram> for HostToHbm<'_> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, Chip, Element>,
        path: &Path,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.ties.get(from.shared(), alias_hbm, || {
            let layers = from.layers();
            let mut buffer = HbmTensor::<D, Chip, Element>::alloc(self.device)
                .map_err(refused(path.join()))?
                .into_buffer();
            for (at, image) in layers.iter().enumerate() {
                let span = span(&buffer, at, layers.len());
                image
                    .with_chips(Chip::SIZE, |image| {
                        write_span(image, &mut buffer, span, self.device)
                    })
                    .map_err(refused(name(path, at, layers.len())))?;
            }
            HbmTensor::try_from(buffer).map_err(refused(path.join()))
        })
    }
}

struct HbmToHost<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> HbmToHost<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> Map<'a, Dram, Staged> for HbmToHost<'_> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
        path: &Path,
    ) -> Result<StagedTensor<D, Chip, Element>, Error> {
        let group = hbm_addr(from) as u64;
        self.ties.get(Some(group), Clone::clone, || {
            let layers = depth::<Element>().unwrap_or(1);
            let buffer = alias_hbm(from).into_buffer();
            let images = (0..layers).map(|at| {
                let read = buffer
                    .slice(.., span(&buffer, at, layers))
                    .and_then(|slice| {
                        let read = slice.to_host(&mut self.device.pdma).into_future();
                        block_on(task::unconstrained(read))
                    });
                read.map(|image| Image::new(image, Chip::SIZE))
                    .map_err(refused(name(path, at, layers)))
            });
            images.collect::<Result<_, _>>().map(StagedTensor::new)
        })
    }
}

struct Borrow;

impl<'a> Map<'a, Dram, &'a Dram> for Borrow {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
        _: &Path,
    ) -> Result<&'a HbmTensor<D, Chip, Element>, Error> {
        Ok(from)
    }
}

struct Share;

impl<'a> Map<'a, Dram, Dram> for Share {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
        _: &Path,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        Ok(alias_hbm(from))
    }
}

impl<'a> Map<'a, Staged, Staged> for Share {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a StagedTensor<D, Chip, Element>,
        _: &Path,
    ) -> Result<StagedTensor<D, Chip, Element>, Error> {
        Ok(from.clone())
    }
}

struct ReplaceHbm<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> ReplaceHbm<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> Patch<'a, Dram, Delta> for ReplaceHbm<'_> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
        path: &Path,
    ) -> Result<(), Error> {
        if let Some(source) = update {
            *target = self.ties.get(source.tie_group(), alias_hbm, || {
                fill(source, Some(&*target), self.device, path)
            })?;
        }
        Ok(())
    }
}

struct OverwriteHbm<'d> {
    device: &'d mut Device,
    written: BTreeSet<(usize, TypeId)>,
}

impl<'d> OverwriteHbm<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            written: BTreeSet::new(),
        }
    }
}

impl<'a> Patch<'a, Dram, Delta> for OverwriteHbm<'_> {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
        path: &Path,
    ) -> Result<(), Error> {
        let Some(source) = update else {
            return Ok(());
        };
        let layers = source.layers();
        let mut buffer = alias_hbm(target).into_buffer();
        for (at, read) in layers.iter().enumerate() {
            let Some(read) = read else {
                continue;
            };
            let span = span(&buffer, at, layers.len());
            let key = (
                buffer.addr() + span.start,
                TypeId::of::<(D, Chip, Element)>(),
            );
            if !self.written.insert(key) {
                continue;
            }
            write_span(&read()?, &mut buffer, span, self.device).map_err(refused(name(
                path,
                at,
                layers.len(),
            )))?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct OverwriteHost {
    ties: TieCache,
}

impl<'a> Patch<'a, Staged, Delta> for OverwriteHost {
    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut StagedTensor<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
        _: &Path,
    ) -> Result<(), Error> {
        if let Some(source) = update {
            *target = self.ties.get(source.tie_group(), Clone::clone, || {
                stage(source, Some(&*target))
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{download, hbm_addr, overwrite, replace, replace_host, to_hbm, to_host, upload};
    use crate::Error;
    use crate::checkpoint::{Children, Load, Loader, View, load, load_delta_at};
    use crate::tensor::{Dtype, Image, Source, StagedTensor, Tensor, host};
    use furiosa_opt_kernels::tensor::memory::Depth;
    use furiosa_opt_kernels::tensor::parallel::Shard;
    use furiosa_opt_std::prelude::*;
    use std::collections::BTreeMap;

    axes![Out = 8, In = 6];

    type Stored = BTreeMap<String, Tensor<host::Storage>>;
    type One = m![1];
    type Table = m![Out, In];
    /// Rows padded to whole packets, as a kernel lays them out.
    type Padded = m![Out, In # 8];
    type Rolled = m![{ Symbol<Depth<2>> }, { Padded }];

    /// A table, a stack of two layers, and a head tied to the table.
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

    type Resident = Tree<HbmTensor<bf16, One, Table>, HbmTensor<bf16, One, Rolled>>;
    type Sources = Tree<Source<bf16, One, Table>, Source<bf16, One, Rolled>>;
    type Updates = Tree<Option<Source<bf16, One, Table>>, Option<Source<bf16, One, Rolled>>>;

    /// A BF16 `[Out, In]` tensor whose element at `index` has the bits `first + index`.
    fn values(first: u16) -> Tensor<host::Storage> {
        let bits = first..first + (Out::SIZE * In::SIZE) as u16;
        let bytes = bits.flat_map(u16::to_le_bytes).collect();
        Tensor::<host::Storage>::from_bytes(bytes, vec![Out::SIZE, In::SIZE], Dtype::Bf16).unwrap()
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
        let layers = tensor.layers().iter();
        layers
            .flat_map(|image| image.with_chips(C::SIZE, |image| image.to_vec()))
            .collect()
    }

    /// The bytes of each layer of `resident`, one after another in its storage.
    fn layers(resident: &Resident, device: &mut Device) -> Result<[Vec<u8>; 2], Error> {
        let layers = [0, 1].map(|at| Depth::<2>::layer(&resident.layers, at));
        let [first, second] = &layers;
        assert_eq!(hbm_addr(first), hbm_addr(&resident.layers));
        let first = bytes(&download::<HbmTensor<bf16, One, Padded>>(first, device)?);
        assert_eq!(hbm_addr(second), hbm_addr(&resident.layers) + first.len());
        let second = bytes(&download::<HbmTensor<bf16, One, Padded>>(second, device)?);
        Ok([first, second])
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
            assert_eq!(layers(resident, &mut device)?, expected);
        }
        for host in [&staged, &download::<Resident>(&uploaded, &mut device)?] {
            assert_eq!(bytes(&host.table), stored["table"].bytes());
            assert!(host.table.shared().is_some());
            assert_eq!(host.table.shared(), host.head.shared());
            assert_eq!(bytes(&host.layers), expected.concat());
        }
        Ok(())
    }

    /// An update of one layer of a stack reads that layer alone. A new stack holds the other layer's
    /// bytes too, and the old one its own until the update writes over it.
    #[test]
    fn updates_one_layer_of_a_stack() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = stored();
        let [first, second] =
            ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored[name]));
        let sources = load::<Sources>(View::from_tensors(&stored))?;
        let mut base = to_hbm::<Resident>(&sources, &mut device)?;

        let changed = BTreeMap::from([("layers.1.weight".to_owned(), values(100))]);
        let update = load_delta_at::<Updates>(View::from_tensors(&changed), "")?;
        assert!(update.table.is_none() && update.head.is_none());
        let held = update.layers.as_ref().map(|layers| layers.layers());
        assert!(matches!(held, Some([None, Some(_)])));

        let replaced = replace::<Resident>(&base, &update, &mut device)?;
        assert_eq!(layers(&base, &mut device)?, [first.clone(), second]);
        assert_eq!(
            layers(&replaced, &mut device)?,
            [first.clone(), first.clone()]
        );
        let staged = replace_host::<Resident>(&to_host::<Resident>(&sources)?, &update)?;
        assert_eq!(bytes(&staged.layers), first.repeat(2));
        overwrite::<Resident>(&mut base, &update, &mut device)?;
        assert_eq!(layers(&base, &mut device)?, [first.clone(), first]);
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
                replicated.layers(),
                [Image::Replicated(image)] if ***image == *expected
            ));
            assert_eq!(bytes(&replicated), expected.repeat(4));
        }
        for sharded in moved::<m![Out / 2], m![Out % 2, In]>(&stored, &mut device)? {
            assert!(matches!(sharded.layers(), [Image::Sharded(_)]));
            assert_eq!(bytes(&sharded), expected);
        }
        Ok(())
    }
}
