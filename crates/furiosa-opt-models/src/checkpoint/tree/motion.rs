//! The moves of a tree between its checkpoint, host memory and a device.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::future::IntoFuture;
use std::ops::Range;

use furiosa_opt_kernels::tensor::memory::{Dram, Patch, Transfer, Visit};
use furiosa_opt_std::prelude::{
    Device, HbmBuffer, HbmTensor, HostBuffer, HostTensor, M, MaterializableScalar, Pair, m,
};

use super::memory::{Delta, HostLeaf, Image, Staged, Stored};
use super::source::{Source, depth, next_tie};
use crate::Error;
use crate::tensor::block_on;

fn mismatch(target: usize, update: usize) -> Error {
    Error::InvalidData {
        name: "updates".into(),
        reason: format!("{update} parts, the loaded tree holds {target}"),
    }
}

/// Materializes `Stored` leaves into shared `Staged` tensors.
pub(crate) fn stage<T: Transfer>(source: &T::In<Stored>) -> Result<T::In<Staged>, Error> {
    T::map::<Stored, Staged, _>(source, &mut TieCache::default())
}

/// Downloads `Dram` leaves to shared `Staged` tensors.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Dram>,
    device: &mut Device,
) -> Result<T::In<Staged>, Error> {
    T::map::<Dram, Staged, _>(source, &mut Moving::new(device))
}

/// Streams `Stored` leaves into `Dram`, holding the host copies of one leaf at a time.
pub(crate) fn load<T: Transfer>(
    source: &T::In<Stored>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Stored, Dram, _>(source, &mut Moving::new(device))
}

/// Uploads already-packed `Staged` leaves into `Dram`, repeating a replicated leaf's image
/// for its own upload alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<Staged>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Staged, Dram, _>(source, &mut Moving::new(device))
}

/// Borrows every `Dram` leaf in `tree` as `T<&Dram>` with zero device work.
pub(crate) fn borrow<'a, T: Transfer>(tree: &'a T::In<Dram>) -> T::In<&'a Dram> {
    let Ok(tree) = T::map::<Dram, &'a Dram, _>(tree, &mut Borrow);
    tree
}

/// Aliases every `Dram` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
fn share<T: Transfer>(tree: &T::In<Dram>) -> T::In<Dram> {
    let Ok(tree) = T::map::<Dram, Dram, _>(tree, &mut Share);
    tree
}

/// Shares every `Staged` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn share_host<T: Transfer>(tree: &T::In<Staged>) -> T::In<Staged> {
    let Ok(tree) = T::map::<Staged, Staged, _>(tree, &mut Share);
    tree
}

/// Builds a new `Dram` tree from `base` and `delta`. It visits every leaf: `None` aliases
/// in O(1), `Some` uploads, and a stack with any new layer copies its other layers too.
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Dram>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    let mut out = share::<T>(base);
    T::patch::<Dram, Delta, _>(&mut out, delta, &mut Moving::new(device))?;
    Ok(out)
}

/// Builds a new `Staged` tree from `base` and `delta`. It visits every leaf: `None` shares
/// in O(1), `Some` loads.
pub(crate) fn replace_host<T: Transfer>(
    base: &T::In<Staged>,
    delta: &T::In<Delta>,
) -> Result<T::In<Staged>, Error> {
    let mut out = share_host::<T>(base);
    overwrite_host::<T>(&mut out, delta)?;
    Ok(out)
}

/// Writes `Some` leaves from `delta` into `target`'s existing `Dram` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Dram>,
    delta: &T::In<Delta>,
    device: &mut Device,
) -> Result<(), Error> {
    T::patch::<Dram, Delta, _>(target, delta, &mut OverwriteDram::new(device))
}

/// Replaces `Some` leaves from `delta` in `target`'s `Staged` tree in place.
pub(crate) fn overwrite_host<T: Transfer>(
    target: &mut T::In<Staged>,
    delta: &T::In<Delta>,
) -> Result<(), Error> {
    T::patch::<Staged, Delta, _>(target, delta, &mut TieCache::default())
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

/// Uploads `host` into a fresh allocation on `device`.
pub(crate) fn load_device<D: MaterializableScalar, Chip: M, Element: M>(
    host: &HostTensor<D, m![{ Chip }, { Element }]>,
    device: &mut Device,
) -> Result<HbmTensor<D, Chip, Element>, Error> {
    let transfer = host.to_hbm::<Chip, Element>(&mut device.pdma).into_future();
    Ok(block_on(transfer)?)
}

/// Aliases `tensor`'s read-only device memory in O(1).
fn alias<D: MaterializableScalar, Chip: M, Element: M>(
    tensor: &HbmTensor<D, Chip, Element>,
) -> HbmTensor<D, Chip, Element> {
    // SAFETY: parameters are read-only; the alias names the same cells in the same order.
    unsafe { tensor.view().alias::<Chip, Element>() }
}

fn address<D: MaterializableScalar, Chip: M, Element: M>(
    tensor: &HbmTensor<D, Chip, Element>,
) -> usize {
    alias(tensor).into_buffer().addr()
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
    block_on(write)
}

/// The leaf on `device` of the layers `source` holds and, for those it lacks, `base`'s.
fn fill<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
    source: &Source<D, Chip, Element>,
    base: Option<&HbmTensor<D, Chip, Element>>,
    device: &mut Device,
) -> Result<HbmTensor<D, Chip, Element>, Error> {
    let layers = source.layers();
    let mut buffer = HbmTensor::<D, Chip, Element>::alloc(device)?.into_buffer();
    for (at, read) in layers.iter().enumerate() {
        let span = span(&buffer, at, layers.len());
        let moved = match read {
            Some(reader) => write_span(&reader.read()?, &mut buffer, span, device),
            None => {
                let base = alias(base.expect("a full load holds every layer")).into_buffer();
                base.slice(.., span.clone()).and_then(|kept| {
                    let target = buffer.slice_mut(.., span)?;
                    let copy = kept.copy(&mut device.pdma).output(target).into_future();
                    block_on(copy)
                })
            }
        };
        moved?;
    }
    HbmTensor::try_from(buffer).map_err(Error::Device)
}

/// The host leaf of the layers `source` holds and, for those it lacks, `base`'s, shared.
fn images<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
    source: &Source<D, Chip, Element>,
    base: Option<&HostLeaf<D, Chip, Element>>,
) -> Result<HostLeaf<D, Chip, Element>, Error> {
    let layers = source.layers().iter().enumerate();
    let images = layers.map(|(at, read)| match read {
        Some(reader) => reader.read().map(|image| Image::new(image, Chip::SIZE)),
        None => Ok(base.expect("a full load holds every layer").layers()[at].clone()),
    });
    let images = images.collect::<Result<_, _>>()?;
    Ok(HostLeaf::new(images, source.tie()))
}

impl<'a> Visit<'a, Stored, Staged> for TieCache {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Error> {
        self.get(from.tie(), Clone::clone, || images(from, None))
    }
}

/// Moves leaves to or from `device`, tied ones once.
struct Moving<'d> {
    device: &'d mut Device,
    ties: TieCache,
}

impl<'d> Moving<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            ties: TieCache::default(),
        }
    }
}

impl<'a> Visit<'a, Stored, Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.ties
            .get(from.tie(), alias, || fill(from, None, self.device))
    }
}

impl<'a> Visit<'a, Staged, Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HostLeaf<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.ties.get(from.tie(), alias, || {
            let layers = from.layers();
            let mut buffer = HbmTensor::<D, Chip, Element>::alloc(self.device)?.into_buffer();
            for (at, image) in layers.iter().enumerate() {
                let span = span(&buffer, at, layers.len());
                image.with_chips(Chip::SIZE, |image| {
                    write_span(image, &mut buffer, span, self.device)
                })?;
            }
            HbmTensor::try_from(buffer).map_err(Error::Device)
        })
    }
}

impl<'a> Visit<'a, Dram, Staged> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Error> {
        let group = address(from) as u64;
        self.ties.get(Some(group), Clone::clone, || {
            let layers = depth::<Element>().unwrap_or(1);
            let buffer = alias(from).into_buffer();
            let images = (0..layers).map(|at| {
                let read = buffer
                    .slice(.., span(&buffer, at, layers))
                    .and_then(|slice| {
                        let read = slice.to_host(&mut self.device.pdma).into_future();
                        block_on(read)
                    });
                read.map(|image| Image::new(image, Chip::SIZE))
                    .map_err(Error::Device)
            });
            let images = images.collect::<Result<_, _>>()?;
            Ok(HostLeaf::new(images, Some(next_tie())))
        })
    }
}

struct Borrow;

impl<'a> Visit<'a, Dram, &'a Dram> for Borrow {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<&'a HbmTensor<D, Chip, Element>, Infallible> {
        Ok(from)
    }
}

struct Share;

impl<'a> Visit<'a, Dram, Dram> for Share {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Infallible> {
        Ok(alias(from))
    }
}

impl<'a> Visit<'a, Staged, Staged> for Share {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HostLeaf<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Infallible> {
        Ok(from.clone())
    }
}

impl<'a> Patch<'a, Dram, Delta> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
    ) -> Result<(), Error> {
        if let Some(source) = update {
            *target = self.ties.get(source.tie(), alias, || {
                fill(source, Some(&*target), self.device)
            })?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
    }
}

struct OverwriteDram<'d> {
    device: &'d mut Device,
    written: BTreeSet<(usize, TypeId)>,
}

impl<'d> OverwriteDram<'d> {
    fn new(device: &'d mut Device) -> Self {
        Self {
            device,
            written: BTreeSet::new(),
        }
    }
}

impl<'a> Patch<'a, Dram, Delta> for OverwriteDram<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
    ) -> Result<(), Error> {
        let Some(source) = update else {
            return Ok(());
        };
        let layers = source.layers();
        let mut buffer = alias(target).into_buffer();
        for (at, read) in layers.iter().enumerate() {
            let Some(reader) = read else {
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
            write_span(&reader.read()?, &mut buffer, span, self.device)?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
    }
}

impl<'a> Patch<'a, Staged, Delta> for TieCache {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HostLeaf<D, Chip, Element>,
        update: &'a Option<Source<D, Chip, Element>>,
    ) -> Result<(), Error> {
        if let Some(source) = update {
            *target = self.get(source.tie(), Clone::clone, || {
                images(source, Some(&*target))
            })?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
    }
}

#[cfg(test)]
mod tests {
    use super::{address, download, load, overwrite, replace, replace_host, stage, upload};
    use crate::Error;
    use crate::checkpoint::tree::{HostLeaf, Image, Source};
    use crate::checkpoint::{self, Children, Load, Loader, View, load_delta_at};
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::tensor::memory::{Depth, Transfer};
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
    #[derive(Transfer)]
    #[transfer(manual)]
    struct Tree<T, L> {
        table: T,
        layers: L,
        head: T,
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

    fn bytes<C: M, S: M>(tensor: &HostLeaf<bf16, C, S>) -> Vec<u8> {
        let layers = tensor.layers().iter();
        layers
            .flat_map(|image| image.with_chips(C::SIZE, |image| image.to_vec()))
            .collect()
    }

    /// The bytes of each layer of `resident`, one after another in its storage.
    fn layers(resident: &Resident, device: &mut Device) -> Result<[Vec<u8>; 2], Error> {
        let layers = [0, 1].map(|at| Depth::<2>::layer(&resident.layers, at));
        let [first, second] = &layers;
        assert_eq!(address(first), address(&resident.layers));
        let first = bytes(&download::<HbmTensor<bf16, One, Padded>>(first, device)?);
        assert_eq!(address(second), address(&resident.layers) + first.len());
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

    /// Two padded layers and a tied pair keep their bytes from storage through the host to a device and
    /// back; layers lie one after another there, and the pair shares one backing in every memory.
    #[test]
    fn moves_stacked_and_tied_weights_between_memories() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = stored();
        let expected = ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored[name]));
        let sources = checkpoint::load::<Sources>(View::from_tensors(&stored))?;
        let staged = stage::<Resident>(&sources)?;
        let uploaded = upload::<Resident>(&staged, &mut device)?;
        let streamed = load::<Resident>(&sources, &mut device)?;
        for resident in [&uploaded, &streamed] {
            assert_eq!(address(&resident.table), address(&resident.head));
            assert_eq!(layers(resident, &mut device)?, expected);
        }
        for host in [&staged, &download::<Resident>(&uploaded, &mut device)?] {
            assert_eq!(bytes(&host.table), stored["table"].bytes());
            assert!(host.table.tie().is_some());
            assert_eq!(host.table.tie(), host.head.tie());
            assert_eq!(bytes(&host.layers), expected.concat());
        }
        Ok(())
    }

    /// An update of an optional part the loaded tree lacks is refused, not applied.
    #[test]
    fn refuses_an_update_of_an_absent_part() {
        type Optional = Option<HbmTensor<bf16, One, Table>>;
        assert!(matches!(
            replace_host::<Optional>(&None, &Some(None)),
            Err(Error::InvalidData { reason, .. })
                if reason == "1 parts, the loaded tree holds 0"
        ));
    }

    /// An update of one layer of a stack reads that layer alone. A new stack holds the other layer's
    /// bytes too, and the old one its own until the update writes over it.
    #[test]
    fn updates_one_layer_of_a_stack() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = stored();
        let [first, second] =
            ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored[name]));
        let sources = checkpoint::load::<Sources>(View::from_tensors(&stored))?;
        let mut base = load::<Resident>(&sources, &mut device)?;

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
        let staged = replace_host::<Resident>(&stage::<Resident>(&sources)?, &update)?;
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
            checkpoint::load::<Sources>(View::from_tensors(&missing)),
            Err(Error::Missing(names)) if names == ["layers.0.weight", "layers.1.weight"]
        ));

        let mut copied = stored();
        copied.insert("head".into(), values(0));
        assert!(checkpoint::load::<Sources>(View::from_tensors(&copied)).is_ok());
        copied.insert("head".into(), values(1));
        assert!(matches!(
            checkpoint::load::<Sources>(View::from_tensors(&copied)),
            Err(Error::InvalidData { name, .. }) if name == "head"
        ));
    }

    /// The host keeps one image of a weight four chips replicate and each chip's own of a sharded
    /// one, and both return from a device as they were.
    #[test]
    fn keeps_one_host_image_of_a_replicated_weight() -> Result<(), Error> {
        fn moved<C: M + 'static, S: M + 'static>(
            stored: &Stored,
            device: &mut Device,
        ) -> Result<[HostLeaf<bf16, C, S>; 2], Error> {
            type Leaf<C, S> = HbmTensor<bf16, C, S>;
            let source = Loader::new(View::from_tensors(stored))
                .strict(|l| l.field("table", "table", Source::<bf16, C, S>::load))?;
            let staged = stage::<Leaf<C, S>>(&source)?;
            let resident = upload::<Leaf<C, S>>(&staged, device)?;
            let returned = download::<Leaf<C, S>>(&resident, device)?;
            Ok([staged, returned])
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let mut stored = stored();
        stored.retain(|name, _| name == "table");
        let expected = stored["table"].bytes();
        for replicated in moved::<m![4], Table>(&stored, &mut device)? {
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
