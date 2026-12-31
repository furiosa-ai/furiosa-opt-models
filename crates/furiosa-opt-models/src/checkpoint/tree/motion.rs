//! The moves of a tree between its checkpoint, host memory and a device.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::future::IntoFuture;
use std::ops::Range;

use furiosa_opt_kernels::tensor::memory::{Dram, Patch, Transfer, Visit};
use furiosa_opt_std::prelude::{Device, HbmBuffer, HbmTensor, HostBuffer, M, MaterializableScalar};

use super::memory::HostLeaf;
use super::source::Source;
use crate::Error;
use crate::checkpoint::Loader;
use crate::tensor::{block_on, host};

/// Materializes stored leaves into shared host tensors.
pub(crate) fn stage<T: Transfer>(
    source: &T::In<host::Storage>,
) -> Result<T::In<host::Dram>, Error> {
    T::map::<host::Storage, host::Dram, _>(source, &mut TieCache::default())
}

/// Downloads `Dram` leaves to shared host tensors.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Dram>,
    device: &mut Device,
) -> Result<T::In<host::Dram>, Error> {
    T::map::<Dram, host::Dram, _>(source, &mut Moving::new(device))
}

/// Streams stored leaves into `Dram`, holding the host copies of one leaf at a time.
pub(crate) fn load<T: Transfer>(
    source: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<host::Storage, Dram, _>(source, &mut Moving::new(device))
}

/// Uploads already-packed host leaves into `Dram`, repeating a replicated leaf's image
/// for its own upload alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<host::Dram>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<host::Dram, Dram, _>(source, &mut Moving::new(device))
}

/// Borrows every `Dram` leaf in `tree` as `T<&Dram>` with zero device work.
pub(crate) fn borrow<'a, T: Transfer>(tree: &'a T::In<Dram>) -> T::In<&'a Dram> {
    let Ok(tree) = T::map::<Dram, &'a Dram, _>(tree, &mut Alias);
    tree
}

/// Shares every host leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn share_host<T: Transfer>(tree: &T::In<host::Dram>) -> T::In<host::Dram> {
    let Ok(tree) = T::map::<host::Dram, host::Dram, _>(tree, &mut Alias);
    tree
}

/// Builds a new `Dram` tree from `base` and `delta`. It visits every leaf: one `delta`
/// lacks aliases in O(1), another uploads, and a stack with any new layer copies its other layers too.
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Dram>,
    delta: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    let Ok(mut out) = T::map::<Dram, Dram, _>(base, &mut Alias);
    T::patch::<Dram, host::Storage, _>(&mut out, delta, &mut Moving::new(device))?;
    Ok(out)
}

/// Builds a new host tree from `base` and `delta`. It visits every leaf: one `delta` lacks
/// is shared in O(1), another loads.
pub(crate) fn replace_host<T: Transfer>(
    base: &T::In<host::Dram>,
    delta: &T::In<host::Storage>,
) -> Result<T::In<host::Dram>, Error> {
    let mut out = share_host::<T>(base);
    T::patch::<host::Dram, host::Storage, _>(&mut out, delta, &mut TieCache::default())?;
    Ok(out)
}

/// Writes the leaves of `delta` into `target`'s existing `Dram` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Dram>,
    delta: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<(), Error> {
    T::patch::<Dram, host::Storage, _>(target, delta, &mut OverwriteDram::new(device))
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

    /// The host leaf of the layers `source` holds and, for those it lacks, `base`'s, shared.
    fn images<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        source: &Source<D, Chip, Element>,
        base: Option<&HostLeaf<D, Chip, Element>>,
    ) -> Result<HostLeaf<D, Chip, Element>, Error> {
        self.get(source.tie(), Clone::clone, || {
            let layers = source.layers().iter().enumerate();
            let images = layers.map(|(at, read)| match read {
                Some(reader) => reader.read().map(HostLeaf::<D, Chip, Element>::pack_layer),
                None => Ok(base.expect("a full load holds every layer").layers()[at].clone()),
            });
            let images = images.collect::<Result<_, _>>()?;
            Ok(HostLeaf::new(images, source.tie()))
        })
    }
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

impl<'a> Visit<'a, host::Storage, host::Dram> for TieCache {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Error> {
        self.images(from, None)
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

    /// The leaf on the device of the layers `source` holds and, for those it lacks, `base`'s.
    fn fill<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        source: &Source<D, Chip, Element>,
        base: Option<&HbmTensor<D, Chip, Element>>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        let share = |tensor: &HbmTensor<D, Chip, Element>| unsafe {
            tensor.view().alias::<Chip, Element>()
        };
        self.ties.get(source.tie(), share, || {
            let layers = source.layers();
            let mut buffer = HbmTensor::<D, Chip, Element>::alloc(self.device)?.into_buffer();
            let bytes = buffer.size() / layers.len();
            for (at, read) in layers.iter().enumerate() {
                let span = at * bytes..(at + 1) * bytes;
                let moved = match read {
                    Some(reader) => write_span(&reader.read()?, &mut buffer, span, self.device),
                    None => {
                        let base = share(base.expect("a full load holds every layer"));
                        base.into_buffer().slice(.., span.clone()).and_then(|kept| {
                            let target = buffer.slice_mut(.., span)?;
                            let pdma = &mut self.device.pdma;
                            block_on(kept.copy(pdma).output(target).into_future())
                        })
                    }
                };
                moved?;
            }
            HbmTensor::try_from(buffer).map_err(Error::Device)
        })
    }
}

impl<'a> Visit<'a, host::Storage, Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.fill(from, None)
    }
}

impl<'a> Visit<'a, host::Dram, Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HostLeaf<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        let share = |tensor: &HbmTensor<D, Chip, Element>| unsafe {
            tensor.view().alias::<Chip, Element>()
        };
        self.ties.get(from.tie(), share, || {
            let layers = from.layers().len();
            let mut buffer = HbmTensor::<D, Chip, Element>::alloc(self.device)?.into_buffer();
            let bytes = buffer.size() / layers;
            for at in 0..layers {
                let span = at * bytes..(at + 1) * bytes;
                from.with_chips(at, |image| {
                    write_span(image, &mut buffer, span, self.device)
                })?;
            }
            HbmTensor::try_from(buffer).map_err(Error::Device)
        })
    }
}

impl<'a> Visit<'a, Dram, host::Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Error> {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        let buffer = unsafe { from.view().alias::<Chip, Element>() }.into_buffer();
        self.ties.get(Some(buffer.addr() as u64), Clone::clone, || {
            let layers = Source::<D, Chip, Element>::depth().unwrap_or(1);
            let bytes = buffer.size() / layers;
            let images = (0..layers).map(|at| {
                let read = buffer
                    .slice(.., at * bytes..(at + 1) * bytes)
                    .and_then(|slice| {
                        let read = slice.to_host(&mut self.device.pdma).into_future();
                        block_on(read)
                    });
                read.map(HostLeaf::<D, Chip, Element>::pack_layer)
                    .map_err(Error::Device)
            });
            let images = images.collect::<Result<_, _>>()?;
            Ok(HostLeaf::new(images, Some(Loader::next_tie())))
        })
    }
}

/// Makes leaves that borrow or share the memory of those they are made from.
struct Alias;

impl<'a> Visit<'a, Dram, &'a Dram> for Alias {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<&'a HbmTensor<D, Chip, Element>, Infallible> {
        Ok(from)
    }
}

impl<'a> Visit<'a, Dram, Dram> for Alias {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Infallible> {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        Ok(unsafe { from.view().alias::<Chip, Element>() })
    }
}

impl<'a> Visit<'a, host::Dram, host::Dram> for Alias {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HostLeaf<D, Chip, Element>,
    ) -> Result<HostLeaf<D, Chip, Element>, Infallible> {
        Ok(from.clone())
    }
}

impl<'a> Patch<'a, Dram, host::Storage> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        if !update.is_absent() {
            *target = self.fill(update, Some(&*target))?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        Error::InvalidData {
            name: "updates".into(),
            reason: format!("{update} parts, the loaded tree holds {target}"),
        }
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

impl<'a> Patch<'a, Dram, host::Storage> for OverwriteDram<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        let layers = update.layers();
        // SAFETY: the update has the only access to `target`, whose cells the alias names in order.
        let mut buffer = unsafe { target.view().alias::<Chip, Element>() }.into_buffer();
        let bytes = buffer.size() / layers.len();
        for (at, read) in layers.iter().enumerate() {
            let Some(reader) = read else {
                continue;
            };
            let span = at * bytes..(at + 1) * bytes;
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
        Error::InvalidData {
            name: "updates".into(),
            reason: format!("{update} parts, the loaded tree holds {target}"),
        }
    }
}

impl<'a> Patch<'a, host::Dram, host::Storage> for TieCache {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HostLeaf<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        if !update.is_absent() {
            *target = self.images(update, Some(&*target))?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        Error::InvalidData {
            name: "updates".into(),
            reason: format!("{update} parts, the loaded tree holds {target}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{download, load, overwrite, replace, replace_host, stage, upload};
    use crate::Error;
    use crate::checkpoint::tree::{HostLeaf, Source};
    use crate::checkpoint::{Children, Load, Loader, View};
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

    fn address<D: MaterializableScalar, Chip: M, Element: M>(
        tensor: &HbmTensor<D, Chip, Element>,
    ) -> usize {
        // SAFETY: the alias gives its address alone.
        unsafe { tensor.view().alias::<Chip, Element>() }
            .into_buffer()
            .addr()
    }

    fn bytes<C: M + 'static, S: M + 'static>(tensor: &HostLeaf<bf16, C, S>) -> Vec<u8> {
        (0..tensor.layers().len())
            .flat_map(|at| tensor.with_chips(at, |image| image.to_vec()))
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
        let sources = Loader::new(View::from_tensors(&stored)).load_at::<Sources>("")?;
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
            replace_host::<Optional>(&None, &Some(Source::new([None]))),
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
        let sources = Loader::new(View::from_tensors(&stored)).load_at::<Sources>("")?;
        let mut base = load::<Resident>(&sources, &mut device)?;

        let changed = BTreeMap::from([("layers.1.weight".to_owned(), values(100))]);
        let update = Loader::delta(View::from_tensors(&changed)).load_at::<Sources>("")?;
        assert!(update.table.is_absent() && update.head.is_absent());
        assert!(matches!(update.layers.layers(), [None, Some(_)]));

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
            Loader::new(View::from_tensors(&missing)).load_at::<Sources>(""),
            Err(Error::Missing(names)) if names == ["layers.0.weight", "layers.1.weight"]
        ));

        let mut copied = stored();
        copied.insert("head".into(), values(0));
        assert!(
            Loader::new(View::from_tensors(&copied))
                .load_at::<Sources>("")
                .is_ok()
        );
        copied.insert("head".into(), values(1));
        assert!(matches!(
            Loader::new(View::from_tensors(&copied)).load_at::<Sources>(""),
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
                [(image, true)] if ***image == *expected
            ));
            assert_eq!(bytes(&replicated), expected.repeat(4));
        }
        for sharded in moved::<m![Out / 2], m![Out % 2, In]>(&stored, &mut device)? {
            assert!(matches!(sharded.layers(), [(_, false)]));
            assert_eq!(bytes(&sharded), expected);
        }
        Ok(())
    }
}
