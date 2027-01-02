//! Where a tree of parameters lies, and its moves between memories.
//!
//! - A leaf off the device is a [`Source`] of layers. In [`host::Storage`] a layer is a read of the
//!   checkpoint, which holds no parameter bytes, and a tree of an update lacks the layers it leaves
//!   out. In [`host::Dram`] it is the bytes a kernel reads, one image where every chip holds the same.
//! - A leaf of a stack is one tensor on a device, whose outermost axis is [`Depth`]. A source holds its
//!   layers apart, so an update reads and shares one alone.
//! - Each move takes a tree through [`Transfer`] with one visitor, a layer of a leaf at a time:
//!   [`Copier`] makes leaves in another memory, [`Writer`] writes into those on a device, and
//!   [`Alias`] shares them.
//! - Tied leaves share one backing in every memory: they name one tie, by which a move finds the first
//!   of them that moved.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::fmt;
use std::future::IntoFuture;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use furiosa_opt_kernels::tensor::memory::{Depth, Dram, Memory, Patch, Transfer, Visit};
use furiosa_opt_std::prelude::{
    AxisName, Device, HbmBuffer, HbmTensor, HostBuffer, M, Mapping, MaterializableScalar,
};

use super::Reader;
use crate::Error;
use crate::tensor::{block_on, host};

/// Streams stored leaves into `Dram`, holding the host copies of one layer at a time.
pub(crate) fn load<T: Transfer>(
    source: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<host::Storage, Dram, _>(source, &mut Copier::new(device))
}

/// Reads stored leaves into host memory.
pub(crate) fn stage<T: Transfer>(
    source: &T::In<host::Storage>,
) -> Result<T::In<host::Dram>, Error> {
    T::map::<host::Storage, host::Dram, _>(source, &mut Copier::new(()))
}

/// Uploads host leaves into `Dram`, repeating the one image of a replicated layer for its own upload
/// alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<host::Dram>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<host::Dram, Dram, _>(source, &mut Copier::new(device))
}

/// Downloads `Dram` leaves into host memory.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Dram>,
    device: &mut Device,
) -> Result<T::In<host::Dram>, Error> {
    T::map::<Dram, host::Dram, _>(source, &mut Copier::new(device))
}

/// Builds a new `Dram` tree from `base` and `delta`. It visits every leaf: one `delta` lacks aliases
/// in O(1), another uploads, and a stack with any new layer copies its other layers too.
pub(crate) fn replace<T: Transfer>(
    base: &T::In<Dram>,
    delta: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    let Ok(mut out) = T::map::<Dram, Dram, _>(base, &mut Alias);
    T::patch::<Dram, host::Storage, _>(&mut out, delta, &mut Copier::new(device))?;
    Ok(out)
}

/// [`replace`] of a tree in host memory, which shares what `delta` lacks, a layer of a stack too.
pub(crate) fn restage<T: Transfer>(
    base: &T::In<host::Dram>,
    delta: &T::In<host::Storage>,
) -> Result<T::In<host::Dram>, Error> {
    let mut out = share::<T>(base);
    T::patch::<host::Dram, host::Storage, _>(&mut out, delta, &mut Copier::new(()))?;
    Ok(out)
}

/// Writes the leaves of `delta` into `target`'s existing `Dram` storage in place.
pub(crate) fn overwrite<T: Transfer>(
    target: &mut T::In<Dram>,
    delta: &T::In<host::Storage>,
    device: &mut Device,
) -> Result<(), Error> {
    let written = BTreeSet::new();
    T::patch::<Dram, host::Storage, _>(target, delta, &mut Writer { device, written })
}

/// Borrows every `Dram` leaf in `tree` as `T<&Dram>` with zero device work.
pub(crate) fn borrow<'a, T: Transfer>(tree: &'a T::In<Dram>) -> T::In<&'a Dram> {
    let Ok(tree) = T::map::<Dram, &'a Dram, _>(tree, &mut Alias);
    tree
}

/// Shares every host leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn share<T: Transfer>(tree: &T::In<host::Dram>) -> T::In<host::Dram> {
    let Ok(tree) = T::map::<host::Dram, host::Dram, _>(tree, &mut Alias);
    tree
}

/// A tie no other leaf has, for the leaves that share one parameter.
pub(super) fn next_tie() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A tree of a checkpoint: each layer of a leaf is a read, or absent from an update.
impl Memory for host::Storage {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// A tree in host memory: each layer of a leaf is its bytes, which every clone shares.
impl Memory for host::Dram {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// A leaf off the device, for the chips `Chip`.
pub struct Source<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> {
    /// Outermost first; one for a leaf that is no stack's.
    layers: Vec<Layer>,
    tie: Option<u64>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

/// The bytes of one layer of a leaf on every chip, or what gives them.
#[derive(Clone)]
pub(crate) enum Layer {
    /// None: an update leaves the layer out.
    Absent,
    /// A read of the checkpoint makes every chip's in turn.
    Stored(Reader<HostBuffer>),
    /// Every chip's in turn.
    Sharded(Arc<HostBuffer>),
    /// One chip's, which the others hold too.
    Replicated(Arc<HostBuffer>),
}

impl Layer {
    /// The layer whose bytes on every chip of `Chip` are `image`, one chip's kept alone when all are
    /// equal.
    pub(crate) fn hold<Chip: M>(image: HostBuffer) -> Self {
        if Chip::SIZE > 1 {
            let (first, rest) = image.split_at(image.len() / Chip::SIZE);
            if rest.chunks(first.len().max(1)).all(|other| other == first) {
                return Self::Replicated(Arc::new(HostBuffer::from_vec(first.to_vec())));
            }
        }
        Self::Sharded(Arc::new(image))
    }

    /// Runs `copy` on the bytes of every chip of `Chip` in turn, which a stored or a replicated layer
    /// makes for this call alone; `None` for an absent one.
    pub(crate) fn with_chips<Chip: M, R>(
        &self,
        copy: impl FnOnce(&HostBuffer) -> R,
    ) -> Result<Option<R>, Error> {
        Ok(match self {
            Self::Absent => None,
            Self::Stored(read) => Some(copy(&read.read()?)),
            Self::Sharded(image) => Some(copy(image)),
            Self::Replicated(image) => Some(copy(&HostBuffer::from_vec(image.repeat(Chip::SIZE)))),
        })
    }
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Source<D, Chip, Element> {
    /// The leaf of `layers`, outermost first, tied to the others of `tie`.
    pub(crate) fn new(layers: Vec<Layer>, tie: Option<u64>) -> Self {
        assert_eq!(layers.len(), Self::depth().unwrap_or(1));
        Self {
            layers,
            tie,
            leaf: PhantomData,
        }
    }

    /// The layers of the leaf, if it is a stack's.
    pub(crate) fn depth() -> Option<usize> {
        Self::stack(&Element::to_value()).map(|(layers, _)| layers)
    }

    /// The cells one chip holds of one layer: all of `Element` unless it is a stack's.
    pub(crate) fn layer() -> Mapping {
        let element = Element::to_value();
        match Self::stack(&element) {
            Some((_, layer)) => layer.clone(),
            None => element,
        }
    }

    pub(crate) fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Whether an update leaves the leaf out.
    pub(crate) fn is_absent(&self) -> bool {
        (self.layers.iter()).all(|layer| matches!(layer, Layer::Absent))
    }

    /// The layers `element` stacks along [`Depth`] and the mapping of one, if it is a stack's.
    fn stack(element: &Mapping) -> Option<(usize, &Mapping)> {
        let Mapping::Pair { left, right } = element else {
            return None;
        };
        match &**left {
            Mapping::Symbol { symbol, size } if *symbol == Depth::<1>::NAME => {
                Some((*size, &**right))
            }
            _ => None,
        }
    }
}

/// Another owner of the same bytes.
impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Clone
    for Source<D, Chip, Element>
{
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            tie: self.tie,
            leaf: PhantomData,
        }
    }
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> fmt::Debug
    for Source<D, Chip, Element>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Source")
            .field("layers", &self.layers.len())
            .field("tie", &self.tie)
            .finish_non_exhaustive()
    }
}

/// Makes leaves in another memory, tied ones once; `D` is the device one of the two lies on.
struct Copier<D> {
    device: D,
    /// The first leaf of each tie, for the others to share.
    made: BTreeMap<(u64, TypeId), Box<dyn Any>>,
}

impl<D> Copier<D> {
    fn new(device: D) -> Self {
        Self {
            device,
            made: BTreeMap::new(),
        }
    }

    /// The leaf of `tie`, which `make` makes for the first that asks and `share` for the others.
    fn once<V: 'static>(
        &mut self,
        tie: Option<u64>,
        share: impl Fn(&V) -> V,
        make: impl FnOnce(&mut D) -> Result<V, Error>,
    ) -> Result<V, Error> {
        let Some(tie) = tie else {
            return make(&mut self.device);
        };
        let key = (tie, TypeId::of::<V>());
        if let Some(made) = self.made.get(&key) {
            return Ok(share(made.downcast_ref().expect("kept under its type")));
        }
        let value = make(&mut self.device)?;
        self.made.insert(key, Box::new(share(&value)));
        Ok(value)
    }

    /// `source` with its stored layers in host memory and, for those it lacks, `base`'s, shared.
    fn hold<T: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        source: &Source<T, Chip, Element>,
        base: Option<&Source<T, Chip, Element>>,
    ) -> Result<Source<T, Chip, Element>, Error> {
        self.once(source.tie, Clone::clone, |_| {
            let layers = source.layers().iter().enumerate();
            let layers = layers.map(|(at, layer)| match layer {
                Layer::Absent => {
                    Ok(base.expect("a full load holds every layer").layers[at].clone())
                }
                Layer::Stored(read) => read.read().map(Layer::hold::<Chip>),
                Layer::Sharded(_) | Layer::Replicated(_) => Ok(layer.clone()),
            });
            Ok(Source::new(layers.collect::<Result<_, _>>()?, source.tie))
        })
    }
}

impl Copier<&mut Device> {
    /// The leaf on the device of the layers `source` holds and, for those it lacks, `base`'s.
    fn place<T: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        source: &Source<T, Chip, Element>,
        base: Option<&HbmTensor<T, Chip, Element>>,
    ) -> Result<HbmTensor<T, Chip, Element>, Error> {
        self.once(source.tie, alias, |device| {
            let mut buffer = HbmTensor::<T, Chip, Element>::alloc(device)?.into_buffer();
            let bytes = buffer.size() / source.layers().len();
            for (at, layer) in source.layers().iter().enumerate() {
                let span = at * bytes..(at + 1) * bytes;
                let written = layer.with_chips::<Chip, _>(|image| {
                    write(image, &mut buffer, span.clone(), device)
                })?;
                match written {
                    Some(written) => written?,
                    None => {
                        let base = alias(base.expect("a full load holds every layer"));
                        let base = base.into_buffer();
                        let kept = base.slice(.., span.clone())?;
                        let target = buffer.slice_mut(.., span)?;
                        block_on(kept.copy(&mut device.pdma).output(target).into_future())?;
                    }
                }
            }
            HbmTensor::try_from(buffer).map_err(Error::Device)
        })
    }
}

impl<'a> Visit<'a, host::Storage, host::Dram> for Copier<()> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<Source<D, Chip, Element>, Error> {
        self.hold(from, None)
    }
}

impl<'a> Visit<'a, host::Storage, Dram> for Copier<&mut Device> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.place(from, None)
    }
}

impl<'a> Visit<'a, host::Dram, Dram> for Copier<&mut Device> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.place(from, None)
    }
}

impl<'a> Visit<'a, Dram, host::Dram> for Copier<&mut Device> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<Source<D, Chip, Element>, Error> {
        let buffer = alias(from).into_buffer();
        // Leaves that alias one buffer are tied.
        self.once(Some(buffer.addr() as u64), Clone::clone, |device| {
            let layers = Source::<D, Chip, Element>::depth().unwrap_or(1);
            let bytes = buffer.size() / layers;
            let layers = (0..layers).map(|at| {
                let span = buffer.slice(.., at * bytes..(at + 1) * bytes)?;
                let image = block_on(span.to_host(&mut device.pdma).into_future())?;
                Ok(Layer::hold::<Chip>(image))
            });
            let layers = layers.collect::<Result<_, Error>>()?;
            Ok(Source::new(layers, Some(next_tie())))
        })
    }
}

impl<'a> Patch<'a, Dram, host::Storage> for Copier<&mut Device> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        if !update.is_absent() {
            *target = self.place(update, Some(&*target))?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
    }
}

impl<'a> Patch<'a, host::Dram, host::Storage> for Copier<()> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut Source<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        if !update.is_absent() {
            *target = self.hold(update, Some(&*target))?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
    }
}

/// Writes layers into leaves on `device`, tied ones once.
struct Writer<'d> {
    device: &'d mut Device,
    /// The address and the type of each layer written.
    written: BTreeSet<(usize, TypeId)>,
}

impl<'a> Patch<'a, Dram, host::Storage> for Writer<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        target: &mut HbmTensor<D, Chip, Element>,
        update: &'a Source<D, Chip, Element>,
    ) -> Result<(), Error> {
        // The update has the only access to `target`.
        let mut buffer = alias(target).into_buffer();
        let bytes = buffer.size() / update.layers().len();
        for (at, layer) in update.layers().iter().enumerate() {
            let span = at * bytes..(at + 1) * bytes;
            let key = (
                buffer.addr() + span.start,
                TypeId::of::<(D, Chip, Element)>(),
            );
            if matches!(layer, Layer::Absent) || !self.written.insert(key) {
                continue;
            }
            layer
                .with_chips::<Chip, _>(|image| write(image, &mut buffer, span, self.device))?
                .transpose()?;
        }
        Ok(())
    }

    fn mismatch(&mut self, target: usize, update: usize) -> Error {
        mismatch(target, update)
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
        Ok(alias(from))
    }
}

impl<'a> Visit<'a, host::Dram, host::Dram> for Alias {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<Source<D, Chip, Element>, Infallible> {
        Ok(from.clone())
    }
}

/// Another owner of `tensor`'s memory.
fn alias<D: MaterializableScalar, Chip: M, Element: M>(
    tensor: &HbmTensor<D, Chip, Element>,
) -> HbmTensor<D, Chip, Element> {
    // SAFETY: the alias names the same cells in the same order, and parameters are read-only but
    // while an overwrite, which has the only access to them, writes them.
    unsafe { tensor.view().alias::<Chip, Element>() }
}

/// Writes `image`, every chip's bytes in turn, over `span` of `buffer` on each chip.
fn write(
    image: &HostBuffer,
    buffer: &mut HbmBuffer,
    span: Range<usize>,
    device: &mut Device,
) -> Result<(), furiosa_opt_std::Error> {
    let target = buffer.slice_mut(.., span)?;
    block_on(image.to_hbm(&mut device.pdma).output(target).into_future())
}

/// The refusal of an update that holds `update` parts where the loaded tree holds `target`.
fn mismatch(target: usize, update: usize) -> Error {
    Error::InvalidData {
        name: "updates".into(),
        reason: format!("{update} parts, the loaded tree holds {target}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{Layer, Source, download, load, overwrite, replace, restage, stage, upload};
    use crate::Error;
    use crate::checkpoint::{Checkpoint, Children, Load, Loader};
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::tensor::memory::{Depth, Transfer};
    use furiosa_opt_std::prelude::*;

    axes![Out = 8, In = 6];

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
                l.share(&["table"], |l| {
                    let mut children = Children::default();
                    let table = children.ask(l.field("table", T::load))?;
                    let layers = children
                        .ask(l.field("layers", |l| l.stacked(|l| l.field("weight", L::load))))?;
                    let head = children.ask(l.tied("head", "table", T::load))?;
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

    fn stored() -> Checkpoint {
        let entries = [
            ("table", 0),
            ("layers.0.weight", 100),
            ("layers.1.weight", 200),
        ];
        let tensors = entries.map(|(name, first)| (name.to_owned(), values(first)));
        Checkpoint::from_tensors(tensors.into())
    }

    fn address<D: MaterializableScalar, Chip: M, Element: M>(
        tensor: &HbmTensor<D, Chip, Element>,
    ) -> usize {
        // SAFETY: the alias gives its address alone.
        unsafe { tensor.view().alias::<Chip, Element>() }
            .into_buffer()
            .addr()
    }

    fn bytes<C: M + 'static, S: M + 'static>(tensor: &Source<bf16, C, S>) -> Vec<u8> {
        (0..tensor.layers().len())
            .flat_map(|at| {
                let image = tensor.layers()[at].with_chips::<C, _>(|image| image.to_vec());
                image.unwrap().expect("host memory holds every layer")
            })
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
    fn moves_stacked_and_tied_parameters_between_memories() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let stored = stored();
        let expected =
            ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored.tensors[name]));
        let sources = Loader::new(&stored).load_at::<Sources>("")?;
        let staged = stage::<Resident>(&sources)?;
        let uploaded = upload::<Resident>(&staged, &mut device)?;
        let streamed = load::<Resident>(&sources, &mut device)?;
        for resident in [&uploaded, &streamed] {
            assert_eq!(address(&resident.table), address(&resident.head));
            assert_eq!(layers(resident, &mut device)?, expected);
        }
        for host in [&staged, &download::<Resident>(&uploaded, &mut device)?] {
            assert_eq!(bytes(&host.table), stored.tensors["table"].bytes());
            assert!(host.table.tie.is_some());
            assert_eq!(host.table.tie, host.head.tie);
            assert_eq!(bytes(&host.layers), expected.concat());
        }
        Ok(())
    }

    /// An update of an optional part the loaded tree lacks is refused, not applied.
    #[test]
    fn refuses_an_update_of_an_absent_part() {
        type Optional = Option<HbmTensor<bf16, One, Table>>;
        assert!(matches!(
            restage::<Optional>(&None, &Some(Source::new(vec![Layer::Absent], None))),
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
            ["layers.0.weight", "layers.1.weight"].map(|name| padded(&stored.tensors[name]));
        let sources = Loader::new(&stored).load_at::<Sources>("")?;
        let mut base = load::<Resident>(&sources, &mut device)?;

        let changed = [("layers.1.weight".to_owned(), values(100))];
        let changed = Checkpoint::from_tensors(changed.into());
        let update = Loader::delta(&changed).load_at::<Sources>("")?;
        assert!(update.table.is_absent() && update.head.is_absent());
        assert!(matches!(
            update.layers.layers(),
            [Layer::Absent, Layer::Stored(_)]
        ));

        let replaced = replace::<Resident>(&base, &update, &mut device)?;
        assert_eq!(layers(&base, &mut device)?, [first.clone(), second]);
        assert_eq!(
            layers(&replaced, &mut device)?,
            [first.clone(), first.clone()]
        );
        let staged = restage::<Resident>(&stage::<Resident>(&sources)?, &update)?;
        assert_eq!(bytes(&staged.layers), first.repeat(2));
        overwrite::<Resident>(&mut base, &update, &mut device)?;
        assert_eq!(layers(&base, &mut device)?, [first.clone(), first]);
        Ok(())
    }

    /// A load of a stack reports every absent layer together, and a stored copy of a tied parameter
    /// loads only when it equals its target.
    #[test]
    fn refuses_missing_layers_and_conflicting_ties() {
        let mut missing = stored();
        missing
            .tensors
            .retain(|name, _| !name.starts_with("layers."));
        assert!(matches!(
            Loader::new(&missing).load_at::<Sources>(""),
            Err(Error::Missing(names)) if names == ["layers.0.weight", "layers.1.weight"]
        ));

        let mut copied = stored();
        copied.tensors.insert("head".into(), values(0));
        assert!(Loader::new(&copied).load_at::<Sources>("").is_ok());
        copied.tensors.insert("head".into(), values(1));
        assert!(matches!(
            Loader::new(&copied).load_at::<Sources>(""),
            Err(Error::InvalidData { name, .. }) if name == "head"
        ));
    }

    /// The host keeps one image of a parameter four chips replicate and each chip's own of a sharded
    /// one, and both return from a device as they were.
    #[test]
    fn keeps_one_host_image_of_a_replicated_parameter() -> Result<(), Error> {
        fn moved<C: M + 'static, S: M + 'static>(
            stored: &Checkpoint,
            device: &mut Device,
        ) -> Result<[Source<bf16, C, S>; 2], Error> {
            type Leaf<C, S> = HbmTensor<bf16, C, S>;
            let source =
                Loader::new(stored).strict(|l| l.field("table", Source::<bf16, C, S>::load))?;
            let staged = stage::<Leaf<C, S>>(&source)?;
            let resident = upload::<Leaf<C, S>>(&staged, device)?;
            let returned = download::<Leaf<C, S>>(&resident, device)?;
            Ok([staged, returned])
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let mut stored = stored();
        stored.tensors.retain(|name, _| name == "table");
        let expected = stored.tensors["table"].bytes();
        for replicated in moved::<m![4], Table>(&stored, &mut device)? {
            assert!(matches!(
                replicated.layers(),
                [Layer::Replicated(image)] if ***image == *expected
            ));
            assert_eq!(bytes(&replicated), expected.repeat(4));
        }
        for sharded in moved::<m![Out / 2], m![Out % 2, In]>(&stored, &mut device)? {
            assert!(matches!(sharded.layers(), [Layer::Sharded(_)]));
            assert_eq!(bytes(&sharded), expected);
        }
        Ok(())
    }
}
