//! Where a kernel weight tree lies, and its moves between memories.
//!
//! - [`Storage`] trees keep validated [`Source`] recipes, which hold no weight bytes; [`Delta`] ones
//!   keep those of a partial update, `None` for each leaf it lacks.
//! - [`Host`] trees keep shared, kernel-laid-out host bytes, one image of each layer that every chip
//!   replicates ([`HostLeaf`]).
//! - A leaf of a stack is one tensor whose outermost axis is [`Depth`]; a [`Source`] and a
//!   [`HostLeaf`] hold its layers apart, so an update reads and shares one alone.
//! - Each function takes a tree through [`Transfer`] with one visitor, a [`Map`] or a [`Patch`],
//!   which moves the layers of a leaf one at a time.
//! - Tied leaves share one backing in every memory: they name one tie, by which [`TieCache`] finds
//!   the first of them that moved.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::fmt;
use std::future::IntoFuture;
use std::marker::PhantomData;
use std::ops::Range;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use furiosa_opt_kernels::tensor::memory::{Depth, Dram, Map, Memory, Patch, Transfer};
use furiosa_opt_std::prelude::{
    AxisName, Device, HbmBuffer, HbmTensor, HostBuffer, HostTensor, M, Mapping,
    MaterializableScalar, Pair, m,
};

use super::Reader;
use crate::Error;

/// The layers `element` stacks along [`Depth`] and the mapping of one, if it is a stack's.
fn stack(element: &Mapping) -> Option<(usize, &Mapping)> {
    let Mapping::Pair { left, right } = element else {
        return None;
    };
    match &**left {
        Mapping::Symbol { symbol, size } if *symbol == Depth::<1>::NAME => Some((*size, &**right)),
        _ => None,
    }
}

/// The layers of a leaf of `Element` cells a chip, if it is a stack's.
pub(crate) fn depth<Element: M>() -> Option<usize> {
    stack(&Element::to_value()).map(|(layers, _)| layers)
}

/// The cells one chip holds of one layer of a leaf: all of `Element` unless it is a stack's.
pub(crate) fn layer<Element: M>() -> Mapping {
    let element = Element::to_value();
    match stack(&element) {
        Some((_, layer)) => layer.clone(),
        None => element,
    }
}

/// A tie no other leaf has, for the leaves that share one weight.
pub(crate) fn next_tie() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Validated recipe for one leaf tensor, holding no materialized weight bytes.
pub(crate) struct Source<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> {
    /// Reads the image of each layer, every chip's bytes in turn; an update lacks some.
    layers: Vec<Option<Reader<HostBuffer>>>,
    tie: Option<u64>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Source<D, Chip, Element> {
    /// A leaf whose [`layer`]s these readers materialize on demand, outermost first.
    pub(crate) fn new(layers: impl IntoIterator<Item = Option<Reader<HostBuffer>>>) -> Self {
        let layers: Vec<_> = layers.into_iter().collect();
        assert_eq!(layers.len(), depth::<Element>().unwrap_or(1));
        Self {
            layers,
            tie: None,
            leaf: PhantomData,
        }
    }

    /// The reader of each layer's image, outermost first; none for a layer an update lacks.
    pub(crate) fn layers(&self) -> &[Option<Reader<HostBuffer>>] {
        &self.layers
    }

    pub(crate) fn with_tie(mut self, group: u64) -> Self {
        self.tie = Some(group);
        self
    }

    pub(crate) fn tie(&self) -> Option<u64> {
        self.tie
    }
}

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

/// A leaf of a tree a load makes, whole or a partial update, by the tensor it stands for.
pub(crate) trait Leaf {
    type Scalar: MaterializableScalar;
    type Chip: M + 'static;
    type Element: M + 'static;
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> Leaf
    for Source<D, Chip, Element>
{
    type Scalar = D;
    type Chip = Chip;
    type Element = Element;
}

impl<T: Leaf> Leaf for Option<T> {
    type Scalar = T::Scalar;
    type Chip = T::Chip;
    type Element = T::Element;
}

/// Weight tree memory of a checkpoint: each leaf is a validated [`Source`] without bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Storage;

impl Memory for Storage {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// Weight tree memory of host memory: each leaf is a shared, kernel-laid-out [`HostLeaf`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Host;

impl Memory for Host {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        HostLeaf<D, Chip, Element>;
}

/// The host bytes of one layer of a leaf, which every clone shares.
#[derive(Clone)]
pub(crate) enum Image {
    /// The bytes that each of several chips holds, kept once.
    Replicated(Arc<HostBuffer>),
    /// Each chip's own bytes, chip after chip.
    Sharded(Arc<HostBuffer>),
}

impl Image {
    /// Keeps the bytes of one of the `chips` of `image` when all of them hold equal bytes.
    pub(crate) fn new(image: HostBuffer, chips: usize) -> Self {
        if chips > 1 {
            let (first, rest) = image.split_at(image.len() / chips);
            if rest.chunks(first.len().max(1)).all(|other| other == first) {
                return Self::Replicated(Arc::new(HostBuffer::from_vec(first.to_vec())));
            }
        }
        Self::Sharded(Arc::new(image))
    }

    /// Runs `copy` on the bytes of all `chips`; those of a replicated layer exist for this call
    /// alone.
    pub(crate) fn with_chips<R>(&self, chips: usize, copy: impl FnOnce(&HostBuffer) -> R) -> R {
        match self {
            Self::Replicated(image) => copy(&HostBuffer::from_vec(image.repeat(chips))),
            Self::Sharded(image) => copy(image),
        }
    }
}

/// The host bytes of one leaf for the chips `Chip`, which every clone shares.
pub(crate) struct HostLeaf<D: MaterializableScalar, Chip: M, Element: M> {
    layers: Vec<Image>,
    tie: Option<u64>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

impl<D: MaterializableScalar, Chip: M, Element: M> HostLeaf<D, Chip, Element> {
    /// The leaf of these [`layer`]s, outermost first, tied to the others of `tie`.
    pub(crate) fn new(layers: Vec<Image>, tie: Option<u64>) -> Self {
        assert_eq!(layers.len(), depth::<Element>().unwrap_or(1));
        Self {
            layers,
            tie,
            leaf: PhantomData,
        }
    }

    pub(crate) fn layers(&self) -> &[Image] {
        &self.layers
    }

    /// What the leaves tied to this one share with it, if a load or a download tied it.
    pub(crate) fn tie(&self) -> Option<u64> {
        self.tie
    }
}

/// Another owner of the same bytes.
impl<D: MaterializableScalar, Chip: M, Element: M> Clone for HostLeaf<D, Chip, Element> {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            tie: self.tie,
            leaf: PhantomData,
        }
    }
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl Memory for Delta {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Option<Source<D, Chip, Element>>;
}

fn mismatch(target: usize, update: usize) -> Error {
    Error::InvalidData {
        name: "updates".into(),
        reason: format!("{update} parts, the loaded tree holds {target}"),
    }
}

/// Materializes `Storage` leaves into shared `Host` tensors.
pub(crate) fn stage<T: Transfer>(source: &T::In<Storage>) -> Result<T::In<Host>, Error> {
    T::map::<Storage, Host, _>(source, &mut TieCache::default())
}

/// Downloads `Dram` leaves to shared `Host` tensors.
pub(crate) fn download<T: Transfer>(
    source: &T::In<Dram>,
    device: &mut Device,
) -> Result<T::In<Host>, Error> {
    T::map::<Dram, Host, _>(source, &mut Moving::new(device))
}

/// Streams `Storage` leaves into `Dram`, holding the host copies of one leaf at a time.
pub(crate) fn load<T: Transfer>(
    source: &T::In<Storage>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Storage, Dram, _>(source, &mut Moving::new(device))
}

/// Uploads already-packed `Host` leaves into `Dram`, repeating a replicated leaf's image
/// for its own upload alone.
pub(crate) fn upload<T: Transfer>(
    source: &T::In<Host>,
    device: &mut Device,
) -> Result<T::In<Dram>, Error> {
    T::map::<Host, Dram, _>(source, &mut Moving::new(device))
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

/// Shares every `Host` leaf in `tree`: O(1) a leaf whatever its size, O(leaves) a tree.
pub(crate) fn share_host<T: Transfer>(tree: &T::In<Host>) -> T::In<Host> {
    let Ok(tree) = T::map::<Host, Host, _>(tree, &mut Share);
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

/// Builds a new `Host` tree from `base` and `delta`. It visits every leaf: `None` shares
/// in O(1), `Some` loads.
pub(crate) fn replace_host<T: Transfer>(
    base: &T::In<Host>,
    delta: &T::In<Delta>,
) -> Result<T::In<Host>, Error> {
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

/// Replaces `Some` leaves from `delta` in `target`'s `Host` tree in place.
pub(crate) fn overwrite_host<T: Transfer>(
    target: &mut T::In<Host>,
    delta: &T::In<Delta>,
) -> Result<(), Error> {
    T::patch::<Host, Delta, _>(target, delta, &mut TieCache::default())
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

/// Runs `transfer` to its end on this thread, which may be a runtime's worker.
fn block_on<F: Future>(transfer: F) -> F::Output {
    struct Unpark(Thread);

    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }

    // A runtime's budget would leave a transfer this thread blocks on pending for good.
    let mut transfer = pin!(tokio::task::unconstrained(transfer));
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut context = Context::from_waker(&waker);
    loop {
        match transfer.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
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

impl<'a> Map<'a, Storage, Host> for TieCache {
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

impl<'a> Map<'a, Storage, Dram> for Moving<'_> {
    type Error = Error;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a Source<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Error> {
        self.ties
            .get(from.tie(), alias, || fill(from, None, self.device))
    }
}

impl<'a> Map<'a, Host, Dram> for Moving<'_> {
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

impl<'a> Map<'a, Dram, Host> for Moving<'_> {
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

impl<'a> Map<'a, Dram, &'a Dram> for Borrow {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<&'a HbmTensor<D, Chip, Element>, Infallible> {
        Ok(from)
    }
}

struct Share;

impl<'a> Map<'a, Dram, Dram> for Share {
    type Error = Infallible;

    fn leaf<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static>(
        &mut self,
        from: &'a HbmTensor<D, Chip, Element>,
    ) -> Result<HbmTensor<D, Chip, Element>, Infallible> {
        Ok(alias(from))
    }
}

impl<'a> Map<'a, Host, Host> for Share {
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

impl<'a> Patch<'a, Host, Delta> for TieCache {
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
    use super::{
        HostLeaf, Image, Source, address, download, load, overwrite, replace, replace_host, stage,
        upload,
    };
    use crate::Error;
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
