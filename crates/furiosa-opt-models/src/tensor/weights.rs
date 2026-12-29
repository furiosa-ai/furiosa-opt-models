//! Where a kernel weight tree lies before it is on a device.
//!
//! - [`Lazy`] trees keep validated [`Source`] leaf recipes holding no weight bytes.
//! - [`Staged`] trees keep shared, kernel-laid-out host bytes, one image of each layer that every
//!   chip replicates ([`StagedTensor`]).
//! - [`Delta`] trees keep optional [`Source`] leaves of a partial update checkpoint.
//! - A leaf of a stack is one tensor whose outermost axis is [`Depth`]; a [`Source`] and a
//!   [`StagedTensor`] hold its layers apart, so an update reads and shares one alone.

use std::fmt;
use std::marker::PhantomData;
use std::slice;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::{self, Depth};
use furiosa_opt_std::prelude::{AxisName, HostBuffer, M, Mapping, MaterializableScalar};

use crate::Error;
use crate::checkpoint::Reader;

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

/// Validated lazy recipe for one leaf tensor, holding no materialized weight bytes.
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

    pub(crate) fn tie_group(&self) -> Option<u64> {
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

/// Weight tree memory of a checkpoint: each leaf is a validated [`Source`] without bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lazy;

impl memory::Memory for Lazy {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// Weight tree memory of host memory: each leaf is a shared, kernel-laid-out [`StagedTensor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl memory::Memory for Staged {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        StagedTensor<D, Chip, Element>;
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
pub(crate) struct StagedTensor<D: MaterializableScalar, Chip: M, Element: M> {
    layers: Vec<Image>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

impl<D: MaterializableScalar, Chip: M, Element: M> StagedTensor<D, Chip, Element> {
    /// The leaf of these [`layer`]s, outermost first.
    pub(crate) fn new(layers: Vec<Image>) -> Self {
        assert_eq!(layers.len(), depth::<Element>().unwrap_or(1));
        Self {
            layers,
            leaf: PhantomData,
        }
    }

    pub(crate) fn layers(&self) -> &[Image] {
        &self.layers
    }

    pub(crate) fn layers_mut(&mut self) -> slice::IterMut<'_, Image> {
        self.layers.iter_mut()
    }

    /// What names these bytes while another leaf or tree shares them; none for a stack, whose
    /// layers are shared apart.
    pub(crate) fn shared(&self) -> Option<u64> {
        let [Image::Replicated(image) | Image::Sharded(image)] = &self.layers[..] else {
            return None;
        };
        (Arc::strong_count(image) > 1).then(|| Arc::as_ptr(image).addr() as u64)
    }
}

/// Another owner of the same bytes.
impl<D: MaterializableScalar, Chip: M, Element: M> Clone for StagedTensor<D, Chip, Element> {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            leaf: PhantomData,
        }
    }
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl memory::Memory for Delta {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Option<Source<D, Chip, Element>>;
}
