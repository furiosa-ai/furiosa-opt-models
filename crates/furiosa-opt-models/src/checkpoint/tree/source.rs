//! The leaf of a tree that is not read yet.

use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

use furiosa_opt_kernels::tensor::memory::Depth;
use furiosa_opt_std::prelude::{AxisName, HostBuffer, M, Mapping, MaterializableScalar};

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

    pub(crate) fn tied(self, tie: Option<u64>) -> Self {
        Self { tie, ..self }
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
