//! The memories a tree lies in off its device.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{HostBuffer, M, MaterializableScalar};

use super::source::{Source, depth};

/// Weight tree memory of a checkpoint: each leaf is a validated [`Source`] without bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stored;

impl Memory for Stored {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// Weight tree memory of host memory: each leaf is a shared, kernel-laid-out [`HostLeaf`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl Memory for Staged {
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
