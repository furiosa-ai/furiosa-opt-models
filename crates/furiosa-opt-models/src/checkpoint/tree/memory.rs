//! The memories a tree lies in off its device.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::{HostBuffer, M, MaterializableScalar};

use super::source::Source;
use crate::tensor::host;

/// A tree of a checkpoint: each leaf is a validated [`Source`] without bytes.
impl Memory for host::Storage {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        Source<D, Chip, Element>;
}

/// A tree in host memory: each leaf is a shared, kernel-laid-out [`HostLeaf`].
impl Memory for host::Dram {
    type Tensor<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> =
        HostLeaf<D, Chip, Element>;
}

/// The host bytes of one leaf for the chips `Chip`, which every clone shares.
pub struct HostLeaf<D: MaterializableScalar, Chip: M, Element: M> {
    /// Each layer's bytes, outermost first: one chip's if every chip holds equal ones, as its flag
    /// says, else each chip's in turn.
    layers: Vec<(Arc<HostBuffer>, bool)>,
    tie: Option<u64>,
    leaf: PhantomData<fn() -> (D, Chip, Element)>,
}

impl<D: MaterializableScalar, Chip: M + 'static, Element: M + 'static> HostLeaf<D, Chip, Element> {
    /// The leaf of these layers, outermost first, tied to the others of `tie`.
    pub(crate) fn new(layers: Vec<(Arc<HostBuffer>, bool)>, tie: Option<u64>) -> Self {
        assert_eq!(
            layers.len(),
            Source::<D, Chip, Element>::depth().unwrap_or(1)
        );
        Self {
            layers,
            tie,
            leaf: PhantomData,
        }
    }

    /// The layer whose bytes on every chip are `image`, one chip's kept alone when all are equal.
    pub(crate) fn pack_layer(image: HostBuffer) -> (Arc<HostBuffer>, bool) {
        if Chip::SIZE > 1 {
            let (first, rest) = image.split_at(image.len() / Chip::SIZE);
            if rest.chunks(first.len().max(1)).all(|other| other == first) {
                return (Arc::new(HostBuffer::from_vec(first.to_vec())), true);
            }
        }
        (Arc::new(image), false)
    }

    pub(crate) fn layers(&self) -> &[(Arc<HostBuffer>, bool)] {
        &self.layers
    }

    /// Runs `copy` on the bytes every chip holds of layer `at`; those of a replicated layer exist
    /// for this call alone.
    pub(crate) fn with_chips<R>(&self, at: usize, copy: impl FnOnce(&HostBuffer) -> R) -> R {
        match &self.layers[at] {
            (image, true) => copy(&HostBuffer::from_vec(image.repeat(Chip::SIZE))),
            (image, false) => copy(image),
        }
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
