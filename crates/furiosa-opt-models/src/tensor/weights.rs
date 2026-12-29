//! Where a kernel weight tree lies before it is on a device.
//!
//! - [`Lazy`] trees keep validated [`Source`] leaf recipes holding no weight bytes.
//! - [`Staged`] trees keep shared, kernel-laid-out host bytes, one image of each leaf that every
//!   chip replicates ([`StagedTensor`]).
//! - [`Delta`] trees keep optional [`Source`] leaves of a partial update checkpoint.

use std::fmt;
use std::sync::Arc;

use furiosa_opt_kernels::tensor::memory;
use furiosa_opt_std::prelude::{HostBuffer, HostTensor, M, MaterializableScalar, Pair, m};

use crate::Error;

type LeafReader<D, C, S> =
    Arc<dyn Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, Error> + Send + Sync>;

/// Validated lazy recipe for one leaf tensor, holding no materialized weight bytes.
pub(crate) struct Source<D: MaterializableScalar, C: M + 'static, S: M + 'static> {
    read: LeafReader<D, C, S>,
    tie: Option<u64>,
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Source<D, C, S> {
    /// Wraps a lazy reader that materializes this leaf's host tensor on demand.
    pub(crate) fn new(
        read: impl Fn() -> Result<HostTensor<D, m![{ C }, { S }]>, Error> + Send + Sync + 'static,
    ) -> Self {
        Self {
            read: Arc::new(read),
            tie: None,
        }
    }

    /// Materializes this leaf's host tensor laid out as `m![{ C }, { S }]`.
    pub(crate) fn read(&self) -> Result<HostTensor<D, m![{ C }, { S }]>, Error> {
        (self.read)()
    }

    pub(crate) fn with_tie(mut self, group: u64) -> Self {
        self.tie = Some(group);
        self
    }

    pub(crate) fn tie_group(&self) -> Option<u64> {
        self.tie
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> Clone for Source<D, C, S> {
    fn clone(&self) -> Self {
        Self {
            read: Arc::clone(&self.read),
            tie: self.tie,
        }
    }
}

impl<D: MaterializableScalar, C: M + 'static, S: M + 'static> fmt::Debug for Source<D, C, S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Source")
            .field("tie", &self.tie)
            .finish_non_exhaustive()
    }
}

/// Weight tree memory of a checkpoint: each leaf is a validated [`Source`] without bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lazy;

impl memory::Memory for Lazy {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Source<D, C, S>;
}

/// Weight tree memory of host memory: each leaf is a shared, kernel-laid-out [`StagedTensor`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Staged;

impl memory::Memory for Staged {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = StagedTensor<D, C, S>;
}

/// The host bytes of one leaf for the chips `C`, which every clone shares.
pub(crate) enum StagedTensor<D: MaterializableScalar, C: M, S: M> {
    /// The image `S` that each of several chips holds, kept once.
    Replicated(Arc<HostBuffer>),
    /// Each chip's own image, chip after chip.
    Sharded(Arc<HostTensor<D, m![{ C }, { S }]>>),
}

impl<D: MaterializableScalar, C: M, S: M> StagedTensor<D, C, S> {
    /// Keeps one image of `host` when its chips hold equal bytes, whatever its mapping says.
    pub(crate) fn new(host: HostTensor<D, m![{ C }, { S }]>) -> Self {
        if C::SIZE <= 1 {
            return Self::Sharded(Arc::new(host));
        }
        let images = host.into_buffer();
        let (first, rest) = images.split_at(images.len() / C::SIZE);
        if rest.chunks(first.len().max(1)).all(|image| image == first) {
            return Self::Replicated(Arc::new(HostBuffer::from_vec(first.to_vec())));
        }
        Self::Sharded(Arc::new(
            HostTensor::try_from(images).expect("the buffer is the tensor's own"),
        ))
    }

    /// Runs `copy` on every chip's image; those of a replicated leaf exist for this call alone.
    pub(crate) fn with_chips<R>(
        &self,
        copy: impl FnOnce(&HostTensor<D, m![{ C }, { S }]>) -> R,
    ) -> R {
        match self {
            Self::Replicated(image) => {
                let images = HostBuffer::from_vec(image.repeat(C::SIZE));
                copy(&HostTensor::try_from(images).expect("one image for each chip"))
            }
            Self::Sharded(host) => copy(host),
        }
    }

    /// What names these bytes while another leaf or tree shares them.
    pub(crate) fn shared(&self) -> Option<u64> {
        let (owners, address) = match self {
            Self::Replicated(image) => (Arc::strong_count(image), Arc::as_ptr(image).addr()),
            Self::Sharded(host) => (Arc::strong_count(host), Arc::as_ptr(host).addr()),
        };
        (owners > 1).then_some(address as u64)
    }
}

/// Another owner of the same bytes.
impl<D: MaterializableScalar, C: M, S: M> Clone for StagedTensor<D, C, S> {
    fn clone(&self) -> Self {
        match self {
            Self::Replicated(image) => Self::Replicated(Arc::clone(image)),
            Self::Sharded(host) => Self::Sharded(Arc::clone(host)),
        }
    }
}

/// Weight tree memory of a partial update: each leaf is an optional validated [`Source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delta;

impl memory::Memory for Delta {
    type Tensor<D: MaterializableScalar, C: M + 'static, S: M + 'static> = Option<Source<D, C, S>>;
}
