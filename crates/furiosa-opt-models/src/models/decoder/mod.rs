//! Serve a decoder: each request appends tokens to one sequence in the cache, and a call of several
//! requests returns the rows they keep once the device accepted its launches.
//!
//! - Row `i` of a request is position `p = past + i`; it writes position `p % B` of the block
//!   `table[p / B]` of its paged cache and attends to `p + 1` positions, where `B` is the cache's
//!   `block_size`.
//! - `Batch::new` refuses operands that do not fit their sequences; `Packed::new` packs the call,
//!   and refuses one its decoder does not serve as unsupported.
//! - A call takes one `Cache` for each `cache::Spec` its spec lists, and each request a
//!   `cache::Table` for each; it borrows the views its decoder keeps of them. Only a decoder that
//!   keeps an embedding table on the host reads token IDs there.
//! - `Decoder`, `CausalLM` and `Classifier` each return one output: hidden values, token IDs or
//!   scores. In `host::Storage` a root validates a checkpoint's config and `Options` without a
//!   device; `to_host` stages kernel-layout weights in host memory, and `to_device` loads weights
//!   onto a device, where the root runs calls against them.
//! - A call may run its requests with LoRA adapters: each `Sequence` carries an optional `Adapter`,
//!   and `Packed::new` deduplicates shared adapters into the call's adapter slots.
//! - A call is one launch: the host packs the rows' positions, cache slots, attention work and
//!   selected rows, and the launch writes the selected rows' outputs in kept order.

mod adapters;
mod backend;
mod batch;
pub mod cache;
mod model;

pub use adapters::Adapter;
pub use cache::Cache;
pub use model::{CausalLM, Classifier, Decoder, Model};

pub(crate) use backend::{Args, Calls, ErasedDecoder, Held, serve};

use crate::checkpoint::Quantization;
use crate::models;
use crate::tensor::{Dtype, Tensor};
use furiosa_opt_kernels::models::decoder::Tiling;
use std::marker::ConstParamTy;
use std::num::NonZeroUsize;
use std::ops::Range;

/// The appended rows a call returns.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Keep {
    /// None of them.
    None,
    /// The last one.
    Last,
    /// All of them, in position order.
    All,
    /// The rows of this range of them, in position order.
    Range(Range<usize>),
}

/// What one call of a decoder may hold; a [`Spec`] states it flat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Positions a request reaches at most: the context the decoder attends.
    pub window: usize,
    /// Rows of a call, across its requests.
    pub rows: usize,
    /// Multi-row requests per call when adaptive tiling uses separate prompt slots.
    pub prompt_slots: Option<usize>,
    /// The caches the calls take, in order.
    pub cache: Vec<cache::Spec>,
    /// What adapters a call may run; none for a decoder whose projections take no adapter terms.
    pub adapters: Option<AdapterLimits>,
}

/// What LoRA adapters one call of a decoder may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdapterLimits {
    /// Distinct adapters one call runs at most.
    pub slots: usize,
    /// The largest rank of an adapter.
    pub rank: usize,
}

/// What a [`Model`]'s calls return of each kept row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ConstParamTy)]
pub enum Kind {
    /// Its hidden values.
    Hidden,
    /// Its greedy token ID.
    Tokens,
    /// Its scores.
    Scores,
}

/// Capabilities and compiled limits of a [`Model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub architecture: &'static str,
    pub size: &'static str,
    pub precision: Dtype,
    pub kv_cache: Dtype,
    pub chips: usize,
    /// Positions a request reaches at most: the context the decoder attends.
    pub window: usize,
    /// Rows of a call, across its requests.
    pub rows: usize,
    /// Multi-row requests per call, or none when only the row budget applies.
    pub prompt_slots: Option<usize>,
    /// The caches the calls take, in order.
    pub cache: Vec<cache::Spec>,
    /// What adapters a call may run; none for a decoder whose projections take no adapter terms.
    pub adapters: Option<AdapterLimits>,
    /// Labels each kept row is scored on; none for a model that returns no scores.
    pub num_labels: Option<usize>,
}

/// Flat batch input: I32 token IDs `[tokens]`, token IDs of which some rows take embeddings
/// instead, or BF16 embeddings `[tokens, hidden]`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Input {
    Ids(Tensor),
    Mixed {
        ids: Tensor,
        /// Embeddings, BF16 `[count, hidden]`, that the `count` rows from each offset take.
        overrides: Vec<(usize, Tensor)>,
    },
    Embeddings(Tensor),
}

/// Flat position specification across a batch's appended tokens; explicit ones are I32
/// `[tokens]` or `[sections, tokens]`.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Position {
    #[default]
    Sequential,
    Explicit(Tensor),
}

/// Attention visibility mask for a sequence's appended rows.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Mask {
    #[default]
    Causal,
    Full,
    Spans(Vec<Range<usize>>),
    Custom(Tensor),
}

/// One sequence's slice of a flat [`Batch`].
#[derive(Clone, Debug)]
pub struct Sequence {
    /// Tokens the call appends.
    pub len: NonZeroUsize,
    /// Positions the sequence already holds in the caches.
    pub past: usize,
    /// The entries it reads and writes of each cache of the call, in order.
    pub cache: Vec<cache::Table>,
    pub mask: Mask,
    pub keep: Keep,
    pub adapter: Option<Adapter>,
}

/// Flat call batch pairing shared input and positions with per-sequence metadata: at least one
/// sequence, and operands that hold exactly the sequences' tokens.
#[derive(Clone, Debug)]
pub struct Batch {
    input: Input,
    position: Position,
    sequences: Vec<Sequence>,
}

/// Choices for building a decoder root; a choice the registry refuses is reported before any
/// weight is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    model: models::Options,
    kv_cache: Option<Dtype>,
    tiling: Tiling,
    quantization: Option<Quantization>,
    adapters: bool,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected decoder allows; opening
    /// refuses zero.
    pub fn chips(self, chips: usize) -> Self {
        Self {
            model: self.model.chips(chips),
            ..self
        }
    }

    /// Cache keys and values as `dtype` instead of BF16.
    pub fn kv_cache(self, dtype: Dtype) -> Self {
        Self {
            kv_cache: Some(dtype),
            ..self
        }
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names; opening
    /// refuses a name the registry does not list.
    pub fn architecture(self, name: impl Into<String>) -> Self {
        Self {
            model: self.model.architecture(name),
            ..self
        }
    }

    /// Tile each row's attention by its own history alone, so its bits do not change with
    /// the rows beside it.
    pub fn batch_invariant(self) -> Self {
        Self {
            tiling: Tiling::Fixed,
            ..self
        }
    }

    /// Quantize a BF16 checkpoint's projections at load as `quantization` says.
    pub fn quantization(self, quantization: Quantization) -> Self {
        Self {
            quantization: Some(quantization),
            ..self
        }
    }

    /// Select an implementation whose projections take LoRA adapters.
    pub fn adapters(self) -> Self {
        Self {
            adapters: true,
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::adapters::{SLOTS, tests::MockTree};
    use super::batch::Packed;
    use super::*;
    use crate::{Error, device, host};
    use furiosa_opt_kernels::models::decoder::RANK;
    use furiosa_opt_std::prelude::Topology;

    /// The adapters a call of a dense BF16 decoder may run.
    const ADAPTED: Option<AdapterLimits> = Some(AdapterLimits {
        slots: SLOTS,
        rank: RANK,
    });

    /// Flat batch operands and sequences share host/device storage on clone.
    #[test]
    fn clones_flat_batch() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let make = |shape, dtype| Tensor::<device::Dram>::empty(&device, shape, dtype);

        let host_tensor = Tensor::<host::Dram>::empty(vec![4], Dtype::I32)?;
        let cloned_host = host_tensor.clone();
        assert!(std::ptr::eq(cloned_host.bytes()?, host_tensor.bytes()?));
        assert_eq!(cloned_host.shape(), [4]);
        assert_eq!(cloned_host.dtype(), Dtype::I32);

        let ids = make(vec![4], Dtype::I32)?;
        let ids_addr = ids.buffer().addr();
        let cloned_ids = ids.clone();
        assert_eq!(cloned_ids.buffer().addr(), ids_addr);
        assert_eq!(cloned_ids.shape(), [4]);
        assert_eq!(cloned_ids.dtype(), Dtype::I32);

        let embeddings = make(vec![2, 16], Dtype::Bf16)?;
        let embeddings_addr = embeddings.buffer().addr();
        let mixed = Input::Mixed {
            ids: ids.clone(),
            overrides: vec![(2, embeddings)],
        };
        assert!(matches!(
            mixed.clone(),
            Input::Mixed { ref overrides, .. }
                if overrides.len() == 1
                    && overrides[0].0 == 2
                    && overrides[0].1.buffer().addr() == embeddings_addr
        ));
        assert!(matches!(
            Input::Ids(ids.clone()).clone(),
            Input::Ids(ref tensor) if tensor.buffer().addr() == ids_addr
        ));
        assert!(matches!(
            Input::Embeddings(make(vec![2, 16], Dtype::Bf16)?).clone(),
            Input::Embeddings(_)
        ));

        assert!(matches!(Position::default(), Position::Sequential));
        assert!(matches!(
            Position::Explicit(ids.clone()).clone(),
            Position::Explicit(ref tensor) if tensor.buffer().addr() == ids_addr
        ));

        assert!(matches!(Mask::default(), Mask::Causal));
        assert!(matches!(Mask::Full.clone(), Mask::Full));
        assert!(matches!(
            Mask::Spans(vec![0..4]).clone(),
            Mask::Spans(ref spans) if spans.as_slice() == [0..4]
        ));
        assert!(matches!(
            Mask::Custom(ids).clone(),
            Mask::Custom(ref tensor) if tensor.buffer().addr() == ids_addr
        ));

        let adapter = Adapter::new(MockTree(42));
        let sequence = Sequence {
            len: NonZeroUsize::new(2).unwrap(),
            past: 16,
            cache: vec![cache::Table::Paged(vec![0, 1])],
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: Some(adapter.clone()),
        };
        let batch = Batch::new(
            mixed,
            Position::Sequential,
            vec![sequence.clone(), sequence],
        )?;
        let cloned_batch = batch.clone();
        assert_eq!(cloned_batch.sequences.len(), 2);
        assert_eq!(cloned_batch.sequences[0].len.get(), 2);
        assert_eq!(cloned_batch.sequences[0].past, 16);
        assert_eq!(
            *cloned_batch.sequences[0]
                .adapter
                .as_ref()
                .unwrap()
                .of::<MockTree>()?,
            MockTree(42)
        );
        Ok(())
    }

    /// Packing a flat batch deduplicates shared adapters into unique slots and refuses more than
    /// `SLOTS` distinct adapters before any launch.
    #[tokio::test]
    async fn packs_batch_and_deduplicates_adapters() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let limits = Limits {
            window: 64,
            rows: 16,
            prompt_slots: None,
            cache: vec![cache::Spec::Paged {
                layers: vec![0],
                block_size: 16,
                block_bytes: 64,
                window: cache::Window::Full,
            }],
            adapters: ADAPTED,
        };
        let cache = Cache::new(&device, &limits.cache[0], 4)?;
        let host_ids = Tensor::<host::Dram>::empty(vec![6], Dtype::I32)?;
        let ids = host_ids.to_device(&mut device).await?;
        let a1 = Adapter::new(MockTree(1));
        let a2 = Adapter::new(MockTree(2));
        let a3 = Adapter::new(MockTree(3));
        let seq = |len: usize, block: u32, adapter: Option<Adapter>| Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            past: 0,
            cache: vec![cache::Table::Paged(vec![block])],
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter,
        };

        let shared = Batch::new(
            Input::Ids(ids.clone()),
            Position::Sequential,
            vec![
                seq(2, 0, Some(a1.clone())),
                seq(1, 1, Some(a2.clone())),
                seq(3, 2, Some(a1.clone())),
            ],
        )?;
        let packed = Packed::<MockTree>::new(&shared, &limits, &[&cache])?;
        assert_eq!(
            packed.adapters().unwrap().held(),
            [&MockTree(1), &MockTree(2)]
        );
        assert_eq!(packed.kept(), [2, 0, 5]);

        let too_many = Batch::new(
            Input::Ids(ids),
            Position::Sequential,
            vec![
                seq(2, 0, Some(a1)),
                seq(2, 1, Some(a2)),
                seq(2, 2, Some(a3)),
            ],
        )?;
        let error = Packed::<MockTree>::new(&too_many, &limits, &[&cache])
            .err()
            .expect("more than SLOTS distinct adapters must fail");
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        Ok(())
    }

    /// Packing refuses well-formed batches whose input, mask or cache table the decoder does not
    /// serve, before any launch.
    #[test]
    fn refuses_unserved_batches() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let limits = Limits {
            window: 64,
            rows: 16,
            prompt_slots: None,
            cache: vec![cache::Spec::Paged {
                layers: vec![0],
                block_size: 16,
                block_bytes: 64,
                window: cache::Window::Full,
            }],
            adapters: None,
        };
        let cache = Cache::new(&device, &limits.cache[0], 4)?;
        let make = |shape, dtype| Tensor::<device::Dram>::empty(&device, shape, dtype);
        let seq = |mask: Mask, table: cache::Table| Sequence {
            len: NonZeroUsize::new(2).unwrap(),
            past: 4,
            cache: vec![table],
            mask,
            keep: Keep::All,
            adapter: None,
        };
        let paged = || cache::Table::Paged(vec![0]);
        let recurrent = cache::Table::Recurrent {
            read: Some(0),
            write: vec![0],
        };
        let ids = Input::Ids(make(vec![2], Dtype::I32)?);
        let embeddings = Input::Embeddings(make(vec![2, 16], Dtype::Bf16)?);
        for (input, sequence, reason) in [
            (
                embeddings,
                seq(Mask::Causal, paged()),
                "embedding inputs are not served",
            ),
            (
                ids.clone(),
                seq(Mask::Full, paged()),
                "full visibility masks are not served",
            ),
            (
                ids.clone(),
                seq(Mask::Spans(vec![0..2]), paged()),
                "span visibility masks are not served",
            ),
            (
                ids,
                seq(Mask::Causal, recurrent),
                "only paged cache tables are served",
            ),
        ] {
            let batch = Batch::new(input, Position::Sequential, vec![sequence])?;
            let refused = Packed::<()>::new(&batch, &limits, &[&cache]).err();
            assert!(
                matches!(&refused, Some(Error::Unsupported { reason: found, .. }) if found == reason),
                "{reason}: {refused:?}"
            );
        }
        Ok(())
    }
}
