//! Serve a decoder: each request appends tokens to one sequence in the cache, and a call of several
//! requests returns the rows they keep once the device accepted its launch.
//!
//! - Row `i` of a request is position `p = past + i`; it writes position `p % B` of the block
//!   `table[p / B]` of its paged cache and attends to `p + 1` positions, where `B` is the cache's
//!   `block_size`.
//! - A call has three steps. `metadata` packs the sequences on the host alone: their positions,
//!   cache slots, attention work and kept rows. `Metadata::to_device` places that in one transfer.
//!   `forward` takes the call's token IDs and submits one launch, waiting for no transfer. So a
//!   framework packs and places a call while the device runs the one before it.
//! - `metadata` refuses sequences that break a rule or that the decoder does not serve, and
//!   `forward` an input that does not fit them.
//! - A decoder whose calls wait for the launches of the call before may start a call in `prepare`
//!   and wait in `settle`, which takes no device; both do nothing for the others.
//! - A call takes one `Cache` for each `cache::Spec` its spec lists, and each request a
//!   `cache::Table` for each; it borrows the views its decoder keeps of them.
//! - `Decoder`, `CausalLM` and `Classifier` each return one output: hidden values, token IDs or
//!   scores. In `host::Storage` a root validates a checkpoint's config and `Options` without a
//!   device; `to_host` stages kernel-layout parameters in host memory, and `to_device` loads
//!   parameters onto a device, where the root runs calls against them.
//! - A call may run its requests with LoRA adapters: each `Sequence` carries an optional `Adapter`,
//!   and `metadata` deduplicates shared adapters into the call's adapter slots.
//! - The registry lists each decoder as an `Entry`, whose [`Ops`] names no decoder type.
//!   `metadata::split` partitions a call into conflict-free parts within all limits, and
//!   `metadata::paged` / `metadata::windowed` pack and launch each part's batches.
//! - A request's rows run in position order, so a later launch reads the keys and values that an
//!   earlier one wrote.

mod adapters;
pub mod cache;
pub(crate) mod deepseek_v4;
pub(crate) mod engram;
mod metadata;
mod model;

pub use adapters::Adapter;
pub(crate) use adapters::SLOTS;
pub use cache::Cache;
pub use metadata::Metadata;
pub(crate) use metadata::{Batch, paged, windowed};
pub use model::{CausalLM, Classifier, Decoder, Model};

use crate::Error;
use crate::checkpoint::{Checkpoint, Quantization};
use crate::models::arrays::Array;
use crate::models::{self, parameters};
use crate::registry;
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::marker::ConstParamTy;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::pin::Pin;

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

/// A decoder the registry lists.
pub(crate) type Entry = registry::Entry<Ops>;

/// Refuses a checkpoint that a decoder does not serve.
pub(crate) type Check = fn(&Checkpoint) -> Result<(), Error>;

/// What the calls of one decoder return and may hold, and the functions of its type that run them.
#[derive(Debug)]
pub(crate) struct Ops {
    pub(crate) kind: Kind,
    /// The element type of the cached keys and values.
    pub(crate) kv_cache: Dtype,
    /// What a call may hold, batch-invariant or not.
    pub(crate) limits: fn(bool) -> Limits,
    /// The adapter a checkpoint holds, for a decoder whose projections take one.
    pub(crate) adapter: Option<fn(&Checkpoint) -> Result<Adapter<host::Storage>, Error>>,
    /// The batches of one validated, conflict-free part in the order they run, each after the
    /// arrays it reads, given the part's starting flat input row and kept-output index.
    pub(crate) pack: fn(&[Sequence], usize, usize, bool) -> Result<Vec<(Vec<Array>, Batch)>, Error>,
    /// How its parameters move, read by a prefix and a quantization.
    pub(crate) parameters: &'static parameters::Ops,
    /// How a call starts before `forward`; none when `forward` waits for no earlier launch.
    pub(crate) ahead: Option<Ahead>,
    /// The same model in an entry whose calls hold more rows, if it has one.
    pub(crate) wider: Option<&'static Entry>,
    /// Runs a call on its loaded parameters, its token IDs, its metadata and the caches its limits
    /// list, and returns the kept rows once the device accepted its launches.
    pub(crate) forward: fn(
        &dyn Any,
        &mut Device,
        &HbmBuffer,
        &Metadata,
        &mut [&mut Cache],
    ) -> Result<Tensor, Error>,
}

/// What a decoder whose calls wait for the launches of the call before runs ahead of `forward`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ahead {
    /// Starts what the call reads and no earlier launch writes, so it overlaps those launches; its
    /// `forward` may follow at any time or never.
    pub(crate) prepare:
        fn(&dyn Any, &mut Device, &HbmBuffer, &Metadata, &mut [&mut Cache]) -> Result<(), Error>,
    /// Waits for the launches that the next `forward` would wait for, without a device.
    pub(crate) settle:
        for<'a> fn(&'a dyn Any) -> Pin<Box<dyn Future<Output = Result<(), Error>> + Send + 'a>>,
}

/// What one call of a decoder may hold; a [`Spec`] states it flat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Positions a request reaches at most: the context the decoder attends.
    pub window: usize,
    /// Rows of a call, across its requests.
    pub rows: usize,
    /// Multi-row requests per call, or none when each of their rows is a work item.
    pub prompt_slots: Option<usize>,
    /// Compiled wide waves for itemized rows of one batch, or none when rows alone bound it.
    pub waves: Option<usize>,
    /// The caches the calls take, in order.
    pub cache: Vec<cache::Spec>,
    /// What adapters a call may run; none for a decoder whose projections take no adapter terms.
    pub adapters: Option<AdapterLimits>,
    /// Whether the decoder draws tokens as a sequence's [`Sampling`] says.
    pub samples: bool,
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
    /// Tokens the checkpoint's config declares, whose IDs count from 0.
    pub vocabulary: usize,
}

impl Spec {
    /// `ids` in host memory as the I32 `[tokens]` an [`Input`] takes on a device; refuses one
    /// outside the vocabulary, as a launch reads other device memory for one past its table.
    pub fn tokens(&self, ids: impl IntoIterator<Item = i64>) -> Result<Tensor<host::Dram>, Error> {
        let ids = (ids.into_iter())
            .map(|id| {
                i32::try_from(id)
                    .ok()
                    .filter(|_| usize::try_from(id).is_ok_and(|id| id < self.vocabulary))
                    .ok_or_else(|| self.refuse_token(id))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        Tensor::<host::Dram>::from_bytes(&bytes, vec![ids.len()], Dtype::I32)
    }

    /// Why a call takes no token `id`, which is outside the vocabulary.
    fn refuse_token(&self, id: i64) -> Error {
        let tokens = self.vocabulary;
        Error::invalid(format!(
            "token ID {id} is outside the vocabulary of {tokens} tokens"
        ))
    }
}

/// The input of a call's rows, those of each sequence in turn: I32 token IDs `[tokens]`, token IDs
/// of which some rows take embeddings instead, or BF16 embeddings `[tokens, hidden]`.
///
/// A call refuses an ID outside the vocabulary. It knows the range of IDs copied from the host and
/// of those a causal decoder selected, also once joined on the device; it waits for any others and
/// reads them back.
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

/// The positions of a sequence's appended rows: those after its `past` ones, or explicit I32
/// `[len]` or `[sections, len]`.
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

/// How a decoder draws the token of a row that it does not pick greedily.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    /// The highest scores a draw picks from; zero for all the decoder keeps.
    pub top_k: usize,
    pub top_p: f32,
    /// The uniform variate of the draw, in `[0, 1)`.
    pub uniform: f32,
}

/// One sequence's part of a call.
#[derive(Clone, Debug)]
pub struct Sequence {
    /// Tokens the call appends.
    pub len: NonZeroUsize,
    /// Positions the sequence already holds in the caches.
    pub past: usize,
    /// The entries it reads and writes of each cache of the call, in order.
    pub cache: Vec<cache::Table>,
    pub position: Position,
    pub mask: Mask,
    pub keep: Keep,
    pub adapter: Option<Adapter>,
    /// How the kept rows' tokens are drawn; greedily without one.
    pub sampling: Option<Sampling>,
}

/// Choices for building a decoder root; a choice the registry refuses is reported before any
/// parameter is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    model: models::Options,
    kv_cache: Option<Dtype>,
    pub(crate) batch_invariant: bool,
    quantization: Option<Quantization>,
    adapters: bool,
    rows: Option<usize>,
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
            batch_invariant: true,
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

    /// Select an implementation whose calls hold at least `rows` rows.
    pub fn rows(self, rows: usize) -> Self {
        Self {
            rows: Some(rows),
            ..self
        }
    }

    /// Whether the decoder `spec` describes is one these options ask for.
    pub fn matches(&self, spec: &Spec) -> bool {
        self.refusal(spec).is_none()
    }

    /// Why the decoder `spec` describes is not one these options ask for, by the first option it
    /// does not meet.
    fn refusal(&self, spec: &Spec) -> Option<Error> {
        let Spec {
            architecture, size, ..
        } = spec;
        let models::Options {
            chips,
            architecture: named,
        } = &self.model;
        let (name, reason) = if named.as_ref().is_some_and(|name| name != architecture) {
            ("architecture", format!("the decoder is a {architecture}"))
        } else if chips.is_some_and(|chips| chips != spec.chips) {
            let reason = format!("the implementation runs on {} chips", spec.chips);
            ("chips", reason)
        } else if self.kv_cache.is_some_and(|dtype| dtype != spec.kv_cache) {
            let reason = format!(
                "the implementation caches keys and values in {}",
                spec.kv_cache
            );
            ("kv_cache", reason)
        } else if self.adapters && spec.adapters.is_none() {
            let reason = format!("the {architecture} {size} implementation takes no adapter");
            ("adapters", reason)
        } else if self.rows.is_some_and(|rows| rows > spec.rows) {
            let reason = format!(
                "the {architecture} {size} implementation holds {} rows a call",
                spec.rows
            );
            ("rows", reason)
        } else if self.batch_invariant && spec.prompt_slots.is_some() {
            let reason = "a row's bits change with the rows beside it".to_owned();
            ("batch_invariant", reason)
        } else if self.quantization.is_some() && spec.precision != Dtype::F8E4M3 {
            let reason = format!("the projections are {}", spec.precision);
            ("quantization", reason)
        } else {
            return None;
        };
        Some(Error::Unsupported {
            name: name.into(),
            reason,
        })
    }
}

impl AsRef<models::Options> for Options {
    fn as_ref(&self) -> &models::Options {
        &self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Options match a decoder that meets each of them and none that misses one.
    #[test]
    fn matches_the_spec_that_meets_every_option() {
        let spec = Spec {
            architecture: "Qwen3ForCausalLM",
            size: "0.6B",
            precision: Dtype::Bf16,
            kv_cache: Dtype::Bf16,
            chips: 1,
            window: 64,
            rows: 16,
            prompt_slots: Some(8),
            cache: Vec::new(),
            adapters: Some(AdapterLimits { slots: 2, rank: 8 }),
            num_labels: None,
            vocabulary: 8,
        };
        let quantized = Spec {
            precision: Dtype::F8E4M3,
            prompt_slots: None,
            adapters: None,
            ..spec.clone()
        };
        let asked = || {
            let options = Options::new().chips(1).rows(16);
            options.architecture("Qwen3ForCausalLM")
        };
        let served = asked().kv_cache(Dtype::Bf16);
        assert!(Options::new().matches(&spec) && Options::new().matches(&quantized));
        assert!(served.matches(&spec) && served.matches(&quantized));
        let quantizing = asked().quantization(Quantization::Fp8Tensor);
        for (options, met, missed) in [
            (asked().adapters(), &spec, &quantized),
            (asked().batch_invariant(), &quantized, &spec),
            (quantizing, &quantized, &spec),
        ] {
            assert!(
                options.matches(met) && !options.matches(missed),
                "{options:?}"
            );
        }
        for options in [
            asked().chips(2),
            asked().architecture("Qwen3Model"),
            asked().kv_cache(Dtype::F8E4M3),
            asked().rows(17),
        ] {
            assert!(!options.matches(&spec), "{options:?}");
        }
    }
}
