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
//! - A call takes one `Cache` for each `cache::Spec` its spec lists, and each request a
//!   `cache::Table` for each; it borrows the views its decoder keeps of them.
//! - `Decoder`, `CausalLM` and `Classifier` each return one output: hidden values, token IDs or
//!   scores. In `host::Storage` a root validates a checkpoint's config and `Options` without a
//!   device; `to_host` stages kernel-layout weights in host memory, and `to_device` loads weights
//!   onto a device, where the root runs calls against them.
//! - A call may run its requests with LoRA adapters: each `Sequence` carries an optional `Adapter`,
//!   and `metadata` deduplicates shared adapters into the call's adapter slots.

mod adapters;
pub mod cache;
mod launch;
mod metadata;
mod model;
mod partition;

pub use adapters::Adapter;
pub use cache::Cache;
pub use metadata::Metadata;
pub use model::{CausalLM, Classifier, Decoder, Model};

pub(crate) use launch::{Args, Calls, Held};

use crate::Error;
use crate::checkpoint::Quantization;
use crate::models;
use crate::tensor::{Dtype, Tensor};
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
    /// Multi-row requests per call, or none when each of their rows is a work item.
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

/// The input of a call's rows, those of each sequence in turn: I32 token IDs `[tokens]`, token IDs
/// of which some rows take embeddings instead, or BF16 embeddings `[tokens, hidden]`.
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

/// Refuse IDs outside `vocabulary` or the decoder's signed-I32 operand before upload.
pub fn validate_token_ids(ids: &[i64], vocabulary: usize) -> Result<(), Error> {
    for &id in ids {
        if id < 0 || usize::try_from(id).map_or(true, |token| token >= vocabulary) {
            return Err(Error::InvalidInput(format!(
                "token ID {id} must lie in the vocabulary of {vocabulary} tokens"
            )));
        }
        if i32::try_from(id).is_err() {
            return Err(Error::InvalidInput(format!(
                "token ID {id} does not fit the decoder's I32 operand"
            )));
        }
    }
    Ok(())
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

/// One sequence's part of a call.
#[derive(Clone, Debug)]
pub struct Sequence {
    /// Tokens the call appends.
    pub len: NonZeroUsize,
    /// Positions already committed to the caches before this call.
    pub past: usize,
    /// The entries it reads and writes of each cache of the call, in order.
    pub cache: Vec<cache::Table>,
    pub position: Position,
    pub mask: Mask,
    pub keep: Keep,
    pub adapter: Option<Adapter>,
}

/// Choices for building a decoder root; a choice the registry refuses is reported before any
/// weight is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    model: models::Options,
    kv_cache: Option<Dtype>,
    pub(crate) batch_invariant: bool,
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
            let reason = "every implementation caches keys and values in BF16";
            ("kv_cache", reason.to_owned())
        } else if self.adapters && spec.adapters.is_none() {
            let reason = format!("the {architecture} {size} implementation takes no adapter");
            ("adapters", reason)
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

    #[test]
    fn checks_ids_before_the_i32_cast() {
        assert!(validate_token_ids(&[], 0).is_ok());
        assert!(validate_token_ids(&[0, 7], 8).is_ok());
        for (id, vocabulary, reason) in [
            (-1, 8, "token ID -1 must lie in the vocabulary"),
            (8, 8, "token ID 8 must lie in the vocabulary"),
            (
                i64::from(i32::MAX) + 1,
                usize::MAX,
                "does not fit the decoder's I32 operand",
            ),
        ] {
            assert!(matches!(
                validate_token_ids(&[id], vocabulary),
                Err(Error::InvalidInput(message)) if message.contains(reason)
            ));
        }
    }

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
        };
        let quantized = Spec {
            precision: Dtype::F8E4M3,
            prompt_slots: None,
            adapters: None,
            ..spec.clone()
        };
        let asked = || Options::new().chips(1).architecture("Qwen3ForCausalLM");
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
        ] {
            assert!(!options.matches(&spec), "{options:?}");
        }
    }
}
