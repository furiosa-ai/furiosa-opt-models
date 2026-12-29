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
//! - A `Root` of the decoder family is a decoder of one launch a call: the host packs the rows'
//!   positions, cache slots, attention work and selected rows, and the launch writes the selected
//!   rows' outputs in kept order.

mod adapters;
mod batch;
pub mod cache;
mod kinds;
mod nemo;
mod rows;

pub use adapters::Adapter;
pub use cache::Cache;
pub use kinds::{CausalLM, Classifier, Decoder};

use adapters::{Binding, SLOTS};
pub(crate) use batch::Packed;

use crate::Error;
use crate::checkpoint::{self, Checkpoint, Load, Quantization, Transfer, View};
use crate::model::{HbmWeights, forward};
use crate::registry::{self, ErasedDecoder, Implementation};
use crate::tensor::{Delta, Dtype, Lazy, Rows, Staged, Tensor, alias, device, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::Geometry;
use furiosa_opt_kernels::models::decoder::qwen3::{LmHead, fp8};
use furiosa_opt_kernels::models::decoder::{
    self, BlockIndex, COLUMNS, Columns, Decode, ForCausalLM, ForSequenceClassification, Head,
    KvHeads, Masks, RANK, Rank, States, Tiling, form, llama,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{
    Classifier as LanguageClassifier, Input as LanguageInput, Selected,
};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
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

/// What a call returns of each kept row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Output {
    /// Its greedy token ID.
    Tokens,
    /// Its hidden values.
    Hidden,
    /// Its scores.
    Scores,
}

/// Capabilities and compiled limits of a [`Decoder`] or a [`CausalLM`].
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
}

/// Capabilities and compiled limits of a [`Classifier`]: those of a [`Spec`], and its labels.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassifierSpec {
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
    /// Labels each kept row is scored on.
    pub num_labels: usize,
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

pub(crate) fn serve<D>(
    tiling: Tiling,
    checkpoint: Checkpoint,
    scope: &'static str,
    quantization: Option<Quantization>,
) -> Box<dyn ErasedDecoder>
where
    D: Root + Transfer<In<Hbm> = D> + 'static,
    D::In<Lazy>: Load,
    D::In<Delta>: Load,
    D::In<Staged>: Send + Sync + 'static,
{
    Box::new(TypedDecoder::<D> {
        state: DecoderState::Storage(checkpoint),
        tiling,
        scope,
        quantization,
    })
}

enum DecoderState<D: Transfer> {
    Storage(Checkpoint),
    Host(D::In<Staged>),
    Hbm(HbmWeights<D>),
}

struct TypedDecoder<D: Transfer> {
    state: DecoderState<D>,
    tiling: Tiling,
    scope: &'static str,
    quantization: Option<Quantization>,
}

impl<D: Transfer> TypedDecoder<D> {
    fn with(&self, state: DecoderState<D>) -> Self {
        Self {
            state,
            tiling: self.tiling,
            scope: self.scope,
            quantization: self.quantization,
        }
    }
}

impl<D> ErasedDecoder for TypedDecoder<D>
where
    D: Root + Transfer<In<Hbm> = D> + 'static,
    D::In<Lazy>: Load,
    D::In<Delta>: Load,
    D::In<Staged>: Send + Sync + 'static,
{
    fn limits(&self) -> Limits {
        D::limits(self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        <D::Adapting as Adapting<D::Size>>::adapter(checkpoint)
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match (&self.state, device) {
            (DecoderState::Storage(checkpoint), None) => {
                checkpoint::read_quantized(checkpoint.view(), self.quantization, |source| {
                    let storage = checkpoint::load_at::<D::In<Lazy>>(source, self.scope)?;
                    checkpoint::to_host::<D>(&storage)
                })?
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                checkpoint::download::<D>(weights.check()?, device)?
            }
            _ => unreachable!("to_host expects Storage without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(DecoderState::Host(decoder))))
    }

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match &self.state {
            DecoderState::Storage(checkpoint) => {
                checkpoint::read_quantized(checkpoint.view(), self.quantization, |source| {
                    let storage = checkpoint::load_at::<D::In<Lazy>>(source, self.scope)?;
                    checkpoint::to_hbm::<D>(&storage, device)
                })?
            }
            DecoderState::Host(decoder) => checkpoint::upload::<D>(decoder, device)?,
            DecoderState::Hbm(_) => unreachable!("HBM decoder is already in HBM"),
        };
        Ok(Box::new(
            self.with(DecoderState::Hbm(HbmWeights::new(decoder))),
        ))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn ErasedDecoder>, Error> {
        let state = match (&self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(updates, self.quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, self.scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                DecoderState::Host(next)
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                let next = weights.replace(|decoder| {
                    checkpoint::read_quantized(updates, self.quantization, |source| {
                        let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, self.scope)?;
                        checkpoint::replace::<D>(decoder, &patch, device)
                    })
                })?;
                DecoderState::Hbm(next)
            }
            _ => unreachable!("replace expects Host without a device or Hbm with a device"),
        };
        Ok(Box::new(self.with(state)))
    }

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error> {
        let scope = self.scope;
        let quantization = self.quantization;
        match (&mut self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(updates, quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                *decoder = next;
                Ok(())
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                weights.check_exclusive()?;
                let patch = checkpoint::read_quantized(updates, quantization, |source| {
                    checkpoint::load_delta_at::<D::In<Delta>>(source, scope)
                })?;
                weights.overwrite(|decoder| checkpoint::overwrite::<D>(decoder, &patch, device))
            }
            _ => unreachable!("overwrite expects Host without a device or Hbm with a device"),
        }
    }

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        caches: &'a [&'a Cache],
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = Result<Tensor, Error>> + Send + 'a>> {
        let DecoderState::Hbm(weights) = &self.state else {
            unreachable!("HBM memory holds loaded weights");
        };
        let tiling = self.tiling;
        Box::pin(async move {
            let decoder = weights.check()?;
            let packed = Packed::new(batch, &D::limits(tiling), caches)?;
            let rows = decoder.call(device, caches, packed, tiling).await?;
            rows.into_tensor::<Chip>()
        })
    }
}

/// Choices for building a decoder root; a choice the registry refuses is reported before any
/// weight is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    chips: Option<usize>,
    kv_cache: Option<Dtype>,
    architecture: Option<String>,
    layers: Option<Range<usize>>,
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
            chips: Some(chips),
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
    /// refuses a name the registry does not serve.
    pub fn architecture(self, name: impl Into<String>) -> Self {
        Self {
            architecture: Some(name.into()),
            ..self
        }
    }

    /// Load only the layers `layers`, at their positions in the whole model.
    pub fn layers(self, layers: Range<usize>) -> Self {
        Self {
            layers: Some(layers),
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

fn checked_labels(name: &str, count: usize) -> Result<usize, Error> {
    if !(1..=COLUMNS).contains(&count) {
        return Err(Error::Unsupported {
            name: name.into(),
            reason: format!("{count} labels, a head compiles 1 to {COLUMNS}"),
        });
    }
    Ok(count)
}

fn explicit_labels(source: View<'_>, scope: &str) -> Result<Option<(String, usize)>, Error> {
    let config = source.config();
    let invalid = |name: &str, reason: String| Error::InvalidData {
        name: name.into(),
        reason,
    };
    if let Some(tokens) = config.get("classifier_from_token") {
        let key = "config.json:classifier_from_token";
        let tokens = tokens
            .as_array()
            .ok_or_else(|| invalid(key, format!("{tokens} is no list of tokens")))?;
        for token in tokens {
            if token.as_str().is_none() {
                return Err(invalid(key, format!("{token} is no token")));
            }
        }
        let original = config["is_original_qwen3_reranker"].as_bool() == Some(true);
        let method = match config["method"].as_str() {
            Some(method) => method,
            None if original => "from_2_way_softmax",
            None => "no_post_processing",
        };
        let count = match (method, tokens.len()) {
            ("no_post_processing", count) => count,
            ("from_2_way_softmax", 2) => 1,
            (method, count) => {
                return Err(Error::Unsupported {
                    name: "config.json:method".into(),
                    reason: format!("{method} of {count} tokens"),
                });
            }
        };
        return Ok(Some((key.into(), count)));
    }
    score_labels(source, scope)
}

/// The labels the score head under `scope` holds a row for, if `source` holds one.
fn score_labels(source: View<'_>, scope: &str) -> Result<Option<(String, usize)>, Error> {
    let weight_name = match scope {
        "" => "score.weight".to_owned(),
        prefix => format!("{prefix}.score.weight"),
    };
    if let Some((_, shape)) = source.header(&weight_name) {
        let &[rows, _] = shape else {
            return Err(Error::InvalidData {
                name: weight_name,
                reason: format!("shape {shape:?}, expected 2D score weight"),
            });
        };
        return Ok(Some((weight_name, rows)));
    }
    Ok(None)
}

/// The label count of a score head: the rows its tokens or weights select, else the one `source`'s
/// config declares.
fn labels(source: View<'_>, scope: &str) -> Result<usize, Error> {
    let config = source.config();
    let (name, count) = match explicit_labels(source, scope)? {
        Some(found) => found,
        None => match config.get("num_labels") {
            Some(value) if !value.is_null() => {
                let count = value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| Error::InvalidData {
                        name: "config.json:num_labels".into(),
                        reason: format!("{value} is no label count"),
                    })?;
                ("config.json:num_labels".into(), count)
            }
            _ => match config.get("id2label") {
                Some(value) if !value.is_null() => {
                    let count = value.as_object().map(serde_json::Map::len).ok_or_else(|| {
                        Error::InvalidData {
                            name: "config.json:id2label".into(),
                            reason: format!("{value} is no label map"),
                        }
                    })?;
                    ("config.json:id2label".into(), count)
                }
                _ => ("config.json:num_labels".into(), 2),
            },
        },
    };
    checked_labels(&name, count)
}

/// What a root describes itself by: [`Spec`], or [`ClassifierSpec`] for one with a score head.
trait Describe: Clone {
    /// The description of the model `spec` that `source`, whose weights lie under `scope`, holds.
    fn describe(spec: Spec, source: View<'_>, scope: &str) -> Result<Self, Error>;

    /// The description once `updates` replaced weights: this one unless they hold a score head.
    fn replaced(&self, updates: View<'_>, scope: &str) -> Result<Self, Error>;
}

impl Describe for Spec {
    fn describe(spec: Spec, _: View<'_>, _: &str) -> Result<Self, Error> {
        Ok(spec)
    }

    fn replaced(&self, _: View<'_>, _: &str) -> Result<Self, Error> {
        Ok(self.clone())
    }
}

impl Describe for ClassifierSpec {
    fn describe(spec: Spec, source: View<'_>, scope: &str) -> Result<Self, Error> {
        let Spec {
            architecture,
            size,
            precision,
            kv_cache,
            chips,
            window,
            rows,
            prompt_slots,
            cache,
            adapters,
        } = spec;
        Ok(Self {
            architecture,
            size,
            precision,
            kv_cache,
            chips,
            window,
            rows,
            prompt_slots,
            cache,
            adapters,
            num_labels: labels(source, scope)?,
        })
    }

    fn replaced(&self, updates: View<'_>, scope: &str) -> Result<Self, Error> {
        let num_labels = match score_labels(updates, scope)? {
            Some((name, count)) => checked_labels(&name, count)?,
            None => self.num_labels,
        };
        Ok(Self {
            num_labels,
            ..self.clone()
        })
    }
}

/// The implementation that serves a checkpoint, its weights in memory `Space`. Each public root wraps
/// one whose calls return that root's [`Output`].
struct Served<Space, S> {
    scope: &'static str,
    spec: S,
    backend: Box<dyn ErasedDecoder>,
    _memory: PhantomData<Space>,
}

impl<S: Describe> Served<host::Storage, S> {
    /// The implementation `checkpoint`'s config and `options` select, refused unless its calls
    /// return `expected`; reads no weights and requires no device.
    fn new(checkpoint: &Checkpoint, options: Options, expected: Output) -> Result<Self, Error> {
        let asked = options.chips.map(registry::non_zero_chips).transpose()?;
        let named = options
            .architecture
            .as_deref()
            .map(registry::listed_architecture)
            .transpose()?;
        checkpoint::read_quantized(checkpoint.view(), options.quantization, |source| {
            let (architecture, implementations) = registry::resolve_architecture(source, named)?;
            let precision = checkpoint::precision(source, false)?;
            let (implementation, scope) =
                Implementation::choose_decoder(architecture, implementations, source)?;
            let chips = implementation.chips();
            if asked.is_some_and(|asked| asked.get() != chips) {
                return Err(Error::Unsupported {
                    name: "chips".into(),
                    reason: match chips {
                        1 => "the implementation runs on one chip".into(),
                        chips => format!("the implementation runs on {chips} chips"),
                    },
                });
            }
            let kv_cache = implementation.kv_cache();
            if options.kv_cache.is_some_and(|dtype| dtype != kv_cache) {
                return Err(Error::Unsupported {
                    name: "kv_cache".into(),
                    reason: format!("the implementation caches keys and values in {kv_cache}"),
                });
            }
            if options.layers.is_some() {
                return Err(Error::Unsupported {
                    name: "layers".into(),
                    reason: "every implementation loads whole".into(),
                });
            }
            if options.adapters && implementation.adapters() == 0 {
                return Err(Error::Unsupported {
                    name: "adapters".into(),
                    reason: format!(
                        "the {architecture} {} implementation takes no adapter",
                        implementation.size()
                    ),
                });
            }
            let backend = implementation.serve_decoder(
                options.tiling,
                options.adapters,
                checkpoint.clone(),
                scope,
                options.quantization,
            );
            if backend.output() != expected {
                let served = match expected {
                    Output::Tokens => "a causal language model",
                    Output::Hidden => "hidden states",
                    Output::Scores => "a sequence classifier",
                };
                return Err(Error::Unsupported {
                    name: "kind".into(),
                    reason: format!("checkpoint does not serve {served}"),
                });
            }
            let Limits {
                window,
                rows,
                prompt_slots,
                cache,
                adapters,
            } = backend.limits();
            let spec = Spec {
                architecture,
                size: implementation.size(),
                precision,
                kv_cache,
                chips,
                window,
                rows,
                prompt_slots,
                cache,
                adapters,
            };
            Ok(Self {
                scope,
                spec: S::describe(spec, source, scope)?,
                backend,
                _memory: PhantomData,
            })
        })
    }

    fn to_host(&self) -> Result<Served<host::Dram, S>, Error> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    fn to_device(&self, device: &mut Device) -> Result<Served<device::Dram, S>, Error> {
        Ok(self.with_backend(self.backend.to_device(device)?))
    }
}

impl<Space, S: Describe> Served<Space, S> {
    fn with_backend<N>(&self, backend: Box<dyn ErasedDecoder>) -> Served<N, S> {
        Served {
            scope: self.scope,
            spec: self.spec.clone(),
            backend,
            _memory: PhantomData,
        }
    }
}

impl<S: Describe> Served<host::Dram, S> {
    fn to_device(&self, device: &mut Device) -> Result<Served<device::Dram, S>, Error> {
        Ok(self.with_backend(self.backend.to_device(device)?))
    }

    fn replace(&self, updates: View<'_>) -> Result<Self, Error> {
        let spec = self.spec.replaced(updates, self.scope)?;
        let mut next = self.with_backend(self.backend.replace(None, updates)?);
        next.spec = spec;
        Ok(next)
    }

    fn overwrite(&mut self, updates: View<'_>) -> Result<(), Error> {
        let spec = self.spec.replaced(updates, self.scope)?;
        self.backend.overwrite(None, updates)?;
        self.spec = spec;
        Ok(())
    }
}

impl<S: Describe> Served<device::Dram, S> {
    fn to_host(&self, device: &mut Device) -> Result<Served<host::Dram, S>, Error> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    fn replace(&self, device: &mut Device, updates: View<'_>) -> Result<Self, Error> {
        let spec = self.spec.replaced(updates, self.scope)?;
        let mut next = self.with_backend(self.backend.replace(Some(device), updates)?);
        next.spec = spec;
        Ok(next)
    }

    fn overwrite(&mut self, device: &mut Device, updates: View<'_>) -> Result<(), Error> {
        let spec = self.spec.replaced(updates, self.scope)?;
        self.backend.overwrite(Some(device), updates)?;
        self.spec = spec;
        Ok(())
    }
}

/// A root of the decoder family, which a call launches once: of the size `Size`, writing
/// each selected row's output in order, its projections running with the adapters `Adapting` gives.
pub(crate) trait Root: Send + Sync {
    type Size: 'static;
    /// The element type of a row's output.
    type Scalar: Scalar;
    /// The elements of one row's output.
    type Row: M;
    /// The rows a launch may select, each of `Row` elements.
    type Selected: M;
    type Adapting: Adapting<Self::Size>;

    /// What a call returns of each kept row.
    const OUTPUT: Output;
    /// Chips a call's launch runs on.
    const CHIPS: usize;
    /// The element type of the cached keys and values.
    const CACHE: Dtype = Dtype::Bf16;
    /// Adapters a call runs at most.
    const ADAPTERS: usize = <Self::Adapting as Adapting<Self::Size>>::ADAPTERS;

    /// What a call may hold, its rows' attention tiled as `tiling` says.
    fn limits(tiling: Tiling) -> Limits;

    /// Launches the call `batch` packs on `caches`, one for each spec of the limits, its rows' attention tiled as `tiling`
    /// says, returning the kept rows once the device accepted it.
    fn call(
        &self,
        device: &mut Device,
        caches: &[&Cache],
        batch: Packed<'_, Tree<Self>>,
        tiling: Tiling,
    ) -> impl Future<Output = Result<Rows<Self::Scalar, Self::Row>, Error>> + Send;
}

/// The loaded adapter tree a call of the root `R` runs its rows with.
type Tree<R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::Adapter;

/// What each layer's projections of the root `R` run with in a call of adapters.
type Held<'t, R> = <<R as Root>::Adapting as Applying<<R as Root>::Size>>::States<'t>;

/// The outputs a launch of the root `R` writes, one for each row it may select.
type Place<R> = HbmTensor<<R as Root>::Scalar, Chip, <R as Root>::Selected>;

/// A slot `L` for each layer of the size `S`.
type Slots<S, L> = <S as Geometry>::Layers<L>;

/// A launch's arguments: its input, and its state of layer slots `L` and outputs `O`.
type Args<'i, 'a, 's, 'b, S, L, O> = (
    &'i mut decoder::Input<'a, S>,
    decoder::State<'s, S, decoder::Stack<'b, Slots<S, L>>, O>,
);

/// The items of a [`Root`] that its launch gives; each impl proves the launch's bounds itself.
macro_rules! launches {
    () => {
        const CHIPS: usize = <Self as Module<
            Args<'_, '_, '_, '_, Self::Size, decoder::Layer, Place<Self>>,
        >>::TOPOLOGY
            .chips as usize;

        fn limits(tiling: Tiling) -> Limits {
            limits::<Self::Size>(Self::ADAPTERS, tiling)
        }

        fn call(
            &self,
            device: &mut Device,
            caches: &[&Cache],
            batch: Packed<'_, Tree<Self>>,
            tiling: Tiling,
        ) -> impl Future<Output = Result<Rows<Self::Scalar, Self::Row>, Error>> + Send {
            run(self, device, caches, batch, tiling)
        }
    };
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Applying<S>> Root
    for ForCausalLM<S, decoder::Over<S, B, P>, LmHead<S, Hbm>, P>
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<S, decoder::Layer<P::States<'t>>>:
        TryFrom<Vec<decoder::Layer<P::States<'t>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Tokens<S>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self: Module<
            Args<'i, 'a, 's, 'b, S, decoder::Layer<P::States<'t>>, decoder::Tokens<S>>,
            Output = (),
        >,
{
    type Size = S;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }];
    type Adapting = P;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// The causal model over its size's own schedule is that model to a caller.
impl<R: Root<Size: Geometry + Decode>> Root for furiosa_opt_kernels::Optimized<R>
where
    R::Adapting: Applying<R::Size>,
    Self: DeviceSend + Send + Sync,
    Slots<R::Size, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<R::Size, decoder::Layer<Held<'t, R>>>:
        TryFrom<Vec<decoder::Layer<Held<'t, R>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer, Place<R>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer<Held<'t, R>>, Place<R>>, Output = ()>,
{
    type Size = R::Size;
    type Scalar = R::Scalar;
    type Row = R::Row;
    type Selected = R::Selected;
    type Adapting = R::Adapting;
    const OUTPUT: Output = R::OUTPUT;
    launches!();
}

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Applying<S>> Root for decoder::Over<S, B, P>
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<S, decoder::Layer<P::States<'t>>>:
        TryFrom<Vec<decoder::Layer<P::States<'t>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Values<S>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> Self: Module<
            Args<'i, 'a, 's, 'b, S, decoder::Layer<P::States<'t>>, decoder::Values<S>>,
            Output = (),
        >,
{
    type Size = S;
    type Scalar = bf16;
    type Row = m![{ Symbol<<S as Geometry>::Hidden> }];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }, { Symbol<<S as Geometry>::Hidden> }];
    type Adapting = P;
    const OUTPUT: Output = Output::Hidden;
    launches!();
}

/// The sequence classifier writes the selected rows' scores, label columns first; it runs no
/// adapter.
impl<S: Geometry + Decode + 'static, B, P> Root
    for ForSequenceClassification<
        S,
        decoder::Over<S, B, P>,
        LanguageClassifier<<S as Geometry>::Hidden>,
        P,
    >
where
    Self: DeviceSend + Send + Sync,
    Slots<S, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> Self:
        Module<Args<'i, 'a, 's, 'b, S, decoder::Layer, decoder::Scores<S>>, Output = ()>,
{
    type Size = S;
    type Scalar = f32;
    type Row = m![{ Symbol<Columns> }];
    type Selected = m![{ Symbol<decoder::Capacity<S>> }, { Symbol<Columns> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Scores;
    launches!();
}

/// Block-scaled FP8 Qwen3-8B writes the selected rows' tokens; it runs no adapter.
impl Root for fp8::ForCausalLM {
    type Size = Size8B;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<Size8B>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// NVFP4 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl Root for llama::nvfp4::ForCausalLM {
    type Size = llama::nvfp4::Size<"8B">;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::nvfp4::Size<"8B">>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// FP8 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl Root for llama::fp8::ForCausalLM {
    type Size = llama::fp8::Size<"8B">;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::fp8::Size<"8B">>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

type Size8B = furiosa_opt_kernels::models::decoder::qwen3::Size<"8B">;

/// The adapters a call of a root of the size `S` may run its rows with: LoRA terms of every dense
/// BF16 projection, or none.
pub(crate) trait Adapting<S: 'static> {
    /// An adapter: a PEFT checkpoint loaded as the root's adapter tree, or `Infallible`.
    type Adapter: Send + Sync + 'static;
    /// Adapters a call runs at most.
    const ADAPTERS: usize;

    /// Open `checkpoint` in `host::Storage` as a memory-typed adapter without opening a device.
    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error>;
}

/// The states a launch of the size `S` runs its adapters with.
pub(crate) trait Applying<S: Geometry + Decode + 'static>: Adapting<S> {
    /// Each layer's projections' states in a call that runs [`SLOTS`] adapters.
    type States<'t>: States;

    /// Layer `layer`'s states with the call's adapters `held` and their `selections`.
    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t>;
}

/// Dense BF16 projections add each adapter's update of the rows it selects.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::Affine
where
    decoder::Adapter<S, Hbm>: Transfer<In<Hbm> = decoder::Adapter<S, Hbm>> + Send + Sync + 'static,
    <decoder::Adapter<S, Hbm> as Transfer>::In<Lazy>: Load,
    <decoder::Adapter<S, Hbm> as Transfer>::In<Staged>: Send + Sync + 'static,
    <S as Geometry>::Layers<decoder::Terms<S, Hbm>>: AsRef<[decoder::Terms<S, Hbm>]>,
{
    type Adapter = decoder::Adapter<S, Hbm>;
    const ADAPTERS: usize = SLOTS;

    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        Adapter::<host::Storage>::stored::<decoder::Adapter<S, Hbm>>(checkpoint)
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for form::Affine
where
    Self: Adapting<S, Adapter = decoder::Adapter<S, Hbm>>,
    <S as Geometry>::Layers<decoder::Terms<S, Hbm>>: AsRef<[decoder::Terms<S, Hbm>]>,
{
    type States<'t> = decoder::Adapted<'t, S, SLOTS>;

    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        decoder::adapted(held, layer, selections)
    }
}

/// Channel-scaled projections add no update: their roots run no adapter.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::ChannelScaled {
    type Adapter = Infallible;
    const ADAPTERS: usize = 0;

    fn adapter(checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        <Infallible as Adapting<S>>::adapter(checkpoint)
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for form::ChannelScaled {
    type States<'t> = ();

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// A root that runs no adapter refuses a load of one; no call holds one.
impl<S: 'static> Adapting<S> for Infallible {
    type Adapter = Infallible;
    const ADAPTERS: usize = 0;

    fn adapter(_: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
        Err(Error::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }
}

impl<S: Geometry + Decode + 'static> Applying<S> for Infallible {
    type States<'t> = ();

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// Block IDs of a call of `R` rows whose every row is a request spanning the whole context of `W`
/// windows.
#[derive(Clone, Debug)]
struct Tables<R, W>(PhantomData<fn() -> (R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Tables<R, W> {
    const NAME: Ident = Ident::new("Tables");
    const SIZE: usize = R::SIZE * W::SIZE * BlockIndex::SIZE;
}

/// Packs the call's rows on the host, then launches `root` once over one view of every layer's
/// blocks; a call that runs adapters passes each layer's projections their terms and selections.
fn run<R>(
    root: &R,
    device: &mut Device,
    caches: &[&Cache],
    batch: Packed<'_, Tree<R>>,
    tiling: Tiling,
) -> impl Future<Output = Result<Rows<R::Scalar, R::Row>, Error>> + Send
where
    R: Root<Size: Geometry + Decode> + DeviceSend,
    R::Adapting: Applying<R::Size>,
    Slots<R::Size, decoder::Layer>: TryFrom<Vec<decoder::Layer>> + DeviceSend,
    for<'t> Slots<R::Size, decoder::Layer<Held<'t, R>>>:
        TryFrom<Vec<decoder::Layer<Held<'t, R>>>> + DeviceSend,
    for<'i, 'a, 's, 'b> R:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer, Place<R>>, Output = ()>,
    for<'i, 'a, 's, 'b, 't> R:
        Module<Args<'i, 'a, 's, 'b, R::Size, decoder::Layer<Held<'t, R>>, Place<R>>, Output = ()>,
{
    let kept = batch.kept().len();
    // The root is captured and launched in place, never held across an await: that `Send` check
    // erases lifetimes and cannot prove the root's higher-ranked bounds.
    async move {
        let &[cache] = caches else {
            unreachable!("a packed call holds the one cache its limits list");
        };
        let mut layers = cache.lend(|layers| {
            let layers = (layers.iter())
                .map(|layer| layer.clone().into_buffer())
                .collect::<Vec<_>>();
            CacheBlocks::<KvHeads, Head>::from_buffers(layers).map_err(Error::from)
        })?;
        let layers = &mut *layers;
        let mut reads = batch.operands::<
                decoder::Capacity<R::Size>,
                <R::Size as Decode>::Reach,
                <R::Size as Decode>::Sequences,
                KvHeads,
                <R::Size as Geometry>::Groups,
                Head,
                decoder::Waves<R::Size>,
                <R::Size as Decode>::Windows,
            >(0, tiling)?;
        if let Some(binding) = batch.adapters() {
            reads.extend(binding.selections::<decoder::Capacity<R::Size>, Rank<1>>());
            reads.extend(binding.selections::<decoder::Capacity<R::Size>, Rank<2>>());
        }
        let masks = Masks::<<R::Size as Decode>::Windows>::new(device).await?;
        // Staged last, so nothing of the size's axes is held across an await.
        let (staged, views) = batch
                .stage::<
                    decoder::Capacity<R::Size>,
                    Tables<decoder::Capacity<R::Size>, <R::Size as Decode>::Windows>,
                    Chip,
                >(device, &reads, 0)
                .await?;
        let mut views = views.into_iter();
        let mut next = || -> io::Result<_> {
            Ok((views.next()).unwrap_or_else(|| unreachable!("a view for each read array")))
        };
        let operands: decoder::Operands<R::Size> = key_value::Operands {
            batch: key_value::Batch {
                positions: alias(&next()?, ..)?,
                slot: alias(&next()?, ..)?,
            },
            work: decoder::Work::<R::Size>::bind(&mut next, &masks)?,
            selected: Selected {
                live: alias(&next()?, ..)?,
                rows: alias(&next()?, ..)?,
            },
            slots: PhantomData,
        };
        let tokens: decoder::Ids<R::Size> = alias(&staged.tokens, ..)?;
        let mut input: decoder::Input<'_, R::Size> =
            LanguageInput::new(tokens, staged.count, &operands);
        let place = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
        let place = match batch.adapters() {
            None => {
                let slots = (0..<R::Size as Geometry>::LAYERS)
                    .map(|_| <decoder::Layer>::default())
                    .collect();
                submit(device, root, &mut input, (layers, slots), place)?
            }
            Some(binding) => {
                let selections = (
                    adapters::selected::<decoder::Capacity<R::Size>, Rank<1>>(&mut next)?,
                    adapters::selected::<decoder::Capacity<R::Size>, Rank<2>>(&mut next)?,
                );
                let held = binding.held();
                let slots = (0..<R::Size as Geometry>::LAYERS)
                    .map(|at| -> decoder::Layer<Held<'_, R>> {
                        let states =
                            <R::Adapting as Applying<R::Size>>::states(held, at, &selections);
                        (Default::default(), states)
                    })
                    .collect();
                submit(device, root, &mut input, (layers, slots), place)?
            }
        };
        Rows::new(&place.into_buffer(), 0..kept)
    }
}

/// What a launch of the size `S` holds, its rows tiled as `tiling` says: the context its size is
/// compiled for, one paged cache of every layer's blocks, `adapters` adapters, and the launch's
/// rows; a fixed tiling attends every row as a work item, so it holds the size's call rows, which
/// its items hold over the whole context.
fn limits<S: Geometry + Decode + 'static>(adapters: usize, tiling: Tiling) -> Limits {
    let rows = match tiling {
        Tiling::Fixed => S::Rows::SIZE,
        Tiling::Adaptive => decoder::Capacity::<S>::SIZE,
    };
    Limits {
        window: decoder::Positions::<S>::SIZE,
        rows,
        prompt_slots: match tiling {
            Tiling::Adaptive => Some(S::Sequences::SIZE),
            Tiling::Fixed => None,
        },
        cache: vec![cache::Spec::Paged {
            layers: (0..S::LAYERS).collect(),
            block_size: Block::SIZE,
            block_bytes: CacheBlocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
            window: cache::Window::Full,
        }],
        adapters: (adapters > 0).then_some(AdapterLimits {
            slots: adapters,
            rank: RANK,
        }),
    }
}

/// One launch of `root` over a call's `input`, its layers' cache `blocks` and their `slots`,
/// writing the selected rows' outputs into `place`, which it returns once the device accepted the
/// launch.
fn submit<'i, 'a, 'b, R, L>(
    device: &mut Device,
    root: &R,
    input: &'i mut decoder::Input<'a, R::Size>,
    (blocks, slots): (&'b mut CacheBlocks<KvHeads, Head>, Vec<L>),
    place: Place<R>,
) -> Result<Place<R>, Error>
where
    R: Root<Size: Geometry + Decode> + DeviceSend,
    R::Adapting: Applying<R::Size>,
    Slots<R::Size, L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<Args<'i, 'a, 's, 'b, R::Size, L, Place<R>>, Output = ()>,
{
    let slots: Slots<R::Size, L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(Error::device("decoder"))?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: decoder::State<'_, R::Size, _, Place<R>> = &mut places;
    launch(forward, (&mut *device, root, (input, state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(Error::device("decoder"))?;
    Ok(places.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::decoder::qwen3;
    use furiosa_opt_std::prelude::Topology;

    /// The adapters a call of a dense BF16 decoder may run.
    const ADAPTED: Option<AdapterLimits> = Some(AdapterLimits {
        slots: SLOTS,
        rank: RANK,
    });

    /// A launch of Qwen3-4B admits and packs a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_pack_the_compiled_context() -> Result<(), Error> {
        type S = qwen3::Size<"4B">;
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        // A sequence of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let sequence = |rows: usize, end: usize, first: usize| -> Sequence {
            let cached = end - rows;
            let blocks = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            Sequence {
                len: NonZeroUsize::new(rows).unwrap(),
                past: cached,
                cache: vec![cache::Table::Paged(blocks)],
                mask: Mask::Causal,
                keep: Keep::Last,
                adapter: None,
            }
        };
        for tiling in [Tiling::Adaptive, Tiling::Fixed] {
            let limits = limits::<S>(0, tiling);
            let context = limits.window;
            assert!(context > 40960, "{tiling:?}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits.rows.min(<S as Decode>::Rows::SIZE);
            let cache = Cache::new(&device, &limits.cache[0], 2 + rows)?;
            let mut sequences = vec![sequence(rows / 2, context, 0)];
            for row in 0..rows / 2 {
                sequences.push(sequence(1, context, 2 + row));
            }
            let total: usize = sequences.iter().map(|s| s.len.get()).sum();
            let ids = HbmBuffer::alloc(&device, total * size_of::<i32>())
                .map_err(Error::device("decoder"))?;
            let input = Input::Ids(Tensor::<device::Dram>::new(
                &device,
                ids,
                vec![total],
                Dtype::I32,
            )?);
            let batch = Batch::new(input, Position::Sequential, sequences)?;
            let packed = Packed::<Infallible>::new(&batch, &limits, &[&cache])?;
            packed.operands::<
                decoder::Capacity<S>,
                <S as Decode>::Reach,
                <S as Decode>::Sequences,
                KvHeads,
                <S as Geometry>::Groups,
                Head,
                decoder::Waves<S>,
                <S as Decode>::Windows,
            >(0, tiling)?;
        }
        Ok(())
    }

    /// A stateless decoder resolves its implementation, precision, limits, and option refusals
    /// from config alone without opening a device.
    #[test]
    fn constructs_stateless_decoder_without_a_device() {
        let checkpoint = Checkpoint {
            configs: [(
                "config.json".into(),
                serde_json::json!({
                    "architectures": ["Qwen3ForCausalLM"],
                    "hidden_size": 1024,
                    "intermediate_size": 3072,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 151936,
                    "rms_norm_eps": 1e-6,
                    "max_position_embeddings": 40960,
                    "rope_scaling": null,
                    "rope_theta": 1000000,
                    "tie_word_embeddings": true,
                    "use_sliding_window": false,
                    "attention_bias": false,
                }),
            )]
            .into(),
            ..Default::default()
        };

        let decoder = CausalLM::<host::Storage>::new(&checkpoint, Options::new()).unwrap();
        assert_eq!(decoder.spec().architecture, "Qwen3ForCausalLM");
        assert_eq!(decoder.spec().size, "0.6B");
        assert_eq!(decoder.spec().precision, Dtype::Bf16);
        assert_eq!(decoder.spec().kv_cache, Dtype::Bf16);
        assert_eq!(decoder.spec().chips, 1);
        assert_eq!(decoder.spec().adapters, ADAPTED);
        let [cache] = decoder.spec().cache.as_slice() else {
            panic!("a dense decoder lists one cache");
        };
        assert!(matches!(cache, cache::Spec::Paged { .. }));
        assert!(cache.layers().iter().copied().eq(0..28));

        let peft = Checkpoint {
            configs: [(
                "adapter_config.json".into(),
                serde_json::json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(decoder.adapter(&peft).is_ok());

        let quantized = CausalLM::<host::Storage>::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(quantized.spec().precision, Dtype::F8E4M3);
        assert_eq!(quantized.spec().adapters, None);
        assert!(matches!(
            quantized.adapter(&peft),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));

        assert!(matches!(
            CausalLM::<host::Storage>::new(&checkpoint, Options::new().chips(0)),
            Err(Error::InvalidInput(reason)) if reason.starts_with("chips: ")
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(&checkpoint, Options::new().chips(2)),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(
                &checkpoint,
                Options::new().kv_cache(Dtype::F8E4M3)
            ),
            Err(Error::Unsupported { name, .. }) if name == "kv_cache"
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(&checkpoint, Options::new().layers(0..4)),
            Err(Error::Unsupported { name, .. }) if name == "layers"
        ));
        assert!(matches!(
            CausalLM::<host::Storage>::new(
                &checkpoint,
                Options::new()
                    .quantization(Quantization::Fp8PerChannel)
                    .adapters()
            ),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));
    }

    /// A root's `spec` reports the compiled topology and the adapters each tiling serves.
    #[test]
    fn reports_decoder_spec() {
        let checkpoint = Checkpoint {
            configs: [(
                "config.json".into(),
                serde_json::json!({
                    "architectures": ["Qwen3ForCausalLM"],
                    "hidden_size": 1024,
                    "intermediate_size": 3072,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 151936,
                    "rms_norm_eps": 1e-6,
                    "max_position_embeddings": 40960,
                    "rope_scaling": null,
                    "rope_theta": 1000000,
                    "tie_word_embeddings": true,
                    "use_sliding_window": false,
                    "attention_bias": false,
                }),
            )]
            .into(),
            ..Default::default()
        };

        let decoder = CausalLM::<host::Storage>::new(&checkpoint, Options::new()).unwrap();
        let spec = decoder.spec();
        assert_eq!(spec.chips, 1);
        assert_eq!(spec.adapters, ADAPTED);
        assert!(spec.prompt_slots.is_some());

        let fixed = CausalLM::<host::Storage>::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(fixed.spec().adapters, None);
        assert_eq!(fixed.spec().prompt_slots, None);
    }

    /// A delta whose label count no head compiles is refused before any resident weight changes.
    #[test]
    fn refuses_a_bad_label_count_before_overwriting() {
        struct Untouched;

        impl ErasedDecoder for Untouched {
            fn limits(&self) -> Limits {
                limits::<Size8B>(0, Tiling::Adaptive)
            }

            fn output(&self) -> Output {
                Output::Scores
            }

            fn adapter(&self, _: &Checkpoint) -> Result<Adapter<host::Storage>, Error> {
                unreachable!("no adapter is opened")
            }

            fn to_host(&self, _: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is staged")
            }

            fn to_device(&self, _: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is loaded")
            }

            fn replace(
                &self,
                _: Option<&mut Device>,
                _: View<'_>,
            ) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is replaced")
            }

            fn overwrite(&mut self, _: Option<&mut Device>, _: View<'_>) -> Result<(), Error> {
                panic!("the refused delta reached the resident weights")
            }

            fn forward<'a>(
                &'a self,
                _: &'a mut Device,
                _: &'a [&'a Cache],
                _: &'a Batch,
            ) -> Pin<Box<dyn Future<Output = Result<Tensor, Error>> + Send + 'a>> {
                unreachable!("no call is launched")
            }
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let mut decoder = Served::<device::Dram, ClassifierSpec> {
            scope: "",
            spec: ClassifierSpec {
                architecture: "Qwen3ForSequenceClassification",
                size: "8B",
                precision: Dtype::Bf16,
                kv_cache: Dtype::Bf16,
                chips: 1,
                window: 64,
                rows: 16,
                prompt_slots: None,
                cache: Vec::new(),
                adapters: None,
                num_labels: 2,
            },
            backend: Box::new(Untouched),
            _memory: PhantomData,
        };
        let labels = COLUMNS + 1;
        let score =
            Tensor::<host::Storage>::from_bytes(vec![0; labels * 2], vec![labels, 1], Dtype::Bf16)
                .unwrap();
        let updates = std::collections::BTreeMap::from([("score.weight".to_owned(), score)]);
        assert!(matches!(
            decoder.overwrite(&mut device, View::from_tensors(&updates)),
            Err(Error::Unsupported { name, .. }) if name == "score.weight"
        ));
        assert_eq!(decoder.spec.num_labels, 2);
    }

    axes![Width = 8];
    type Weight = HbmTensor<f32, Chip, m![Width]>;

    /// A decoder of one weight, which no test calls.
    impl Root for Weight {
        type Size = Size8B;
        type Scalar = i32;
        type Row = m![1];
        type Selected = m![1];
        type Adapting = Infallible;
        const OUTPUT: Output = Output::Tokens;
        const CHIPS: usize = 1;

        fn limits(tiling: Tiling) -> Limits {
            limits::<Size8B>(0, tiling)
        }

        async fn call(
            &self,
            _: &mut Device,
            _: &[&Cache],
            _: Packed<'_, Infallible>,
            _: Tiling,
        ) -> Result<Rows<i32, m![1]>, Error> {
            unreachable!("no call is launched")
        }
    }

    /// A delta refused before any transfer leaves the HBM weights readable and writable, from
    /// tensors of either host memory.
    #[test]
    fn a_refused_delta_does_not_poison_hbm_weights() -> Result<(), Error> {
        let checkpoint = |tensors: &[(&str, usize)]| {
            let tensors = tensors.iter().map(|&(name, len)| {
                let bytes = vec![0; len * size_of::<f32>()];
                let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![len], Dtype::F32)?;
                Ok((name.to_owned(), stored))
            });
            Ok::<_, Error>(Checkpoint {
                tensors: tensors.collect::<Result<_, Error>>()?,
                ..Default::default()
            })
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = checkpoint(&[("weight", Width::SIZE)])?;
        let mut decoder = serve::<Weight>(Tiling::Adaptive, valid.clone(), "weight", None)
            .to_device(&mut device)?;

        let misshapen = checkpoint(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), misshapen.view()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        decoder.to_host(Some(&mut device))?;

        let unread = checkpoint(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), unread.view()),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        decoder.to_host(Some(&mut device))?;

        decoder.overwrite(Some(&mut device), valid.view())?;
        let staged = valid.tensors.iter();
        let staged = staged
            .map(|(name, stored)| Ok((name.clone(), stored.to_host()?)))
            .collect::<Result<std::collections::BTreeMap<_, _>, Error>>()?;
        decoder.overwrite(Some(&mut device), View::from_tensors(&staged))
    }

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

        let adapter = Adapter::new(42u32);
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
                .of::<u32>()?,
            42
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
        let hbm_ids = host_ids.to_device(&mut device).await?;
        let a1 = Adapter::new(1u32);
        let a2 = Adapter::new(2u32);
        let a3 = Adapter::new(3u32);
        let seq = |len: usize, block: u32, adapter: Option<Adapter>| Sequence {
            len: NonZeroUsize::new(len).unwrap(),
            past: 0,
            cache: vec![cache::Table::Paged(vec![block])],
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter,
        };

        let shared = Batch::new(
            Input::Ids(hbm_ids.clone()),
            Position::Sequential,
            vec![
                seq(2, 0, Some(a1.clone())),
                seq(1, 1, Some(a2.clone())),
                seq(3, 2, Some(a1.clone())),
            ],
        )?;
        let packed = Packed::<u32>::new(&shared, &limits, &[&cache])?;
        assert_eq!(packed.adapters().unwrap().held(), [&1u32, &2u32]);
        assert_eq!(packed.kept(), [2, 0, 5]);

        let too_many = Batch::new(
            Input::Ids(hbm_ids),
            Position::Sequential,
            vec![
                seq(2, 0, Some(a1)),
                seq(2, 1, Some(a2)),
                seq(2, 2, Some(a3)),
            ],
        )?;
        let error = Packed::<u32>::new(&too_many, &limits, &[&cache])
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
        let hbm = |shape, dtype| Tensor::<device::Dram>::empty(&device, shape, dtype);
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
        let ids = Input::Ids(hbm(vec![2], Dtype::I32)?);
        let embeddings = Input::Embeddings(hbm(vec![2, 16], Dtype::Bf16)?);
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
