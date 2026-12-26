//! Serve a decoder: each request appends tokens to one sequence in the cache, and a call of several
//! requests returns the rows they keep once the device accepted its launches.
//!
//! - Row `i` of a request is position `p = cached + i`; it writes slot `rows[0][p / B] * B + p % B`
//!   of the paged cache group and attends to `p + 1` positions, where `B` is the group's block of
//!   tokens.
//! - `Plan::new` validates a call's requests and plans its operands, and nothing else validates
//!   them; a request the decoder cannot serve is refused there as unsupported.
//! - A call borrows the views its decoder keeps of the `Cache`; it reads no token ID on the host.
//! - `Decoder<Storage>` validates a checkpoint's config and `Options` without a device; `to_host`
//!   stages kernel-layout weights in host memory as `Decoder<Host>`, and `to_hbm` loads weights
//!   into HBM as `Decoder<Hbm>`, which runs calls against those weights.
//! - A call may run its requests with LoRA adapters: each `Sequence` carries an optional `Adapter`,
//!   and `Plan::new` deduplicates shared adapters into the call's adapter slots.
//! - A `Root` of the decoder family's catalog is a decoder of one launch a call: the host plans
//!   the rows' positions, cache slots, attention work and selected rows, and the launch writes the
//!   selected rows' outputs in kept order.

mod adapters;
mod batch;
pub mod cache;
mod kinds;

pub use crate::checkpoint::Quantization;
pub use adapters::{Adapter, Loader, SLOTS};
pub use cache::{Cache, Group, Kind, Pool, Spec};
pub use furiosa_opt_kernels::models::decoder::{RANK, Tiling};
pub use kinds::{CausalLM, Classifier};

use adapters::Binding;
pub(crate) use batch::{Plan, Rows};

use crate::Error;
use crate::checkpoint::{self, Checkpoint, Load, Transfer};
use crate::model::{HbmWeights, forward};
use crate::registry::{self, ErasedDecoder, Implementation};
use crate::tensor::{Delta, Dtype, Host, Lazy, Staged, Storage, Tensor, alias, dtype};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::catalog::Geometry;
use furiosa_opt_kernels::models::decoder::qwen3::{LmHead, fp8};
use furiosa_opt_kernels::models::decoder::{
    self, Decode, ForCausalLM, ForSequenceClassification, Head, KvHeads, form, llama,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::modules::language::{
    Classifier as LanguageClassifier, Input as LanguageInput, Selected,
};
use furiosa_opt_kernels::modules::lora::{Rank, States};
use furiosa_opt_kernels::ops::attention::full::paged::chunks::Masks;
use furiosa_opt_kernels::ops::index::table::BlockIndex;
use furiosa_opt_kernels::ops::linear::affine::{COLUMNS, Columns};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::pin::Pin;

/// The appended rows a call returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Keep {
    /// None of them.
    None,
    /// The last one.
    Last,
    /// All of them, in position order.
    All,
    /// Rows `a..b` of them, in position order.
    Range(usize, usize),
}

/// What one call of a decoder may hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Positions a request reaches at most: the context the decoder attends.
    pub window: usize,
    /// Rows of a call, across its requests.
    pub rows: usize,
    /// Multi-row requests per call when adaptive tiling uses separate prompt slots.
    pub prompt_slots: Option<usize>,
    /// The cache the calls read.
    pub cache: Spec,
    /// Adapters a call runs at most; none for a decoder whose projections take no adapter terms.
    pub adapters: usize,
}

/// What a call returns of each kept row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    /// Its greedy token ID.
    Tokens,
    /// Its hidden values.
    Hidden,
    /// Its scores.
    Scores,
}

/// Capabilities and compiled limits of a [`Decoder`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub architecture: &'static str,
    pub size: &'static str,
    pub precision: Dtype,
    pub kv_cache: Dtype,
    pub chips: usize,
    pub tiling: Tiling,
    pub limits: Limits,
    pub output: Output,
    /// The score head's label count, or `None` without a score head.
    pub num_labels: Option<usize>,
}

/// Embedding rows (2D BF16 `[count, hidden]`) or token IDs (1D I32 `[count]`) overriding appended
/// batch rows starting at `offset`.
#[derive(Clone, Debug)]
pub struct Override {
    pub offset: usize,
    pub rows: Tensor<Hbm>,
}

/// Flat batch input: token IDs, token IDs with multimodal overrides, or raw embeddings.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Input {
    Ids(Tensor<Hbm>),
    Mixed {
        ids: Tensor<Hbm>,
        overrides: Vec<Override>,
    },
    Embeds(Tensor<Hbm>),
}

/// Flat position specification across a batch's appended tokens.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Position {
    #[default]
    Sequential,
    Explicit(Tensor<Hbm>),
}

/// Attention visibility mask for a sequence's appended rows.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub enum Mask {
    #[default]
    Causal,
    Full,
    Spans(Vec<Range<usize>>),
    Custom(Tensor<Hbm>),
}

/// Cached sequence history: previously written token count and per-group cache slots.
#[derive(Clone, Debug)]
pub struct History {
    pub tokens: usize,
    pub groups: Vec<cache::Slot>,
}

/// One sequence's slice of a flat [`Batch`].
#[derive(Clone, Debug)]
pub struct Sequence {
    pub len: usize,
    pub history: History,
    pub mask: Mask,
    pub keep: Keep,
    pub adapter: Option<Adapter>,
}

/// Flat call batch pairing shared input and positions with per-sequence metadata.
#[derive(Clone, Debug)]
pub struct Batch {
    pub input: Input,
    pub position: Position,
    pub sequences: Vec<Sequence>,
}

/// Rows of `T` elements as a tensor of `T`'s dtype; refuses a scalar no dtype stores.
impl<T: Scalar, Row: M> TryFrom<Rows<T, Row>> for Tensor<Hbm> {
    type Error = Error;

    fn try_from(rows: Rows<T, Row>) -> Result<Self, Error> {
        let shape = match Row::SIZE {
            1 => vec![rows.len()],
            width => vec![rows.len(), width],
        };
        Tensor::<Hbm>::new(rows.into_buffer(), shape, dtype::<T>()?)
    }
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
        limits::<D::Size>(D::ADAPTERS, self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        (D::ADAPTERS > 0).then_some(<D::Adapting as Adapting<D::Size>>::load_adapter)
    }

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        <D::Adapting as Adapting<D::Size>>::open_adapter(checkpoint)
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match (&self.state, device) {
            (DecoderState::Storage(checkpoint), None) => {
                checkpoint::read_quantized(checkpoint, self.quantization, |source| {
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

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
        let decoder = match &self.state {
            DecoderState::Storage(checkpoint) => {
                checkpoint::read_quantized(checkpoint, self.quantization, |source| {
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
        delta: &Checkpoint,
    ) -> Result<Box<dyn ErasedDecoder>, Error> {
        let state = match (&self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(delta, self.quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, self.scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                DecoderState::Host(next)
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                let next = weights.replace(|decoder| {
                    checkpoint::read_quantized(delta, self.quantization, |source| {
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

    fn overwrite(&mut self, device: Option<&mut Device>, delta: &Checkpoint) -> Result<(), Error> {
        let scope = self.scope;
        let quantization = self.quantization;
        match (&mut self.state, device) {
            (DecoderState::Host(decoder), None) => {
                let next = checkpoint::read_quantized(delta, quantization, |source| {
                    let patch = checkpoint::load_delta_at::<D::In<Delta>>(source, scope)?;
                    checkpoint::replace_host::<D>(decoder, &patch)
                })?;
                *decoder = next;
                Ok(())
            }
            (DecoderState::Hbm(weights), Some(device)) => {
                weights.check_exclusive()?;
                let patch = checkpoint::read_quantized(delta, quantization, |source| {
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
        cache: &'a Cache,
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = Result<Tensor<Hbm>, Error>> + Send + 'a>> {
        let DecoderState::Hbm(weights) = &self.state else {
            unreachable!("HBM memory holds loaded weights");
        };
        let tiling = self.tiling;
        Box::pin(async move {
            let decoder = weights.check()?;
            let limits = limits::<D::Size>(D::ADAPTERS, tiling);
            let plan = Plan::new(device, batch, &limits, cache)?;
            let mut blocks = cache.lend(|layers| {
                let layers = (layers.iter())
                    .map(|layer| layer.alias(..).map_err(cache::device_error))
                    .collect::<Result<Vec<_>, _>>()?;
                CacheBlocks::<KvHeads, Head>::from_buffers(layers).map_err(Error::from)
            })?;
            let rows = decoder.call(device, &mut blocks, plan, tiling).await?;
            Tensor::<Hbm>::try_from(rows)
        })
    }
}

/// Choices for building a stateless [`Decoder`]; a choice the registry refuses is reported before
/// any weight is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    chips: Option<NonZeroUsize>,
    kv_cache: Option<Dtype>,
    architecture: Option<&'static str>,
    layers: Option<Range<usize>>,
    tiling: Tiling,
    quantization: Option<Quantization>,
    adapters: bool,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected decoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, Error> {
        Ok(Self {
            chips: Some(registry::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Cache keys and values as `dtype` instead of BF16.
    pub fn kv_cache(self, dtype: Dtype) -> Self {
        Self {
            kv_cache: Some(dtype),
            ..self
        }
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, Error> {
        Ok(Self {
            architecture: Some(registry::listed_architecture(name)?),
            ..self
        })
    }

    /// Load only the layers `layers`, at their positions in the whole model.
    pub fn layers(self, layers: Range<usize>) -> Self {
        Self {
            layers: Some(layers),
            ..self
        }
    }

    /// Tile each row's attention by its own history alone (`Tiling::Fixed`).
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

fn explicit_labels(checkpoint: &Checkpoint, scope: &str) -> Result<Option<(String, usize)>, Error> {
    let config = checkpoint.config();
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
    let weight_name = match scope {
        "" => "score.weight".to_owned(),
        prefix => format!("{prefix}.score.weight"),
    };
    if let Some(weight) = checkpoint.tensor(&weight_name) {
        let &[rows, _] = weight.shape() else {
            return Err(invalid(
                &weight_name,
                format!("shape {:?}, expected 2D score weight", weight.shape()),
            ));
        };
        return Ok(Some((weight_name, rows)));
    }
    Ok(None)
}

fn score_labels(checkpoint: &Checkpoint, scope: &str) -> Result<usize, Error> {
    let config = checkpoint.config();
    let (name, count) = match explicit_labels(checkpoint, scope)? {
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

/// Decoder root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Decoder<M = Hbm> {
    scope: &'static str,
    config: Config,
    backend: Box<dyn ErasedDecoder>,
    _memory: PhantomData<M>,
}

impl<M> fmt::Debug for Decoder<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Decoder")
            .field("memory", &self._memory)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Decoder<Storage> {
    /// Select and validate a decoder implementation from `checkpoint`'s config and `options`,
    /// reading no weights and requiring no device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        checkpoint::read_quantized(checkpoint, options.quantization, |source| {
            let (architecture, implementations) =
                registry::resolve_architecture(source, options.architecture)?;
            let precision = checkpoint::precision(source, false)?;
            let (implementation, scope) =
                Implementation::choose_decoder(architecture, implementations, source)?;
            let chips = implementation.chips();
            if options.chips.is_some_and(|chosen| chosen.get() != chips) {
                return Err(Error::Unsupported {
                    name: "chips".into(),
                    reason: "every implementation runs on one chip".into(),
                });
            }
            if options.kv_cache.is_some_and(|dtype| dtype != Dtype::BF16) {
                return Err(Error::Unsupported {
                    name: "kv_cache".into(),
                    reason: "every implementation caches keys and values in BF16".into(),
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
                checkpoint.clone(),
                scope,
                options.quantization,
            );
            let output = backend.output();
            let num_labels = match output {
                Output::Scores => Some(score_labels(source, scope)?),
                Output::Tokens | Output::Hidden => None,
            };
            let config = Config {
                architecture,
                size: implementation.size(),
                precision,
                kv_cache: Dtype::BF16,
                chips,
                tiling: options.tiling,
                limits: backend.limits(),
                output,
                num_labels,
            };
            Ok(Self {
                scope,
                config,
                backend,
                _memory: PhantomData,
            })
        })
    }

    /// Stage this decoder's weights strictly from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Decoder<Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this decoder's weights strictly from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Decoder<Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }
}

impl<M> Decoder<M> {
    fn with_backend<N>(&self, backend: Box<dyn ErasedDecoder>) -> Decoder<N> {
        Decoder {
            scope: self.scope,
            config: self.config.clone(),
            backend,
            _memory: PhantomData,
        }
    }

    fn replaced_labels(&self, delta: &Checkpoint) -> Result<Option<usize>, Error> {
        let Some(current) = self.config.num_labels else {
            return Ok(None);
        };
        let Some((name, count)) = explicit_labels(delta, self.scope)? else {
            return Ok(Some(current));
        };
        checked_labels(&name, count).map(Some)
    }

    /// Capabilities and compiled limits of this decoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn adapters(&self) -> Option<adapters::Loader> {
        self.backend.adapters()
    }

    /// Open `checkpoint` in `Storage` as a memory-typed LoRA adapter for this decoder without
    /// opening a device.
    pub fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        self.backend.open_adapter(checkpoint)
    }
}

impl Decoder<Host> {
    /// Upload this decoder's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Decoder<Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }

    /// Build a new host decoder replacing leaves present in `delta` and sharing untouched leaves
    /// zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Decoder<Host>, Error> {
        let num_labels = self.replaced_labels(delta)?;
        let mut next = self.with_backend(self.backend.replace(None, delta)?);
        next.config.num_labels = num_labels;
        Ok(next)
    }

    /// Overwrite this host decoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
        let num_labels = self.replaced_labels(delta)?;
        self.backend.overwrite(None, delta)?;
        self.config.num_labels = num_labels;
        Ok(())
    }
}

impl Decoder<Hbm> {
    /// Download this decoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Decoder<Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new HBM decoder replacing leaves present in `delta` and aliasing untouched leaves
    /// zero-copy.
    pub fn replace(&self, device: &mut Device, delta: &Checkpoint) -> Result<Decoder<Hbm>, Error> {
        let num_labels = self.replaced_labels(delta)?;
        let mut next = self.with_backend(self.backend.replace(Some(device), delta)?);
        next.config.num_labels = num_labels;
        Ok(next)
    }

    /// Overwrite this HBM decoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), Error> {
        let num_labels = self.replaced_labels(delta)?;
        self.backend.overwrite(Some(device), delta)?;
        self.config.num_labels = num_labels;
        Ok(())
    }

    /// Run a flat [`Batch`] on `cache`, deduplicating adapters across sequences before launch.
    pub async fn forward(
        &self,
        device: &mut Device,
        cache: &Cache,
        batch: &Batch,
    ) -> Result<Tensor<Hbm>, Error> {
        self.backend.forward(device, cache, batch).await
    }
}

/// A root of the decoder family's catalog, which a call launches once: of the size `Size`, writing
/// each selected row's output in order, its projections running with the adapters `Adapting` gives.
pub(crate) trait Root: Send + Sync {
    type Size: Geometry + Decode + 'static;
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
    /// Adapters a call runs at most.
    const ADAPTERS: usize = <Self::Adapting as Adapting<Self::Size>>::ADAPTERS;

    /// Launches the call `batch` plans on the cache `blocks`, its rows' attention tiled as `tiling`
    /// says, returning the kept rows once the device accepted it.
    fn call(
        &self,
        device: &mut Device,
        blocks: &mut CacheBlocks<KvHeads, Head>,
        batch: Plan<'_, Tree<Self>>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Rows<Self::Scalar, Self::Row>>> + Send;
}

/// The loaded adapter tree a call of the root `R` runs its rows with.
type Tree<R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::Adapter;

/// What each layer's projections of the root `R` run with in a call of adapters.
type Held<'t, R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::States<'t>;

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

        fn call(
            &self,
            device: &mut Device,
            blocks: &mut CacheBlocks<KvHeads, Head>,
            batch: Plan<'_, Tree<Self>>,
            tiling: Tiling,
        ) -> impl Future<Output = io::Result<Rows<Self::Scalar, Self::Row>>> + Send {
            run(self, device, blocks, batch, tiling)
        }
    };
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root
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

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root for decoder::Over<S, B, P>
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
impl<P: llama::nvfp4::Mode> Root for llama::nvfp4::ForCausalLM<P>
where
    Self: DeviceSend + Send + Sync,
    for<'i, 'a, 's, 'b> Self: Module<
            Args<
                'i,
                'a,
                's,
                'b,
                llama::nvfp4::Size,
                decoder::Layer,
                decoder::Tokens<llama::nvfp4::Size>,
            >,
            Output = (),
        >,
{
    type Size = llama::nvfp4::Size;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::nvfp4::Size>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

/// FP8 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl Root for llama::fp8::ForCausalLM {
    type Size = llama::fp8::Size;
    type Scalar = i32;
    type Row = m![1];
    type Selected = m![{ Symbol<decoder::Capacity<llama::fp8::Size>> }];
    type Adapting = Infallible;
    const OUTPUT: Output = Output::Tokens;
    launches!();
}

type Size8B = furiosa_opt_kernels::models::decoder::qwen3::Size<"8B">;

/// The adapters a call of a root of the size `S` may run its rows with: LoRA terms of every dense
/// BF16 projection, or none.
pub(crate) trait Adapting<S: Geometry + Decode + 'static> {
    /// An adapter: a PEFT checkpoint loaded as the root's adapter tree, or `Infallible`.
    type Adapter: Send + Sync + 'static;
    /// Each layer's projections' states in a call that runs [`SLOTS`] adapters.
    type States<'t>: States;
    /// Adapters a call runs at most.
    const ADAPTERS: usize;

    /// Open `checkpoint` in `Storage` as a memory-typed adapter without opening a device.
    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error>;

    /// Load `checkpoint` into HBM as a memory-typed adapter supporting host/HBM transfer.
    fn load_adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Adapter<Hbm>, Error>;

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
    type States<'t> = decoder::Adapted<'t, S, SLOTS>;
    const ADAPTERS: usize = SLOTS;

    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        Adapter::<Storage>::open_typed::<decoder::Adapter<S, Hbm>>(checkpoint)
    }

    fn load_adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Adapter<Hbm>, Error> {
        let tree = adapters::load_hbm::<decoder::Adapter<S, Hbm>>(checkpoint, device)?;
        Ok(Adapter::<Hbm>::from_typed(tree))
    }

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
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        <Infallible as Adapting<S>>::open_adapter(checkpoint)
    }

    fn load_adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Adapter<Hbm>, Error> {
        <Infallible as Adapting<S>>::load_adapter(checkpoint, device)
    }

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t decoder::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// A root that runs no adapter refuses a load of one; no call holds one.
impl<S: Geometry + Decode + 'static> Adapting<S> for Infallible {
    type Adapter = Infallible;
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn open_adapter(_: &Checkpoint) -> Result<Adapter<Storage>, Error> {
        Err(Error::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    fn load_adapter(_: &Checkpoint, _: &mut Device) -> Result<Adapter<Hbm>, Error> {
        Err(Error::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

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

/// Plans the call's rows on the host, then launches `root` once over one view of every layer's
/// blocks; a call that runs adapters passes each layer's projections their terms and selections.
fn run<R>(
    root: &R,
    device: &mut Device,
    layers: &mut CacheBlocks<KvHeads, Head>,
    batch: Plan<'_, Tree<R>>,
    tiling: Tiling,
) -> impl Future<Output = io::Result<Rows<R::Scalar, R::Row>>> + Send
where
    R: Root + DeviceSend,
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
        let mut next = || (views.next()).ok_or_else(|| io::Error::other("a read array is missing"));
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
        let place = DeviceOutput::alloc(device).map_err(io::Error::other)?;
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
                            <R::Adapting as Adapting<R::Size>>::states(held, at, &selections);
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
/// compiled for, one paged group of every layer's blocks, `adapters` adapters, and the launch's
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
        cache: Spec {
            pools: vec![Pool {
                block: Block::SIZE,
                bytes: CacheBlocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
            }],
            groups: vec![Group {
                pool: 0,
                layers: 0..S::LAYERS,
                kind: Kind::Paged,
                window: cache::Window::Full,
            }],
        },
        adapters,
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
) -> io::Result<Place<R>>
where
    R: Root + DeviceSend,
    Slots<R::Size, L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<Args<'i, 'a, 's, 'b, R::Size, L, Place<R>>, Output = ()>,
{
    let slots: Slots<R::Size, L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: decoder::State<'_, R::Size, _, Place<R>> = &mut places;
    launch(forward, (&mut *device, root, (input, state)))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)?;
    Ok(places.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::decoder::qwen3;
    use furiosa_opt_std::prelude::Topology;
    use std::sync::Arc;

    /// A launch of Qwen3-4B admits and plans a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_plan_the_compiled_context() -> Result<(), Error> {
        type S = qwen3::Size<"4B">;
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        // A sequence of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let sequence = |rows: usize, end: usize, first: usize| -> Sequence {
            let cached = end - rows;
            let blocks = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            Sequence {
                len: rows,
                history: History {
                    tokens: cached,
                    groups: vec![cache::Slot::Paged(blocks)],
                },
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
            let cache = Cache::new(&device, &limits.cache, 2 + rows)?;
            let mut sequences = vec![sequence(rows / 2, context, 0)];
            for row in 0..rows / 2 {
                sequences.push(sequence(1, context, 2 + row));
            }
            let total: usize = sequences.iter().map(|s| s.len).sum();
            let ids =
                HbmBuffer::alloc(&device, total * size_of::<i32>()).map_err(io::Error::other)?;
            let batch = Batch {
                input: Input::Ids(Tensor::<Hbm>::new(ids, vec![total], Dtype::I32)?),
                position: Position::Sequential,
                sequences,
            };
            let planned = Plan::<Infallible>::new(&mut device, &batch, &limits, &cache)?;
            planned.operands::<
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
        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::open(
            empty.path(),
            Some(serde_json::json!({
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
            })),
        )
        .unwrap();

        let decoder = Decoder::<Storage>::open(&checkpoint, Options::new()).unwrap();
        assert_eq!(decoder.config().architecture, "Qwen3ForCausalLM");
        assert_eq!(decoder.config().size, "0.6B");
        assert_eq!(decoder.config().precision, Dtype::BF16);
        assert_eq!(decoder.config().kv_cache, Dtype::BF16);
        assert_eq!(decoder.config().chips, 1);
        assert_eq!(decoder.config().tiling, Tiling::Adaptive);
        assert_eq!(decoder.config().output, Output::Tokens);
        assert!(decoder.adapters().is_some());
        assert_eq!(decoder.config().limits.cache.groups[0].layers, 0..28);

        let peft = Checkpoint::open(
            empty.path(),
            Some(serde_json::json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8})),
        )
        .unwrap();
        assert!(decoder.open_adapter(&peft).is_ok());

        let quantized = Decoder::<Storage>::open(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(quantized.config().precision, Dtype::F8_E4M3);
        assert_eq!(quantized.config().tiling, Tiling::Fixed);
        assert!(quantized.adapters().is_none());
        assert!(matches!(
            quantized.open_adapter(&peft),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));

        assert!(matches!(
            Options::new().chips(0),
            Err(Error::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().chips(2).unwrap()),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().kv_cache(Dtype::F8_E4M3)),
            Err(Error::Unsupported { name, .. }) if name == "kv_cache"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().layers(0..4)),
            Err(Error::Unsupported { name, .. }) if name == "layers"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(
                &checkpoint,
                Options::new()
                    .quantization(Quantization::Fp8PerChannel)
                    .adapters()
            ),
            Err(Error::Unsupported { name, .. }) if name == "adapters"
        ));
    }

    /// `Decoder::config` reports the compiled topology and the adapters each tiling serves.
    #[test]
    fn reports_decoder_config() {
        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::open(
            empty.path(),
            Some(serde_json::json!({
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
            })),
        )
        .unwrap();

        let decoder = Decoder::<Storage>::open(&checkpoint, Options::new()).unwrap();
        let config = decoder.config();
        assert_eq!(config.chips, 1);
        assert_eq!(config.limits.adapters, SLOTS);
        assert!(config.limits.prompt_slots.is_some());
        assert_eq!(config.num_labels, None);

        let fixed = Decoder::<Storage>::open(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(fixed.config().limits.adapters, 0);
        assert_eq!(fixed.config().limits.prompt_slots, None);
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

            fn adapters(&self) -> Option<adapters::Loader> {
                None
            }

            fn open_adapter(&self, _: &Checkpoint) -> Result<Adapter<Storage>, Error> {
                unreachable!("no adapter is opened")
            }

            fn to_host(&self, _: Option<&mut Device>) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is staged")
            }

            fn to_hbm(&self, _: &mut Device) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is loaded")
            }

            fn replace(
                &self,
                _: Option<&mut Device>,
                _: &Checkpoint,
            ) -> Result<Box<dyn ErasedDecoder>, Error> {
                unreachable!("no weight is replaced")
            }

            fn overwrite(&mut self, _: Option<&mut Device>, _: &Checkpoint) -> Result<(), Error> {
                panic!("the refused delta reached the resident weights")
            }

            fn forward<'a>(
                &'a self,
                _: &'a mut Device,
                _: &'a Cache,
                _: &'a Batch,
            ) -> Pin<Box<dyn Future<Output = Result<Tensor<Hbm>, Error>> + Send + 'a>> {
                unreachable!("no call is launched")
            }
        }

        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let mut decoder = Decoder::<Hbm> {
            scope: "",
            config: Config {
                architecture: "Qwen3ForSequenceClassification",
                size: "8B",
                precision: Dtype::BF16,
                kv_cache: Dtype::BF16,
                chips: 1,
                tiling: Tiling::Adaptive,
                limits: Untouched.limits(),
                output: Output::Scores,
                num_labels: Some(2),
            },
            backend: Box::new(Untouched),
            _memory: PhantomData,
        };
        let labels = COLUMNS + 1;
        let mut delta = Checkpoint::default();
        delta
            .insert(
                "score.weight",
                Dtype::BF16,
                &[labels, 1],
                vec![0; labels * 2],
            )
            .unwrap();
        assert!(matches!(
            decoder.overwrite(&mut device, &delta),
            Err(Error::Unsupported { name, .. }) if name == "score.weight"
        ));
        assert_eq!(decoder.config().num_labels, Some(2));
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

        async fn call(
            &self,
            _: &mut Device,
            _: &mut CacheBlocks<KvHeads, Head>,
            _: Plan<'_, Infallible>,
            _: Tiling,
        ) -> io::Result<Rows<i32, m![1]>> {
            unreachable!("no call is launched")
        }
    }

    /// A delta refused before any transfer leaves the HBM weights readable and writable.
    #[test]
    fn a_refused_delta_does_not_poison_hbm_weights() -> Result<(), Error> {
        let checkpoint = |tensors: &[(&str, usize)]| {
            let mut checkpoint = Checkpoint::default();
            for &(name, len) in tensors {
                let bytes = vec![0; len * size_of::<f32>()];
                checkpoint.insert(name, Dtype::F32, &[len], bytes)?;
            }
            Ok::<_, Error>(checkpoint)
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = checkpoint(&[("weight", Width::SIZE)])?;
        let mut decoder =
            serve::<Weight>(Tiling::Adaptive, valid.clone(), "weight", None).to_hbm(&mut device)?;

        let misshapen = checkpoint(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), &misshapen),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        decoder.to_host(Some(&mut device))?;

        let unread = checkpoint(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            decoder.overwrite(Some(&mut device), &unread),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        decoder.to_host(Some(&mut device))?;

        decoder.overwrite(Some(&mut device), &valid)
    }

    /// Flat batch operands and sequences share host/device storage on clone.
    #[test]
    fn clones_flat_batch() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let make = |bytes: usize, shape: Vec<usize>, dtype: Dtype| -> Result<Tensor<Hbm>, Error> {
            Tensor::<Hbm>::new(
                HbmBuffer::alloc(&device, bytes).map_err(io::Error::other)?,
                shape,
                dtype,
            )
        };

        let host_tensor = Tensor::<Host>::new(
            Arc::new(HostBuffer::from(vec![0u8; 16])),
            vec![4],
            Dtype::I32,
        )?;
        let cloned_host = host_tensor.clone();
        assert!(Arc::ptr_eq(cloned_host.buffer(), host_tensor.buffer()));
        assert_eq!(cloned_host.shape(), [4]);
        assert_eq!(cloned_host.dtype(), Dtype::I32);

        let ids = make(16, vec![4], Dtype::I32)?;
        let ids_addr = ids.buffer().addr();
        let cloned_ids = ids.clone();
        assert_eq!(cloned_ids.buffer().addr(), ids_addr);
        assert_eq!(cloned_ids.shape(), [4]);
        assert_eq!(cloned_ids.dtype(), Dtype::I32);

        let rows = make(64, vec![2, 16], Dtype::BF16)?;
        let rows_addr = rows.buffer().addr();
        let override_rows = Override { offset: 3, rows };
        let mixed = Input::Mixed {
            ids: ids.clone(),
            overrides: vec![override_rows],
        };
        assert!(matches!(
            mixed.clone(),
            Input::Mixed { ref overrides, .. }
                if overrides.len() == 1
                    && overrides[0].offset == 3
                    && overrides[0].rows.buffer().addr() == rows_addr
        ));
        assert!(matches!(
            Input::Ids(ids.clone()).clone(),
            Input::Ids(ref tensor) if tensor.buffer().addr() == ids_addr
        ));
        assert!(matches!(
            Input::Embeds(make(64, vec![2, 16], Dtype::BF16)?).clone(),
            Input::Embeds(_)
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
            len: 4,
            history: History {
                tokens: 16,
                groups: vec![cache::Slot::Paged(vec![0, 1])],
            },
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: Some(adapter.clone()),
        };
        let batch = Batch {
            input: mixed,
            position: Position::Sequential,
            sequences: vec![sequence.clone(), sequence],
        };
        let cloned_batch = batch.clone();
        assert_eq!(cloned_batch.sequences.len(), 2);
        assert_eq!(cloned_batch.sequences[0].len, 4);
        assert_eq!(cloned_batch.sequences[0].history.tokens, 16);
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

    /// Flat batch planning deduplicates shared adapters into unique slots and refuses more than
    /// `SLOTS` distinct adapters before any launch.
    #[test]
    fn plans_batch_and_deduplicates_adapters() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let limits = Limits {
            window: 64,
            rows: 16,
            prompt_slots: None,
            cache: Spec {
                pools: vec![Pool {
                    block: 16,
                    bytes: 64,
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: 0..1,
                    kind: Kind::Paged,
                    window: cache::Window::Full,
                }],
            },
            adapters: SLOTS,
        };
        let cache = Cache::new(&device, &limits.cache, 4)?;
        let host_ids = Tensor::<Host>::new(
            Arc::new(HostBuffer::from(vec![0u8; 24])),
            vec![6],
            Dtype::I32,
        )?;
        let hbm_ids = host_ids.to_hbm(&mut device)?;
        let a1 = Adapter::new(1u32);
        let a2 = Adapter::new(2u32);
        let a3 = Adapter::new(3u32);
        let seq = |len: usize, block: u32, adapter: Option<Adapter>| Sequence {
            len,
            history: History {
                tokens: 0,
                groups: vec![cache::Slot::Paged(vec![block])],
            },
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter,
        };

        let shared = Batch {
            input: Input::Ids(hbm_ids.clone()),
            position: Position::Sequential,
            sequences: vec![
                seq(2, 0, Some(a1.clone())),
                seq(1, 1, Some(a2.clone())),
                seq(3, 2, Some(a1.clone())),
            ],
        };
        let planned = Plan::<u32>::new(&mut device, &shared, &limits, &cache)?;
        assert_eq!(planned.adapters().unwrap().held(), [&1u32, &2u32]);
        assert_eq!(planned.kept(), [2, 0, 5]);

        let too_many = Batch {
            input: Input::Ids(hbm_ids),
            position: Position::Sequential,
            sequences: vec![
                seq(2, 0, Some(a1)),
                seq(2, 1, Some(a2)),
                seq(2, 2, Some(a3)),
            ],
        };
        let error = Plan::<u32>::new(&mut device, &too_many, &limits, &cache)
            .err()
            .expect("more than SLOTS distinct adapters must fail");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        Ok(())
    }

    /// Flat batch planning refuses token-count mismatches, cross-sequence overrides, and
    /// unsupported inputs, masks, positions, or cache slots before any launch.
    #[test]
    fn refuses_invalid_and_unserved_batches() -> Result<(), Error> {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let limits = Limits {
            window: 64,
            rows: 16,
            prompt_slots: None,
            cache: Spec {
                pools: vec![Pool {
                    block: 16,
                    bytes: 64,
                }],
                groups: vec![Group {
                    pool: 0,
                    layers: 0..1,
                    kind: Kind::Paged,
                    window: cache::Window::Full,
                }],
            },
            adapters: 0,
        };
        let cache = Cache::new(&device, &limits.cache, 4)?;
        let hbm = |device: &Device,
                   bytes: usize,
                   shape: Vec<usize>,
                   dtype: Dtype|
         -> Result<Tensor<Hbm>, Error> {
            Tensor::<Hbm>::new(
                HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?,
                shape,
                dtype,
            )
        };
        let seq = |len: usize, mask: Mask, slot: cache::Slot| Sequence {
            len,
            history: History {
                tokens: 4,
                groups: vec![slot],
            },
            mask,
            keep: Keep::All,
            adapter: None,
        };

        let ids = hbm(&device, 28, vec![7], Dtype::I32)?;
        let pos = hbm(&device, 28, vec![7], Dtype::I32)?;
        let mask0 = hbm(&device, 9, vec![3, 3], Dtype::U8)?;
        let ov0 = hbm(&device, 64, vec![2, 16], Dtype::BF16)?;
        let ov1 = hbm(&device, 64, vec![2, 16], Dtype::BF16)?;

        let unserved_mixed = Batch {
            input: Input::Mixed {
                ids: ids.clone(),
                overrides: vec![
                    Override {
                        offset: 1,
                        rows: ov0,
                    },
                    Override {
                        offset: 4,
                        rows: ov1,
                    },
                ],
            },
            position: Position::Explicit(pos),
            sequences: vec![
                seq(3, Mask::Custom(mask0), cache::Slot::Paged(vec![0])),
                seq(4, Mask::Causal, cache::Slot::Paged(vec![1])),
            ],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &unserved_mixed, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::Unsupported
        );

        let crossing = Batch {
            input: Input::Mixed {
                ids: ids.clone(),
                overrides: vec![Override {
                    offset: 2,
                    rows: hbm(&device, 64, vec![2, 16], Dtype::BF16)?,
                }],
            },
            position: Position::Sequential,
            sequences: vec![
                seq(3, Mask::Causal, cache::Slot::Paged(vec![0])),
                seq(4, Mask::Causal, cache::Slot::Paged(vec![1])),
            ],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &crossing, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );

        let mismatch = Batch {
            input: Input::Ids(ids.clone()),
            position: Position::Sequential,
            sequences: vec![
                seq(3, Mask::Causal, cache::Slot::Paged(vec![0])),
                seq(3, Mask::Causal, cache::Slot::Paged(vec![1])),
            ],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &mismatch, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );

        let empty_seq = Batch {
            input: Input::Ids(ids.clone()),
            position: Position::Sequential,
            sequences: vec![
                seq(0, Mask::Causal, cache::Slot::Paged(vec![0])),
                seq(7, Mask::Causal, cache::Slot::Paged(vec![1])),
            ],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &empty_seq, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );

        let embeds = Batch {
            input: Input::Embeds(hbm(&device, 64, vec![2, 16], Dtype::BF16)?),
            position: Position::Sequential,
            sequences: vec![seq(2, Mask::Causal, cache::Slot::Paged(vec![0]))],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &embeds, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::Unsupported
        );

        let spans_mask = Batch {
            input: Input::Ids(ids.clone()),
            position: Position::Sequential,
            sequences: vec![seq(7, Mask::Spans(vec![0..7]), cache::Slot::Paged(vec![0]))],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &spans_mask, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::Unsupported
        );

        let recurrent_slot = Batch {
            input: Input::Ids(ids),
            position: Position::Sequential,
            sequences: vec![seq(
                7,
                Mask::Causal,
                cache::Slot::Recurrent {
                    id: 0,
                    restore: None,
                    save: None,
                },
            )],
        };
        assert_eq!(
            Plan::<()>::new(&mut device, &recurrent_slot, &limits, &cache)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::Unsupported
        );
        Ok(())
    }

    /// Flat batch planning copies 1D I32 overrides on-device without mutating shared HBM inputs
    /// and refuses invalid override dtypes, shapes, or bounds.
    #[test]
    fn stages_i32_token_overrides_on_device() -> Result<(), Error> {
        axes![Envelope = 8, Tables = 64];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
            let limits = Limits {
                window: 64,
                rows: Envelope::SIZE,
                prompt_slots: None,
                cache: Spec {
                    pools: vec![Pool {
                        block: 16,
                        bytes: 64,
                    }],
                    groups: vec![Group {
                        pool: 0,
                        layers: 0..1,
                        kind: Kind::Paged,
                        window: cache::Window::Full,
                    }],
                },
                adapters: 0,
            };
            let cache = Cache::new(&device, &limits.cache, 4)?;
            fn i32_bytes(values: &[i32]) -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            async fn upload_i32(device: &mut Device, values: &[i32]) -> Result<Tensor<Hbm>, Error> {
                let host = HostBuffer::from(i32_bytes(values));
                let buffer = host
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?;
                Tensor::<Hbm>::new(buffer, vec![values.len()], Dtype::I32)
            }
            async fn read_i32(device: &mut Device, buffer: &HbmBuffer) -> io::Result<Vec<i32>> {
                let mut host = vec![0u8; buffer.size()];
                buffer
                    .to_host(&mut device.pdma)
                    .output(&mut host[..])
                    .await
                    .map_err(io::Error::other)?;
                Ok(host
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| i32::from_le_bytes(word))
                    .collect())
            }
            let seq = |len: usize, block: u32| Sequence {
                len,
                history: History {
                    tokens: 0,
                    groups: vec![cache::Slot::Paged(vec![block])],
                },
                mask: Mask::Causal,
                keep: Keep::All,
                adapter: None,
            };

            let base_ids = upload_i32(&mut device, &[10, 20, 30, 40, 50, 60]).await?;
            let patch = upload_i32(&mut device, &[91, 92, 93]).await?;
            let embed_buf = HbmBuffer::alloc(&device, 64).map_err(io::Error::other)?;
            let embed = Tensor::<Hbm>::new(embed_buf, vec![2, 16], Dtype::BF16)?;

            let mixed_hbm = Batch {
                input: Input::Mixed {
                    ids: base_ids.clone(),
                    overrides: vec![Override {
                        offset: 2,
                        rows: patch.clone(),
                    }],
                },
                position: Position::Sequential,
                sequences: vec![seq(3, 0), seq(3, 1)],
            };
            let plan = Plan::<()>::new(&mut device, &mixed_hbm, &limits, &cache)?;
            let (staged, _) = plan
                .stage::<Envelope, Tables, Chip>(&mut device, &[], 0)
                .await?;
            assert_eq!(
                read_i32(&mut device, base_ids.buffer()).await?,
                [10, 20, 30, 40, 50, 60]
            );
            assert_eq!(
                read_i32(&mut device, &staged.tokens).await?,
                [10, 20, 91, 92, 93, 60, 0, 0]
            );

            let with_embed = Batch {
                input: Input::Mixed {
                    ids: base_ids.clone(),
                    overrides: vec![
                        Override {
                            offset: 2,
                            rows: patch.clone(),
                        },
                        Override {
                            offset: 0,
                            rows: embed,
                        },
                    ],
                },
                position: Position::Sequential,
                sequences: vec![seq(3, 0), seq(3, 1)],
            };
            assert_eq!(
                Plan::<()>::new(&mut device, &with_embed, &limits, &cache)
                    .err()
                    .unwrap()
                    .kind(),
                io::ErrorKind::Unsupported
            );

            let host_ids = Tensor::<Host>::new(
                Arc::new(HostBuffer::from(i32_bytes(&[1, 2, 3, 4]))),
                vec![4],
                Dtype::I32,
            )?;
            let uploaded_ids = host_ids.to_hbm(&mut device)?;
            let ov_a = upload_i32(&mut device, &[77, 88]).await?;
            let ov_b = upload_i32(&mut device, &[99]).await?;
            let overlapping = Batch {
                input: Input::Mixed {
                    ids: uploaded_ids,
                    overrides: vec![
                        Override {
                            offset: 1,
                            rows: ov_a,
                        },
                        Override {
                            offset: 2,
                            rows: ov_b,
                        },
                    ],
                },
                position: Position::Sequential,
                sequences: vec![seq(2, 0), seq(2, 1)],
            };
            let plan = Plan::<()>::new(&mut device, &overlapping, &limits, &cache)?;
            let (staged, _) = plan
                .stage::<Envelope, Tables, Chip>(&mut device, &[], 0)
                .await?;
            assert_eq!(
                read_i32(&mut device, &staged.tokens).await?,
                [1, 77, 99, 4, 0, 0, 0, 0]
            );

            let bad_cases = [
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 16).map_err(io::Error::other)?,
                        vec![2, 2],
                        Dtype::I32,
                    )?,
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 4)
                            .and_then(|buffer| buffer.alias(..0))
                            .map_err(io::Error::other)?,
                        vec![0],
                        Dtype::I32,
                    )?,
                },
                Override {
                    offset: 4,
                    rows: patch,
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 8).map_err(io::Error::other)?,
                        vec![2],
                        Dtype::F32,
                    )?,
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 4).map_err(io::Error::other)?,
                        vec![2],
                        Dtype::BF16,
                    )?,
                },
            ];
            for bad in bad_cases {
                let batch = Batch {
                    input: Input::Mixed {
                        ids: base_ids.clone(),
                        overrides: vec![bad],
                    },
                    position: Position::Sequential,
                    sequences: vec![seq(3, 0), seq(3, 1)],
                };
                assert_eq!(
                    Plan::<()>::new(&mut device, &batch, &limits, &cache)
                        .err()
                        .unwrap()
                        .kind(),
                    io::ErrorKind::InvalidInput
                );
            }
            Ok(())
        })
    }
}
