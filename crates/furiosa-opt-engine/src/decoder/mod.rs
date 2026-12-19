//! Serve a decoder: each request appends tokens to one sequence in the cache, and a call of several
//! requests returns the rows they keep once the device accepted its launches.
//!
//! - Row `i` of a request is position `p = cached + i`; it writes slot `rows[0][p / B] * B + p % B`
//!   of the paged cache group and attends to `p + 1` positions, where `B` is the group's block of
//!   tokens.
//! - `Batch::new` validates a call's requests and plans its operands, and nothing else validates
//!   them; a request the decoder cannot serve is refused there as unsupported.
//! - A call borrows the views its decoder keeps of the `Cache`; it reads no token ID on the host.
//! - `Decoder` is a stateless executable chosen from a checkpoint's config and `Options` without a
//!   device; `load` reads `Weights` into HBM and `forward` runs against caller-owned `Weights`.
//! - An `Instance` pairs a typed `Model` with a tiling for direct Rust `AsyncModule` calls.
//! - A call may run its requests with LoRA adapters: the caller's list of them, which a request
//!   names an adapter of by its index (`adapter`); the batch keeps the list it checked.
//! - A `Root` of the decoder family's catalog is a decoder of one launch a call: the host plans
//!   the rows' positions, cache slots, attention work and selected rows, and the launch writes the
//!   selected rows' outputs in kept order.

mod adapters;
mod batch;
pub mod cache;

pub use adapters::{Adapter, Binding, Loader, SLOTS};
pub use batch::{Batch, Rows, Staged, Table};
pub use cache::{Cache, CacheSpec, Group, Kind, Pool};

use crate::load::{self, Quantization};
use crate::registry::Implementation;
use crate::weights::Weights;
use crate::{AsyncModule, Checkpoint, Load, LoadError, forward};
use furiosa_opt_models::Module;
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::Class;
use furiosa_opt_models::models::decoder::attention::qwen3::{LmHead, fp8};
use furiosa_opt_models::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads, llama,
};
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::models::decoder::launch;
use furiosa_opt_models::modules::attention::key_value;
use furiosa_opt_models::modules::language::{Classifier, Input, Selected};
use furiosa_opt_models::modules::lora::{self, Rank, States};
use furiosa_opt_models::ops::attention::full::paged::{Tiling, chunks::Masks};
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::linear::affine::Columns;
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_models::tensor::memory::{Dtype, Hbm, alias, dtype};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::pin::Pin;

/// One sequence chunk: `tokens` appended after the `cached` positions already in the cache.
pub struct Request {
    /// The sequence's block IDs, a list for each cache group; block `j` of a paged group's list
    /// holds positions `j * B..(j + 1) * B`.
    pub rows: Vec<Vec<u32>>,
    /// Positions already in the cache.
    pub cached: usize,
    /// I32 token IDs, one a row, each below the vocabulary; nothing checks the values.
    pub tokens: Rows<i32, m![1]>,
    /// The appended rows the call returns.
    pub keep: Keep,
    /// The index, in the call's list of adapters, of the adapter the appended rows run with.
    pub adapter: Option<usize>,
    /// I32 positions `[R, n]` of the `n` appended rows, R-major, where `R` is 1 or 3 for rotary
    /// positions in three sections; `None` is position `cached + i` for row `i`.
    pub positions: Option<HbmBuffer>,
    /// `[n, n]` bytes, row-major: whether appended row `i` sees appended row `j`; every row sees
    /// the cached positions. `None` is causal.
    pub mask: Option<HbmBuffer>,
    /// BF16 rows of the body's width that replace the embedding of the appended rows from each
    /// offset on.
    pub overrides: Vec<(usize, HbmBuffer)>,
}

impl Clone for Request {
    fn clone(&self) -> Self {
        let alias = |buffer: &HbmBuffer| {
            (buffer.alias(..)).unwrap_or_else(|_| unreachable!("a buffer aliases itself"))
        };
        Self {
            rows: self.rows.clone(),
            cached: self.cached,
            tokens: self.tokens.clone(),
            keep: self.keep,
            adapter: self.adapter,
            positions: self.positions.as_ref().map(alias),
            mask: self.mask.as_ref().map(alias),
            overrides: (self.overrides.iter())
                .map(|(offset, rows)| (*offset, alias(rows)))
                .collect(),
        }
    }
}

/// The appended rows a call returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub cache: CacheSpec,
    /// Adapters a call runs at most; none for a decoder whose projections take no adapter terms.
    pub adapters: usize,
}

/// What a call returns of each kept row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Its greedy token ID.
    Tokens,
    /// Its hidden values.
    Hidden,
    /// Its scores.
    Scores,
}

/// The rows a call returns, their element type erased: `shape` is `[rows]` for one-element rows,
/// else `[rows, width]`, of `dtype` elements.
#[derive(Debug)]
pub struct HbmTensor {
    pub buffer: HbmBuffer,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

impl Clone for HbmTensor {
    fn clone(&self) -> Self {
        Self {
            buffer: (self.buffer.alias(..))
                .unwrap_or_else(|_| unreachable!("a buffer aliases itself")),
            shape: self.shape.clone(),
            dtype: self.dtype,
        }
    }
}

/// Capabilities and compiled limits of a [`Decoder`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub chips: usize,
    pub context: usize,
    pub tokens: usize,
    pub chunk: usize,
    pub shared: usize,
    pub positions: Option<usize>,
    pub overrides: Option<usize>,
    pub taps: Vec<usize>,
    pub cache: CacheSpec,
    pub adapters: usize,
}

/// Logical block-table addressing with explicit sequence identity for cache metadata tracking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Blocks {
    /// Complete block-ID list per cache group for a stateless call.
    Whole(Vec<Vec<u32>>),
    /// First call of `sequence`, installing initial per-group block tables.
    Started { sequence: u64, rows: Vec<Vec<u32>> },
    /// Subsequent call of `sequence`, appending new blocks to existing tables.
    Appended { sequence: u64, rows: Vec<Vec<u32>> },
}

impl Blocks {
    /// Per-group block IDs carried by this request.
    pub fn rows(&self) -> &[Vec<u32>] {
        match self {
            Self::Whole(rows) | Self::Started { rows, .. } | Self::Appended { rows, .. } => rows,
        }
    }

    /// Sequence identity for stateful calls, or `None` for stateless [`Blocks::Whole`].
    pub fn sequence(&self) -> Option<u64> {
        match self {
            Self::Whole(_) => None,
            Self::Started { sequence, .. } | Self::Appended { sequence, .. } => Some(*sequence),
        }
    }
}

/// Integer tensor input shared by tokens and positions: host vector or device tensor.
#[derive(Debug)]
pub enum Ids {
    Host(Vec<i32>),
    Device(HbmTensor),
}

impl Clone for Ids {
    fn clone(&self) -> Self {
        match self {
            Self::Host(values) => Self::Host(values.clone()),
            Self::Device(tensor) => Self::Device(tensor.clone()),
        }
    }
}

impl From<Vec<i32>> for Ids {
    fn from(values: Vec<i32>) -> Self {
        Self::Host(values)
    }
}

impl From<HbmTensor> for Ids {
    fn from(tensor: HbmTensor) -> Self {
        Self::Device(tensor)
    }
}

/// Attention visibility mask for a request's appended rows.
#[derive(Debug)]
pub enum Mask {
    Causal,
    Spans(Vec<Range<usize>>),
    Matrix(HbmBuffer),
}

impl Clone for Mask {
    fn clone(&self) -> Self {
        match self {
            Self::Causal => Self::Causal,
            Self::Spans(spans) => Self::Spans(spans.clone()),
            Self::Matrix(buffer) => Self::Matrix(
                (buffer.alias(..)).unwrap_or_else(|_| unreachable!("a buffer aliases itself")),
            ),
        }
    }
}

/// Position and mask overrides for attention within a request.
#[derive(Debug, Default)]
pub struct Attention {
    pub positions: Option<Ids>,
    pub mask: Option<Mask>,
}

impl Clone for Attention {
    fn clone(&self) -> Self {
        Self {
            positions: self.positions.clone(),
            mask: self.mask.clone(),
        }
    }
}

/// Read-only cross-chip history mirrors for single-owner ([`cache::Copies::One`]) prompt chunks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mirrors {
    /// `[chip][group][block]`; empty for the owner chip and non-mirrored groups.
    pub rows: Vec<Vec<Vec<u32>>>,
    /// First position not yet covered by existing mirrors.
    pub cover: usize,
}

/// BF16 embedding rows replacing appended token embeddings starting at `offset`.
#[derive(Debug)]
pub struct Override {
    pub offset: usize,
    /// Two-dimensional BF16 rows `[count, hidden]`.
    pub rows: HbmTensor,
}

impl Clone for Override {
    fn clone(&self) -> Self {
        Self {
            offset: self.offset,
            rows: self.rows.clone(),
        }
    }
}

/// Cross-attention operand for [`Kind::Cross`] models.
#[derive(Debug)]
pub enum Cross {
    /// Populate cross KV cache from projected encoder rows with an optional visibility mask.
    Write {
        rows: HbmTensor,
        mask: Option<HbmTensor>,
    },
    /// Reuse populated cross KV cache blocks with an optional visibility mask.
    Reuse { mask: Option<HbmTensor> },
}

impl Clone for Cross {
    fn clone(&self) -> Self {
        match self {
            Self::Write { rows, mask } => Self::Write {
                rows: rows.clone(),
                mask: mask.clone(),
            },
            Self::Reuse { mask } => Self::Reuse { mask: mask.clone() },
        }
    }
}

/// Multimodal embedding overrides and cross-attention inputs for a request.
#[derive(Debug, Default)]
pub struct Media {
    pub overrides: Vec<Override>,
    pub cross: Option<Cross>,
}

impl Clone for Media {
    fn clone(&self) -> Self {
        Self {
            overrides: self.overrides.clone(),
            cross: self.cross.clone(),
        }
    }
}

/// Recurrent-state snapshot restore, save, and resume controls for a request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub restore: Vec<u32>,
    pub save: Vec<u32>,
    pub resume: bool,
}

/// Intermediate-layer tap or feedback conditioning tensor for a request.
#[derive(Debug)]
pub enum Condition {
    Taps(HbmTensor),
    Feedback(HbmTensor),
}

impl Clone for Condition {
    fn clone(&self) -> Self {
        match self {
            Self::Taps(tensor) => Self::Taps(tensor.clone()),
            Self::Feedback(tensor) => Self::Feedback(tensor.clone()),
        }
    }
}

/// Causal language model output types.
pub mod causal {
    use super::HbmTensor;
    use std::ops::Range;

    /// Causal language model output under a single completion.
    #[derive(Debug)]
    pub enum Output {
        /// Greedy token IDs `[kept]` in I32.
        Tokens(HbmTensor),
        /// Unnormalized vocabulary logits `[kept, vocab]`.
        Logits(HbmTensor),
        /// Greedy token IDs `[kept]` in I32 plus per-chip FP32 vocabulary shard scores.
        Scored {
            tokens: HbmTensor,
            scores: HbmTensor,
            /// Global token ID range owned by each chip shard.
            vocab: Range<usize>,
            /// Non-padded vocabulary columns.
            width: usize,
        },
    }

    impl Output {
        /// Greedy token IDs carried by [`Output::Tokens`] or [`Output::Scored`], or `None` for
        /// [`Output::Logits`].
        pub fn tokens(&self) -> Option<&HbmTensor> {
            match self {
                Self::Tokens(tokens) | Self::Scored { tokens, .. } => Some(tokens),
                Self::Logits(_) => None,
            }
        }
    }

    impl Clone for Output {
        fn clone(&self) -> Self {
            match self {
                Self::Tokens(tokens) => Self::Tokens(tokens.clone()),
                Self::Logits(logits) => Self::Logits(logits.clone()),
                Self::Scored {
                    tokens,
                    scores,
                    vocab,
                    width,
                } => Self::Scored {
                    tokens: tokens.clone(),
                    scores: scores.clone(),
                    vocab: vocab.clone(),
                    width: *width,
                },
            }
        }
    }
}

/// Rows of `T` elements as a tensor of `T`'s dtype; refuses a scalar no dtype stores.
impl<T: Scalar, Row: M> TryFrom<Rows<T, Row>> for HbmTensor {
    type Error = io::Error;

    fn try_from(rows: Rows<T, Row>) -> io::Result<Self> {
        let shape = match Row::SIZE {
            1 => vec![rows.len()],
            width => vec![rows.len(), width],
        };
        Ok(Self {
            buffer: rows.into_buffer(),
            shape,
            dtype: dtype::<T>()?,
        })
    }
}

/// A decoder root a framework serves: what its calls hold and return, the views it keeps of its
/// cache, the adapters its calls run with, and the launches of one call; an `Instance` of it
/// serves requests on a cache, with adapters or without, as an `AsyncModule`.
pub trait Model: Send + Sync {
    /// What a call returns of each kept row.
    const OUTPUT: Output;
    /// Adapters a call runs at most, which its limits hold: none for a decoder whose projections
    /// take no adapter terms.
    const ADAPTERS: usize = 0;
    /// What a call returns: the kept rows' token IDs, hidden values or scores.
    type Output: TryInto<HbmTensor, Error = io::Error>;
    /// The views a call borrows of a cache's layers.
    type Layers: Send + 'static;
    /// An adapter a call may run its requests with: a LoRA checkpoint loaded as the decoder's
    /// adapter tree, or `Infallible` for a decoder that runs none.
    type Adapter: Send + Sync + 'static;

    /// What one call holds when its rows' attention is tiled as `tiling` says.
    fn limits(tiling: Tiling) -> Limits;

    /// Views of `storage`, the layers of a cache allocated for this decoder.
    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers>;

    /// `checkpoint`, a PEFT LoRA checkpoint, loaded onto `device` as an adapter of this decoder;
    /// refused for a decoder that runs none.
    fn adapter(_: &Checkpoint, _: &mut Device) -> Result<Self::Adapter, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    /// Launches the call `batch` plans on `layers`, with the adapters it binds, its rows'
    /// attention tiled as `tiling` says, returning once the device accepted them.
    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send;
}

/// A decoder and the tiling its load chose for its calls: the instance serves requests as that
/// tiling says, so no caller passes one.
pub struct Instance<D> {
    decoder: D,
    tiling: Tiling,
}

impl<D> Instance<D> {
    pub fn new(decoder: D, tiling: Tiling) -> Self {
        Self { decoder, tiling }
    }

    pub fn decoder(&self) -> &D {
        &self.decoder
    }
}

/// Appends each request's tokens to the cache and returns the rows it keeps, by request and then
/// position, once the device accepted the launches tiled as the instance says; an invalid request
/// fails before any launch.
impl<'r, 'c, D: Model> AsyncModule<&'r [Request], (), &'c Cache> for Instance<D> {
    type Output = D::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        requests: &'r [Request],
    ) -> io::Result<D::Output> {
        let adapters: &[Option<&D::Adapter>] = &[];
        AsyncModule::forward(self, device, (), (cache, adapters), requests).await
    }
}

/// As the call of the requests alone, which runs them with the adapters of `adapters`, the
/// caller's list of them: a request names its adapter by its index there.
impl<'r, 'c, 'l, 'a, D: Model>
    AsyncModule<&'r [Request], (), (&'c Cache, &'l [Option<&'a D::Adapter>])> for Instance<D>
{
    type Output = D::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        (cache, adapters): (&'c Cache, &'l [Option<&'a D::Adapter>]),
        requests: &'r [Request],
    ) -> io::Result<D::Output> {
        let limits = D::limits(self.tiling);
        let batch = Batch::new(requests, &limits, cache, adapters)?;
        let mut layers = cache.lend(D::layers)?;
        self.decoder
            .call(device, &mut layers, batch, self.tiling)
            .await
    }
}

/// A stateless decoder executable as a framework serves it, one object whatever its model.
pub trait Served: Send + Sync {
    fn limits(&self) -> Limits;

    /// What a call returns of each kept row.
    fn output(&self) -> Output;

    /// How the decoder loads the adapters its calls run with; none for a decoder that runs none.
    fn adapters(&self) -> Option<adapters::Loader>;

    /// Load this decoder's weights strictly from `checkpoint` at `scope` into HBM of `device`.
    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<Weights, LoadError>;

    /// Appends each request's tokens to `cache` and returns the rows it keeps, by request and then
    /// position, once the device accepted the launches; a request with an `adapter` runs with that
    /// slot of `adapters`. An invalid request, weights or an adapter of another model, fails before
    /// any launch.
    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>>;
}

pub(crate) struct Stateless<D> {
    tiling: Tiling,
    _marker: PhantomData<fn() -> D>,
}

impl<D> Stateless<D> {
    pub(crate) fn new(tiling: Tiling) -> Self {
        Self {
            tiling,
            _marker: PhantomData,
        }
    }
}

impl<D: for<'a> Load<&'a Checkpoint> + Model + 'static> Served for Stateless<D> {
    fn limits(&self) -> Limits {
        D::limits(self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        let load: adapters::Loader =
            |checkpoint, device| Ok(Adapter::new(D::adapter(checkpoint, device)?));
        (D::ADAPTERS > 0).then_some(load)
    }

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<Weights, LoadError> {
        load::read_quantized(checkpoint, quantization, |source| {
            let mut context = Context::new(device);
            let tree = context.field("", scope, |cx| D::load(cx, source))?;
            Ok(Weights::new(tree))
        })
    }

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>> {
        Box::pin(async move {
            let decoder = weights.of::<D>()?;
            let adapters = (adapters.iter())
                .map(|adapter| adapter.map(Adapter::of::<D::Adapter>).transpose())
                .collect::<io::Result<Vec<_>>>()?;
            let limits = D::limits(self.tiling);
            let batch = Batch::new(requests, &limits, cache, &adapters)?;
            let mut layers = cache.lend(D::layers)?;
            let rows = decoder
                .call(device, &mut layers, batch, self.tiling)
                .await?;
            rows.try_into()
        })
    }
}

/// Choices for building a stateless [`Decoder`]; a choice the registry refuses is reported before
/// any weight is read.
#[derive(Clone, Debug, Default)]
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
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self {
            chips: Some(load::non_zero_chips(chips)?),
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
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self {
            architecture: Some(load::listed_architecture(name)?),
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

/// Stateless decoder executable selected from a checkpoint's config and [`Options`]; owns no
/// device weights and runs against caller-owned [`Weights`].
pub struct Decoder {
    served: Box<dyn Served>,
    architecture: &'static str,
    implementation: &'static Implementation,
    scope: &'static str,
    precision: Dtype,
    kv_cache: Dtype,
    chips: usize,
    tiling: Tiling,
    quantization: Option<Quantization>,
}

impl Decoder {
    /// Select and validate a decoder implementation from `checkpoint`'s config and `options`,
    /// reading no weights and requiring no device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        load::read_quantized(checkpoint, options.quantization, |checkpoint| {
            let (architecture, implementations) =
                load::resolve_architecture(checkpoint, options.architecture)?;
            let (implementation, scope) =
                Implementation::choose_decoder(architecture, implementations, checkpoint)?;
            let chips = implementation.chips();
            if options.chips.is_some_and(|chosen| chosen.get() != chips) {
                return Err(LoadError::Unsupported {
                    name: "chips".into(),
                    reason: "every implementation runs on one chip".into(),
                });
            }
            if options.kv_cache.is_some_and(|dtype| dtype != Dtype::BF16) {
                return Err(LoadError::Unsupported {
                    name: "kv_cache".into(),
                    reason: "every implementation caches keys and values in BF16".into(),
                });
            }
            if options.layers.is_some() {
                return Err(LoadError::Unsupported {
                    name: "layers".into(),
                    reason: "every implementation loads whole".into(),
                });
            }
            if options.adapters && implementation.adapters() == 0 {
                return Err(LoadError::Unsupported {
                    name: "adapters".into(),
                    reason: format!(
                        "the {architecture} {} implementation takes no adapter",
                        implementation.size()
                    ),
                });
            }
            Ok(Self {
                served: implementation.serve_decoder(options.tiling),
                architecture,
                implementation,
                scope,
                precision: load::precision(checkpoint, false),
                kv_cache: Dtype::BF16,
                chips,
                tiling: options.tiling,
                quantization: options.quantization,
            })
        })
    }

    pub fn architecture(&self) -> &'static str {
        self.architecture
    }

    pub fn size(&self) -> &'static str {
        self.implementation.size()
    }

    pub fn class(&self) -> Class {
        self.implementation.class()
    }

    pub fn precision(&self) -> Dtype {
        self.precision
    }

    pub fn kv_cache(&self) -> Dtype {
        self.kv_cache
    }

    pub fn chips(&self) -> usize {
        self.chips
    }

    pub fn tiling(&self) -> Tiling {
        self.tiling
    }

    pub fn limits(&self) -> Limits {
        self.served.limits()
    }

    /// Capabilities and compiled limits of this decoder.
    pub fn config(&self) -> Config {
        let limits = self.served.limits();
        Config {
            chips: self.chips,
            context: limits.window,
            tokens: limits.rows,
            chunk: limits.rows,
            shared: limits.rows,
            positions: None,
            overrides: None,
            taps: Vec::new(),
            cache: limits.cache,
            adapters: limits.adapters,
        }
    }

    pub fn output(&self) -> Output {
        self.served.output()
    }

    pub fn adapters(&self) -> Option<adapters::Loader> {
        self.served.adapters()
    }

    /// Load this decoder's weights strictly from `checkpoint` into HBM of `device`.
    pub fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Weights, LoadError> {
        self.served
            .load(device, checkpoint, self.scope, self.quantization)
    }

    /// Run `requests` on `cache` using caller-owned `weights` and `adapters`.
    pub fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>> {
        self.served
            .forward(device, weights, cache, requests, adapters)
    }
}

/// A root of the decoder family's catalog, which a call launches once: of the size `Size`, writing
/// each selected row's output, `Row` elements, into `Place` in order, its projections running
/// with the adapters `Adapting` gives.
pub trait Root {
    type Size: Geometry + Decode + 'static;
    type Place: Place;
    type Row: M;
    type Adapting: Adapting<Self::Size>;
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root
    for ForCausalLM<S, launch::Over<S, B, P>, LmHead<S, Hbm>, P>
{
    type Size = S;
    type Place = launch::Tokens<S>;
    type Row = m![1];
    type Adapting = P;
}

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root for launch::Over<S, B, P> {
    type Size = S;
    type Place = launch::Values<S>;
    type Row = m![{ Symbol<<S as Geometry>::Hidden> }];
    type Adapting = P;
}

/// The sequence classifier writes the selected rows' scores, label columns first; it runs no
/// adapter.
impl<S: Geometry + Decode + 'static, B, P> Root
    for ForSequenceClassification<S, launch::Over<S, B, P>, Classifier<<S as Geometry>::Hidden>, P>
{
    type Size = S;
    type Place = launch::Scores<S>;
    type Row = m![{ Symbol<Columns> }];
    type Adapting = Infallible;
}

/// Block-scaled FP8 Qwen3-8B writes the selected rows' tokens; it runs no adapter.
impl Root for fp8::ForCausalLM {
    type Size = Size8B;
    type Place = launch::Tokens<Size8B>;
    type Row = m![1];
    type Adapting = Infallible;
}

/// NVFP4 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl<M: llama::nvfp4::Mode> Root for llama::nvfp4::ForCausalLM<M> {
    type Size = llama::nvfp4::Size;
    type Place = launch::Tokens<llama::nvfp4::Size>;
    type Row = m![1];
    type Adapting = Infallible;
}

impl Root for llama::fp8::ForCausalLM {
    type Size = llama::fp8::Size;
    type Place = launch::Tokens<llama::fp8::Size>;
    type Row = m![1];
    type Adapting = Infallible;
}

type Size8B = furiosa_opt_models::models::decoder::attention::qwen3::Size<"8B">;

/// The adapters a call of a root of the size `S` may run its rows with: LoRA terms of every dense
/// BF16 projection, or none.
pub trait Adapting<S: Geometry + Decode + 'static> {
    /// An adapter: a PEFT checkpoint loaded as the root's adapter tree, or `Infallible`.
    type Adapter: Send + Sync + 'static;
    /// Each layer's projections' states in a call that runs [`SLOTS`] adapters.
    type States<'t>: States;
    /// Adapters a call runs at most.
    const ADAPTERS: usize;

    /// `checkpoint`, a PEFT LoRA checkpoint, loaded onto `device` as an adapter.
    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError>;

    /// Layer `layer`'s states with the call's adapters `held` and their `selections`.
    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t>;
}

/// Dense BF16 projections add each adapter's update of the rows it selects.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::Affine
where
    launch::Adapter<S, Hbm>:
        Send + Sync + 'static + for<'h> Load<&'h launch::Adapter<S, lora::Staged>>,
    launch::Adapter<S, lora::Staged>: for<'c> Load<&'c Checkpoint>,
    <S as Geometry>::Layers<launch::Terms<S, Hbm>>: AsRef<[launch::Terms<S, Hbm>]>,
{
    type Adapter = launch::Adapter<S, Hbm>;
    type States<'t> = launch::Adapted<'t, S, SLOTS>;
    const ADAPTERS: usize = SLOTS;

    // A PEFT checkpoint's terms are built on host from the checkpoint read once, then uploaded.
    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError> {
        lora::load::<launch::Adapter<S, Hbm>, launch::Adapter<S, lora::Staged>>(checkpoint, device)
    }

    fn states<'t>(
        held: [&'t Self::Adapter; SLOTS],
        layer: usize,
        selections: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        launch::adapted(held, layer, selections)
    }
}

/// Channel-scaled projections add no update: their roots run no adapter.
impl<S: Geometry + Decode + 'static> Adapting<S> for form::ChannelScaled {
    type Adapter = Infallible;
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Infallible, LoadError> {
        <Infallible as Adapting<S>>::adapter(checkpoint, device)
    }

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// A root that runs no adapter refuses a load of one; no call holds one.
impl<S: Geometry + Decode + 'static> Adapting<S> for Infallible {
    type Adapter = Infallible;
    type States<'t> = ();
    const ADAPTERS: usize = 0;

    fn adapter(_: &Checkpoint, _: &mut Device) -> Result<Infallible, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    fn states<'t>(
        held: [&'t Infallible; SLOTS],
        _: usize,
        _: &'t launch::Selections<S, SLOTS>,
    ) -> Self::States<'t> {
        match *held[0] {}
    }
}

/// What a launch writes of each selected row, named by its element type: a token in I32, hidden
/// values in BF16, scores in FP32.
pub trait Place: DeviceOutput {
    /// The element type of the rows a call returns.
    type Scalar: Scalar;
    /// What a call returns of each kept row.
    const OUTPUT: Output;

    fn into_buffer(self) -> HbmBuffer;
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<i32, Chip, E> {
    type Scalar = i32;
    const OUTPUT: Output = Output::Tokens;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
    }
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<bf16, Chip, E> {
    type Scalar = bf16;
    const OUTPUT: Output = Output::Hidden;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
    }
}

impl<E: M> Place for furiosa_opt_std::prelude::HbmTensor<f32, Chip, E> {
    type Scalar = f32;
    const OUTPUT: Output = Output::Scores;

    fn into_buffer(self) -> HbmBuffer {
        furiosa_opt_std::prelude::HbmTensor::into_buffer(self)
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

/// A catalog root as a decoder: a call plans its rows' positions, cache slots, attention work and
/// selected rows on the host, then launches the root once over one view of every layer's blocks,
/// each layer's an equal range in layer order, which writes the selected rows' outputs in kept
/// order; a call that runs adapters passes each layer's projections their terms and selections of
/// the rows. Under a fixed tiling every row is a work item, so a launch holds the size's call rows.
impl<R> Model for R
where
    R: Root + DeviceSend + Send + Sync,
    for<'t> <R::Size as Geometry>::Layers<launch::Layer<Held<'t, R>>>:
        TryFrom<Vec<launch::Layer<Held<'t, R>>>> + DeviceSend,
    <R::Size as Geometry>::Layers<launch::Layer>: TryFrom<Vec<launch::Layer>> + DeviceSend,
    for<'i, 'a, 's, 'b> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, <R::Size as Geometry>::Layers<launch::Layer>>,
                R::Place,
            >,
            Output = (),
        >,
    for<'i, 'a, 's, 'b, 't> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, <R::Size as Geometry>::Layers<launch::Layer<Held<'t, R>>>>,
                R::Place,
            >,
            Output = (),
        >,
{
    const OUTPUT: Output = <R::Place as Place>::OUTPUT;
    const ADAPTERS: usize = <R::Adapting as Adapting<R::Size>>::ADAPTERS;
    type Output = Rows<<R::Place as Place>::Scalar, R::Row>;
    type Layers = CacheBlocks<KvHeads, Head>;
    type Adapter = <R::Adapting as Adapting<R::Size>>::Adapter;

    fn limits(tiling: Tiling) -> Limits {
        limits::<R::Size>(Self::ADAPTERS, tiling)
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        let layers = (storage.iter())
            .map(|layer| layer.alias(..).map_err(io::Error::other))
            .collect::<io::Result<Vec<_>>>()?;
        CacheBlocks::from_buffers(layers)
    }

    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError> {
        <R::Adapting as Adapting<R::Size>>::adapter(checkpoint, device)
    }

    // The root is captured and launched in place, never held across an await: that `Send` check
    // erases lifetimes and cannot prove the root's higher-ranked bounds.
    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<Self::Output>> + Send {
        let root = self;
        async move {
            let mut reads = batch.operands::<
                launch::Capacity<R::Size>,
                <R::Size as Decode>::Reach,
                <R::Size as Decode>::Sequences,
                KvHeads,
                <R::Size as Geometry>::Groups,
                Head,
                launch::Waves<R::Size>,
                <R::Size as Decode>::Windows,
            >(0, tiling)?;
            if let Some(binding) = batch.adapters() {
                reads.extend(binding.selections::<launch::Capacity<R::Size>, Rank<1>>());
                reads.extend(binding.selections::<launch::Capacity<R::Size>, Rank<2>>());
            }
            // ponytail: placed each call; a load-lifetime place would spare two small uploads a
            // call.
            let masks = Masks::<<R::Size as Decode>::Windows>::new(device).await?;
            // Staged last, so nothing of the size's axes is held across an await.
            let (staged, views) = batch
                .stage::<
                    launch::Capacity<R::Size>,
                    Tables<launch::Capacity<R::Size>, <R::Size as Decode>::Windows>,
                    Chip,
                >(device, &reads, (0, Table::Blocks))
                .await?;
            let mut views = views.into_iter();
            let mut next =
                || (views.next()).ok_or_else(|| io::Error::other("a read array is missing"));
            let operands: launch::Operands<R::Size> = key_value::Operands {
                batch: key_value::Batch {
                    positions: alias(&next()?, ..)?,
                    slot: alias(&next()?, ..)?,
                },
                work: launch::Work::<R::Size>::bind(&mut next, &masks)?,
                selected: Selected {
                    live: alias(&next()?, ..)?,
                    rows: alias(&next()?, ..)?,
                },
                slots: PhantomData,
            };
            let tokens: launch::Ids<R::Size> = alias(&staged.tokens, ..)?;
            let mut input: launch::Input<'_, R::Size> = Input::new(tokens, staged.count, &operands);
            let place = DeviceOutput::alloc(device).map_err(io::Error::other)?;
            let place = match batch.adapters() {
                None => {
                    let slots = (0..<R::Size as Geometry>::LAYERS)
                        .map(|_| <launch::Layer>::default())
                        .collect();
                    submit(device, root, &mut input, (layers, slots), place)?
                }
                Some(binding) => {
                    let selections = (
                        adapters::selected::<launch::Capacity<R::Size>, Rank<1>>(&mut next)?,
                        adapters::selected::<launch::Capacity<R::Size>, Rank<2>>(&mut next)?,
                    );
                    let held = binding.held();
                    let slots = (0..<R::Size as Geometry>::LAYERS)
                        .map(|at| -> launch::Layer<Held<'_, R>> {
                            let states =
                                <R::Adapting as Adapting<R::Size>>::states(held, at, &selections);
                            (Default::default(), states)
                        })
                        .collect();
                    submit(device, root, &mut input, (layers, slots), place)?
                }
            };
            Rows::new(&place.into_buffer(), 0..batch.kept().len())
        }
    }
}

/// What each layer's projections of the root `R` run with in a call of adapters.
type Held<'t, R> = <<R as Root>::Adapting as Adapting<<R as Root>::Size>>::States<'t>;

/// What a launch of the size `S` holds, its rows tiled as `tiling` says: the context its size is
/// compiled for, one paged group of every layer's blocks, `adapters` adapters, and the launch's
/// rows; a fixed tiling attends every row as a work item, so it holds the size's call rows, which
/// its items hold over the whole context.
fn limits<S: Geometry + Decode + 'static>(adapters: usize, tiling: Tiling) -> Limits {
    let rows = match tiling {
        Tiling::Fixed => S::Rows::SIZE,
        Tiling::Adaptive => launch::Capacity::<S>::SIZE,
    };
    Limits {
        window: launch::Positions::<S>::SIZE,
        rows,
        prompt_slots: match tiling {
            Tiling::Adaptive => Some(S::Sequences::SIZE),
            Tiling::Fixed => None,
        },
        cache: CacheSpec {
            pools: vec![Pool {
                block: Block::SIZE,
                bytes: CacheBlocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
            }],
            groups: vec![Group {
                pool: 0,
                layers: 0..S::LAYERS,
                kind: Kind::Paged,
                window: None,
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
    input: &'i mut launch::Input<'a, R::Size>,
    (blocks, slots): (&'b mut CacheBlocks<KvHeads, Head>, Vec<L>),
    place: R::Place,
) -> io::Result<R::Place>
where
    R: Root + DeviceSend,
    <R::Size as Geometry>::Layers<L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, <R::Size as Geometry>::Layers<L>>,
                R::Place,
            >,
            Output = (),
        >,
{
    let slots: <R::Size as Geometry>::Layers<L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: launch::State<'_, R::Size, _, R::Place> = &mut places;
    launch(forward, (&mut *device, root, (), state, input))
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
    use furiosa_opt_models::models::decoder::attention::qwen3;
    use furiosa_opt_std::prelude::Topology;

    /// A launch of Qwen3-4B admits and plans a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_plan_the_compiled_context() -> io::Result<()> {
        type S = qwen3::Size<"4B">;
        let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
        // A request of `rows` rows ending at position `end`: its history reads block 0, and its
        // rows write their own blocks from `first`.
        let request = |rows: usize, end: usize, first: usize| -> io::Result<Request> {
            let cached = end - rows;
            let blocks = (0..end.div_ceil(Block::SIZE))
                .map(|at| (at.checked_sub(cached / Block::SIZE)).map_or(0, |own| first + own))
                .map(|block| block as u32)
                .collect();
            let ids = HbmBuffer::alloc(&device, rows * Rows::<i32, m![1]>::bytes())
                .map_err(io::Error::other)?;
            Ok(Request {
                rows: vec![blocks],
                cached,
                tokens: Rows::new(&ids, 0..rows)?,
                keep: Keep::Last,
                adapter: None,
                positions: None,
                mask: None,
                overrides: Vec::new(),
            })
        };
        for tiling in [Tiling::Adaptive, Tiling::Fixed] {
            let limits = limits::<S>(0, tiling);
            let context = limits.window;
            assert!(context > 40960, "{tiling:?}: {context} positions");
            // The rows every row of which the items hold over the whole context.
            let rows = limits.rows.min(<S as Decode>::Rows::SIZE);
            let cache = Cache::new(&device, &limits.cache, 2 + rows)?;
            let mut requests = vec![request(rows / 2, context, 0)?];
            for row in 0..rows / 2 {
                requests.push(request(1, context, 2 + row)?);
            }
            let batch = Batch::<Infallible>::new(&requests, &limits, &cache, &[])?;
            batch.operands::<
                launch::Capacity<S>,
                <S as Decode>::Reach,
                <S as Decode>::Sequences,
                KvHeads,
                <S as Geometry>::Groups,
                Head,
                launch::Waves<S>,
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
        let checkpoint = Checkpoint::new(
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

        let decoder = Decoder::new(&checkpoint, Options::new()).unwrap();
        assert_eq!(decoder.architecture(), "Qwen3ForCausalLM");
        assert_eq!(decoder.size(), "0.6B");
        assert_eq!(decoder.precision(), Dtype::BF16);
        assert_eq!(decoder.kv_cache(), Dtype::BF16);
        assert_eq!(decoder.chips(), 1);
        assert_eq!(decoder.tiling(), Tiling::Adaptive);
        assert_eq!(decoder.output(), Output::Tokens);
        assert!(decoder.adapters().is_some());
        assert_eq!(decoder.limits().cache.groups[0].layers, 0..28);

        let quantized = Decoder::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        assert_eq!(quantized.precision(), Dtype::F8_E4M3);
        assert_eq!(quantized.tiling(), Tiling::Fixed);
        assert!(quantized.adapters().is_none());

        assert!(matches!(
            Options::new().chips(0),
            Err(LoadError::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::new(&checkpoint, Options::new().chips(2).unwrap()),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::new(&checkpoint, Options::new().kv_cache(Dtype::F8_E4M3)),
            Err(LoadError::Unsupported { name, .. }) if name == "kv_cache"
        ));
        assert!(matches!(
            Decoder::new(&checkpoint, Options::new().layers(0..4)),
            Err(LoadError::Unsupported { name, .. }) if name == "layers"
        ));
        assert!(matches!(
            Decoder::new(
                &checkpoint,
                Options::new()
                    .quantization(Quantization::Fp8PerChannel)
                    .adapters()
            ),
            Err(LoadError::Unsupported { name, .. }) if name == "adapters"
        ));
    }

    /// `Decoder::config` mirrors compiled topology, limits, cache, and adapter capabilities.
    #[test]
    fn reports_decoder_config() {
        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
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

        let decoder = Decoder::new(&checkpoint, Options::new()).unwrap();
        let limits = decoder.limits();
        let config = decoder.config();
        assert_eq!(config.chips, 1);
        assert_eq!(config.context, limits.window);
        assert_eq!(config.tokens, limits.rows);
        assert_eq!(config.chunk, limits.rows);
        assert_eq!(config.shared, limits.rows);
        assert_eq!(config.positions, None);
        assert_eq!(config.overrides, None);
        assert!(config.taps.is_empty());
        assert_eq!(config.cache, limits.cache);
        assert_eq!(config.adapters, limits.adapters);

        let fixed = Decoder::new(
            &checkpoint,
            Options::new()
                .quantization(Quantization::Fp8PerTensor)
                .batch_invariant(),
        )
        .unwrap();
        let fixed_config = fixed.config();
        assert_eq!(fixed_config.tokens, fixed.limits().rows);
        assert_eq!(fixed_config.adapters, 0);
    }

    /// `Blocks` distinguishes stateless tables from sequence-bound deltas, and `Mirrors` tracks
    /// cross-chip coverage.
    #[test]
    fn tracks_blocks_and_mirrors() {
        let whole = Blocks::Whole(vec![vec![0, 1]]);
        assert_eq!(whole.rows(), &[vec![0, 1]]);
        assert_eq!(whole.sequence(), None);

        let started = Blocks::Started {
            sequence: 7,
            rows: vec![vec![2, 3]],
        };
        assert_eq!(started.rows(), &[vec![2, 3]]);
        assert_eq!(started.sequence(), Some(7));

        let appended = Blocks::Appended {
            sequence: 7,
            rows: vec![vec![4]],
        };
        assert_eq!(appended.rows(), &[vec![4]]);
        assert_eq!(appended.sequence(), Some(7));

        let mirrors = Mirrors {
            rows: vec![vec![vec![1, 2]], vec![Vec::new()]],
            cover: 32,
        };
        assert_eq!(mirrors.cover, 32);
        assert_eq!(mirrors.rows.len(), 2);
    }

    /// Device-backed decoder operands and outputs alias their HBM storage on clone without copies.
    #[test]
    fn aliases_device_operands() -> io::Result<()> {
        let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
        let make = |bytes: usize, shape: Vec<usize>, dtype: Dtype| -> io::Result<HbmTensor> {
            Ok(HbmTensor {
                buffer: HbmBuffer::alloc(&device, bytes).map_err(io::Error::other)?,
                shape,
                dtype,
            })
        };

        let host = Ids::from(vec![10, 20, 30]);
        assert!(matches!(host.clone(), Ids::Host(ref ids) if ids.as_slice() == [10, 20, 30]));

        let ids = make(16, vec![4], Dtype::I32)?;
        let ids_addr = ids.buffer.addr();
        let dev_input = Ids::from(ids);
        let cloned_input = dev_input.clone();
        assert!(matches!(
            cloned_input,
            Ids::Device(ref tensor)
                if tensor.buffer.addr() == ids_addr
                    && tensor.shape == [4]
                    && tensor.dtype == Dtype::I32
        ));

        let matrix = HbmBuffer::alloc(&device, 16).map_err(io::Error::other)?;
        let matrix_addr = matrix.addr();
        let attention = Attention {
            positions: Some(dev_input),
            mask: Some(Mask::Matrix(matrix)),
        };
        assert!(matches!(
            attention.clone().mask,
            Some(Mask::Matrix(ref buf)) if buf.addr() == matrix_addr
        ));
        assert!(matches!(Mask::Causal.clone(), Mask::Causal));
        assert!(matches!(
            Mask::Spans(vec![0..4]).clone(),
            Mask::Spans(ref spans) if spans.as_slice() == [0..4]
        ));

        let rows = make(64, vec![2, 16], Dtype::BF16)?;
        let rows_addr = rows.buffer.addr();
        let override_rows = Override { offset: 3, rows };
        let cloned_override = override_rows.clone();
        assert_eq!(cloned_override.offset, 3);
        assert_eq!(cloned_override.rows.buffer.addr(), rows_addr);

        let write = Cross::Write {
            rows: make(64, vec![2, 16], Dtype::BF16)?,
            mask: Some(make(16, vec![4, 4], Dtype::U8)?),
        };
        let media = Media {
            overrides: vec![override_rows],
            cross: Some(write),
        };
        assert!(matches!(
            media.clone().cross,
            Some(Cross::Write { mask: Some(_), .. })
        ));
        let reuse = Cross::Reuse { mask: None };
        assert!(matches!(reuse.clone(), Cross::Reuse { mask: None }));

        let state = State {
            restore: vec![1],
            save: vec![2],
            resume: true,
        };
        assert_eq!(state.clone(), state);
        assert_eq!(
            State::default(),
            State {
                restore: Vec::new(),
                save: Vec::new(),
                resume: false,
            }
        );

        let taps = make(64, vec![2, 16], Dtype::BF16)?;
        let taps_addr = taps.buffer.addr();
        assert!(matches!(
            Condition::Taps(taps).clone(),
            Condition::Taps(ref tensor) if tensor.buffer.addr() == taps_addr
        ));
        let feedback = make(64, vec![2, 16], Dtype::BF16)?;
        let feedback_addr = feedback.buffer.addr();
        assert!(matches!(
            Condition::Feedback(feedback).clone(),
            Condition::Feedback(ref tensor) if tensor.buffer.addr() == feedback_addr
        ));

        let tokens = make(16, vec![4], Dtype::I32)?;
        let token_addr = tokens.buffer.addr();
        let greedy = causal::Output::Tokens(tokens);
        assert_eq!(greedy.tokens().unwrap().buffer.addr(), token_addr);
        assert_eq!(greedy.clone().tokens().unwrap().buffer.addr(), token_addr);

        let logits = causal::Output::Logits(make(128, vec![4, 8], Dtype::F32)?);
        assert!(logits.tokens().is_none());
        assert!(matches!(logits.clone(), causal::Output::Logits(_)));

        let scored = causal::Output::Scored {
            tokens: make(16, vec![4], Dtype::I32)?,
            scores: make(128, vec![4, 8], Dtype::F32)?,
            vocab: 0..8,
            width: 8,
        };
        let scored_addr = scored.tokens().unwrap().buffer.addr();
        let cloned_scored = scored.clone();
        assert!(matches!(
            cloned_scored,
            causal::Output::Scored {
                ref tokens,
                ref vocab,
                width: 8,
                ..
            } if tokens.buffer.addr() == scored_addr && *vocab == (0..8)
        ));
        Ok(())
    }
}
