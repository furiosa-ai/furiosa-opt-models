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
//! - A framework serves every decoder as a `Served`, one object whatever its model: a call returns
//!   the kept rows as an `HbmTensor` of their dtype.
//! - A decoder serves requests as an `Instance`, with the tiling its load chose for its rows'
//!   attention: under `Tiling::Fixed` a row's values do not depend on the other rows of its calls.
//! - A logits call returns BF16-transported vocabulary scores (FP32 accumulations rounded once to
//!   BF16); host NumPy represents those values as FP32. A token call keeps device argmax and
//!   returns only IDs unless controls request scores.
//! - A call may run its requests with LoRA adapters: the caller's list of them, which a request
//!   names an adapter of by its index (`adapter`); the batch keeps the list it checked.
//! - A `Root` of the decoder family's catalog is a decoder of one launch a call: the host plans
//!   the rows' positions, cache slots, attention work and selected rows, and the launch writes the
//!   selected rows' outputs in kept order.

mod adapters;
mod batch;
mod cache;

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
use furiosa_opt_models::modules::language::{Classifier, Input, LogitsOutput, Selected};
use furiosa_opt_models::modules::lora::{self, Rank, States};
use furiosa_opt_models::ops::attention::full::paged::{Tiling, chunks::Masks};
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::linear::affine::Columns;
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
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
use std::sync::atomic::{AtomicU64, Ordering};

static QWEN3_LAYER_ZERO_CAPTURE: AtomicU64 = AtomicU64::new(0);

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
pub struct HbmTensor {
    pub buffer: HbmBuffer,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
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

    /// Returns vocabulary scores for each kept row in request and token order.
    /// Decoders without a supported vocabulary projection refuse this path by default because
    /// `call` may return tokens, classifier scores, or hidden rows without a causal head. A
    /// decoder with a supported causal vocabulary projection overrides this method.
    fn logits(
        &self,
        _device: &mut Device,
        _layers: &mut Self::Layers,
        _batch: Batch<'_, Self::Adapter>,
        _tiling: Tiling,
    ) -> impl Future<Output = io::Result<HbmTensor>> + Send {
        async {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the decoder returns no vocabulary logits",
            ))
        }
    }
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

    /// Returns vocabulary scores for `requests` on `cache`; a model without a causal vocabulary
    /// head refuses the call.
    fn logits<'a>(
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

    fn logits<'a>(
        &'a self,
        device: &'a mut Device,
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
            decoder.logits(device, &mut layers, batch, self.tiling).await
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

    /// Run `requests` on `cache` using caller-owned `weights` and `adapters`, returning vocabulary
    /// scores for every kept row.
    pub fn logits<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        cache: &'a Cache,
        requests: &'a [Request],
        adapters: &'a [Option<&'a Adapter>],
    ) -> Pin<Box<dyn Future<Output = io::Result<HbmTensor>> + Send + 'a>> {
        self.served
            .logits(device, weights, cache, requests, adapters)
    }
}

/// A root of the decoder family's catalog, which a call launches once: of the size `Size`, writing
/// each selected row's output, `Row` elements, into `Place` in order, its projections running
/// with the adapters `Adapting` gives.
pub trait Root {
    /// Whether this root uses the ordinary row-scaled Qwen layer-zero diagnostic sidecar.
    const QWEN3_LAYER_ZERO_CAPTURE: bool = false;
    type Size: Geometry + Decode + 'static;
    type Place: Place;
    /// State-place specialization used only for vocabulary score requests.
    type LogitsPlace: LogitsPlace;
    type Row: M;
    type Adapting: Adapting<Self::Size>;
}

/// The causal model writes the selected rows' tokens; its projections' form runs its adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root
    for ForCausalLM<S, launch::Over<S, B, P>, LmHead<S, Hbm>, P>
{
    const QWEN3_LAYER_ZERO_CAPTURE: bool = true;
    type Size = S;
    type Place = launch::Tokens<S>;
    type LogitsPlace = LogitsOutput<launch::Capacity<S>, <S as Geometry>::Vocabulary>;
    type Row = m![1];
    type Adapting = P;
}

/// The base model writes the selected rows' hidden values; its projections' form runs its
/// adapters.
impl<S: Geometry + Decode + 'static, B, P: Adapting<S>> Root for launch::Over<S, B, P> {
    type Size = S;
    type Place = launch::Values<S>;
    type LogitsPlace = Self::Place;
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
    type LogitsPlace = Self::Place;
    type Row = m![{ Symbol<Columns> }];
    type Adapting = Infallible;
}

/// Block-scaled FP8 Qwen3-8B writes the selected rows' tokens; it runs no adapter.
impl Root for fp8::ForCausalLM {
    type Size = Size8B;
    type Place = launch::Tokens<Size8B>;
    type LogitsPlace = LogitsOutput<launch::Capacity<Size8B>, <Size8B as Geometry>::Vocabulary>;
    type Row = m![1];
    type Adapting = Infallible;
}

/// NVFP4 Llama 3.1 8B writes the selected rows' tokens; it runs no adapter.
impl<M: llama::nvfp4::Mode> Root for llama::nvfp4::ForCausalLM<M> {
    type Size = llama::nvfp4::Size;
    type Place = launch::Tokens<llama::nvfp4::Size>;
    type LogitsPlace = LogitsOutput<
        launch::Capacity<llama::nvfp4::Size>,
        <llama::nvfp4::Size as Geometry>::Vocabulary,
    >;
    type Row = m![1];
    type Adapting = Infallible;
}

impl Root for llama::fp8::ForCausalLM {
    type Size = llama::fp8::Size;
    type Place = launch::Tokens<llama::fp8::Size>;
    type LogitsPlace = LogitsOutput<
        launch::Capacity<llama::fp8::Size>,
        <llama::fp8::Size as Geometry>::Vocabulary,
    >;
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

/// A launch-state value that may carry vocabulary scores instead of the root's normal output.
pub trait LogitsPlace: DeviceSend {
    /// Whether this root has a causal vocabulary projection.
    const SUPPORTED: bool = false;

    /// Allocate the dynamic score buffer before the cache-writing launch.
    fn allocate(_: &mut Device, _: usize) -> io::Result<(Self, HbmBuffer)>
    where
        Self: Sized,
    {
        Err(unsupported_logits())
    }

    /// Finish a score buffer after its launch was accepted.
    fn into_logits(self, _: HbmBuffer) -> io::Result<HbmTensor>
    where
        Self: Sized,
    {
        Err(unsupported_logits())
    }

    /// Allocate an empty score result for a call that keeps no rows.
    fn empty(_: &Device) -> io::Result<HbmTensor> {
        Err(unsupported_logits())
    }
}

fn unsupported_logits() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "the decoder returns no vocabulary logits",
    )
}

impl<P: Place> LogitsPlace for P {}

impl<Capacity: AxisName, Vocabulary: AxisName> LogitsPlace for LogitsOutput<Capacity, Vocabulary> {
    const SUPPORTED: bool = true;

    fn allocate(device: &mut Device, rows: usize) -> io::Result<(Self, HbmBuffer)> {
        let capacity = LogitsOutput::<Capacity, Vocabulary>::capacity_rows(rows)?;
        let bytes = capacity
            .checked_mul(Vocabulary::SIZE)
            .and_then(|size| size.checked_mul(std::mem::size_of::<bf16>()))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "logits size overflows"))?;
        let buffer = HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?;
        LogitsOutput::new(buffer, rows)
    }

    fn into_logits(self, buffer: HbmBuffer) -> io::Result<HbmTensor> {
        let (buffer, rows) = self.finish_after_launch(buffer)?;
        Ok(HbmTensor {
            buffer,
            shape: vec![rows, Vocabulary::SIZE],
            dtype: dtype::<bf16>()?,
        })
    }

    fn empty(device: &Device) -> io::Result<HbmTensor> {
        Ok(HbmTensor {
            buffer: HbmBuffer::alloc(device, 0).map_err(io::Error::other)?,
            shape: vec![0, Vocabulary::SIZE],
            dtype: dtype::<bf16>()?,
        })
    }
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

/// A call's staged input, its typed operands, and any adapter selections left in the read array.
struct PreparedCall<S: Geometry + Decode + 'static> {
    staged: Staged<launch::Capacity<S>, Tables<launch::Capacity<S>, <S as Decode>::Windows>, Chip>,
    operands: launch::Operands<S>,
    adapter_views: Vec<HbmBuffer>,
}

/// Stages the request once for either token or score output; output allocation stays with caller.
async fn prepare_call<S: Geometry + Decode + 'static, A>(
    device: &mut Device,
    batch: &Batch<'_, A>,
    tiling: Tiling,
) -> io::Result<PreparedCall<S>> {
    let mut reads = batch.operands::<
        launch::Capacity<S>,
        <S as Decode>::Reach,
        <S as Decode>::Sequences,
        KvHeads,
        <S as Geometry>::Groups,
        Head,
        launch::Waves<S>,
        <S as Decode>::Windows,
    >(0, tiling)?;
    if let Some(binding) = batch.adapters() {
        reads.extend(binding.selections::<launch::Capacity<S>, Rank<1>>());
        reads.extend(binding.selections::<launch::Capacity<S>, Rank<2>>());
    }
    let masks = Masks::<<S as Decode>::Windows>::new(device).await?;
    let (staged, views) = batch
        .stage::<launch::Capacity<S>, Tables<launch::Capacity<S>, <S as Decode>::Windows>, Chip>(
            device,
            &reads,
            (0, Table::Blocks),
        )
        .await?;
    let mut views = views.into_iter();
    let operands: launch::Operands<S> = {
        let mut next = || {
            views
                .next()
                .ok_or_else(|| io::Error::other("a read array is missing"))
        };
        key_value::Operands {
            batch: key_value::Batch {
                positions: alias(&next()?, ..)?,
                slot: alias(&next()?, ..)?,
            },
            work: launch::Work::<S>::bind(&mut next, &masks)?,
            selected: Selected {
                live: alias(&next()?, ..)?,
                rows: alias(&next()?, ..)?,
            },
            slots: PhantomData,
        }
    };
    Ok(PreparedCall {
        staged,
        operands,
        adapter_views: views.collect(),
    })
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
    for<'i, 'a, 's, 'b> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<
                's,
                R::Size,
                launch::Stack<'b, <R::Size as Geometry>::Layers<launch::Layer>>,
                R::LogitsPlace,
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
                R::LogitsPlace,
            >,
            Output = (),
        >,
{
    const OUTPUT: Output = <R::Place as Place>::OUTPUT;
    const ADAPTERS: usize = <R::Adapting as Adapting<R::Size>>::ADAPTERS;
    type Output = Rows<<R::Place as Place>::Scalar, R::Row>;
    type Layers = Blocks<KvHeads, Head>;
    type Adapter = <R::Adapting as Adapting<R::Size>>::Adapter;

    fn limits(tiling: Tiling) -> Limits {
        limits::<R::Size>(Self::ADAPTERS, tiling)
    }

    fn layers(storage: &[HbmBuffer]) -> io::Result<Self::Layers> {
        let layers = (storage.iter())
            .map(|layer| layer.alias(..).map_err(io::Error::other))
            .collect::<io::Result<Vec<_>>>()?;
        Blocks::from_buffers(layers)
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
            let PreparedCall {
                staged,
                operands,
                adapter_views,
            } = prepare_call::<R::Size, _>(device, &batch, tiling).await?;
            let tokens: launch::Ids<R::Size> = alias(&staged.tokens, ..)?;
            let mut input: launch::Input<'_, R::Size> = Input::new(tokens, staged.count, &operands);
            let place: R::Place = DeviceOutput::alloc(device).map_err(io::Error::other)?;
            let place = match batch.adapters() {
                None => {
                    let slots = (0..<R::Size as Geometry>::LAYERS)
                        .map(|_| <launch::Layer>::default())
                        .collect();
                    submit(device, root, &mut input, (layers, slots), place)?
                }
                Some(binding) => {
                    let mut views = adapter_views.into_iter();
                    let mut next = || {
                        views
                            .next()
                            .ok_or_else(|| io::Error::other("a read array is missing"))
                    };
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

    fn logits(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Batch<'_, Self::Adapter>,
        tiling: Tiling,
    ) -> impl Future<Output = io::Result<HbmTensor>> + Send {
        let root = self;
        async move {
            if !<R::LogitsPlace as LogitsPlace>::SUPPORTED {
                return Err(unsupported_logits());
            }
            if batch.kept().is_empty() {
                let empty = R::LogitsPlace::empty(device)?;
                let _ = root.call(device, layers, batch, tiling).await?;
                return Ok(empty);
            }
            let diagnostic_directory = R::QWEN3_LAYER_ZERO_CAPTURE
                .then(|| std::env::var_os("FURIOSA_OPT_QWEN3_LAYER0_CAPTURE"))
                .flatten()
                .map(std::path::PathBuf::from);
            let diagnostic_rows = batch.rows();
            // Finish the typed launch before awaiting diagnostic readback.
            let (logits, captures) = {
                let PreparedCall {
                    staged,
                    operands,
                    adapter_views,
                } = prepare_call::<R::Size, _>(device, &batch, tiling).await?;
                let tokens: launch::Ids<R::Size> = alias(&staged.tokens, ..)?;
                let mut input: launch::Input<'_, R::Size> =
                    Input::new(tokens, staged.count, &operands);
                let mut diagnostics = if diagnostic_directory.is_some() && diagnostic_rows > 1 {
                    Some(launch::Diagnostics::<R::Size>::allocate(device)?)
                } else {
                    None
                };
                if let Some(trace) = diagnostics.as_mut() {
                    input.extra_mut().attach(trace);
                }
                let kept = batch.kept().len();
                let (place, buffer) = R::LogitsPlace::allocate(device, kept)?;
                let place = match batch.adapters() {
                    None => {
                        let slots = (0..<R::Size as Geometry>::LAYERS)
                            .map(|_| <launch::Layer>::default())
                            .collect();
                        submit_and_wait(device, root, &mut input, (layers, slots), place)?
                    }
                    Some(binding) => {
                        let mut views = adapter_views.into_iter();
                        let mut next = || {
                            views
                                .next()
                                .ok_or_else(|| io::Error::other("a read array is missing"))
                        };
                        let selections = (
                            adapters::selected::<launch::Capacity<R::Size>, Rank<1>>(&mut next)?,
                            adapters::selected::<launch::Capacity<R::Size>, Rank<2>>(&mut next)?,
                        );
                        let held = binding.held();
                        let slots = (0..<R::Size as Geometry>::LAYERS)
                            .map(|at| -> launch::Layer<Held<'_, R>> {
                                let states = <R::Adapting as Adapting<R::Size>>::states(
                                    held,
                                    at,
                                    &selections,
                                );
                                (Default::default(), states)
                            })
                            .collect();
                        submit_and_wait(device, root, &mut input, (layers, slots), place)?
                    }
                };
                drop(input);
                let captures = diagnostics.map(|trace| {
                    [
                        trace.rotated_query.into_buffer(),
                        trace.attention_output.into_buffer(),
                        trace.mlp_output.into_buffer(),
                    ]
                });
                (place.into_logits(buffer)?, captures)
            };
            if let (Some(directory), Some(trace)) = (diagnostic_directory, captures.as_ref()) {
                write_qwen3_layer_zero_capture::<R::Size>(
                    device,
                    trace,
                    &directory,
                    diagnostic_rows,
                )
                .await?;
            }
            Ok(logits)
        }
    }
}

/// Saves the opt-in raw BF16 sidecars written by the ordinary Qwen launch scheduler.
async fn write_qwen3_layer_zero_capture<S: Geometry + Decode + 'static>(
    device: &mut Device,
    trace: &[HbmBuffer; 3],
    directory: &std::path::Path,
    rows: usize,
) -> io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let sequence = QWEN3_LAYER_ZERO_CAPTURE.fetch_add(1, Ordering::Relaxed);
    let stem = format!("qwen3-layer0-{}-{sequence}", std::process::id());
    let [rotated_query, attention_output, mlp_output] = trace;
    write_bf16_capture(
        device,
        rotated_query,
        &directory.join(format!("{stem}-rotated-query.bf16")),
    )
    .await?;
    write_bf16_capture(
        device,
        attention_output,
        &directory.join(format!("{stem}-attention-output.bf16")),
    )
    .await?;
    write_bf16_capture(
        device,
        mlp_output,
        &directory.join(format!("{stem}-mlp-output.bf16")),
    )
    .await?;
    let metadata = serde_json::json!({
        "valid_rows": rows,
        "rotated_query_buffer_shape": [
            <S as Decode>::Reach::SIZE,
            <S as Geometry>::KvHeads::SIZE,
            <S as Geometry>::Groups::SIZE,
            <S as Geometry>::Head::SIZE,
        ],
        "attention_output_buffer_shape": [
            <S as Decode>::Reach::SIZE,
            <S as Geometry>::KvHeads::SIZE,
            <S as Geometry>::Groups::SIZE,
            <S as Geometry>::Head::SIZE,
        ],
        "mlp_output_buffer_shape": [
            <S as Decode>::Capacity::SIZE,
            <S as Geometry>::Hidden::SIZE,
        ],
        "dtype": "bf16",
        "layout": "files contain full compiled buffers in each HBM mapping order; use valid_rows for the initialized prefix",
        "query_semantics": "rotated query rows before attention",
        "attention_semantics": "attention context before output projection",
        "mlp_semantics": "down-projection branch after row exchange and before residual addition",
        "mlp_layout": "Blocked<Hidden, Capacity>",
    });
    std::fs::write(
        directory.join(format!("{stem}.json")),
        serde_json::to_vec_pretty(&metadata).map_err(io::Error::other)?,
    )?;
    Ok(())
}

async fn write_bf16_capture(
    device: &mut Device,
    tensor: &HbmBuffer,
    destination: &std::path::Path,
) -> io::Result<()> {
    let bytes: HostBuffer = tensor
        .to_host(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    std::fs::write(destination, &*bytes)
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
                bytes: Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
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

/// One launch of `root`, writing its selected output to `place` once the device accepts it.
fn submit<'i, 'a, 'b, R, L, O>(
    device: &mut Device,
    root: &R,
    input: &'i mut launch::Input<'a, R::Size>,
    (blocks, slots): (&'b mut Blocks<KvHeads, Head>, Vec<L>),
    place: O,
) -> io::Result<O>
where
    R: Root + DeviceSend,
    O: DeviceSend,
    <R::Size as Geometry>::Layers<L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<'s, R::Size, launch::Stack<'b, <R::Size as Geometry>::Layers<L>>, O>,
            Output = (),
        >,
{
    let slots: <R::Size as Geometry>::Layers<L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: launch::State<'_, R::Size, _, O> = &mut places;
    launch(forward, (&mut *device, root, (), state, input))
        .output(&mut ())
        .submit()
        .accepted()
        .map(drop)
        .map_err(io::Error::other)?;
    Ok(places.1)
}

/// Submit a logits launch and retain its result until every score write has completed.
fn submit_and_wait<'i, 'a, 'b, R, L, O>(
    device: &mut Device,
    root: &R,
    input: &'i mut launch::Input<'a, R::Size>,
    (blocks, slots): (&'b mut Blocks<KvHeads, Head>, Vec<L>),
    place: O,
) -> io::Result<O>
where
    R: Root + DeviceSend,
    O: DeviceSend,
    <R::Size as Geometry>::Layers<L>: TryFrom<Vec<L>> + DeviceSend,
    for<'s> R: Module<
            &'i mut launch::Input<'a, R::Size>,
            (),
            launch::State<'s, R::Size, launch::Stack<'b, <R::Size as Geometry>::Layers<L>>, O>,
            Output = (),
        >,
{
    let slots: <R::Size as Geometry>::Layers<L> =
        (slots.try_into()).unwrap_or_else(|_| unreachable!("a launch holds a slot for each layer"));
    let hidden = DeviceOutput::alloc(device).map_err(io::Error::other)?;
    let mut places = (((hidden, (blocks, slots)), ()), place);
    let state: launch::State<'_, R::Size, _, O> = &mut places;
    let work = launch(forward, (&mut *device, root, (), state, input))
        .output(&mut ())
        .submit()
        .accepted()
        .map_err(io::Error::other)?;
    crate::residency::block_on(work)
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
}
