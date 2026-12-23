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
//! - An `Instance` pairs a typed `Model` with a tiling for direct Rust `AsyncModule` calls.
//! - A call may run its requests with LoRA adapters: the caller's list of them, which a request
//!   names an adapter of by its index (`adapter`); the batch keeps the list it checked.
//! - A `Root` of the decoder family's catalog is a decoder of one launch a call: the host plans
//!   the rows' positions, cache slots, attention work and selected rows, and the launch writes the
//!   selected rows' outputs in kept order.

mod adapters;
mod batch;
pub mod cache;
mod kinds;

pub use adapters::{Adapter, Binding, Loader, SLOTS};
pub use batch::{Plan, Rows, Staged, Table};
pub use cache::{Cache, Group, Kind, Pool, Spec};
pub use kinds::{CausalLM, Classifier, classifier};

use crate::load::{self, Quantization};
use crate::registry::{Class, Implementation};
use crate::transfer::Transfer;
use crate::{AsyncModule, Checkpoint, Load, LoadError, forward};
use furiosa_opt_models::Module;
use furiosa_opt_models::load::Context;
use furiosa_opt_models::models::decoder::attention::qwen3::{LmHead, fp8};
use furiosa_opt_models::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads, llama,
};
use furiosa_opt_models::models::decoder::form;
use furiosa_opt_models::models::decoder::launch;
use furiosa_opt_models::modules::attention::key_value;
use furiosa_opt_models::modules::language::{
    Classifier as LanguageClassifier, Input as LanguageInput, Selected,
};
use furiosa_opt_models::modules::lora::{self, Rank, States};
use furiosa_opt_models::ops::attention::full::paged::{Tiling, chunks::Masks};
use furiosa_opt_models::ops::index::table::BlockIndex;
use furiosa_opt_models::ops::linear::affine::{COLUMNS, Columns};
use furiosa_opt_models::specialize::attention::Decode;
use furiosa_opt_models::tensor::cache::{Block, Blocks as CacheBlocks};
use furiosa_opt_models::tensor::memory::{Dtype, Hbm, Host, Storage, Tensor, alias, dtype};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::pin::Pin;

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
    pub cache: Spec,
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
    pub cache: Spec,
    pub adapters: usize,
}

/// Embedding rows (2D BF16 `[count, hidden]`) or token IDs (1D I32 `[count]`) overriding appended
/// batch rows starting at `offset`.
#[derive(Clone, Debug)]
pub struct Override {
    pub offset: usize,
    pub rows: Tensor<Hbm>,
}

/// Flat batch input: token IDs, token IDs with multimodal overrides, or raw embeddings.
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
#[derive(Clone, Debug, Default)]
pub enum Position {
    #[default]
    Sequential,
    Explicit(Tensor<Hbm>),
}

/// Attention visibility mask for a sequence's appended rows.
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
pub struct Batch<S = Sequence> {
    pub input: Input,
    pub position: Position,
    pub sequences: Vec<S>,
}

/// Per-sequence sampling parameters for causal decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub uniform: f32,
    pub banned: Vec<i32>,
}

/// Intermediate-layer tap or feedback conditioning tensor.
#[derive(Clone, Debug)]
pub enum Condition {
    Taps(Tensor<Hbm>),
    Feedback(Tensor<Hbm>),
}

/// Causal language model output types.
pub mod causal {
    use crate::{Hbm, Tensor};
    use std::ops::Range;

    /// Causal language model output under a single completion.
    #[derive(Debug)]
    pub enum Output {
        /// Greedy token IDs `[kept]` in I32.
        Tokens(Tensor<Hbm>),
        /// Unnormalized vocabulary logits `[kept, vocab]`.
        Logits(Tensor<Hbm>),
        /// Greedy token IDs `[kept]` in I32 plus per-chip FP32 vocabulary shard scores.
        Scored {
            tokens: Tensor<Hbm>,
            scores: Tensor<Hbm>,
            /// Global token ID range owned by each chip shard.
            vocab: Range<usize>,
            /// Non-padded vocabulary columns.
            width: usize,
        },
    }

    impl Output {
        /// Greedy token IDs carried by [`Output::Tokens`] or [`Output::Scored`], or `None` for
        /// [`Output::Logits`].
        pub fn tokens(&self) -> Option<&Tensor<Hbm>> {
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
impl<T: Scalar, Row: M> TryFrom<Rows<T, Row>> for Tensor<Hbm> {
    type Error = io::Error;

    fn try_from(rows: Rows<T, Row>) -> io::Result<Self> {
        let shape = match Row::SIZE {
            1 => vec![rows.len()],
            width => vec![rows.len(), width],
        };
        Ok(Tensor::<Hbm>::new(rows.into_buffer(), shape, dtype::<T>()?))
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
    type Output: TryInto<Tensor<Hbm>, Error = io::Error>;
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

    /// Open `checkpoint` in `Storage` as a tier-typed adapter of this decoder without a device.
    fn open_adapter(_: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    /// Load `checkpoint` into HBM as a tier-typed adapter supporting host/HBM transfer.
    fn load_adapter(
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Adapter<Hbm>, LoadError> {
        Ok(Adapter::new(Self::adapter(checkpoint, device)?))
    }

    /// Launches the call `batch` plans on `layers`, with the adapters it binds, its rows'
    /// attention tiled as `tiling` says, returning once the device accepted them.
    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Plan<'_, Self::Adapter>,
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

/// Appends each sequence's tokens to the cache and returns the rows it keeps, by sequence and then
/// position, once the device accepted the launches tiled as the instance says; an invalid batch
/// fails before any launch.
impl<'b, 'c, D: Model> AsyncModule<&'b Batch, (), &'c Cache> for Instance<D> {
    type Output = D::Output;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        batch: &'b Batch,
    ) -> io::Result<D::Output> {
        let limits = D::limits(self.tiling);
        let plan = Plan::new(device, batch, &limits, cache)?;
        let mut layers = cache.lend(D::layers)?;
        self.decoder
            .call(device, &mut layers, plan, self.tiling)
            .await
    }
}

/// Host-tier loaded decoder weights supporting HBM upload and checkpoint deltas.
pub(crate) trait LoadedHost: Send + Sync {
    fn limits(&self) -> Limits;

    fn output(&self) -> Output;

    fn adapters(&self) -> Option<adapters::Loader>;

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError>;

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Loaded>, LoadError>;

    fn replace(&self, delta: &Checkpoint) -> Result<Box<dyn LoadedHost>, LoadError>;
}

/// A decoder's loaded HBM weights with its execution contract and forward pass.
pub(crate) trait Loaded: Send + Sync {
    fn limits(&self) -> Limits;

    fn output(&self) -> Output;

    fn adapters(&self) -> Option<adapters::Loader>;

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError>;

    fn to_host(&self, device: &mut Device) -> Result<Box<dyn LoadedHost>, LoadError>;

    fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Loaded>, LoadError>;

    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError>;

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = io::Result<Tensor<Hbm>>> + Send + 'a>>;
}

/// A stateless decoder executable as a framework serves it, one object whatever its model.
pub(crate) trait Served: Send + Sync {
    fn limits(&self) -> Limits;

    /// What a call returns of each kept row.
    fn output(&self) -> Output;

    /// How the decoder loads the adapters its calls run with; none for a decoder that runs none.
    fn adapters(&self) -> Option<adapters::Loader>;

    /// Open `checkpoint` in `Storage` as a tier-typed adapter of this decoder.
    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError>;

    /// Stage this decoder's weights strictly from `checkpoint` at `scope` into host memory.
    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn LoadedHost>, LoadError>;

    /// Load this decoder's weights strictly from `checkpoint` at `scope` into HBM of `device`.
    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn Loaded>, LoadError>;
}

struct LoadedHostDecoder<D, H> {
    decoder: H,
    tiling: Tiling,
    scope: &'static str,
    quantization: Option<Quantization>,
    _hbm: PhantomData<fn() -> D>,
}

struct LoadedDecoder<D, H> {
    decoder: D,
    tiling: Tiling,
    scope: &'static str,
    quantization: Option<Quantization>,
    _host: PhantomData<fn() -> H>,
}

fn adapter_loader<D: Model>() -> Option<adapters::Loader> {
    (D::ADAPTERS > 0).then_some(D::load_adapter)
}

impl<D, H> LoadedHost for LoadedHostDecoder<D, H>
where
    D: Model + for<'a> Load<&'a H> + for<'a, 's> Load<(&'a D, &'s Checkpoint)> + 'static,
    for<'t, 's> &'t mut D: Load<(&'t mut D, &'s Checkpoint)>,
    H: for<'a> Load<&'a D> + for<'a, 's> Load<(&'a H, &'s Checkpoint)> + Send + Sync + 'static,
    for<'t, 's> &'t mut H: Load<(&'t mut H, &'s Checkpoint)>,
{
    fn limits(&self) -> Limits {
        D::limits(self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        adapter_loader::<D>()
    }

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        D::open_adapter(checkpoint)
    }

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Loaded>, LoadError> {
        let decoder = D::load(&mut Context::new(device), &self.decoder)?;
        Ok(Box::new(LoadedDecoder::<D, H> {
            decoder,
            tiling: self.tiling,
            scope: self.scope,
            quantization: self.quantization,
            _host: PhantomData,
        }))
    }

    fn replace(&self, delta: &Checkpoint) -> Result<Box<dyn LoadedHost>, LoadError> {
        load::read_quantized(delta, self.quantization, |source| {
            let mut context = Context::new(None);
            let decoder =
                context.field("", self.scope, |cx| H::load(cx, (&self.decoder, source)))?;
            Ok(Box::new(LoadedHostDecoder::<D, H> {
                decoder,
                tiling: self.tiling,
                scope: self.scope,
                quantization: self.quantization,
                _hbm: PhantomData,
            }) as Box<dyn LoadedHost>)
        })
    }
}

impl<D, H> Loaded for LoadedDecoder<D, H>
where
    D: Model + for<'a> Load<&'a H> + for<'a, 's> Load<(&'a D, &'s Checkpoint)> + 'static,
    for<'t, 's> &'t mut D: Load<(&'t mut D, &'s Checkpoint)>,
    H: for<'a> Load<&'a D> + for<'a, 's> Load<(&'a H, &'s Checkpoint)> + Send + Sync + 'static,
    for<'t, 's> &'t mut H: Load<(&'t mut H, &'s Checkpoint)>,
{
    fn limits(&self) -> Limits {
        D::limits(self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        adapter_loader::<D>()
    }

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        D::open_adapter(checkpoint)
    }

    fn to_host(&self, device: &mut Device) -> Result<Box<dyn LoadedHost>, LoadError> {
        let decoder = H::load(&mut Context::new(device), &self.decoder)?;
        Ok(Box::new(LoadedHostDecoder::<D, H> {
            decoder,
            tiling: self.tiling,
            scope: self.scope,
            quantization: self.quantization,
            _hbm: PhantomData,
        }))
    }

    fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Loaded>, LoadError> {
        load::read_quantized(delta, self.quantization, |source| {
            let mut context = Context::new(device);
            let decoder =
                context.field("", self.scope, |cx| D::load(cx, (&self.decoder, source)))?;
            Ok(Box::new(LoadedDecoder::<D, H> {
                decoder,
                tiling: self.tiling,
                scope: self.scope,
                quantization: self.quantization,
                _host: PhantomData,
            }) as Box<dyn Loaded>)
        })
    }

    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        load::read_quantized(delta, self.quantization, |source| {
            let mut context = Context::new(device);
            context.field("", self.scope, |cx| {
                <&mut D as Load<(&mut D, &Checkpoint)>>::load(cx, (&mut self.decoder, source))
                    .map(|_| ())
            })
        })
    }

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = io::Result<Tensor<Hbm>>> + Send + 'a>> {
        Box::pin(async move {
            let limits = D::limits(self.tiling);
            let plan = Plan::new(device, batch, &limits, cache)?;
            let mut layers = cache.lend(D::layers)?;
            let rows = self
                .decoder
                .call(device, &mut layers, plan, self.tiling)
                .await?;
            rows.try_into()
        })
    }
}

pub(crate) struct Stateless<D, H> {
    tiling: Tiling,
    _marker: PhantomData<fn() -> (D, H)>,
}

impl<D, H> Stateless<D, H> {
    pub(crate) fn new(tiling: Tiling) -> Self {
        Self {
            tiling,
            _marker: PhantomData,
        }
    }
}

impl<D, H> Served for Stateless<D, H>
where
    D: for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a H>
        + for<'a, 's> Load<(&'a D, &'s Checkpoint)>
        + Model
        + 'static,
    for<'t, 's> &'t mut D: Load<(&'t mut D, &'s Checkpoint)>,
    H: for<'a> Load<&'a Checkpoint>
        + for<'a> Load<&'a D>
        + for<'a, 's> Load<(&'a H, &'s Checkpoint)>
        + Send
        + Sync
        + 'static,
    for<'t, 's> &'t mut H: Load<(&'t mut H, &'s Checkpoint)>,
{
    fn limits(&self) -> Limits {
        D::limits(self.tiling)
    }

    fn output(&self) -> Output {
        D::OUTPUT
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        adapter_loader::<D>()
    }

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        D::open_adapter(checkpoint)
    }

    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn LoadedHost>, LoadError> {
        load::read_quantized(checkpoint, quantization, |source| {
            let mut context = Context::new(None);
            let decoder = context.field("", scope, |cx| H::load(cx, source))?;
            Ok(Box::new(LoadedHostDecoder::<D, H> {
                decoder,
                tiling: self.tiling,
                scope,
                quantization,
                _hbm: PhantomData,
            }) as Box<dyn LoadedHost>)
        })
    }

    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn Loaded>, LoadError> {
        load::read_quantized(checkpoint, quantization, |source| {
            let mut context = Context::new(device);
            let decoder = context.field("", scope, |cx| D::load(cx, source))?;
            Ok(Box::new(LoadedDecoder::<D, H> {
                decoder,
                tiling: self.tiling,
                scope,
                quantization,
                _host: PhantomData,
            }) as Box<dyn Loaded>)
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

enum Backing {
    Storage {
        served: Box<dyn Served>,
        checkpoint: Checkpoint,
    },
    Host(Box<dyn LoadedHost>),
    Hbm(load::HbmWeights<Box<dyn Loaded>>),
}

impl Backing {
    fn storage(&self) -> (&dyn Served, &Checkpoint) {
        match self {
            Self::Storage { served, checkpoint } => (served.as_ref(), checkpoint),
            Self::Host(_) | Self::Hbm(_) => unreachable!("storage tier holds a checkpoint"),
        }
    }

    fn host(&self) -> &dyn LoadedHost {
        match self {
            Self::Host(loaded) => loaded.as_ref(),
            Self::Storage { .. } | Self::Hbm(_) => unreachable!("host tier holds host weights"),
        }
    }

    fn hbm(&self) -> &load::HbmWeights<Box<dyn Loaded>> {
        match self {
            Self::Hbm(loaded) => loaded,
            Self::Storage { .. } | Self::Host(_) => unreachable!("HBM tier holds loaded weights"),
        }
    }

    fn hbm_mut(&mut self) -> &mut load::HbmWeights<Box<dyn Loaded>> {
        match self {
            Self::Hbm(loaded) => loaded,
            Self::Storage { .. } | Self::Host(_) => unreachable!("HBM tier holds loaded weights"),
        }
    }

    fn limits(&self) -> Limits {
        match self {
            Self::Storage { served, .. } => served.limits(),
            Self::Host(loaded) => loaded.limits(),
            Self::Hbm(loaded) => loaded.get().limits(),
        }
    }

    fn output(&self) -> Output {
        match self {
            Self::Storage { served, .. } => served.output(),
            Self::Host(loaded) => loaded.output(),
            Self::Hbm(loaded) => loaded.get().output(),
        }
    }

    fn adapters(&self) -> Option<adapters::Loader> {
        match self {
            Self::Storage { served, .. } => served.adapters(),
            Self::Host(loaded) => loaded.adapters(),
            Self::Hbm(loaded) => loaded.get().adapters(),
        }
    }

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        match self {
            Self::Storage { served, .. } => served.open_adapter(checkpoint),
            Self::Host(loaded) => loaded.open_adapter(checkpoint),
            Self::Hbm(loaded) => loaded.get().open_adapter(checkpoint),
        }
    }
}

fn checked_labels(name: &str, count: usize) -> Result<usize, LoadError> {
    if !(1..=COLUMNS).contains(&count) {
        return Err(LoadError::Unsupported {
            name: name.into(),
            reason: format!("{count} labels, a head compiles 1 to {COLUMNS}"),
        });
    }
    Ok(count)
}

fn explicit_labels(
    checkpoint: &Checkpoint,
    scope: &str,
) -> Result<Option<(String, usize)>, LoadError> {
    let config = checkpoint.config();
    let invalid = |name: &str, reason: String| LoadError::InvalidData {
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
                return Err(LoadError::Unsupported {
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

fn score_labels(checkpoint: &Checkpoint, scope: &str) -> Result<usize, LoadError> {
    let config = checkpoint.config();
    let (name, count) = match explicit_labels(checkpoint, scope)? {
        Some(found) => found,
        None => match config.get("num_labels") {
            Some(value) if !value.is_null() => {
                let count = value
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| LoadError::InvalidData {
                        name: "config.json:num_labels".into(),
                        reason: format!("{value} is no label count"),
                    })?;
                ("config.json:num_labels".into(), count)
            }
            _ => match config.get("id2label") {
                Some(value) if !value.is_null() => {
                    let count = value.as_object().map(serde_json::Map::len).ok_or_else(|| {
                        LoadError::InvalidData {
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

/// Decoder root parameterized by memory tier ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Decoder<M = Hbm> {
    architecture: &'static str,
    implementation: &'static Implementation,
    scope: &'static str,
    precision: Dtype,
    kv_cache: Dtype,
    chips: usize,
    tiling: Tiling,
    quantization: Option<Quantization>,
    num_labels: Option<usize>,
    config: Config,
    backing: Backing,
    _tier: PhantomData<M>,
}

impl Decoder<Storage> {
    /// Select and validate a decoder implementation from `checkpoint`'s config and `options`,
    /// reading no weights and requiring no device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        load::read_quantized(checkpoint, options.quantization, |source| {
            let (architecture, implementations) =
                load::resolve_architecture(source, options.architecture)?;
            let precision = load::precision(source, false)?;
            let (implementation, scope) =
                Implementation::choose_decoder(architecture, implementations, source)?;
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
            let served = implementation.serve_decoder(options.tiling);
            let num_labels = match served.output() {
                Output::Scores => Some(score_labels(source, scope)?),
                Output::Tokens | Output::Hidden => None,
            };
            let limits = served.limits();
            let config = Config {
                chips,
                context: limits.window,
                tokens: limits.rows,
                chunk: limits.rows,
                shared: limits.rows,
                positions: None,
                overrides: None,
                taps: Vec::new(),
                cache: limits.cache,
                adapters: limits.adapters,
            };
            Ok(Self {
                architecture,
                implementation,
                scope,
                precision,
                kv_cache: Dtype::BF16,
                chips,
                tiling: options.tiling,
                quantization: options.quantization,
                num_labels,
                config,
                backing: Backing::Storage {
                    served,
                    checkpoint: checkpoint.clone(),
                },
                _tier: PhantomData,
            })
        })
    }

    /// Stage this decoder's weights strictly from its checkpoint into host memory.
    pub fn to_host(&self) -> Result<Decoder<Host>, LoadError> {
        let (served, checkpoint) = self.backing.storage();
        let loaded = served.load_host(checkpoint, self.scope, self.quantization)?;
        Ok(self.with_backing(Backing::Host(loaded)))
    }

    /// Load this decoder's weights strictly from its checkpoint into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Decoder<Hbm>, LoadError> {
        let (served, checkpoint) = self.backing.storage();
        let loaded = served.load(device, checkpoint, self.scope, self.quantization)?;
        Ok(self.with_backing(Backing::Hbm(load::HbmWeights::new(loaded))))
    }
}

impl<M> Decoder<M> {
    fn with_backing<N>(&self, backing: Backing) -> Decoder<N> {
        Decoder {
            architecture: self.architecture,
            implementation: self.implementation,
            scope: self.scope,
            precision: self.precision,
            kv_cache: self.kv_cache,
            chips: self.chips,
            tiling: self.tiling,
            quantization: self.quantization,
            num_labels: self.num_labels,
            config: self.config.clone(),
            backing,
            _tier: PhantomData,
        }
    }

    fn replaced_labels(&self, delta: &Checkpoint) -> Result<Option<usize>, LoadError> {
        let Some(current) = self.num_labels else {
            return Ok(None);
        };
        let Some((name, count)) = explicit_labels(delta, self.scope)? else {
            return Ok(Some(current));
        };
        checked_labels(&name, count).map(Some)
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
        self.backing.limits()
    }

    /// Capabilities and compiled limits of this decoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn output(&self) -> Output {
        self.backing.output()
    }

    /// The score head's label count, or `None` when this decoder has no score head.
    pub fn num_labels(&self) -> Option<usize> {
        self.num_labels
    }

    pub fn adapters(&self) -> Option<adapters::Loader> {
        self.backing.adapters()
    }

    /// Open `checkpoint` in `Storage` as a tier-typed LoRA adapter for this decoder without
    /// opening a device.
    pub fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        self.backing.open_adapter(checkpoint)
    }
}

impl Decoder<Host> {
    /// Upload this decoder's host-staged weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Decoder<Hbm>, LoadError> {
        Transfer::transfer(self, device, Hbm)
    }

    /// Build a new host decoder replacing leaves present in `delta` and sharing untouched leaves
    /// zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Decoder<Host>, LoadError> {
        let loaded = self.backing.host().replace(delta)?;
        let mut next = self.with_backing(Backing::Host(loaded));
        next.num_labels = self.replaced_labels(delta)?;
        Ok(next)
    }

    /// Overwrite this host decoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        let replaced = self.replace(delta)?;
        *self = replaced;
        Ok(())
    }
}

impl Transfer<Hbm> for Decoder<Host> {
    type Output = Decoder<Hbm>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Hbm) -> Result<Decoder<Hbm>, LoadError> {
        let loaded = self.backing.host().to_hbm(device)?;
        Ok(self.with_backing(Backing::Hbm(load::HbmWeights::new(loaded))))
    }
}

impl Decoder<Hbm> {
    /// Download this decoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Decoder<Host>, LoadError> {
        Transfer::transfer(self, device, Host)
    }

    /// Build a new HBM decoder replacing leaves present in `delta` and aliasing untouched leaves
    /// zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Decoder<Hbm>, LoadError> {
        let backing = self
            .backing
            .hbm()
            .replace(|loaded| loaded.replace(device, delta))?;
        let mut next = self.with_backing(Backing::Hbm(backing));
        next.num_labels = self.replaced_labels(delta)?;
        Ok(next)
    }

    /// Overwrite this HBM decoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backing
            .hbm_mut()
            .overwrite(|loaded| loaded.overwrite(device, delta))
    }

    /// Run a flat [`Batch`] on `cache`, deduplicating adapters across sequences before launch.
    pub fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = io::Result<Tensor<Hbm>>> + Send + 'a>> {
        Box::pin(async move {
            let loaded = self.backing.hbm().check_io()?;
            loaded.forward(device, cache, batch).await
        })
    }
}

impl Transfer<Host> for Decoder<Hbm> {
    type Output = Decoder<Host>;
    type Error = LoadError;

    fn transfer(&self, device: &mut Device, _: Host) -> Result<Decoder<Host>, LoadError> {
        let loaded = self.backing.hbm().check_load()?.to_host(device)?;
        Ok(self.with_backing(Backing::Host(loaded)))
    }
}

impl<'b, 'c> AsyncModule<&'b Batch, (), &'c Cache> for Decoder<Hbm> {
    type Output = Tensor<Hbm>;

    async fn forward(
        &self,
        device: &mut Device,
        (): (),
        cache: &'c Cache,
        batch: &'b Batch,
    ) -> io::Result<Tensor<Hbm>> {
        self.forward(device, cache, batch).await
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
    for ForSequenceClassification<
        S,
        launch::Over<S, B, P>,
        LanguageClassifier<<S as Geometry>::Hidden>,
        P,
    >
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

    /// Open `checkpoint` in `Storage` as a tier-typed adapter without opening a device.
    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError>;

    /// Load `checkpoint` into HBM as a tier-typed adapter supporting host/HBM transfer.
    fn load_adapter(
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Adapter<Hbm>, LoadError>;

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
    launch::Adapter<S, Hbm>: Send + Sync + 'static + for<'h> Load<&'h launch::Adapter<S, Host>>,
    launch::Adapter<S, Host>: Send
        + Sync
        + 'static
        + for<'c> Load<&'c Checkpoint>
        + for<'h> Load<&'h launch::Adapter<S, Hbm>>,
    <S as Geometry>::Layers<launch::Terms<S, Hbm>>: AsRef<[launch::Terms<S, Hbm>]>,
{
    type Adapter = launch::Adapter<S, Hbm>;
    type States<'t> = launch::Adapted<'t, S, SLOTS>;
    const ADAPTERS: usize = SLOTS;

    // A PEFT checkpoint's terms are built on host from the checkpoint read once, then uploaded.
    fn adapter(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self::Adapter, LoadError> {
        lora::load::<launch::Adapter<S, Hbm>, launch::Adapter<S, Host>>(checkpoint, device)
    }

    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        Adapter::<Storage>::open_typed::<launch::Adapter<S, Hbm>, launch::Adapter<S, Host>>(
            checkpoint,
        )
    }

    fn load_adapter(
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Adapter<Hbm>, LoadError> {
        let tree = <Self as Adapting<S>>::adapter(checkpoint, device)?;
        Ok(Adapter::<Hbm>::from_typed::<
            launch::Adapter<S, Hbm>,
            launch::Adapter<S, Host>,
        >(tree))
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

    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        <Infallible as Adapting<S>>::open_adapter(checkpoint)
    }

    fn load_adapter(
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Adapter<Hbm>, LoadError> {
        <Infallible as Adapting<S>>::load_adapter(checkpoint, device)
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

    fn open_adapter(_: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        Err(LoadError::Unsupported {
            name: "adapters".into(),
            reason: "the decoder's projections take no adapter".into(),
        })
    }

    fn load_adapter(_: &Checkpoint, _: &mut Device) -> Result<Adapter<Hbm>, LoadError> {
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

    fn open_adapter(checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError> {
        <R::Adapting as Adapting<R::Size>>::open_adapter(checkpoint)
    }

    fn load_adapter(
        checkpoint: &Checkpoint,
        device: &mut Device,
    ) -> Result<Adapter<Hbm>, LoadError> {
        <R::Adapting as Adapting<R::Size>>::load_adapter(checkpoint, device)
    }

    // The root is captured and launched in place, never held across an await: that `Send` check
    // erases lifetimes and cannot prove the root's higher-ranked bounds.
    fn call(
        &self,
        device: &mut Device,
        layers: &mut Self::Layers,
        batch: Plan<'_, Self::Adapter>,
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
            let mut input: launch::Input<'_, R::Size> =
                LanguageInput::new(tokens, staged.count, &operands);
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
            distribution: cache::Distribution::Shared,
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
    use std::sync::Arc;

    /// A launch of Qwen3-4B admits and plans a call past the 40960 positions a Qwen3 checkpoint
    /// declares, up to the context its size is compiled for: decode rows and a prompt that end at
    /// its last position, under a fixed tiling as many as the launch admits.
    #[test]
    fn launches_plan_the_compiled_context() -> io::Result<()> {
        type S = qwen3::Size<"4B">;
        let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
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
                input: Input::Ids(Tensor::<Hbm>::new(ids, vec![total], Dtype::I32)),
                position: Position::Sequential,
                sequences,
            };
            let planned = Plan::<Infallible>::new(&mut device, &batch, &limits, &cache)?;
            planned.operands::<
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

        let decoder = Decoder::<Storage>::open(&checkpoint, Options::new()).unwrap();
        assert_eq!(decoder.architecture(), "Qwen3ForCausalLM");
        assert_eq!(decoder.size(), "0.6B");
        assert_eq!(decoder.precision(), Dtype::BF16);
        assert_eq!(decoder.kv_cache(), Dtype::BF16);
        assert_eq!(decoder.chips(), 1);
        assert_eq!(decoder.tiling(), Tiling::Adaptive);
        assert_eq!(decoder.output(), Output::Tokens);
        assert!(decoder.adapters().is_some());
        assert_eq!(decoder.limits().cache.groups[0].layers, 0..28);

        let peft = Checkpoint::new(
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
        assert_eq!(quantized.precision(), Dtype::F8_E4M3);
        assert_eq!(quantized.tiling(), Tiling::Fixed);
        assert!(quantized.adapters().is_none());
        assert!(matches!(
            quantized.open_adapter(&peft),
            Err(LoadError::Unsupported { name, .. }) if name == "adapters"
        ));

        assert!(matches!(
            Options::new().chips(0),
            Err(LoadError::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().chips(2).unwrap()),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().kv_cache(Dtype::F8_E4M3)),
            Err(LoadError::Unsupported { name, .. }) if name == "kv_cache"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(&checkpoint, Options::new().layers(0..4)),
            Err(LoadError::Unsupported { name, .. }) if name == "layers"
        ));
        assert!(matches!(
            Decoder::<Storage>::open(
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

        let decoder = Decoder::<Storage>::open(&checkpoint, Options::new()).unwrap();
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

        let fixed = Decoder::<Storage>::open(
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

    /// Flat batch operands, sequences, sampling, and outputs share host/device storage on clone.
    #[test]
    fn clones_flat_batch_and_outputs() -> io::Result<()> {
        let device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
        let make = |bytes: usize, shape: Vec<usize>, dtype: Dtype| -> io::Result<Tensor<Hbm>> {
            Ok(Tensor::<Hbm>::new(
                HbmBuffer::alloc(&device, bytes).map_err(io::Error::other)?,
                shape,
                dtype,
            ))
        };

        let host_tensor = Tensor::<Host>::new(
            Arc::new(HostBuffer::from(vec![0u8; 16])),
            vec![4],
            Dtype::I32,
        );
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

        let sampling = Sampling {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            uniform: 0.25,
            banned: vec![1, 2],
        };
        assert_eq!(sampling.clone(), sampling);

        let taps = make(64, vec![2, 16], Dtype::BF16)?;
        let taps_addr = taps.buffer().addr();
        assert!(matches!(
            Condition::Taps(taps).clone(),
            Condition::Taps(ref tensor) if tensor.buffer().addr() == taps_addr
        ));
        let feedback = make(64, vec![2, 16], Dtype::BF16)?;
        let feedback_addr = feedback.buffer().addr();
        assert!(matches!(
            Condition::Feedback(feedback).clone(),
            Condition::Feedback(ref tensor) if tensor.buffer().addr() == feedback_addr
        ));

        let tokens = make(16, vec![4], Dtype::I32)?;
        let token_addr = tokens.buffer().addr();
        let greedy = causal::Output::Tokens(tokens);
        assert_eq!(greedy.tokens().unwrap().buffer().addr(), token_addr);
        assert_eq!(greedy.clone().tokens().unwrap().buffer().addr(), token_addr);

        let logits = causal::Output::Logits(make(128, vec![4, 8], Dtype::F32)?);
        assert!(logits.tokens().is_none());
        assert!(matches!(logits.clone(), causal::Output::Logits(_)));

        let scored = causal::Output::Scored {
            tokens: make(16, vec![4], Dtype::I32)?,
            scores: make(128, vec![4, 8], Dtype::F32)?,
            vocab: 0..8,
            width: 8,
        };
        let scored_addr = scored.tokens().unwrap().buffer().addr();
        let cloned_scored = scored.clone();
        assert!(matches!(
            cloned_scored,
            causal::Output::Scored {
                ref tokens,
                ref vocab,
                width: 8,
                ..
            } if tokens.buffer().addr() == scored_addr && *vocab == (0..8)
        ));
        Ok(())
    }

    /// Flat batch planning deduplicates shared adapters into unique slots and refuses more than
    /// `SLOTS` distinct adapters before any launch.
    #[test]
    fn plans_batch_and_deduplicates_adapters() -> io::Result<()> {
        let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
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
                distribution: cache::Distribution::Shared,
            },
            adapters: SLOTS,
        };
        let cache = Cache::new(&device, &limits.cache, 4)?;
        let host_ids = Tensor::<Host>::new(
            Arc::new(HostBuffer::from(vec![0u8; 24])),
            vec![6],
            Dtype::I32,
        );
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
    fn refuses_invalid_and_unserved_batches() -> io::Result<()> {
        let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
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
                distribution: cache::Distribution::Shared,
            },
            adapters: 0,
        };
        let cache = Cache::new(&device, &limits.cache, 4)?;
        let hbm = |device: &Device,
                   bytes: usize,
                   shape: Vec<usize>,
                   dtype: Dtype|
         -> io::Result<Tensor<Hbm>> {
            Ok(Tensor::<Hbm>::new(
                HbmBuffer::alloc(device, bytes).map_err(io::Error::other)?,
                shape,
                dtype,
            ))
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
    fn stages_i32_token_overrides_on_device() -> io::Result<()> {
        axes![Envelope = 8, Tables = 64];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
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
                    distribution: cache::Distribution::Shared,
                },
                adapters: 0,
            };
            let cache = Cache::new(&device, &limits.cache, 4)?;
            fn i32_bytes(values: &[i32]) -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            async fn upload_i32(device: &mut Device, values: &[i32]) -> io::Result<Tensor<Hbm>> {
                let host = HostBuffer::from(i32_bytes(values));
                let buffer = host
                    .to_hbm(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?;
                Ok(Tensor::<Hbm>::new(buffer, vec![values.len()], Dtype::I32))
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
            let embed = Tensor::<Hbm>::new(embed_buf, vec![2, 16], Dtype::BF16);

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
                .stage::<Envelope, Tables, Chip>(&mut device, &[], (0, Table::Capacity))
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
            );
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
                .stage::<Envelope, Tables, Chip>(&mut device, &[], (0, Table::Capacity))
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
                    ),
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 4).map_err(io::Error::other)?,
                        vec![0],
                        Dtype::I32,
                    ),
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 8).map_err(io::Error::other)?,
                        vec![3],
                        Dtype::I32,
                    ),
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
                    ),
                },
                Override {
                    offset: 0,
                    rows: Tensor::<Hbm>::new(
                        HbmBuffer::alloc(&device, 4).map_err(io::Error::other)?,
                        vec![2],
                        Dtype::BF16,
                    ),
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
