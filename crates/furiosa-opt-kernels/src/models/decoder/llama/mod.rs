//! Llama 3, and what every decoder of its binding shares: the tree of its roots over a model's
//! [`Config`] and its layer, and one launch of a step.
//!
//! - [`CatalogBody`] is the one body every checkpoint format instantiates: the format chooses only the
//!   projections of its [`CatalogLayer`], [`Dense`] or [`WeightScaled`]. A family names its
//!   dimensions, its epsilon and whether its query and key heads are normed; Llama's are taken as
//!   projected.
//! - The model's rotary table prepares a launch's [`Context`] from its [`Operands`] once (the
//!   work's counts read, the rows' rotation gathered); the body and head then run over spans of
//!   the live rows, each layer on its range of the launch's cache, and the head reads the selected
//!   rows' tokens out tile by tile.
//! - Every launch is compiled for one envelope of rows; its rotary table, prompt chunks and work
//!   items cover the context of its model's windows, [`Positions`].
//! - Llama's vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers
//!   the padded rows.

use crate::Module;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::full::head::{Replicated, Scale};
use crate::functional::attention::full::paged;
use crate::functional::attention::geometry;
use crate::functional::attention::gqa::Cache;
use crate::functional::elementwise::add;
use crate::functional::linear::affine::Columns;
use crate::functional::linear::fp8;
use crate::functional::normalization::{Blocked, Offset, Part, rms_norm};
use crate::functional::rotary::group;
use crate::functional::rotary::group::{InputHalf, OutputHalf, TableIn};
use crate::functional::{embedding, rotary};
use crate::models::decoder::{
    BaseModel, Chunks, Config, ForCausalLM, ForSequenceClassification, Groups, Head, Hidden,
    Intermediate, KvHeads, QueryHeads, QueryWidth, Vocabulary, Windows,
};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::attention::{NormalizedQkv, key_value};
use crate::modules::elementwise::Add;
use crate::modules::feedforward::Mlp;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::language::{Backbone, Embedding, Greedy, Normalized, Selected, Stacked};
use crate::modules::linear::{HeadWidth, Linear};
use crate::modules::lora::{Layer as Projections, Rank};
use crate::modules::normalization::{RmsNorm, head};
use crate::modules::rotary::{Rotary, SplitHalf};
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language, lora};
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{
    Chip, Parameter, Weight, alloc, cache::Blocks, hbm, live, live::Live, prelude::*,
};
use core::marker::PhantomData;
pub use schedule::{BlockScaled, ChannelScaled};
pub(in crate::models::decoder) use schedule::{CodedLayer, CodedProjections};

mod schedule;

/// Llama's causal model of dimensions `C` and `N` layers `L`.
pub type LlamaForCausalLM<const C: Config, L, const N: usize> = Model<C, L, N, EPSILON>;

/// Llama 3 8B's dimensions.
pub const CONFIG: Config = Config {
    hidden: 4096,
    intermediate: 14336,
    vocabulary: 128256,
    // 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows;
    // 131072 leave 4096, 16 passes of 256.
    compiled_vocabulary: 131072,
    kv_heads: 8,
    head_dim: 128,
    groups: 4,
    rotated: 128,
    windows: 80,
    layers: 32,
    tempered: false,
};

/// `num_hidden_layers`.
pub const DEPTH: usize = CONFIG.layers;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// The binding's body of dimensions `C` and `N` layers `L`: the embedding, the layers stacked leaf by
/// leaf and the final norm.
pub type CatalogBody<const C: Config, L, const N: usize, const E: usize> = language::Normalized<
    language::Backbone<
        Embedding<Vocabulary<C>, Hidden<C>, Chip>,
        <L as Transfer>::In<(Depth<N>, Dram)>,
    >,
    RmsNorm<Hidden<C>, F32<E>, Chip>,
>;

/// One layer of the binding, `model.layers.N`, a subtree that loads alone: its query, key, value,
/// output, packed gate/up and down projections. `H` norms each query and key head, or is `()` where
/// the family takes them as projected; `E` is its norms' epsilon, as FP32 bits.
pub type CatalogLayer<const C: Config, Query, Key, Value, Output, GateUp, Down, H, const E: usize> =
    PreNorm<
        attention::Attention<
            attention::Positioned<
                NormalizedQkv<attention::Projection<Query, Key, Value>, H, H>,
                Rotary<Head>,
            >,
            attention::KeyValue<Scatter, Gather>,
            DotProduct<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
            Output,
        >,
        Mlp<GateUp, SwiGlu, Down>,
        RmsNorm<Hidden<C>, F32<E>, Chip>,
        Add,
    >;

/// The layer of BF16 weights.
pub type Dense<const C: Config, H = (), const E: usize = EPSILON> = CatalogLayer<
    C,
    DenseHeads<Hidden<C>, QueryHeads<C>>,
    DenseHeads<Hidden<C>, KvHeads>,
    DenseHeads<Hidden<C>, KvHeads>,
    Linear<HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }]>, ()>,
    Linear<Weight<Hidden<C>, GateUp<Intermediate<C>>, Chip>>,
    Linear<Weight<Intermediate<C>, Hidden<C>, Chip>>,
    H,
    E,
>;

/// The layer of E4M3 weights with one FP32 scale per output channel, over BF16 activations.
pub type WeightScaled<const C: Config, H = (), const E: usize = EPSILON> = CatalogLayer<
    C,
    ScaledHeads<Hidden<C>, QueryHeads<C>>,
    ScaledHeads<Hidden<C>, KvHeads>,
    ScaledHeads<Hidden<C>, KvHeads>,
    Parameter<
        m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }],
        Chip,
        fp8::ChannelScaled<QueryWidth<C>, Hidden<C>>,
    >,
    Linear<
        Weight<
            Hidden<C>,
            GateUp<Intermediate<C>>,
            Chip,
            fp8::ChannelScaled<Hidden<C>, GateUp<Intermediate<C>>>,
        >,
    >,
    Linear<
        Weight<Intermediate<C>, Hidden<C>, Chip, fp8::ChannelScaled<Intermediate<C>, Hidden<C>>>,
    >,
    H,
    E,
>;

/// A projection's channel-scaled weight: `Count` heads of rows over `In` inputs.
type ScaledHeads<In, Count> =
    Parameter<m![Count, Head, In], Chip, fp8::ChannelScaled<In, HeadWidth<Count, Head>>>;

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<const C: Config> = Greedy<Hidden<C>, Vocabulary<C>>;

type DenseHeads<In, Count> = Linear<HbmTensor<bf16, Chip, m![Count, Head, In]>, ()>;

/// The rotary tiles of a launch's rows: the keys', then the queries' where they are
/// [`tempered`](Config::tempered).
pub struct Slots<const C: Config>;

impl<const C: Config> AxisName for Slots<C> {
    const NAME: Ident = Ident::new("Slots");
    const SIZE: usize = 8 * (1 + C.tempered as usize);
}

/// The rows of a launch; a runtime count of them is live.
pub type Capacity = live::Rows<1024>;

/// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past the
/// launch's rows.
pub type Reach = live::Rows<2048>;

/// The prompt chunks of a launch.
pub type Sequences = live::Rows<8>;

/// The positions a launch over dimensions `C` covers: the context they are compiled for, the keys of
/// its windows.
pub struct Positions<const C: Config>;

impl<const C: Config> AxisName for Positions<C> {
    const NAME: Ident = Ident::new("Positions");
    const SIZE: usize = Windows::<C>::SIZE * Cache::SIZE;
}

/// The rows of a rotation table over dimensions `C`: every position's, then where the queries are
/// tempered every position's again, times its temperature.
pub struct Rotations<const C: Config>;

impl<const C: Config> AxisName for Rotations<C> {
    const NAME: Ident = Ident::new("Rotations");
    const SIZE: usize = Positions::<C>::SIZE * (1 + C.tempered as usize);
}

/// The wide waves of a launch over dimensions `C`: those its rows take when each attends the whole
/// context under either tiling, so its call's work holds whatever it admits.
pub struct Waves<const C: Config>;

impl<const C: Config> AxisName for Waves<C> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = {
        assert!(C.kv_heads == KvHeads::SIZE && C.head_dim == Head::SIZE && C.rotated == C.head_dim);
        paged::ItemsShape::waves::<Groups<C>>(rows::<Windows<C>>(), Positions::<C>::SIZE)
    };
}

/// A launch's attention work: what the host packs and stages for its rows.
pub type Work<const C: Config> =
    paged::Work<Sequences, KvHeads, Groups<C>, Head, Waves<C>, Windows<C>>;

/// A launch's token IDs, one for each of its rows.
pub type Ids = embedding::Ids<Capacity>;

/// A launch's next tokens, one I32 for each selected row in order; rows past them are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![{ Symbol<Capacity> }]>;

/// A launch's hidden values, a row for each selected row in order; rows past them are unspecified.
pub type Values<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;

/// A launch's scores, label columns first, a row for each selected row in order; rows past them
/// are unspecified.
pub type Scores = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Columns> }]>;

/// A launch's rows of at most `R`, a copy on each chip of `Chips`: each row's token ID, the count of
/// live rows, which come first, and the operands `Attn` of the model's attention.
#[derive(DeviceSend)]
pub struct Input<Attn, R: AxisName = Capacity, Chips: M = Chip> {
    pub tokens: embedding::Ids<R, Chips>,
    pub live: Index<Chips>,
    pub attention: Attn,
}

/// A launch's operands beside its token IDs and live count: its rows, its attention work and the
/// rows it returns; its rows' rotation is gathered in `Slots` tiles.
pub type Operands<const C: Config> = key_value::Operands<
    Capacity,
    Reach,
    Sequences,
    Slots<C>,
    KvHeads,
    Groups<C>,
    Head,
    Waves<C>,
    Windows<C>,
>;

/// The rotation of a launch's rows, gathered from the positions' table it loads from the config.
pub(crate) type Position<const C: Config> =
    SplitHalf<Head, TableIn<Rotations<C>, rotary::Row<Head>>>;

/// The base model over the body `B` of `N` layers `L`, with the rotary table its launches gather their
/// rows' rotation from.
pub type Over<const C: Config, B, L, const N: usize> = BaseModel<C, B, Position<C>, N, L>;

/// The base model of dimensions `C` and `N` layers `L`, its rows normed by an RMS norm of epsilon `E`.
pub type Base<const C: Config, L, const N: usize, const E: usize> =
    Over<C, CatalogBody<C, L, N, E>, L, N>;

/// The causal model over a [`Base`] and the greedy head, tied to the embedding when `TIED`.
pub type Model<const C: Config, L, const N: usize, const E: usize, const TIED: bool = false> =
    ForCausalLM<C, Base<C, L, N, E>, LmHead<C>, TIED>;

/// The sequence classifier over a [`Base`] and its score head.
pub type Classifier<const C: Config, L, const N: usize, const E: usize> =
    ForSequenceClassification<C, Base<C, L, N, E>, language::Classifier<Hidden<C>>>;

/// The slots of an attention's front: its projections', then its norms'; none holds anything.
type Front = (((), (), ()), (), ());

/// A layer's state slot: its attention's (its front's, its cache stage's, which writes and reads
/// the layer's range of the [`Stack`]'s cache, and its output projection's), then what its
/// projections run with in the call, `A`: their adapters, none by default.
pub type Layer<A = ()> = ((Front, (), ()), A);

/// The state of a launch's layers: the cache, whose blocks hold each layer's as an equal range in
/// layer order, so a layer selects its range by an entry, then the layers' slots `L`.
pub type Stack<'b, L> = (&'b mut Blocks<KvHeads, Head>, L);

/// A launch's body's state: the hidden rows the embedding writes and the layers' state `L`, a
/// [`Stack`], then the final norm's, which holds none.
pub type Body<'s, const C: Config, L> =
    &'s mut ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ());

/// A launch's state: its body's, then the place `O` its head writes the selected rows' outputs in,
/// their tokens by default.
pub type State<'s, const C: Config, L, O = Tokens> = &'s mut (
    ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ()),
    O,
);

/// A LoRA adapter of dimensions `C` over memory `X`: each layer's [`Terms`].
pub type Adapter<const C: Config, const LAYERS: usize, X> = [Terms<C, X>; LAYERS];

/// One layer's terms of an [`Adapter`]: the updates of its query, key, value and output projections
/// and of its feed-forward's packed gate/up and down projections.
pub type Terms<const C: Config, X> = Projections<
    Factors<Rank<1>, Hidden<C>, HeadWidth<QueryHeads<C>, Head>, X>,
    Factors<Rank<1>, Hidden<C>, HeadWidth<KvHeads, Head>, X>,
    Factors<Rank<1>, Hidden<C>, HeadWidth<KvHeads, Head>, X>,
    Factors<Rank<1>, QueryWidth<C>, Hidden<C>, X>,
    lora::GateUp<Factors<Rank<2>, Hidden<C>, GateUp<Intermediate<C>>, X>>,
    Factors<Rank<1>, Intermediate<C>, Hidden<C>, X>,
>;

/// An update's `[K, In]` and `[Out, K]` factors in memory `X`.
type Factors<K, In, Out, X> = lora::Term<
    <X as Memory>::Tensor<bf16, Chip, m![K, In]>,
    <X as Memory>::Tensor<bf16, Chip, m![Out, K]>,
>;

/// A selection of a launch's rows over `K` rank columns: one on the rows that run with its
/// adapter, zero on every other.
pub type Selection<K> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, K]>;

/// The selections of a call's `N` adapters, over one term's rank columns, then over the packed
/// gate/up term's.
pub type Selections<const N: usize> = ([Selection<Rank<1>>; N], [Selection<Rank<2>>; N]);

/// What each layer's projections run with in a call of `N` adapters of dimensions `C`: each
/// adapter's term of the projection, and its selection of the launch's rows.
pub type Adapted<'t, const C: Config, const N: usize> = Projections<
    Projected<'t, HeadWidth<QueryHeads<C>, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, HeadWidth<KvHeads, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, HeadWidth<KvHeads, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, Hidden<C>, QueryWidth<C>, Rank<1>, N>,
    Projected<'t, GateUp<Intermediate<C>>, Hidden<C>, Rank<2>, N>,
    Projected<'t, Hidden<C>, Intermediate<C>, Rank<1>, N>,
>;

/// A projection's adapters from `In` to `Out` features over `K` rank columns.
type Projected<'t, Out, In, K, const N: usize> =
    lora::Adapters<'t, Factors<K, In, Out, Dram>, Selection<K>, N>;

/// What a launch's leaves read beside its token IDs, prepared once before its first layer runs:
/// its rows' rotation and cache slots, its attention work and the rows it returns.
pub type Context<'a, Capacity, Reach, Sequences, Slots, Groups, Waves, W> = (
    attention::Context<
        SplitHalf<Head, group::Rotation<Slots, rotary::Row<Head>>>,
        &'a HbmTensor<i32, Chip, m![Reach]>,
        paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, W, Capacity>,
    >,
    &'a Selected<Capacity>,
);

/// The score multiplier of 128-feature heads.
pub(crate) const SCALE: usize = geometry::scale(Head::SIZE);

pub(crate) type Norm<W, const EPSILON: usize, X = Dram> = RmsNorm<
    W,
    F32<EPSILON>,
    Chip,
    Parameter<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>,
>;

pub(crate) type HiddenHbm<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;
pub(crate) type RotHbm = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, Head]>;
pub(crate) type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;

pub(crate) type LayerWork<'a, const C: Config> =
    paged::Context<'a, Sequences, KvHeads, Groups<C>, Head, Waves<C>, Windows<C>, Capacity>;

/// The norm of each query and key head, its gain replicated over the slices.
pub(crate) type HeadNorm<const EPSILON: usize> =
    head::HeadNorm<Head, Chip, Parameter<Replicated<Head>, Chip>, F32<EPSILON>>;

/// The cluster that holds a query or key head.
pub(crate) type ClQ = m![KvHeads / 4];

/// The gain of a head's norm in the slices `S` that hold heads.
pub(crate) type HeadGainDm<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

/// What a launch's layers read beside their weights and its hidden rows.
pub(crate) struct Launch<'a, const C: Config> {
    /// The live rows.
    pub(crate) rows: usize,
    /// The low and the high half of each row's rotation.
    pub(crate) rotation: (&'a RotHbm, &'a RotHbm),
    /// The queries' own where they are [`tempered`](Config::tempered).
    tempered: Option<(&'a RotHbm, &'a RotHbm)>,
    pub(crate) cache: LayerCache<'a>,
    pub(crate) work: &'a LayerWork<'a, C>,
}

impl<'a, const C: Config> Launch<'a, C> {
    /// The rotation of the rows' queries, which scales them where they are
    /// [`tempered`](Config::tempered).
    #[inline]
    pub(crate) fn queries(&self) -> (&'a RotHbm, &'a RotHbm) {
        self.tempered.unwrap_or(self.rotation)
    }
}

axes![RowTile = 128];

type ActS<const C: Config> = m![RowTile / 8, { Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 16)];
pub(crate) type ActInDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![2],
    ActS<C>,
    m![RowTile % 8, { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16)],
>;
pub(crate) type NormGainDm<const C: Config> =
    DmTensor<bf16, Chip, m![2], ActS<C>, m![{ Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16)]>;

/// A row tile as HBM stores [`Blocked`] rows: one feature part a slice, its rows in one run.
type PartsDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![RowTile / 64],
    m![{ Part<Hidden<C>> } # 256],
    m![RowTile % 64, { Offset<Hidden<C>> }],
>;

/// A row tile as HBM stores rows: at least one burst of features a slice.
type RowsDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![RowTile / 64],
    m![1 # 4, RowTile % 64 / 8, { Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 8)],
    m![RowTile % 8, { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 8)],
>;

type Embed<const C: Config> = Embedding<
    Vocabulary<C>,
    Hidden<C>,
    Chip,
    Parameter<
        m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }],
        Chip,
        HbmTensor<bf16, Chip, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
    >,
>;

pub(crate) type DecoderBody<const C: Config, Layers, const EPSILON: usize> =
    Normalized<Backbone<Embed<C>, Layers>, Norm<Hidden<C>, EPSILON>>;

/// The base model's normalized rows and those its launch returns.
type Outcome<'a, const C: Config> = (
    HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
    &'a Selected<Capacity>,
);

/// What a layer passes to the next: the launch's hidden rows, its cache and the layer's index.
pub(crate) struct Flow<'a, const C: Config> {
    pub(crate) hidden: HiddenHbm<C>,
    pub(crate) cache: LayerCache<'a>,
    pub(crate) layer: usize,
}

/// What every layer of a launch reads: the live rows, the rotation of their queries and of their
/// keys, and the attention's work.
pub(crate) struct Reads<'a, const C: Config> {
    pub(crate) live: Live<(), Capacity>,
    pub(crate) queries: (&'a RotHbm, &'a RotHbm),
    pub(crate) keys: (&'a RotHbm, &'a RotHbm),
    pub(crate) work: &'a LayerWork<'a, C>,
}

impl<const C: Config> Clone for Reads<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const C: Config> Copy for Reads<'_, C> {}

/// A launch of a causal model: the selected rows' greedy tokens.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, const TIED: bool, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [Layer<A>; N]>>,
    )> for Model<C, L, N, E, TIED>
where
    L: Transfer<In<Dram> = L>
        + for<'f, 'l> Module<(Flow<'f, C>, Reads<'f, C>, &'l mut Layer<A>), Output = Flow<'f, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (body, tokens)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [Layer<A>; N]>>,
        ),
    ) {
        let (rows, selected) = walk(device, &self.model, (input, body));
        self.lm_head.read(device, &rows, selected, tokens);
    }
}

/// A launch of a base model: the selected rows' hidden values.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [Layer<A>; N]>, Values<C>>,
    )> for Base<C, L, N, E>
where
    L: Transfer<In<Dram> = L>
        + for<'f, 'l> Module<(Flow<'f, C>, Reads<'f, C>, &'l mut Layer<A>), Output = Flow<'f, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (body, values)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [Layer<A>; N]>, Values<C>>,
        ),
    ) {
        let (rows, selected) = walk(device, self, (input, body));
        selected.hidden(device, &rows, values);
    }
}

/// A launch of a sequence classifier: the selected rows' scores.
impl<'i, 'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, A>
    Module<(
        &'i mut Input<&'a Operands<C>>,
        State<'s, C, Stack<'b, [Layer<A>; N]>, Scores>,
    )> for Classifier<C, L, N, E>
where
    L: Transfer<In<Dram> = L>
        + for<'f, 'l> Module<(Flow<'f, C>, Reads<'f, C>, &'l mut Layer<A>), Output = Flow<'f, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, (body, scores)): (
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [Layer<A>; N]>, Scores>,
        ),
    ) {
        let (rows, selected) = walk(device, &self.model, (input, body));
        self.score.read(device, &rows, selected, scores);
    }
}

/// A tile of a launch's query heads, eight rows of a head a slice.
type QueryRows<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![KvHeads / 4],
    m![KvHeads % 4, { Symbol<Groups<C>> } # 4, RowTile / 8],
    m![RowTile % 8, Head],
>;

/// The same of its key heads, or of its value heads.
type KeyRows = DmTensor<
    bf16,
    Chip,
    m![KvHeads / 4],
    m![KvHeads % 4, 1 # 4, RowTile / 8],
    m![RowTile % 8, Head],
>;

/// A launch's rows of `Width` features, and a tile of them.
type Rows<Width> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, Width]>;

type Lines<Width> = HbmTensor<bf16, Chip, m![RowTile, Width]>;

/// A projection of dense heads: the live rows of a tile.
impl<'x, In: AxisName, Count: AxisName>
    Module<(
        Live<&'x Rows<In>, Capacity>,
        &'x mut Lines<HeadWidth<Count, Head>>,
    )> for DenseHeads<In, Count>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, heads): (
            Live<&'x Rows<In>, Capacity>,
            &'x mut Lines<HeadWidth<Count, Head>>,
        ),
    ) {
        // SAFETY: the heads' features follow each other in head order; the alias ends with the call.
        let weight: HbmTensor<bf16, Chip, m![{ Symbol<HeadWidth<Count, Head>> }, In]> =
            unsafe { self.weight.view().alias() };
        Linear::new(&weight, ()).forward(device, (rows, heads));
    }
}

/// A projection of channel-scaled weights: the live rows of a tile.
impl<'x, Shape: M, R: AxisName, W, S, O> Module<(Live<&'x S, R>, &'x mut O)>
    for Parameter<Shape, Chip, W>
where
    for<'w> Linear<&'w W, ()>: Module<(Live<&'x S, R>, &'x mut O), Output = ()>,
{
    type Output = ();

    fn forward(&self, device: &mut Device, args: (Live<&'x S, R>, &'x mut O)) {
        Linear::new(&self.tensor, ()).forward(device, args);
    }
}

/// Heads that no norm of the family reads.
impl<S: M, E: M> Module<DmTensor<bf16, Chip, m![KvHeads / 4], S, E>> for () {
    type Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, E>;

    fn forward(&self, _: &mut Device, heads: Self::Output) -> Self::Output {
        heads
    }
}

/// Heads normed by the gain that every slice holds.
impl<S: M, const E: usize> Module<DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>>
    for HeadNorm<E>
where
    RmsNorm<Head, F32<E>, Chip, ()>: for<'a> Module<
            (
                &'a DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>,
                &'a DmTensor<bf16, Chip, m![KvHeads / 4], S, m![Head]>,
            ),
            Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>,
        >,
{
    type Output = DmTensor<bf16, Chip, m![KvHeads / 4], S, m![RowTile % 8, Head]>;

    fn forward(&self, device: &mut Device, heads: Self::Output) -> Self::Output {
        let gain = &self.weight.tensor;
        let gain = contramap::<Scale<Head>, { Transport::Tdma }, (), _>(device, gain);
        // SAFETY: every slice holds the same gain, whatever its coordinates are called.
        let gain: DmTensor<bf16, Chip, m![KvHeads / 4], S, m![Head]> = unsafe { gain.reshape() };
        RmsNorm::<Head, F32<E>, Chip, ()>::new(()).forward(device, (&heads, &gain))
    }
}

/// A layer over a launch's rows, each projection adding the updates of the adapters its rows name:
/// every row's queries, keys and values are stored before any row attends, so the rows of one prompt
/// read each other, and what follows the attention runs a tile of rows at a time.
impl<
    'f,
    't,
    'l,
    const C: Config,
    Q,
    K,
    V,
    O,
    GateMatrix,
    DownMatrix,
    H,
    const E: usize,
    const ADAPTERS: usize,
>
    Module<(
        Flow<'f, C>,
        Reads<'f, C>,
        &'l mut Layer<Adapted<'t, C, ADAPTERS>>,
    )>
    for CatalogLayer<
        C,
        Q,
        K,
        V,
        O,
        Linear<Weight<Hidden<C>, GateUp<Intermediate<C>>, Chip, GateMatrix>>,
        Linear<Weight<Intermediate<C>, Hidden<C>, Chip, DownMatrix>>,
        H,
        E,
    >
where
    Q: for<'x> Module<
            (
                Live<&'x Rows<Hidden<C>>, Capacity>,
                &'x mut Lines<HeadWidth<QueryHeads<C>, Head>>,
            ),
            Output = (),
        >,
    K: for<'x> Module<
            (
                Live<&'x Rows<Hidden<C>>, Capacity>,
                &'x mut Lines<HeadWidth<KvHeads, Head>>,
            ),
            Output = (),
        >,
    V: for<'x> Module<
            (
                Live<&'x Rows<Hidden<C>>, Capacity>,
                &'x mut Lines<HeadWidth<KvHeads, Head>>,
            ),
            Output = (),
        >,
    O: for<'x> Module<
            (
                Live<
                    &'x HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>,
                    Reach,
                >,
                &'x mut Lines<Hidden<C>>,
            ),
            Output = (),
        >,
    for<'w, 'x> Linear<&'w GateMatrix, ()>: Module<
            (
                Live<&'x Rows<Hidden<C>>, Capacity>,
                &'x mut Lines<GateUp<Intermediate<C>>>,
            ),
            Output = (),
        >,
    for<'w, 'x> Linear<&'w DownMatrix, ()>: Module<
            (
                Live<&'x Lines<Intermediate<C>>, RowTile>,
                &'x mut Lines<Hidden<C>>,
            ),
            Output = (),
        >,
    H: Module<QueryRows<C>, Output = QueryRows<C>> + Module<KeyRows, Output = KeyRows>,
{
    type Output = Flow<'f, C>;

    fn forward(
        &self,
        device: &mut Device,
        (flow, reads, (_, adapters)): (
            Flow<'f, C>,
            Reads<'f, C>,
            &'l mut Layer<Adapted<'t, C, ADAPTERS>>,
        ),
    ) -> Flow<'f, C> {
        let Flow {
            mut hidden,
            cache,
            layer,
        } = flow;
        let Reads {
            live,
            queries: (query_low, query_high),
            keys: (key_low, key_high),
            work,
        } = reads;
        let PreNorm {
            input_layernorm,
            self_attn: attention,
            post_attention_layernorm,
            mlp,
            ..
        } = self;
        let NormalizedQkv {
            projection:
                attention::Projection {
                    q_proj: query,
                    k_proj: key,
                    v_proj: value,
                },
            q_norm: query_norm,
            k_norm: key_norm,
        } = &attention.qkv.projection;
        let Mlp {
            fc1: gate_up,
            fc2: down,
            ..
        } = mlp;
        let mut normalized: HiddenHbm<C> = hbm();
        let mut queries =
            hbm::<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>();
        let mut keys = hbm::<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>();
        let mut values = hbm::<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>();

        let gain = &input_layernorm.weight.tensor;
        let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, gain);
        for at in 0..live.count::<RowTile>() {
            let tile = live.tile::<RowTile>(at);
            let rows = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&hidden, at));
            let rows = rms_norm(device, (&rows, &gain, F32::<E>));
            normalized = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (normalized, at, &rows),
            );

            let mut heads = hbm();
            query.forward(&mut *device, (tile.with(&normalized), &mut heads));
            let heads = adapters
                .q_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: a row's features are its KV heads' query groups in order.
            let heads = unsafe {
                heads
                    .view()
                    .reshape::<Chip, m![RowTile, KvHeads, { Symbol<Groups<C>> }, Head]>()
            };
            let heads = contramap::<QueryRows<C>, { Transport::Tdma }, (), _>(device, heads);
            let heads = query_norm.forward(&mut *device, heads);
            let heads = Rotary::<Head, Head>::new()
                .forward(&mut *device, (&heads, query_low, query_high, at));
            queries = contramap::<_, { Transport::Tdma }, (), _>(device, (queries, at, &heads));

            let mut heads = hbm();
            key.forward(&mut *device, (tile.with(&normalized), &mut heads));
            let heads = adapters
                .k_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: a row's features are its KV heads in order.
            let heads = unsafe { heads.view().reshape::<Chip, m![RowTile, KvHeads, Head]>() };
            let heads = contramap::<KeyRows, { Transport::Tdma }, (), _>(device, heads);
            let heads = key_norm.forward(&mut *device, heads);
            let heads =
                Rotary::<Head, Head>::new().forward(&mut *device, (&heads, key_low, key_high, at));
            keys = contramap::<_, { Transport::Tdma }, (), _>(device, (keys, at, &heads));

            let mut heads = hbm();
            value.forward(&mut *device, (tile.with(&normalized), &mut heads));
            let heads = adapters
                .v_proj
                .add(device, tile, &normalized, tile.start(), heads);
            // SAFETY: as for the keys.
            let heads = unsafe { heads.view().reshape::<Chip, m![RowTile, KvHeads, Head]>() };
            let heads = contramap::<KeyRows, { Transport::Tdma }, (), _>(device, heads);
            values = contramap::<_, { Transport::Tdma }, (), _>(device, (values, at, &heads));
        }

        let cache =
            (attention.cache.write).forward(&mut *device, (cache, (&keys, &values), work, layer));
        let attended = (attention.attend).forward(
            &mut *device,
            (&cache, (&queries, &keys, &values), work, layer),
        );
        // SAFETY: a row's query heads in turn are its features.
        let attended =
            unsafe { attended.reshape::<Chip, m![{ Symbol<Reach> }, { Symbol<QueryWidth<C>> }]>() };

        let gain = &post_attention_layernorm.weight.tensor;
        let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, gain);
        for at in 0..live.count::<RowTile>() {
            let tile = live.tile::<RowTile>(at);
            let own = Live::<(), RowTile>::all().subrange(0, tile.rows());
            let reach = Live::<(), Reach>::all().subrange(tile.start(), tile.rows());
            let mut projected = hbm();
            (attention.o_proj).forward(&mut *device, (reach.with(&attended), &mut projected));
            let projected = adapters
                .o_proj
                .add(device, reach, &attended, tile.start(), projected);
            let projected = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, &projected);
            let rows = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&hidden, at));
            let residual = add(device, (rows.view(), projected.view()));
            let rows = rms_norm(device, (&residual, &gain, F32::<E>));
            normalized = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (normalized, at, &rows),
            );

            let mut projected = hbm();
            Linear::new(&gate_up.weight.tensor, ())
                .forward(&mut *device, (tile.with(&normalized), &mut projected));
            let projected =
                (adapters.gate_up).add(device, tile, &normalized, tile.start(), projected);
            let mut product = hbm();
            SwiGlu.forward(&mut *device, (&projected, &mut product, tile));
            let mut fed = hbm();
            Linear::new(&down.weight.tensor, ())
                .forward(&mut *device, (own.with(&product), &mut fed));
            let fed = adapters
                .down_proj
                .add(device, own, &product, tile.start(), fed);
            let fed = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, &fed);
            let rows = add(device, (residual.view(), fed.view()));
            hidden =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (hidden, at, &rows));
        }
        Flow {
            hidden,
            cache,
            layer: layer + 1,
        }
    }
}

/// Layer `layer`'s adapters of `held`, a call's adapters, with their `selections`.
pub fn adapted<'t, const C: Config, const LAYERS: usize, const N: usize>(
    held: [&'t Adapter<C, LAYERS, Dram>; N],
    layer: usize,
    (one, two): &'t Selections<N>,
) -> Adapted<'t, C, N> {
    let terms = held.map(|adapter| &adapter[layer]);
    Projections {
        q_proj: lora::Adapters {
            terms: terms.map(|t| &t.q_proj),
            selections: one,
        },
        k_proj: lora::Adapters {
            terms: terms.map(|t| &t.k_proj),
            selections: one,
        },
        v_proj: lora::Adapters {
            terms: terms.map(|t| &t.v_proj),
            selections: one,
        },
        o_proj: lora::Adapters {
            terms: terms.map(|t| &t.o_proj),
            selections: one,
        },
        gate_up: lora::Adapters {
            terms: terms.map(|t| t.gate_up.term()),
            selections: two,
        },
        down_proj: lora::Adapters {
            terms: terms.map(|t| &t.down_proj),
            selections: one,
        },
    }
}

/// The adapters of a layer in a call that runs none.
pub fn unadapted<const C: Config>() -> Adapted<'static, C, 0> {
    adapted::<C, 0, 0>([], 0, const { &([], []) })
}

/// The rows a call runs at most when each attends all of its `W` windows as a work item: the
/// compiled items hold 64 rows of the shared context and 16 of a longer one.
pub const fn rows<W: AxisName>() -> usize {
    if W::SIZE <= Chunks::SIZE { 64 } else { 16 }
}

/// Runs the embedding, the layers, and the final norm over the base model, returning the
/// normalized rows and the selected row mask for the head.
#[inline]
pub(crate) fn run_body<
    'a,
    's,
    const C: Config,
    Layers,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    (body, rotary): (&DecoderBody<C, Layers, EPSILON>, &Position<C>),
    (input, embedded, blocks): (
        &mut Input<&'a Operands<C>>,
        &'s mut HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
        &'s mut &mut Blocks<KvHeads, Head>,
    ),
    run_stack: impl FnOnce(&mut Device, &Layers, HiddenHbm<C>, Launch<'_, C>) -> HiddenHbm<C>,
) -> (
    HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
    &'a Selected<Capacity>,
) {
    let live = Live::<(), Capacity>::read(&input.live);
    let rotary = SplitHalf::<Head, _> {
        frequency: &rotary.frequency,
        head: PhantomData,
    };
    let (
        attention::Context {
            positions: group_rot,
            write: slots,
            read: work_ctx,
        },
        selected,
    ) = rotary.forward(&mut *device, (live, &mut input.attention));
    let (rot_low, rot_high) = split_rotary::<C, 0>(&mut *device, &group_rot.frequency, live);
    let tempered = match const { C.tempered } {
        true => Some(split_rotary::<C, 1>(
            &mut *device,
            &group_rot.frequency,
            live,
        )),
        false => None,
    };
    let Normalized {
        body: Backbone {
            embed_tokens: embedding,
            layers: stack,
        },
        norm,
    } = body;
    embedding.forward(
        &mut *device,
        embedding::Launch {
            ids: &input.tokens,
            count: live,
            output: embedded,
        },
    );
    let hidden = {
        let mut rows: HiddenHbm<C> = hbm();
        for tile in 0..live.count::<RowTile>() {
            let source = embedded
                .view()
                .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                    { Part<Hidden<C>> },
                    { Symbol<Capacity> } / RowTile = 1 # ({ Symbol<Capacity> } / RowTile),
                    { Symbol<Capacity> } % RowTile,
                    { Offset<Hidden<C>> }
                ]>(tile);
            // SAFETY: the source tile holds `RowTile` rows per feature part under the same outer stride.
            let source = unsafe {
                source.reshape::<Chip, m![
                    { Part<Hidden<C>> },
                    1 # ({ Symbol<Capacity> } / RowTile),
                    RowTile,
                    { Offset<Hidden<C>> }
                ]>()
            };
            let parts = contramap::<PartsDm<C>, { Transport::Tdma }, (), _>(device, source);
            // Through DM, so that neither side of HBM moves a part of a burst.
            let mut dm = alloc::<RowsDm<C>>();
            contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dm.view_mut()));
            rows = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (rows, tile, &dm));
        }
        rows
    };
    let stride = blocks.tokens.len() / DEPTH;
    let cache = paged::Cache {
        blocks: &mut **blocks,
        slots,
        rows: live,
        stride,
    };
    let launch = Launch {
        rows: live.rows(),
        rotation: (&rot_low, &rot_high),
        tempered: tempered.as_ref().map(|(low, high)| (low, high)),
        cache,
        work: &work_ctx,
    };
    let out = run_stack(&mut *device, stack, hidden, launch);
    let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, &norm.weight.tensor);
    let mut head: HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>> = hbm();
    for tile in 0..live.count::<RowTile>() {
        let x = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&out, tile));
        let y = rms_norm(device, (&x, &gain, F32::<EPSILON>));
        let mut parts = alloc::<PartsDm<C>>();
        contramap::<_, { Transport::Tdma }, (), _>(device, (y.view(), parts.view_mut()));
        let dst = head
            .view_mut()
            .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                { Part<Hidden<C>> },
                { Symbol<Capacity> } / RowTile = 1 #{!} ({ Symbol<Capacity> } / RowTile),
                { Symbol<Capacity> } % RowTile,
                { Offset<Hidden<C>> }
            ]>(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<Chip, m![
                { Part<Hidden<C>> },
                1 #{!} ({ Symbol<Capacity> } / RowTile),
                RowTile,
                { Offset<Hidden<C>> }
            ]>()
        };
        contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dst));
    }
    (head, selected)
}

/// The heads `rows` normed by `gain`, or as they are where the family has no norm.
#[inline]
pub(crate) fn normalize<Rows, S: M, const EPSILON: usize>(
    device: &mut Device,
    rows: Rows,
    gain: &Option<HeadGainDm<S>>,
) -> Rows
where
    RmsNorm<Head, F32<EPSILON>, Chip, ()>:
        for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>,
{
    match gain {
        Some(gain) => {
            RmsNorm::<Head, F32<EPSILON>, Chip, ()>::new(()).forward(device, (&rows, gain))
        }
        None => rows,
    }
}

/// The low and the high halves of the live rows' rotations, those of the `SHIFT`-th table a launch
/// gathers: the keys', then the queries' own where they are [`tempered`](Config::tempered).
#[inline]
pub(crate) fn split_rotary<const C: Config, const SHIFT: usize>(
    device: &mut Device,
    grouped: &rotary::group::Rotation<Slots<C>, rotary::Row<Head>>,
    live: Live<(), Capacity>,
) -> (RotHbm, RotHbm) {
    type Half = rotary::Row<Head>;
    type Tile = crate::functional::rotary::group::Tile;
    type Tiles = m![{ Symbol<Capacity> } / Tile];
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    type HalvesHbm = HbmTensor<bf16, Chip, m![{ Tiles }, Tile, OutputHalf, Half]>;
    let (mut low, mut high) = (alloc::<HalvesHbm>(), alloc::<HalvesHbm>());
    for tile in 0..live.count::<Tile>() {
        let slot = if const { SHIFT == 0 } {
            tile
        } else {
            SHIFT * const { Capacity::SIZE / Tile::SIZE } + tile
        };
        #[unroll]
        for half in 0..InputHalf::SIZE {
            let into = if half == 0 { &mut low } else { &mut high };
            let staged = contramap::<StageDm, { Transport::Tdma }, (), _>(
                device,
                grouped
                    .view()
                    .tile::<m![{ Symbol<Slots<C>> }], 1, m![
                        { Symbol<Slots<C>> } = 1 # ({ Symbol<Slots<C>> }),
                        Tile,
                        OutputHalf,
                        InputHalf,
                        Half
                    ]>(slot)
                    .tile::<m![InputHalf], 1, m![
                        { Symbol<Slots<C>> } = 1 # ({ Symbol<Slots<C>> }),
                        Tile,
                        OutputHalf,
                        InputHalf = 1 # InputHalf,
                        Half
                    ]>(half),
            );
            let into = into.view_mut().tile::<Tiles, 1, m![
                { Tiles } = 1 #{!} ({ Tiles }),
                Tile,
                OutputHalf,
                Half
            ]>(tile);
            contramap::<_, { Transport::Tdma }, (), _>(device, (staged.view(), into));
        }
    }
    // SAFETY: the tiles are the launch's rows, and the output halves of a row its head, in order.
    (unsafe { low.reshape() }, unsafe { high.reshape() })
}

/// The rows of a launch through the base model's layers in turn, each layer's projections run with
/// the adapters `A` its slot holds.
fn walk<'a, 's, 'b, const C: Config, L, const N: usize, const E: usize, A>(
    device: &mut Device,
    base: &Base<C, L, N, E>,
    (input, body): (
        &mut Input<&'a Operands<C>>,
        Body<'s, C, Stack<'b, [Layer<A>; N]>>,
    ),
) -> Outcome<'a, C>
where
    L: Transfer<In<Dram> = L>
        + for<'f, 'l> Module<(Flow<'f, C>, Reads<'f, C>, &'l mut Layer<A>), Output = Flow<'f, C>>,
{
    let ((embedded, (blocks, slots)), ()) = body;
    run_body::<C, _, N, E>(
        device,
        (&base.body, &base.rotary_emb),
        (input, embedded, blocks),
        |device, stack, hidden, launch| {
            let reads = Reads {
                live: launch.cache.rows,
                queries: launch.queries(),
                keys: launch.rotation,
                work: launch.work,
            };
            let flow = Flow {
                hidden,
                cache: launch.cache,
                layer: 0,
            };
            Stacked::<L, N>(stack)
                .forward(device, (flow, reads, slots))
                .hidden
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sequential;
    use crate::models::decoder::mistral3;
    use crate::models::decoder::qwen3::{
        ChannelScaled, Dense, QWEN3_0_6B, QWEN3_8B, Qwen3ForCausalLM,
        Qwen3ForSequenceClassification, Qwen3Model,
    };

    /// Runs on a launch's input, its layers' slots `A` and the place its head writes, `O`.
    fn runs<R, const C: Config, A, O, const N: usize>()
    where
        for<'i, 'a, 's, 'b> R: Module<(
            &'i mut Input<&'a Operands<C>>,
            State<'s, C, Stack<'b, [Layer<A>; N]>, O>,
        )>,
    {
    }

    /// Each root runs as the walk of its tree, with adapters or none, over every form of its
    /// projections.
    #[test]
    fn every_root_takes_a_launch() {
        const SMALL: Config = QWEN3_0_6B;
        type Causal<L> = Qwen3ForCausalLM<SMALL, L, 28, true>;
        type Base = Qwen3Model<SMALL, Dense<SMALL>, 28>;
        type Classifies = Qwen3ForSequenceClassification<SMALL, Dense<SMALL>, 28>;
        runs::<Sequential<Causal<Dense<SMALL>>>, SMALL, Adapted<'static, SMALL, 2>, Tokens, 28>();
        runs::<
            Sequential<Causal<ChannelScaled<SMALL>>>,
            SMALL,
            Adapted<'static, SMALL, 0>,
            Tokens,
            28,
        >();
        runs::<Sequential<Base>, SMALL, Adapted<'static, SMALL, 2>, Values<SMALL>, 28>();
        runs::<Sequential<Classifies>, SMALL, Adapted<'static, SMALL, 0>, Scores, 28>();

        const LARGE: Config = QWEN3_8B;
        type Untied = Qwen3ForCausalLM<LARGE, Dense<LARGE>, 36, false>;
        runs::<Sequential<Untied>, LARGE, Adapted<'static, LARGE, 2>, Tokens, 36>();
        const LLAMA: Config = CONFIG;
        type Llama = LlamaForCausalLM<LLAMA, super::Dense<LLAMA>, 32>;
        runs::<Sequential<Llama>, LLAMA, Adapted<'static, LLAMA, 2>, Tokens, 32>();
        const TEMPERED: Config = mistral3::CONFIG;
        type Ministral = mistral3::Mistral3ForCausalLM;
        runs::<Sequential<Ministral>, TEMPERED, Adapted<'static, TEMPERED, 2>, Tokens, 40>();
    }
}
