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
use crate::functional::attention::full::head::Replicated;
use crate::functional::attention::full::paged;
use crate::functional::attention::geometry;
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
use crate::modules::language::{Backbone, Embedding, Greedy, Normalized, Selected};
use crate::modules::linear::{HeadWidth, Linear};
use crate::modules::lora::{Layer as Projections, Rank, Ranks};
use crate::modules::normalization::{RmsNorm, head};
use crate::modules::rotary::{Rotary, SplitHalf};
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language, lora};
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{
    Chip, Parameter, Weight, alloc,
    cache::{Block, Blocks},
    hbm, live,
    live::Live,
    prelude::*,
};
use core::marker::PhantomData;
pub use schedule::{BlockScaled, ChannelScaled};
pub(in crate::models::decoder) use schedule::{CodedLayer, CodedProjections};

mod schedule;

/// Two-chip tensor-parallel FP8 decoder binding over a model's [`Config`]: the weights in the slab
/// layouts its schedule reads, and a launch's operands over an E4M3 cache.
pub mod sharded {
    use crate::functional::attention::full::paged::causal::{self, CausalChunkPages};
    use crate::functional::attention::full::paged::{
        Items, ItemsShape, LayerPool, Records, Waves, WideTime128, slots,
    };
    use crate::functional::collective::{Part, Shard};
    use crate::functional::embedding::Ids;
    use crate::models::decoder::{
        Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryHeads, Vocabulary,
    };
    use crate::modules::language::{Argmax, Greedy};
    use crate::modules::linear::Linear;
    use crate::modules::normalization::RmsNorm;
    use crate::tensor::cache::{Block, Blocks};
    use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
    use crate::tensor::scalar::{F32, Index};
    use crate::tensor::{Parameter, live, prelude::*};

    axes![MaxRows = 2048];

    /// Rows in one prompt fill of a two-chip launch.
    pub type Wide = live::Rows<256>;

    /// Combined local Q, K and V heads on one chip.
    #[derive(Clone, Debug)]
    pub struct QkvHeads<const C: Config>;

    impl<const C: Config> AxisName for QkvHeads<C> {
        const NAME: Ident = Ident::new("QkvHeads");
        const SIZE: usize = (C.query_heads() + 2 * C.kv_heads) / 2;
    }

    /// Windows of 512 cached keys a prompt chunk attends at most.
    #[derive(Clone, Debug)]
    pub struct AttnWindows<const C: Config>;

    impl<const C: Config> AxisName for AttnWindows<C> {
        const NAME: Ident = Ident::new("AttnWindows");
        const SIZE: usize = C.windows / 2;
    }

    #[derive(Clone, Debug)]
    pub(crate) struct LocalQHeads<const C: Config>;

    impl<const C: Config> AxisName for LocalQHeads<C> {
        const NAME: Ident = Ident::new("LocalQHeads");
        const SIZE: usize = C.query_heads() / 2;
    }

    pub(crate) type DecodeWaves = Waves<64>;
    pub(crate) type WideTime = WideTime128;
    pub(crate) type SlotRun = slots::Run<LocalKvHeads, f8e4m3>;
    pub(crate) type SlotCount = slots::Slot<LocalKvHeads, f8e4m3>;
    pub(crate) type CausalReach<const C: Config> = causal::Reach<AttnWindows<C>>;
    pub(crate) type PositionTable<const C: Config> = causal::PositionTable<AttnWindows<C>, Chips>;

    pub type Chips = m![{ Symbol<Shard<2>> }];
    pub type HalfHidden<const C: Config> = m![{ Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2)];
    pub type LocalHidden<const C: Config> = Part<Hidden<C>, 2>;
    pub type LocalKvHeads = Part<KvHeads, 2>;
    pub type LocalIntermediate<const C: Config> = Part<Intermediate<C>, 2>;

    pub type QkvCluster<const C: Config> =
        m![{ Symbol<QkvHeads<C>> } / ({ Symbol<QkvHeads<C>> } / 2)];
    pub type QkvBlocks<const C: Config> = m![
        { Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 2) / ({ Symbol<QkvHeads<C>> } / 8)
    ];
    pub type QkvParts<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 64)];
    pub type QkvSlices<const C: Config> = m![{ QkvBlocks<C> }, { QkvParts<C> }];
    pub type QkvElem<const C: Config> = Pair<
        m![{ Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 8), Head / 4],
        m![
            { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 64) / 16,
            Head % 4,
            { Symbol<Hidden<C>> } % 16
        ],
    >;
    pub type QkvSlabs<const C: Config> =
        m![{ QkvCluster<C> }, { QkvBlocks<C> }, { QkvParts<C> }, { QkvElem<C> }];
    pub type QkvScaleElem<const C: Config> = m![
        { QkvCluster<C> },
        { QkvBlocks<C> },
        { Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 8),
        Head
    ];

    pub type OCluster<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<Hidden<C>> } / 4)
    ];
    pub type OBlocks<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 4) / ({ Symbol<Hidden<C>> } / 16)
    ];
    pub type OParts<const C: Config> = m![{ Symbol<QueryHeads<C>> }, Head / 64];
    pub type OSlices<const C: Config> = m![{ OBlocks<C> }, { OParts<C> }];
    pub type OElem<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16) / 4,
        Head % 64 / 16,
        { Symbol<Hidden<C>> } % 4,
        Head % 16
    ];
    pub type OSlabs<const C: Config> =
        m![{ OCluster<C> }, { OBlocks<C> }, { OParts<C> }, { OElem<C> }];

    pub type MlpCluster<const C: Config> =
        m![{ Symbol<LocalIntermediate<C>> } / ({ Symbol<LocalIntermediate<C>> } / 2)];
    pub type MlpBlocks<const C: Config> = m![
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 2)
            / ({ Symbol<LocalIntermediate<C>> } / 8)
    ];
    pub type MlpParts<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 64)];
    pub type MlpSlices<const C: Config> = m![{ MlpBlocks<C> }, { MlpParts<C> }];
    pub type MlpElem<const C: Config> = m![
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 8) / 4,
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 64) / 16,
        { Symbol<LocalIntermediate<C>> } % 4,
        { Symbol<Hidden<C>> } % 16
    ];
    pub type MlpSlabs<const C: Config> =
        m![{ MlpCluster<C> }, { MlpBlocks<C> }, { MlpParts<C> }, { MlpElem<C> }];

    pub type DownOwner<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 2)];
    pub type DownBlocks<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<Hidden<C>> } / 8)
    ];
    pub type DownParts<const C: Config> =
        m![{ Symbol<LocalIntermediate<C>> } / ({ Symbol<LocalIntermediate<C>> } / 64)];
    pub type DownSlices<const C: Config> = m![{ DownBlocks<C> }, { DownParts<C> }];
    pub type DownElem<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 8) / 4,
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 64) / 16,
        { Symbol<Hidden<C>> } % 4,
        { Symbol<LocalIntermediate<C>> } % 16
    ];
    pub type DownSlabs<const C: Config> =
        m![{ DownOwner<C> }, { DownBlocks<C> }, { DownParts<C> }, { DownElem<C> }];

    pub type ScaleScalar = m![1 # 8];
    pub type HalfRows<const C: Config> = HbmTensor<bf16, Chips, m![MaxRows, { HalfHidden<C> }]>;
    pub type RotRows = HbmTensor<bf16, Chips, m![MaxRows, Head]>;
    pub type SlotTable = HbmTensor<i32, Chips, m![MaxRows]>;

    /// APPROX: keys and values are rounded to FP8, which the checkpoint does not ask for.
    pub type AttnBlocks = Blocks<LocalKvHeads, Head, Block, f8e4m3, Chips>;
    pub type CachePool<'a> = LayerPool<'a, LocalKvHeads, Head, f8e4m3, Chips>;
    pub type DecodeItems<const C: Config> =
        Items<LocalKvHeads, Groups<C>, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
    #[allow(private_interfaces, reason = "only this crate implements `Records`")]
    pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
    pub type AttnPages<const C: Config> = CausalChunkPages<AttnWindows<C>, Chips>;

    /// One layer's TP2 static FP8 parameters in memory `X`, a stack of them in `(Depth<L>, X)`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct Layers<const C: Config, X: Memory> {
        pub input_norm: X::Tensor<bf16, Chips, HalfHidden<C>>,
        pub qkv_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub qkv_codes: X::Tensor<f8e4m3, Chips, QkvSlabs<C>>,
        pub qkv_scale: X::Tensor<f32, Chips, QkvScaleElem<C>>,
        pub o_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub o_codes: X::Tensor<f8e4m3, Chips, OSlabs<C>>,
        pub o_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub post_norm: X::Tensor<bf16, Chips, HalfHidden<C>>,
        pub mlp_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub gate_codes: X::Tensor<f8e4m3, Chips, MlpSlabs<C>>,
        pub gate_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub up_codes: X::Tensor<f8e4m3, Chips, MlpSlabs<C>>,
        pub up_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub down_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub down_codes: X::Tensor<f8e4m3, Chips, DownSlabs<C>>,
        pub down_scale: X::Tensor<f32, Chips, ScaleScalar>,
    }

    /// Two-chip FP8 causal language model holding `N` distinct stacked layers. A chip embeds its
    /// half of the hidden features; both chips hold the final norm and the head whole.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct ForCausalLM<
        const C: Config,
        const N: usize,
        const E: usize,
        X: Memory = Dram,
        Stack = Layers<C, (Depth<N>, X)>,
    > {
        pub embed_tokens:
            X::Tensor<bf16, Chips, m![{ Symbol<Vocabulary<C>> }, { Symbol<LocalHidden<C>> }]>,
        pub layers: Stack,
        pub norm: RmsNorm<
            Hidden<C>,
            F32<E>,
            Chips,
            Parameter<
                m![{ Symbol<Hidden<C>> }],
                Chips,
                X::Tensor<bf16, Chips, m![{ Symbol<Hidden<C>> }]>,
            >,
        >,
        pub lm_head: Greedy<
            Hidden<C>,
            Vocabulary<C>,
            Linear<
                X::Tensor<bf16, Chips, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
                X::Tensor<f32, Chips, m![{ Symbol<Vocabulary<C>> }]>,
            >,
            Argmax<Vocabulary<C>, Chips, X::Tensor<i32, Chips, m![{ Symbol<Vocabulary<C>> }]>>,
        >,
    }

    /// A launch's next tokens, one for each selected row in order; the tokens past them are unspecified.
    pub type Tokens = HbmTensor<i32, Chips, m![MaxRows]>;

    /// What a launch reads beside its tokens, a copy on both chips; a row past the live ones holds token 0.
    #[derive(DeviceSend)]
    pub struct Operands<const C: Config> {
        /// The count of rows whose next token the launch returns, and those rows.
        pub selected: (Index<Chips>, Ids<MaxRows, Chips>),
        /// The cosines and sines of each row's position, as the rotation multiplies them.
        pub rotation: (RotRows, RotRows),
        /// Each row's cache slot, a byte offset in a layer.
        pub slots: SlotTable,
        /// The rows that attend alone over their history.
        pub items: DecodeItems<C>,
        /// The rows of one prompt chunk, or none.
        pub pages: AttnPages<C>,
    }

    /// Orders the 24 heads of a chip's fused projection: a slice holds two query heads, then a key
    /// head on cluster 0 or a value head on cluster 1.
    pub const fn fused_head(position: usize) -> usize {
        let (cluster, block, third) = (position / 12, position % 12 / 3, position % 3);
        if third < 2 {
            8 * cluster + 2 * block + third
        } else {
            16 + 4 * cluster + block
        }
    }
}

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
    const SIZE: usize = Windows::<C>::SIZE * (32 * Block::SIZE);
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

/// A selection of a launch's rows over the rank columns of its `N` adapters: one on the columns of
/// the adapter that a row runs with, zero on every other.
pub type Selection<const N: usize> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Ranks<N>> }]>;

/// What a layer's projections run with in a call of `N` adapters of dimensions `C`: each adapter's
/// terms of the layer, and the adapter of each of the launch's rows.
#[derive(DeviceSend)]
pub struct Adapted<'t, const C: Config, const N: usize> {
    pub terms: [&'t Terms<C, Dram>; N],
    pub selection: &'t Selection<N>,
}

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
