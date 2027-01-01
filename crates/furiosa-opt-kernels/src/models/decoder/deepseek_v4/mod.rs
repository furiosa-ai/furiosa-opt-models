//! DeepSeek-V4 on eight chips: a decoder of hyper-connected streams, sparse attention over
//! compressed history and routed experts.
//!
//! - A chip runs whole rows of its own. The chips share only the experts and the head's vocabulary:
//!   a [`Phase`], [`Decode`] or [`Prefill`], says how many chips split one expert.
//! - A layer adds its attention and its experts to `streams` copies of a row, mixed around each by
//!   a [`Site`]. After the first two, even layers also attend entries of 4 tokens, odd ones of 128.
//! - A launch reads a [`Plan`] and writes a [`Pool`] and a [`State`]: [`HashStep`] runs the layers
//!   that look their experts up, [`RoutedStep`] those that score them, [`TailStep`] the head.

use crate::functional::collective::Shard;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::scalar::Index;
use std::marker::{ConstParamTy, PhantomData};

mod schedule;

/// Axes whose sizes follow from a [`Config`], and from a [`Phase`] where one is named.
macro_rules! sized_axes {
    (<$c:ident> $($(#[$doc:meta])* $name:ident = $size:expr;)+) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $name<const $c: Config>;

        impl<const $c: Config> AxisName for $name<$c> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    )+};
    (<$c:ident, $p:ident> $($(#[$doc:meta])* $name:ident = $size:expr;)+) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $name<const $c: Config, $p>(PhantomData<$p>);

        impl<const $c: Config, $p: Phase<$c>> AxisName for $name<$c, $p> {
            const NAME: Ident = Ident::new(stringify!($name));
            const SIZE: usize = $size;
        }
    )+};
}

/// The causal model of dimensions `C` in memory `X`, its experts laid out for phase `P`.
///
/// `Q` quantizes the attention and shared experts; the routed experts are NVFP4. The layers are as
/// many as [`FLASH`] has, unless `Layers` names another stack.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct DeepseekV4ForCausalLM<
    const C: Config,
    const Q: Quantization,
    X: Memory = Dram,
    P: Phase<C> = Decode,
    Layers = Stack<C, Q, X, P>,
> {
    pub embed: X::Tensor<bf16, Chips, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
    pub layers: Layers,
    pub head: Head<C, X>,
    pub selection: Selection<C, X>,
    pub dispatch: DispatchTables<C, P, X>,
}

/// The layers of a model, each part stacked over the layers that have it.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layers<Every, Hash, Bias, Fine, Coarse> {
    pub every: Every,
    /// The experts of each token, in the leading layers that look them up.
    pub hash: Hash,
    /// What each expert's score takes before the best are chosen, in the later layers.
    pub bias: Bias,
    pub fine: Fine,
    pub coarse: Coarse,
}

/// [`Layers`] of [`FLASH`]'s depth.
pub type Stack<const C: Config, const Q: Quantization, X, P> = Layers<
    Layer<
        C,
        Q,
        (Depth<{ FLASH.layers }>, X),
        <P as Phase<C>>::Experts<(Depth<{ FLASH.layers }>, X)>,
    >,
    <(Depth<{ FLASH.hash_layers }>, X) as Memory>::Tensor<
        i32,
        Chips,
        m![{ Symbol<Vocabulary<C>> }, { Symbol<Selected<C>> }, Lane],
    >,
    <(Depth<{ FLASH.routed_layers() }>, X) as Memory>::Tensor<f32, Chips, Symbol<ExpertCount<C>>>,
    FinePool<C, Q, (Depth<{ FLASH.fine_layers() }>, X)>,
    CoarsePool<C, (Depth<{ FLASH.coarse_layers() }>, X)>,
>;

/// What every layer holds.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layer<const C: Config, const Q: Quantization, X: Memory, Experts> {
    pub attn_site: Site<C, X>,
    pub attn: Attention<C, Q, X>,
    pub ffn_site: Site<C, X>,
    pub gate: X::Tensor<bf16, Chips, Panels<Hidden<C>, ExpertCount<C>>>,
    pub shared_experts: SharedExperts<C, Q, X>,
    pub experts: Experts,
}

/// A hyper-connection around one branch: from the streams, the weights that mix them into the
/// branch's input and back, then the norm of that input.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Site<const C: Config, X: Memory> {
    pub weight: X::Tensor<bf16, Chips, SiteColumns<Hidden<C>, Mix<C>, Streams<C>>>,
    pub scale: X::Tensor<f32, Chips, Symbol<Mix<C>>>,
    pub base: X::Tensor<f32, Chips, Symbol<Mix<C>>>,
    pub norm: X::Tensor<bf16, Chips, Symbol<Hidden<C>>>,
}

/// Attention whose queries and outputs pass low-rank bottlenecks, and whose heads share one
/// key/value row.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Attention<const C: Config, const Q: Quantization, X: Memory> {
    pub wq_a: Dense<Q, X, Hidden<C>, QLora<C>>,
    pub q_norm: X::Tensor<bf16, Chips, Symbol<QLora<C>>>,
    pub wq_b: Scaled<
        X::Tensor<f8e4m3, Chips, SliceBlocks<QLora<C>, QueryWidth<C>>>,
        X::Tensor<f32, Chips, BlockScales<QLora<C>, QueryWidth<C>>>,
        Q,
    >,
    pub wkv: Dense<Q, X, Hidden<C>, HeadDim<C>>,
    /// The norm's gain times the scale of the cached FP8 rows.
    pub kv_norm: X::Tensor<bf16, Chips, Symbol<HeadDim<C>>>,
    /// Nonzero where the cached rows take scale 16 instead of 8.
    pub kv_scale_is16: X::Tensor<i32, Chips, m![1]>,
    /// The score each head gives to attending nothing.
    pub attn_sink: X::Tensor<f32, Chips, Symbol<Heads<C>>>,
    pub wo_a: Scaled<
        X::Tensor<f8e4m3, Chips, GroupBlocks<OGroups<C>, GroupWidth<C>, OLora<C>>>,
        X::Tensor<f32, Chips, GroupBlockScales<OGroups<C>, GroupWidth<C>, OLora<C>>>,
        Q,
    >,
    pub wo_b: Dense<Q, X, OutputWidth<C>, Hidden<C>>,
}

/// The SwiGLU every row takes beside its routed experts.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SharedExperts<const C: Config, const Q: Quantization, X: Memory> {
    pub w1: Dense<Q, X, Hidden<C>, Inter<C>>,
    pub w2: Dense<Q, X, Inter<C>, Hidden<C>>,
    pub w3: Dense<Q, X, Hidden<C>, Inter<C>>,
}

/// NVFP4 experts for [`Decode`]: a chip's quarter of each expert of its four chips.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct QuarterExperts<const C: Config, X: Memory> {
    pub gate_up: X::Tensor<i8, Chips, m![{ Symbol<LocalExperts<C, Decode>> }, { GateUpRecord }]>,
    pub down: X::Tensor<i8, Chips, m![{ Symbol<LocalExperts<C, Decode>> }, { DownRecord }]>,
}

/// NVFP4 experts for [`Prefill`]: a chip's half of each expert of its pair.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HalfExperts<const C: Config, X: Memory> {
    pub record: X::Tensor<i8, Chips, m![{ Symbol<LocalExperts<C, Prefill>> }, { HalfRecord }]>,
}

/// Pools the tokens of a block into one key/value entry: their values, weighed by a softmax of
/// their gates and of `Bias`, learned for each position of the block.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Compressor<const C: Config, X: Memory, Out: AxisName, Dim: AxisName, Bias: M + 'static> {
    pub wgate: X::Tensor<bf16, Chips, Panels<Hidden<C>, Out>>,
    pub wkv: X::Tensor<bf16, Chips, Panels<Hidden<C>, Out>>,
    pub norm: X::Tensor<bf16, Chips, m![Dim]>,
    pub ape: X::Tensor<f32, Chips, Bias>,
}

/// Entries of 4 tokens, each pooled over its own block and the one before, and the index that finds
/// the `index_topk` a row attends.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct FinePool<const C: Config, const Q: Quantization, X: Memory> {
    pub entry: Compressor<C, X, EntryPair<C>, HeadDim<C>, FineBias<HeadDim<C>>>,
    pub key: Compressor<C, X, KeyPair<C>, IndexDim<C>, FineBias<IndexDim<C>>>,
    pub wq_b: Dense<Q, X, QLora<C>, IndexWidth<C>>,
    /// The weight of each head's score.
    pub wp: X::Tensor<bf16, Chips, Panels<Hidden<C>, Heads<C>>>,
}

/// Entries of 128 tokens.
pub type CoarsePool<const C: Config, X> =
    Compressor<C, X, HeadDim<C>, HeadDim<C>, m![CoarsePositions, { Symbol<HeadDim<C>> }]>;

/// Collapses the streams, then scores a chip's quarter of the vocabulary.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Head<const C: Config, X: Memory> {
    pub hc_fn: X::Tensor<f32, Chips, StreamColumns<StreamWidth<C>, Streams<C>>>,
    pub hc_scale: X::Tensor<f32, Chips, Symbol<Streams<C>>>,
    pub hc_base: X::Tensor<f32, Chips, Symbol<Streams<C>>>,
    pub norm: X::Tensor<bf16, Chips, Symbol<Hidden<C>>>,
    pub weight: X::Tensor<f8e4m3, Chips, HeadBlocks<LocalVocabulary<C>, Hidden<C>>>,
    pub scale: X::Tensor<f32, Chips, m![1 # 8]>,
    /// Lowers the padded rows of a chip's last tile.
    pub mask: X::Tensor<f32, Chips, m![HeadTile, Lanes]>,
    /// The first tile's tokens counted down from the last, so that a maximum keeps the first.
    pub reversed: X::Tensor<i32, Chips, m![HeadTile, Lanes]>,
}

/// What choosing a row's best index entries reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Selection<const C: Config, X: Memory> {
    /// Spreads an index vector over its coordinates before it rounds to four bits.
    pub hadamard: X::Tensor<bf16, Chips, m![{ Symbol<Sequency<C>> }, { Symbol<IndexDim<C>> }]>,
    pub ranks: X::Tensor<i32, Chips, m![WaveRows, Quads, PageEntries]>,
    /// The bit each step of the search for a threshold tries.
    pub bisection: X::Tensor<i32, Chips, m![WaveRows, Quads, Bisections, 1 # 8]>,
    pub reversed: X::Tensor<i32, Chips, m![WaveRows, { Symbol<IndexTop<C>> }]>,
    /// Entries of no row, for the places a row leaves empty.
    pub blank: X::Tensor<i32, Chips, m![WaveRows, { Symbol<IndexTop<C>> }]>,
}

/// What planning the experts of a launch reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct DispatchTables<const C: Config, P: Phase<C>, X: Memory> {
    /// The first of a chip's rows among those of all chips.
    pub row_base: X::Tensor<i32, Chips, m![1 # 8]>,
    pub rows: X::Tensor<i32, Chips, Symbol<Rows<C, P>>>,
    pub experts: X::Tensor<i32, Chips, Symbol<ExpertCount<C>>>,
    /// The experts counted down, so that a maximum keeps the first of equal scores.
    pub reversed: X::Tensor<i32, Chips, Symbol<ExpertCount<C>>>,
    /// The key of each expert a chip holds, which drops the rows of the others.
    pub expert_shift: X::Tensor<i32, Chips, m![{ Symbol<LocalExperts<C, P>> }, Lanes]>,
    /// Where an expert's unused slots go, and each spare row there.
    pub spare_base: X::Tensor<i32, Chips, m![{ Symbol<LocalExperts<C, P>> }, Lanes]>,
    pub spare_rows: X::Tensor<i32, Chips, m![SpareRows]>,
    pub blocks:
        X::Tensor<i32, Chips, m![{ Symbol<LocalExperts<C, P>> }, { Symbol<ExpertBlocks<C, P>> }]>,
    pub blank_slots: X::Tensor<
        i32,
        Chips,
        m![{ Symbol<Groups<C, P>> }, { Symbol<Joined<C, P>> }, { Symbol<GroupRows<C, P>> }],
    >,
    pub blank_words: X::Tensor<
        i32,
        Chips,
        m![{ Symbol<GroupsAndSpare<C, P>> }, { Symbol<Joined<C, P>> }, SpareRows],
    >,
}

/// Rows a chip takes at once, and how the chips share the experts that these rows reach.
pub trait Phase<const C: Config>: 'static {
    /// Rows of a chip.
    const ROWS: usize;
    /// Rows of a chip whose next token the head picks.
    const HEAD_ROWS: usize;
    /// Rows that [`Plan::head_rows`] names: in decode of every chip of a switch, once they are
    /// gathered, and in prefill of a chip, before.
    const PICKED_ROWS: usize;
    /// Rows the fine pool projects: a chip's, and in prefill those of the blocks before them.
    const FINE_ROWS: usize;
    /// Chips that split each expert.
    const SHARE: usize;
    /// Experts that run together.
    const JOINED: usize;
    /// Times that [`Self::JOINED`] experts run, at most.
    const GROUPS: usize;
    /// Rows of one expert in a group.
    const GROUP_ROWS: usize;
    /// Rows whose slots a group writes together.
    const SCATTER_ROWS: usize;
    /// Pages of [`PAGE`] bytes in a layer of the [`Pool`].
    const PAGES: usize;

    /// The experts a chip holds, in memory `X`.
    type Experts<X: Memory>;

    /// Where the experts of each group start.
    type Starts: DeviceSend;

    /// Sums of expert outputs that chips `Held` hold for, or from, chips `Peer`.
    type Partials<Held: M + 'static, Peer: M + 'static>: DeviceSend;

    /// Where the closing entries of the fine pool read their terms.
    type Terms: DeviceSend;
}

/// One token a row: an expert is split over four chips, and each four chips hold half of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Decode;

impl<const C: Config> Phase<C> for Decode {
    const ROWS: usize = C.local_decode_rows;
    const HEAD_ROWS: usize = C.local_decode_rows;
    const PICKED_ROWS: usize = 4 * C.local_decode_rows;
    const FINE_ROWS: usize = C.local_decode_rows;
    const SHARE: usize = 4;
    const JOINED: usize = 8;
    const GROUPS: usize = 32;
    const GROUP_ROWS: usize = 256;
    const SCATTER_ROWS: usize = 64;
    // A multiple of three, since a coarse accumulator is three rows of FP32.
    const PAGES: usize = 22_530;

    type Experts<X: Memory> = QuarterExperts<C, X>;
    /// Of the gate and up record, then of the down record.
    type Starts = [GroupTable<C, Self>; 2];
    type Partials<Held: M + 'static, Peer: M + 'static> =
        HbmTensor<f8e4m3, Held, m![{ Peer }, { Symbol<Rows<C, Self>> }, { Symbol<Hidden<C>> }]>;
    type Terms = PooledTerms<C>;
}

/// Many tokens of a prompt: an expert is split over a pair, and each pair holds a quarter of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prefill;

impl<const C: Config> Phase<C> for Prefill {
    const ROWS: usize = C.local_prefill_rows;
    const HEAD_ROWS: usize = 128;
    const PICKED_ROWS: usize = 128;
    const FINE_ROWS: usize = 2 * C.local_prefill_rows;
    const SHARE: usize = 2;
    const JOINED: usize = 4;
    const GROUPS: usize = 48;
    const GROUP_ROWS: usize = 512;
    const SCATTER_ROWS: usize = 32;
    const PAGES: usize = 10_752;

    type Experts<X: Memory> = HalfExperts<C, X>;
    type Starts = GroupTable<C, Self>;
    /// INT8 codes, and one scale for 256 features of a row.
    type Partials<Held: M + 'static, Peer: M + 'static> = (
        HbmTensor<i8, Held, m![{ Peer }, { Symbol<Rows<C, Self>> }, { Symbol<Hidden<C>> }]>,
        HbmTensor<f32, Held, m![{ Peer }, { Symbol<Rows<C, Self>> }, { Symbol<Hidden<C>> } / 256]>,
    );
    type Terms = StagedTerms<C>;
}

/// The dimensions of a model; its other widths follow from them.
#[derive(ConstParamTy, PartialEq, Eq, Debug, Clone, Copy)]
pub struct Config {
    pub layers: usize,
    /// The leading layers that look a token's experts up instead of scoring them.
    pub hash_layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub q_lora: usize,
    pub o_lora: usize,
    pub o_groups: usize,
    /// Copies of a row that the hyper-connections mix.
    pub streams: usize,
    pub moe_inter: usize,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub sliding_window: usize,
    pub vocab: usize,
    pub chips: usize,
    /// Rows a chip decodes in one launch.
    pub local_decode_rows: usize,
    /// Prompt tokens a chip takes in one launch.
    pub local_prefill_rows: usize,
}

impl Config {
    /// The leading layers that attend the sliding window alone.
    const WINDOW_LAYERS: usize = 2;

    /// Layers that score their experts.
    pub const fn routed_layers(self) -> usize {
        self.layers - self.hash_layers
    }

    /// Layers with a [`FinePool`]: every second one after those of the window.
    pub const fn fine_layers(self) -> usize {
        (self.layers - Self::WINDOW_LAYERS).div_ceil(2)
    }

    /// Layers with a [`CoarsePool`], each after one with a fine pool.
    pub const fn coarse_layers(self) -> usize {
        (self.layers - Self::WINDOW_LAYERS) / 2
    }
}

/// The dimensions of `DeepSeek-V4-Flash-0731`.
pub const FLASH: Config = Config {
    layers: 43,
    hash_layers: 3,
    hidden: 4096,
    heads: 64,
    head_dim: 512,
    q_lora: 1024,
    o_lora: 1024,
    o_groups: 8,
    streams: 4,
    moe_inter: 2048,
    experts: 256,
    experts_per_tok: 6,
    index_head_dim: 128,
    index_topk: 512,
    sliding_window: 128,
    vocab: 129_280,
    chips: 8,
    local_decode_rows: 512,
    local_prefill_rows: 1024,
};

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// Bytes of a page of the [`Pool`].
pub const PAGE: usize = 20_480;

/// Pages that end a layer's part of the [`Pool`] and hold no block: [`BLANK_PAGES`] of zeros, which
/// empty places read, then those that rows past the live ones write.
pub const RESERVED_PAGES: usize = 122;
pub const BLANK_PAGES: usize = 53;

/// The eight chips, in two halves, `0..4` and `4..8`. A half is called a switch here, though its
/// chips may be on several PCIe switches.
pub type Chips = m![{ Symbol<Shard<8>> }];
/// The switch of a chip, and the chip on its switch.
pub type Half = m![{ Symbol<Shard<8>> } / 4];
pub type InHalf = m![{ Symbol<Shard<8>> } % 4];
/// The pair of a chip, and the chip in its pair.
pub type ChipPair = m![{ Symbol<Shard<8>> } / 2];
pub type InPair = m![{ Symbol<Shard<8>> } % 2];

/// The other side of an exchange: every chip, those of a switch, or those of a pair.
pub type Peer8 = Symbol<Owners<8>>;
pub type Peer4 = Symbol<Owners<4>>;
pub type Peer2 = Symbol<Owners<2>>;

/// Chips that all hold what every chip, every chip of their switch, or both of their pair gave.
pub type All8 = Broadcast<8>;
pub type AllInHalf = m![{ Half }, { Broadcast<4> }];
pub type AllInPair = m![{ ChipPair }, { Broadcast<2> }];

/// The `N` chips that parts of an exchange are for, or came from.
#[derive(Clone, Copy, Debug)]
pub struct Owners<const N: usize>;

impl<const N: usize> AxisName for Owners<N> {
    const NAME: Ident = Ident::new("Owners");
    const SIZE: usize = N;
}

axes![
    Lane = 2,
    Lanes = 8,
    Halves = 2,
    Quads = 4,
    WaveRows = 128,     // rows that the attention of a launch takes at once
    BlockEntries = 128, // cached rows that one offset table names
    SpareRows = 64,
    RouteLanes = 16,
    HeadTile = 2048,
    Candidates = 1024, // the best two of every 64 tokens that a chip scores
    WordBits = 32,
    CoarsePositions = 130, // 128 positions, then what no token takes: the lowest, and zero
    FinePositions = 4,
    PageEntries = 256,
    KeyPages = 8,        // pages of index keys scored at once
    CandidatePages = 24, // pages that hold the entries a quarter of a row's scores can choose
    Bisections = 16,
    AttendBlocks = 5, // the window, then four of chosen entries
    CoarseBlocks = 8, // blocks of coarse entries that the longest history fills
    ReachBlocks = 9,  // the window, then those blocks
    IndexChunks = 32,
    Spans = 512,
    PoolTerms = 8,   // the tokens an entry of the fine pool weighs
    AccumFields = 3, // the parts of a running softmax
    SiteTerms = 8,   // the branch and the streams, padded
    ExpertSlices = 64,
    DownOutputs = 8,
    DownInputs = 8,
    GateUpKib = 37,
    DownKib = 18,
    HalfKib = 55,
    Kib = 1024
];

/// Bytes of an expert in the layouts of its phase: each slice's codes, scales and tensor scales.
pub type GateUpRecord = m![ExpertSlices, GateUpKib, Kib];
pub type DownRecord = m![DownOutputs, DownInputs, DownKib, Kib];
pub type HalfRecord = m![Halves, ExpertSlices, HalfKib, Kib];

sized_axes! {<C>
    Hidden = C.hidden;
    Streams = C.streams;
    /// Features of every stream together.
    StreamWidth = C.streams * C.hidden;
    /// Weights of a [`Site`]: stream to stream, streams to branch and branch to streams.
    Mix = C.streams * (C.streams + 2);
    Heads = C.heads;
    HeadDim = C.head_dim;
    QLora = C.q_lora;
    OLora = C.o_lora;
    OGroups = C.o_groups;
    QueryWidth = C.heads * C.head_dim;
    /// Attention output that one output group reads.
    GroupWidth = C.heads * C.head_dim / C.o_groups;
    /// The bottleneck of every output group together.
    OutputWidth = C.o_groups * C.o_lora;
    Inter = C.moe_inter;
    ExpertCount = C.experts;
    /// Experts of a row.
    Selected = C.experts_per_tok;
    IndexDim = C.index_head_dim;
    /// Rows of the Hadamard matrix.
    Sequency = C.index_head_dim;
    IndexWidth = C.heads * C.index_head_dim;
    /// Entries a row attends out of a [`FinePool`].
    IndexTop = C.index_topk;
    /// A token's part of an entry, or of its key, for its own block and for the next.
    EntryPair = 2 * C.head_dim;
    KeyPair = 2 * C.index_head_dim;
    /// Tokens, then the zero rows that let the head tile.
    Vocabulary = C.vocab.next_power_of_two();
    /// Tokens one chip of a switch scores.
    LocalVocabulary = Vocabulary::<C>::SIZE / 4;
    /// What a token leaves for the entries it may still join: its part of the entry and of the key.
    SourceWidth = C.head_dim + C.index_head_dim;
}

sized_axes! {<C, P>
    Rows = P::ROWS;
    GlobalRows = C.chips * P::ROWS;
    /// An output of each expert of each row, and of the spare rows that unused places write.
    Slots = (GlobalRows::<C, P>::SIZE + SpareRows::SIZE) * C.experts_per_tok;
    LocalExperts = C.experts * P::SHARE / C.chips;
    Joined = P::JOINED;
    Groups = P::GROUPS;
    GroupsAndSpare = P::GROUPS + 1;
    GroupRows = P::GROUP_ROWS;
    ScatterRows = P::SCATTER_ROWS;
    /// Blocks of [`GroupRows`] that one expert may take, when every row routes to it.
    ExpertBlocks = GlobalRows::<C, P>::SIZE / P::GROUP_ROWS;
    /// Rows of the coarse pool: a chip's, then a wave that pooled spans write.
    CoarseRows = P::ROWS + WaveRows::SIZE;
    FineRows = P::FINE_ROWS;
    HeadRows = P::HEAD_ROWS;
    PickedRows = P::PICKED_ROWS;
    /// Rows of a switch that its four chips score together.
    HalfHeadRows = 4 * P::HEAD_ROWS;
    /// The same rows, eight together, and those of every chip.
    PickedLanes = HalfHeadRows::<C, P>::SIZE / Lanes::SIZE;
    PublishedLanes = C.chips * PickedLanes::<C, P>::SIZE;
    /// Cached rows of a layer, and of the two layers that share a fine pool.
    LaneRows = P::PAGES * PAGE / C.head_dim;
    PairRows = 2 * LaneRows::<C, P>::SIZE;
    /// Index keys of a layer, and of two, at four bits a coordinate.
    LaneKeys = P::PAGES * PAGE / (C.index_head_dim / 2);
    PairKeys = 2 * LaneKeys::<C, P>::SIZE;
    /// Tokens whose parts of later entries two layers keep: a gate and a value for each of two.
    PairSources = 2 * P::PAGES * PAGE / (4 * 4 * SourceWidth::<C>::SIZE);
    /// Running sums of a layer's coarse entries.
    LaneAccums = P::PAGES * PAGE / (4 * AccumFields::SIZE * C.head_dim);
}

/// A quantized projection, its codes in blocks of 128 outputs by 128 inputs.
pub type Dense<const Q: Quantization, X, I, O> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chips, Blocks<I, O>>,
    <X as Memory>::Tensor<f32, Chips, BlockScales<I, O>>,
    Q,
>;

pub type Blocks<I, O> = m![O / 128, I / 128, O % 128, I % 128];

/// One scale for each of the [`Blocks`], in every lane of a packet.
pub type BlockScales<I, O> = m![O / 128, I / 128, 1 # 8];

/// [`Blocks`] in the order a tile loads: one of the four that a slice holds, of every slice.
pub type SliceBlocks<I, O> = m![
    O % 512 / 128,
    O / (O / 2),
    O % (O / 2) / 512,
    I / 128,
    O % 128,
    I % 128
];

/// [`SliceBlocks`] of `G` projections side by side, half of them on each cluster.
pub type GroupBlocks<G, I, O> = m![
    O % 512 / 128,
    G % 2,
    G / 2,
    O / 512,
    I / 128,
    O % 128,
    I % 128
];
pub type GroupBlockScales<G, I, O> = m![G, O / 128, I / 128, 1 # 8];

/// A BF16 matrix in panels of 32 inputs.
pub type Panels<I, O> = m![I / 32, O, I % 32];

/// A site's weights by the part of the features that one of 32 slices holds.
pub type SiteColumns<H, Mix, Streams> = m![H / (H / 32), Mix, Streams, H % (H / 32)];
pub type StreamColumns<W, Streams> = m![W / 64, Streams, W % 64];
pub type HeadBlocks<V, H> = m![V / 512, H / 64, V % 512, H % 64];
pub type FineBias<Dim> = m![FinePositions, Halves, Dim];

/// `R` rows of `W` features on every chip.
pub type Table<D, R, W> = HbmTensor<D, Chips, m![R, W]>;
/// An `i32` for each of `R` rows.
pub type Ids<R> = HbmTensor<i32, Chips, m![R]>;
/// For each of `R` rows, the `N` cached rows it attends.
pub type Offsets<R, N> = HbmTensor<i32, Chips, m![R, N]>;
/// A value for each cached row of each of the `B` blocks that a wave of rows attends.
pub type Attended<D, R, B = AttendBlocks> =
    HbmTensor<D, Chips, m![R / 128, B, R % 128, BlockEntries]>;
/// A runtime count, the same on every chip.
pub type Count = Index<Chips>;
/// A row's streams.
pub type StreamRows<const C: Config, P> = HbmTensor<
    bf16,
    Chips,
    m![{ Symbol<Rows<C, P>> }, { Symbol<Streams<C>> }, { Symbol<Hidden<C>> }],
>;
/// A value for each expert of each group.
pub type GroupTable<const C: Config, P> =
    HbmTensor<i32, Chips, m![{ Symbol<Groups<C, P>> }, { Symbol<Joined<C, P>> }]>;
/// What each row of `Peer` takes of the candidates in the vocabulary of `Held`.
pub type Offers<const C: Config, P, Held, Peer, D> = HbmTensor<
    D,
    Held,
    m![{ Peer }, { Symbol<HeadRows<C, P>> } / 8, Candidates, { Symbol<HeadRows<C, P>> } % 8],
>;

/// Cached rows of every layer. Each field is a view of one allocation: a launch reads its pages as
/// rows, index keys, sources or running sums, by layer or by the two layers of a fine pool.
#[derive(DeviceSend)]
pub struct Pool<const C: Config, P: Phase<C>> {
    pub lanes: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<EveryLayer> }, { Symbol<LaneRows<C, P>> }, { Symbol<HeadDim<C>> }],
    >,
    pub pairs: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<FineLayers> }, { Symbol<PairRows<C, P>> }, { Symbol<HeadDim<C>> }],
    >,
    /// Two 4-bit coordinates a byte.
    pub pair_keys: HbmTensor<
        i8,
        Chips,
        m![{ Symbol<FineLayers> }, { Symbol<PairKeys<C, P>> }, { Symbol<IndexDim<C>> } / 2],
    >,
    /// A token's gates and values for its own block, then for the next.
    pub sources: HbmTensor<
        f32,
        Chips,
        m![
            { Symbol<FineLayers> },
            { Symbol<PairSources<C, P>> },
            Halves,
            Lane,
            { Symbol<SourceWidth<C>> }
        ],
    >,
    pub accums: HbmTensor<
        f32,
        Chips,
        m![
            { Symbol<EveryLayer> },
            { Symbol<LaneAccums<C, P>> },
            AccumFields,
            { Symbol<HeadDim<C>> }
        ],
    >,
}

type EveryLayer = Depth<{ FLASH.layers }>;
type FineLayers = Depth<{ FLASH.fine_layers() }>;

/// What the layers of a launch hand to each other.
#[derive(DeviceSend)]
pub struct State<const C: Config, P: Phase<C>> {
    pub streams: StreamRows<C, P>,
    /// The streams between a layer's attention and its experts.
    pub streams_mid: StreamRows<C, P>,
    pub attn_mix: SiteMix<C, P>,
    pub ffn_mix: SiteMix<C, P>,
    pub attn_act_bf16: Table<bf16, Rows<C, P>, Hidden<C>>,
    pub act_bf16: Table<bf16, Rows<C, P>, Hidden<C>>,
    pub act_fp8: Table<f8e4m3, Rows<C, P>, Hidden<C>>,
    pub q_lora_bf16: Table<bf16, Rows<C, P>, QLora<C>>,
    pub q_lora_fp8: Table<f8e4m3, Rows<C, P>, QLora<C>>,
    pub kv_bf16: Table<bf16, Rows<C, P>, HeadDim<C>>,
    pub queries_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Rows<C, P>> }, { Symbol<Heads<C>> }, { Symbol<HeadDim<C>> }],
    >,
    pub attended_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Rows<C, P>> }, { Symbol<OGroups<C>> }, { Symbol<GroupWidth<C>> }],
    >,
    pub o_lora_fp8: Table<f8e4m3, Rows<C, P>, OutputWidth<C>>,
    pub attn_out_bf16: Table<bf16, Rows<C, P>, Hidden<C>>,
    pub pooling: Pooling<C, P>,
    pub gate_logits: Table<f32, Rows<C, P>, ExpertCount<C>>,
    /// Two, so that one layer is planned while the experts of the last run.
    pub groups: [ExpertGroups<C, P>; 2],
    pub routes: Routes<C, P>,
    pub shared_mid_fp8: Table<f8e4m3, Rows<C, P>, Inter<C>>,
    pub shared_out_bf16: Table<bf16, Rows<C, P>, Hidden<C>>,
    pub slots_fp8: Table<f8e4m3, Slots<C, P>, Hidden<C>>,
    pub ffn_out_bf16: Table<bf16, Rows<C, P>, Hidden<C>>,
}

/// A [`Site`]'s weights of each row, before and after they are balanced.
#[derive(DeviceSend)]
pub struct SiteMix<const C: Config, P: Phase<C>> {
    pub logits: Table<f32, Rows<C, P>, Mix<C>>,
    pub gather: Table<f32, Rows<C, P>, SiteTerms>,
    pub spread:
        HbmTensor<f32, Chips, m![{ Symbol<Rows<C, P>> }, SiteTerms, { Symbol<Streams<C>> }]>,
}

/// What the pools of a layer compute before attention reads them.
#[derive(DeviceSend)]
pub struct Pooling<const C: Config, P: Phase<C>> {
    pub coarse: Gated<CoarseRows<C, P>, HeadDim<C>>,
    pub entry: Gated<FineRows<C, P>, EntryPair<C>>,
    pub key: Gated<FineRows<C, P>, KeyPair<C>>,
    pub index_query_fp8: HbmTensor<
        f8e4m3,
        Chips,
        m![{ Symbol<Rows<C, P>> }, { Symbol<Heads<C>> }, { Symbol<IndexDim<C>> }],
    >,
    pub index_weight: Table<f32, Rows<C, P>, Heads<C>>,
    /// The entries that the index chose.
    pub chosen: Attended<i32, Rows<C, P>>,
}

/// The gate and the value of each row in a pool.
#[derive(DeviceSend)]
pub struct Gated<R: AxisName, W: AxisName> {
    pub gates: Table<f32, R, W>,
    pub values: Table<f32, R, W>,
}

/// The experts of a layer in groups that run together, and the rows of each.
#[derive(DeviceSend)]
pub struct ExpertGroups<const C: Config, P: Phase<C>> {
    /// Groups in use, the same count in each place.
    pub active: Ids<Joined<C, P>>,
    pub starts: P::Starts,
    pub gather: GroupSlots<C, P>,
    pub scatter: HbmTensor<
        i32,
        Chips,
        m![
            { Symbol<Groups<C, P>> },
            { Symbol<GroupRows<C, P>> } / ({ Symbol<ScatterRows<C, P>> }),
            { Symbol<Joined<C, P>> },
            { Symbol<GroupRows<C, P>> } % ({ Symbol<ScatterRows<C, P>> })
        ],
    >,
    /// Rows of each expert.
    pub rows: GroupTable<C, P>,
    /// The most rows of an expert in the group, in tiles of 32 and in blocks of 64.
    pub tiles: GroupTable<C, P>,
    pub blocks: GroupTable<C, P>,
}

/// A slot for each row of each expert of each group, and of the spare group.
pub type GroupSlots<const C: Config, P> = HbmTensor<
    i32,
    Chips,
    m![{ Symbol<GroupsAndSpare<C, P>> }, { Symbol<Joined<C, P>> }, { Symbol<GroupRows<C, P>> }],
>;

/// The experts of each row and their weights, from which [`ExpertGroups`] are planned.
#[derive(DeviceSend)]
pub struct Routes<const C: Config, P: Phase<C>> {
    pub keys: Table<i32, Rows<C, P>, Lanes>,
    pub weights: Table<f32, Rows<C, P>, RouteLanes>,
    pub global_keys: Table<i32, GlobalRows<C, P>, Lanes>,
    pub scatter: GroupSlots<C, P>,
    pub words: HbmTensor<
        i32,
        Chips,
        m![{ Symbol<GroupsAndSpare<C, P>> }, { Symbol<Joined<C, P>> }, SpareRows],
    >,
}

/// What the chips exchange to run each other's rows through their experts.
#[derive(DeviceSend)]
pub struct Exchange<const C: Config, P: Phase<C>> {
    pub local_x8: Table<f8e4m3, Rows<C, P>, Hidden<C>>,
    pub global_x8: Table<f8e4m3, GlobalRows<C, P>, Hidden<C>>,
    /// The weight of each expert of each row, zero for experts that a chip does not hold.
    pub weights: Table<f32, GlobalRows<C, P>, RouteLanes>,
    pub received: P::Partials<Peer8, Chips>,
}

/// What the head computes.
#[derive(DeviceSend)]
pub struct TailState<const C: Config, P: Phase<C>> {
    pub gates: Table<f32, HeadRows<C, P>, Lanes>,
    pub rows_bf16: Table<bf16, HeadRows<C, P>, Hidden<C>>,
    pub rows_fp8: Table<f8e4m3, HeadRows<C, P>, Hidden<C>>,
    pub half_fp8: Table<f8e4m3, HalfHeadRows<C, P>, Hidden<C>>,
    /// The best token of a chip's vocabulary, of each chip's, and of all of it.
    pub local: Best<Symbol<HalfHeadRows<C, P>>>,
    pub gathered: Best<m![{ Peer4 }, { Symbol<HalfHeadRows<C, P>> }]>,
    pub global: Best<Symbol<HalfHeadRows<C, P>>>,
    /// What each chip holds in `global`, chip after chip, on all of them.
    pub published: Table<i32, PublishedLanes<C, P>, Lanes>,
}

/// The highest score of each row and its token.
#[derive(DeviceSend)]
pub struct Best<R: M + 'static> {
    pub scores: HbmTensor<f32, Chips, R>,
    pub tokens: HbmTensor<i32, Chips, R>,
}

/// Where the rows of a launch read and write the [`Pool`], as byte offsets.
#[derive(DeviceSend)]
pub struct Plan<const C: Config, P: Phase<C>> {
    pub counts: Counts,
    /// Where each row's key and value go.
    pub window_write: Ids<Rows<C, P>>,
    pub window: Offsets<Rows<C, P>, BlockEntries>,
    pub coarse: Attended<i32, Rows<C, P>, CoarseBlocks>,
    /// The same of each cluster, for a wave whose rows read one pool.
    pub coarse_shared:
        HbmTensor<i32, Chips, m![{ Symbol<Rows<C, P>> } / 128, CoarseBlocks, Halves, BlockEntries]>,
    /// What the scores of the attended rows take: zero, or the lowest where there is no row.
    pub coarse_mask: Attended<f32, Rows<C, P>, ReachBlocks>,
    pub fine_mask: Attended<f32, Rows<C, P>>,
    pub coarse_steps: CoarseSteps<C, P>,
    pub coarse_spans: CoarseSpans,
    pub fine_closes: FineCloses<C, P>,
    pub index: IndexPages<Rows<C, P>>,
    /// The rows whose next token the head picks.
    pub head_rows: Ids<PickedRows<C, P>>,
}

/// Runtime counts of a launch.
#[derive(DeviceSend)]
pub struct Counts {
    pub rows: Count,
    pub head_rows: Count,
    pub index_chunks: Count,
    /// The waves whose rows read one pool, and how far each reads its index, as bits.
    ///
    /// Three bytes from the lowest, a bit for each wave: its clusters each read one pool on every
    /// chip; a row of it on any chip reads the second chunk of index keys; or a later chunk.
    pub waves: Count,
    /// How many of [`CoarseBlocks`] each wave attends past the first, in three bits a wave from the
    /// lowest: the most that a row of it needs on any chip.
    pub coarse_blocks: Count,
}

/// Rows that each join a running sum of a coarse entry, those that close it first.
#[derive(DeviceSend)]
pub struct CoarseSteps<const C: Config, P: Phase<C>> {
    pub rows: Ids<Rows<C, P>>,
    pub bias: Ids<Rows<C, P>>,
    pub accum_read: Ids<Rows<C, P>>,
    pub accum_write: Ids<Rows<C, P>>,
    pub entry_write: Ids<Rows<C, P>>,
    pub turn: Rotation<Rows<C, P>, HeadDim<C>>,
    pub live: Count,
    pub closing: Count,
}

/// Runs of rows that join one coarse entry together.
#[derive(DeviceSend)]
pub struct CoarseSpans {
    pub rows: Offsets<Spans, BlockEntries>,
    pub bias: Offsets<Spans, BlockEntries>,
    pub write: Ids<Spans>,
    pub live: Count,
}

/// Rows that close an entry of the fine pool, and what every row leaves for later ones.
#[derive(DeviceSend)]
pub struct FineCloses<const C: Config, P: Phase<C>> {
    pub entry_bias: Ids<Rows<C, P>>,
    pub key_bias: Ids<Rows<C, P>>,
    pub source_write: Ids<Rows<C, P>>,
    pub terms: P::Terms,
    pub entry_write: Ids<Rows<C, P>>,
    pub key_write: Ids<Rows<C, P>>,
    pub entry_turn: Rotation<Rows<C, P>, HeadDim<C>>,
    pub key_turn: Rotation<Rows<C, P>, IndexDim<C>>,
    pub live: Count,
}

/// The terms of a closing entry, each in the [`Pool`].
#[derive(DeviceSend)]
pub struct PooledTerms<const C: Config> {
    /// By the 128 features that a slice holds.
    pub entry_gates: HeadTerms<C>,
    pub entry_values: HeadTerms<C>,
    pub key_gates: Offsets<Rows<C, Decode>, PoolTerms>,
    pub key_values: Offsets<Rows<C, Decode>, PoolTerms>,
}

pub type HeadTerms<const C: Config> =
    HbmTensor<i32, Chips, m![{ Symbol<Rows<C, Decode>> }, { Symbol<HeadDim<C>> } / 128, PoolTerms]>;

/// The terms of a closing entry, each in [`Pooling`]: of the launch's rows, or read from the
/// [`Pool`] ahead of them.
#[derive(DeviceSend)]
pub struct StagedTerms<const C: Config> {
    /// The rows that tokens to come still need.
    pub kept_entries: Ids<Rows<C, Prefill>>,
    pub kept_keys: Ids<Rows<C, Prefill>>,
    pub previous: Ids<Rows<C, Prefill>>,
    pub entries: Offsets<Rows<C, Prefill>, PoolTerms>,
    pub keys: Offsets<Rows<C, Prefill>, PoolTerms>,
    /// One for a term of the launch's rows, whose bias is still to add.
    pub fresh: HbmTensor<f32, Chips, m![{ Symbol<Rows<C, Prefill>> }, PoolTerms, Lanes]>,
    pub live_kept: Count,
    pub live_previous: Count,
}

/// The pages of index keys that each row scores, and of the entries behind them.
#[derive(DeviceSend)]
pub struct IndexPages<R: AxisName> {
    pub keys: IndexTable<R, KeyPages>,
    pub keys_shared: HbmTensor<i32, Chips, m![R / 128, IndexChunks, Halves, Quads, KeyPages]>,
    pub entries: HbmTensor<i32, Chips, m![R, Quads, CandidatePages]>,
    pub entry_chunks: IndexTable<R, KeyPages>,
}

/// `N` offsets for each quarter of each row's part of a chunk.
pub type IndexTable<R, N> = HbmTensor<i32, Chips, m![R / 128, IndexChunks, R % 128, Quads, N]>;

/// Rotary coefficients of the rows of a launch.
#[derive(DeviceSend)]
pub struct Rope<const C: Config, P: Phase<C>> {
    /// In the layers that attend the window alone, for queries and keys, then back for the output.
    pub window: Rotation<Rows<C, P>, HeadDim<C>>,
    pub window_back: Rotation<Rows<C, P>, HeadDim<C>>,
    /// The same in the layers with a pool.
    pub pooled: Rotation<Rows<C, P>, HeadDim<C>>,
    pub pooled_back: Rotation<Rows<C, P>, HeadDim<C>>,
    pub index: Rotation<Rows<C, P>, IndexDim<C>>,
}

/// The cosines and sines that turn the `W / 2` planes of each row.
#[derive(DeviceSend)]
pub struct Rotation<R: AxisName, W: AxisName> {
    pub cos: HbmTensor<f32, Chips, m![R, W / 2]>,
    pub sin: HbmTensor<f32, Chips, m![R, W / 2]>,
}

/// What every launch over layers takes.
#[derive(DeviceSend)]
pub struct Launch<'a, const C: Config, P: Phase<C>> {
    pub pool: &'a mut Pool<C, P>,
    pub state: &'a mut State<C, P>,
    pub exchange: &'a mut Exchange<C, P>,
    pub rope: &'a Rope<C, P>,
    pub plan: &'a Plan<C, P>,
}

/// Embeds the rows and runs the layers that look their experts up by token. `Tokens` is the
/// rows' [`Ids`], or [`Fed`] ones.
#[derive(DeviceSend)]
pub struct HashStep<'a, const C: Config, P: Phase<C>, Tokens> {
    pub launch: Launch<'a, C, P>,
    pub tokens: Tokens,
}

/// Runs the layers that score their experts.
#[derive(DeviceSend)]
pub struct RoutedStep<'a, const C: Config, P: Phase<C>> {
    pub launch: Launch<'a, C, P>,
}

/// Picks the next token of the rows that [`Plan::head_rows`] names.
#[derive(DeviceSend)]
pub struct TailStep<'a, const C: Config, P: Phase<C>> {
    pub streams: &'a StreamRows<C, P>,
    pub state: &'a mut TailState<C, P>,
    pub plan: &'a Plan<C, P>,
    pub draw: Draw<'a, C, P>,
}

/// Tokens of which some are those the last launch picked, still on the chips.
#[derive(DeviceSend)]
pub struct Fed<'a, const C: Config, P: Phase<C>> {
    /// The host's tokens, which the picked ones overwrite.
    pub tokens: &'a mut Ids<Rows<C, P>>,
    pub picked: &'a Ids<HalfHeadRows<C, P>>,
    pub feed: &'a Feed<C, P>,
}

/// The rows that take a picked token, and which.
#[derive(DeviceSend)]
pub struct Feed<const C: Config, P: Phase<C>> {
    pub enabled: Count,
    pub offsets: Ids<Rows<C, P>>,
    /// All ones where a row takes the picked token.
    pub mask: Table<i32, Rows<C, P>, Lanes>,
}

/// How a launch draws tokens. Where it is not enabled, every row takes its best one.
///
/// APPROX: a draw sees the best two of every 64 neighboring tokens and no other, 4,096 in all.
/// Among those its top-k and top-p are exact, but that equal scores stay or go together.
#[derive(DeviceSend)]
pub struct Draw<'a, const C: Config, P: Phase<C>> {
    pub enabled: &'a Count,
    pub params: &'a DrawParams<C, P>,
    pub tables: &'a DrawTables,
    pub workspace: &'a mut DrawWorkspace<C, P>,
}

/// How each of a chip's rows draws.
#[derive(DeviceSend)]
pub struct DrawParams<const C: Config, P: Phase<C>> {
    /// Zero for a row that takes its best token.
    pub inverse_temperature: HbmTensor<f32, Chips, Symbol<HeadRows<C, P>>>,
    pub top_p: HbmTensor<f32, Chips, Symbol<HeadRows<C, P>>>,
    /// From one to every candidate of a switch.
    pub top_k: Ids<HeadRows<C, P>>,
    /// The uniform variate of each row, below one.
    pub uniform: HbmTensor<f32, Chips, Symbol<HeadRows<C, P>>>,
}

/// What every draw reads.
#[derive(DeviceSend)]
pub struct DrawTables {
    /// The number of each candidate among those of a switch.
    pub numbers: HbmTensor<i32, Chips, m![{ Peer4 }, Candidates, Lanes]>,
    /// The bits of a word, the highest first.
    pub bits: HbmTensor<i32, Chips, m![WordBits, Lanes]>,
}

/// Candidates of a switch's rows, before and after its chips exchange them, and the draws.
#[derive(DeviceSend)]
pub struct DrawWorkspace<const C: Config, P: Phase<C>> {
    pub offered_scores: Offers<C, P, Chips, Peer4, f32>,
    pub offered_tokens: Offers<C, P, Chips, Peer4, i32>,
    pub received_scores: Offers<C, P, m![{ Half }, { Peer4 }], InHalf, f32>,
    pub received_tokens: Offers<C, P, m![{ Half }, { Peer4 }], InHalf, i32>,
    pub own: Ids<HeadRows<C, P>>,
    pub drawn: Ids<HalfHeadRows<C, P>>,
}

/// The byte, in the part of a layer, of the zeroed entry that place `at` of a table reads. Neighbors
/// read other pages, since one bank would serve a page's reads one after another.
pub const fn blank_entry<const C: Config, P: Phase<C>>(at: usize) -> usize {
    let page = P::PAGES - RESERVED_PAGES + (at * 17 + at / 128 * 7) % BLANK_PAGES;
    page * PAGE + at * 13 % 32 * C.head_dim
}

/// What the layouts take of a phase at [`FLASH`]'s dimensions.
const fn check<P: Phase<FLASH>>() {
    assert!(P::ROWS.is_multiple_of(WaveRows::SIZE) && P::HEAD_ROWS <= P::ROWS);
    // A route's key holds its slot in 16 bits.
    assert!(GlobalRows::<FLASH, P>::SIZE * Lanes::SIZE <= 1 << 16);
    assert!(P::GROUP_ROWS.is_multiple_of(P::SCATTER_ROWS));
    // Full blocks of every route, then a partial block of each expert.
    let routes = GlobalRows::<FLASH, P>::SIZE * FLASH.experts_per_tok;
    let experts = LocalExperts::<FLASH, P>::SIZE;
    assert!(P::GROUPS * P::JOINED >= (routes - experts) / P::GROUP_ROWS + experts);
    // Each view of the pool covers its layers.
    let lane = P::PAGES * PAGE;
    assert!(LaneRows::<FLASH, P>::SIZE * FLASH.head_dim == lane);
    assert!(LaneKeys::<FLASH, P>::SIZE * FLASH.index_head_dim / 2 == lane);
    assert!(PairSources::<FLASH, P>::SIZE * 16 * SourceWidth::<FLASH>::SIZE == 2 * lane);
    assert!(LaneAccums::<FLASH, P>::SIZE * 4 * AccumFields::SIZE * FLASH.head_dim == lane);
}

const _: () = {
    check::<Decode>();
    check::<Prefill>();
    assert!(FLASH.fine_layers() + FLASH.coarse_layers() + Config::WINDOW_LAYERS == FLASH.layers);
    // Either phase holds as many bytes of experts on a chip.
    let quarter = <GateUpRecord as M>::SIZE + <DownRecord as M>::SIZE;
    assert!(<HalfRecord as M>::SIZE == 2 * quarter);
};
