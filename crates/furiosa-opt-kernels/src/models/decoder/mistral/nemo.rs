//! Mistral-NeMo 12B FP8 step on two chips: decode rows by tile, prompt chunks by fills of 256 rows.

use super::{
    Groups, Head, Hidden, Intermediate, KvHeads, LAYERS, NORM_EPSILON, Queries, SCORE_SCALE,
    Vocabulary,
};
use crate::Module;
use crate::modules::language::Greedy;
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::AccumulateTile;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention::full::paged::causal::{
    self, CausalChunkPages, LandPositions, LoadHeads, ShareHeads, resident, streamed,
};
use crate::ops::functional::attention::full::paged::{
    Items, ItemsShape, LayerPool, PagedItems, ReadItemsShape, Records, Waves, WideTime128,
};
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::linear::argmax::Argmax;
use crate::ops::functional::linear::dot::Contract;
use crate::ops::functional::linear::scale::Encode;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::functional::normalization::moments::{InvNorm, SquareSum};
use crate::ops::functional::rotary::turn::{
    LoadFirstTurns, LoadTurns, StoreCluster, StoreQueries, Turn,
};
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::{
    AllGather, ChipShard, Halves, InnerTile, LandHalves, LandTile, LeadingAxis, LoadTile, Peer,
    SendHalves, SplitHalves, StageTile, StoreTile, Swap2,
};
use crate::ops::primitives::method::{Direct, Main, Sub, Target, Tdma};
use crate::tensor::{
    Weight,
    cache::{Blocks, Layer},
    map::ConstMapping,
    memory::{Hbm, Memory},
    parallel::{Part, Shard},
    quant::scaled::Fp8Tensor,
};
use furiosa_opt_std::prelude::*;
pub use step::{Input, Tokens};

mod selected;
mod step;

axes![
    MaxRows = 2048,
    Wide = 256,
    Fills = 8,
    Narrow128 = 128,
    Narrow64 = 64,
    Narrow32 = 32,
    Narrow16 = 16,
    QkvHeads = 24,
    LocalQHeads = 16,
    AttnWindows = 16
];

pub const DEPTH: usize = LAYERS;
/// The rotary base the host's coefficients take.
pub const THETA: f32 = 1e6;
pub const EPSILON: usize = NORM_EPSILON;
pub const SCALE: usize = SCORE_SCALE;

/// One as BF16, whose sums beside the values are the softmax mass.
const ONE: bf16 = bf16::from_f32(1.0);

pub type Chips = m![{ Symbol<Shard<2>> }];
pub type HalfHidden = m![Hidden % 2560];
pub type LocalHidden = Part<Hidden, 2>;
pub type LocalKvHeads = Part<KvHeads, 2>;
pub type LocalIntermediate = Part<Intermediate, 2>;

pub type QkvCluster = m![QkvHeads / 12];
pub type QkvBlocks = m![QkvHeads % 12 / 3];
pub type QkvParts = m![Hidden / 80];
pub type QkvSlices = m![{ QkvBlocks }, { QkvParts }];
pub type QkvElem = Pair<m![QkvHeads % 3, Head / 4], m![Hidden % 80 / 16, Head % 4, Hidden % 16]>;
pub type QkvSlabs = m![{ QkvCluster }, { QkvBlocks }, { QkvParts }, { QkvElem }];
pub type QkvScaleElem = m![{ QkvCluster }, { QkvBlocks }, QkvHeads % 3, Head];

pub type OCluster = m![Hidden % 2560 / 1280];
pub type OBlocks = m![Hidden % 1280 / 320];
pub type OParts = m![Queries, Head / 64];
pub type OSlices = m![{ OBlocks }, { OParts }];
pub type OElem = m![Hidden % 320 / 4, Head % 64 / 16, Hidden % 4, Head % 16];
pub type OSlabs = m![{ OCluster }, { OBlocks }, { OParts }, { OElem }];

pub type MlpCluster = m![{ Symbol<LocalIntermediate> } / 3584];
pub type MlpBlocks = m![{ Symbol<LocalIntermediate> } % 3584 / 896];
pub type MlpParts = m![Hidden / 80];
pub type MlpSlices = m![{ MlpBlocks }, { MlpParts }];

pub type MlpElem = m![
    { Symbol<LocalIntermediate> } % 896 / 4,
    Hidden % 80 / 16,
    { Symbol<LocalIntermediate> } % 4,
    Hidden % 16
];
pub type MlpSlabs = m![{ MlpCluster }, { MlpBlocks }, { MlpParts }, { MlpElem }];

pub type DownOwner = m![Hidden / 2560];
pub type DownBlocks = m![Hidden % 2560 / 640];
pub type DownParts = m![{ Symbol<LocalIntermediate> } / 112];
pub type DownSlices = m![{ DownBlocks }, { DownParts }];

pub type DownElem = m![
    Hidden % 640 / 4,
    { Symbol<LocalIntermediate> } % 112 / 16,
    Hidden % 4,
    { Symbol<LocalIntermediate> } % 16
];
pub type DownSlabs = m![{ DownOwner }, { DownBlocks }, { DownParts }, { DownElem }];

pub type ScaleScalar = m![1 # 8];
pub type HalfRows = HbmTensor<bf16, Chips, m![MaxRows, { HalfHidden }]>;
pub type RotRows = HbmTensor<bf16, Chips, m![MaxRows, Head]>;
pub type SlotTable = HbmTensor<i32, Chips, m![MaxRows]>;

/// APPROX: keys and values are rounded to FP8, which the checkpoint does not ask for.
pub type AttnBlocks = Blocks<LocalKvHeads, Head, f8e4m3, Chips>;
pub type CachePool<'a> = LayerPool<'a, LocalKvHeads, Head, f8e4m3, Chips>;
pub type DecodeItems = Items<LocalKvHeads, Groups, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
pub type AttnPages = CausalChunkPages<AttnWindows, Chips>;

/// Stacked 40-layer TP2 static FP8 parameters for Mistral-NeMo 12B.
#[derive(DeviceSend)]
pub struct Layers<X: Memory = Hbm, const L: usize = DEPTH> {
    pub input_norm: X::Layered<L, bf16, Chips, HalfHidden>,
    pub qkv_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub qkv_codes: X::Layered<L, f8e4m3, Chips, QkvSlabs>,
    pub qkv_scale: X::Layered<L, f32, Chips, QkvScaleElem>,
    pub o_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub o_codes: X::Layered<L, f8e4m3, Chips, OSlabs>,
    pub o_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub post_norm: X::Layered<L, bf16, Chips, HalfHidden>,
    pub mlp_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub gate_codes: X::Layered<L, f8e4m3, Chips, MlpSlabs>,
    pub gate_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub up_codes: X::Layered<L, f8e4m3, Chips, MlpSlabs>,
    pub up_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub down_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub down_codes: X::Layered<L, f8e4m3, Chips, DownSlabs>,
    pub down_scale: X::Layered<L, f32, Chips, ScaleScalar>,
}

/// Mistral-NeMo 12B FP8 TP2 causal language model holding 40 distinct stacked layers. A chip embeds
/// its half of the hidden features; both chips hold the final norm and the head whole.
#[derive(DeviceSend)]
pub struct ForCausalLM<X: Memory = Hbm, const L: usize = DEPTH> {
    pub embed_tokens: X::Tensor<bf16, Chips, m![Vocabulary, { Symbol<LocalHidden> }]>,
    pub layers: Layers<X, L>,
    pub norm: RmsNorm<
        Hidden,
        EPSILON,
        Chips,
        Weight<m![Hidden], Chips, X::Tensor<bf16, Chips, m![Hidden]>>,
    >,
    pub lm_head: Greedy<
        Hidden,
        Vocabulary,
        Affine<
            X::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
            X::Tensor<f32, Chips, m![Vocabulary]>,
        >,
        Argmax<Vocabulary, Chips, X::Tensor<i32, Chips, m![Vocabulary]>>,
    >,
}

type HalfParts = m![Hidden % 2560 / 80];
type WideGainHbm = HbmTensor<bf16, Chips, HalfHidden>;

type QkvWeightDm = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, QkvElem>;
type OWeightDm = DmTensor<f8e4m3, Chips, OCluster, OSlices, OElem>;
type MlpWeightDm = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, MlpElem>;
type DownWeightDm = DmTensor<f8e4m3, Chips, DownOwner, DownSlices, DownElem>;

type TileSlice<T> = m![{ Symbol<T> } / 8 # 64];
type QkvRed<T> = m![{ QkvBlocks }, { TileSlice<T> }];
type ORed<T> = m![{ OBlocks }, { TileSlice<T> }];
type MlpRed<T> = m![{ MlpBlocks }, { TileSlice<T> }];
type DownRed<T> = m![{ DownBlocks }, { TileSlice<T> }];

type HiddenSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Hidden / 80, T, Hidden % 80]>;
type QkvRepDm<T> = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, m![T, Hidden % 80]>;

type QkvTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    QkvCluster,
    QkvSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type QkvScaleDm<T> = DmTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvScaleVrf<T> = VrfTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvProjDm<T> = DmTensor<bf16, Chips, QkvCluster, QkvRed<T>, m![T % 8, QkvHeads % 3, Head]>;

type QHbm<R> = HbmTensor<bf16, Chips, m![R, LocalQHeads, Head]>;
type KvHbm<R> = HbmTensor<bf16, Chips, m![R, { Symbol<LocalKvHeads> }, Head]>;

type OSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Queries, Head / 64, T, Head % 64]>;
type ORepDm<T> = DmTensor<f8e4m3, Chips, OCluster, OSlices, m![T, Head % 64]>;

type OTrf<T> =
    TrfTensor<f8e4m3, Chips, OCluster, OSlices, m![T % 8], m![Head % 64 / 32, T / 8, Head % 32]>;
type OScaleDm<T> = DmTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OScaleVrf<T> = VrfTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OProjDm<T> = DmTensor<bf16, Chips, OCluster, ORed<T>, m![T % 8, Hidden % 320]>;
type OHbm<T> = HbmTensor<bf16, Chips, m![{ OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;

type MlpRepDm<T> = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, m![T, Hidden % 80]>;

type MlpTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type MlpScaleDm<T> = DmTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;
type MlpScaleVrf<T> = VrfTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;

type MlpOutDm<T> =
    DmTensor<f32, Chips, MlpCluster, MlpRed<T>, m![T % 8, { Symbol<LocalIntermediate> } % 896]>;

type MlpProdDm<T> = DmTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpRed<T>,
    m![
        { Symbol<LocalIntermediate> } % 896 / 112,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type MlpDownSpillTile<T> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        T / 8,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type MlpDownSpillFull = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Fills,
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        Wide / 8,
        Wide % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type DownRepDm<T> =
    DmTensor<f8e4m3, Chips, DownOwner, DownSlices, m![T, { Symbol<LocalIntermediate> } % 112]>;

type DownTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    DownOwner,
    DownSlices,
    m![T % 8],
    m![{ Symbol<LocalIntermediate> } % 112 / 16, T / 8, { Symbol<LocalIntermediate> } % 16],
>;
type DownScaleDm<T> = DmTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownScaleVrf<T> = VrfTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownOutDm<T> = DmTensor<bf16, Chips, DownOwner, DownRed<T>, m![T % 8, Hidden % 640]>;
type DownOwnTile<T> = HbmTensor<bf16, Chips, m![{ DownBlocks }, T / 8, T % 8, Hidden % 640]>;

type DownPeerTile<T> =
    HbmTensor<bf16, Chips, m![{ DownOwner }, { DownBlocks }, T / 8, T % 8, Hidden % 640]>;

/// Hardware tile geometry for single-fill (`live <= 256`) paths; `Narrow16` keeps 2 row slices.
trait TileSpec: AxisName + 'static {
    type Cl: ConstMapping + 'static;
    type RowSlices: ConstMapping + 'static;
    type RowElem: ConstMapping + LeadingAxis + 'static;
}

impl TileSpec for Narrow16 {
    type Cl = m![Narrow16 / 8];
    type RowSlices = m![Narrow16 % 8 / 4 # 8];
    type RowElem = m![Narrow16 % 4];
}

impl TileSpec for Narrow32 {
    type Cl = m![Narrow32 / 16];
    type RowSlices = m![Narrow32 % 16 / 4 # 8];
    type RowElem = m![Narrow32 % 4];
}

impl TileSpec for Narrow64 {
    type Cl = m![Narrow64 / 32];
    type RowSlices = m![Narrow64 % 32 / 4];
    type RowElem = m![Narrow64 % 4];
}

impl TileSpec for Narrow128 {
    type Cl = m![Narrow128 / 64];
    type RowSlices = m![Narrow128 % 64 / 8];
    type RowElem = m![Narrow128 % 8];
}

impl TileSpec for Wide {
    type Cl = m![Wide / 128];
    type RowSlices = m![Wide % 128 / 16];
    type RowElem = m![Wide % 16];
}

/// Every fill of a prompt chunk at once: a slice holds 16 rows of each.
impl TileSpec for MaxRows {
    type Cl = m![MaxRows % 256 / 128];
    type RowSlices = m![MaxRows % 128 / 16];
    type RowElem = m![MaxRows / 256, MaxRows % 16];
}

type NormDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;

type NormVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;

type RedDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type BcastDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type InvRmsVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;

type RedScaleDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;

type RedScaleVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;

type GainDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;

type GainVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;

type AttnOutDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    m![{ <T as TileSpec>::RowElem }, Head % 64],
>;

type AttnInvDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;

type AttnInvVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;

/// What a prompt chunk's step does besides its contractions, and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPlan {
    /// Whether `Sub` activates the MLP product, not `Main`.
    pub sub_activation: bool,
    /// Whether the chunk's keys and values enter the cache, which every later step reads.
    pub cache_write: bool,
}

/// The plan [`run`] is built with.
pub const PLAN: StepPlan = StepPlan {
    sub_activation: selected::SUB_ACTIVATION,
    cache_write: true,
};

/// Every fill's rows, or their codes, by the slices that normalize them.
type RowsAllDm<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Fills, { <T as TileSpec>::RowElem }, Hidden % 80],
>;

type AttendedAllHbm<T> =
    HbmTensor<bf16, Chips, m![Fills, { OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;

/// A coded tile in HBM: the half this chip normalized, and the other chip's.
type Coded = Halves<f8e4m3, Chips, m![{ HalfParts }, Wide, Hidden % 80]>;

/// The sums of one chip's half of the features: its own, and the other chip's.
type Sums = Halves<bf16, Chips, m![{ DownBlocks }, Wide / 8, Wide % 8, Hidden % 640]>;

/// Both chips' heads, by pair of fills.
type SharedSpill = causal::SharedSpill<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// The query, key and value rows of a launch.
struct HeadRows<R: AxisName> {
    query: QHbm<R>,
    key: KvHbm<R>,
    value: KvHbm<R>,
}

impl<R: AxisName> HeadRows<R> {
    fn new() -> Self {
        Self {
            query: HbmTensor::new(),
            key: HbmTensor::new(),
            value: HbmTensor::new(),
        }
    }
}

impl<R: AxisName> HeadRows<R> {
    /// Stores tile `at` of the turned queries and keys, and of the values as projected.
    fn store<T: AxisName>(
        mut self,
        device: &mut Device,
        plan: StepPlan,
        at: usize,
        (turned, plain): (&QkvProjDm<T>, &QkvProjDm<T>),
    ) -> Self {
        StoreQueries.forward(device, (turned, &mut self.query, at));
        if plan.cache_write {
            StoreCluster::<0>.forward(device, (turned, &mut self.key, at));
            StoreCluster::<1>.forward(device, (plain, &mut self.value, at));
        }
        self
    }
}

// ---- causal attention of a prompt chunk ----

/// A chunk's attended rows as the output projection's codes: this chip's heads, or the other's.
type HeadSpill = causal::HeadSpill<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// What every span of a chunk's attention reads.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    query: &'a HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>,
    cache: Layer<&'a AttnBlocks>,
    pages: &'a AttnPages,
    /// Live rows of the chunk, and the cached rows before it.
    rows: usize,
    history: usize,
}

/// A chunk's attended rows as the output projection's codes.
///
/// `tail` holds the last pair of fills on its own, so that the output projection starts while
/// that pair is still on its way.
struct Attended {
    own: HeadSpill,
    all: SharedSpill,
    tail: SharedSpill,
}

impl Attended {
    fn new() -> Self {
        Self {
            own: HbmTensor::new(),
            all: HbmTensor::new(),
            tail: HbmTensor::new(),
        }
    }
}

type StreamedProduct = streamed::Product<Chips, LocalKvHeads, Groups, Head>;
type StreamedProducts = streamed::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// What a chunk without history keeps in data memory between spans.
struct Streamed {
    queries: streamed::Queried<Chips, MaxRows, LocalKvHeads, Groups, Head>,
    keys: streamed::Key<Chips, LocalKvHeads, Head>,
    values: streamed::Values<Chips, LocalKvHeads, Head>,
    excess: streamed::Excess<Chips, LocalKvHeads>,
    peaks: streamed::Peaks<Chips, MaxRows, LocalKvHeads, Groups>,
    held: StreamedProducts,
}

impl Streamed {
    /// Adds the span in data memory to block `block`, then hands its products to `settle`.
    fn visit(
        &mut self,
        device: &mut Device,
        (span, block, limit): (usize, usize, usize),
        keep: bool,
        mut settle: impl FnMut(&mut Device, &StreamedProduct, &mut StreamedProducts),
    ) {
        use streamed::*;
        let scale = f32::from_bits(SCALE as u32);
        let hidden = HideBeyond::<Groups>::new().forward(device, (&self.excess, limit));
        let resident = RegisterQueries.forward(device, (&self.queries, block));
        let raw = Score.forward(device, (&self.keys, &resident));
        let peak = VisiblePeaks.forward(device, (scale, (&raw, &hidden)));
        if span == 0 {
            let top = PeakOperand.forward(device, &peak);
            if keep {
                KeepPeak.forward(device, (&peak, &mut self.peaks, block));
            }
            let weights = Exponents.forward(device, (scale, &raw, &hidden, &top));
            let weights = RegisterWeights.forward(device, &weights);
            let product = Weigh.forward(device, (&self.values, &weights));
            settle(device, &product, &mut self.held);
        } else {
            let before = HeldPeak.forward(device, (&self.peaks, block));
            let raised = RaisePeak.forward(device, (&peak, &before));
            let top = PeakOperand.forward(device, &raised);
            let kept = DecayPeak.forward(device, (&self.peaks, block, &top));
            if keep {
                KeepPeak.forward(device, (&raised, &mut self.peaks, block));
            }
            let share = ShareOperand.forward(device, &kept);
            let weights = Exponents.forward(device, (scale, &raw, &hidden, &top));
            let weights = RegisterWeights.forward(device, &weights);
            let product = Weigh.forward(device, (&self.values, &weights));
            let decayed = DecayProduct.forward(device, (&self.held, block, &share));
            let sum = AddProducts.forward(device, (&decayed, &product));
            settle(device, &sum, &mut self.held);
        }
    }
}

type SpanKeys = resident::Key<Chips, LocalKvHeads, Head>;
type SpanValues = resident::Value<Chips, LocalKvHeads, Head>;
type BlockQueries = resident::Query<Chips, LocalKvHeads, Groups, Head>;
type SpanTags = resident::Tags<Chips, LocalKvHeads>;

/// The running state of every query block between spans of 2048 keys.
struct Running {
    peaks: resident::Bases<Chips, MaxRows, LocalKvHeads, Groups>,
    products: resident::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>,
}

/// One query block over one resident span.
struct Visit {
    span: usize,
    block: usize,
    history: usize,
    /// Whether this is the block's last span.
    ends: bool,
}

impl Visit {
    fn run(
        self,
        device: &mut Device,
        operands: SpanOperands<'_>,
        pages: &AttnPages,
        running: &mut Running,
        mut settle: impl FnMut(&mut Device, &SpanProduct, &mut SpanProducts),
    ) {
        use resident::*;
        let Self {
            span,
            block,
            history,
            ends,
        } = self;
        let start = history + block * resident::Queries::SIZE;
        let keys = span * resident::Keys::SIZE;
        // Whether every key of the span is before the block's first row.
        let whole = keys + resident::Keys::SIZE <= start;
        if span == 0 {
            if whole {
                let product = attend_sampled(device, operands, (block, ends), running);
                settle(device, &product, &mut running.products);
            } else {
                let limits = Limits::land(device, pages, (keys, start));
                let product = attend_first(device, operands, &limits, (block, ends), running);
                settle(device, &product, &mut running.products);
            }
        } else {
            if whole {
                let product = attend_whole(device, operands, block, running);
                let before = HeldProduct.forward(device, (&running.products, block));
                let sum = AddProducts.forward(device, (&before, &product));
                settle(device, &sum, &mut running.products);
            } else {
                let limits = Limits::land(device, pages, (keys, start));
                let product = attend_later(device, operands, &limits, block, running);
                let before = HeldProduct.forward(device, (&running.products, block));
                let sum = AddProducts.forward(device, (&before, &product));
                settle(device, &sum, &mut running.products);
            }
        }
    }
}

type SpanProducts = resident::Products<Chips, MaxRows, LocalKvHeads, Groups, Head>;

/// The positions of a span's keys and a block's rows, from the smaller of their starts.
struct Limits {
    keys: resident::KeyPos<Chips, LocalKvHeads>,
    rows: resident::RowPos<Chips, LocalKvHeads>,
    /// Whether each starts one after the even position it was loaded from.
    odd: (bool, bool),
}

impl Limits {
    #[inline]
    fn land(device: &mut Device, pages: &AttnPages, (keys, rows): (usize, usize)) -> Self {
        let base = keys.min(rows);
        let (keys, rows) = (keys - base, rows - base);
        Self {
            keys: LandPositions::<resident::Keys, _>::new()
                .forward(device, (&pages.positions, keys - keys % 2)),
            rows: LandPositions::<resident::Queries, _>::new()
                .forward(device, (&pages.positions, rows - rows % 2)),
            odd: (keys % 2 == 1, rows % 2 == 1),
        }
    }

    /// Tags the keys after each row.
    #[inline]
    fn tag(
        &self,
        device: &mut Device,
        zeros: &resident::ExcessI32<Chips, LocalKvHeads>,
    ) -> SpanTags {
        use resident::*;
        let (mut keys, mut rows) = (DmTensor::new(), DmTensor::new());
        if self.odd.0 {
            ShiftPositions::<1>.forward(device, (&self.keys, &mut keys));
        } else {
            ShiftPositions::<0>.forward(device, (&self.keys, &mut keys));
        }
        let keys = PositionOperand.forward(device, &keys);
        if self.odd.1 {
            ShiftPositions::<1>.forward(device, (&self.rows, &mut rows));
        } else {
            ShiftPositions::<0>.forward(device, (&self.rows, &mut rows));
        }
        let bound = BoundRows.forward(device, &rows);
        let grid = KeyGrid.forward(device, (zeros, &keys));
        let excess = PastBound.forward(device, (&grid, &bound));
        HiddenTags.forward(device, &excess)
    }
}

type SpanOperands<'a> = (&'a SpanKeys, &'a SpanValues, &'a [BlockQueries; 2]);
type SpanProduct = resident::Output<Chips, LocalKvHeads, Groups, Head>;

/// Packs row-major `[Chips, Out, In]` FP8 weights into `(Po=4, Pk=16)` single-panel DM slabs.
pub fn pack_slab(
    src: &[f8e4m3],
    chips: usize,
    out_size: usize,
    in_size: usize,
    blocks: usize,
    parts: usize,
) -> Vec<f8e4m3> {
    let half_out = out_size / 2;
    let block = half_out / blocks;
    let chunk = in_size / parts;
    assert_eq!(src.len(), chips * out_size * in_size);
    assert!(block.is_multiple_of(4) && chunk.is_multiple_of(16));
    let mut dst = vec![f8e4m3::from_f32(0.0); src.len()];
    let mut idx = 0usize;
    for c in 0..chips {
        let chip_off = c * out_size * in_size;
        for cl in 0..2 {
            for b in 0..blocks {
                let o_base = cl * half_out + b * block;
                for p in 0..parts {
                    let i_base = p * chunk;
                    for o4 in 0..(block / 4) {
                        for i16 in 0..(chunk / 16) {
                            for om in 0..4 {
                                let row = o_base + o4 * 4 + om;
                                let off = chip_off + row * in_size + i_base + i16 * 16;
                                dst[idx..idx + 16].copy_from_slice(&src[off..off + 16]);
                                idx += 16;
                            }
                        }
                    }
                }
            }
        }
    }
    dst
}

/// Moves tensors by `Tdma` into the layout the caller names or infers.
fn dma<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, Tdma>: Module<Args, Output = Dst>,
{
    Contramap::<Dst, Tdma>::new().forward(device, args)
}

/// Writes every chip's part of a tensor to all chips.
fn gather<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, AllGather<Tdma>>: Module<Args, Output = Dst>,
{
    Contramap::<Dst, AllGather<Tdma>>::new().forward(device, args)
}

/// Fills a register file from DM on `Sub`.
fn register<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Contramap<Dst, Direct<Sub>>: Module<Args, Output = Dst>,
{
    Contramap::<Dst, Direct<Sub>>::new().forward(device, args)
}

fn local_sq_tile<T: TileSpec>(device: &mut Device, res: &NormDmT<bf16, T>) -> RedDmT<T> {
    SquareSum::<Hidden, RedDmT<T>, Direct<Main>>::new().forward(device, res)
}

fn rms_norm_encode<T: TileSpec>(
    device: &mut Device,
    res: &NormDmT<bf16, T>,
    gain_hbm: &WideGainHbm,
    inv_hbm: &HbmTensor<f32, Chips, ScaleScalar>,
) -> NormDmT<f8e4m3, T> {
    let gain_dm = dma::<GainDmT<T>, _>(device, gain_hbm);
    let inv_dm = dma::<RedScaleDmT<T>, _>(device, inv_hbm);
    let local_sq = local_sq_tile::<T>(device, res);
    let peer_sq = Peer::<Swap2, RedDmT<T>, Tdma>::new().forward(device, &local_sq);
    let inv_vrf = register::<RedScaleVrfT<T>, _>(device, &inv_dm);
    let total_sq =
        Target::<Add, RedDmT<T>, Direct<Main>>::new(Add).forward(device, (&local_sq, &peer_sq));
    let inv_bcast = InvNorm::<{ Hidden::SIZE }, EPSILON, BcastDmT<T>, Direct<Main>>::new()
        .forward(device, (&total_sq, &inv_vrf));
    let gain_vrf = register::<GainVrfT<T>, _>(device, &gain_dm);
    let inv_rms_vrf = register::<InvRmsVrfT<T>, _>(device, &inv_bcast);
    Encode::<Fp8Tensor, NormDmT<f8e4m3, T>, Direct<Main>>::new()
        .forward(device, (res, &inv_rms_vrf, &gain_vrf))
}

#[allow(clippy::too_many_arguments)]
fn run_tile_layer<'c, 'i, 'p, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    history: usize,
    l: usize,
    stack: &Layers<Hbm, L>,
    res: NormDmT<bf16, T>,
    coded: NormDmT<f8e4m3, T>,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &'i DecodeItems,
    shape: &DecodeShape,
    pages: &'p AttnPages,
) -> (NormDmT<bf16, T>, NormDmT<f8e4m3, T>, CachePool<'c>)
where
    T::RowElem: crate::ops::functional::rotary::RowAxis,
{
    let qkv_w_hbm = stack.qkv_codes.layer(l);
    let qkv_sc_hbm = stack.qkv_scale.layer(l);
    let qkv_spill = gather::<HiddenSpillTile<T>, _>(device, &coded);
    let qkv_sc_dm = dma::<QkvScaleDm<T>, _>(device, &qkv_sc_hbm);
    let qkv_w = dma::<QkvWeightDm, _>(device, &qkv_w_hbm);
    let qkv_rep = dma::<QkvRepDm<T>, _>(device, &qkv_spill);
    let qkv_sc = register::<QkvScaleVrf<T>, _>(device, &qkv_sc_dm);
    let qkv_trf = register::<QkvTrf<T>, _>(device, &qkv_rep);
    let qkv_dm =
        Contract::<QkvProjDm<T>, Direct<Main>>::new().forward(device, (&qkv_trf, &qkv_w, &qkv_sc));
    let low = LoadFirstTurns::<T, QkvCluster, QkvRed<T>>::new().forward(device, rot_low);
    let high = LoadFirstTurns::<T, QkvCluster, QkvRed<T>>::new().forward(device, rot_high);
    let o_sc_dm = dma::<OScaleDm<T>, _>(device, &stack.o_scale.layer(l));
    let o_w = dma::<OWeightDm, _>(device, &stack.o_codes.layer(l));
    let turned = Turn.forward(device, (&qkv_dm, (&low, &high), 0));
    let heads = HeadRows::<MaxRows>::new().store::<T>(device, PLAN, 0, (&turned, &qkv_dm));
    let cache = Scatter.forward(
        device,
        (cache, slots, (&heads.key, &heads.value), (l, 0..rows)),
    );

    let o_rep = if causal_rows == 0 {
        let out = PagedItems::<LocalKvHeads, Groups, Head, SCALE>::default().forward(
            device,
            (&first_fill(&heads.query), &cache, (items, shape), l),
        );
        let attn_dm = dma::<AttnOutDmT<bf16, T>, _>(device, (&out, 0usize));
        let o_inv_dm = dma::<AttnInvDmT<T>, _>(device, &stack.o_inv.layer(l));
        let o_inv_vrf = register::<AttnInvVrfT<T>, _>(device, &o_inv_dm);
        let attn_fp8 = Encode::<Fp8Tensor, AttnOutDmT<f8e4m3, T>, Direct<Main>>::new()
            .forward(device, (&attn_dm, &o_inv_vrf));
        let o_spill = gather::<OSpillTile<T>, _>(device, &attn_fp8);
        dma::<ORepDm<T>, _>(device, &o_spill)
    } else {
        let chunk = Chunk {
            query: &by_head(&heads.query),
            cache: Layer {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            pages,
            rows: causal_rows,
            history,
        };
        let inv = stack.o_inv.layer(l);
        let attended = if history == 0 {
            attend_streamed::<{ Wide::SIZE }, _>(device, chunk, &inv, |_| ()).0
        } else {
            attend_resident::<{ Wide::SIZE }>(device, chunk, &inv)
        };
        LoadHeads::<Queries, T, OCluster, OSlices>::new().forward(device, (&attended.tail, 0))
    };
    let o_sc = register::<OScaleVrf<T>, _>(device, &o_sc_dm);
    let o_trf = register::<OTrf<T>, _>(device, &o_rep);
    let o_dm = Contract::<OProjDm<T>, Direct<Main>>::new().forward(device, (&o_trf, &o_w, &o_sc));
    let o_hbm = dma::<OHbm<T>, _>(device, &o_dm);
    let o_res_dm = dma::<NormDmT<bf16, T>, _>(device, &o_hbm);
    let res1 =
        Target::<Add, NormDmT<bf16, T>, Direct<Main>>::new(Add).forward(device, (&res, &o_res_dm));
    let post_w = stack.post_norm.layer(l);
    let mlp_inv = stack.mlp_inv.layer(l);
    let mlp_coded = rms_norm_encode::<T>(device, &res1, &post_w, &mlp_inv);

    let gate_sc_hbm = stack.gate_scale.layer(l);
    let up_sc_hbm = stack.up_scale.layer(l);
    let down_inv_hbm = stack.down_inv.layer(l);
    let down_sc_hbm = stack.down_scale.layer(l);
    let gate_hbm = stack.gate_codes.layer(l);
    let up_hbm = stack.up_codes.layer(l);
    let down_hbm = stack.down_codes.layer(l);

    let mlp_spill = gather::<HiddenSpillTile<T>, _>(device, &mlp_coded);
    let gate_sc_dm = dma::<MlpScaleDm<T>, _>(device, &gate_sc_hbm);
    let up_sc_dm = dma::<MlpScaleDm<T>, _>(device, &up_sc_hbm);
    let down_inv_dm = dma::<MlpScaleDm<T>, _>(device, &down_inv_hbm);
    let gate_w = dma::<MlpWeightDm, _>(device, &gate_hbm);
    let mlp_rep = dma::<MlpRepDm<T>, _>(device, &mlp_spill);
    let gate_sc = register::<MlpScaleVrf<T>, _>(device, &gate_sc_dm);
    let mlp_trf = register::<MlpTrf<T>, _>(device, &mlp_rep);

    let g =
        Contract::<MlpOutDm<T>, Direct<Main>>::new().forward(device, (&mlp_trf, &gate_w, &gate_sc));
    let up_w = dma::<MlpWeightDm, _>(device, &up_hbm);
    let up_sc = register::<MlpScaleVrf<T>, _>(device, &up_sc_dm);
    let down_sc_dm = dma::<DownScaleDm<T>, _>(device, &down_sc_hbm);
    let u = Contract::<MlpOutDm<T>, Direct<Main>>::new().forward(device, (&mlp_trf, &up_w, &up_sc));
    let down_w = dma::<DownWeightDm, _>(device, &down_hbm);
    let sw = Target::<SwiGlu, MlpOutDm<T>, Direct<Main>>::new(SwiGlu).forward(device, (&g, &u));
    let down_inv_vrf = register::<MlpScaleVrf<T>, _>(device, &down_inv_dm);
    let q = Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Main>>::new()
        .forward(device, (&sw, &down_inv_vrf));
    let down_spill = dma::<MlpDownSpillTile<T>, _>(device, &q);

    let down_rep = dma::<DownRepDm<T>, _>(device, &down_spill);
    let down_sc = register::<DownScaleVrf<T>, _>(device, &down_sc_dm);
    let down_trf = register::<DownTrf<T>, _>(device, &down_rep);
    let d = Contract::<DownOutDm<T>, Direct<Main>>::new()
        .forward(device, (&down_trf, &down_w, &down_sc));
    let down_own = dma::<DownOwnTile<T>, _>(device, (ChipShard, &d));
    let down_peer = gather::<DownPeerTile<T>, _>(device, (ChipShard, &d));

    let s0 = dma::<NormDmT<bf16, T>, _>(device, &down_own);
    let s1 = dma::<NormDmT<bf16, T>, _>(device, (&down_peer, ChipShard));
    let prev_vrf = register::<NormVrfT<T>, _>(device, &res1);
    let res2 = Target::<Add, NormDmT<bf16, T>, Direct<Main>>::new(Add)
        .forward(device, (&s0, &s1, &prev_vrf));

    let (res2, next_coded) = if l + 1 < L {
        let r = res2;

        let nw = stack.input_norm.layer(l + 1);
        let ninv = stack.qkv_inv.layer(l + 1);
        let nc = rms_norm_encode::<T>(device, &r, &nw, &ninv);
        (r, nc)
    } else {
        let r = res2;
        (r, NormDmT::<f8e4m3, T>::new())
    };
    (res2, next_coded, cache)
}

#[allow(clippy::too_many_arguments)]
fn run_tile<'c, 'i, 'p, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &'i DecodeItems,
    shape: &DecodeShape,
    pages: &'p AttnPages,
) -> (HalfRows, CachePool<'c>)
where
    T::RowElem: crate::ops::functional::rotary::RowAxis,
{
    let history = pages
        .history
        .extent::<m![{ Symbol<causal::Reach<AttnWindows>> }]>();
    let res0 = dma::<NormDmT<bf16, T>, _>(device, (&input, 0usize));
    let norm0 = stack.input_norm.layer(0);
    let inv0 = stack.qkv_inv.layer(0);
    let coded0 = rms_norm_encode::<T>(device, &res0, &norm0, &inv0);

    let (res_final, _, cache) = {
        let mut res = res0;
        let mut coded = coded0;
        let mut c = cache;
        for l in 0..L {
            (res, coded, c) = run_tile_layer::<T, L>(
                device,
                rows,
                causal_rows,
                history,
                l,
                stack,
                res,
                coded,
                rot_low,
                rot_high,
                c,
                slots,
                items,
                shape,
                pages,
            );
        }
        (res, coded, c)
    };

    let out_init = HalfRows::new();
    let out = dma::<HalfRows, _>(device, (out_init, 0usize, &res_final));
    let _ = input;
    (out, cache)
}

/// Normalizes and encodes every fill of the running residual in one pass.
fn encode_all<T: TileSpec>(
    device: &mut Device,
    all: RowsAllDm<bf16, Wide>,
    gain: &WideGainHbm,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> (RowsAllDm<bf16, Wide>, RowsAllDm<f8e4m3, Wide>) {
    // SAFETY: fill `f`'s row `r` is row `256 * f + r`, at the same place in both layouts.
    let rows: NormDmT<bf16, T> = unsafe { all.reshape() };
    let coded = rms_norm_encode::<T>(device, &rows, gain, inv);
    // SAFETY: inverse of the naming above.
    unsafe { (rows.reshape(), coded.reshape()) }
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

/// A launch's queries by the key-value head they read.
fn by_head(
    rows: &QHbm<MaxRows>,
) -> HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]> {
    // SAFETY: a key-value head's groups are consecutive query heads, which the caller only reads.
    unsafe {
        rows.view()
            .reshape::<Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>()
            .alias()
    }
}

/// The first 256 rows of a launch's queries.
fn first_fill(rows: &QHbm<MaxRows>) -> QHbm<Wide> {
    // SAFETY: a fill is 256 consecutive rows, which the caller only reads.
    unsafe {
        rows.view()
            .reshape::<Chips, m![Fills, Wide, LocalQHeads, Head]>()
            .tile::<m![Fills], 1, m![Fills = 1 # Fills, Wide, LocalQHeads, Head]>(0)
            .alias()
    }
}

#[inline]
fn send_coded(device: &mut Device, coded: &RowsAllDm<f8e4m3, Wide>, fill: usize) -> Coded {
    let mut own = HbmTensor::new();
    StageTile.forward(device, (coded, fill, &mut own));
    SendHalves.forward(device, (own, None))
}

fn land_hidden<C: M, B: M>(
    device: &mut Device,
    x: &Coded,
) -> DmTensor<f8e4m3, Chips, C, m![{ B }, Hidden / 80], m![Wide, Hidden % 80]> {
    let mut out: DmTensor<
        f8e4m3,
        Chips,
        C,
        m![{ B }, Hidden / 2560, { HalfParts }],
        m![Wide, Hidden % 80],
    > = DmTensor::new();
    LandHalves.forward(device, (x, &mut out));
    // SAFETY: `Hidden / 80` is the chip's half, then the part within it.
    unsafe { out.reshape() }
}

#[inline]
fn send_sums(device: &mut Device, y: &DownOutDm<Wide>) -> Sums {
    let (mut own, mut away) = (HbmTensor::new(), HbmTensor::new());
    SplitHalves.forward(device, (y, &mut own, &mut away));
    SendHalves.forward(device, (own, Some(away)))
}

/// Attends a chunk without history: spans of 512 keys stream past blocks of 512 rows.
///
/// Span `s` ends block `s`, whose diagonal it holds, and adds to every later block.
fn attend_streamed<const ROWS: usize, Beside>(
    device: &mut Device,
    chunk: Chunk<'_>,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
    beside: impl FnOnce(&mut Device) -> Beside,
) -> (Attended, Beside) {
    use streamed::*;
    type Kv = LocalKvHeads;
    const WIDTH: usize = streamed::Keys::<LocalKvHeads>::SIZE;
    const LAST: i32 = WIDTH as i32 - 1;
    const LAST_ODD: i32 = WIDTH as i32 - 2;
    let Chunk {
        query,
        cache,
        pages,
        rows,
        ..
    } = chunk;
    let blocks = rows.div_ceil(WIDTH).min(const { ROWS.div_ceil(WIDTH) });
    let partial = rows % WIDTH;
    let mut out = Attended::new();

    let mut state = Streamed {
        queries: DmTensor::new(),
        keys: DmTensor::new(),
        excess: DmTensor::new(),
        peaks: DmTensor::new(),
        held: DmTensor::new(),
        values: {
            let mut ones = DmTensor::new();
            ones.view_mut().memset(ONE, &mut device.sub);
            ones
        },
    };
    let inv = dma::<DmTensor<f32, Chips, Cluster<Kv>, Slices<Kv>, ScaleScalar>, _>(device, inv);
    let spaced = LandPositions::<streamed::Keys<Kv>, Spaced<Chips, Kv>>::new()
        .forward(device, (&pages.positions, 0));
    let placed = LandPositions::<streamed::Queries<Kv>, Placed<Chips, Kv>>::new()
        .forward(device, (&pages.positions, 0));
    let mut landed = LandSpan.forward(device, ((&pages.blocks, cache), 0));
    LandQueries.forward(device, (query, &mut state.queries, 0));
    let beside = beside(device);
    let mut positions = Positions::<Chips, Kv>::new();
    SpreadPositions.forward(device, (&spaced, &mut positions));
    LimitNone.forward(device, (&positions, &mut state.excess));
    let bound = BoundRows::<0>.forward(device, &placed);
    LimitAt.forward(device, (&positions, &bound, &mut state.excess, DIAGONAL));

    let finish =
        |device: &mut Device, product: &StreamedProduct, own: &mut HeadSpill, block: usize| {
            let mass = Mass.forward(device, product);
            let inv = register::<VrfTensor<f32, Chips, Cluster<Kv>, Slices<Kv>, ScaleScalar>, _>(
                device, &inv,
            );
            let coded = NormalizeCoded.forward(device, (product, &mass, &inv));
            let rows = RegroupRows.forward(device, &coded);
            StoreRows.forward(device, (&rows, own, block));
        };
    for span in 0..(blocks - 1).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
        DecodeKeys.forward(device, (&landed, &mut state.keys));
        DecodeValues.forward(device, (&landed, &mut state.values));
        state.visit(
            device,
            (span, span, DIAGONAL),
            false,
            |device, product, _| {
                finish(device, product, &mut out.own, span);
            },
        );
        ShareHeads.forward(device, (&out.own, &mut out.all, span));
        for at in 0..(blocks - 1 - span).min(const { ROWS.div_ceil(WIDTH) - 1 }) {
            let block = span + 1 + at;
            if span == 0 {
                LandQueries.forward(device, (query, &mut state.queries, block));
            }
            state.visit(
                device,
                (span, block, NONE),
                true,
                |device, product, held| {
                    KeepProduct.forward(device, (product, held, block));
                },
            );
        }
        // A load by index holds the command stream until `beside` has landed, so it comes last.
        landed = LandSpan.forward(device, ((&pages.blocks, cache), span + 1));
    }
    let last = blocks - 1;
    DecodeKeys.forward(device, (&landed, &mut state.keys));
    if partial == 0 {
        DecodeValues.forward(device, (&landed, &mut state.values));
    } else {
        // Keys after the last live row hold whatever the cache held.
        let at = WIDTH - partial;
        let shifted = LandPositions::<streamed::Keys<Kv>, Spaced<Chips, Kv>>::new()
            .forward(device, (&pages.positions, at - at % 2));
        let mut grid = Channelled::<Chips, Kv, Head>::new();
        if at % 2 == 0 {
            let distance = DeadDistance::<LAST>.forward(device, &shifted);
            DeadGrid.forward(device, (&distance, &mut grid));
        } else {
            let distance = DeadDistance::<LAST_ODD>.forward(device, &shifted);
            DeadGrid.forward(device, (&distance, &mut grid));
        }
        let dead = DeadTags.forward(device, &grid);
        DecodeLiveValues.forward(device, (&landed, &mut state.values, &dead));
    }
    state.visit(
        device,
        (last, last, DIAGONAL),
        false,
        |device, product, _| {
            finish(device, product, &mut out.own, last);
        },
    );
    ShareHeads.forward(device, (&out.own, &mut out.tail, last));
    (out, beside)
}

/// Projects a chunk's attended rows and adds them to the residual.
#[inline]
fn project_heads(
    device: &mut Device,
    attended: &Attended,
    (weight, scale): (&OWeightDm, &HbmTensor<f32, Chips, ScaleScalar>),
    pairs: usize,
    mut residual: RowsAllDm<bf16, Wide>,
) -> RowsAllDm<bf16, Wide> {
    let last = 2 * pairs - 1;
    let scale = dma::<OScaleDm<Wide>, _>(device, scale);
    let scale = register::<OScaleVrf<Wide>, _>(device, &scale);
    let project = Contract::<OProjDm<Wide>, Direct<Main>>::new();
    let mut stored = AttendedAllHbm::<Wide>::new();
    let mut landed = RowsAllDm::<bf16, Wide>::new();
    // Projects fill `f` while `.0` brings in the next, then adds the fill two before it.
    let mut step = |device: &mut Device,
                    f: usize,
                    heads: &ORepDm<Wide>,
                    coming: Option<(&SharedSpill, usize)>|
     -> Option<ORepDm<Wide>> {
        let trf = register::<OTrf<Wide>, _>(device, heads);
        if f >= 2 {
            AccumulateTile.forward(device, (&mut residual, f - 2, &landed));
        }
        let y = project.forward(device, (&trf, weight, &scale));
        let next = coming.map(|(from, at)| {
            LoadHeads::<Queries, Wide, OCluster, OSlices>::new().forward(device, (from, at))
        });
        StoreTile.forward(device, (&y, &mut stored, f));
        LoadTile.forward(device, (&stored, &mut landed, f));
        next
    };
    if pairs > 1 {
        let all = &attended.all;
        let mut next =
            LoadHeads::<Queries, Wide, OCluster, OSlices>::new().forward(device, (all, 0));
        for p in 0..pairs - 1 {
            #[unroll]
            for h in 0..2 {
                let f = 2 * p + h;
                if let Some(x) = step(device, f, &next, Some((all, (f + 1).min(last - 2)))) {
                    next = x;
                }
            }
        }
    }
    let tail = &attended.tail;
    let next =
        LoadHeads::<Queries, Wide, OCluster, OSlices>::new().forward(device, (tail, last - 1));
    if let Some(next) = step(device, last - 1, &next, Some((tail, last))) {
        let _ = step(device, last, &next, None);
    }
    AccumulateTile.forward(device, (&mut residual, last - 1, &landed));
    AccumulateTile.forward(device, (&mut residual, last, &landed));
    residual
}

/// Attends a chunk with history: blocks of 1024 rows stream past spans of 2048 resident keys.
fn attend_resident<const ROWS: usize>(
    device: &mut Device,
    chunk: Chunk<'_>,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> Attended {
    use resident::*;
    type Kv = LocalKvHeads;
    const SPAN: usize = resident::Keys::SIZE;
    const BLOCK: usize = resident::Queries::SIZE;
    let Chunk {
        query,
        cache,
        pages,
        rows,
        history,
    } = chunk;
    let pairs = rows.div_ceil(2 * Wide::SIZE);
    let blocks = rows.div_ceil(BLOCK).min(const { ROWS.div_ceil(BLOCK) });
    let spans = (history + rows)
        .div_ceil(SPAN)
        .min(causal::Reach::<AttnWindows>::SIZE / SPAN);
    let ahead = history.div_ceil(BLOCK);
    let mut out = Attended::new();

    let inv =
        dma::<DmTensor<f32, Chips, Cluster<Kv>, QuerySlices<Groups>, ScaleScalar>, _>(device, inv);
    let mut landed = Landed::<Chips, Kv, Head>::new();
    LandSpan.forward(device, ((&pages.blocks, cache), 0, &mut landed));
    let mut keys = SpanKeys::new();
    let mut values = SpanValues::new();
    values.view_mut().memset(ONE, &mut device.sub);
    let mut running = Running {
        peaks: DmTensor::new(),
        products: DmTensor::new(),
    };

    let finish = |device: &mut Device, product: &SpanProduct, own: &mut HeadSpill, block: usize| {
        let mass = Mass.forward(device, product);
        let inv = register::<VrfTensor<f32, Chips, Cluster<Kv>, QuerySlices<Groups>, ScaleScalar>, _>(
            device, &inv,
        );
        let coded = NormalizeCoded.forward(device, (product, &mass, &inv));
        let rows = RegroupRows.forward(device, &coded);
        StoreRows.forward(device, (&rows, own, block));
    };
    let decode = |device: &mut Device, landed: &_, keys: &mut SpanKeys, values: &mut SpanValues| {
        let turned = TransposeValues.forward(device, landed);
        DecodeKeys.forward(device, (landed, keys));
        DecodeValues.forward(device, (&turned, values));
    };
    let ends = |block: usize| ((block + ahead) / (SPAN / BLOCK)).min(spans - 1);
    let from = |span: usize| {
        let reach = span * (SPAN / BLOCK);
        reach - reach.min(ahead)
    };

    for span in 0..spans - 1 {
        for at in 0..(blocks - from(span)).min(const { ROWS.div_ceil(BLOCK) }) {
            let block = from(span) + at;
            if at == 0 {
                decode(device, &landed, &mut keys, &mut values);
            }
            let queries = land_block(device, query, block);
            if at == 0 {
                LandSpan.forward(device, ((&pages.blocks, cache), span + 1, &mut landed));
            }
            let at = Visit {
                span,
                block,
                history,
                ends: ends(block) == span,
            };
            at.run(
                device,
                (&keys, &values, &queries),
                pages,
                &mut running,
                |device, product, held| {
                    if ends(block) == span {
                        finish(device, product, &mut out.own, block);
                    } else {
                        KeepProduct.forward(device, (product, held, block));
                    }
                },
            );
        }
    }
    let span = spans - 1;
    let ended = from(span);
    for block in 0..ended.min(const { ROWS.div_ceil(BLOCK) - 1 }) {
        ShareHeads.forward(device, (&out.own, &mut out.all, 2 * block));
        ShareHeads.forward(device, (&out.own, &mut out.all, 2 * block + 1));
    }
    let mut last = |device: &mut Device, block: usize, first: bool, out: &mut Attended| {
        if first {
            decode(device, &landed, &mut keys, &mut values);
        }
        let queries = land_block(device, query, block);
        let at = Visit {
            span,
            block,
            history,
            ends: true,
        };
        at.run(
            device,
            (&keys, &values, &queries),
            pages,
            &mut running,
            |device, product, _| {
                finish(device, product, &mut out.own, block);
            },
        );
    };
    for at in 0..(blocks - 1 - ended).min(const { ROWS.div_ceil(BLOCK) - 1 }) {
        let block = ended + at;
        last(device, block, at == 0, &mut out);
        ShareHeads.forward(device, (&out.own, &mut out.all, 2 * block));
        ShareHeads.forward(device, (&out.own, &mut out.all, 2 * block + 1));
    }
    let block = blocks - 1;
    last(device, block, block == ended, &mut out);
    if const { ROWS > 2 * Wide::SIZE } {
        ShareHeads.forward(device, (&out.own, &mut out.all, 2 * block));
    }
    ShareHeads.forward(device, (&out.own, &mut out.tail, pairs - 1));
    out
}

#[inline]
fn land_block(
    device: &mut Device,
    query: &HbmTensor<bf16, Chips, m![MaxRows, { Symbol<LocalKvHeads> }, Groups, Head]>,
    block: usize,
) -> [BlockQueries; 2] {
    [
        resident::LandQueries.forward(device, (query, block, 0)),
        resident::LandQueries.forward(device, (query, block, 1)),
    ]
}

/// A block's first span, all of whose keys it sees: a sample of them sets the softmax base.
#[inline]
fn attend_sampled(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    (block, last): (usize, bool),
    running: &mut Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    #[unroll]
    for head in 0..2 {
        let sample = RegisterSample.forward(device, (keys, head));
        let raw = SampleScore.forward(device, (scale, (&queries[head], &sample)));
        let value = RegisterValues.forward(device, (values, head));
        let key = RegisterKeys.forward(device, (keys, head));
        let peak = SamplePeak.forward(device, &raw);
        let peak = SpanPeak.forward(device, &peak);
        if !last {
            KeepPeak.forward(device, (&peak, &mut running.peaks, (block, head)));
        }
        let base = PeakOperand.forward(device, &peak);
        ScoreExponents.forward(
            device,
            (scale, &queries[head], &key, &base, &mut weights, head),
        );
        Weigh.forward(device, ((&weights, head), value, &mut product));
    }
    product
}

/// A block's later span, all of whose keys it sees.
#[inline]
fn attend_whole(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    block: usize,
    running: &Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = RegisterKeys.forward(device, (keys, 0));
    let base = HeldPeak.forward(device, (&running.peaks, (block, 0)));
    let value = RegisterValues.forward(device, (values, 0));
    ScoreExponents.forward(device, (scale, &queries[0], &key, &base, &mut weights, 0));
    let key = RegisterKeys.forward(device, (keys, 1));
    Weigh.forward(device, ((&weights, 0), value, &mut product));
    let base = HeldPeak.forward(device, (&running.peaks, (block, 1)));
    let value = RegisterValues.forward(device, (values, 1));
    ScoreExponents.forward(device, (scale, &queries[1], &key, &base, &mut weights, 1));
    Weigh.forward(device, ((&weights, 1), value, &mut product));
    product
}

/// A block's first span when it holds keys the block must not see.
#[inline]
fn attend_first(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    limits: &Limits,
    (block, last): (usize, bool),
    running: &mut Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = RegisterKeys.forward(device, (keys, 0));
    let value = RegisterValues.forward(device, (values, 0));
    let mut zeros = ExcessI32::<Chips, LocalKvHeads>::new();
    zeros.view_mut().memset(0, &mut device.sub);
    let raw = Score.forward(device, (scale, &queries[0], &key));
    let tags = limits.tag(device, &zeros);
    let key = RegisterKeys.forward(device, (keys, 1));
    let mut weigh = |device: &mut Device,
                     raw: &Scores<_, _, _>,
                     weights: &mut Weights<_, _, _>,
                     head: usize| {
        let peak = VisiblePeak.forward(device, (raw, &tags));
        let peak = SpanPeak.forward(device, &peak);
        VisibleExponents.forward(device, ((raw, &tags, &peak), (weights, head)));
        if !last {
            KeepPeak.forward(device, (&peak, &mut running.peaks, (block, head)));
        }
    };
    weigh(device, &raw, &mut weights, 0);
    Weigh.forward(device, ((&weights, 0), value, &mut product));
    let value = RegisterValues.forward(device, (values, 1));
    let raw = Score.forward(device, (scale, &queries[1], &key));
    weigh(device, &raw, &mut weights, 1);
    Weigh.forward(device, ((&weights, 1), value, &mut product));
    product
}

/// A block's later span when it holds keys the block must not see.
#[inline]
fn attend_later(
    device: &mut Device,
    (keys, values, queries): SpanOperands<'_>,
    limits: &Limits,
    block: usize,
    running: &Running,
) -> SpanProduct {
    use resident::*;
    let scale = f32::from_bits(SCALE as u32);
    let mut weights = Weights::<Chips, LocalKvHeads, Groups>::new();
    let mut product = SpanProduct::new();
    let key = RegisterKeys.forward(device, (keys, 0));
    let base = HeldPeak.forward(device, (&running.peaks, (block, 0)));
    let value = RegisterValues.forward(device, (values, 0));
    let mut zeros = ExcessI32::<Chips, LocalKvHeads>::new();
    zeros.view_mut().memset(0, &mut device.sub);
    let raw = ScoreShifted.forward(device, (scale, &queries[0], &key, &base));
    let tags = limits.tag(device, &zeros);
    let key = RegisterKeys.forward(device, (keys, 1));
    ClearHidden.forward(device, ((&raw, &tags), (&mut weights, 0)));
    Weigh.forward(device, ((&weights, 0), value, &mut product));
    let base = HeldPeak.forward(device, (&running.peaks, (block, 1)));
    let value = RegisterValues.forward(device, (values, 1));
    let raw = ScoreShifted.forward(device, (scale, &queries[1], &key, &base));
    ClearHidden.forward(device, ((&raw, &tags), (&mut weights, 1)));
    Weigh.forward(device, ((&weights, 1), value, &mut product));
    product
}

/// Runs fills `1..2 * pairs` of a projection, each beside the exchange of a later fill.
///
/// `begin` issues a fill's contraction. `send` then starts the exchange of the fill two after it,
/// before `finish` issues what waits for the exchange of the next one.
fn walk<Carry, Begun, Fill>(
    device: &mut Device,
    pairs: usize,
    mut carry: Carry,
    begin: impl Fn(&mut Device, usize, &Carry) -> Begun,
    send: impl Fn(&mut Device, usize) -> Fill,
    finish: impl Fn(&mut Device, usize, Carry, Begun, Option<&Fill>) -> Carry,
) -> Carry {
    if pairs > 1 {
        let begun = begin(device, 1, &carry);
        let mut even = send(device, 2);
        let mut odd = send(device, 3);
        carry = finish(device, 1, carry, begun, Some(&even));
        for p in 1..pairs - 1 {
            let begun = begin(device, 2 * p, &carry);
            even = send(device, 2 * p + 2);
            carry = finish(device, 2 * p, carry, begun, Some(&odd));
            let begun = begin(device, 2 * p + 1, &carry);
            odd = send(device, 2 * p + 3);
            carry = finish(device, 2 * p + 1, carry, begun, Some(&even));
        }
        let begun = begin(device, 2 * pairs - 2, &carry);
        carry = finish(device, 2 * pairs - 2, carry, begun, Some(&odd));
    }
    let begun = begin(device, 2 * pairs - 1, &carry);
    finish(device, 2 * pairs - 1, carry, begun, None)
}

/// Runs a prompt chunk of more than one fill of 256 rows.
#[allow(clippy::too_many_arguments)]
pub fn run_prefill<'c, const L: usize>(
    device: &mut Device,
    plan: StepPlan,
    rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    mut cache: CachePool<'c>,
    slots: &SlotTable,
    pages: &AttnPages,
) -> (HalfRows, CachePool<'c>) {
    let pairs = rows.div_ceil(2 * Wide::SIZE);
    let fills = 2 * pairs;
    let last = fills - 1;
    let whole = rows.div_ceil(Wide::SIZE) - 1;
    let history = pages
        .history
        .extent::<m![{ Symbol<causal::Reach<AttnWindows>> }]>();

    let mut qkv_w = dma::<QkvWeightDm, _>(device, &stack.qkv_codes.layer(0));
    let mut residual = RowsAllDm::<bf16, Wide>::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, (&input, f));
        residual = dma(device, (residual, f, &x));
    }
    let mut coded;
    (residual, coded) = encode_all::<MaxRows>(
        device,
        residual,
        &stack.input_norm.layer(0),
        &stack.qkv_inv.layer(0),
    );

    for l in 0..L {
        let after = (l + 1).min(L - 1);

        // Queries, keys and values.
        let scale = dma::<QkvScaleDm<Wide>, _>(device, &stack.qkv_scale.layer(l));
        let scale = register::<QkvScaleVrf<Wide>, _>(device, &scale);
        let project = Contract::<QkvProjDm<Wide>, Direct<Main>>::new();
        let mut heads = HeadRows::<MaxRows>::new();
        let first = send_coded(device, &coded, 0);
        let second = send_coded(device, &coded, 1);
        let turns = LoadTurns::<Fills, Wide, QkvCluster, QkvRed<Wide>>::new();
        let low = turns.forward(device, rot_low);
        let high = turns.forward(device, rot_high);
        let turns = (&low, &high);
        let next: QkvRepDm<Wide> = land_hidden(device, &first);
        let trf = register::<QkvTrf<Wide>, _>(device, &next);
        let mut y = project.forward(device, (&trf, &qkv_w, &scale));
        let mut next: QkvRepDm<Wide> = land_hidden(device, &second);
        (next, y, heads, cache) = walk(
            device,
            pairs,
            (next, y, heads, cache),
            |device,
             f,
             (next, y, _, _): &(
                QkvRepDm<Wide>,
                QkvProjDm<Wide>,
                HeadRows<MaxRows>,
                CachePool<'c>,
            )| {
                let trf = register::<QkvTrf<Wide>, _>(device, next);
                let turned = Turn.forward(device, (y, turns, f - 1));
                (turned, project.forward(device, (&trf, &qkv_w, &scale)))
            },
            |device, f| send_coded(device, &coded, f),
            |device, f, (mut next, mut y, mut heads, mut cache), (turned, latest), coming| {
                if let Some(coming) = coming {
                    next = land_hidden(device, coming);
                }
                heads = heads.store::<Wide>(device, plan, f - 1, (&turned, &y));
                y = latest;
                if plan.cache_write && f >= 2 && f < whole + 2 {
                    let rows = (&heads.key, &heads.value);
                    cache =
                        Scatter.forward(device, (cache, slots, rows, (l, InnerTile::<256>(f - 2))));
                }
                (next, y, heads, cache)
            },
        );
        let turned = Turn.forward(device, (&y, turns, last));
        heads = heads.store::<Wide>(device, plan, last, (&turned, &y));
        if plan.cache_write {
            if whole == last {
                let rows = (&heads.key, &heads.value);
                cache = Scatter.forward(
                    device,
                    (cache, slots, rows, (l, InnerTile::<256>(last - 1))),
                );
            }
            let live = whole * Wide::SIZE..rows;
            cache = Scatter.forward(
                device,
                (cache, slots, (&heads.key, &heads.value), (l, live)),
            );
        }

        // Attention.
        let chunk = Chunk {
            query: &by_head(&heads.query),
            cache: Layer {
                blocks: &*cache.blocks,
                entry: l * cache.stride,
            },
            pages,
            rows,
            history,
        };
        let (inv, scale) = (stack.o_inv.layer(l), stack.o_scale.layer(l));
        let (gate_w, up_w);
        if history == 0 {
            let weight = dma::<OWeightDm, _>(device, &stack.o_codes.layer(l));
            let attended;
            (attended, (gate_w, up_w)) =
                attend_streamed::<{ MaxRows::SIZE }, _>(device, chunk, &inv, |device| {
                    (
                        dma::<MlpWeightDm, _>(device, &stack.gate_codes.layer(l)),
                        dma::<MlpWeightDm, _>(device, &stack.up_codes.layer(l)),
                    )
                });
            residual = project_heads(device, &attended, (&weight, &scale), pairs, residual);
        } else {
            let attended = attend_resident::<{ MaxRows::SIZE }>(device, chunk, &inv);
            let weight = dma::<OWeightDm, _>(device, &stack.o_codes.layer(l));
            gate_w = dma::<MlpWeightDm, _>(device, &stack.gate_codes.layer(l));
            up_w = dma::<MlpWeightDm, _>(device, &stack.up_codes.layer(l));
            residual = project_heads(device, &attended, (&weight, &scale), pairs, residual);
        }
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &stack.post_norm.layer(l),
            &stack.mlp_inv.layer(l),
        );

        // Gate and up, and their product as the down projection's activation codes.
        let gate_scale = dma::<MlpScaleDm<Wide>, _>(device, &stack.gate_scale.layer(l));
        let gate_scale = register::<MlpScaleVrf<Wide>, _>(device, &gate_scale);
        let up_scale = dma::<MlpScaleDm<Wide>, _>(device, &stack.up_scale.layer(l));
        let up_scale = register::<MlpScaleVrf<Wide>, _>(device, &up_scale);
        let inv = dma::<MlpScaleDm<Wide>, _>(device, &stack.down_inv.layer(l));
        let inv = register::<MlpScaleVrf<Wide>, _>(device, &inv);
        let project = Contract::<MlpOutDm<Wide>, Direct<Main>>::new();
        let mut products = MlpDownSpillFull::new();
        let first = send_coded(device, &coded, 0);
        let second = send_coded(device, &coded, 1);
        let next: MlpRepDm<Wide> = land_hidden(device, &first);
        let trf = register::<MlpTrf<Wide>, _>(device, &next);
        let down_w = dma::<DownWeightDm, _>(device, &stack.down_codes.layer(l));
        let mut gate = project.forward(device, (&trf, &gate_w, &gate_scale));
        let mut next: MlpRepDm<Wide> = land_hidden(device, &second);
        let mut up = project.forward(device, (&trf, &up_w, &up_scale));
        (next, gate, up, products) = walk(
            device,
            pairs,
            (next, gate, up, products),
            |device,
             _,
             (next, _, _, _): &(
                MlpRepDm<Wide>,
                MlpOutDm<Wide>,
                MlpOutDm<Wide>,
                MlpDownSpillFull,
            )| {
                let trf = register::<MlpTrf<Wide>, _>(device, next);
                let gated = project.forward(device, (&trf, &gate_w, &gate_scale));
                (trf, gated)
            },
            |device, f| send_coded(device, &coded, f),
            |device, f, (mut next, gate, up, mut products), (trf, gated), coming| {
                if let Some(coming) = coming {
                    next = land_hidden(device, coming);
                }
                products = activate::<Wide>(device, plan, products, f - 1, (&gate, &up), &inv);
                let upped = project.forward(device, (&trf, &up_w, &up_scale));
                (next, gated, upped, products)
            },
        );
        products = activate::<Wide>(device, plan, products, last, (&gate, &up), &inv);

        // Down, the exchange of its halves, and the next layer's normalized input.
        let scale = dma::<DownScaleDm<Wide>, _>(device, &stack.down_scale.layer(l));
        let mut next = dma::<DownRepDm<Wide>, _>(device, (&products, 0usize));
        qkv_w = dma(device, &stack.qkv_codes.layer(after));
        let scale = register::<DownScaleVrf<Wide>, _>(device, &scale);
        let project = Contract::<DownOutDm<Wide>, Direct<Main>>::new();
        let mut landed = (
            RowsAllDm::<bf16, Wide>::new(),
            RowsAllDm::<bf16, Wide>::new(),
        );
        let mut sums = Sums {
            own: HbmTensor::new(),
            peer: HbmTensor::new(),
        };
        for p in 0..pairs {
            #[unroll]
            for h in 0..2 {
                let f = 2 * p + h;
                let trf = register::<DownTrf<Wide>, _>(device, &next);
                let y = project.forward(device, (&trf, &down_w, &scale));
                next = dma(device, (&products, (f + 1).min(last)));
                if h == 1 || p > 0 {
                    LandTile.forward(device, (&sums.own, &mut landed.0, 2 * p + h - 1));
                    LandTile.forward(device, (&sums.peer, &mut landed.1, 2 * p + h - 1));
                }
                sums = send_sums(device, &y);
                if p > 0 {
                    AccumulateTile.forward(
                        device,
                        (&mut residual, 2 * p + h - 2, (&landed.0, &landed.1)),
                    );
                }
            }
        }
        LandTile.forward(device, (&sums.own, &mut landed.0, last));
        LandTile.forward(device, (&sums.peer, &mut landed.1, last));
        AccumulateTile.forward(device, (&mut residual, last - 1, (&landed.0, &landed.1)));
        AccumulateTile.forward(device, (&mut residual, last, (&landed.0, &landed.1)));
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &stack.input_norm.layer(after),
            &stack.qkv_inv.layer(after),
        );
    }

    let mut out = HalfRows::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, (&residual, f));
        out = dma(device, (out, f, &x));
    }
    (out, cache)
}

/// Writes a fill of `silu(gate) * up` as the down projection's activation codes.
fn activate<T: TileSpec>(
    device: &mut Device,
    plan: StepPlan,
    products: MlpDownSpillFull,
    fill: usize,
    (gate, up): (&MlpOutDm<T>, &MlpOutDm<T>),
    inv: &MlpScaleVrf<T>,
) -> MlpDownSpillFull {
    let coded = if plan.sub_activation {
        let product =
            Target::<SwiGlu, MlpOutDm<T>, Direct<Sub>>::new(SwiGlu).forward(device, (gate, up));
        Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Sub>>::new().forward(device, (&product, inv))
    } else {
        let product =
            Target::<SwiGlu, MlpOutDm<T>, Direct<Main>>::new(SwiGlu).forward(device, (gate, up));
        Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Main>>::new().forward(device, (&product, inv))
    };
    dma::<MlpDownSpillFull, _>(device, (products, fill, &coded))
}

/// Runs `L` layers over `rows` live rows; `causal_rows > 0` attends one causal prompt chunk.
///
/// The row tile follows the smallest tile whose slices hold the live rows, because a wider tile
/// spreads the same weights over a longer register.
#[allow(clippy::too_many_arguments)]
pub fn run<const L: usize>(
    device: &mut Device,
    plan: StepPlan,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'_>,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let shape = ReadItemsShape.forward(device, items);
    let (out, _) = if rows <= Narrow16::SIZE {
        run_tile::<Narrow16, L>(
            device,
            rows,
            causal_rows,
            stack,
            input,
            rot_low,
            rot_high,
            cache,
            slots,
            items,
            &shape,
            pages,
        )
    } else if rows <= Narrow64::SIZE {
        if rows <= Narrow32::SIZE {
            run_tile::<Narrow32, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Narrow64, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else if rows <= Wide::SIZE {
        if rows <= Narrow128::SIZE {
            run_tile::<Narrow128, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Wide, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else {
        run_prefill::<L>(
            device, plan, rows, stack, input, rot_low, rot_high, cache, slots, pages,
        )
    };
    out
}
