//! FP8 weights of one scale an output channel, over activations that quantize a row at a time, by a
//! launch's rows.
//!
//! - Up to 8, 32 and 64 rows run as one tile of that size, up to 128 as one whole tile, and more in
//!   tiles of 128: a form's register fills and contractions cost what its whole tile does, live or
//!   not.
//! - A tiled stage prepares its first two tiles, loops with the next tile's operand and the one
//!   after it in flight, then drains the last two.
//! - In a full launch the heads and the gated feed-forward take the rows in two waves that stay in
//!   their registers. The output and down projections, whose outputs cross both clusters, take them
//!   tile by tile.
//! - [`narrow`] is how a tile of at most 64 rows lies over the slices, 128 features of a row in
//!   each; [`wide`] a tile of 128, [`pair`] the stages of it whose slices multiply 64 rows, and
//!   [`wave`] half of a full launch, four tiles that stay in their registers.

use crate::Module;
use crate::functional::activation::swiglu::swiglu;
use crate::functional::attention::full::paged;
use crate::functional::elementwise::add::add_tile;
use crate::functional::normalization::{rms_norm, rms_norm_parts};
use crate::functional::quantization::quantize;
use crate::functional::rotary::rotate;
use crate::models::decoder::launch::{
    ClQ, HeadGainDm, HiddenHbm, Launch, Norm, RotHbm, SCALE, normalize,
};
use crate::models::decoder::{
    Capacity, Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryWidth, Reach,
};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::Attention;
use crate::modules::attention::{Cached, Projection};
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::primitives::contract::Operand;
use crate::primitives::contramap::ClusterSwap;
use crate::primitives::order::{Dense, Lanes, Packets, Turned};
use crate::primitives::reduce::{Along, Slices};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Command, Contract, Contramap, Map, Reduce, Transport, ZipWith, contract, contramap, map,
    reduce, zip_with,
};
use crate::tensor::Chip;
use crate::tensor::cache::Layer as Slot;
use crate::tensor::layout::{FetchWidth, Flat, SizeOf, only_axis};
use crate::tensor::memory::{Depth, Dram, Memory};
use crate::tensor::quantization::{Quantization, Scaled, WeightShape};
use crate::tensor::scalar::{F32, Finite};
use crate::tensor::view;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The least scale of a row, so that a row of zeros divides.
const LEAST_SCALE: f32 = 1.0 / (f8e4m3::LARGEST * 512.0);

axes![Rows8 = 8, Rows32 = 32, Rows64 = 64, Rows128 = 128];

type ClO<const C: Config> = m![{ Symbol<Hidden<C>> } / 2048];

type ClInter<const C: Config> = m![{ Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 2)];

type ClDown<const C: Config> = m![{ Symbol<Hidden<C>> } / 2048];

type QS<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128];

type QE<const C: Config> = m![{ Symbol<Groups<C>> } % 2, Head, { Symbol<Hidden<C>> } % 128];

type KvS<const C: Config> = m![KvHeads % 4, { Symbol<Hidden<C>> } / 128];

type OS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 256, { Symbol<QueryWidth<C>> } / 128];

type OE<const C: Config> = m![{ Symbol<Hidden<C>> } % 256, { Symbol<QueryWidth<C>> } % 128];

type MlpS<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16), { Symbol<Hidden<C>> } / 128];

type MlpE<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16), { Symbol<Hidden<C>> } % 128];

type DownS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 512, { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64)];

type DownE<const C: Config> = m![{ Symbol<Hidden<C>> } % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

type QCodes<const C: Config> = m![{ ClQ }, { QS<C> }, { QE<C> }];

type KvCodes<const C: Config> = m![{ ClQ }, { KvS<C> }, Head, { Symbol<Hidden<C>> } % 128];

type OCodes<const C: Config> = m![{ ClO<C> }, { OS<C> }, { OE<C> }];

type MlpCodes<const C: Config> = m![{ ClInter<C> }, { MlpS<C> }, { MlpE<C> }];

type DownCodes<const C: Config> = m![{ ClDown<C> }, { DownS<C> }, { DownE<C> }];

type QWeight<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, QCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, { Symbol<Groups<C>> }, Head]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![KvHeads, { Symbol<Groups<C>> }, Head]>,
>;

type KvWeight<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, KvCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![KvHeads, Head]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![KvHeads, Head]>,
>;

type OWeight<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, OCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<QueryWidth<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;

type MlpWeight<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, MlpCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Intermediate<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Hidden<C>> }], m![{ Symbol<Intermediate<C>> }]>,
>;

type DownWeight<const C: Config, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, DownCodes<C>>,
    <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Hidden<C>> }]>,
    { Quantization::Fp8Channel },
    WeightShape<m![{ Symbol<Intermediate<C>> }], m![{ Symbol<Hidden<C>> }]>,
>;

/// The query, key and value projections of a layer.
pub(in crate::models::decoder) type Projections<const C: Config, X = Dram> =
    Projection<QWeight<C, X>, KvWeight<C, X>, KvWeight<C, X>>;

type Ffn<const C: Config, X = Dram> =
    Glu<MlpWeight<C, X>, Silu, MlpWeight<C, X>, Multiply, DownWeight<C, X>>;

/// A layer whose heads `Qkv` projects, its weights stored as the slices multiply them.
pub(in crate::models::decoder) type Layer<const C: Config, Qkv, const EPSILON: usize, X = Dram> =
    PreNorm<
        Cached<
            Qkv,
            Rotary<Head, Head, bf16>,
            Scatter,
            Gather,
            Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
            OWeight<C, X>,
        >,
        Ffn<C, X>,
        Norm<Hidden<C>, EPSILON, X>,
        Add,
    >;

/// The projections of every layer's heads, and the norms of the heads where the family has them.
pub(in crate::models::decoder) type Heads<
    'a,
    const C: Config,
    const DEPTH: usize,
    const EPSILON: usize,
> = (
    &'a Projections<C, (Depth<DEPTH>, Dram)>,
    Option<[&'a Norm<Head, EPSILON, (Depth<DEPTH>, Dram)>; 2]>,
);

/// Down-projection inputs of the rows a register holds, where a slice's fill whole pairs of flits.
pub(in crate::models::decoder) type Paired<const C: Config> =
    m![Rows128 / 8, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

/// The same where they are an odd count of flits: these pair across two outputs, so eight row
/// groups share each flit.
pub(in crate::models::decoder) type Shared<const C: Config> = m![
    Rows128 / 64,
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
    Rows128 / 8 % 8,
    { Symbol<Intermediate<C>> } % 32
];

type Codes<Dst, Scales> = Scaled<Dst, Scales, { Quantization::Fp8Channel }>;

type PagedAttn<const C: Config> = Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>;

axes![OutGroups = 8];

/// Both clusters hold a copy.
type EachCluster = m![2];

/// A tile's rows, `E` of each in a slice of `S`.
type Rows<D, C, S, R, E> = DmTensor<D, Chip, C, S, m![R % 8, { E }]>;

/// One scale a row.
type RowScales<C, S, R> = DmTensor<f32, Chip, C, S, m![R % 8]>;

/// One scale a row, beside the rows it scales.
type RowFactors<C, S, R> = VrfTensor<f32, Chip, C, S, m![R % 8]>;

/// One scale an output, beside the outputs it scales.
type OutFactors<C, S, E> = VrfTensor<f32, Chip, C, S, E>;

/// Rows' codes as a contraction multiplies them.
type RowCodes<C, S, R, E> = TrfTensor<f8e4m3, Chip, C, S, m![R % 8], E>;

/// A projection's codes and one scale an output.
type Weight<C, S, E, ScaleS, Out> = Scaled<
    DmTensor<f8e4m3, Chip, C, S, E>,
    DmTensor<f32, Chip, C, ScaleS, Out>,
    { Quantization::Fp8Channel },
>;

// # Weights
type KvWeightS<const C: Config> = m![1 # 2, KvHeads % 4, { Symbol<Hidden<C>> } / 128];

type OutScaleS<const C: Config> = m![{ Symbol<Hidden<C>> } % 2048 / 128, 16];

type InterScaleS<const C: Config> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    16
];

type QWeightDm<const C: Config> =
    Weight<ClQ, QS<C>, QE<C>, m![KvHeads % 4, { Symbol<Groups<C>> }, 16], m![Head]>;

type KvWeightDm<const C: Config> = Weight<
    ClQ,
    KvWeightS<C>,
    m![Head, { Symbol<Hidden<C>> } % 128],
    m![1 # 2, KvHeads % 4, 32],
    m![Head],
>;

type OWeightDm<const C: Config> =
    Weight<ClO<C>, OS<C>, OE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

type InterWeightDm<const C: Config> = Weight<
    ClInter<C>,
    MlpS<C>,
    MlpE<C>,
    InterScaleS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

type DownWeightDm<const C: Config> =
    Weight<ClDown<C>, DownS<C>, DownE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

// # Rows between stages
type QRowsHbm<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>;

type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

// # Slices of a projection's output
type QStoreS<const C: Config, R> = m![KvHeads % 4, { Symbol<Groups<C>> }, R / 8 # 16];

type KvStoreS<R> = m![1 # 2, KvHeads % 4, R / 8 # 32];

type OutHiddenS<const C: Config, R> = m![{ Symbol<Hidden<C>> } % 2048 / 128, R / 8 # 16];

type InterOutS<const C: Config, R> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    R / 8 # 16
];

// The same slices, as every cluster's half of the outputs names them.
type QScaleS<const C: Config, R> = m![OutGroups, { Symbol<Groups<C>> } % 2, R / 8 # 16];

type KvScaleS<R> = m![OutGroups, R / 8 # 32];

type InterScalesS<const C: Config, R> = m![
    OutGroups,
    { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
    R / 8 # 16
];

// # Outputs, and the factors that scale them
type QStore<const C: Config, R> = Rows<bf16, ClQ, QStoreS<C, R>, R, m![Head]>;

type KvStore<R> = Rows<bf16, ClQ, KvStoreS<R>, R, m![Head]>;

type OutHidden<const C: Config, R> =
    Rows<bf16, ClO<C>, OutHiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;

type InterOut<const C: Config, R> = Rows<
    bf16,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

type QOutFactors<const C: Config, R> = OutFactors<EachCluster, QScaleS<C, R>, m![Head]>;

type KvOutFactors<R> = OutFactors<EachCluster, KvScaleS<R>, m![Head]>;

type OOutFactors<const C: Config, R> =
    OutFactors<ClO<C>, OutHiddenS<C, R>, m![{ Symbol<Hidden<C>> } % 128]>;

type InterOutFactors<const C: Config, R> = OutFactors<
    EachCluster,
    InterScalesS<C, R>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

// # The gated product's codes
/// Each row's largest magnitude of a slice's share, then of a cluster's.
type SliceMax<const C: Config, R> = RowScales<ClInter<C>, InterOutS<C, R>, R>;

type TileMax<const C: Config, R> = RowScales<
    ClInter<C>,
    m![
        R / 8 # 16,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 32)
    ],
    R,
>;

type ClusterMax<const C: Config, R> = RowScales<ClInter<C>, m![R / 8 # 16, 16], R>;

type TileScales<R> = RowScales<EachCluster, m![R / 8 # 16, 16], R>;

type SliceScales<R> = RowScales<EachCluster, m![16, R / 8 # 16], R>;

type InterCodes<const C: Config, R> = Rows<
    f8e4m3,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)],
>;

mod narrow {
    use super::*;

    pub(super) type NormGain<const C: Config, R> = DmTensor<
        bf16,
        Chip,
        EachCluster,
        m![R / 8 # 8, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type QNorm<const C: Config, R> = Option<HeadGainDm<QStoreS<C, R>>>;

    pub(super) type KNorm<const C: Config, R> = Option<HeadGainDm<KvStoreS<R>>>;

    // # Rows a projection multiplies
    type HiddenS<const C: Config, R> = m![R / 8 # 8, { Symbol<Hidden<C>> } / 128];

    type AttendedS<const C: Config, R> = m![R / 8 # 8, { Symbol<QueryWidth<C>> } / 128];

    pub(super) type HiddenRows<const C: Config, R> =
        Rows<bf16, EachCluster, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type HiddenCodes<const C: Config, R> = Codes<
        Rows<f8e4m3, EachCluster, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>,
        RowScales<EachCluster, m![R / 8 # 8, 32], R>,
    >;

    pub(super) type AttendedRows<const C: Config, R> =
        Rows<bf16, ClO<C>, AttendedS<C, R>, R, m![{ Symbol<QueryWidth<C>> } % 128]>;

    pub(super) type AttendedCodes<const C: Config, R> = Codes<
        Rows<f8e4m3, ClO<C>, AttendedS<C, R>, R, m![{ Symbol<QueryWidth<C>> } % 128]>,
        RowScales<ClO<C>, m![R / 8 # 8, 32], R>,
    >;

    /// A tile's scales in every slice of a cluster.
    pub(super) type Everywhere<C, R> = RowScales<C, m![32, R / 8 # 8], R>;

    // # Their registers
    type HiddenGroups<const C: Config> = m![OutGroups, { Symbol<Hidden<C>> } / 128];

    pub(super) type HiddenRoute<const C: Config, R> = Rows<
        f8e4m3,
        EachCluster,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type HiddenTrf<const C: Config, R> = RowCodes<
        EachCluster,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedTrf<const C: Config, R> = RowCodes<
        ClO<C>,
        OS<C>,
        R,
        m![{ Symbol<QueryWidth<C>> } % 128 / 32, R / 8, { Symbol<QueryWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by input
    type DownInS<const C: Config> = m![
        { Symbol<Hidden<C>> } / 512,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 64)
    ];

    pub(super) type DownOutS<const C: Config, R> = m![{ Symbol<Hidden<C>> } / 256, R / 8 # 16];

    pub(super) type DownWeightIn<const C: Config> = Weight<
        ClInter<C>,
        DownInS<C>,
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
        m![{ Symbol<Hidden<C>> } / 256, 16],
        m![{ Symbol<Hidden<C>> } % 256],
    >;

    pub(super) type DownOutFactors<const C: Config, R> =
        OutFactors<ClInter<C>, DownOutS<C, R>, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type InterRoute<const C: Config, R> = Rows<
        f8e4m3,
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;

    pub(super) type InterParts<const C: Config, R> = Rows<
        f8e4m3,
        ClInter<C>,
        m![
            R / 8 # 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 64)
        ],
        R,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
    >;

    pub(super) type InterTrf<const C: Config, R> = RowCodes<
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;

    pub(super) type DownPart<const C: Config, R> =
        Rows<bf16, ClInter<C>, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type DownFull<const C: Config, R> =
        Rows<bf16, EachCluster, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;
}

/// What a tile of 128 rows needs, a slice holding 256 features of a row.
mod wide {
    pub(super) use super::Rows128 as R;
    use super::*;

    axes![Tiles = 8];

    /// A row's factor beside every cluster's outputs, or beside the cluster's own.
    pub(super) type ByHead<S> = RowFactors<EachCluster, S, R>;

    pub(super) type ByOut<const C: Config, S> = RowFactors<ClO<C>, S, R>;

    pub(super) type NormGain<const C: Config> = DmTensor<
        bf16,
        Chip,
        EachCluster,
        m![R / 8, { Symbol<Hidden<C>> } / 256],
        m![{ Symbol<Hidden<C>> } % 256],
    >;

    pub(super) type QNorm<const C: Config> = Option<HeadGainDm<QStoreS<C, R>>>;

    pub(super) type KNorm<const C: Config> = Option<HeadGainDm<KvStoreS<R>>>;

    // # Rows a projection multiplies
    type HiddenS<const C: Config> = m![R / 8, { Symbol<Hidden<C>> } / 256];

    type AttendedS<const C: Config> = m![R / 8, { Symbol<QueryWidth<C>> } / 256];

    pub(super) type HiddenRows<const C: Config> =
        Rows<bf16, EachCluster, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>;

    pub(super) type HiddenCodes<const C: Config> = Codes<
        Rows<f8e4m3, EachCluster, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>,
        RowScales<EachCluster, m![R / 8, 16], R>,
    >;

    pub(super) type AttendedRows<const C: Config> =
        Rows<bf16, EachCluster, AttendedS<C>, R, m![{ Symbol<QueryWidth<C>> } % 256]>;

    pub(super) type AttendedCodes<const C: Config> = Codes<
        Rows<f8e4m3, EachCluster, AttendedS<C>, R, m![{ Symbol<QueryWidth<C>> } % 256]>,
        RowScales<EachCluster, m![R / 8, 16], R>,
    >;

    /// A tile's scales in every slice.
    pub(super) type Everywhere = RowScales<EachCluster, m![16, R / 8], R>;

    // # Their registers
    pub(super) type HiddenRoute<const C: Config> = Rows<
        f8e4m3,
        EachCluster,
        m![R / 8 % 8, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type HiddenTrf<const C: Config> = RowCodes<
        EachCluster,
        m![OutGroups, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128 / 32, R / 8 % 8, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedRoute<const C: Config> = Rows<
        f8e4m3,
        ClO<C>,
        m![R / 8 % 8, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R / 64, { Symbol<QueryWidth<C>> } % 128],
    >;

    pub(super) type AttendedTrf<const C: Config> = RowCodes<
        ClO<C>,
        OS<C>,
        R,
        m![R / 64, { Symbol<QueryWidth<C>> } % 128 / 32, R / 8 % 8, { Symbol<QueryWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by output, so its codes cross through HBM
    pub(super) type InterCodesHbm<const C: Config> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 32),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)
        ],
    >;

    pub(super) type RowScalesHbm = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, 1]>;

    pub(super) type StoredScales = RowScales<EachCluster, m![R / 8, 1 # 16], R>;

    pub(super) type DownRows<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClDown<C>,
        m![4, { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64)],
        m![R / 8, R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)],
    >;

    pub(super) type DownScales<const C: Config> = RowScales<ClDown<C>, m![16, R / 8], R>;

    pub(super) type DownTrf<const C: Config, Down> = RowCodes<ClDown<C>, DownS<C>, R, Down>;
}

/// The attention stage of such a tile: a slice multiplies 64 rows, for all of a head's groups.
mod pair {
    use super::wide::{R, Tiles};
    use super::*;

    axes![OutPairs = 4];

    /// A tile's half, over half the slices.
    type Half = m![R / 64];

    type Groups8 = m![R % 64 / 8];

    // # Weights, a copy for each half
    pub(super) type QWeightDm<const C: Config> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Groups<C>> }, Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, { Symbol<Groups<C>> }, 8],
        m![Head],
    >;

    pub(super) type KvWeightDm<const C: Config> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, 32],
        m![Head],
    >;

    pub(super) type OWeightDm<const C: Config> = Weight<
        ClO<C>,
        m![2, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QueryWidth<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<QueryWidth<C>> } % 128],
        m![2, { Symbol<Hidden<C>> } % 2048 / 128, 8],
        m![{ Symbol<Hidden<C>> } % 128],
    >;

    // # Slices of a projection's output
    pub(super) type QStoreS<const C: Config> =
        m![{ Half }, KvHeads % 4, { Symbol<Groups<C>> }, { Groups8 }];

    pub(super) type KvStoreS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];

    pub(super) type OutHiddenS<const C: Config> =
        m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 128, { Groups8 }];

    pub(super) type QScaleS<const C: Config> =
        m![{ Half }, OutPairs, { Symbol<Groups<C>> }, { Groups8 }];

    pub(super) type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

    // # Outputs, and the factors that scale them
    pub(super) type QStore<const C: Config> = Rows<bf16, ClQ, QStoreS<C>, R, m![Head]>;

    pub(super) type KvStore = Rows<bf16, ClQ, KvStoreS, R, m![Head]>;

    pub(super) type OutHidden<const C: Config> =
        Rows<bf16, ClO<C>, OutHiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type QOutFactors<const C: Config> = OutFactors<EachCluster, QScaleS<C>, m![Head]>;

    pub(super) type KvOutFactors = OutFactors<EachCluster, KvScaleS, m![Head]>;

    pub(super) type OOutFactors<const C: Config> =
        OutFactors<ClO<C>, OutHiddenS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

    pub(super) type QNorm<const C: Config> = Option<HeadGainDm<QStoreS<C>>>;

    pub(super) type KNorm<const C: Config> = Option<HeadGainDm<KvStoreS>>;

    pub(super) type Turn = Rows<bf16, EachCluster, m![{ Half }, 16, { Groups8 }], R, m![Head]>;

    /// A tile's scales in every slice.
    pub(super) type Everywhere = RowScales<EachCluster, m![{ Half }, 16, { Groups8 }], R>;

    // # The registers of the rows a projection multiplies
    pub(super) type HiddenRoute<const C: Config> = Rows<
        f8e4m3,
        EachCluster,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type HiddenTrf<const C: Config> = RowCodes<
        EachCluster,
        m![{ Half }, OutPairs, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<Hidden<C>> } % 32],
    >;

    pub(super) type AttendedRoute<const C: Config> = Rows<
        f8e4m3,
        ClO<C>,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QueryWidth<C>> } % 128],
    >;

    pub(super) type AttendedTrf<const C: Config> = RowCodes<
        ClO<C>,
        m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QueryWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QueryWidth<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<QueryWidth<C>> } % 32],
    >;

    /// The residual stream between attention and the feed-forward.
    pub(super) type MiddleHbm<const C: Config> = HbmTensor<
        bf16,
        Chip,
        m![Tiles, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128],
    >;
}

/// Half of a full launch: a slice keeps 16 of its rows with all their features.
mod wave {
    use super::wide::{R, Tiles};
    use super::*;

    axes![Wave = 2, Quarter = 4];

    // # A wave of the rows between stages, to read and to write
    pub(super) type WaveRows<const C: Config> = m![Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type OneWave<const C: Config> =
        m![Wave = 1 # Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type OneWaveMut<const C: Config> =
        m![Wave = 1 #{!} Wave, Quarter, R, { Symbol<Hidden<C>> }];

    pub(super) type WaveScales = m![Wave, Quarter, R, 1];

    pub(super) type OneWaveScales = m![Wave = 1 # Wave, Quarter, R, 1];

    pub(super) type OneWaveScalesMut = m![Wave = 1 #{!} Wave, Quarter, R, 1];

    /// The same of the residual stream between attention and the feed-forward.
    pub(super) type MiddleWaves<const C: Config> =
        m![Wave, Quarter, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128];

    pub(super) type MiddleWave<const C: Config> = m![
        Wave = 1 # Wave,
        Quarter,
        { Symbol<Hidden<C>> } / 128,
        R / 8,
        R % 8,
        { Symbol<Hidden<C>> } % 128
    ];

    /// And of a rotation.
    pub(super) type TurnWaves = m![Wave, Quarter, R, Head];

    pub(super) type TurnWave = m![Wave = 1 # Wave, Quarter, R, Head];

    // # A wave's rows as their norm takes them
    type Own = m![Quarter, R % 8];

    type NormS<const C: Config> = m![R / 8, { Symbol<Hidden<C>> } / 256];

    type NormOf<const C: Config, D> =
        DmTensor<D, Chip, EachCluster, NormS<C>, m![{ Own }, { Symbol<Hidden<C>> } % 256]>;

    pub(super) type NormRows<const C: Config> = NormOf<C, bf16>;

    pub(super) type NormCodes<const C: Config> = Scaled<
        NormOf<C, f8e4m3>,
        DmTensor<f32, Chip, EachCluster, m![R / 8, 16], Own>,
        { Quantization::Fp8Channel },
    >;

    /// One scale a row, as HBM stores a wave's.
    pub(super) type StoredScale = DmTensor<f32, Chip, EachCluster, m![R / 8, 1 # 16], Own>;

    // # And as its contraction does, 16 in each slice of every group
    pub(super) type Row16 = m![R % 16];

    pub(super) type RowSlices = m![Quarter, R / 16];

    pub(super) type RowS = m![8, { RowSlices }];

    pub(super) type RowsDm<const C: Config> =
        DmTensor<f8e4m3, Chip, EachCluster, RowS, m![{ Row16 }, { Symbol<Hidden<C>> }]>;

    pub(super) type ScalesDm = DmTensor<f32, Chip, EachCluster, RowS, Row16>;

    pub(super) type RowsTrf<const C: Config> = TrfTensor<
        f8e4m3,
        Chip,
        EachCluster,
        RowS,
        m![R % 8],
        m![
            R % 16 / 8,
            { Symbol<Hidden<C>> } % 128 / 32,
            { Symbol<Hidden<C>> } / 128,
            { Symbol<Hidden<C>> } % 128 % 32
        ],
    >;

    pub(super) type ByRow = VrfTensor<f32, Chip, EachCluster, RowS, Row16>;

    /// Both waves' codes and scales in HBM.
    pub(super) struct WaveCodes<const C: Config> {
        pub(crate) codes: HbmTensor<f8e4m3, Chip, WaveRows<C>>,
        pub(crate) scales: HbmTensor<f32, Chip, WaveScales>,
    }

    impl<const C: Config> WaveCodes<C> {
        #[inline]
        pub(super) fn new() -> Self {
            Self {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            }
        }
    }

    /// A wave's rows and their scales where the register's slices read them.
    pub(super) struct Staged<const C: Config> {
        pub(crate) rows: RowsDm<C>,
        pub(crate) scales: ScalesDm,
    }

    impl<const C: Config> Staged<C> {
        pub(super) fn unwritten() -> Self {
            Self {
                rows: RowsDm::<C>::new(),
                scales: ScalesDm::new(),
            }
        }
    }

    axes![Pick = 2];

    // # Weights: half a query head group's, or halves of key or value heads
    pub(super) type QGroup<const C: Config> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2];

    pub(super) type KvGroup = m![KvHeads % 4, Head / 64];

    pub(super) type QWeightHalf<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ QGroup<C> }, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type KvWeightHalves<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ KvGroup }, { Symbol<Hidden<C>> } / 128],
        m![Head % 64, { Symbol<Hidden<C>> } % 128],
    >;

    /// One scale an output in every slice of its group.
    pub(super) type QScales<const C: Config> =
        DmTensor<f32, Chip, ClQ, m![{ QGroup<C> }, 32], m![{ Symbol<Groups<C>> } % 2, Head]>;

    pub(super) type KvScales = DmTensor<f32, Chip, ClQ, m![{ KvGroup }, 32], m![Head % 64]>;

    // # A wave's heads: as their contraction leaves them, and as a norm takes keys
    pub(super) type QSlices<const C: Config> = m![{ QGroup<C> }, { RowSlices }];

    pub(super) type KvSlices = m![{ KvGroup }, { RowSlices }];

    pub(super) type Whole = m![KvHeads % 4, R % 16 / 8, { RowSlices }];

    pub(super) type SumsOf<S, Out> = DmTensor<f32, Chip, ClQ, S, m![{ Out }, R % 16 / 8, R % 8]>;

    pub(super) type QSums<const C: Config> = SumsOf<QSlices<C>, m![Head]>;

    pub(super) type KvSums = SumsOf<KvSlices, m![Head % 64]>;

    pub(super) type QHalf<const C: Config> =
        DmTensor<bf16, Chip, ClQ, QSlices<C>, m![{ Row16 }, Head]>;

    pub(super) type KvHalves = DmTensor<bf16, Chip, ClQ, KvSlices, m![{ Row16 }, Head % 64]>;

    pub(super) type KvWhole = DmTensor<bf16, Chip, ClQ, Whole, m![R % 8, Head]>;

    pub(super) type Turn<S, L> = DmTensor<bf16, Chip, EachCluster, S, m![{ L }, Head]>;

    pub(super) type QTurn = Turn<RowS, Row16>;

    pub(super) type KTurn = Turn<m![4, R % 16 / 8, { RowSlices }], m![R % 8]>;

    /// One scale an output beside a slice's sums.
    pub(super) type KvByOut = VrfTensor<f32, Chip, EachCluster, RowS, m![Head % 64]>;

    /// A pair of query groups' weights, its first one in front.
    pub(super) type QWeightPairs<const C: Config> = m![
        { ClQ },
        KvHeads % 4,
        { Symbol<Groups<C>> } / 2,
        { Symbol<Hidden<C>> } / 128,
        Pick,
        Head,
        { Symbol<Hidden<C>> } % 128
    ];

    pub(super) type QWeightPick<const C: Config> = m![{ ClQ }, KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128, Pick = 1 # Pick, Head, { Symbol<Hidden<C>> } % 128];

    /// Where a wave's heads lie in HBM.
    pub(super) type QHalfRows<const C: Config> =
        m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, { Symbol<Groups<C>> } / 2, Pick, Head];

    pub(super) type QWaveMut<const C: Config> =
        m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head];

    pub(super) type KvWaveMut = m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, Head];

    pub(super) type KvWaveRows = m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, Head];

    pub(super) type QHalfRow<const C: Config> = m![
        Quarter #{!} ({ Symbol<Reach> } / R),
        R,
        KvHeads,
        { Symbol<Groups<C>> } / 2,
        Pick = 1 #{!} Pick,
        Head
    ];

    // # A half of a weight, and one scale an output in every slice of its group
    pub(super) type HalfWeight<const C: Config> = DmTensor<
        f8e4m3,
        Chip,
        ClInter<C>,
        MlpS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32), { Symbol<Hidden<C>> } % 128],
    >;

    pub(super) type OutScales<const C: Config> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
            32
        ],
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32)
        ],
    >;

    // # Outputs
    pub(super) type OutS<const C: Config> = m![
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16),
        { RowSlices }
    ];

    pub(super) type InterSums<const C: Config> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        OutS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32), R % 16 / 8, R % 8],
    >;

    /// A slice's outputs of 16 rows, in the parts the down projection's slices take.
    pub(super) type OutRows<const C: Config, D, E> = DmTensor<D, Chip, ClInter<C>, OutS<C>, E>;

    pub(super) type PartRows<const C: Config> =
        m![{ Row16 }, { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

    pub(super) type InterValues<const C: Config> = OutRows<
        C,
        bf16,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32),
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32) / ({ Symbol<Intermediate<C>> } / 64),
            { PartRows<C> }
        ],
    >;

    pub(super) type InParts<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 64)];

    /// The outputs of a part.
    pub(super) type InPart<const C: Config> =
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)];

    pub(super) type InPartRows<const C: Config, D> = OutRows<
        C,
        D,
        m![
            { InParts<C> },
            { PartRows<C> }
        ],
    >;

    /// Each row's largest magnitude: of a slice's outputs, of a cluster's, of both clusters'.
    pub(super) type OutMax<const C: Config> = OutRows<C, f32, Row16>;

    pub(super) type RowMax<C, S> = DmTensor<f32, Chip, C, m![{ RowSlices }, { S }], Row16>;

    pub(super) type GroupS<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 2) / ({ Symbol<Intermediate<C>> } / 16)];

    /// The gated product's codes, by the parts the down projection's slices take.
    pub(super) type PartsHbm<const C: Config> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
        ],
    >;

    /// The largest magnitudes on their way to every slice: by group, cluster and wave; as stored.
    pub(super) type GroupMax<const C: Config> = RowMax<ClInter<C>, GroupS<C>>;

    pub(super) type InterMax<const C: Config> = RowMax<ClInter<C>, m![8]>;

    pub(super) type WaveMax = RowMax<EachCluster, m![8]>;

    pub(super) type StoredMax = RowMax<EachCluster, m![1 # 8]>;

    pub(super) type InterFactors<const C: Config> =
        VrfTensor<f32, Chip, ClInter<C>, OutS<C>, Row16>;

    /// The halves of a weight, one to load.
    pub(super) type HalfOf<const C: Config> = m![{ Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 16) / ({ Symbol<Intermediate<C>> } / 32)];

    pub(super) type WeightHalves<const C: Config> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> },
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32),
        { Symbol<Hidden<C>> } % 128
    ];

    pub(super) type WeightHalf<const C: Config> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> } = 1 # ({ HalfOf<C> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 32),
        { Symbol<Hidden<C>> } % 128
    ];

    /// A wave's codes in HBM, to write.
    pub(super) type PartWaves<const C: Config> = m![
        Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
    ];

    pub(super) type PartWaveMut<const C: Config> = m![
        Wave = 1 #{!} Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Intermediate<C>> } / 64),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Intermediate<C>> } / 64)
    ];
}

/// A slice's sums, of `Lane` rows in each of `RowGroups`.
type Sums<X, C, S, Out, RowGroups, Lane> = DmTensor<f32, X, C, S, Pair<Out, Pair<RowGroups, Lane>>>;

/// The output projection's weights, which a layer's attention loads once its last history read is
/// in flight: the scores that follow need no transfer.
#[inline]
fn land_output<const C: Config, const DEPTH: usize>(
    device: &mut Device,
    weight: &OWeight<C, (Depth<DEPTH>, Dram)>,
    layer: usize,
    place: &mut OWeightDm<C>,
) {
    let codes = Depth::layer(&weight.codes, layer);
    contramap::<_, { Transport::Tdma }, (), _>(device, (codes.view(), place.codes.view_mut()));
    let scales = Depth::layer(&weight.scales, layer);
    contramap::<_, { Transport::Tdma }, (), _>(device, (scales.view(), place.scales.view_mut()));
}

/// What a tile of a slice's 128 features needs.
/// Every layer over a launch's live rows: the last layer's rows. `Down` is how a register of 128
/// rows holds the inputs of the down projection, [`Paired`] or [`Shared`].
#[inline]
pub(in crate::models::decoder) fn forward<
    const C: Config,
    Down: Operand,
    Qkv,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    stack: &Layer<C, Qkv, EPSILON, (Depth<DEPTH>, Dram)>,
    (weights, norms): Heads<'_, C, DEPTH, EPSILON>,
    mut x_hbm: HiddenHbm<C>,
    launch: Launch<'_, C>,
) -> HiddenHbm<C> {
    let Launch {
        rows,
        rotation: (low, high),
        mut cache,
        work,
        ..
    } = launch;
    if rows <= Rows8::SIZE {
        // # One tile of 8 rows: every operand of the tile stays in DM from its producer to its
        // reader
        type R = Rows8;
        use narrow::*;
        let t = 0;
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = head_gains(device, norms, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.k_proj, l),
            );
            let w_v = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.v_proj, l),
            );

            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // One row group spreads quicker by DMA, which moves a flit of it at a time.
            let codes =
                contramap::<HiddenRoute<C, R>, { Transport::Tdma }, (), _>(device, &x.codes);
            let rows =
                contramap::<HiddenTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &x.scales,
                );
            let by_q = contramap::<
                RowFactors<EachCluster, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<EachCluster, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    &mut |device: &mut Device| {
                        land_output(device, &stack.self_attn.o_proj, l, &mut w_o)
                    },
                    &mut attended,
                ),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual =
                add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &m, &mlp_gain,
            );
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &m.scales,
                );
            let by = contramap::<
                RowFactors<EachCluster, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> = largest::<Intermediate<C>, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterRoute<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.q_proj, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add_tile::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows32::SIZE {
        // # One tile of 32 rows
        type R = Rows32;
        use narrow::*;
        let t = 0;
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = head_gains(device, norms, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.k_proj, l),
            );
            let w_v = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.v_proj, l),
            );

            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // More row groups than one spread quicker around the switch than by DMA.
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.codes,
            );
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &x.scales,
                );
            let by_q = contramap::<
                RowFactors<EachCluster, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<EachCluster, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    &mut |device: &mut Device| {
                        land_output(device, &stack.self_attn.o_proj, l, &mut w_o)
                    },
                    &mut attended,
                ),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual =
                add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &m, &mlp_gain,
            );
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &m.scales,
                );
            let by = contramap::<
                RowFactors<EachCluster, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> = largest::<Intermediate<C>, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterParts<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.q_proj, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add_tile::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows64::SIZE {
        // # One tile of 64 rows
        type R = Rows64;
        use narrow::*;
        let t = 0;
        let mut ahead =
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, 0));
        for l in 0..DEPTH {
            let w_q = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C, R>, KNorm<C, R>) = head_gains(device, norms, l);
            let mlp_gain = contramap::<NormGain<C, R>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            // Not with the query's, behind the last layer's down projection: its rows would
            // wait for them.
            let w_k = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.k_proj, l),
            );
            let w_v = contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.v_proj, l),
            );

            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            // More row groups than one spread quicker around the switch than by DMA.
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &x.codes,
            );
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &x.scales,
                );
            let by_q = contramap::<
                RowFactors<EachCluster, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<EachCluster, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let history = paged::Retained {
                pool: Slot {
                    blocks: &*cache.blocks,
                    entry: l * cache.stride,
                },
                key: &k_hbm,
                value: &v_hbm,
            };
            let mut w_o = OWeightDm::<C>::unwritten();
            let mut attended = QRowsHbm::<C>::new();
            PagedAttn::<C>::default().forward(
                device,
                (
                    &q_hbm,
                    &history,
                    work,
                    &mut |device: &mut Device| {
                        land_output(device, &stack.self_attn.o_proj, l, &mut w_o)
                    },
                    &mut attended,
                ),
            );

            // # Output projection
            let a =
                contramap::<AttendedRows<C, R>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let a: AttendedCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let rows = contramap::<AttendedTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.codes,
            );
            let scales = contramap::<Everywhere<ClO<C>, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &a.scales,
            );
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual =
                add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C, R>, { Transport::Tdma }, (), _>(device, &residual);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightIn<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                device, &m, &mlp_gain,
            );
            let m: HiddenCodes<C, R> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let rows = contramap::<HiddenTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &m.codes,
            );
            let scales =
                contramap::<Everywhere<EachCluster, R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &m.scales,
                );
            let by = contramap::<
                RowFactors<EachCluster, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> = largest::<Intermediate<C>, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
                (codes, everywhere)
            };

            // # Down projection
            let codes = contramap::<InterParts<C, R>, { Transport::Tdma }, (), _>(device, &codes);
            let rows =
                contramap::<InterTrf<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            ahead = if l + 1 < DEPTH {
                contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&weights.q_proj, l + 1),
                )
            } else {
                QWeightDm::<C>::unwritten()
            };
            let by = contramap::<
                RowFactors<ClInter<C>, DownOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<DownOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let part = contract(
                device,
                Contract::<DownPart<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let peer =
                contramap::<DownPart<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &part);
            let down = add_tile::<{ Tu::Main }, _, _, _, _, _>(device, part.view(), peer.view());
            let down: DownFull<C, R> = joined::<Intermediate<C>, _, _, _, _, _>(down);
            let down = contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, &down);
            let x = add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= Rows128::SIZE {
        // # One whole tile
        use wide::*;

        let t = 0;
        let mut ahead = (
            contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.q_proj, 0)),
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.k_proj, 0)),
            contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(device, (&weights.v_proj, 0)),
        );
        for l in 0..DEPTH {
            let (w_q, w_k, w_v) = ahead;

            // # Query, key and value heads
            let q_hbm = QRowsHbm::<C>::new();
            let k_hbm = KvRowsHbm::new();
            let v_hbm = KvRowsHbm::new();

            let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let residual =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (QNorm<C>, KNorm<C>) = head_gains(device, norms, l);

            let x =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
            let w_o = contramap::<OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.o_proj, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            let by_q = contramap::<
                RowFactors<EachCluster, QScaleS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_q =
                contramap::<QOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_q);
            let by_kv = contramap::<
                RowFactors<EachCluster, KvScaleS<R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out_k =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_k);
            let out_v =
                contramap::<KvOutFactors<R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_v);
            let q = contract(
                device,
                Contract::<QStore<C, R>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<KvStore<R>>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = Rotary::<Head, Head>::new().forward(device, (&q, low, high, t));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = Rotary::<Head, Head>::new().forward(device, (&k, low, high, t));
            let k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
            let v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let a =
                contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(device, (&attended, t));
            let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
            let codes = contramap::<AttendedRoute<C>, { Transport::Tdma }, (), _>(device, &a.codes);
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows =
                contramap::<AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &a.scales);
            let by = contramap::<
                RowFactors<ClO<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out =
                contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(device, &w_o);
            let o = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let residual =
                add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), o.view());

            // # Gated feed-forward
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, &residual);
            let m =
                rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
            let codes = contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let rows =
                contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(device, &codes);
            let scales =
                contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(device, &m.scales);
            let by = contramap::<
                RowFactors<EachCluster, InterScalesS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );

            // The gated product of a tile, its rows scaled across both clusters.
            let (codes, scales) = {
                let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, &gate, &up);
                let max: SliceMax<C, R> = largest::<Intermediate<C>, _, _, _, _>(device, &product);
                let max =
                    contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
                let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
                let peer = contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(
                    device, &max,
                );
                let max: TileScales<R> =
                    max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
                let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
                let everywhere = contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &scales,
                );
                let factors = contramap::<
                    RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &everywhere);
                let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
                (codes, scales)
            };

            // # Down projection
            let scales =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (InterCodesHbm::<C>::new(), t, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (RowScalesHbm::new(), t, &scales),
            );
            let codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, t));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, t));
            ahead = if l + 1 < DEPTH {
                (
                    contramap::<QWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.q_proj, l + 1),
                    ),
                    contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.k_proj, l + 1),
                    ),
                    contramap::<KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.v_proj, l + 1),
                    ),
                )
            } else {
                (
                    QWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                    KvWeightDm::<C>::unwritten(),
                )
            };
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let by = contramap::<
                RowFactors<ClDown<C>, OutHiddenS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &scales);
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let x = add_tile::<{ Tu::Sub }, _, _, _, _, _>(device, residual.view(), down.view());
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &x));
        }
        x_hbm
    } else if rows <= <Capacity>::SIZE - Rows128::SIZE {
        // # Tiles of 128 rows
        use wide::*;
        // The gated product of a tile, its rows scaled across both clusters.
        let gated = |device: &mut Device,
                     gate: &InterOut<C, R>,
                     up: &InterOut<C, R>|
         -> (InterCodes<C, R>, TileScales<R>) {
            let product = swiglu::<{ Tu::Main }, _, _, _, _, _>(device, gate, up);
            let max: SliceMax<C, R> = largest::<Intermediate<C>, _, _, _, _>(device, &product);
            let max =
                contramap::<TileMax<C, R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &max);
            let max = max_slices::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max);
            let peer =
                contramap::<ClusterMax<C, R>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
            let max: TileScales<R> =
                max_clusters::<{ Tu::Main }, Intermediate<C>, _, _, _, _>(device, &max, &peer);
            let scales = scale::<{ Tu::Main }, _, _, _>(device, &max);
            let everywhere =
                contramap::<SliceScales<R>, { Transport::Switch(Tu::Sub) }, (), _>(device, &scales);
            let factors = contramap::<
                RowFactors<ClInter<C>, InterOutS<C, R>, R>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, &everywhere);
            let codes = encode::<{ Tu::Main }, _, _, _, _, _>(device, &product, &factors);
            (codes, scales)
        };

        let last = rows.div_ceil(R::SIZE) - 1;
        let before = last - 1;
        let mut ahead = (
            contramap::<pair::QWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.q_proj, 0),
            ),
            contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.k_proj, 0),
            ),
            contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&weights.v_proj, 0),
            ),
        );
        for l in 0..DEPTH {
            // # Query, key and value heads
            let (w_q, w_k, w_v) = ahead;
            let mut q_hbm = QRowsHbm::<C>::new();
            let mut k_hbm = KvRowsHbm::new();
            let mut v_hbm = KvRowsHbm::new();
            let mut middle = pair::MiddleHbm::<C>::new();
            let mut codes_hbm = InterCodesHbm::<C>::new();
            let mut scales_hbm = RowScalesHbm::new();

            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, l),
            );
            let (q_gain, k_gain): (pair::QNorm<C>, pair::KNorm<C>) = head_gains(device, norms, l);
            let prepare = |device: &mut Device, t: usize| {
                let x = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t));
                let x = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &x, &gain,
                );
                let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
                let codes =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                (codes, x.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );

            for t in 0..before {
                let by_q =
                    contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_q,
                );
                let by_kv =
                    contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_k,
                );
                let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_v,
                );
                let x =
                    contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, t + 2));
                let low = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, t));
                let high = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, t));
                let q = contract(
                    device,
                    Contract::<pair::QStore<C>>::new(),
                    (&rows, &by_q, &w_q, &out_q),
                );
                let rows_next =
                    contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let k = contract(
                    device,
                    Contract::<pair::KvStore>::new(),
                    (&rows, &by_kv, &w_k, &out_k),
                );
                let v = contract(
                    device,
                    Contract::<pair::KvStore>::new(),
                    (&rows, &by_kv, &w_v, &out_v),
                );
                v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, t, &v));
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let x = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &x, &gain,
                );
                let x: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &x);
                codes_next =
                    contramap::<pair::HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &x.codes);
                let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
                let q = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low, &high);
                q_hbm =
                    contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, t, &q));
                let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low, &high);
                k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, t, &k));
                (rows, scales_next) = (rows_next, x.scales);
            }
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_q = contramap::<pair::QOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_q,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out_k = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_k,
            );
            let out_v = contramap::<pair::KvOutFactors, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_v,
            );
            let low_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, before));
            let high_before =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, before));
            let q = contract(
                device,
                Contract::<pair::QStore<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let rows_last = contramap::<pair::HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let k = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            v_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, before, &v));
            let low_last = contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (low, last));
            let high_last =
                contramap::<pair::Turn, { Transport::Tdma }, (), _>(device, (high, last));
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q =
                rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low_before, &high_before);
            q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, before, &q));
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k =
                rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low_before, &high_before);
            k_hbm = contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, before, &k));

            let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.self_attn.o_proj, l),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );
            let by_q = contramap::<ByHead<pair::QScaleS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let by_kv = contramap::<ByHead<pair::KvScaleS>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let rows = rows_last;
            let q = contract(
                device,
                Contract::<pair::QStore<C>>::new(),
                (&rows, &by_q, &w_q, &out_q),
            );
            let k = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_k, &out_k),
            );
            let v = contract(
                device,
                Contract::<pair::KvStore>::new(),
                (&rows, &by_kv, &w_v, &out_v),
            );
            let q = normalize::<_, _, EPSILON>(device, q, &q_gain);
            let q = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &q, &low_last, &high_last);
            let k = normalize::<_, _, EPSILON>(device, k, &k_gain);
            let k = rotate::<{ Tu::Main }, _, _, _, _, _, _, _>(device, &k, &low_last, &high_last);
            let v_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (v_hbm, last, &v));
            let q_hbm =
                contramap::<QRowsHbm<C>, { Transport::Tdma }, (), _>(device, (q_hbm, last, &q));
            let k_hbm =
                contramap::<KvRowsHbm, { Transport::Tdma }, (), _>(device, (k_hbm, last, &k));

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let prepare = |device: &mut Device, t: usize| {
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t),
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                (codes, a.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );

            for t in 0..before {
                let by = contramap::<
                    ByOut<C, pair::OutHiddenS<C>>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &scales);
                let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_o,
                );
                let residual = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 2),
                );
                let rows_next =
                    contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let o = contract(
                    device,
                    Contract::<pair::OutHidden<C>>::new(),
                    (&rows, &by, &w_o, &out),
                );
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                codes_next = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                let sum =
                    add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), o.view());
                middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &sum),
                );
                (rows, scales_next) = (rows_next, a.scales);
            }
            let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 0));
            let m_next =
                contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(device, (&middle, 1));
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, before),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, last));
            let prepare = |device: &mut Device, m: &HiddenRows<C>| {
                let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, m, &gain,
                );
                let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
                let codes =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                (codes, m.scales)
            };
            let (inter_codes, inter_scales) = prepare(device, &m);
            let (mut inter_codes_next, mut inter_scales_next) = prepare(device, &m_next);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let w_gate = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.gate_proj, l),
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), o.view());
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, before, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let rows = rows_last;
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );

            // # Gated feed-forward
            let mut rows = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes,
            );
            let mut scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales,
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), o.view());
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, last, &sum),
            );
            let w_up = contramap::<InterWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.up_proj, l),
            );

            for t in 0..before {
                let by =
                    contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_gate,
                );
                let m = contramap::<HiddenRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&middle, t + 2),
                );
                let gate = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_gate, &out),
                );
                let rows_next = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_codes_next,
                );
                let m = rms_norm_parts::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &m, &gain,
                );
                let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_up,
                );
                let up = contract(
                    device,
                    Contract::<InterOut<C, R>>::new(),
                    (&rows, &by, &w_up, &out),
                );
                scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &inter_scales_next,
                );
                let m: HiddenCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &m);
                inter_codes_next =
                    contramap::<HiddenRoute<C>, { Transport::Tdma }, (), _>(device, &m.codes);
                let (codes, by_tile) = gated(device, &gate, &up);
                let stored = contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(
                    device, &by_tile,
                );
                codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (codes_hbm, t, &codes),
                );
                scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                    device,
                    (scales_hbm, t, &stored),
                );
                (rows, inter_scales_next) = (rows_next, m.scales);
            }
            let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.mlp.down_proj, l),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let rows_last = contramap::<HiddenTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_codes_next,
            );
            let scales = contramap::<Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &inter_scales_next,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let (codes, by_tile) = gated(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, before, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, before, &stored),
            );
            let by = contramap::<ByHead<InterScalesS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_gate,
            );
            let down_codes =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 0));
            let mut down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, 0));
            let rows = rows_last;
            let gate = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_gate, &out),
            );
            let out = contramap::<InterOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_up,
            );
            let up = contract(
                device,
                Contract::<InterOut<C, R>>::new(),
                (&rows, &by, &w_up, &out),
            );
            let mut down_codes_next =
                contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&codes_hbm, 1));
            let (codes, by_tile) = gated(device, &gate, &up);
            let stored =
                contramap::<StoredScales, { Transport::Switch(Tu::Sub) }, (), _>(device, &by_tile);
            let codes_hbm = contramap::<InterCodesHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (codes_hbm, last, &codes),
            );
            let scales_hbm = contramap::<RowScalesHbm, { Transport::Tdma }, (), _>(
                device,
                (scales_hbm, last, &stored),
            );

            // # Down projection
            let mut rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes,
            );
            for t in 0..before {
                let by =
                    contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        &down_scales,
                    );
                let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_down,
                );
                let residual =
                    contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, t));
                let scales_next = contramap::<DownScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&scales_hbm, t + 1),
                );
                let down = contract(
                    device,
                    Contract::<OutHidden<C, R>>::new(),
                    (&rows, &by, &w_down, &out),
                );
                rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    &down_codes_next,
                );
                let sum =
                    add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), down.view());
                x_hbm =
                    contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &sum));
                down_codes_next = contramap::<DownRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&codes_hbm, t + 2),
                );
                down_scales = scales_next;
            }
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, before));
            let down_scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, last));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, last));
            ahead = if l + 1 < DEPTH {
                (
                    contramap::<pair::QWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.q_proj, l + 1),
                    ),
                    contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.k_proj, l + 1),
                    ),
                    contramap::<pair::KvWeightDm<C>, { Transport::Tdma }, (), _>(
                        device,
                        (&weights.v_proj, l + 1),
                    ),
                )
            } else {
                (
                    pair::QWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                    pair::KvWeightDm::<C>::unwritten(),
                )
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &down_codes_next,
            );
            let sum = add_tile::<{ Tu::Main }, _, _, _, _, _>(
                device,
                residual_before.view(),
                down.view(),
            );
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, before, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                &down_scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, last, &sum));
        }
        x_hbm
    } else {
        // # Eight live tiles
        use wave::*;
        use wide::*;
        const {
            assert!(
                <Capacity>::SIZE == Wave::SIZE * Quarter::SIZE * R::SIZE,
                "a full launch is two waves of four tiles"
            )
        };
        const LAST: usize = Tiles::SIZE - 1;
        const BEFORE: usize = LAST - 1;
        // Half `half` of a layer's query weights.
        let query_half = |device: &mut Device, layer: usize, half: usize| -> QWeightHalf<C> {
            let codes = Depth::layer(&weights.q_proj.codes, layer);
            let halves = (codes.view()).relabel::<Chip, QWeightPairs<C>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<m![Pick], 1, QWeightPick<C>>(half),
            )
        };
        // A half of a layer's gate or up weight.
        let inter_half = |device: &mut Device,
                          weight: &MlpWeight<C, (Depth<DEPTH>, Dram)>,
                          layer: usize,
                          half: usize|
         -> HalfWeight<C> {
            let codes = Depth::layer(&weight.codes, layer);
            let halves = codes.view().relabel::<Chip, WeightHalves<C>>();
            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                halves.tile::<HalfOf<C>, 1, WeightHalf<C>>(half),
            )
        };
        // Wave `wave` of the normed rows, as codes and scales in HBM.
        let coded = |device: &mut Device,
                     mut into: WaveCodes<C>,
                     wave: usize,
                     x: &NormRows<C>|
         -> WaveCodes<C> {
            let x: NormCodes<C> = quantize::<{ Tu::Sub }, _, _, _, _, _, _>(device, x);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    x.codes.view(),
                    (into.codes.view_mut()).tile::<m![Wave], 1, OneWaveMut<C>>(wave),
                ),
            );
            let stored =
                contramap::<StoredScale, { Transport::Switch(Tu::Sub) }, (), _>(device, &x.scales);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    stored.view(),
                    (into.scales.view_mut()).tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                ),
            );
            into
        };
        // Wave `wave` in place of the staged one, which its register holds by then.
        let stage = |device: &mut Device,
                     mut into: Staged<C>,
                     from: &WaveCodes<C>,
                     wave: usize|
         -> Staged<C> {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.codes.view()).tile::<m![Wave], 1, OneWave<C>>(wave),
                    into.rows.view_mut(),
                ),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    (from.scales.view()).tile::<m![Wave], 1, OneWaveScales>(wave),
                    into.scales.view_mut(),
                ),
            );
            into
        };

        // A register refilled while it is read alternates its halves only in a counted loop.
        let before = rows.div_ceil(R::SIZE) - 2;
        let mut ahead = {
            let staged = Staged::unwritten();
            let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
            let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, OneWave<C>>(0),
            );
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.input_layernorm.weight.tensor, 0),
            );
            let query = query_half(device, 0, 0);
            let x =
                rms_norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &x, &gain);
            let codes = coded(device, WaveCodes::new(), 0, &x);
            let staged = stage(device, staged, &codes, 0);
            (codes, staged, query)
        };
        for l in 0..DEPTH {
            // # Query, key and value heads
            // `Main` multiplies one projection while `Sub` norms and turns the heads of the one
            // before: the queries first, whose passes are the longest. A slice of the
            // contraction holds 16 rows of half a key or value head, and the switch gathers 8
            // rows' whole heads.
            let ((q_hbm, k_hbm, v_hbm), w_o) = {
                let (q_gain, k_gain): (Option<HeadGainDm<QSlices<C>>>, Option<HeadGainDm<Whole>>) =
                    head_gains(device, norms, l);
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l),
                );
                let q_scales = contramap::<QScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.q_proj.scales, l),
                );
                let k_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.k_proj.scales, l),
                );
                let v_scales = contramap::<KvScales, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.v_proj.scales, l),
                );

                let query = |device: &mut Device, (sums, by): (&QSums<C>, &ByRow), half: usize| {
                    let out = half_of(device, &q_scales, half);
                    let q = DmTensor::<bf16, _, _, _, m![1, { Row16 }, Head]>::new();
                    let q: QHalf<C> = descale(device, q, 0, (sums, by, &out)).relabel();
                    normalize_aside::<_, _, EPSILON>(device, q, &q_gain)
                };
                let halves = |device: &mut Device,
                              (sums, by): (&KvSums, &ByRow),
                              scales: &KvScales| {
                    let out =
                        contramap::<KvByOut, { Transport::Direct(Tu::Sub) }, (), _>(device, scales);
                    let halves = DmTensor::<bf16, _, _, _, m![1, { Row16 }, Head % 64]>::new();
                    let halves: KvHalves = descale(device, halves, 0, (sums, by, &out)).relabel();
                    contramap::<KvWhole, { Transport::Switch(Tu::Sub) }, (), _>(device, &halves)
                };
                // A wave's rotations, for the queries' slices and for the keys'.
                let turns = |device: &mut Device, wave: usize| {
                    let of = |device: &mut Device, table: &RotHbm| -> (QTurn, KTurn) {
                        let rows = table
                            .view()
                            .relabel::<Chip, TurnWaves>()
                            .tile::<m![Wave], 1, TurnWave>(wave);
                        (
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device,
                                rows.clone(),
                            ),
                            contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                                device, rows,
                            ),
                        )
                    };
                    let (low_q, low_k) = of(device, low);
                    let (high_q, high_k) = of(device, high);
                    ((low_q, high_q), (low_k, high_k))
                };
                let (mut q_hbm, mut k_hbm, mut v_hbm) =
                    (QRowsHbm::<C>::new(), KvRowsHbm::new(), KvRowsHbm::new());
                let store_query = |device: &mut Device,
                                   mut q_hbm: QRowsHbm<C>,
                                   q: &QHalf<C>,
                                   wave: usize,
                                   half: usize| {
                    let rows = (q_hbm.view_mut())
                        .tile::<m![{ Symbol<Reach> }], 512, QWaveMut<C>>(wave * 512)
                        .relabel::<Chip, QHalfRows<C>>();
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (q.view(), rows.tile::<m![Pick], 1, QHalfRow<C>>(half)),
                    );
                    q_hbm
                };
                let store =
                    |device: &mut Device, mut hbm: KvRowsHbm, heads: &KvWhole, wave: usize| {
                        let rows = (hbm.view_mut())
                            .tile::<m![{ Symbol<Reach> }], 512, KvWaveMut>(wave * 512)
                            .relabel::<Chip, KvWaveRows>();
                        contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows));
                        hbm
                    };

                let (codes, staged, w_low) = ahead;
                let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(1),
                );
                let w_high = query_half(device, l, 1);
                let w_k = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.k_proj.codes, l),
                );
                let w_v = contramap::<KvWeightHalves<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&weights.v_proj.codes, l),
                );
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 0);

                // The first wave, beside the second one's norm.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let q_low = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_low),
                );
                let x = rms_norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &x, &gain,
                );
                let q_high = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_high),
                );
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let low = query(device, (&q_low, &by), 0);
                let k = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_k),
                );
                let low = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &low, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &low, 0, 0);
                let v = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_v),
                );
                let high = query(device, (&q_high, &by), 1);

                // The second one, beside the first one's heads.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by_next = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let w_o = contramap::<pair::OWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.self_attn.o_proj, l),
                );
                let q_low = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_low),
                );
                let high =
                    rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &high, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &high, 0, 1);
                let v = halves(device, (&v, &by), &v_scales);
                v_hbm = store(device, v_hbm, &v, 0);
                let q_high = contract(
                    device,
                    Contract::<QSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_high),
                );
                let k = halves(device, (&k, &by), &k_scales);
                let k = normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &k, &low_k, &high_k);
                k_hbm = store(device, k_hbm, &k, 0);
                let ((low_q, high_q), (low_k, high_k)) = turns(device, 1);
                let low = query(device, (&q_low, &by_next), 0);
                let k = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_k),
                );
                let low = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &low, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &low, 1, 0);
                let v = contract(
                    device,
                    Contract::<KvSums, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &w_v),
                );
                let high = query(device, (&q_high, &by_next), 1);
                let high =
                    rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &high, &low_q, &high_q);
                q_hbm = store_query(device, q_hbm, &high, 1, 1);
                let k = halves(device, (&k, &by_next), &k_scales);
                let k = normalize_aside::<_, _, EPSILON>(device, k, &k_gain);
                let k = rotate::<{ Tu::Sub }, _, _, _, _, _, _, _>(device, &k, &low_k, &high_k);
                k_hbm = store(device, k_hbm, &k, 1);
                // The values last: a vector pass on `Sub` leaves state that corrupts the tags
                // `Main` logs next, and their switch clears it.
                let v = halves(device, (&v, &by_next), &v_scales);
                v_hbm = store(device, v_hbm, &v, 1);
                ((q_hbm, k_hbm, v_hbm), w_o)
            };
            let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                device,
                (&stack.post_attention_layernorm.weight.tensor, l),
            );

            // # Attention over the cache
            cache = Scatter.forward(device, (cache, (&k_hbm, &v_hbm), work, l));
            let attended = PagedAttn::<C>::default()
                .forward(device, (&cache, (&q_hbm, &k_hbm, &v_hbm), work, l));

            // # Output projection
            let mut middle = pair::MiddleHbm::<C>::new();
            let prepare = |device: &mut Device, t: usize| {
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t),
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                let codes = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                (codes, a.scales)
            };
            let (codes, scales) = prepare(device, 0);
            let (mut codes_next, mut scales_next) = prepare(device, 1);
            let mut rows = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &codes,
            );
            let mut scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let gate_low = inter_half(device, &stack.mlp.gate_proj, l, 0);
            for t in 0..before {
                let by = contramap::<
                    ByOut<C, pair::OutHiddenS<C>>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, &scales);
                let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_o,
                );
                let residual = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&x_hbm, t),
                );
                let a = contramap::<AttendedRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&attended, t + 2),
                );
                let rows_next =
                    contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device,
                        &codes_next,
                    );
                let o = contract(
                    device,
                    Contract::<pair::OutHidden<C>>::new(),
                    (&rows, &by, &w_o, &out),
                );
                scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                    device,
                    &scales_next,
                );
                let a: AttendedCodes<C> = quantize::<{ Tu::Main }, _, _, _, _, _, _>(device, &a);
                codes_next = contramap::<pair::AttendedRoute<C>, { Transport::Tdma }, (), _>(
                    device, &a.codes,
                );
                let sum =
                    add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), o.view());
                middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (middle, t, &sum),
                );
                (rows, scales_next) = (rows_next, a.scales);
            }
            let residual_before = contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(
                device,
                (&x_hbm, BEFORE),
            );
            let residual_last =
                contramap::<pair::OutHidden<C>, { Transport::Tdma }, (), _>(device, (&x_hbm, LAST));
            // The feed-forward's first wave, beside the last two tiles.
            let waves = middle.view().relabel::<Chip, MiddleWaves<C>>();
            let m = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                device,
                waves.tile::<m![Wave], 1, MiddleWave<C>>(0),
            );
            let m =
                rms_norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(device, &m, &gain);
            let wave_codes = coded(device, WaveCodes::new(), 0, &m);
            // A new buffer: attention takes the pages of the one its heads read.
            let staged = stage(device, Staged::unwritten(), &wave_codes, 0);
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let out = contramap::<pair::OOutFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_o,
            );
            let rows_last = contramap::<pair::AttendedTrf<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &codes_next,
            );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows, &by, &w_o, &out),
            );
            let scales = contramap::<pair::Everywhere, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scales_next,
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_before.view(), o.view());
            middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, BEFORE, &sum),
            );
            let by =
                contramap::<ByOut<C, pair::OutHiddenS<C>>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &scales,
                );
            let o = contract(
                device,
                Contract::<pair::OutHidden<C>>::new(),
                (&rows_last, &by, &w_o, &out),
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), o.view());
            let middle = contramap::<pair::MiddleHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (middle, LAST, &sum),
            );

            // # Gated feed-forward
            // The switch brings each group of slices its weights: the contraction leaves the
            // vector engine free, so `Sub` norms the next wave's rows and gates the last one's
            // while `Main` multiplies. Weights come in halves of a slice's outputs, each behind
            // the contraction before its own.
            let (codes_hbm, scales_hbm, w_down, (codes, mut codes_next), mut scales, staged) = {
                // The first half of the gate's weight is freed with this stage.
                let (codes, gate_low) = (wave_codes, gate_low);
                let value = |device: &mut Device,
                             values: InterValues<C>,
                             half: usize,
                             (sums, by): (&InterSums<C>, &ByRow),
                             scales: &OutScales<C>| {
                    let out = half_of(device, scales, half);
                    descale(device, values, half, (sums, by, &out))
                };
                let store = |device: &mut Device,
                             (mut codes_hbm, mut scales_hbm): (PartsHbm<C>, RowScalesHbm),
                             wave: usize,
                             (gate, up): (InterValues<C>, InterValues<C>)|
                 -> (PartsHbm<C>, RowScalesHbm) {
                    let (gate, up): (InPartRows<C, bf16>, InPartRows<C, bf16>) =
                        (gate.relabel(), up.relabel());
                    let product = swiglu::<{ Tu::Sub }, _, _, _, _, _>(device, &gate, &up);
                    // A slice's outputs lie in parts, each part's rows in one run.
                    let max = reduce(
                        device,
                        Reduce::<
                            { ReduceOp::Max },
                            OutMax<C>,
                            Along<
                                Intermediate<C>,
                                Packets<
                                    m![
                                        { Row16 },
                                        { InParts<C> },
                                        { InPart<C> } / 8
                                    ],
                                    m![{ InPart<C> } % 8],
                                >,
                                Row16,
                                Dense,
                            >,
                            { Tu::Sub },
                        >::on(|x| x.abs().narrow(), |largest| largest.pad()),
                        product.view(),
                    );
                    let max = contramap::<GroupMax<C>, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &max,
                    );
                    let max = max_slices::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(device, &max);
                    let peer =
                        contramap::<InterMax<C>, { Transport::Tdma }, ClusterSwap, _>(device, &max);
                    let max: WaveMax = max_clusters::<{ Tu::Sub }, Intermediate<C>, _, _, _, _>(
                        device, &max, &peer,
                    );
                    let scales = scale::<{ Tu::Sub }, _, _, _>(device, &max);
                    let everywhere = contramap::<ScalesDm, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    let factors = contramap::<InterFactors<C>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device,
                        &everywhere,
                    );
                    let codes = encode::<{ Tu::Sub }, _, _, _, _, _>(device, &product, &factors);
                    let stored = contramap::<StoredMax, { Transport::Switch(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                    let (codes_place, scales_place) = (
                        codes_hbm.view_mut().relabel::<Chip, PartWaves<C>>(),
                        scales_hbm.view_mut().relabel::<Chip, WaveScales>(),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            codes.view(),
                            codes_place.tile::<m![Wave], 1, PartWaveMut<C>>(wave),
                        ),
                    );
                    contramap::<_, { Transport::Tdma }, (), _>(
                        device,
                        (
                            stored.view(),
                            scales_place.tile::<m![Wave], 1, OneWaveScalesMut>(wave),
                        ),
                    );
                    (codes_hbm, scales_hbm)
                };

                let gate_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&stack.mlp.gate_proj.scales, l),
                );
                let up_scales = contramap::<OutScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    &Depth::layer(&stack.mlp.up_proj.scales, l),
                );

                // A contraction is issued before the passes over the last one's sums: each has
                // a place.
                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let gate_high = inter_half(device, &stack.mlp.gate_proj, l, 1);
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_low),
                );
                let waves = middle.view().relabel::<Chip, MiddleWaves<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, MiddleWave<C>>(1),
                );
                let x = rms_norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &x, &gain,
                );
                let codes = coded(device, codes, 1, &x);
                let staged = stage(device, staged, &codes, 1);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_high),
                );
                let gate = value(
                    device,
                    InterValues::<C>::new(),
                    0,
                    (&sums, &by),
                    &gate_scales,
                );
                let up_low = inter_half(device, &stack.mlp.up_proj, l, 0);
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_low),
                );
                let gate = value(device, gate, 1, (&next, &by), &gate_scales);
                let up_high = inter_half(device, &stack.mlp.up_proj, l, 1);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_high),
                );
                let up = value(device, InterValues::<C>::new(), 0, (&sums, &by), &up_scales);

                let rows = contramap::<RowsTrf<C>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    staged.rows.view(),
                );
                let by_next = contramap::<ByRow, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    &staged.scales,
                );
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_low),
                );
                let up = value(device, up, 1, (&next, &by), &up_scales);
                let inter = (PartsHbm::<C>::new(), RowScalesHbm::new());
                let inter = store(device, inter, 0, (gate, up));
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &gate_high),
                );
                let gate = value(
                    device,
                    InterValues::<C>::new(),
                    0,
                    (&sums, &by_next),
                    &gate_scales,
                );
                let w_down = contramap::<DownWeightDm<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.mlp.down_proj, l),
                );
                let down_scales =
                    contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&inter.1, 0));
                let down_rows = (
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 0)),
                    contramap::<DownRows<C>, { Transport::Tdma }, (), _>(device, (&inter.0, 1)),
                );
                let sums = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_low),
                );
                let gate = value(device, gate, 1, (&next, &by_next), &gate_scales);
                let next = contract(
                    device,
                    Contract::<InterSums<C>, { Transport::Switch(Tu::Main) }>::new(),
                    (&rows, &up_high),
                );
                let up = value(
                    device,
                    InterValues::<C>::new(),
                    0,
                    (&sums, &by_next),
                    &up_scales,
                );
                let up = value(device, up, 1, (&next, &by_next), &up_scales);
                let (codes_hbm, scales_hbm) = store(device, inter, 1, (gate, up));
                (
                    codes_hbm,
                    scales_hbm,
                    w_down,
                    down_rows,
                    down_scales,
                    staged,
                )
            };

            // # Down projection
            let mut rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device, &codes,
            );
            for t in 0..BEFORE {
                let by =
                    contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                        device, &scales,
                    );
                let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, &w_down,
                );
                let residual =
                    contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, t));
                let scales_next = contramap::<DownScales<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&scales_hbm, t + 1),
                );
                let down = contract(
                    device,
                    Contract::<OutHidden<C, R>>::new(),
                    (&rows, &by, &w_down, &out),
                );
                rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                    device,
                    &codes_next,
                );
                let sum =
                    add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual.view(), down.view());
                x_hbm =
                    contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, t, &sum));
                codes_next = contramap::<DownRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&codes_hbm, t + 2),
                );
                scales = scales_next;
            }
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let out = contramap::<OOutFactors<C, R>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &w_down,
            );
            let residual_before =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, BEFORE));
            let scales =
                contramap::<DownScales<C>, { Transport::Tdma }, (), _>(device, (&scales_hbm, LAST));
            let residual_last =
                contramap::<OutHidden<C, R>, { Transport::Tdma }, (), _>(device, (&middle, LAST));
            ahead = if l + 1 < DEPTH {
                let waves = x_hbm.view().relabel::<Chip, WaveRows<C>>();
                let x = contramap::<NormRows<C>, { Transport::Tdma }, (), _>(
                    device,
                    waves.tile::<m![Wave], 1, OneWave<C>>(0),
                );
                let gain = contramap::<NormGain<C>, { Transport::Tdma }, (), _>(
                    device,
                    (&stack.input_layernorm.weight.tensor, l + 1),
                );
                let query = query_half(device, l + 1, 0);
                let x = rms_norm_parts::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _, _>(
                    device, &x, &gain,
                );
                let codes = coded(device, WaveCodes::new(), 0, &x);
                let staged = stage(device, staged, &codes, 0);
                (codes, staged, query)
            } else {
                // What the last layer leaves is never read.
                (WaveCodes::new(), staged, QWeightHalf::<C>::new())
            };
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let rows = contramap::<DownTrf<C, Down>, { Transport::Direct(Tu::Main) }, (), _>(
                device,
                &codes_next,
            );
            let sum = add_tile::<{ Tu::Main }, _, _, _, _, _>(
                device,
                residual_before.view(),
                down.view(),
            );
            x_hbm = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(
                device,
                (x_hbm, BEFORE, &sum),
            );
            let by = contramap::<ByOut<C, OutHiddenS<C, R>>, { Transport::Direct(Tu::Sub) }, (), _>(
                device, &scales,
            );
            let down = contract(
                device,
                Contract::<OutHidden<C, R>>::new(),
                (&rows, &by, &w_down, &out),
            );
            let sum =
                add_tile::<{ Tu::Main }, _, _, _, _, _>(device, residual_last.view(), down.view());
            x_hbm =
                contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (x_hbm, LAST, &sum));
        }
        x_hbm
    }
}

/// The gains of layer `layer`'s query and key heads, in the slices `Q` and `K` that hold them.
#[inline]
fn head_gains<Q: M, K: M, const DEPTH: usize, const EPSILON: usize>(
    device: &mut Device,
    norms: Option<[&Norm<Head, EPSILON, (Depth<DEPTH>, Dram)>; 2]>,
    layer: usize,
) -> (Option<HeadGainDm<Q>>, Option<HeadGainDm<K>>)
where
    Contramap<HeadGainDm<Q>, { Transport::Tdma }>:
        for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<Q>>,
    Contramap<HeadGainDm<K>, { Transport::Tdma }>:
        for<'a> Command<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGainDm<K>>,
{
    let Some([query, key]) = norms else {
        return (None, None);
    };
    let query = Depth::layer(&query.weight.tensor, layer);
    let query = contramap::<HeadGainDm<Q>, { Transport::Tdma }, (), _>(device, &query);
    let key = Depth::layer(&key.weight.tensor, layer);
    let key = contramap::<HeadGainDm<K>, { Transport::Tdma }, (), _>(device, &key);
    (Some(query), Some(key))
}

/// The heads `rows` normed on `Sub`, beside the contraction that `Main` runs; as they are where
/// the family has no norm.
#[inline]
fn normalize_aside<S: M, Rows: M + 'static, const EPSILON: usize>(
    device: &mut Device,
    rows: DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]>,
    gain: &Option<HeadGainDm<S>>,
) -> DmTensor<bf16, Chip, ClQ, S, m![{ Rows }, Head]> {
    match gain {
        Some(gain) => rms_norm::<{ Tu::Sub }, EPSILON, _, _, _, _, _>(device, &rows, gain),
        None => rows,
    }
}

/// Fills the registers of a wave's rows with half `half` of every slice's scales, `[Half, Rest]`.
fn half_of<Cluster: M, Slice: M, Half: M + 'static, Rest: M>(
    device: &mut Device,
    scales: &DmTensor<f32, Chip, Cluster, Slice, m![{ Half }, { Rest }]>,
    half: usize,
) -> VrfTensor<f32, Chip, EachCluster, wave::RowS, m![1, { Rest }]> {
    const {
        assert!(
            Cluster::SIZE == EachCluster::SIZE
                && Slice::SIZE == wave::RowS::SIZE
                && Half::SIZE == 2,
            "a slice of rows holds the two halves of its scales"
        );
    }
    // SAFETY: as many slices hold the scales as the rows, and each keeps its own.
    let halves = unsafe {
        scales
            .view()
            .reshape::<Chip, EachCluster, wave::RowS, m![{ Half }, { Rest }]>()
    }
    .tile::<Half, 1, m![{ Half } = 1 # 2, { Rest }]>(half);
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, halves)
}

/// Each row's largest magnitude along axis `A` of the values of a slice.
fn largest<A: AxisName, C: M, S: M, Rows: M, K: M>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, C, S, Pair<Rows, K>>,
) -> DmTensor<f32, Chip, C, S, Rows> {
    const {
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        assert!(Rows::SIZE > 0 && Rows::SIZE.is_multiple_of(2));
    }
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            DmTensor<f32, Chip, C, S, Rows>,
            Along<A, Packets<m![{ Rows }, { K } / 8], m![{ K } % 8]>, Rows, Dense>,
        >::on(|x| x.abs().narrow(), |largest| largest.pad()),
        values.view(),
    )
}

/// The scale of each largest magnitude, which takes it to the largest finite code, floored.
fn scale<const UNIT: Tu, C: M, S: M, Rows: M + 'static>(
    device: &mut Device,
    maxima: &DmTensor<f32, Chip, C, S, Rows>,
) -> DmTensor<f32, Chip, C, S, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Rowwise<Rows> = m![{ Symbol<Flat<Rows>> }];
    const { assert!(Rows::SIZE > 0 && Rows::SIZE.is_multiple_of(8)) };
    let scales = map(
        device,
        Map::<
            DmTensor<f32, Chip, C, S, Rowwise<Rows>>,
            Packets<m![{ Rowwise<Rows> } / 8], m![{ Rowwise<Rows> } % 8]>,
            UNIT,
        >::on(|largest| {
            (largest.fp(|largest| largest.div(f8e4m3::LARGEST))).max(LEAST_SCALE)
        }),
        view::flatten(maxima.view()),
    );
    view::unflatten(scales)
}

/// Codes of the rows under the scales that a register holds.
fn encode<const UNIT: Tu, C: M, S: M, Rows: M, K: M + 'static, V: M>(
    device: &mut Device,
    values: &DmTensor<bf16, Chip, C, S, Pair<Rows, K>>,
    scales: &VrfTensor<f32, Chip, C, S, V>,
) -> DmTensor<f8e4m3, Chip, C, S, Pair<Rows, K>>
where
    Device: AsMut<TuContext<UNIT>>,
{
    type Order<Rows, K> = Packets<
        m![{ Rows }, { K } / 8],
        m![{ K } % 8],
        m![{ K } % 8],
        m![{ Rows }, { K } / ({ Symbol<FetchWidth<bf16, K>> })],
        m![{ K } % ({ Symbol<FetchWidth<bf16, K>> })],
    >;
    const { assert!(K::SIZE >= 8 && K::SIZE.is_multiple_of(8)) };
    map(
        device,
        Map::<DmTensor<f8e4m3, Chip, C, S, Pair<Rows, K>>, Order<Rows, K>, UNIT>::on(|x| {
            x.fp(|x| x.div(scales))
        }),
        values.view(),
    )
}

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
fn descale<X, C, S, ScaleC, ScaleS, RowScale, OutScale, Out, RowGroups, Lane, Slots, Elem>(
    device: &mut Device,
    mut dst: DmTensor<bf16, X, C, S, Pair<Slots, Elem>>,
    slot: usize,
    (sums, rows, outputs): (
        &Sums<X, C, S, Out, RowGroups, Lane>,
        &VrfTensor<f32, X, ScaleC, ScaleS, RowScale>,
        &VrfTensor<f32, X, ScaleC, ScaleS, OutScale>,
    ),
) -> DmTensor<bf16, X, C, S, Pair<Slots, Elem>>
where
    X: M,
    C: M,
    S: M,
    ScaleC: M,
    ScaleS: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Slots: M + 'static,
    Elem: M + 'static,
{
    const {
        assert!(
            C::SIZE == ScaleC::SIZE && S::SIZE == ScaleS::SIZE,
            "sums and their scales lie on the same slices"
        );
    }
    // SAFETY: as many clusters and slices, under the names the scales have.
    let (sums, places) = (
        unsafe { (sums.view()).reshape::<X, ScaleC, ScaleS, Pair<Out, Pair<RowGroups, Lane>>>() },
        unsafe { (dst.view_mut()).reshape::<X, ScaleC, ScaleS, Pair<Slots, Elem>>() },
    );
    let place = places.tile::<Slots, 1, m![1 #{!} ({ Symbol<SizeOf<Slots>> }), { Elem }]>(slot);
    map(
        device,
        Map::<
            DmTensor<bf16, X, ScaleC, ScaleS, m![1]>,
            Packets<
                m![{ Out }, { RowGroups }],
                Lane,
                Turned<m![{ Out } / 4, { RowGroups }, { Lane }], m![{ Out } % 4]>,
            >,
            { Tu::Sub },
        >::on(|x| x.narrow().mul(outputs).mul1(rows).widen()),
        (sums, place),
    );
    dst
}

/// The largest of each row's maxima over the slices that hold parts of `Over`.
fn max_slices<const UNIT: Tu, Over: AxisName, C: M, SrcS: M + 'static, DstS: M + 'static, Rows: M>(
    device: &mut Device,
    maxima: &DmTensor<f32, Chip, C, SrcS, Rows>,
) -> DmTensor<f32, Chip, C, DstS, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    const {
        assert!(
            only_axis::<Over>(SrcS::CONST, DstS::CONST),
            "slices join over the reduced axis alone"
        );
    }
    reduce(
        device,
        Reduce::<
            { ReduceOp::Max },
            DmTensor<f32, Chip, C, DstS, Rows>,
            Slices<Packets<m![{ Rows } / 8], m![{ Rows } % 8]>>,
            UNIT,
        >::new(),
        maxima.view(),
    )
}

/// The larger of each row's two maxima, a cluster's own and its peer's.
fn max_clusters<
    const UNIT: Tu,
    Over: AxisName,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    Rows: M,
>(
    device: &mut Device,
    own: &DmTensor<f32, Chip, SrcC, S, Rows>,
    peer: &DmTensor<f32, Chip, SrcC, S, Rows>,
) -> DmTensor<f32, Chip, DstC, S, Rows>
where
    Device: AsMut<TuContext<UNIT>>,
{
    let largest = zip_with(
        device,
        ZipWith::<DmTensor<f32, Chip, SrcC, S, Rows>, Interleave<m![{ Rows } / 8]>, UNIT>::eights(
            |pair, ()| pair.zip_max(),
        ),
        (own.view(), peer.view(), ()),
    );
    joined::<Over, _, _, _, _, _>(largest)
}

/// What each cluster reduced over `Over` with its peer, which is now the same in both.
fn joined<
    Over: AxisName,
    D: MaterializableScalar,
    SrcC: M + 'static,
    DstC: M + 'static,
    S: M,
    E: M,
>(
    reduced: DmTensor<D, Chip, SrcC, S, E>,
) -> DmTensor<D, Chip, DstC, S, E> {
    const {
        assert!(
            only_axis::<Over>(SrcC::CONST, DstC::CONST),
            "clusters join over the reduced axis alone"
        );
    }
    // SAFETY: both clusters hold the same values.
    unsafe { reduced.reshape() }
}
