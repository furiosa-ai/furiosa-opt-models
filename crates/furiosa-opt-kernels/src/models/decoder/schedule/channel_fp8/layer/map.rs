//! How a layer's tensors lie over clusters, slices and a slice's memory, `R` rows a tile.
//!
//! - [`narrow`] is a tile of at most 64 rows, whose slices hold 128 features of a row.
//! - [`wide`] is a tile of 128, and [`pair`] the stages of it whose slices multiply 64 rows.
//! - [`wave`] is half of a full launch, four tiles that stay in their registers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{
    ClDown, ClInter, ClO, ClQ, DownE, DownS, Groups, Hidden, Inter16th, Inter32nd, InterHalf,
    Intermediate, MlpE, MlpS, OE, OS, QE, QS, Reach,
};
use crate::functional::F32;
use crate::functional::attention;
use crate::models::decoder::schedule::serve::SCALE;
use crate::models::decoder::{Head, KvHeads};
use crate::tensor::Chip;
use crate::tensor::quantization::{Quantization, Scaled};

pub(super) type Codes<Dst, Scales> = Scaled<Dst, Scales, { Quantization::Fp8Channel }>;
pub(super) type PagedAttn<C> =
    attention::Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>;

axes![OutGroups = 8];

/// Both clusters hold a copy.
pub(super) type ClRep = m![2];

/// A tile's rows, `E` of each in a slice of `S`.
pub(super) type Rows<D, C, S, R, E> = DmTensor<D, Chip, C, S, m![R % 8, { E }]>;
/// One scale a row.
pub(super) type RowScales<C, S, R> = DmTensor<f32, Chip, C, S, m![R % 8]>;
/// One scale a row, beside the rows it scales.
pub(super) type RowFactors<C, S, R> = VrfTensor<f32, Chip, C, S, m![R % 8]>;
/// One scale an output, beside the outputs it scales.
pub(super) type OutFactors<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
/// Rows' codes as a contraction multiplies them.
pub(super) type RowCodes<C, S, R, E> = TrfTensor<f8e4m3, Chip, C, S, m![R % 8], E>;
/// A projection's codes and one scale an output.
pub(super) type Weight<C, S, E, ScaleS, Out> = Scaled<
    DmTensor<f8e4m3, Chip, C, S, E>,
    DmTensor<f32, Chip, C, ScaleS, Out>,
    { Quantization::Fp8Channel },
>;

// # Weights
type KvWeightS<C> = m![1 # 2, KvHeads % 4, { Symbol<Hidden<C>> } / 128];
type OutScaleS<C> = m![{ Symbol<Hidden<C>> } % 2048 / 128, 16];
type InterScaleS<C> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    16
];
pub(super) type QWeightDm<C> =
    Weight<ClQ, QS<C>, QE<C>, m![KvHeads % 4, { Symbol<Groups<C>> }, 16], m![Head]>;
pub(super) type KvWeightDm<C> = Weight<
    ClQ,
    KvWeightS<C>,
    m![Head, { Symbol<Hidden<C>> } % 128],
    m![1 # 2, KvHeads % 4, 32],
    m![Head],
>;
pub(super) type OWeightDm<C> =
    Weight<ClO<C>, OS<C>, OE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;
pub(super) type InterWeightDm<C> = Weight<
    ClInter<C>,
    MlpS<C>,
    MlpE<C>,
    InterScaleS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;
pub(super) type DownWeightDm<C> =
    Weight<ClDown<C>, DownS<C>, DownE<C>, OutScaleS<C>, m![{ Symbol<Hidden<C>> } % 128]>;

// # Rows between stages
pub(super) type QRowsHbm<C> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>;
pub(super) type KvRowsHbm = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;

// # Slices of a projection's output
pub(super) type QStoreS<C, R> = m![KvHeads % 4, { Symbol<Groups<C>> }, R / 8 # 16];
pub(super) type KvStoreS<R> = m![1 # 2, KvHeads % 4, R / 8 # 32];
pub(super) type OutHiddenS<C, R> = m![{ Symbol<Hidden<C>> } % 2048 / 128, R / 8 # 16];
pub(super) type InterOutS<C, R> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    R / 8 # 16
];
// The same slices, as every cluster's half of the outputs names them.
pub(super) type QScaleS<C, R> = m![OutGroups, { Symbol<Groups<C>> } % 2, R / 8 # 16];
pub(super) type KvScaleS<R> = m![OutGroups, R / 8 # 32];
pub(super) type InterScalesS<C, R> = m![
    OutGroups,
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    R / 8 # 16
];

// # Outputs, and the factors that scale them
pub(super) type QStore<C, R> = Rows<bf16, ClQ, QStoreS<C, R>, R, m![Head]>;
pub(super) type KvStore<R> = Rows<bf16, ClQ, KvStoreS<R>, R, m![Head]>;
pub(super) type OutHidden<C, R> =
    Rows<bf16, ClO<C>, OutHiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;
pub(super) type InterOut<C, R> = Rows<
    bf16,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;
pub(super) type QOutFactors<C, R> = OutFactors<ClRep, QScaleS<C, R>, m![Head]>;
pub(super) type KvOutFactors<R> = OutFactors<ClRep, KvScaleS<R>, m![Head]>;
pub(super) type OOutFactors<C, R> =
    OutFactors<ClO<C>, OutHiddenS<C, R>, m![{ Symbol<Hidden<C>> } % 128]>;
pub(super) type InterOutFactors<C, R> = OutFactors<
    ClRep,
    InterScalesS<C, R>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;

// # The gated product's codes
/// Each row's largest magnitude of a slice's share, then of a cluster's.
pub(super) type SliceMax<C, R> = RowScales<ClInter<C>, InterOutS<C, R>, R>;
pub(super) type TileMax<C, R> = RowScales<
    ClInter<C>,
    m![
        R / 8 # 16,
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter32nd<C>> })
    ],
    R,
>;
pub(super) type ClusterMax<C, R> = RowScales<ClInter<C>, m![R / 8 # 16, 16], R>;
pub(super) type TileScales<R> = RowScales<ClRep, m![R / 8 # 16, 16], R>;
pub(super) type SliceScales<R> = RowScales<ClRep, m![16, R / 8 # 16], R>;
pub(super) type InterCodes<C, R> = Rows<
    f8e4m3,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;

/// What a tile of a slice's 128 features needs.
pub(super) mod narrow {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        ClInter, ClO, Hidden, Inter64th, InterHalf, Intermediate, OS, QWidth, Spec,
    };
    use super::*;

    pub(crate) type NormGain<C, R> = DmTensor<
        bf16,
        Chip,
        ClRep,
        m![R / 8 # 8, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 128],
    >;
    pub(crate) type QNorm<C, R> = <C as Spec>::HeadGain<QStoreS<C, R>>;
    pub(crate) type KNorm<C, R> = <C as Spec>::HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS<C, R> = m![R / 8 # 8, { Symbol<Hidden<C>> } / 128];
    type AttendedS<C, R> = m![R / 8 # 8, { Symbol<QWidth<C>> } / 128];
    pub(crate) type HiddenRows<C, R> =
        Rows<bf16, ClRep, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>;
    pub(crate) type HiddenCodes<C, R> = Codes<
        Rows<f8e4m3, ClRep, HiddenS<C, R>, R, m![{ Symbol<Hidden<C>> } % 128]>,
        RowScales<ClRep, m![R / 8 # 8, 32], R>,
    >;
    pub(crate) type AttendedRows<C, R> =
        Rows<bf16, ClO<C>, AttendedS<C, R>, R, m![{ Symbol<QWidth<C>> } % 128]>;
    pub(crate) type AttendedCodes<C, R> = Codes<
        Rows<f8e4m3, ClO<C>, AttendedS<C, R>, R, m![{ Symbol<QWidth<C>> } % 128]>,
        RowScales<ClO<C>, m![R / 8 # 8, 32], R>,
    >;
    /// A tile's scales in every slice of a cluster.
    pub(crate) type Everywhere<C, R> = RowScales<C, m![32, R / 8 # 8], R>;

    // # Their registers
    type HiddenGroups<C> = m![OutGroups, { Symbol<Hidden<C>> } / 128];
    pub(crate) type HiddenRoute<C, R> = Rows<
        f8e4m3,
        ClRep,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;
    pub(crate) type HiddenTrf<C, R> = RowCodes<
        ClRep,
        HiddenGroups<C>,
        R,
        m![{ Symbol<Hidden<C>> } % 128 / 32, R / 8, { Symbol<Hidden<C>> } % 32],
    >;
    pub(crate) type AttendedTrf<C, R> = RowCodes<
        ClO<C>,
        OS<C>,
        R,
        m![{ Symbol<QWidth<C>> } % 128 / 32, R / 8, { Symbol<QWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by input
    type DownInS<C> = m![
        { Symbol<Hidden<C>> } / 512,
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter64th<C>> })
    ];
    pub(crate) type DownOutS<C, R> = m![{ Symbol<Hidden<C>> } / 256, R / 8 # 16];
    pub(crate) type DownWeightIn<C> = Weight<
        ClInter<C>,
        DownInS<C>,
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
        m![{ Symbol<Hidden<C>> } / 256, 16],
        m![{ Symbol<Hidden<C>> } % 256],
    >;
    pub(crate) type DownOutFactors<C, R> =
        OutFactors<ClInter<C>, DownOutS<C, R>, m![{ Symbol<Hidden<C>> } % 256]>;
    pub(crate) type InterRoute<C, R> = Rows<
        f8e4m3,
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> }) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;
    pub(crate) type InterParts<C, R> = Rows<
        f8e4m3,
        ClInter<C>,
        m![
            R / 8 # 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter64th<C>> })
        ],
        R,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
    >;
    pub(crate) type InterTrf<C, R> = RowCodes<
        ClInter<C>,
        DownInS<C>,
        R,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> }) / 32,
            R / 8,
            { Symbol<Intermediate<C>> } % 32
        ],
    >;
    pub(crate) type DownPart<C, R> =
        Rows<bf16, ClInter<C>, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;
    pub(crate) type DownFull<C, R> =
        Rows<bf16, ClRep, DownOutS<C, R>, R, m![{ Symbol<Hidden<C>> } % 256]>;
}

/// What a tile of 128 rows needs, a slice holding 256 features of a row.
pub(super) mod wide {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        Capacity, ClDown, ClO, DownS, Hidden, Inter32nd, Inter64th, Intermediate, OS, QWidth, Spec,
    };
    pub(crate) use super::super::Rows128 as R;
    use super::*;

    axes![Tiles = 8];

    /// A row's factor beside every cluster's outputs, or beside the cluster's own.
    pub(crate) type ByHead<S> = RowFactors<ClRep, S, R>;
    pub(crate) type ByOut<C, S> = RowFactors<ClO<C>, S, R>;

    pub(crate) type NormGain<C> = DmTensor<
        bf16,
        Chip,
        ClRep,
        m![R / 8, { Symbol<Hidden<C>> } / 256],
        m![{ Symbol<Hidden<C>> } % 256],
    >;
    pub(crate) type QNorm<C> = <C as Spec>::HeadGain<QStoreS<C, R>>;
    pub(crate) type KNorm<C> = <C as Spec>::HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS<C> = m![R / 8, { Symbol<Hidden<C>> } / 256];
    type AttendedS<C> = m![R / 8, { Symbol<QWidth<C>> } / 256];
    pub(crate) type HiddenRows<C> =
        Rows<bf16, ClRep, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>;
    pub(crate) type HiddenCodes<C> = Codes<
        Rows<f8e4m3, ClRep, HiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    pub(crate) type AttendedRows<C> =
        Rows<bf16, ClRep, AttendedS<C>, R, m![{ Symbol<QWidth<C>> } % 256]>;
    pub(crate) type AttendedCodes<C> = Codes<
        Rows<f8e4m3, ClRep, AttendedS<C>, R, m![{ Symbol<QWidth<C>> } % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    /// A tile's scales in every slice.
    pub(crate) type Everywhere = RowScales<ClRep, m![16, R / 8], R>;

    // # Their registers
    pub(crate) type HiddenRoute<C> = Rows<
        f8e4m3,
        ClRep,
        m![R / 8 % 8, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128],
    >;
    pub(crate) type HiddenTrf<C> = RowCodes<
        ClRep,
        m![OutGroups, { Symbol<Hidden<C>> } / 128],
        R,
        m![R / 64, { Symbol<Hidden<C>> } % 128 / 32, R / 8 % 8, { Symbol<Hidden<C>> } % 32],
    >;
    pub(crate) type AttendedRoute<C> = Rows<
        f8e4m3,
        ClO<C>,
        m![R / 8 % 8, { Symbol<QWidth<C>> } / 128],
        R,
        m![R / 64, { Symbol<QWidth<C>> } % 128],
    >;
    pub(crate) type AttendedTrf<C> = RowCodes<
        ClO<C>,
        OS<C>,
        R,
        m![R / 64, { Symbol<QWidth<C>> } % 128 / 32, R / 8 % 8, { Symbol<QWidth<C>> } % 32],
    >;

    // # The down projection, split between the clusters by output, so its codes cross through HBM
    pub(crate) type InterCodesHbm<C> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Inter32nd<C>> }),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })
        ],
    >;
    pub(crate) type RowScalesHbm = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, 1]>;
    pub(crate) type StoredScales = RowScales<ClRep, m![R / 8, 1 # 16], R>;
    pub(crate) type DownRows<C> = DmTensor<
        f8e4m3,
        Chip,
        ClDown<C>,
        m![4, { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> })],
        m![R / 8, R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
    >;
    pub(crate) type DownScales<C> = RowScales<ClDown<C>, m![16, R / 8], R>;
    pub(crate) type DownTrf<C> = RowCodes<ClDown<C>, DownS<C>, R, <C as Spec>::DownRegister<R>>;
}

/// The attention stage of such a tile: a slice multiplies 64 rows, for all of a head's groups.
pub(super) mod pair {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{ClO, ClQ, Groups, Hidden, QWidth, Spec};
    use super::wide::{R, Tiles};
    use super::*;

    axes![OutPairs = 4];

    /// A tile's half, over half the slices.
    type Half = m![R / 64];
    type Groups8 = m![R % 64 / 8];

    // # Weights, a copy for each half
    pub(crate) type QWeightDm<C> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![{ Symbol<Groups<C>> }, Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, { Symbol<Groups<C>> }, 8],
        m![Head],
    >;
    pub(crate) type KvWeightDm<C> = Weight<
        ClQ,
        m![2, KvHeads % 4, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
        m![2, KvHeads % 4, 32],
        m![Head],
    >;
    pub(crate) type OWeightDm<C> = Weight<
        ClO<C>,
        m![2, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QWidth<C>> } / 128],
        m![{ Symbol<Hidden<C>> } % 512, { Symbol<QWidth<C>> } % 128],
        m![2, { Symbol<Hidden<C>> } % 2048 / 128, 8],
        m![{ Symbol<Hidden<C>> } % 128],
    >;

    // # Slices of a projection's output
    pub(crate) type QStoreS<C> = m![{ Half }, KvHeads % 4, { Symbol<Groups<C>> }, { Groups8 }];
    pub(crate) type KvStoreS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];
    pub(crate) type OutHiddenS<C> = m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 128, { Groups8 }];
    pub(crate) type QScaleS<C> = m![{ Half }, OutPairs, { Symbol<Groups<C>> }, { Groups8 }];
    pub(crate) type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

    // # Outputs, and the factors that scale them
    pub(crate) type QStore<C> = Rows<bf16, ClQ, QStoreS<C>, R, m![Head]>;
    pub(crate) type KvStore = Rows<bf16, ClQ, KvStoreS, R, m![Head]>;
    pub(crate) type OutHidden<C> =
        Rows<bf16, ClO<C>, OutHiddenS<C>, R, m![{ Symbol<Hidden<C>> } % 128]>;
    pub(crate) type QOutFactors<C> = OutFactors<ClRep, QScaleS<C>, m![Head]>;
    pub(crate) type KvOutFactors = OutFactors<ClRep, KvScaleS, m![Head]>;
    pub(crate) type OOutFactors<C> =
        OutFactors<ClO<C>, OutHiddenS<C>, m![{ Symbol<Hidden<C>> } % 128]>;
    pub(crate) type QNorm<C> = <C as Spec>::HeadGain<QStoreS<C>>;
    pub(crate) type KNorm<C> = <C as Spec>::HeadGain<KvStoreS>;
    pub(crate) type Turn = Rows<bf16, ClRep, m![{ Half }, 16, { Groups8 }], R, m![Head]>;
    /// A tile's scales in every slice.
    pub(crate) type Everywhere = RowScales<ClRep, m![{ Half }, 16, { Groups8 }], R>;

    // # The registers of the rows a projection multiplies
    pub(crate) type HiddenRoute<C> = Rows<
        f8e4m3,
        ClRep,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128],
    >;
    pub(crate) type HiddenTrf<C> = RowCodes<
        ClRep,
        m![{ Half }, OutPairs, { Symbol<Hidden<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<Hidden<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<Hidden<C>> } % 32],
    >;
    pub(crate) type AttendedRoute<C> = Rows<
        f8e4m3,
        ClO<C>,
        m![{ Half }, R % 64 / 8 % 4, { Symbol<QWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QWidth<C>> } % 128],
    >;
    pub(crate) type AttendedTrf<C> = RowCodes<
        ClO<C>,
        m![{ Half }, { Symbol<Hidden<C>> } % 2048 / 512, { Symbol<QWidth<C>> } / 128],
        R,
        m![R % 64 / 32, { Symbol<QWidth<C>> } % 128 / 32, R % 64 / 8 % 4, { Symbol<QWidth<C>> } % 32],
    >;

    /// The residual stream between attention and the feed-forward.
    pub(crate) type MiddleHbm<C> = HbmTensor<
        bf16,
        Chip,
        m![Tiles, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128],
    >;
}

/// Half of a full launch: a slice keeps 16 of its rows with all their features.
pub(super) mod wave {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        ClInter, ClQ, Groups, Hidden, Inter16th, Inter32nd, Inter64th, InterHalf, Intermediate,
        MlpS, Reach, Spec,
    };
    use super::wide::{R, Tiles};
    use super::*;

    axes![Wave = 2, Quarter = 4];

    // # A wave of the rows between stages, to read and to write
    pub(crate) type WaveRows<C> = m![Wave, Quarter, R, { Symbol<Hidden<C>> }];
    pub(crate) type OneWave<C> = m![Wave = 1 # Wave, Quarter, R, { Symbol<Hidden<C>> }];
    pub(crate) type OneWaveMut<C> = m![Wave = 1 #{!} Wave, Quarter, R, { Symbol<Hidden<C>> }];
    pub(crate) type WaveScales = m![Wave, Quarter, R, 1];
    pub(crate) type OneWaveScales = m![Wave = 1 # Wave, Quarter, R, 1];
    pub(crate) type OneWaveScalesMut = m![Wave = 1 #{!} Wave, Quarter, R, 1];
    /// The same of the residual stream between attention and the feed-forward.
    pub(crate) type MiddleWaves<C> =
        m![Wave, Quarter, { Symbol<Hidden<C>> } / 128, R / 8, R % 8, { Symbol<Hidden<C>> } % 128];
    pub(crate) type MiddleWave<C> = m![
        Wave = 1 # Wave,
        Quarter,
        { Symbol<Hidden<C>> } / 128,
        R / 8,
        R % 8,
        { Symbol<Hidden<C>> } % 128
    ];
    /// And of a rotation.
    pub(crate) type TurnWaves = m![Wave, Quarter, R, Head];
    pub(crate) type TurnWave = m![Wave = 1 # Wave, Quarter, R, Head];

    // # A wave's rows as their norm takes them
    type Own = m![Quarter, R % 8];
    type NormS<C> = m![R / 8, { Symbol<Hidden<C>> } / 256];
    type NormOf<C, D> =
        DmTensor<D, Chip, ClRep, NormS<C>, m![{ Own }, { Symbol<Hidden<C>> } % 256]>;
    pub(crate) type NormRows<C> = NormOf<C, bf16>;
    pub(crate) type NormCodes<C> = Scaled<
        NormOf<C, f8e4m3>,
        DmTensor<f32, Chip, ClRep, m![R / 8, 16], Own>,
        { Quantization::Fp8Channel },
    >;
    /// One scale a row, as HBM stores a wave's.
    pub(crate) type StoredScale = DmTensor<f32, Chip, ClRep, m![R / 8, 1 # 16], Own>;

    // # And as its contraction does, 16 in each slice of every group
    pub(crate) type Row16 = m![R % 16];
    pub(crate) type RowSlices = m![Quarter, R / 16];
    pub(crate) type RowS = m![8, { RowSlices }];
    pub(crate) type RowsDm<C> =
        DmTensor<f8e4m3, Chip, ClRep, RowS, m![{ Row16 }, { Symbol<Hidden<C>> }]>;
    pub(crate) type ScalesDm = DmTensor<f32, Chip, ClRep, RowS, Row16>;
    pub(crate) type RowsTrf<C> = TrfTensor<
        f8e4m3,
        Chip,
        ClRep,
        RowS,
        m![R % 8],
        m![
            R % 16 / 8,
            { Symbol<Hidden<C>> } % 128 / 32,
            { Symbol<Hidden<C>> } / 128,
            { Symbol<Hidden<C>> } % 128 % 32
        ],
    >;
    pub(crate) type ByRow = VrfTensor<f32, Chip, ClRep, RowS, Row16>;

    /// Both waves' codes and scales in HBM.
    pub(crate) struct WaveCodes<C: Spec> {
        pub(crate) codes: HbmTensor<f8e4m3, Chip, WaveRows<C>>,
        pub(crate) scales: HbmTensor<f32, Chip, WaveScales>,
    }

    impl<C: Spec> WaveCodes<C> {
        #[inline]
        pub(crate) fn new() -> Self {
            Self {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            }
        }
    }

    /// A wave's rows and their scales where the register's slices read them.
    pub(crate) struct Staged<C: Spec> {
        pub(crate) rows: RowsDm<C>,
        pub(crate) scales: ScalesDm,
    }

    impl<C: Spec> Staged<C> {
        pub(crate) fn unwritten() -> Self {
            Self {
                rows: RowsDm::<C>::new(),
                scales: ScalesDm::new(),
            }
        }
    }

    axes![Pick = 2];

    // # Weights: half a query head group's, or halves of key or value heads
    pub(crate) type QGroup<C> = m![KvHeads % 4, { Symbol<Groups<C>> } / 2];
    pub(crate) type KvGroup = m![KvHeads % 4, Head / 64];
    pub(crate) type QWeightHalf<C> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ QGroup<C> }, { Symbol<Hidden<C>> } / 128],
        m![Head, { Symbol<Hidden<C>> } % 128],
    >;
    pub(crate) type KvWeightHalves<C> = DmTensor<
        f8e4m3,
        Chip,
        ClQ,
        m![{ KvGroup }, { Symbol<Hidden<C>> } / 128],
        m![Head % 64, { Symbol<Hidden<C>> } % 128],
    >;
    /// One scale an output in every slice of its group.
    pub(crate) type QScales<C> =
        DmTensor<f32, Chip, ClQ, m![{ QGroup<C> }, 32], m![{ Symbol<Groups<C>> } % 2, Head]>;
    pub(crate) type KvScales = DmTensor<f32, Chip, ClQ, m![{ KvGroup }, 32], m![Head % 64]>;

    // # A wave's heads: as their contraction leaves them, and as a norm takes keys
    pub(crate) type QSlices<C> = m![{ QGroup<C> }, { RowSlices }];
    pub(crate) type KvSlices = m![{ KvGroup }, { RowSlices }];
    pub(crate) type Whole = m![KvHeads % 4, R % 16 / 8, { RowSlices }];
    pub(crate) type SumsOf<S, Out> = DmTensor<f32, Chip, ClQ, S, m![{ Out }, R % 16 / 8, R % 8]>;
    pub(crate) type QSums<C> = SumsOf<QSlices<C>, m![Head]>;
    pub(crate) type KvSums = SumsOf<KvSlices, m![Head % 64]>;
    pub(crate) type QHalf<C> = DmTensor<bf16, Chip, ClQ, QSlices<C>, m![{ Row16 }, Head]>;
    pub(crate) type KvHalves = DmTensor<bf16, Chip, ClQ, KvSlices, m![{ Row16 }, Head % 64]>;
    pub(crate) type KvWhole = DmTensor<bf16, Chip, ClQ, Whole, m![R % 8, Head]>;
    pub(crate) type Turn<S, L> = DmTensor<bf16, Chip, ClRep, S, m![{ L }, Head]>;
    pub(crate) type QTurn = Turn<RowS, Row16>;
    pub(crate) type KTurn = Turn<m![4, R % 16 / 8, { RowSlices }], m![R % 8]>;
    /// One scale an output beside a slice's sums.
    pub(crate) type KvByOut = VrfTensor<f32, Chip, ClRep, RowS, m![Head % 64]>;
    /// A pair of query groups' weights, its first one in front.
    pub(crate) type QWeightPairs<C> = m![
        { ClQ },
        KvHeads % 4,
        { Symbol<Groups<C>> } / 2,
        { Symbol<Hidden<C>> } / 128,
        Pick,
        Head,
        { Symbol<Hidden<C>> } % 128
    ];
    pub(crate) type QWeightPick<C> = m![{ ClQ }, KvHeads % 4, { Symbol<Groups<C>> } / 2, { Symbol<Hidden<C>> } / 128, Pick = 1 # Pick, Head, { Symbol<Hidden<C>> } % 128];
    /// Where a wave's heads lie in HBM.
    pub(crate) type QHalfRows<C> =
        m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, { Symbol<Groups<C>> } / 2, Pick, Head];
    pub(crate) type QWaveMut<C> =
        m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, { Symbol<Groups<C>> }, Head];
    pub(crate) type KvWaveMut = m![{ Symbol<Reach> } = 512 #{!} ({ Symbol<Reach> }), KvHeads, Head];
    pub(crate) type KvWaveRows = m![Quarter #{!} ({ Symbol<Reach> } / R), R, KvHeads, Head];
    pub(crate) type QHalfRow<C> = m![
        Quarter #{!} ({ Symbol<Reach> } / R),
        R,
        KvHeads,
        { Symbol<Groups<C>> } / 2,
        Pick = 1 #{!} Pick,
        Head
    ];

    // # A half of a weight, and one scale an output in every slice of its group
    pub(crate) type HalfWeight<C> = DmTensor<
        f8e4m3,
        Chip,
        ClInter<C>,
        MlpS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }), { Symbol<Hidden<C>> } % 128],
    >;
    pub(crate) type OutScales<C> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
            32
        ],
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })
        ],
    >;

    // # Outputs
    pub(crate) type OutS<C> = m![
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
        { RowSlices }
    ];
    pub(crate) type InterSums<C> = DmTensor<
        f32,
        Chip,
        ClInter<C>,
        OutS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }), R % 16 / 8, R % 8],
    >;
    /// A slice's outputs of 16 rows, in the parts the down projection's slices take.
    pub(crate) type OutRows<C, D, E> = DmTensor<D, Chip, ClInter<C>, OutS<C>, E>;
    pub(crate) type PartRows<C> =
        m![{ Row16 }, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })];
    pub(crate) type InterValues<C> = OutRows<
        C,
        bf16,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }) / ({ Symbol<Inter64th<C>> }),
            { PartRows<C> }
        ],
    >;
    pub(crate) type InParts<C, D> = OutRows<
        C,
        D,
        m![
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter64th<C>> }),
            { PartRows<C> }
        ],
    >;
    /// Each row's largest magnitude: of a slice's outputs, of a cluster's, of both clusters'.
    pub(crate) type OutMax<C> = OutRows<C, f32, Row16>;
    pub(crate) type RowMax<C, S> = DmTensor<f32, Chip, C, m![{ RowSlices }, { S }], Row16>;
    pub(crate) type GroupS<C> =
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> })];

    /// The gated product's codes, by the parts the down projection's slices take.
    pub(crate) type PartsHbm<C> = HbmTensor<
        f8e4m3,
        Chip,
        m![
            Tiles,
            { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
            R / 8,
            R % 8,
            { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
        ],
    >;
    /// The largest magnitudes on their way to every slice: by group, cluster and wave; as stored.
    pub(crate) type GroupMax<C> = RowMax<ClInter<C>, GroupS<C>>;
    pub(crate) type InterMax<C> = RowMax<ClInter<C>, m![8]>;
    pub(crate) type WaveMax = RowMax<ClRep, m![8]>;
    pub(crate) type StoredMax = RowMax<ClRep, m![1 # 8]>;
    pub(crate) type InterFactors<C> = VrfTensor<f32, Chip, ClInter<C>, OutS<C>, Row16>;
    /// The halves of a weight, one to load.
    pub(crate) type HalfOf<C> =
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> })];
    pub(crate) type WeightHalves<C> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> },
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }),
        { Symbol<Hidden<C>> } % 128
    ];
    pub(crate) type WeightHalf<C> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> } = 1 # ({ HalfOf<C> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }),
        { Symbol<Hidden<C>> } % 128
    ];
    /// A wave's codes in HBM, to write.
    pub(crate) type PartWaves<C> = m![
        Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
    ];
    pub(crate) type PartWaveMut<C> = m![
        Wave = 1 #{!} Wave,
        Quarter,
        { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> }),
        R,
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })
    ];
}
