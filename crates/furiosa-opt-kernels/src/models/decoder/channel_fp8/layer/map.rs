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
use crate::models::decoder::catalog::{Head, KvHeads};
use crate::models::decoder::serve::SCALE;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention;
use crate::ops::functional::linear::dot::Contract;
use crate::ops::functional::linear::scale::Quantize;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Main, Sub, Switch, Target, Tdma};
use crate::tensor::{
    parallel::Chip,
    quant::scaled::{Fp8Channel, Scaled},
    scalar::F32,
};

/// A tensor by DMA, to or from HBM or between slices.
pub(super) type Move<Dst> = Contramap<Dst, Tdma>;
/// A slice's own rows into its register or memory.
pub(super) type Fill<Dst> = Contramap<Dst, Direct<Sub>>;
/// A slice's own rows into its register by `Main`, idle while it fills.
pub(super) type Load<Dst> = Contramap<Dst, Direct<Main>>;
/// Rows into the register or memory of other slices.
pub(super) type Spread<Dst> = Contramap<Dst, Switch<Sub>>;
pub(super) type Project<Dst> = Contract<Dst, Direct<Main>>;
pub(super) type Codes<Dst, Scales> = Quantize<Fp8Channel, Dst, Scales>;
pub(super) type Residual<Dst, Unit> = Target<Add, Dst, Direct<Unit>>;
pub(super) type HiddenNorm<const EPSILON: usize> = RmsNorm<Hidden, EPSILON, Chip, ()>;
pub(super) type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;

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
pub(super) type Weight<C, S, E, ScaleS, Out> =
    Scaled<DmTensor<f8e4m3, Chip, C, S, E>, DmTensor<f32, Chip, C, ScaleS, Out>, Fp8Channel>;

// # Weights
type KvWeightS = m![1 # 2, KvHeads % 4, Hidden / 128];
type OutScaleS = m![Hidden % 2048 / 128, 16];
type InterScaleS<C> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    16
];
pub(super) type QWeightDm = Weight<ClQ, QS, QE, m![KvHeads % 4, Groups, 16], m![Head]>;
pub(super) type KvWeightDm =
    Weight<ClQ, KvWeightS, m![Head, Hidden % 128], m![1 # 2, KvHeads % 4, 32], m![Head]>;
pub(super) type OWeightDm = Weight<ClO, OS, OE, OutScaleS, m![Hidden % 128]>;
pub(super) type InterWeightDm<C> = Weight<
    ClInter<C>,
    MlpS<C>,
    MlpE<C>,
    InterScaleS<C>,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;
pub(super) type DownWeightDm<C> = Weight<ClDown, DownS<C>, DownE<C>, OutScaleS, m![Hidden % 128]>;

// # Rows between stages
pub(super) type QRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
pub(super) type KvRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;

// # Slices of a projection's output
pub(super) type QStoreS<R> = m![KvHeads % 4, Groups, R / 8 # 16];
pub(super) type KvStoreS<R> = m![1 # 2, KvHeads % 4, R / 8 # 32];
pub(super) type OutHiddenS<R> = m![Hidden % 2048 / 128, R / 8 # 16];
pub(super) type InterOutS<C, R> = m![
    { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter16th<C>> }),
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    R / 8 # 16
];
// The same slices, as every cluster's half of the outputs names them.
pub(super) type QScaleS<R> = m![OutGroups, Groups % 2, R / 8 # 16];
pub(super) type KvScaleS<R> = m![OutGroups, R / 8 # 32];
pub(super) type InterScalesS<C, R> = m![
    OutGroups,
    { Symbol<Intermediate<C>> } % ({ Symbol<Inter16th<C>> }) / ({ Symbol<Inter32nd<C>> }),
    R / 8 # 16
];

// # Outputs, and the factors that scale them
pub(super) type QStore<R> = Rows<bf16, ClQ, QStoreS<R>, R, m![Head]>;
pub(super) type KvStore<R> = Rows<bf16, ClQ, KvStoreS<R>, R, m![Head]>;
pub(super) type OutHidden<R> = Rows<bf16, ClO, OutHiddenS<R>, R, m![Hidden % 128]>;
pub(super) type InterOut<C, R> = Rows<
    bf16,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;
pub(super) type QOutFactors<R> = OutFactors<ClRep, QScaleS<R>, m![Head]>;
pub(super) type KvOutFactors<R> = OutFactors<ClRep, KvScaleS<R>, m![Head]>;
pub(super) type OOutFactors<R> = OutFactors<ClO, OutHiddenS<R>, m![Hidden % 128]>;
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

    pub(crate) type NormGain<R> =
        DmTensor<bf16, Chip, ClRep, m![R / 8 # 8, Hidden / 128], m![Hidden % 128]>;
    pub(crate) type QNorm<C, R> = <C as Spec>::HeadGain<QStoreS<R>>;
    pub(crate) type KNorm<C, R> = <C as Spec>::HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS<R> = m![R / 8 # 8, Hidden / 128];
    type AttendedS<R> = m![R / 8 # 8, QWidth / 128];
    pub(crate) type HiddenRows<R> = Rows<bf16, ClRep, HiddenS<R>, R, m![Hidden % 128]>;
    pub(crate) type HiddenCodes<R> = Codes<
        Rows<f8e4m3, ClRep, HiddenS<R>, R, m![Hidden % 128]>,
        RowScales<ClRep, m![R / 8 # 8, 32], R>,
    >;
    pub(crate) type AttendedRows<R> = Rows<bf16, ClO, AttendedS<R>, R, m![QWidth % 128]>;
    pub(crate) type AttendedCodes<R> = Codes<
        Rows<f8e4m3, ClO, AttendedS<R>, R, m![QWidth % 128]>,
        RowScales<ClO, m![R / 8 # 8, 32], R>,
    >;
    /// A tile's scales in every slice of a cluster.
    pub(crate) type Everywhere<C, R> = RowScales<C, m![32, R / 8 # 8], R>;

    // # Their registers
    type HiddenGroups = m![OutGroups, Hidden / 128];
    pub(crate) type HiddenRoute<R> =
        Rows<f8e4m3, ClRep, HiddenGroups, R, m![Hidden % 128 / 32, R / 8, Hidden % 32]>;
    pub(crate) type HiddenTrf<R> =
        RowCodes<ClRep, HiddenGroups, R, m![Hidden % 128 / 32, R / 8, Hidden % 32]>;
    pub(crate) type AttendedTrf<R> =
        RowCodes<ClO, OS, R, m![QWidth % 128 / 32, R / 8, QWidth % 32]>;

    // # The down projection, split between the clusters by input
    type DownInS<C> = m![
        Hidden / 512,
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter64th<C>> })
    ];
    pub(crate) type DownOutS<R> = m![Hidden / 256, R / 8 # 16];
    pub(crate) type DownWeightIn<C> = Weight<
        ClInter<C>,
        DownInS<C>,
        m![Hidden % 512, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
        m![Hidden / 256, 16],
        m![Hidden % 256],
    >;
    pub(crate) type DownOutFactors<C, R> = OutFactors<ClInter<C>, DownOutS<R>, m![Hidden % 256]>;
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
    pub(crate) type DownPart<C, R> = Rows<bf16, ClInter<C>, DownOutS<R>, R, m![Hidden % 256]>;
    pub(crate) type DownFull<R> = Rows<bf16, ClRep, DownOutS<R>, R, m![Hidden % 256]>;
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
    pub(crate) type ByOut<S> = RowFactors<ClO, S, R>;

    pub(crate) type NormGain =
        DmTensor<bf16, Chip, ClRep, m![R / 8, Hidden / 256], m![Hidden % 256]>;
    pub(crate) type QNorm<C> = <C as Spec>::HeadGain<QStoreS<R>>;
    pub(crate) type KNorm<C> = <C as Spec>::HeadGain<KvStoreS<R>>;

    // # Rows a projection multiplies
    type HiddenS = m![R / 8, Hidden / 256];
    type AttendedS = m![R / 8, QWidth / 256];
    pub(crate) type HiddenRows = Rows<bf16, ClRep, HiddenS, R, m![Hidden % 256]>;
    pub(crate) type HiddenCodes = Codes<
        Rows<f8e4m3, ClRep, HiddenS, R, m![Hidden % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    pub(crate) type AttendedRows = Rows<bf16, ClRep, AttendedS, R, m![QWidth % 256]>;
    pub(crate) type AttendedCodes = Codes<
        Rows<f8e4m3, ClRep, AttendedS, R, m![QWidth % 256]>,
        RowScales<ClRep, m![R / 8, 16], R>,
    >;
    /// A tile's scales in every slice.
    pub(crate) type Everywhere = RowScales<ClRep, m![16, R / 8], R>;

    // # Their registers
    pub(crate) type HiddenRoute =
        Rows<f8e4m3, ClRep, m![R / 8 % 8, Hidden / 128], R, m![R / 64, Hidden % 128]>;
    pub(crate) type HiddenTrf = RowCodes<
        ClRep,
        m![OutGroups, Hidden / 128],
        R,
        m![R / 64, Hidden % 128 / 32, R / 8 % 8, Hidden % 32],
    >;
    pub(crate) type AttendedRoute =
        Rows<f8e4m3, ClO, m![R / 8 % 8, QWidth / 128], R, m![R / 64, QWidth % 128]>;
    pub(crate) type AttendedTrf =
        RowCodes<ClO, OS, R, m![R / 64, QWidth % 128 / 32, R / 8 % 8, QWidth % 32]>;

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
    pub(crate) type RowScalesHbm = HbmTensor<f32, Chip, m![Capacity, 1]>;
    pub(crate) type StoredScales = RowScales<ClRep, m![R / 8, 1 # 16], R>;
    pub(crate) type DownRows<C> = DmTensor<
        f8e4m3,
        Chip,
        ClDown,
        m![4, { Symbol<Intermediate<C>> } / ({ Symbol<Inter64th<C>> })],
        m![R / 8, R % 8, { Symbol<Intermediate<C>> } % ({ Symbol<Inter64th<C>> })],
    >;
    pub(crate) type DownScales = RowScales<ClDown, m![16, R / 8], R>;
    pub(crate) type DownTrf<C> = RowCodes<ClDown, DownS<C>, R, <C as Spec>::DownRegister<R>>;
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
    pub(crate) type QWeightDm = Weight<
        ClQ,
        m![2, KvHeads % 4, Hidden / 128],
        m![Groups, Head, Hidden % 128],
        m![2, KvHeads % 4, Groups, 8],
        m![Head],
    >;
    pub(crate) type KvWeightDm = Weight<
        ClQ,
        m![2, KvHeads % 4, Hidden / 128],
        m![Head, Hidden % 128],
        m![2, KvHeads % 4, 32],
        m![Head],
    >;
    pub(crate) type OWeightDm = Weight<
        ClO,
        m![2, Hidden % 2048 / 512, QWidth / 128],
        m![Hidden % 512, QWidth % 128],
        m![2, Hidden % 2048 / 128, 8],
        m![Hidden % 128],
    >;

    // # Slices of a projection's output
    pub(crate) type QStoreS = m![{ Half }, KvHeads % 4, Groups, { Groups8 }];
    pub(crate) type KvStoreS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];
    pub(crate) type OutHiddenS = m![{ Half }, Hidden % 2048 / 128, { Groups8 }];
    pub(crate) type QScaleS = m![{ Half }, OutPairs, Groups, { Groups8 }];
    pub(crate) type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

    // # Outputs, and the factors that scale them
    pub(crate) type QStore = Rows<bf16, ClQ, QStoreS, R, m![Head]>;
    pub(crate) type KvStore = Rows<bf16, ClQ, KvStoreS, R, m![Head]>;
    pub(crate) type OutHidden = Rows<bf16, ClO, OutHiddenS, R, m![Hidden % 128]>;
    pub(crate) type QOutFactors = OutFactors<ClRep, QScaleS, m![Head]>;
    pub(crate) type KvOutFactors = OutFactors<ClRep, KvScaleS, m![Head]>;
    pub(crate) type OOutFactors = OutFactors<ClO, OutHiddenS, m![Hidden % 128]>;
    pub(crate) type QNorm<C> = <C as Spec>::HeadGain<QStoreS>;
    pub(crate) type KNorm<C> = <C as Spec>::HeadGain<KvStoreS>;
    pub(crate) type Turn = Rows<bf16, ClRep, m![{ Half }, 16, { Groups8 }], R, m![Head]>;
    /// A tile's scales in every slice.
    pub(crate) type Everywhere = RowScales<ClRep, m![{ Half }, 16, { Groups8 }], R>;

    // # The registers of the rows a projection multiplies
    pub(crate) type HiddenRoute = Rows<
        f8e4m3,
        ClRep,
        m![{ Half }, R % 64 / 8 % 4, Hidden / 128],
        R,
        m![R % 64 / 32, Hidden % 128],
    >;
    pub(crate) type HiddenTrf = RowCodes<
        ClRep,
        m![{ Half }, OutPairs, Hidden / 128],
        R,
        m![R % 64 / 32, Hidden % 128 / 32, R % 64 / 8 % 4, Hidden % 32],
    >;
    pub(crate) type AttendedRoute = Rows<
        f8e4m3,
        ClO,
        m![{ Half }, R % 64 / 8 % 4, QWidth / 128],
        R,
        m![R % 64 / 32, QWidth % 128],
    >;
    pub(crate) type AttendedTrf = RowCodes<
        ClO,
        m![{ Half }, Hidden % 2048 / 512, QWidth / 128],
        R,
        m![R % 64 / 32, QWidth % 128 / 32, R % 64 / 8 % 4, QWidth % 32],
    >;

    /// The residual stream between attention and the feed-forward.
    pub(crate) type MiddleHbm =
        HbmTensor<bf16, Chip, m![Tiles, Hidden / 128, R / 8, R % 8, Hidden % 128]>;
}

/// Half of a full launch: a slice keeps 16 of its rows with all their features.
pub(super) mod wave {
    use furiosa_opt_std::prelude::*;

    use super::super::super::{
        Capacity, ClInter, ClQ, Groups, Hidden, Inter16th, Inter32nd, Inter64th, InterHalf,
        Intermediate, MlpS, Reach,
    };
    use super::wide::{R, Tiles};
    use super::*;

    axes![Wave = 2, Quarter = 4];

    const _: () = assert!(
        Capacity::SIZE == Wave::SIZE * Quarter::SIZE * R::SIZE,
        "a full launch is two waves of four tiles"
    );

    // # A wave of the rows between stages, to read and to write
    pub(crate) type WaveRows = m![Wave, Quarter, R, Hidden];
    pub(crate) type OneWave = m![Wave = 1 # Wave, Quarter, R, Hidden];
    pub(crate) type OneWaveMut = m![Wave = 1 #{!} Wave, Quarter, R, Hidden];
    pub(crate) type WaveScales = m![Wave, Quarter, R, 1];
    pub(crate) type OneWaveScales = m![Wave = 1 # Wave, Quarter, R, 1];
    pub(crate) type OneWaveScalesMut = m![Wave = 1 #{!} Wave, Quarter, R, 1];
    /// The same of the residual stream between attention and the feed-forward.
    pub(crate) type MiddleWaves = m![Wave, Quarter, Hidden / 128, R / 8, R % 8, Hidden % 128];
    pub(crate) type MiddleWave = m![
        Wave = 1 # Wave,
        Quarter,
        Hidden / 128,
        R / 8,
        R % 8,
        Hidden % 128
    ];
    /// And of a rotation.
    pub(crate) type TurnWaves = m![Wave, Quarter, R, Head];
    pub(crate) type TurnWave = m![Wave = 1 # Wave, Quarter, R, Head];

    // # A wave's rows as their norm takes them
    type Own = m![Quarter, R % 8];
    type NormS = m![R / 8, Hidden / 256];
    type NormOf<D> = DmTensor<D, Chip, ClRep, NormS, m![{ Own }, Hidden % 256]>;
    pub(crate) type NormRows = NormOf<bf16>;
    pub(crate) type NormCodes = Quantize<
        Fp8Channel,
        NormOf<f8e4m3>,
        DmTensor<f32, Chip, ClRep, m![R / 8, 16], Own>,
        Direct<Sub>,
    >;
    /// One scale a row, as HBM stores a wave's.
    pub(crate) type StoredScale = DmTensor<f32, Chip, ClRep, m![R / 8, 1 # 16], Own>;

    // # And as its contraction does, 16 in each slice of every group
    pub(crate) type Row16 = m![R % 16];
    pub(crate) type RowSlices = m![Quarter, R / 16];
    pub(crate) type RowS = m![8, { RowSlices }];
    pub(crate) type RowsDm = DmTensor<f8e4m3, Chip, ClRep, RowS, m![{ Row16 }, Hidden]>;
    pub(crate) type ScalesDm = DmTensor<f32, Chip, ClRep, RowS, Row16>;
    pub(crate) type RowsTrf = TrfTensor<
        f8e4m3,
        Chip,
        ClRep,
        RowS,
        m![R % 8],
        m![
            R % 16 / 8,
            Hidden % 128 / 32,
            Hidden / 128,
            Hidden % 128 % 32
        ],
    >;
    pub(crate) type ByRow = VrfTensor<f32, Chip, ClRep, RowS, Row16>;

    /// Both waves' codes and scales in HBM.
    pub(crate) struct WaveCodes {
        pub(crate) codes: HbmTensor<f8e4m3, Chip, WaveRows>,
        pub(crate) scales: HbmTensor<f32, Chip, WaveScales>,
    }

    impl WaveCodes {
        #[inline]
        pub(crate) fn new() -> Self {
            Self {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            }
        }
    }

    /// A wave's rows and their scales where the register's slices read them.
    pub(crate) struct Staged {
        pub(crate) rows: RowsDm,
        pub(crate) scales: ScalesDm,
    }

    impl Staged {
        pub(crate) fn unwritten() -> Self {
            Self {
                rows: RowsDm::new(),
                scales: ScalesDm::new(),
            }
        }
    }

    axes![Pick = 2];

    // # Weights: half a query head group's, or halves of key or value heads
    pub(crate) type QGroup = m![KvHeads % 4, Groups / 2];
    pub(crate) type KvGroup = m![KvHeads % 4, Head / 64];
    pub(crate) type QWeightHalf =
        DmTensor<f8e4m3, Chip, ClQ, m![{ QGroup }, Hidden / 128], m![Head, Hidden % 128]>;
    pub(crate) type KvWeightHalves =
        DmTensor<f8e4m3, Chip, ClQ, m![{ KvGroup }, Hidden / 128], m![Head % 64, Hidden % 128]>;
    /// One scale an output in every slice of its group.
    pub(crate) type QScales = DmTensor<f32, Chip, ClQ, m![{ QGroup }, 32], m![Groups % 2, Head]>;
    pub(crate) type KvScales = DmTensor<f32, Chip, ClQ, m![{ KvGroup }, 32], m![Head % 64]>;

    // # A wave's heads: as their contraction leaves them, and as a norm takes keys
    pub(crate) type QSlices = m![{ QGroup }, { RowSlices }];
    pub(crate) type KvSlices = m![{ KvGroup }, { RowSlices }];
    pub(crate) type Whole = m![KvHeads % 4, R % 16 / 8, { RowSlices }];
    pub(crate) type SumsOf<S, Out> = DmTensor<f32, Chip, ClQ, S, m![{ Out }, R % 16 / 8, R % 8]>;
    pub(crate) type QSums = SumsOf<QSlices, m![Head]>;
    pub(crate) type KvSums = SumsOf<KvSlices, m![Head % 64]>;
    pub(crate) type QHalf = DmTensor<bf16, Chip, ClQ, QSlices, m![{ Row16 }, Head]>;
    pub(crate) type KvHalves = DmTensor<bf16, Chip, ClQ, KvSlices, m![{ Row16 }, Head % 64]>;
    pub(crate) type KvWhole = DmTensor<bf16, Chip, ClQ, Whole, m![R % 8, Head]>;
    pub(crate) type Turn<S, L> = DmTensor<bf16, Chip, ClRep, S, m![{ L }, Head]>;
    pub(crate) type QTurn = Turn<RowS, Row16>;
    pub(crate) type KTurn = Turn<m![4, R % 16 / 8, { RowSlices }], m![R % 8]>;
    /// One scale an output beside a slice's sums.
    pub(crate) type QByOut = VrfTensor<f32, Chip, ClRep, RowS, m![1, Head]>;
    pub(crate) type KvByOut = VrfTensor<f32, Chip, ClRep, RowS, m![Head % 64]>;
    /// A pair of query groups' weights, its first one in front.
    pub(crate) type QWeightPairs = m![
        { ClQ },
        KvHeads % 4,
        Groups / 2,
        Hidden / 128,
        Pick,
        Head,
        Hidden % 128
    ];
    pub(crate) type QWeightPick =
        m![{ ClQ }, KvHeads % 4, Groups / 2, Hidden / 128, Pick = 1 # Pick, Head, Hidden % 128];
    /// Where a wave's heads lie in HBM.
    pub(crate) type QHalfRows = m![Quarter #{!} (Reach / R), R, KvHeads, Groups / 2, Pick, Head];
    pub(crate) type QWaveMut = m![Reach = 512 #{!} Reach, KvHeads, Groups, Head];
    pub(crate) type KvWaveMut = m![Reach = 512 #{!} Reach, KvHeads, Head];
    pub(crate) type KvWaveRows = m![Quarter #{!} (Reach / R), R, KvHeads, Head];
    pub(crate) type QHalfRow =
        m![Quarter #{!} (Reach / R), R, KvHeads, Groups / 2, Pick = 1 #{!} Pick, Head];

    // # A half of a weight, and one scale an output in every slice of its group
    pub(crate) type HalfWeight<C> = DmTensor<
        f8e4m3,
        Chip,
        ClInter<C>,
        MlpS<C>,
        m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }), Hidden % 128],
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
    pub(crate) type InterByOut<C> = VrfTensor<
        f32,
        Chip,
        ClRep,
        RowS,
        m![1, { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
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
        Hidden % 128
    ];
    pub(crate) type WeightHalf<C> = m![
        { ClInter<C> },
        { MlpS<C> },
        { HalfOf<C> } = 1 # ({ HalfOf<C> }),
        { Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> }),
        Hidden % 128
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
