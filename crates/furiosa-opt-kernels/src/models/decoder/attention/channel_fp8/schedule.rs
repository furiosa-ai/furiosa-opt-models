//! The layer schedule over generic ops, in four row regimes.
//!
//! - Up to 32, 64 and 128 rows run as one row tile of that size; more rows run in tiles of 128.
//! - A tiled stage prepares its first two tiles, loops with the next tile's operand and the
//!   one after it in flight, then drains the last two.
//! - A [`Plan`] names the arms that trade engines or DM for time; a launch folds them to one.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    super::{DownRegister, HeadGain, head_gains, normalize_head, projections},
    Capacity, ClDown, ClInter, ClO, ClQ, DownE, DownS, EPSILON, Groups, Hidden, Inter16th,
    Inter32nd, Inter64th, InterHalf, Intermediate, KvHeads, MlpE, MlpS, OE, OS, Projections, QE,
    QS, QWidth, Reach, SCALE, Sequences, Waves, Windows,
};
use crate::Module;
use crate::models::decoder::attention::Head;
use crate::ops::{
    attention::{self, full::paged},
    index::scatter::Scatter,
    linear::{
        contract::Contract,
        scale::{Encode, Magnitude, Scale},
    },
    method::{Direct, Main, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{SwiGlu, add::Add},
    reduction::{Max, Sum},
    rotary::Rotary,
    transfer::{ClusterSwap, Transfer},
};
use crate::tensor::{
    memory::{Hbm, Layered, StackedTensor},
    parallel::Chip,
    scalar::F32,
    scaled::{Fp8Channel, Scaled},
};

axes![
    RowTile32 = 32,
    RowTile64 = 64,
    RowTile128 = 128,
    SwTiles = 8,
    OutGroups = 8,
    OutGroups4 = 4
];

/// The arms a launch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Load the next layer's query, key and value weights behind this layer's down projection,
    /// holding them in DM, rather than at the layer that reads them.
    pub prefetch_weights: bool,
    /// Split one row tile's down projection between the clusters by input, its codes kept in DM
    /// and its partial rows summed, rather than by output, its codes rejoined through HBM.
    pub split_down_input: bool,
    /// Quantize a tiled stage's next rows on `Sub` behind the contraction, rather than after it.
    pub quantize_on_sub: bool,
}

impl Plan {
    /// The arms `optimize-visa` selects from the dump of [`capture`](super::super::entry::capture).
    pub const SELECTED: Self = super::super::SELECTED;

    /// The selected arms but for `prefetch_weights`.
    pub const FLIP_PREFETCH: Self = Self {
        prefetch_weights: !Self::SELECTED.prefetch_weights,
        ..Self::SELECTED
    };

    /// The selected arms but for `split_down_input`.
    pub const FLIP_SPLIT: Self = Self {
        split_down_input: !Self::SELECTED.split_down_input,
        ..Self::SELECTED
    };

    /// The selected arms but for `quantize_on_sub`.
    pub const FLIP_QUANTIZE: Self = Self {
        quantize_on_sub: !Self::SELECTED.quantize_on_sub,
        ..Self::SELECTED
    };
}

pub type HiddenHbm = HbmTensor<bf16, Chip, m![Capacity, Hidden]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![Capacity, Head]>;
pub type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;
pub type LayerWork<'a> =
    paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, Windows, Capacity>;

type LayeredQkv<const L: usize> = Projections<Layered<L, Hbm>>;

type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;
type ClRep = m![2];

type QScS = m![KvHeads % 4, Groups, 16];
type QWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClQ, QS, QE>,
    DmTensor<f32, Chip, ClQ, QScS, m![Head]>,
    Fp8Channel,
>;
type QSP = m![2, KvHeads % 4, Hidden / 128];
type QEP = m![Groups, Head, Hidden % 128];
type QScSP = m![2, KvHeads % 4, Groups, 8];
type QWeightDmP = Scaled<
    DmTensor<f8e4m3, Chip, ClQ, QSP, QEP>,
    DmTensor<f32, Chip, ClQ, QScSP, m![Head]>,
    Fp8Channel,
>;

type KvDmS = m![1 # 2, KvHeads % 4, Hidden / 128];
type KvScS = m![1 # 2, KvHeads % 4, 32];
type KvDmSP = m![2, KvHeads % 4, Hidden / 128];
type KvScSP = m![2, KvHeads % 4, 32];
type KvWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClQ, KvDmS, m![Head, Hidden % 128]>,
    DmTensor<f32, Chip, ClQ, KvScS, m![Head]>,
    Fp8Channel,
>;
type KvWeightDmP = Scaled<
    DmTensor<f8e4m3, Chip, ClQ, KvDmSP, m![Head, Hidden % 128]>,
    DmTensor<f32, Chip, ClQ, KvScSP, m![Head]>,
    Fp8Channel,
>;

/// A head projection's weights in DM.
type Held<C, S, E, Scales> =
    Scaled<DmTensor<f8e4m3, Chip, C, S, E>, DmTensor<f32, Chip, C, Scales, m![Head]>, Fp8Channel>;
type QkvWeightDm = (QWeightDm, KvWeightDm, KvWeightDm);
type QkvWeightDmP = (QWeightDmP, KvWeightDmP, KvWeightDmP);

type OutScS = m![Hidden % 2048 / 128, 16];
type OWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClO, OS, OE>,
    DmTensor<f32, Chip, ClO, OutScS, m![Hidden % 128]>,
    Fp8Channel,
>;
type OSP = m![2, Hidden % 2048 / 512, QWidth / 128];
type OEP = m![Hidden % 512, QWidth % 128];
type OutScSP = m![2, Hidden % 2048 / 128, 8];
type OWeightDmP = Scaled<
    DmTensor<f8e4m3, Chip, ClO, OSP, OEP>,
    DmTensor<f32, Chip, ClO, OutScSP, m![Hidden % 128]>,
    Fp8Channel,
>;

type MlpScS = m![
    Intermediate % InterHalf / Inter16th,
    Intermediate % Inter16th / Inter32nd,
    16
];
type MlpWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClInter, MlpS, MlpE>,
    DmTensor<f32, Chip, ClInter, MlpScS, m![Intermediate % Inter32nd]>,
    Fp8Channel,
>;

type DownWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClDown, DownS, DownE>,
    DmTensor<f32, Chip, ClDown, OutScS, m![Hidden % 128]>,
    Fp8Channel,
>;
type DownSI = m![Hidden / 512, Intermediate % InterHalf / Inter64th];
type DownEI = m![Hidden % 512, Intermediate % Inter64th];
type DownScSI = m![Hidden / 256, 16];
type DownWeightDmI = Scaled<
    DmTensor<f8e4m3, Chip, ClInter, DownSI, DownEI>,
    DmTensor<f32, Chip, ClInter, DownScSI, m![Hidden % 256]>,
    Fp8Channel,
>;

type QRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
type KvRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;
type MidHbm = HbmTensor<
    bf16,
    Chip,
    m![
        SwTiles,
        Hidden / 128,
        RowTile128 / 8,
        RowTile128 % 8,
        Hidden % 128
    ],
>;
type SwFp8Hbm = HbmTensor<
    f8e4m3,
    Chip,
    m![
        SwTiles,
        Intermediate / Inter32nd,
        RowTile128 / 8,
        RowTile128 % 8,
        Intermediate % Inter32nd
    ],
>;
type RowScHbm = HbmTensor<f32, Chip, m![Capacity, 1]>;

pub(super) type NormGainDm =
    DmTensor<bf16, Chip, ClRep, m![RowTile128 / 8, Hidden / 256], m![Hidden % 256]>;
type QStoreS = m![KvHeads % 4, Groups, RowTile128 / 8];
type KvStoreS = m![1 # 2, KvHeads % 4, RowTile128 / 8 # 32];
type OutHiddenS = m![Hidden % 2048 / 128, RowTile128 / 8];
type DownOutS128 = m![Hidden / 256, RowTile128 / 8];
type MlpOutS = m![
    Intermediate % InterHalf / Inter16th,
    Intermediate % Inter16th / Inter32nd,
    RowTile128 / 8
];
type QScaleS = m![OutGroups, Groups % 2, RowTile128 / 8];
type KvScaleS = m![OutGroups, RowTile128 / 8 # 32];
type MlpScaleS = m![
    OutGroups,
    Intermediate % Inter16th / Inter32nd,
    RowTile128 / 8
];

type QStoreSP = m![RowTile128 / 64, KvHeads % 4, Groups, RowTile128 % 64 / 8];
type KvStoreSP = m![RowTile128 / 64, KvHeads % 4, 1 # 4, RowTile128 % 64 / 8];
type OutHiddenSP = m![RowTile128 / 64, Hidden % 2048 / 128, RowTile128 % 64 / 8];
type QScaleSP = m![RowTile128 / 64, OutGroups4, Groups, RowTile128 % 64 / 8];
type KvScaleSP = m![RowTile128 / 64, OutGroups4, 1 # 4, RowTile128 % 64 / 8];
type QNormDmP = HeadGain<QStoreSP>;
type KNormDmP = HeadGain<KvStoreSP>;
type QWScVrfP = VrfTensor<f32, Chip, ClRep, QScaleSP, m![Head]>;
type KvWScVrfP = VrfTensor<f32, Chip, ClRep, KvScaleSP, m![Head]>;
type OWScVrfP = VrfTensor<f32, Chip, ClO, OutHiddenSP, m![Hidden % 128]>;
type ActRouteDmP = DmTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![RowTile128 / 64, RowTile128 % 64 / 8 % 4, Hidden / 128],
    m![RowTile128 % 8, RowTile128 % 64 / 32, Hidden % 128],
>;
type ActTrfP = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![RowTile128 / 64, OutGroups4, Hidden / 128],
    m![RowTile128 % 8],
    m![
        RowTile128 % 64 / 32,
        Hidden % 128 / 32,
        RowTile128 % 64 / 8 % 4,
        Hidden % 32
    ],
>;
type QActScDmP =
    DmTensor<f32, Chip, ClRep, m![RowTile128 / 64, 16, RowTile128 % 64 / 8], m![RowTile128 % 8]>;
type QActScVrfP = VrfTensor<f32, Chip, ClRep, QScaleSP, m![RowTile128 % 8]>;
type KvActScVrfP = VrfTensor<f32, Chip, ClRep, KvScaleSP, m![RowTile128 % 8]>;
type QStoreDmP = DmTensor<bf16, Chip, ClQ, QStoreSP, m![RowTile128 % 8, Head]>;
type KvStoreDmP = DmTensor<bf16, Chip, ClQ, KvStoreSP, m![RowTile128 % 8, Head]>;
type RopeCoeffDmP = DmTensor<
    bf16,
    Chip,
    ClRep,
    m![RowTile128 / 64, 16, RowTile128 % 64 / 8],
    m![RowTile128 % 8, Head],
>;
type ORouteDmP = DmTensor<
    f8e4m3,
    Chip,
    ClO,
    m![RowTile128 / 64, RowTile128 % 64 / 8 % 4, QWidth / 128],
    m![RowTile128 % 8, RowTile128 % 64 / 32, QWidth % 128],
>;
type OTrfP = TrfTensor<
    f8e4m3,
    Chip,
    ClO,
    m![RowTile128 / 64, Hidden % 2048 / 512, QWidth / 128],
    m![RowTile128 % 8],
    m![
        RowTile128 % 64 / 32,
        QWidth % 128 / 32,
        RowTile128 % 64 / 8 % 4,
        QWidth % 32
    ],
>;
type OActScRepDmP =
    DmTensor<f32, Chip, ClRep, m![RowTile128 / 64, 16, RowTile128 % 64 / 8], m![RowTile128 % 8]>;
type OActScVrfP = VrfTensor<f32, Chip, ClO, OutHiddenSP, m![RowTile128 % 8]>;
type OutHiddenDmP = DmTensor<bf16, Chip, ClO, OutHiddenSP, m![RowTile128 % 8, Hidden % 128]>;

type QNormDm = HeadGain<QStoreS>;
type KNormDm = HeadGain<KvStoreS>;
type QWScVrf = VrfTensor<f32, Chip, ClRep, QScaleS, m![Head]>;
type KvWScVrf = VrfTensor<f32, Chip, ClRep, KvScaleS, m![Head]>;
type OWScVrf = VrfTensor<f32, Chip, ClO, OutHiddenS, m![Hidden % 128]>;
type MlpWScVrf = VrfTensor<f32, Chip, ClRep, MlpScaleS, m![Intermediate % Inter32nd]>;
type DownWScVrf = VrfTensor<f32, Chip, ClDown, OutHiddenS, m![Hidden % 128]>;
type DownWScVrfI = VrfTensor<f32, Chip, ClInter, DownOutS128, m![Hidden % 256]>;

type ActInS = m![RowTile128 / 8, Hidden / 256];
pub(super) type ActInDm = DmTensor<bf16, Chip, ClRep, ActInS, m![RowTile128 % 8, Hidden % 256]>;
type ActScDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type ActScVrf = VrfTensor<f32, Chip, ClRep, ActInS, m![RowTile128 % 8]>;
type ActCodesDm = DmTensor<f8e4m3, Chip, ClRep, ActInS, m![RowTile128 % 8, Hidden % 256]>;
type ActRouteDm = DmTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![RowTile128 / 8 % 8, Hidden / 128],
    m![RowTile128 % 8, RowTile128 / 64, Hidden % 128],
>;
type ActTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![OutGroups, Hidden / 128],
    m![RowTile128 % 8],
    m![
        RowTile128 / 64,
        Hidden % 128 / 32,
        RowTile128 / 8 % 8,
        Hidden % 32
    ],
>;
type QActScDm = DmTensor<f32, Chip, ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type QActScVrf = VrfTensor<f32, Chip, ClRep, QScaleS, m![RowTile128 % 8]>;
type KvActScVrf = VrfTensor<f32, Chip, ClRep, KvScaleS, m![RowTile128 % 8]>;
type QStoreDm = DmTensor<bf16, Chip, ClQ, QStoreS, m![RowTile128 % 8, Head]>;
type KvStoreDm = DmTensor<bf16, Chip, ClQ, KvStoreS, m![RowTile128 % 8, Head]>;

type OInS = m![RowTile128 / 8, QWidth / 256];
type OInDm = DmTensor<bf16, Chip, ClRep, OInS, m![RowTile128 % 8, QWidth % 256]>;
type OScDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type OScVrf = VrfTensor<f32, Chip, ClRep, OInS, m![RowTile128 % 8]>;
type OCodesDm = DmTensor<f8e4m3, Chip, ClRep, OInS, m![RowTile128 % 8, QWidth % 256]>;
type ORouteDm = DmTensor<
    f8e4m3,
    Chip,
    ClO,
    m![RowTile128 / 8 % 8, QWidth / 128],
    m![RowTile128 % 8, RowTile128 / 64, QWidth % 128],
>;
type OTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClO,
    OS,
    m![RowTile128 % 8],
    m![
        RowTile128 / 64,
        QWidth % 128 / 32,
        RowTile128 / 8 % 8,
        QWidth % 32
    ],
>;
type OActScRepDm = DmTensor<f32, Chip, ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type OActScVrf = VrfTensor<f32, Chip, ClO, OutHiddenS, m![RowTile128 % 8]>;
type OutHiddenDm = DmTensor<bf16, Chip, ClO, OutHiddenS, m![RowTile128 % 8, Hidden % 128]>;

type MlpActScDm = DmTensor<f32, Chip, ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type MlpActScVrf = VrfTensor<f32, Chip, ClRep, MlpScaleS, m![RowTile128 % 8]>;
type MlpOutDm =
    DmTensor<bf16, Chip, ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % Inter32nd]>;
type DAmaxLocDm = DmTensor<f32, Chip, ClInter, MlpOutS, m![RowTile128 % 8]>;
type DAmaxTrDm = DmTensor<
    f32,
    Chip,
    ClInter,
    m![RowTile128 / 8, Intermediate % InterHalf / Inter32nd],
    m![RowTile128 % 8],
>;
type DAmaxClDm = DmTensor<f32, Chip, ClInter, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type DAmaxRepDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type DScWriteDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 1 # 16], m![RowTile128 % 8]>;
type DScDm = DmTensor<f32, Chip, ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type DScEncVrf = VrfTensor<f32, Chip, ClInter, MlpOutS, m![RowTile128 % 8]>;
type DCodesDm =
    DmTensor<f8e4m3, Chip, ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % Inter32nd]>;
type DLoadCodesDm = DmTensor<
    f8e4m3,
    Chip,
    ClDown,
    m![4, Intermediate / Inter64th],
    m![RowTile128 / 8, RowTile128 % 8, Intermediate % Inter64th],
>;
type DTrf = TrfTensor<f8e4m3, Chip, ClDown, DownS, m![RowTile128 % 8], DownRegister<RowTile128>>;
type DActScDm = DmTensor<f32, Chip, ClDown, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type DActScVrf = VrfTensor<f32, Chip, ClDown, OutHiddenS, m![RowTile128 % 8]>;

type DRoute128I = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile128 / 8 % 8, Intermediate % InterHalf / Inter64th],
    m![RowTile128 % 8, RowTile128 / 64, Intermediate % Inter64th],
>;
type DTrf128I = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile128 % 8],
    m![
        RowTile128 / 64,
        Intermediate % Inter64th / 32,
        RowTile128 / 8 % 8,
        Intermediate % 32
    ],
>;
type DActScVrf128I = VrfTensor<f32, Chip, ClInter, DownOutS128, m![RowTile128 % 8]>;
type DownPart128 = DmTensor<bf16, Chip, ClInter, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;
type DownFull128 = DmTensor<bf16, Chip, ClRep, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;

type NormGain32 =
    DmTensor<bf16, Chip, ClRep, m![RowTile32 / 8 # 8, Hidden / 128], m![Hidden % 128]>;
type QStoreS32 = m![KvHeads % 4, Groups, RowTile32 / 8 # 16];
type KvStoreS32 = m![1 # 2, KvHeads % 4, RowTile32 / 8 # 32];
type OutHiddenS32 = m![Hidden % 2048 / 128, RowTile32 / 8 # 16];
type DownOutS32 = m![Hidden / 256, RowTile32 / 8 # 16];
type MlpOutS32 = m![Intermediate % InterHalf / Inter16th, Intermediate % Inter16th / Inter32nd, RowTile32 / 8 # 16];
type QScaleS32 = m![OutGroups, Groups % 2, RowTile32 / 8 # 16];
type KvScaleS32 = m![OutGroups, RowTile32 / 8 # 32];
type MlpScaleS32 = m![OutGroups, Intermediate % Inter16th / Inter32nd, RowTile32 / 8 # 16];

type QNorm32 = HeadGain<QStoreS32>;
type KNorm32 = HeadGain<KvStoreS32>;
type QWSc32 = VrfTensor<f32, Chip, ClRep, QScaleS32, m![Head]>;
type KvWSc32 = VrfTensor<f32, Chip, ClRep, KvScaleS32, m![Head]>;
type OWSc32 = VrfTensor<f32, Chip, ClO, OutHiddenS32, m![Hidden % 128]>;
type MlpWSc32 = VrfTensor<f32, Chip, ClRep, MlpScaleS32, m![Intermediate % Inter32nd]>;
type DownWSc32I = VrfTensor<f32, Chip, ClInter, DownOutS32, m![Hidden % 256]>;

type ActInS32 = m![RowTile32 / 8 # 8, Hidden / 128];
type ActIn32 = DmTensor<bf16, Chip, ClRep, ActInS32, m![RowTile32 % 8, Hidden % 128]>;
type ActSc32 = DmTensor<f32, Chip, ClRep, m![RowTile32 / 8 # 8, 32], m![RowTile32 % 8]>;
type ActScVrf32 = VrfTensor<f32, Chip, ClRep, ActInS32, m![RowTile32 % 8]>;
type ActCodes32 = DmTensor<f8e4m3, Chip, ClRep, ActInS32, m![RowTile32 % 8, Hidden % 128]>;
type ActTrf32 = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![OutGroups, Hidden / 128],
    m![RowTile32 % 8],
    m![Hidden % 128 / 32, RowTile32 / 8, Hidden % 32],
>;
type QActScDm32 = DmTensor<f32, Chip, ClRep, m![32, RowTile32 / 8 # 8], m![RowTile32 % 8]>;
type QActScVrf32 = VrfTensor<f32, Chip, ClRep, QScaleS32, m![RowTile32 % 8]>;
type KvActScVrf32 = VrfTensor<f32, Chip, ClRep, KvScaleS32, m![RowTile32 % 8]>;
type QStore32 = DmTensor<bf16, Chip, ClQ, QStoreS32, m![RowTile32 % 8, Head]>;
type KvStore32 = DmTensor<bf16, Chip, ClQ, KvStoreS32, m![RowTile32 % 8, Head]>;

type OInS32 = m![RowTile32 / 8 # 8, QWidth / 128];
type OIn32 = DmTensor<bf16, Chip, ClO, OInS32, m![RowTile32 % 8, QWidth % 128]>;
type OSc32 = DmTensor<f32, Chip, ClO, m![RowTile32 / 8 # 8, 32], m![RowTile32 % 8]>;
type OScVrf32 = VrfTensor<f32, Chip, ClO, OInS32, m![RowTile32 % 8]>;
type OCodes32 = DmTensor<f8e4m3, Chip, ClO, OInS32, m![RowTile32 % 8, QWidth % 128]>;
type OTrf32 = TrfTensor<
    f8e4m3,
    Chip,
    ClO,
    OS,
    m![RowTile32 % 8],
    m![QWidth % 128 / 32, RowTile32 / 8, QWidth % 32],
>;
type OActScDm32 = DmTensor<f32, Chip, ClO, m![32, RowTile32 / 8 # 8], m![RowTile32 % 8]>;
type OActScVrf32 = VrfTensor<f32, Chip, ClO, OutHiddenS32, m![RowTile32 % 8]>;
type OutHidden32 = DmTensor<bf16, Chip, ClO, OutHiddenS32, m![RowTile32 % 8, Hidden % 128]>;

type MlpActScDm32 = DmTensor<f32, Chip, ClRep, m![32, RowTile32 / 8 # 8], m![RowTile32 % 8]>;
type MlpActScVrf32 = VrfTensor<f32, Chip, ClRep, MlpScaleS32, m![RowTile32 % 8]>;
type MlpOut32 =
    DmTensor<bf16, Chip, ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % Inter32nd]>;
type DAmaxLoc32 = DmTensor<f32, Chip, ClInter, MlpOutS32, m![RowTile32 % 8]>;
type DAmaxTr32 = DmTensor<
    f32,
    Chip,
    ClInter,
    m![RowTile32 / 8 # 16, Intermediate % InterHalf / Inter32nd],
    m![RowTile32 % 8],
>;
type DAmaxCl32 = DmTensor<f32, Chip, ClInter, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
type DAmaxRep32 = DmTensor<f32, Chip, ClRep, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
type DScDm32 = DmTensor<f32, Chip, ClRep, m![16, RowTile32 / 8 # 16], m![RowTile32 % 8]>;
type DScEncVrf32 = VrfTensor<f32, Chip, ClInter, MlpOutS32, m![RowTile32 % 8]>;
type DCodes32 =
    DmTensor<f8e4m3, Chip, ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % Inter32nd]>;
type DRoute32I = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile32 / 8 # 8, Intermediate % InterHalf / Inter64th],
    m![RowTile32 % 8, Intermediate % Inter64th],
>;
type DTrf32I = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile32 % 8],
    m![
        Intermediate % Inter64th / 32,
        RowTile32 / 8,
        Intermediate % 32
    ],
>;
type DActScVrf32I = VrfTensor<f32, Chip, ClInter, DownOutS32, m![RowTile32 % 8]>;
type DownPart32 = DmTensor<bf16, Chip, ClInter, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;
type DownFull32 = DmTensor<bf16, Chip, ClRep, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;

type NormGain64 = DmTensor<bf16, Chip, ClRep, m![RowTile64 / 8, Hidden / 128], m![Hidden % 128]>;
type QStoreS64 = m![KvHeads % 4, Groups, RowTile64 / 8 # 16];
type KvStoreS64 = m![1 # 2, KvHeads % 4, RowTile64 / 8 # 32];
type OutHiddenS64 = m![Hidden % 2048 / 128, RowTile64 / 8 # 16];
type DownOutS64 = m![Hidden / 256, RowTile64 / 8 # 16];
type MlpOutS64 = m![Intermediate % InterHalf / Inter16th, Intermediate % Inter16th / Inter32nd, RowTile64 / 8 # 16];
type QScaleS64 = m![OutGroups, Groups % 2, RowTile64 / 8 # 16];
type KvScaleS64 = m![OutGroups, RowTile64 / 8 # 32];
type MlpScaleS64 = m![OutGroups, Intermediate % Inter16th / Inter32nd, RowTile64 / 8 # 16];

type QNorm64 = HeadGain<QStoreS64>;
type KNorm64 = HeadGain<KvStoreS64>;
type QWSc64 = VrfTensor<f32, Chip, ClRep, QScaleS64, m![Head]>;
type KvWSc64 = VrfTensor<f32, Chip, ClRep, KvScaleS64, m![Head]>;
type OWSc64 = VrfTensor<f32, Chip, ClO, OutHiddenS64, m![Hidden % 128]>;
type MlpWSc64 = VrfTensor<f32, Chip, ClRep, MlpScaleS64, m![Intermediate % Inter32nd]>;
type DownWSc64I = VrfTensor<f32, Chip, ClInter, DownOutS64, m![Hidden % 256]>;

type ActInS64 = m![RowTile64 / 8, Hidden / 128];
type ActIn64 = DmTensor<bf16, Chip, ClRep, ActInS64, m![RowTile64 % 8, Hidden % 128]>;
type ActSc64 = DmTensor<f32, Chip, ClRep, m![RowTile64 / 8, 32], m![RowTile64 % 8]>;
type ActScVrf64 = VrfTensor<f32, Chip, ClRep, ActInS64, m![RowTile64 % 8]>;
type ActCodes64 = DmTensor<f8e4m3, Chip, ClRep, ActInS64, m![RowTile64 % 8, Hidden % 128]>;
type ActTrf64 = TrfTensor<
    f8e4m3,
    Chip,
    ClRep,
    m![OutGroups, Hidden / 128],
    m![RowTile64 % 8],
    m![Hidden % 128 / 32, RowTile64 / 8, Hidden % 32],
>;
type QActScDm64 = DmTensor<f32, Chip, ClRep, m![32, RowTile64 / 8], m![RowTile64 % 8]>;
type QActScVrf64 = VrfTensor<f32, Chip, ClRep, QScaleS64, m![RowTile64 % 8]>;
type KvActScVrf64 = VrfTensor<f32, Chip, ClRep, KvScaleS64, m![RowTile64 % 8]>;
type QStore64 = DmTensor<bf16, Chip, ClQ, QStoreS64, m![RowTile64 % 8, Head]>;
type KvStore64 = DmTensor<bf16, Chip, ClQ, KvStoreS64, m![RowTile64 % 8, Head]>;

type OInS64 = m![RowTile64 / 8, QWidth / 128];
type OIn64 = DmTensor<bf16, Chip, ClO, OInS64, m![RowTile64 % 8, QWidth % 128]>;
type OSc64 = DmTensor<f32, Chip, ClO, m![RowTile64 / 8, 32], m![RowTile64 % 8]>;
type OScVrf64 = VrfTensor<f32, Chip, ClO, OInS64, m![RowTile64 % 8]>;
type OCodes64 = DmTensor<f8e4m3, Chip, ClO, OInS64, m![RowTile64 % 8, QWidth % 128]>;
type OTrf64 = TrfTensor<
    f8e4m3,
    Chip,
    ClO,
    OS,
    m![RowTile64 % 8],
    m![QWidth % 128 / 32, RowTile64 / 8, QWidth % 32],
>;
type OActScDm64 = DmTensor<f32, Chip, ClO, m![32, RowTile64 / 8], m![RowTile64 % 8]>;
type OActScVrf64 = VrfTensor<f32, Chip, ClO, OutHiddenS64, m![RowTile64 % 8]>;
type OutHidden64 = DmTensor<bf16, Chip, ClO, OutHiddenS64, m![RowTile64 % 8, Hidden % 128]>;

type MlpActScDm64 = DmTensor<f32, Chip, ClRep, m![32, RowTile64 / 8], m![RowTile64 % 8]>;
type MlpActScVrf64 = VrfTensor<f32, Chip, ClRep, MlpScaleS64, m![RowTile64 % 8]>;
type MlpOut64 =
    DmTensor<bf16, Chip, ClInter, MlpOutS64, m![RowTile64 % 8, Intermediate % Inter32nd]>;
type DAmaxLoc64 = DmTensor<f32, Chip, ClInter, MlpOutS64, m![RowTile64 % 8]>;
type DAmaxTr64 = DmTensor<
    f32,
    Chip,
    ClInter,
    m![RowTile64 / 8 # 16, Intermediate % InterHalf / Inter32nd],
    m![RowTile64 % 8],
>;
type DAmaxCl64 = DmTensor<f32, Chip, ClInter, m![RowTile64 / 8 # 16, 16], m![RowTile64 % 8]>;
type DAmaxRep64 = DmTensor<f32, Chip, ClRep, m![RowTile64 / 8 # 16, 16], m![RowTile64 % 8]>;
type DScDm64 = DmTensor<f32, Chip, ClRep, m![16, RowTile64 / 8 # 16], m![RowTile64 % 8]>;
type DScEncVrf64 = VrfTensor<f32, Chip, ClInter, MlpOutS64, m![RowTile64 % 8]>;
type DCodes64 =
    DmTensor<f8e4m3, Chip, ClInter, MlpOutS64, m![RowTile64 % 8, Intermediate % Inter32nd]>;
type DRoute64I = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile64 / 8, Intermediate % InterHalf / Inter64th],
    m![RowTile64 % 8, Intermediate % Inter64th],
>;
type DTrf64I = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile64 % 8],
    m![
        Intermediate % Inter64th / 32,
        RowTile64 / 8,
        Intermediate % 32
    ],
>;
type DActScVrf64I = VrfTensor<f32, Chip, ClInter, DownOutS64, m![RowTile64 % 8]>;
type DownPart64 = DmTensor<bf16, Chip, ClInter, DownOutS64, m![RowTile64 % 8, Hidden % 256]>;
type DownFull64 = DmTensor<bf16, Chip, ClRep, DownOutS64, m![RowTile64 % 8, Hidden % 256]>;

fn load_scaled<CE, SE, DstC, DstS, const L: usize>(
    device: &mut Device,
    weight: &Scaled<
        StackedTensor<f8e4m3, Chip, CE, L>,
        StackedTensor<f32, Chip, SE, L>,
        Fp8Channel,
    >,
    layer: usize,
) -> Scaled<DstC, DstS, Fp8Channel>
where
    CE: M + 'static,
    SE: M + 'static,
    Transfer<DstC, Tdma>: for<'a> Module<&'a HbmTensor<f8e4m3, Chip, CE>, Output = DstC>,
    Transfer<DstS, Tdma>: for<'a> Module<&'a HbmTensor<f32, Chip, SE>, Output = DstS>,
{
    let (codes, scales) = (weight.codes.layer(layer), weight.scales.layer(layer));
    Transfer::<Scaled<DstC, DstS, Fp8Channel>, Tdma>::new().forward(device, (&codes, &scales))
}

/// Weight storage left unwritten, as the arm or layer that names it never reads it.
fn unloaded<C: M, S: M, E: M, ScS: M, ScE: M>()
-> Scaled<DmTensor<f8e4m3, Chip, C, S, E>, DmTensor<f32, Chip, C, ScS, ScE>, Fp8Channel> {
    Scaled::new(DmTensor::new(), DmTensor::new())
}

/// A layer's query, key and value weights.
fn load_qkv<QC, QS, KC, KS, const L: usize>(
    device: &mut Device,
    weights: &LayeredQkv<L>,
    layer: usize,
) -> (
    Scaled<QC, QS, Fp8Channel>,
    Scaled<KC, KS, Fp8Channel>,
    Scaled<KC, KS, Fp8Channel>,
)
where
    Transfer<QC, Tdma>: for<'a> Module<&'a HbmTensor<f8e4m3, Chip, super::QCodes>, Output = QC>,
    Transfer<QS, Tdma>:
        for<'a> Module<&'a HbmTensor<f32, Chip, m![KvHeads, Groups, Head]>, Output = QS>,
    Transfer<KC, Tdma>: for<'a> Module<&'a HbmTensor<f8e4m3, Chip, super::KvCodes>, Output = KC>,
    Transfer<KS, Tdma>: for<'a> Module<&'a HbmTensor<f32, Chip, m![KvHeads, Head]>, Output = KS>,
{
    (
        load_scaled(device, &weights.query.0, layer),
        load_scaled(device, &weights.key.0, layer),
        load_scaled(device, &weights.value.0, layer),
    )
}

/// The weights `layer` finds loaded: left unwritten past the last layer, and where `plan` loads
/// them at the layer itself.
fn load_next<C: M, QS: M, QE: M, QSS: M, KS: M, KE: M, KSS: M, const L: usize>(
    device: &mut Device,
    weights: &LayeredQkv<L>,
    layer: usize,
    plan: Plan,
) -> (
    Held<C, QS, QE, QSS>,
    Held<C, KS, KE, KSS>,
    Held<C, KS, KE, KSS>,
)
where
    Transfer<DmTensor<f8e4m3, Chip, C, QS, QE>, Tdma>: for<'a> Module<
            &'a HbmTensor<f8e4m3, Chip, super::QCodes>,
            Output = DmTensor<f8e4m3, Chip, C, QS, QE>,
        >,
    Transfer<DmTensor<f32, Chip, C, QSS, m![Head]>, Tdma>: for<'a> Module<
            &'a HbmTensor<f32, Chip, m![KvHeads, Groups, Head]>,
            Output = DmTensor<f32, Chip, C, QSS, m![Head]>,
        >,
    Transfer<DmTensor<f8e4m3, Chip, C, KS, KE>, Tdma>: for<'a> Module<
            &'a HbmTensor<f8e4m3, Chip, super::KvCodes>,
            Output = DmTensor<f8e4m3, Chip, C, KS, KE>,
        >,
    Transfer<DmTensor<f32, Chip, C, KSS, m![Head]>, Tdma>: for<'a> Module<
            &'a HbmTensor<f32, Chip, m![KvHeads, Head]>,
            Output = DmTensor<f32, Chip, C, KSS, m![Head]>,
        >,
{
    if plan.prefetch_weights {
        if layer < L {
            load_qkv(device, weights, layer)
        } else {
            (unloaded(), unloaded(), unloaded())
        }
    } else {
        (unloaded(), unloaded(), unloaded())
    }
}

/// A row tile's scales and codes, on `Sub` or on the contraction's own engine.
fn quantize(device: &mut Device, rows: &ActInDm, on_sub: bool) -> (ActScDm, ActCodesDm) {
    if on_sub {
        let scale = Scale::<Fp8Channel, ActScDm, Direct<Sub>>::new().forward(device, rows);
        let by = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &scale);
        let codes =
            Encode::<Fp8Channel, ActCodesDm, Direct<Sub>>::new().forward(device, (rows, &by));
        (scale, codes)
    } else {
        let scale = Scale::<Fp8Channel, ActScDm>::new().forward(device, rows);
        let by = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &scale);
        let codes = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (rows, &by));
        (scale, codes)
    }
}

fn load_norm<W, Dst, const L: usize>(
    device: &mut Device,
    norm: &super::Norm<W, Layered<L, Hbm>>,
    layer: usize,
) -> Dst
where
    W: AxisName,
    Transfer<Dst, Tdma>: for<'a> Module<&'a HbmTensor<bf16, Chip, m![W]>, Output = Dst>,
{
    let gain = norm.weight.tensor.layer(layer);
    Transfer::<Dst, Tdma>::new().forward(device, &gain)
}

fn swiglu_quant(device: &mut Device, g: &MlpOutDm, u: &MlpOutDm) -> (DCodesDm, DScWriteDm) {
    let sw = SwiGlu.forward(device, (g, u));
    let da_loc = Magnitude::<Intermediate, DAmaxLocDm>::new().forward(device, &sw);
    let da_tr = Transfer::<DAmaxTrDm, Switch<Sub>>::new().forward(device, &da_loc);
    let da_cl = Max::<Intermediate, DAmaxClDm>::new().forward(device, &da_tr);
    let da_peer = Transfer::<DAmaxClDm, ClusterSwap>::new().forward(device, &da_cl);
    let da = Max::<Intermediate, DAmaxRepDm>::new().forward(device, (&da_cl, &da_peer));
    let dsc_tr = Scale::<Fp8Channel, DAmaxRepDm>::new().forward(device, &da);
    let dsc_dm = Transfer::<DScDm, Switch<Sub>>::new().forward(device, &dsc_tr);
    let dsc_v = Transfer::<DScEncVrf, Direct<Sub>>::new().forward(device, &dsc_dm);
    let dc = Encode::<Fp8Channel, DCodesDm>::new().forward(device, (&sw, &dsc_v));
    let dsc_w = Transfer::<DScWriteDm, Switch<Sub>>::new().forward(device, &dsc_tr);
    (dc, dsc_w)
}

#[allow(clippy::too_many_arguments)]
fn run_small<const L: usize>(
    device: &mut Device,
    stack: &super::Layer<Layered<L, Hbm>>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    let qkv = projections::<L>(&stack.self_attn.qkv.projection);
    let t = 0;
    let mut ahead: QkvWeightDm = load_next(device, qkv, 0, plan);
    for l in 0..L {
        let (w_q, w_k, w_v) = if plan.prefetch_weights {
            ahead
        } else {
            drop(ahead);
            load_qkv(device, qkv, l)
        };
        let q_init = QRowsHbm::new();
        let k_init = KvRowsHbm::new();
        let v_init = KvRowsHbm::new();

        let x = Transfer::<ActIn32, Tdma>::new().forward(device, (&x_hbm, t));
        let res0 = Transfer::<OutHidden32, Tdma>::new().forward(device, (&x_hbm, t));
        let w_n: NormGain32 = load_norm(device, &stack.input_layernorm, l);
        let (w_nq, w_nk): (QNorm32, KNorm32) =
            head_gains::<_, _, L>(device, &stack.self_attn.qkv.projection, l);
        let w_o: OWeightDm = load_scaled(device, &stack.self_attn.output.0, l);
        let w_nm: NormGain32 = load_norm(device, &stack.post_attention_layernorm, l);

        let xn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &w_n));
        let xsc = Scale::<Fp8Channel, ActSc32>::new().forward(device, &xn);
        let xsc_v = Transfer::<ActScVrf32, Direct<Sub>>::new().forward(device, &xsc);
        let xc = Encode::<Fp8Channel, ActCodes32>::new().forward(device, (&xn, &xsc_v));
        let xtrf = Transfer::<ActTrf32, Switch<Sub>>::new().forward(device, &xc);
        let q_asc_dm = Transfer::<QActScDm32, Switch<Sub>>::new().forward(device, &xsc);
        let q_asc = Transfer::<QActScVrf32, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let q_wsc = Transfer::<QWSc32, Direct<Sub>>::new().forward(device, &w_q);
        let kv_asc = Transfer::<KvActScVrf32, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let k_wsc = Transfer::<KvWSc32, Direct<Sub>>::new().forward(device, &w_k);
        let v_wsc = Transfer::<KvWSc32, Direct<Sub>>::new().forward(device, &w_v);
        let q = Contract::<QStore32, Direct<Main>>::new()
            .forward(device, (&xtrf, &q_asc, &w_q, &q_wsc));
        let k = Contract::<KvStore32, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_k, &k_wsc));
        let v = Contract::<KvStore32, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_v, &v_wsc));
        let qn = normalize_head(device, q, &w_nq);
        let qr = Rotary::<Head, Head>::new().forward(device, (&qn, rot_low, rot_high, t));
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_init, t, &qr));
        let kn = normalize_head(device, k, &w_nk);
        let kr = Rotary::<Head, Head>::new().forward(device, (&kn, rot_low, rot_high, t));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_init, t, &kr));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_init, t, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let att = PagedAttn::default().forward(device, (&cache, (&q_all, &k_all, &v_all), work, l));

        let a = Transfer::<OIn32, Tdma>::new().forward(device, (&att, t));
        let w_gate: MlpWeightDm = load_scaled(device, &stack.mlp.gate_proj, l);
        let osc = Scale::<Fp8Channel, OSc32>::new().forward(device, &a);
        let osc_v = Transfer::<OScVrf32, Direct<Sub>>::new().forward(device, &osc);
        let oc = Encode::<Fp8Channel, OCodes32>::new().forward(device, (&a, &osc_v));
        let otrf = Transfer::<OTrf32, Switch<Sub>>::new().forward(device, &oc);
        let o_asc_dm = Transfer::<OActScDm32, Switch<Sub>>::new().forward(device, &osc);
        let o_asc = Transfer::<OActScVrf32, Direct<Sub>>::new().forward(device, &o_asc_dm);
        let o_wsc = Transfer::<OWSc32, Direct<Sub>>::new().forward(device, &w_o);
        let o = Contract::<OutHidden32, Direct<Main>>::new()
            .forward(device, (&otrf, &o_asc, &w_o, &o_wsc));
        let sum0 = Target::<Add, OutHidden32, Direct<Sub>>::default().forward(device, (&res0, &o));
        let m = Transfer::<ActIn32, Tdma>::new().forward(device, &sum0);
        let w_up: MlpWeightDm = load_scaled(device, &stack.mlp.up_proj, l);
        let w_down: DownWeightDmI = load_scaled(device, &stack.mlp.down_proj, l);
        let mn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &w_nm));
        let msc = Scale::<Fp8Channel, ActSc32>::new().forward(device, &mn);
        let msc_v = Transfer::<ActScVrf32, Direct<Sub>>::new().forward(device, &msc);
        let mc = Encode::<Fp8Channel, ActCodes32>::new().forward(device, (&mn, &msc_v));
        let mtrf = Transfer::<ActTrf32, Switch<Sub>>::new().forward(device, &mc);
        let g_asc_dm = Transfer::<MlpActScDm32, Switch<Sub>>::new().forward(device, &msc);
        let g_asc = Transfer::<MlpActScVrf32, Direct<Sub>>::new().forward(device, &g_asc_dm);
        let g_wsc = Transfer::<MlpWSc32, Direct<Sub>>::new().forward(device, &w_gate);
        let g = Contract::<MlpOut32, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_gate, &g_wsc));
        let u_wsc = Transfer::<MlpWSc32, Direct<Sub>>::new().forward(device, &w_up);
        let u = Contract::<MlpOut32, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_up, &u_wsc));
        let sw = SwiGlu.forward(device, (&g, &u));

        let da_loc = Magnitude::<Intermediate, DAmaxLoc32>::new().forward(device, &sw);
        let da_tr = Transfer::<DAmaxTr32, Switch<Sub>>::new().forward(device, &da_loc);
        let da_cl = Max::<Intermediate, DAmaxCl32>::new().forward(device, &da_tr);
        let da_peer = Transfer::<DAmaxCl32, ClusterSwap>::new().forward(device, &da_cl);
        let da = Max::<Intermediate, DAmaxRep32>::new().forward(device, (&da_cl, &da_peer));
        let dsc_tr = Scale::<Fp8Channel, DAmaxRep32>::new().forward(device, &da);
        let dsc_dm = Transfer::<DScDm32, Switch<Sub>>::new().forward(device, &dsc_tr);
        let dsc_v = Transfer::<DScEncVrf32, Direct<Sub>>::new().forward(device, &dsc_dm);
        let dc = Encode::<Fp8Channel, DCodes32>::new().forward(device, (&sw, &dsc_v));
        let dr = Transfer::<DRoute32I, Tdma>::new().forward(device, &dc);
        ahead = load_next(device, qkv, l + 1, plan);
        let d_trf = Transfer::<DTrf32I, Switch<Sub>>::new().forward(device, &dr);
        let d_asc = Transfer::<DActScVrf32I, Direct<Sub>>::new().forward(device, &dsc_dm);
        let d_wsc = Transfer::<DownWSc32I, Direct<Sub>>::new().forward(device, &w_down);
        let d_part = Contract::<DownPart32, Direct<Main>>::new()
            .forward(device, (&d_trf, &d_asc, &w_down, &d_wsc));
        let d_peer = Transfer::<DownPart32, ClusterSwap>::new().forward(device, &d_part);
        let d_full = Sum::<Intermediate, DownFull32, Direct<Main>>::new()
            .forward(device, (&d_part, &d_peer));
        let d = Transfer::<OutHidden32, Tdma>::new().forward(device, &d_full);
        let sum1 = Target::<Add, OutHidden32, Direct<Sub>>::default().forward(device, (&sum0, &d));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum1));
    }
    x_hbm
}

#[allow(clippy::too_many_arguments)]
fn run_half<const L: usize>(
    device: &mut Device,
    stack: &super::Layer<Layered<L, Hbm>>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    let qkv = projections::<L>(&stack.self_attn.qkv.projection);
    let t = 0;
    let mut ahead: QkvWeightDm = load_next(device, qkv, 0, plan);
    for l in 0..L {
        let (w_q, w_k, w_v) = if plan.prefetch_weights {
            ahead
        } else {
            drop(ahead);
            load_qkv(device, qkv, l)
        };
        let q_init = QRowsHbm::new();
        let k_init = KvRowsHbm::new();
        let v_init = KvRowsHbm::new();

        let x = Transfer::<ActIn64, Tdma>::new().forward(device, (&x_hbm, t));
        let res0 = Transfer::<OutHidden64, Tdma>::new().forward(device, (&x_hbm, t));
        let w_n: NormGain64 = load_norm(device, &stack.input_layernorm, l);
        let (w_nq, w_nk): (QNorm64, KNorm64) =
            head_gains::<_, _, L>(device, &stack.self_attn.qkv.projection, l);
        let w_o: OWeightDm = load_scaled(device, &stack.self_attn.output.0, l);
        let w_nm: NormGain64 = load_norm(device, &stack.post_attention_layernorm, l);

        let xn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &w_n));
        let xsc = Scale::<Fp8Channel, ActSc64>::new().forward(device, &xn);
        let xsc_v = Transfer::<ActScVrf64, Direct<Sub>>::new().forward(device, &xsc);
        let xc = Encode::<Fp8Channel, ActCodes64>::new().forward(device, (&xn, &xsc_v));
        let xtrf = Transfer::<ActTrf64, Switch<Sub>>::new().forward(device, &xc);
        let q_asc_dm = Transfer::<QActScDm64, Switch<Sub>>::new().forward(device, &xsc);
        let q_asc = Transfer::<QActScVrf64, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let q_wsc = Transfer::<QWSc64, Direct<Sub>>::new().forward(device, &w_q);
        let kv_asc = Transfer::<KvActScVrf64, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let k_wsc = Transfer::<KvWSc64, Direct<Sub>>::new().forward(device, &w_k);
        let v_wsc = Transfer::<KvWSc64, Direct<Sub>>::new().forward(device, &w_v);
        let q = Contract::<QStore64, Direct<Main>>::new()
            .forward(device, (&xtrf, &q_asc, &w_q, &q_wsc));
        let k = Contract::<KvStore64, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_k, &k_wsc));
        let v = Contract::<KvStore64, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_v, &v_wsc));
        let qn = normalize_head(device, q, &w_nq);
        let qr = Rotary::<Head, Head>::new().forward(device, (&qn, rot_low, rot_high, t));
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_init, t, &qr));
        let kn = normalize_head(device, k, &w_nk);
        let kr = Rotary::<Head, Head>::new().forward(device, (&kn, rot_low, rot_high, t));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_init, t, &kr));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_init, t, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let att = PagedAttn::default().forward(device, (&cache, (&q_all, &k_all, &v_all), work, l));

        let a = Transfer::<OIn64, Tdma>::new().forward(device, (&att, t));
        let w_gate: MlpWeightDm = load_scaled(device, &stack.mlp.gate_proj, l);
        let osc = Scale::<Fp8Channel, OSc64>::new().forward(device, &a);
        let osc_v = Transfer::<OScVrf64, Direct<Sub>>::new().forward(device, &osc);
        let oc = Encode::<Fp8Channel, OCodes64>::new().forward(device, (&a, &osc_v));
        let otrf = Transfer::<OTrf64, Switch<Sub>>::new().forward(device, &oc);
        let o_asc_dm = Transfer::<OActScDm64, Switch<Sub>>::new().forward(device, &osc);
        let o_asc = Transfer::<OActScVrf64, Direct<Sub>>::new().forward(device, &o_asc_dm);
        let o_wsc = Transfer::<OWSc64, Direct<Sub>>::new().forward(device, &w_o);
        let o = Contract::<OutHidden64, Direct<Main>>::new()
            .forward(device, (&otrf, &o_asc, &w_o, &o_wsc));
        let sum0 = Target::<Add, OutHidden64, Direct<Sub>>::default().forward(device, (&res0, &o));
        let m = Transfer::<ActIn64, Tdma>::new().forward(device, &sum0);
        let w_up: MlpWeightDm = load_scaled(device, &stack.mlp.up_proj, l);
        let w_down: DownWeightDmI = load_scaled(device, &stack.mlp.down_proj, l);
        let mn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &w_nm));
        let msc = Scale::<Fp8Channel, ActSc64>::new().forward(device, &mn);
        let msc_v = Transfer::<ActScVrf64, Direct<Sub>>::new().forward(device, &msc);
        let mc = Encode::<Fp8Channel, ActCodes64>::new().forward(device, (&mn, &msc_v));
        let mtrf = Transfer::<ActTrf64, Switch<Sub>>::new().forward(device, &mc);
        let g_asc_dm = Transfer::<MlpActScDm64, Switch<Sub>>::new().forward(device, &msc);
        let g_asc = Transfer::<MlpActScVrf64, Direct<Sub>>::new().forward(device, &g_asc_dm);
        let g_wsc = Transfer::<MlpWSc64, Direct<Sub>>::new().forward(device, &w_gate);
        let g = Contract::<MlpOut64, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_gate, &g_wsc));
        let u_wsc = Transfer::<MlpWSc64, Direct<Sub>>::new().forward(device, &w_up);
        let u = Contract::<MlpOut64, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_up, &u_wsc));
        let sw = SwiGlu.forward(device, (&g, &u));

        let da_loc = Magnitude::<Intermediate, DAmaxLoc64>::new().forward(device, &sw);
        let da_tr = Transfer::<DAmaxTr64, Switch<Sub>>::new().forward(device, &da_loc);
        let da_cl = Max::<Intermediate, DAmaxCl64>::new().forward(device, &da_tr);
        let da_peer = Transfer::<DAmaxCl64, ClusterSwap>::new().forward(device, &da_cl);
        let da = Max::<Intermediate, DAmaxRep64>::new().forward(device, (&da_cl, &da_peer));
        let dsc_tr = Scale::<Fp8Channel, DAmaxRep64>::new().forward(device, &da);
        let dsc_dm = Transfer::<DScDm64, Switch<Sub>>::new().forward(device, &dsc_tr);
        let dsc_v = Transfer::<DScEncVrf64, Direct<Sub>>::new().forward(device, &dsc_dm);
        let dc = Encode::<Fp8Channel, DCodes64>::new().forward(device, (&sw, &dsc_v));
        let dr = Transfer::<DRoute64I, Tdma>::new().forward(device, &dc);
        ahead = load_next(device, qkv, l + 1, plan);
        let d_trf = Transfer::<DTrf64I, Switch<Sub>>::new().forward(device, &dr);
        let d_asc = Transfer::<DActScVrf64I, Direct<Sub>>::new().forward(device, &dsc_dm);
        let d_wsc = Transfer::<DownWSc64I, Direct<Sub>>::new().forward(device, &w_down);
        let d_part = Contract::<DownPart64, Direct<Main>>::new()
            .forward(device, (&d_trf, &d_asc, &w_down, &d_wsc));
        let d_peer = Transfer::<DownPart64, ClusterSwap>::new().forward(device, &d_part);
        let d_full = Sum::<Intermediate, DownFull64, Direct<Main>>::new()
            .forward(device, (&d_part, &d_peer));
        let d = Transfer::<OutHidden64, Tdma>::new().forward(device, &d_full);
        let sum1 = Target::<Add, OutHidden64, Direct<Sub>>::default().forward(device, (&sum0, &d));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum1));
    }
    x_hbm
}

#[allow(clippy::too_many_arguments)]
fn run_medium<const L: usize>(
    device: &mut Device,
    stack: &super::Layer<Layered<L, Hbm>>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    let qkv = projections::<L>(&stack.self_attn.qkv.projection);
    let t = 0;
    let mut ahead: QkvWeightDm = load_next(device, qkv, 0, plan);
    for l in 0..L {
        let (w_q, w_k, w_v) = if plan.prefetch_weights {
            ahead
        } else {
            drop(ahead);
            load_qkv(device, qkv, l)
        };
        let q_init = QRowsHbm::new();
        let k_init = KvRowsHbm::new();
        let v_init = KvRowsHbm::new();

        let x = Transfer::<ActInDm, Tdma>::new().forward(device, (&x_hbm, t));
        let res0 = Transfer::<OutHiddenDm, Tdma>::new().forward(device, (&x_hbm, t));
        let w_n: NormGainDm = load_norm(device, &stack.input_layernorm, l);
        let (w_nq, w_nk): (QNormDm, KNormDm) =
            head_gains::<_, _, L>(device, &stack.self_attn.qkv.projection, l);

        let xn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x, &w_n));
        let xsc = Scale::<Fp8Channel, ActScDm>::new().forward(device, &xn);
        let xsc_v = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &xsc);
        let xc = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&xn, &xsc_v));
        let xr = Transfer::<ActRouteDm, Tdma>::new().forward(device, &xc);
        let w_o: OWeightDm = load_scaled(device, &stack.self_attn.output.0, l);
        let w_nm: NormGainDm = load_norm(device, &stack.post_attention_layernorm, l);
        let xtrf = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &xr);
        let q_asc_dm = Transfer::<QActScDm, Switch<Sub>>::new().forward(device, &xsc);
        let q_asc = Transfer::<QActScVrf, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let q_wsc = Transfer::<QWScVrf, Direct<Sub>>::new().forward(device, &w_q);
        let kv_asc = Transfer::<KvActScVrf, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let k_wsc = Transfer::<KvWScVrf, Direct<Sub>>::new().forward(device, &w_k);
        let v_wsc = Transfer::<KvWScVrf, Direct<Sub>>::new().forward(device, &w_v);
        let q = Contract::<QStoreDm, Direct<Main>>::new()
            .forward(device, (&xtrf, &q_asc, &w_q, &q_wsc));
        let k = Contract::<KvStoreDm, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_k, &k_wsc));
        let v = Contract::<KvStoreDm, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc, &w_v, &v_wsc));
        let qn = normalize_head(device, q, &w_nq);
        let qr = Rotary::<Head, Head>::new().forward(device, (&qn, rot_low, rot_high, t));
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_init, t, &qr));
        let kn = normalize_head(device, k, &w_nk);
        let kr = Rotary::<Head, Head>::new().forward(device, (&kn, rot_low, rot_high, t));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_init, t, &kr));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_init, t, &v));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let att = PagedAttn::default().forward(device, (&cache, (&q_all, &k_all, &v_all), work, l));

        let a = Transfer::<OInDm, Tdma>::new().forward(device, (&att, t));
        let osc = Scale::<Fp8Channel, OScDm>::new().forward(device, &a);
        let osc_v = Transfer::<OScVrf, Direct<Sub>>::new().forward(device, &osc);
        let oc = Encode::<Fp8Channel, OCodesDm>::new().forward(device, (&a, &osc_v));
        let or = Transfer::<ORouteDm, Tdma>::new().forward(device, &oc);
        let w_gate: MlpWeightDm = load_scaled(device, &stack.mlp.gate_proj, l);
        let otrf = Transfer::<OTrf, Switch<Sub>>::new().forward(device, &or);
        let o_asc_dm = Transfer::<OActScRepDm, Switch<Sub>>::new().forward(device, &osc);
        let o_asc = Transfer::<OActScVrf, Direct<Sub>>::new().forward(device, &o_asc_dm);
        let o_wsc = Transfer::<OWScVrf, Direct<Sub>>::new().forward(device, &w_o);
        let o = Contract::<OutHiddenDm, Direct<Main>>::new()
            .forward(device, (&otrf, &o_asc, &w_o, &o_wsc));
        let sum0 = Target::<Add, OutHiddenDm, Direct<Sub>>::default().forward(device, (&res0, &o));
        let m = Transfer::<ActInDm, Tdma>::new().forward(device, &sum0);
        let mn = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m, &w_nm));
        let msc = Scale::<Fp8Channel, ActScDm>::new().forward(device, &mn);
        let msc_v = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &msc);
        let mc = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&mn, &msc_v));
        let mr = Transfer::<ActRouteDm, Tdma>::new().forward(device, &mc);
        let w_up: MlpWeightDm = load_scaled(device, &stack.mlp.up_proj, l);
        let w_down: DownWeightDmI = if plan.split_down_input {
            load_scaled(device, &stack.mlp.down_proj, l)
        } else {
            unloaded()
        };
        let w_down_output: DownWeightDm = if plan.split_down_input {
            unloaded()
        } else {
            load_scaled(device, &stack.mlp.down_proj, l)
        };
        let mtrf = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &mr);
        let g_asc_dm = Transfer::<MlpActScDm, Switch<Sub>>::new().forward(device, &msc);
        let g_asc = Transfer::<MlpActScVrf, Direct<Sub>>::new().forward(device, &g_asc_dm);
        let g_wsc = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_gate);
        let g = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_gate, &g_wsc));
        let u_wsc = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_up);
        let u = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc, &w_up, &u_wsc));
        let sw = SwiGlu.forward(device, (&g, &u));

        let da_loc = Magnitude::<Intermediate, DAmaxLocDm>::new().forward(device, &sw);
        let da_tr = Transfer::<DAmaxTrDm, Switch<Sub>>::new().forward(device, &da_loc);
        let da_cl = Max::<Intermediate, DAmaxClDm>::new().forward(device, &da_tr);
        let da_peer = Transfer::<DAmaxClDm, ClusterSwap>::new().forward(device, &da_cl);
        let da = Max::<Intermediate, DAmaxRepDm>::new().forward(device, (&da_cl, &da_peer));
        let dsc_tr = Scale::<Fp8Channel, DAmaxRepDm>::new().forward(device, &da);
        let dsc_dm = Transfer::<DScDm, Switch<Sub>>::new().forward(device, &dsc_tr);
        let dsc_v = Transfer::<DScEncVrf, Direct<Sub>>::new().forward(device, &dsc_dm);
        let dc = Encode::<Fp8Channel, DCodesDm>::new().forward(device, (&sw, &dsc_v));
        let (d, next) = if plan.split_down_input {
            let dr = Transfer::<DRoute128I, Tdma>::new().forward(device, &dc);
            let next = load_next(device, qkv, l + 1, plan);
            let d_trf = Transfer::<DTrf128I, Switch<Sub>>::new().forward(device, &dr);
            let d_asc = Transfer::<DActScVrf128I, Direct<Sub>>::new().forward(device, &dsc_dm);
            let d_wsc = Transfer::<DownWScVrfI, Direct<Sub>>::new().forward(device, &w_down);
            let d_part = Contract::<DownPart128, Direct<Main>>::new()
                .forward(device, (&d_trf, &d_asc, &w_down, &d_wsc));
            let d_peer = Transfer::<DownPart128, ClusterSwap>::new().forward(device, &d_part);
            let d_full = Sum::<Intermediate, DownFull128, Direct<Main>>::new()
                .forward(device, (&d_part, &d_peer));
            let d = Transfer::<OutHiddenDm, Tdma>::new().forward(device, &d_full);
            (d, next)
        } else {
            let dsc_w = Transfer::<DScWriteDm, Switch<Sub>>::new().forward(device, &dsc_tr);
            let codes =
                Transfer::<SwFp8Hbm, Tdma>::new().forward(device, (SwFp8Hbm::new(), t, &dc));
            let scale =
                Transfer::<RowScHbm, Tdma>::new().forward(device, (RowScHbm::new(), t, &dsc_w));
            let d_in = Transfer::<DLoadCodesDm, Tdma>::new().forward(device, (&codes, t));
            let d_asc_dm = Transfer::<DActScDm, Tdma>::new().forward(device, (&scale, t));
            let next = load_next(device, qkv, l + 1, plan);
            let d_trf = Transfer::<DTrf, Direct<Sub>>::new().forward(device, &d_in);
            let d_asc = Transfer::<DActScVrf, Direct<Sub>>::new().forward(device, &d_asc_dm);
            let d_wsc = Transfer::<DownWScVrf, Direct<Sub>>::new().forward(device, &w_down_output);
            let d = Contract::<OutHiddenDm, Direct<Main>>::new()
                .forward(device, (&d_trf, &d_asc, &w_down_output, &d_wsc));
            (d, next)
        };
        ahead = next;
        let sum1 = Target::<Add, OutHiddenDm, Direct<Sub>>::default().forward(device, (&sum0, &d));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum1));
    }
    x_hbm
}

#[allow(clippy::too_many_arguments)]
fn run_prefill<const L: usize>(
    device: &mut Device,
    rows: usize,
    stack: &super::Layer<Layered<L, Hbm>>,
    mut x_hbm: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    mut cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    let qkv = projections::<L>(&stack.self_attn.qkv.projection);
    let tiles = rows.div_ceil(RowTile128::SIZE);
    let te = tiles - 1;
    let te_prev = tiles - 2;
    let mut ahead: QkvWeightDmP = load_next(device, qkv, 0, plan);
    for l in 0..L {
        let (w_q, w_k, w_v) = if plan.prefetch_weights {
            ahead
        } else {
            drop(ahead);
            load_qkv(device, qkv, l)
        };
        let mut q_hbm = QRowsHbm::new();
        let mut k_hbm = KvRowsHbm::new();
        let mut v_hbm = KvRowsHbm::new();
        let mut mid_hbm = MidHbm::new();
        let mut ch_hbm = SwFp8Hbm::new();
        let mut sh_hbm = RowScHbm::new();

        let w_n: NormGainDm = load_norm(device, &stack.input_layernorm, l);
        let (w_nq, w_nk): (QNormDmP, KNormDmP) =
            head_gains::<_, _, L>(device, &stack.self_attn.qkv.projection, l);
        let x0 = Transfer::<ActInDm, Tdma>::new().forward(device, (&x_hbm, 0));
        let xn0 = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x0, &w_n));
        let xsc0 = Scale::<Fp8Channel, ActScDm>::new().forward(device, &xn0);
        let xsc_v0 = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &xsc0);
        let xc0 = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&xn0, &xsc_v0));
        let xr0 = Transfer::<ActRouteDmP, Tdma>::new().forward(device, &xc0);
        let x1 = Transfer::<ActInDm, Tdma>::new().forward(device, (&x_hbm, 1));
        let xn1 = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x1, &w_n));
        let mut xsc_next = Scale::<Fp8Channel, ActScDm>::new().forward(device, &xn1);
        let xsc_v1 = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &xsc_next);
        let xc1 = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&xn1, &xsc_v1));
        let mut xr_next = Transfer::<ActRouteDmP, Tdma>::new().forward(device, &xc1);
        let mut xtrf = Transfer::<ActTrfP, Switch<Sub>>::new().forward(device, &xr0);
        let mut q_asc_dm = Transfer::<QActScDmP, Switch<Sub>>::new().forward(device, &xsc0);

        for t in 0..te_prev {
            let q_asc = Transfer::<QActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_dm);
            let q_wsc = Transfer::<QWScVrfP, Direct<Sub>>::new().forward(device, &w_q);
            let kv_asc = Transfer::<KvActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_dm);
            let k_wsc = Transfer::<KvWScVrfP, Direct<Sub>>::new().forward(device, &w_k);
            let v_wsc = Transfer::<KvWScVrfP, Direct<Sub>>::new().forward(device, &w_v);
            let x_n2 = Transfer::<ActInDm, Tdma>::new().forward(device, (&x_hbm, t + 2));
            let r_lo = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_low, t));
            let r_hi = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_high, t));
            let q = Contract::<QStoreDmP, Direct<Main>>::new()
                .forward(device, (&xtrf, &q_asc, &w_q, &q_wsc));
            let xtrf_n = Transfer::<ActTrfP, Switch<Sub>>::new().forward(device, &xr_next);
            let k = Contract::<KvStoreDmP, Direct<Main>>::new()
                .forward(device, (&xtrf, &kv_asc, &w_k, &k_wsc));
            let v = Contract::<KvStoreDmP, Direct<Main>>::new()
                .forward(device, (&xtrf, &kv_asc, &w_v, &v_wsc));
            v_hbm = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_hbm, t, &v));
            let q_asc_n = Transfer::<QActScDmP, Switch<Sub>>::new().forward(device, &xsc_next);
            let xn_n2 =
                RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&x_n2, &w_n));
            let (xsc_n2, xc_n2) = quantize(device, &xn_n2, plan.quantize_on_sub);
            let xr_n2 = Transfer::<ActRouteDmP, Tdma>::new().forward(device, &xc_n2);
            let qn = normalize_head(device, q, &w_nq);
            let qr = Rotary::<Head, Head>::new().forward(device, (&qn, &r_lo, &r_hi));
            q_hbm = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_hbm, t, &qr));
            let kn = normalize_head(device, k, &w_nk);
            let kr = Rotary::<Head, Head>::new().forward(device, (&kn, &r_lo, &r_hi));
            k_hbm = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_hbm, t, &kr));
            (xtrf, q_asc_dm, xr_next, xsc_next) = (xtrf_n, q_asc_n, xr_n2, xsc_n2);
        }
        let q_asc_pv = Transfer::<QActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let q_wsc = Transfer::<QWScVrfP, Direct<Sub>>::new().forward(device, &w_q);
        let kv_asc_pv = Transfer::<KvActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_dm);
        let k_wsc = Transfer::<KvWScVrfP, Direct<Sub>>::new().forward(device, &w_k);
        let v_wsc = Transfer::<KvWScVrfP, Direct<Sub>>::new().forward(device, &w_v);
        let r_lo_p = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_low, te_prev));
        let r_hi_p = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_high, te_prev));
        let q_p = Contract::<QStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf, &q_asc_pv, &w_q, &q_wsc));
        let xtrf_e = Transfer::<ActTrfP, Switch<Sub>>::new().forward(device, &xr_next);
        let k_p = Contract::<KvStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc_pv, &w_k, &k_wsc));
        let v_p = Contract::<KvStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf, &kv_asc_pv, &w_v, &v_wsc));
        let q_asc_e = Transfer::<QActScDmP, Switch<Sub>>::new().forward(device, &xsc_next);
        let v_hbm_p = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_hbm, te_prev, &v_p));
        let r_lo_e = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_low, te));
        let r_hi_e = Transfer::<RopeCoeffDmP, Tdma>::new().forward(device, (rot_high, te));
        let qn_p = normalize_head(device, q_p, &w_nq);
        let qr_p = Rotary::<Head, Head>::new().forward(device, (&qn_p, &r_lo_p, &r_hi_p));
        let q_hbm_p = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_hbm, te_prev, &qr_p));
        let kn_p = normalize_head(device, k_p, &w_nk);
        let kr_p = Rotary::<Head, Head>::new().forward(device, (&kn_p, &r_lo_p, &r_hi_p));
        let k_hbm_p = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_hbm, te_prev, &kr_p));

        let w_o: OWeightDmP = load_scaled(device, &stack.self_attn.output.0, l);
        let w_nm: NormGainDm = load_norm(device, &stack.post_attention_layernorm, l);
        let q_asc_ev = Transfer::<QActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_e);
        let kv_asc_ev = Transfer::<KvActScVrfP, Direct<Sub>>::new().forward(device, &q_asc_e);
        let q_e = Contract::<QStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf_e, &q_asc_ev, &w_q, &q_wsc));
        let k_e = Contract::<KvStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf_e, &kv_asc_ev, &w_k, &k_wsc));
        let v_e = Contract::<KvStoreDmP, Direct<Main>>::new()
            .forward(device, (&xtrf_e, &kv_asc_ev, &w_v, &v_wsc));
        let qn_e = normalize_head(device, q_e, &w_nq);
        let qr_e = Rotary::<Head, Head>::new().forward(device, (&qn_e, &r_lo_e, &r_hi_e));
        let kn_e = normalize_head(device, k_e, &w_nk);
        let kr_e = Rotary::<Head, Head>::new().forward(device, (&kn_e, &r_lo_e, &r_hi_e));
        let v_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (v_hbm_p, te, &v_e));
        let q_all = Transfer::<QRowsHbm, Tdma>::new().forward(device, (q_hbm_p, te, &qr_e));
        let k_all = Transfer::<KvRowsHbm, Tdma>::new().forward(device, (k_hbm_p, te, &kr_e));

        cache = Scatter.forward(device, (cache, (&k_all, &v_all), work, l));
        let att = PagedAttn::default().forward(device, (&cache, (&q_all, &k_all, &v_all), work, l));

        let a0 = Transfer::<OInDm, Tdma>::new().forward(device, (&att, 0));
        let osc0 = Scale::<Fp8Channel, OScDm>::new().forward(device, &a0);
        let osc_v0 = Transfer::<OScVrf, Direct<Sub>>::new().forward(device, &osc0);
        let oc0 = Encode::<Fp8Channel, OCodesDm>::new().forward(device, (&a0, &osc_v0));
        let or0 = Transfer::<ORouteDmP, Tdma>::new().forward(device, &oc0);
        let a1 = Transfer::<OInDm, Tdma>::new().forward(device, (&att, 1));
        let mut osc_next = Scale::<Fp8Channel, OScDm>::new().forward(device, &a1);
        let osc_v1 = Transfer::<OScVrf, Direct<Sub>>::new().forward(device, &osc_next);
        let oc1 = Encode::<Fp8Channel, OCodesDm>::new().forward(device, (&a1, &osc_v1));
        let mut or_next = Transfer::<ORouteDmP, Tdma>::new().forward(device, &oc1);
        let mut otrf = Transfer::<OTrfP, Switch<Sub>>::new().forward(device, &or0);
        let mut o_asc_dm = Transfer::<OActScRepDmP, Switch<Sub>>::new().forward(device, &osc0);

        for t in 0..te_prev {
            let o_asc = Transfer::<OActScVrfP, Direct<Sub>>::new().forward(device, &o_asc_dm);
            let o_wsc = Transfer::<OWScVrfP, Direct<Sub>>::new().forward(device, &w_o);
            let res = Transfer::<OutHiddenDmP, Tdma>::new().forward(device, (&x_hbm, t));
            let a_n2 = Transfer::<OInDm, Tdma>::new().forward(device, (&att, t + 2));
            let otrf_n = Transfer::<OTrfP, Switch<Sub>>::new().forward(device, &or_next);
            let o = Contract::<OutHiddenDmP, Direct<Main>>::new()
                .forward(device, (&otrf, &o_asc, &w_o, &o_wsc));
            let o_asc_n = Transfer::<OActScRepDmP, Switch<Sub>>::new().forward(device, &osc_next);
            let osc_n2 = Scale::<Fp8Channel, OScDm>::new().forward(device, &a_n2);
            let osc_vn2 = Transfer::<OScVrf, Direct<Sub>>::new().forward(device, &osc_n2);
            let oc_n2 = Encode::<Fp8Channel, OCodesDm>::new().forward(device, (&a_n2, &osc_vn2));
            let or_n2 = Transfer::<ORouteDmP, Tdma>::new().forward(device, &oc_n2);
            let sum =
                Target::<Add, OutHiddenDmP, Direct<Main>>::default().forward(device, (&res, &o));
            mid_hbm = Transfer::<MidHbm, Tdma>::new().forward(device, (mid_hbm, t, &sum));
            (otrf, o_asc_dm, or_next, osc_next) = (otrf_n, o_asc_n, or_n2, osc_n2);
        }
        let m0 = Transfer::<ActInDm, Tdma>::new().forward(device, (&mid_hbm, 0));
        let m1 = Transfer::<ActInDm, Tdma>::new().forward(device, (&mid_hbm, 1));
        let res_p = Transfer::<OutHiddenDmP, Tdma>::new().forward(device, (&x_hbm, te_prev));
        let res_e = Transfer::<OutHiddenDmP, Tdma>::new().forward(device, (&x_hbm, te));
        let mn0 = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m0, &w_nm));
        let msc0 = Scale::<Fp8Channel, ActScDm>::new().forward(device, &mn0);
        let msc_v0 = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &msc0);
        let mc0 = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&mn0, &msc_v0));
        let mr0 = Transfer::<ActRouteDm, Tdma>::new().forward(device, &mc0);
        let mn1 = RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m1, &w_nm));
        let mut msc_next = Scale::<Fp8Channel, ActScDm>::new().forward(device, &mn1);
        let msc_v1 = Transfer::<ActScVrf, Direct<Sub>>::new().forward(device, &msc_next);
        let mc1 = Encode::<Fp8Channel, ActCodesDm>::new().forward(device, (&mn1, &msc_v1));
        let mut mr_next = Transfer::<ActRouteDm, Tdma>::new().forward(device, &mc1);
        let o_asc_pv = Transfer::<OActScVrfP, Direct<Sub>>::new().forward(device, &o_asc_dm);
        let o_wsc = Transfer::<OWScVrfP, Direct<Sub>>::new().forward(device, &w_o);
        let w_gate: MlpWeightDm = load_scaled(device, &stack.mlp.gate_proj, l);
        let otrf_e = Transfer::<OTrfP, Switch<Sub>>::new().forward(device, &or_next);
        let o_p = Contract::<OutHiddenDmP, Direct<Main>>::new()
            .forward(device, (&otrf, &o_asc_pv, &w_o, &o_wsc));
        let o_asc_e = Transfer::<OActScRepDmP, Switch<Sub>>::new().forward(device, &osc_next);
        let sum_p =
            Target::<Add, OutHiddenDmP, Direct<Main>>::default().forward(device, (&res_p, &o_p));
        let mid_hbm_p = Transfer::<MidHbm, Tdma>::new().forward(device, (mid_hbm, te_prev, &sum_p));
        let o_asc_ev = Transfer::<OActScVrfP, Direct<Sub>>::new().forward(device, &o_asc_e);
        let o_e = Contract::<OutHiddenDmP, Direct<Main>>::new()
            .forward(device, (&otrf_e, &o_asc_ev, &w_o, &o_wsc));
        let mut mtrf = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &mr0);
        let mut g_asc_dm = Transfer::<MlpActScDm, Switch<Sub>>::new().forward(device, &msc0);
        let sum_e =
            Target::<Add, OutHiddenDmP, Direct<Main>>::default().forward(device, (&res_e, &o_e));
        let mid_all = Transfer::<MidHbm, Tdma>::new().forward(device, (mid_hbm_p, te, &sum_e));
        let w_up: MlpWeightDm = load_scaled(device, &stack.mlp.up_proj, l);

        for t in 0..te_prev {
            let g_asc = Transfer::<MlpActScVrf, Direct<Sub>>::new().forward(device, &g_asc_dm);
            let g_wsc = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_gate);
            let m_n2 = Transfer::<ActInDm, Tdma>::new().forward(device, (&mid_all, t + 2));
            let g = Contract::<MlpOutDm, Direct<Main>>::new()
                .forward(device, (&mtrf, &g_asc, &w_gate, &g_wsc));
            let mtrf_n = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &mr_next);
            let mn_n2 =
                RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()).forward(device, (&m_n2, &w_nm));
            let u_wsc = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_up);
            let u = Contract::<MlpOutDm, Direct<Main>>::new()
                .forward(device, (&mtrf, &g_asc, &w_up, &u_wsc));
            let g_asc_n = Transfer::<MlpActScDm, Switch<Sub>>::new().forward(device, &msc_next);
            let (msc_n2, mc_n2) = quantize(device, &mn_n2, plan.quantize_on_sub);
            let mr_n2 = Transfer::<ActRouteDm, Tdma>::new().forward(device, &mc_n2);
            let sw = SwiGlu.forward(device, (&g, &u));
            let da_loc = Magnitude::<Intermediate, DAmaxLocDm>::new().forward(device, &sw);
            let da_tr = Transfer::<DAmaxTrDm, Switch<Sub>>::new().forward(device, &da_loc);
            let da_cl = Max::<Intermediate, DAmaxClDm>::new().forward(device, &da_tr);
            let da_peer = Transfer::<DAmaxClDm, ClusterSwap>::new().forward(device, &da_cl);
            let da = Max::<Intermediate, DAmaxRepDm>::new().forward(device, (&da_cl, &da_peer));
            let dsc_tr = Scale::<Fp8Channel, DAmaxRepDm>::new().forward(device, &da);
            let dsc_dm = Transfer::<DScDm, Switch<Sub>>::new().forward(device, &dsc_tr);
            let dsc_v = Transfer::<DScEncVrf, Direct<Sub>>::new().forward(device, &dsc_dm);
            let dc = Encode::<Fp8Channel, DCodesDm>::new().forward(device, (&sw, &dsc_v));
            let dsc_w = Transfer::<DScWriteDm, Switch<Sub>>::new().forward(device, &dsc_tr);
            ch_hbm = Transfer::<SwFp8Hbm, Tdma>::new().forward(device, (ch_hbm, t, &dc));
            sh_hbm = Transfer::<RowScHbm, Tdma>::new().forward(device, (sh_hbm, t, &dsc_w));
            (mtrf, g_asc_dm, mr_next, msc_next) = (mtrf_n, g_asc_n, mr_n2, msc_n2);
        }
        let w_down: DownWeightDm = load_scaled(device, &stack.mlp.down_proj, l);
        let g_asc_pv = Transfer::<MlpActScVrf, Direct<Sub>>::new().forward(device, &g_asc_dm);
        let g_wsc_p = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_gate);
        let g_p = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc_pv, &w_gate, &g_wsc_p));
        let mtrf_e = Transfer::<ActTrf, Switch<Sub>>::new().forward(device, &mr_next);
        let g_asc_e = Transfer::<MlpActScDm, Switch<Sub>>::new().forward(device, &msc_next);
        let u_wsc_p = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_up);
        let u_p = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf, &g_asc_pv, &w_up, &u_wsc_p));
        let (dc_p, dsc_p) = swiglu_quant(device, &g_p, &u_p);
        let ch_p = Transfer::<SwFp8Hbm, Tdma>::new().forward(device, (ch_hbm, te_prev, &dc_p));
        let sh_p = Transfer::<RowScHbm, Tdma>::new().forward(device, (sh_hbm, te_prev, &dsc_p));
        let g_asc_ev = Transfer::<MlpActScVrf, Direct<Sub>>::new().forward(device, &g_asc_e);
        let g_wsc_e = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_gate);
        let d_in0 = Transfer::<DLoadCodesDm, Tdma>::new().forward(device, (&ch_p, 0));
        let mut d_asc_dm = Transfer::<DActScDm, Tdma>::new().forward(device, (&sh_p, 0));
        let g_e = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf_e, &g_asc_ev, &w_gate, &g_wsc_e));
        let u_wsc_e = Transfer::<MlpWScVrf, Direct<Sub>>::new().forward(device, &w_up);
        let u_e = Contract::<MlpOutDm, Direct<Main>>::new()
            .forward(device, (&mtrf_e, &g_asc_ev, &w_up, &u_wsc_e));
        let mut d_in_next = Transfer::<DLoadCodesDm, Tdma>::new().forward(device, (&ch_p, 1));
        let (dc_e, dsc_e) = swiglu_quant(device, &g_e, &u_e);
        let sw_fp8_all = Transfer::<SwFp8Hbm, Tdma>::new().forward(device, (ch_p, te, &dc_e));
        let sw_sc_all = Transfer::<RowScHbm, Tdma>::new().forward(device, (sh_p, te, &dsc_e));
        let mut d_trf = Transfer::<DTrf, Direct<Sub>>::new().forward(device, &d_in0);
        for t in 0..te_prev {
            let d_asc = Transfer::<DActScVrf, Direct<Sub>>::new().forward(device, &d_asc_dm);
            let d_wsc = Transfer::<DownWScVrf, Direct<Sub>>::new().forward(device, &w_down);
            let res = Transfer::<OutHiddenDm, Tdma>::new().forward(device, (&mid_all, t));
            let d_asc_n = Transfer::<DActScDm, Tdma>::new().forward(device, (&sw_sc_all, t + 1));
            let d = Contract::<OutHiddenDm, Direct<Main>>::new()
                .forward(device, (&d_trf, &d_asc, &w_down, &d_wsc));
            let d_trf_n = Transfer::<DTrf, Direct<Sub>>::new().forward(device, &d_in_next);
            let sum =
                Target::<Add, OutHiddenDm, Direct<Main>>::default().forward(device, (&res, &d));
            x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, t, &sum));
            let d_in_n2 =
                Transfer::<DLoadCodesDm, Tdma>::new().forward(device, (&sw_fp8_all, t + 2));
            (d_trf, d_asc_dm, d_in_next) = (d_trf_n, d_asc_n, d_in_n2);
        }
        let d_asc_pv = Transfer::<DActScVrf, Direct<Sub>>::new().forward(device, &d_asc_dm);
        let d_wsc = Transfer::<DownWScVrf, Direct<Sub>>::new().forward(device, &w_down);
        let res_p = Transfer::<OutHiddenDm, Tdma>::new().forward(device, (&mid_all, te_prev));
        let d_asc_e = Transfer::<DActScDm, Tdma>::new().forward(device, (&sw_sc_all, te));
        let res_e = Transfer::<OutHiddenDm, Tdma>::new().forward(device, (&mid_all, te));
        ahead = load_next(device, qkv, l + 1, plan);
        let d_p = Contract::<OutHiddenDm, Direct<Main>>::new()
            .forward(device, (&d_trf, &d_asc_pv, &w_down, &d_wsc));
        let d_trf_e = Transfer::<DTrf, Direct<Sub>>::new().forward(device, &d_in_next);
        let sum_p =
            Target::<Add, OutHiddenDm, Direct<Main>>::default().forward(device, (&res_p, &d_p));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, te_prev, &sum_p));
        let d_asc_ev = Transfer::<DActScVrf, Direct<Sub>>::new().forward(device, &d_asc_e);
        let d_e = Contract::<OutHiddenDm, Direct<Main>>::new()
            .forward(device, (&d_trf_e, &d_asc_ev, &w_down, &d_wsc));
        let sum_e =
            Target::<Add, OutHiddenDm, Direct<Main>>::default().forward(device, (&res_e, &d_e));
        x_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (x_hbm, te, &sum_e));
    }
    x_hbm
}

/// Runs the stack's `L` layers over a launch's live `rows`; the last layer's rows.
#[allow(clippy::too_many_arguments)]
pub fn run<const L: usize>(
    device: &mut Device,
    rows: usize,
    stack: &super::Layer<Layered<L, Hbm>>,
    input: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    cache: LayerCache<'_>,
    work: &LayerWork<'_>,
    plan: Plan,
) -> HiddenHbm {
    if rows <= RowTile32::SIZE {
        run_small(device, stack, input, rot_low, rot_high, cache, work, plan)
    } else if rows <= RowTile64::SIZE {
        run_half(device, stack, input, rot_low, rot_high, cache, work, plan)
    } else if rows <= RowTile128::SIZE {
        run_medium(device, stack, input, rot_low, rot_high, cache, work, plan)
    } else {
        run_prefill(
            device, rows, stack, input, rot_low, rot_high, cache, work, plan,
        )
    }
}
