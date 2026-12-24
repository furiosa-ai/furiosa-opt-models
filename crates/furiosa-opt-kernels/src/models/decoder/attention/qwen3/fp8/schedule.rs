//! Pure atomic generic-kernel `<S: Sequencer>` schedule for Qwen3-8B FP8 (`Eval == Quote`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, ClDown, ClInter, ClO, ClQ, DownE, DownS, EPSILON, Groups, Hidden, Intermediate,
    KvHeads, MlpE, MlpS, OE, OS, QE, QS, QWidth, Reach, SCALE, Sequences, Waves, Windows,
};
use crate::models::decoder::attention::Head;
use crate::ops::{
    attention::{self, full::paged},
    index::scatter::Scatter,
    linear::{
        contract::Contract,
        scale::{Encode, Magnitude, Scale},
    },
    method::{ClusterSwap, Direct, Main, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{SwiGlu, add::Add},
    reduction::{Max, Sum},
    rotary::Rotary,
    transfer::Transfer,
};
use crate::schedule::{Condition, Handle, Index, Layer, Range, Row, Sequencer};
use crate::tensor::{
    memory::Layered,
    parallel::Chip,
    scalar::F32,
    scaled::{Fp8Channel, Scaled},
};

axes![
    RowTile32 = 32,
    RowTile128 = 128,
    SwTiles = 8,
    OutGroups = 8,
    OutGroups4 = 4
];

pub type HiddenHbm = HbmTensor<bf16, Chip, m![Capacity, Hidden]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![Capacity, Head]>;
pub type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;
pub type LayerWork<'a> =
    paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, Windows, Capacity>;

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

type MlpScS = m![Intermediate % 6144 / 768, Intermediate % 768 / 384, 16];
type MlpWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClInter, MlpS, MlpE>,
    DmTensor<f32, Chip, ClInter, MlpScS, m![Intermediate % 384]>,
    Fp8Channel,
>;

type DownWeightDm = Scaled<
    DmTensor<f8e4m3, Chip, ClDown, DownS, DownE>,
    DmTensor<f32, Chip, ClDown, OutScS, m![Hidden % 128]>,
    Fp8Channel,
>;
type DownSI = m![Hidden / 512, Intermediate % 6144 / 192];
type DownEI = m![Hidden % 512, Intermediate % 192];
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
        Intermediate / 384,
        RowTile128 / 8,
        RowTile128 % 8,
        Intermediate % 384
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
    Intermediate % 6144 / 768,
    Intermediate % 768 / 384,
    RowTile128 / 8
];
type QScaleS = m![OutGroups, Groups % 2, RowTile128 / 8];
type KvScaleS = m![OutGroups, RowTile128 / 8 # 32];
type MlpScaleS = m![OutGroups, Intermediate % 768 / 384, RowTile128 / 8];

type QStoreSP = m![RowTile128 / 64, KvHeads % 4, Groups, RowTile128 % 64 / 8];
type KvStoreSP = m![RowTile128 / 64, KvHeads % 4, 1 # 4, RowTile128 % 64 / 8];
type OutHiddenSP = m![RowTile128 / 64, Hidden % 2048 / 128, RowTile128 % 64 / 8];
type QScaleSP = m![RowTile128 / 64, OutGroups4, Groups, RowTile128 % 64 / 8];
type KvScaleSP = m![RowTile128 / 64, OutGroups4, 1 # 4, RowTile128 % 64 / 8];
type QNormDmP = DmTensor<bf16, Chip, ClQ, QStoreSP, m![Head]>;
type KNormDmP = DmTensor<bf16, Chip, ClQ, KvStoreSP, m![Head]>;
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

type QNormDm = DmTensor<bf16, Chip, ClQ, QStoreS, m![Head]>;
type KNormDm = DmTensor<bf16, Chip, ClQ, KvStoreS, m![Head]>;
type QWScVrf = VrfTensor<f32, Chip, ClRep, QScaleS, m![Head]>;
type KvWScVrf = VrfTensor<f32, Chip, ClRep, KvScaleS, m![Head]>;
type OWScVrf = VrfTensor<f32, Chip, ClO, OutHiddenS, m![Hidden % 128]>;
type MlpWScVrf = VrfTensor<f32, Chip, ClRep, MlpScaleS, m![Intermediate % 384]>;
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
type MlpOutDm = DmTensor<bf16, Chip, ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % 384]>;
type DAmaxLocDm = DmTensor<f32, Chip, ClInter, MlpOutS, m![RowTile128 % 8]>;
type DAmaxTrDm =
    DmTensor<f32, Chip, ClInter, m![RowTile128 / 8, Intermediate % 6144 / 384], m![RowTile128 % 8]>;
type DAmaxClDm = DmTensor<f32, Chip, ClInter, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type DAmaxRepDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
type DScWriteDm = DmTensor<f32, Chip, ClRep, m![RowTile128 / 8, 1 # 16], m![RowTile128 % 8]>;
type DScDm = DmTensor<f32, Chip, ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type DScEncVrf = VrfTensor<f32, Chip, ClInter, MlpOutS, m![RowTile128 % 8]>;
type DCodesDm = DmTensor<f8e4m3, Chip, ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % 384]>;
type DLoadCodesDm = DmTensor<
    f8e4m3,
    Chip,
    ClDown,
    m![4, Intermediate / 192],
    m![RowTile128 / 8, RowTile128 % 8, Intermediate % 192],
>;
type DTrf = TrfTensor<
    f8e4m3,
    Chip,
    ClDown,
    DownS,
    m![RowTile128 % 8],
    m![RowTile128 / 8, Intermediate % 192],
>;
type DActScDm = DmTensor<f32, Chip, ClDown, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
type DActScVrf = VrfTensor<f32, Chip, ClDown, OutHiddenS, m![RowTile128 % 8]>;

type DRoute128I = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile128 / 8 % 8, Intermediate % 6144 / 192],
    m![RowTile128 % 8, RowTile128 / 64, Intermediate % 192],
>;
type DTrf128I = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile128 % 8],
    m![
        RowTile128 / 64,
        Intermediate % 192 / 32,
        RowTile128 / 8 % 8,
        Intermediate % 32
    ],
>;
type DActScVrf128I = VrfTensor<f32, Chip, ClInter, DownOutS128, m![RowTile128 % 8]>;
type DownPart128 = DmTensor<bf16, Chip, ClInter, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;
type DownFull128 = DmTensor<bf16, Chip, ClRep, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;

type NormGain32 = DmTensor<bf16, Chip, ClRep, m![RowTile32 / 8, 2, Hidden / 128], m![Hidden % 128]>;
type QStoreS32 = m![KvHeads % 4, Groups, RowTile32 / 8 # 16];
type KvStoreS32 = m![1 # 2, KvHeads % 4, RowTile32 / 8 # 32];
type OutHiddenS32 = m![Hidden % 2048 / 128, RowTile32 / 8 # 16];
type DownOutS32 = m![Hidden / 256, RowTile32 / 8 # 16];
type MlpOutS32 = m![Intermediate % 6144 / 768, Intermediate % 768 / 384, RowTile32 / 8 # 16];
type QScaleS32 = m![OutGroups, Groups % 2, RowTile32 / 8 # 16];
type KvScaleS32 = m![OutGroups, RowTile32 / 8 # 32];
type MlpScaleS32 = m![OutGroups, Intermediate % 768 / 384, RowTile32 / 8 # 16];

type QNorm32 = DmTensor<bf16, Chip, ClQ, QStoreS32, m![Head]>;
type KNorm32 = DmTensor<bf16, Chip, ClQ, KvStoreS32, m![Head]>;
type QWSc32 = VrfTensor<f32, Chip, ClRep, QScaleS32, m![Head]>;
type KvWSc32 = VrfTensor<f32, Chip, ClRep, KvScaleS32, m![Head]>;
type OWSc32 = VrfTensor<f32, Chip, ClO, OutHiddenS32, m![Hidden % 128]>;
type MlpWSc32 = VrfTensor<f32, Chip, ClRep, MlpScaleS32, m![Intermediate % 384]>;
type DownWSc32I = VrfTensor<f32, Chip, ClInter, DownOutS32, m![Hidden % 256]>;

type ActInS32 = m![RowTile32 / 8, 2, Hidden / 128];
type ActIn32 = DmTensor<bf16, Chip, ClRep, ActInS32, m![RowTile32 % 8, Hidden % 128]>;
type ActSc32 = DmTensor<f32, Chip, ClRep, m![RowTile32 / 8, 64], m![RowTile32 % 8]>;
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
type QActScDm32 = DmTensor<f32, Chip, ClRep, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
type QActScVrf32 = VrfTensor<f32, Chip, ClRep, QScaleS32, m![RowTile32 % 8]>;
type KvActScVrf32 = VrfTensor<f32, Chip, ClRep, KvScaleS32, m![RowTile32 % 8]>;
type QStore32 = DmTensor<bf16, Chip, ClQ, QStoreS32, m![RowTile32 % 8, Head]>;
type KvStore32 = DmTensor<bf16, Chip, ClQ, KvStoreS32, m![RowTile32 % 8, Head]>;

type OInS32 = m![RowTile32 / 8, 2, QWidth / 128];
type OIn32 = DmTensor<bf16, Chip, ClO, OInS32, m![RowTile32 % 8, QWidth % 128]>;
type OSc32 = DmTensor<f32, Chip, ClO, m![RowTile32 / 8, 64], m![RowTile32 % 8]>;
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
type OActScDm32 = DmTensor<f32, Chip, ClO, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
type OActScVrf32 = VrfTensor<f32, Chip, ClO, OutHiddenS32, m![RowTile32 % 8]>;
type OutHidden32 = DmTensor<bf16, Chip, ClO, OutHiddenS32, m![RowTile32 % 8, Hidden % 128]>;

type MlpActScDm32 = DmTensor<f32, Chip, ClRep, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
type MlpActScVrf32 = VrfTensor<f32, Chip, ClRep, MlpScaleS32, m![RowTile32 % 8]>;
type MlpOut32 = DmTensor<bf16, Chip, ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % 384]>;
type DAmaxLoc32 = DmTensor<f32, Chip, ClInter, MlpOutS32, m![RowTile32 % 8]>;
type DAmaxTr32 = DmTensor<
    f32,
    Chip,
    ClInter,
    m![RowTile32 / 8 # 16, Intermediate % 6144 / 384],
    m![RowTile32 % 8],
>;
type DAmaxCl32 = DmTensor<f32, Chip, ClInter, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
type DAmaxRep32 = DmTensor<f32, Chip, ClRep, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
type DScDm32 = DmTensor<f32, Chip, ClRep, m![16, RowTile32 / 8 # 16], m![RowTile32 % 8]>;
type DScEncVrf32 = VrfTensor<f32, Chip, ClInter, MlpOutS32, m![RowTile32 % 8]>;
type DCodes32 = DmTensor<f8e4m3, Chip, ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % 384]>;
type DRoute32I = DmTensor<
    f8e4m3,
    Chip,
    ClInter,
    m![RowTile32 / 8 # 8, Intermediate % 6144 / 192],
    m![RowTile32 % 8, Intermediate % 192],
>;
type DTrf32I = TrfTensor<
    f8e4m3,
    Chip,
    ClInter,
    DownSI,
    m![RowTile32 % 8],
    m![Intermediate % 192 / 32, RowTile32 / 8, Intermediate % 32],
>;
type DActScVrf32I = VrfTensor<f32, Chip, ClInter, DownOutS32, m![RowTile32 % 8]>;
type DownPart32 = DmTensor<bf16, Chip, ClInter, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;
type DownFull32 = DmTensor<bf16, Chip, ClRep, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;

fn load_scaled<S, CE, SE, DstC, DstS, const L: usize>(
    s: &mut S,
    weight: &Scaled<
        <Layered<L, S::Mem> as crate::tensor::memory::Memory>::Tensor<f8e4m3, Chip, CE>,
        <Layered<L, S::Mem> as crate::tensor::memory::Memory>::Tensor<f32, Chip, SE>,
        Fp8Channel,
    >,
    layer: Index<Layer>,
) -> Handle<S, Scaled<DstC, DstS, Fp8Channel>>
where
    S: Sequencer,
    CE: crate::tensor::map::ToMapping + 'static,
    SE: crate::tensor::map::ToMapping + 'static,
    DstC: crate::tensor::describe::UnscaledDesc,
    DstS: crate::tensor::describe::UnscaledDesc,
    Transfer<DstC, Tdma>: for<'a> crate::Module<&'a HbmTensor<f8e4m3, Chip, CE>, Output = DstC>,
    Transfer<DstS, Tdma>: for<'a> crate::Module<&'a HbmTensor<f32, Chip, SE>, Output = DstS>,
{
    let codes = s.layer_param(&weight.codes, layer);
    let scales = s.layer_param(&weight.scales, layer);
    s.step(
        &Transfer::<Scaled<DstC, DstS, Fp8Channel>, Tdma>::new(),
        (&codes, &scales),
    )
}

fn load_norm<S, W, Dst, const L: usize>(
    s: &mut S,
    norm: &super::Norm<W, Layered<L, S::Mem>>,
    layer: Index<Layer>,
) -> Handle<S, Dst>
where
    S: Sequencer,
    W: AxisName,
    Dst: crate::tensor::describe::SingleTensor,
    Transfer<Dst, Tdma>: for<'a> crate::Module<&'a HbmTensor<bf16, Chip, m![W]>, Output = Dst>,
{
    let gain = s.layer_param(&norm.weight.tensor, layer);
    s.step(&Transfer::<Dst, Tdma>::new(), &gain)
}

fn swiglu_quant<S: Sequencer>(
    s: &mut S,
    g: &Handle<S, MlpOutDm>,
    u: &Handle<S, MlpOutDm>,
) -> (Handle<S, DCodesDm>, Handle<S, DScWriteDm>) {
    let sw = s.step(&SwiGlu, (g, u));
    let da_loc = s.step(&Magnitude::<Intermediate, DAmaxLocDm>::new(), &sw);
    let da_tr = s.step(&Transfer::<DAmaxTrDm, Switch<Sub>>::new(), &da_loc);
    let da_cl = s.step(&Max::<Intermediate, DAmaxClDm>::new(), &da_tr);
    let da_peer = s.step(&Transfer::<DAmaxClDm, ClusterSwap>::new(), &da_cl);
    let da = s.step(&Max::<Intermediate, DAmaxRepDm>::new(), (&da_cl, &da_peer));
    let dsc_tr = s.step(&Scale::<Fp8Channel, DAmaxRepDm>::new(), &da);
    let dsc_dm = s.step(&Transfer::<DScDm, Switch<Sub>>::new(), &dsc_tr);
    let dsc_v = s.step(&Transfer::<DScEncVrf, Direct<Sub>>::new(), &dsc_dm);
    let dc = s.step(&Encode::<Fp8Channel, DCodesDm>::new(), (&sw, &dsc_v));
    let dsc_w = s.step(&Transfer::<DScWriteDm, Switch<Sub>>::new(), &dsc_tr);
    (dc, dsc_w)
}

#[allow(clippy::too_many_arguments)]
fn run_small<'c, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    stack: &super::Layer<Layered<L, S::Mem>>,
    x_in: Handle<S, HiddenHbm>,
    rot_low: &Handle<S, RotHbm>,
    rot_high: &Handle<S, RotHbm>,
    cache_in: Handle<S, LayerCache<'c>>,
    work: &Handle<S, LayerWork<'w>>,
) -> (Handle<S, HiddenHbm>, Handle<S, LayerCache<'c>>) {
    let qkv = &stack.self_attn.qkv.projection;
    let t = rows.tiled::<32>().start;
    let w_q0: Handle<S, QWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, layers.start);
    let w_k0: Handle<S, KvWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, layers.start);
    let w_v0: Handle<S, KvWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, layers.start);
    let ((x_out, c_out), _) = s.fold(
        layers,
        ((x_in, cache_in), (w_q0, w_k0, w_v0)),
        |s, l, ((x_hbm, cache), (w_q, w_k, w_v))| {
            let q_init = s.empty::<QRowsHbm>();
            let k_init = s.empty::<KvRowsHbm>();
            let v_init = s.empty::<KvRowsHbm>();

            let x = s.step(&Transfer::<ActIn32, Tdma>::new(), (&x_hbm, t));
            let res0 = s.step(&Transfer::<OutHidden32, Tdma>::new(), (&x_hbm, t));
            let w_n = load_norm::<_, _, NormGain32, L>(s, &stack.input_layernorm, l);
            let w_nq = load_norm::<_, _, QNorm32, L>(s, &qkv.query_norm.0, l);
            let w_nk = load_norm::<_, _, KNorm32, L>(s, &qkv.key_norm.0, l);
            let w_o: Handle<S, OWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.self_attn.output.0, l);
            let w_nm = load_norm::<_, _, NormGain32, L>(s, &stack.post_attention_layernorm, l);

            let xn = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&x, &w_n));
            let xsc = s.step(&Scale::<Fp8Channel, ActSc32>::new(), &xn);
            let xsc_v = s.step(&Transfer::<ActScVrf32, Direct<Sub>>::new(), &xsc);
            let xc = s.step(&Encode::<Fp8Channel, ActCodes32>::new(), (&xn, &xsc_v));
            let xtrf = s.step(&Transfer::<ActTrf32, Switch<Sub>>::new(), &xc);
            let q_asc_dm = s.step(&Transfer::<QActScDm32, Switch<Sub>>::new(), &xsc);
            let q_asc = s.step(&Transfer::<QActScVrf32, Direct<Sub>>::new(), &q_asc_dm);
            let q_wsc = s.step(&Transfer::<QWSc32, Direct<Sub>>::new(), &w_q);
            let kv_asc = s.step(&Transfer::<KvActScVrf32, Direct<Sub>>::new(), &q_asc_dm);
            let k_wsc = s.step(&Transfer::<KvWSc32, Direct<Sub>>::new(), &w_k);
            let v_wsc = s.step(&Transfer::<KvWSc32, Direct<Sub>>::new(), &w_v);
            let q = s.step(
                &Contract::<QStore32, Direct<Main>>::new(),
                (&xtrf, &q_asc, &w_q, &q_wsc),
            );
            let k = s.step(
                &Contract::<KvStore32, Direct<Main>>::new(),
                (&xtrf, &kv_asc, &w_k, &k_wsc),
            );
            let v = s.step(
                &Contract::<KvStore32, Direct<Main>>::new(),
                (&xtrf, &kv_asc, &w_v, &v_wsc),
            );
            let qn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&q, &w_nq));
            let qr = s.step(&Rotary::<Head, Head>::new(), (&qn, rot_low, rot_high, t));
            let q_all = s.step(&Transfer::<QRowsHbm, Tdma>::new(), (q_init, t, &qr));
            let kn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&k, &w_nk));
            let kr = s.step(&Rotary::<Head, Head>::new(), (&kn, rot_low, rot_high, t));
            let k_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (k_init, t, &kr));
            let v_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (v_init, t, &v));

            let cache1 = s.step(&Scatter, (cache, (&k_all, &v_all), work, l));
            let att = s.step(
                &PagedAttn::default(),
                (&cache1, (&q_all, &k_all, &v_all), work, l),
            );

            let a = s.step(&Transfer::<OIn32, Tdma>::new(), (&att, t));
            let w_gate: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.gate_proj, l);
            let osc = s.step(&Scale::<Fp8Channel, OSc32>::new(), &a);
            let osc_v = s.step(&Transfer::<OScVrf32, Direct<Sub>>::new(), &osc);
            let oc = s.step(&Encode::<Fp8Channel, OCodes32>::new(), (&a, &osc_v));
            let otrf = s.step(&Transfer::<OTrf32, Switch<Sub>>::new(), &oc);
            let o_asc_dm = s.step(&Transfer::<OActScDm32, Switch<Sub>>::new(), &osc);
            let o_asc = s.step(&Transfer::<OActScVrf32, Direct<Sub>>::new(), &o_asc_dm);
            let o_wsc = s.step(&Transfer::<OWSc32, Direct<Sub>>::new(), &w_o);
            let o = s.step(
                &Contract::<OutHidden32, Direct<Main>>::new(),
                (&otrf, &o_asc, &w_o, &o_wsc),
            );
            let sum0 = s.step(
                &Target::<Add, OutHidden32, Direct<Sub>>::default(),
                (&res0, &o),
            );
            let m = s.step(&Transfer::<ActIn32, Tdma>::new(), &sum0);
            let w_up: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.up_proj, l);
            let w_down: Handle<S, DownWeightDmI> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.down_proj, l);
            let mn = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&m, &w_nm));
            let msc = s.step(&Scale::<Fp8Channel, ActSc32>::new(), &mn);
            let msc_v = s.step(&Transfer::<ActScVrf32, Direct<Sub>>::new(), &msc);
            let mc = s.step(&Encode::<Fp8Channel, ActCodes32>::new(), (&mn, &msc_v));
            let mtrf = s.step(&Transfer::<ActTrf32, Switch<Sub>>::new(), &mc);
            let g_asc_dm = s.step(&Transfer::<MlpActScDm32, Switch<Sub>>::new(), &msc);
            let g_asc = s.step(&Transfer::<MlpActScVrf32, Direct<Sub>>::new(), &g_asc_dm);
            let g_wsc = s.step(&Transfer::<MlpWSc32, Direct<Sub>>::new(), &w_gate);
            let g = s.step(
                &Contract::<MlpOut32, Direct<Main>>::new(),
                (&mtrf, &g_asc, &w_gate, &g_wsc),
            );
            let u_wsc = s.step(&Transfer::<MlpWSc32, Direct<Sub>>::new(), &w_up);
            let u = s.step(
                &Contract::<MlpOut32, Direct<Main>>::new(),
                (&mtrf, &g_asc, &w_up, &u_wsc),
            );
            let sw = s.step(&SwiGlu, (&g, &u));

            let da_loc = s.step(&Magnitude::<Intermediate, DAmaxLoc32>::new(), &sw);
            let da_tr = s.step(&Transfer::<DAmaxTr32, Switch<Sub>>::new(), &da_loc);
            let da_cl = s.step(&Max::<Intermediate, DAmaxCl32>::new(), &da_tr);
            let da_peer = s.step(&Transfer::<DAmaxCl32, ClusterSwap>::new(), &da_cl);
            let da = s.step(&Max::<Intermediate, DAmaxRep32>::new(), (&da_cl, &da_peer));
            let dsc_tr = s.step(&Scale::<Fp8Channel, DAmaxRep32>::new(), &da);
            let dsc_dm = s.step(&Transfer::<DScDm32, Switch<Sub>>::new(), &dsc_tr);
            let dsc_v = s.step(&Transfer::<DScEncVrf32, Direct<Sub>>::new(), &dsc_dm);
            let dc = s.step(&Encode::<Fp8Channel, DCodes32>::new(), (&sw, &dsc_v));
            let dr = s.step(&Transfer::<DRoute32I, Tdma>::new(), &dc);
            let (w_q_n, w_k_n, w_v_n) = s.branch(
                Condition::HasNext {
                    index: l,
                    range: layers,
                },
                (),
                |s, ()| {
                    let next = l + 1;
                    let wqn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, next);
                    let wkn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, next);
                    let wvn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, next);
                    (wqn, wkn, wvn)
                },
                |s, ()| (s.empty(), s.empty(), s.empty()),
            );
            let d_trf = s.step(&Transfer::<DTrf32I, Switch<Sub>>::new(), &dr);
            let d_asc = s.step(&Transfer::<DActScVrf32I, Direct<Sub>>::new(), &dsc_dm);
            let d_wsc = s.step(&Transfer::<DownWSc32I, Direct<Sub>>::new(), &w_down);
            let d_part = s.step(
                &Contract::<DownPart32, Direct<Main>>::new(),
                (&d_trf, &d_asc, &w_down, &d_wsc),
            );
            let d_peer = s.step(&Transfer::<DownPart32, ClusterSwap>::new(), &d_part);
            let d_full = s.step(
                &Sum::<Intermediate, DownFull32, Direct<Main>>::new(),
                (&d_part, &d_peer),
            );
            let d = s.step(&Transfer::<OutHidden32, Tdma>::new(), &d_full);
            let sum1 = s.step(
                &Target::<Add, OutHidden32, Direct<Sub>>::default(),
                (&sum0, &d),
            );
            let x_next = s.step(&Transfer::<HiddenHbm, Tdma>::new(), (x_hbm, t, &sum1));
            ((x_next, cache1), (w_q_n, w_k_n, w_v_n))
        },
    );
    (x_out, c_out)
}

#[allow(clippy::too_many_arguments)]
fn run_medium<'c, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    stack: &super::Layer<Layered<L, S::Mem>>,
    x_in: Handle<S, HiddenHbm>,
    rot_low: &Handle<S, RotHbm>,
    rot_high: &Handle<S, RotHbm>,
    cache_in: Handle<S, LayerCache<'c>>,
    work: &Handle<S, LayerWork<'w>>,
) -> (Handle<S, HiddenHbm>, Handle<S, LayerCache<'c>>) {
    let qkv = &stack.self_attn.qkv.projection;
    let t = rows.tiled::<128>().start;
    let w_q0: Handle<S, QWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, layers.start);
    let w_k0: Handle<S, KvWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, layers.start);
    let w_v0: Handle<S, KvWeightDm> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, layers.start);
    let ((x_out, c_out), _) = s.fold(
        layers,
        ((x_in, cache_in), (w_q0, w_k0, w_v0)),
        |s, l, ((x_hbm, cache), (w_q, w_k, w_v))| {
            let q_init = s.empty::<QRowsHbm>();
            let k_init = s.empty::<KvRowsHbm>();
            let v_init = s.empty::<KvRowsHbm>();

            let x = s.step(&Transfer::<ActInDm, Tdma>::new(), (&x_hbm, t));
            let res0 = s.step(&Transfer::<OutHiddenDm, Tdma>::new(), (&x_hbm, t));
            let w_n = load_norm::<_, _, NormGainDm, L>(s, &stack.input_layernorm, l);
            let w_nq = load_norm::<_, _, QNormDm, L>(s, &qkv.query_norm.0, l);
            let w_nk = load_norm::<_, _, KNormDm, L>(s, &qkv.key_norm.0, l);

            let xn = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&x, &w_n));
            let xsc = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &xn);
            let xsc_v = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &xsc);
            let xc = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&xn, &xsc_v));
            let xr = s.step(&Transfer::<ActRouteDm, Tdma>::new(), &xc);
            let w_o: Handle<S, OWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.self_attn.output.0, l);
            let w_nm = load_norm::<_, _, NormGainDm, L>(s, &stack.post_attention_layernorm, l);
            let xtrf = s.step(&Transfer::<ActTrf, Switch<Sub>>::new(), &xr);
            let q_asc_dm = s.step(&Transfer::<QActScDm, Switch<Sub>>::new(), &xsc);
            let q_asc = s.step(&Transfer::<QActScVrf, Direct<Sub>>::new(), &q_asc_dm);
            let q_wsc = s.step(&Transfer::<QWScVrf, Direct<Sub>>::new(), &w_q);
            let kv_asc = s.step(&Transfer::<KvActScVrf, Direct<Sub>>::new(), &q_asc_dm);
            let k_wsc = s.step(&Transfer::<KvWScVrf, Direct<Sub>>::new(), &w_k);
            let v_wsc = s.step(&Transfer::<KvWScVrf, Direct<Sub>>::new(), &w_v);
            let q = s.step(
                &Contract::<QStoreDm, Direct<Main>>::new(),
                (&xtrf, &q_asc, &w_q, &q_wsc),
            );
            let k = s.step(
                &Contract::<KvStoreDm, Direct<Main>>::new(),
                (&xtrf, &kv_asc, &w_k, &k_wsc),
            );
            let v = s.step(
                &Contract::<KvStoreDm, Direct<Main>>::new(),
                (&xtrf, &kv_asc, &w_v, &v_wsc),
            );
            let qn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&q, &w_nq));
            let qr = s.step(&Rotary::<Head, Head>::new(), (&qn, rot_low, rot_high, t));
            let q_all = s.step(&Transfer::<QRowsHbm, Tdma>::new(), (q_init, t, &qr));
            let kn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&k, &w_nk));
            let kr = s.step(&Rotary::<Head, Head>::new(), (&kn, rot_low, rot_high, t));
            let k_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (k_init, t, &kr));
            let v_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (v_init, t, &v));

            let cache1 = s.step(&Scatter, (cache, (&k_all, &v_all), work, l));
            let att = s.step(
                &PagedAttn::default(),
                (&cache1, (&q_all, &k_all, &v_all), work, l),
            );

            let a = s.step(&Transfer::<OInDm, Tdma>::new(), (&att, t));
            let osc = s.step(&Scale::<Fp8Channel, OScDm>::new(), &a);
            let osc_v = s.step(&Transfer::<OScVrf, Direct<Sub>>::new(), &osc);
            let oc = s.step(&Encode::<Fp8Channel, OCodesDm>::new(), (&a, &osc_v));
            let or = s.step(&Transfer::<ORouteDm, Tdma>::new(), &oc);
            let w_gate: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.gate_proj, l);
            let otrf = s.step(&Transfer::<OTrf, Switch<Sub>>::new(), &or);
            let o_asc_dm = s.step(&Transfer::<OActScRepDm, Switch<Sub>>::new(), &osc);
            let o_asc = s.step(&Transfer::<OActScVrf, Direct<Sub>>::new(), &o_asc_dm);
            let o_wsc = s.step(&Transfer::<OWScVrf, Direct<Sub>>::new(), &w_o);
            let o = s.step(
                &Contract::<OutHiddenDm, Direct<Main>>::new(),
                (&otrf, &o_asc, &w_o, &o_wsc),
            );
            let sum0 = s.step(
                &Target::<Add, OutHiddenDm, Direct<Sub>>::default(),
                (&res0, &o),
            );
            let m = s.step(&Transfer::<ActInDm, Tdma>::new(), &sum0);
            let mn = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&m, &w_nm));
            let msc = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &mn);
            let msc_v = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &msc);
            let mc = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&mn, &msc_v));
            let mr = s.step(&Transfer::<ActRouteDm, Tdma>::new(), &mc);
            let w_up: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.up_proj, l);
            let w_down: Handle<S, DownWeightDmI> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.down_proj, l);
            let mtrf = s.step(&Transfer::<ActTrf, Switch<Sub>>::new(), &mr);
            let g_asc_dm = s.step(&Transfer::<MlpActScDm, Switch<Sub>>::new(), &msc);
            let g_asc = s.step(&Transfer::<MlpActScVrf, Direct<Sub>>::new(), &g_asc_dm);
            let g_wsc = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_gate);
            let g = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf, &g_asc, &w_gate, &g_wsc),
            );
            let u_wsc = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_up);
            let u = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf, &g_asc, &w_up, &u_wsc),
            );
            let sw = s.step(&SwiGlu, (&g, &u));

            let da_loc = s.step(&Magnitude::<Intermediate, DAmaxLocDm>::new(), &sw);
            let da_tr = s.step(&Transfer::<DAmaxTrDm, Switch<Sub>>::new(), &da_loc);
            let da_cl = s.step(&Max::<Intermediate, DAmaxClDm>::new(), &da_tr);
            let da_peer = s.step(&Transfer::<DAmaxClDm, ClusterSwap>::new(), &da_cl);
            let da = s.step(&Max::<Intermediate, DAmaxRepDm>::new(), (&da_cl, &da_peer));
            let dsc_tr = s.step(&Scale::<Fp8Channel, DAmaxRepDm>::new(), &da);
            let dsc_dm = s.step(&Transfer::<DScDm, Switch<Sub>>::new(), &dsc_tr);
            let dsc_v = s.step(&Transfer::<DScEncVrf, Direct<Sub>>::new(), &dsc_dm);
            let dc = s.step(&Encode::<Fp8Channel, DCodesDm>::new(), (&sw, &dsc_v));
            let dr = s.step(&Transfer::<DRoute128I, Tdma>::new(), &dc);
            let (w_q_n, w_k_n, w_v_n) = s.branch(
                Condition::HasNext {
                    index: l,
                    range: layers,
                },
                (),
                |s, ()| {
                    let next = l + 1;
                    let wqn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, next);
                    let wkn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, next);
                    let wvn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, next);
                    (wqn, wkn, wvn)
                },
                |s, ()| (s.empty(), s.empty(), s.empty()),
            );
            let d_trf = s.step(&Transfer::<DTrf128I, Switch<Sub>>::new(), &dr);
            let d_asc = s.step(&Transfer::<DActScVrf128I, Direct<Sub>>::new(), &dsc_dm);
            let d_wsc = s.step(&Transfer::<DownWScVrfI, Direct<Sub>>::new(), &w_down);
            let d_part = s.step(
                &Contract::<DownPart128, Direct<Main>>::new(),
                (&d_trf, &d_asc, &w_down, &d_wsc),
            );
            let d_peer = s.step(&Transfer::<DownPart128, ClusterSwap>::new(), &d_part);
            let d_full = s.step(
                &Sum::<Intermediate, DownFull128, Direct<Main>>::new(),
                (&d_part, &d_peer),
            );
            let d = s.step(&Transfer::<OutHiddenDm, Tdma>::new(), &d_full);
            let sum1 = s.step(
                &Target::<Add, OutHiddenDm, Direct<Sub>>::default(),
                (&sum0, &d),
            );
            let x_next = s.step(&Transfer::<HiddenHbm, Tdma>::new(), (x_hbm, t, &sum1));
            ((x_next, cache1), (w_q_n, w_k_n, w_v_n))
        },
    );
    (x_out, c_out)
}

#[allow(clippy::too_many_arguments)]
fn run_prefill<'c, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    stack: &super::Layer<Layered<L, S::Mem>>,
    x_in: Handle<S, HiddenHbm>,
    rot_low: &Handle<S, RotHbm>,
    rot_high: &Handle<S, RotHbm>,
    cache_in: Handle<S, LayerCache<'c>>,
    work: &Handle<S, LayerWork<'w>>,
) -> (Handle<S, HiddenHbm>, Handle<S, LayerCache<'c>>) {
    let qkv = &stack.self_attn.qkv.projection;
    let t128 = rows.tiled::<128>();
    let w_q0: Handle<S, QWeightDmP> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, layers.start);
    let w_k0: Handle<S, KvWeightDmP> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, layers.start);
    let w_v0: Handle<S, KvWeightDmP> =
        load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, layers.start);
    let ((out_hbm, cache_out), _) = s.fold(
        layers,
        ((x_in, cache_in), (w_q0, w_k0, w_v0)),
        |s, l, ((x_hbm, cache), (w_q, w_k, w_v))| {
            let q_init = s.empty::<QRowsHbm>();
            let k_init = s.empty::<KvRowsHbm>();
            let v_init = s.empty::<KvRowsHbm>();
            let mid_init = s.empty::<MidHbm>();
            let sw_fp8_init = s.empty::<SwFp8Hbm>();
            let sw_sc_init = s.empty::<RowScHbm>();

            let w_n = load_norm::<_, _, NormGainDm, L>(s, &stack.input_layernorm, l);
            let w_nq = load_norm::<_, _, QNormDmP, L>(s, &qkv.query_norm.0, l);
            let w_nk = load_norm::<_, _, KNormDmP, L>(s, &qkv.key_norm.0, l);
            let te = t128.end - 1;
            let te_prev = te - 1;

            let x0 = s.step(&Transfer::<ActInDm, Tdma>::new(), (&x_hbm, t128.start));
            let xn0 = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&x0, &w_n));
            let xsc0 = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &xn0);
            let xsc_v0 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &xsc0);
            let xc0 = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&xn0, &xsc_v0));
            let xr0 = s.step(&Transfer::<ActRouteDmP, Tdma>::new(), &xc0);
            let x1 = s.step(&Transfer::<ActInDm, Tdma>::new(), (&x_hbm, t128.start + 1));
            let xn1 = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&x1, &w_n));
            let xsc1 = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &xn1);
            let xsc_v1 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &xsc1);
            let xc1 = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&xn1, &xsc_v1));
            let xr1 = s.step(&Transfer::<ActRouteDmP, Tdma>::new(), &xc1);
            let xtrf0 = s.step(&Transfer::<ActTrfP, Switch<Sub>>::new(), &xr0);
            let q_asc0 = s.step(&Transfer::<QActScDmP, Switch<Sub>>::new(), &xsc0);

            let ((q_hbm, k_hbm, v_hbm), ((xtrf_p, q_asc_p), (xr_e, xsc_e))) = s.fold(
                Range {
                    start: t128.start,
                    end: te_prev,
                },
                ((q_init, k_init, v_init), ((xtrf0, q_asc0), (xr1, xsc1))),
                |s, t, ((qh, kh, vh), ((xtrf, q_asc_dm), (xr_next, xsc_next)))| {
                    let q_asc = s.step(&Transfer::<QActScVrfP, Direct<Sub>>::new(), &q_asc_dm);
                    let q_wsc = s.step(&Transfer::<QWScVrfP, Direct<Sub>>::new(), &w_q);
                    let kv_asc = s.step(&Transfer::<KvActScVrfP, Direct<Sub>>::new(), &q_asc_dm);
                    let k_wsc = s.step(&Transfer::<KvWScVrfP, Direct<Sub>>::new(), &w_k);
                    let v_wsc = s.step(&Transfer::<KvWScVrfP, Direct<Sub>>::new(), &w_v);
                    let x_n2 = s.step(&Transfer::<ActInDm, Tdma>::new(), (&x_hbm, t + 2));
                    let r_lo = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_low, t));
                    let r_hi = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_high, t));
                    let q = s.step(
                        &Contract::<QStoreDmP, Direct<Main>>::new(),
                        (&xtrf, &q_asc, &w_q, &q_wsc),
                    );
                    let xtrf_n = s.step(&Transfer::<ActTrfP, Switch<Sub>>::new(), &xr_next);
                    let k = s.step(
                        &Contract::<KvStoreDmP, Direct<Main>>::new(),
                        (&xtrf, &kv_asc, &w_k, &k_wsc),
                    );
                    let v = s.step(
                        &Contract::<KvStoreDmP, Direct<Main>>::new(),
                        (&xtrf, &kv_asc, &w_v, &v_wsc),
                    );
                    let vh1 = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (vh, t, &v));
                    let q_asc_n = s.step(&Transfer::<QActScDmP, Switch<Sub>>::new(), &xsc_next);
                    let xn_n2 = s.step(
                        &RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()),
                        (&x_n2, &w_n),
                    );
                    let xsc_n2 = s.step(&Scale::<Fp8Channel, ActScDm, Direct<Sub>>::new(), &xn_n2);
                    let xsc_vn2 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &xsc_n2);
                    let xc_n2 = s.step(
                        &Encode::<Fp8Channel, ActCodesDm, Direct<Sub>>::new(),
                        (&xn_n2, &xsc_vn2),
                    );
                    let xr_n2 = s.step(&Transfer::<ActRouteDmP, Tdma>::new(), &xc_n2);
                    let qn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&q, &w_nq));
                    let qr = s.step(&Rotary::<Head, Head>::new(), (&qn, &r_lo, &r_hi));
                    let qh1 = s.step(&Transfer::<QRowsHbm, Tdma>::new(), (qh, t, &qr));
                    let kn = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&k, &w_nk));
                    let kr = s.step(&Rotary::<Head, Head>::new(), (&kn, &r_lo, &r_hi));
                    let kh1 = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (kh, t, &kr));
                    ((qh1, kh1, vh1), ((xtrf_n, q_asc_n), (xr_n2, xsc_n2)))
                },
            );
            let q_asc_pv = s.step(&Transfer::<QActScVrfP, Direct<Sub>>::new(), &q_asc_p);
            let q_wsc = s.step(&Transfer::<QWScVrfP, Direct<Sub>>::new(), &w_q);
            let kv_asc_pv = s.step(&Transfer::<KvActScVrfP, Direct<Sub>>::new(), &q_asc_p);
            let k_wsc = s.step(&Transfer::<KvWScVrfP, Direct<Sub>>::new(), &w_k);
            let v_wsc = s.step(&Transfer::<KvWScVrfP, Direct<Sub>>::new(), &w_v);
            let r_lo_p = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_low, te_prev));
            let r_hi_p = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_high, te_prev));
            let q_p = s.step(
                &Contract::<QStoreDmP, Direct<Main>>::new(),
                (&xtrf_p, &q_asc_pv, &w_q, &q_wsc),
            );
            let xtrf_e = s.step(&Transfer::<ActTrfP, Switch<Sub>>::new(), &xr_e);
            let k_p = s.step(
                &Contract::<KvStoreDmP, Direct<Main>>::new(),
                (&xtrf_p, &kv_asc_pv, &w_k, &k_wsc),
            );
            let v_p = s.step(
                &Contract::<KvStoreDmP, Direct<Main>>::new(),
                (&xtrf_p, &kv_asc_pv, &w_v, &v_wsc),
            );
            let q_asc_e = s.step(&Transfer::<QActScDmP, Switch<Sub>>::new(), &xsc_e);
            let v_hbm_p = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (v_hbm, te_prev, &v_p));
            let r_lo_e = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_low, te));
            let r_hi_e = s.step(&Transfer::<RopeCoeffDmP, Tdma>::new(), (rot_high, te));
            let qn_p = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&q_p, &w_nq));
            let qr_p = s.step(&Rotary::<Head, Head>::new(), (&qn_p, &r_lo_p, &r_hi_p));
            let q_hbm_p = s.step(&Transfer::<QRowsHbm, Tdma>::new(), (q_hbm, te_prev, &qr_p));
            let kn_p = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&k_p, &w_nk));
            let kr_p = s.step(&Rotary::<Head, Head>::new(), (&kn_p, &r_lo_p, &r_hi_p));
            let k_hbm_p = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (k_hbm, te_prev, &kr_p));

            let w_o: Handle<S, OWeightDmP> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.self_attn.output.0, l);
            let w_nm = load_norm::<_, _, NormGainDm, L>(s, &stack.post_attention_layernorm, l);
            let q_asc_ev = s.step(&Transfer::<QActScVrfP, Direct<Sub>>::new(), &q_asc_e);
            let kv_asc_ev = s.step(&Transfer::<KvActScVrfP, Direct<Sub>>::new(), &q_asc_e);
            let q_e = s.step(
                &Contract::<QStoreDmP, Direct<Main>>::new(),
                (&xtrf_e, &q_asc_ev, &w_q, &q_wsc),
            );
            let k_e = s.step(
                &Contract::<KvStoreDmP, Direct<Main>>::new(),
                (&xtrf_e, &kv_asc_ev, &w_k, &k_wsc),
            );
            let v_e = s.step(
                &Contract::<KvStoreDmP, Direct<Main>>::new(),
                (&xtrf_e, &kv_asc_ev, &w_v, &v_wsc),
            );
            let qn_e = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&q_e, &w_nq));
            let qr_e = s.step(&Rotary::<Head, Head>::new(), (&qn_e, &r_lo_e, &r_hi_e));
            let kn_e = s.step(&RmsNorm::<Head, EPSILON, Chip, ()>::new(()), (&k_e, &w_nk));
            let kr_e = s.step(&Rotary::<Head, Head>::new(), (&kn_e, &r_lo_e, &r_hi_e));
            let v_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (v_hbm_p, te, &v_e));
            let q_all = s.step(&Transfer::<QRowsHbm, Tdma>::new(), (q_hbm_p, te, &qr_e));
            let k_all = s.step(&Transfer::<KvRowsHbm, Tdma>::new(), (k_hbm_p, te, &kr_e));

            let cache1 = s.step(&Scatter, (cache, (&k_all, &v_all), work, l));
            let att = s.step(
                &PagedAttn::default(),
                (&cache1, (&q_all, &k_all, &v_all), work, l),
            );

            let a0 = s.step(&Transfer::<OInDm, Tdma>::new(), (&att, t128.start));
            let osc0 = s.step(&Scale::<Fp8Channel, OScDm>::new(), &a0);
            let osc_v0 = s.step(&Transfer::<OScVrf, Direct<Sub>>::new(), &osc0);
            let oc0 = s.step(&Encode::<Fp8Channel, OCodesDm>::new(), (&a0, &osc_v0));
            let or0 = s.step(&Transfer::<ORouteDmP, Tdma>::new(), &oc0);
            let a1 = s.step(&Transfer::<OInDm, Tdma>::new(), (&att, t128.start + 1));
            let osc1 = s.step(&Scale::<Fp8Channel, OScDm>::new(), &a1);
            let osc_v1 = s.step(&Transfer::<OScVrf, Direct<Sub>>::new(), &osc1);
            let oc1 = s.step(&Encode::<Fp8Channel, OCodesDm>::new(), (&a1, &osc_v1));
            let or1 = s.step(&Transfer::<ORouteDmP, Tdma>::new(), &oc1);
            let otrf0 = s.step(&Transfer::<OTrfP, Switch<Sub>>::new(), &or0);
            let o_asc0 = s.step(&Transfer::<OActScRepDmP, Switch<Sub>>::new(), &osc0);

            let ((mid_hbm, otrf_p, o_asc_p), (or_e, osc_e)) = s.fold(
                Range {
                    start: t128.start,
                    end: te_prev,
                },
                ((mid_init, otrf0, o_asc0), (or1, osc1)),
                |s, t, ((mh, otrf, o_asc_dm), (or_next, osc_next))| {
                    let o_asc = s.step(&Transfer::<OActScVrfP, Direct<Sub>>::new(), &o_asc_dm);
                    let o_wsc = s.step(&Transfer::<OWScVrfP, Direct<Sub>>::new(), &w_o);
                    let res = s.step(&Transfer::<OutHiddenDmP, Tdma>::new(), (&x_hbm, t));
                    let a_n2 = s.step(&Transfer::<OInDm, Tdma>::new(), (&att, t + 2));
                    let otrf_n = s.step(&Transfer::<OTrfP, Switch<Sub>>::new(), &or_next);
                    let o = s.step(
                        &Contract::<OutHiddenDmP, Direct<Main>>::new(),
                        (&otrf, &o_asc, &w_o, &o_wsc),
                    );
                    let o_asc_n = s.step(&Transfer::<OActScRepDmP, Switch<Sub>>::new(), &osc_next);
                    let osc_n2 = s.step(&Scale::<Fp8Channel, OScDm>::new(), &a_n2);
                    let osc_vn2 = s.step(&Transfer::<OScVrf, Direct<Sub>>::new(), &osc_n2);
                    let oc_n2 = s.step(&Encode::<Fp8Channel, OCodesDm>::new(), (&a_n2, &osc_vn2));
                    let or_n2 = s.step(&Transfer::<ORouteDmP, Tdma>::new(), &oc_n2);
                    let sum = s.step(
                        &Target::<Add, OutHiddenDmP, Direct<Main>>::default(),
                        (&res, &o),
                    );
                    let mh1 = s.step(&Transfer::<MidHbm, Tdma>::new(), (mh, t, &sum));
                    ((mh1, otrf_n, o_asc_n), (or_n2, osc_n2))
                },
            );
            let m0 = s.step(&Transfer::<ActInDm, Tdma>::new(), (&mid_hbm, t128.start));
            let m1 = s.step(
                &Transfer::<ActInDm, Tdma>::new(),
                (&mid_hbm, t128.start + 1),
            );
            let res_p = s.step(&Transfer::<OutHiddenDmP, Tdma>::new(), (&x_hbm, te_prev));
            let res_e = s.step(&Transfer::<OutHiddenDmP, Tdma>::new(), (&x_hbm, te));
            let mn0 = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&m0, &w_nm));
            let msc0 = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &mn0);
            let msc_v0 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &msc0);
            let mc0 = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&mn0, &msc_v0));
            let mr0 = s.step(&Transfer::<ActRouteDm, Tdma>::new(), &mc0);
            let mn1 = s.step(&RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()), (&m1, &w_nm));
            let msc1 = s.step(&Scale::<Fp8Channel, ActScDm>::new(), &mn1);
            let msc_v1 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &msc1);
            let mc1 = s.step(&Encode::<Fp8Channel, ActCodesDm>::new(), (&mn1, &msc_v1));
            let mr1 = s.step(&Transfer::<ActRouteDm, Tdma>::new(), &mc1);
            let o_asc_pv = s.step(&Transfer::<OActScVrfP, Direct<Sub>>::new(), &o_asc_p);
            let o_wsc = s.step(&Transfer::<OWScVrfP, Direct<Sub>>::new(), &w_o);
            let w_gate: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.gate_proj, l);
            let otrf_e = s.step(&Transfer::<OTrfP, Switch<Sub>>::new(), &or_e);
            let o_p = s.step(
                &Contract::<OutHiddenDmP, Direct<Main>>::new(),
                (&otrf_p, &o_asc_pv, &w_o, &o_wsc),
            );
            let o_asc_e = s.step(&Transfer::<OActScRepDmP, Switch<Sub>>::new(), &osc_e);
            let sum_p = s.step(
                &Target::<Add, OutHiddenDmP, Direct<Main>>::default(),
                (&res_p, &o_p),
            );
            let mid_hbm_p = s.step(&Transfer::<MidHbm, Tdma>::new(), (mid_hbm, te_prev, &sum_p));
            let o_asc_ev = s.step(&Transfer::<OActScVrfP, Direct<Sub>>::new(), &o_asc_e);
            let o_e = s.step(
                &Contract::<OutHiddenDmP, Direct<Main>>::new(),
                (&otrf_e, &o_asc_ev, &w_o, &o_wsc),
            );
            let mtrf0 = s.step(&Transfer::<ActTrf, Switch<Sub>>::new(), &mr0);
            let g_asc0 = s.step(&Transfer::<MlpActScDm, Switch<Sub>>::new(), &msc0);
            let sum_e = s.step(
                &Target::<Add, OutHiddenDmP, Direct<Main>>::default(),
                (&res_e, &o_e),
            );
            let mid_all = s.step(&Transfer::<MidHbm, Tdma>::new(), (mid_hbm_p, te, &sum_e));
            let w_up: Handle<S, MlpWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.up_proj, l);

            let ((ch_hbm, sh_hbm), ((mtrf_p, g_asc_p), (mr_e, msc_e))) = s.fold(
                Range {
                    start: t128.start,
                    end: te_prev,
                },
                ((sw_fp8_init, sw_sc_init), ((mtrf0, g_asc0), (mr1, msc1))),
                |s, t, ((ch, sh), ((mtrf, g_asc_dm), (mr_next, msc_next)))| {
                    let g_asc = s.step(&Transfer::<MlpActScVrf, Direct<Sub>>::new(), &g_asc_dm);
                    let g_wsc = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_gate);
                    let m_n2 = s.step(&Transfer::<ActInDm, Tdma>::new(), (&mid_all, t + 2));
                    let g = s.step(
                        &Contract::<MlpOutDm, Direct<Main>>::new(),
                        (&mtrf, &g_asc, &w_gate, &g_wsc),
                    );
                    let mtrf_n = s.step(&Transfer::<ActTrf, Switch<Sub>>::new(), &mr_next);
                    let mn_n2 = s.step(
                        &RmsNorm::<Hidden, EPSILON, Chip, ()>::new(()),
                        (&m_n2, &w_nm),
                    );
                    let u_wsc = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_up);
                    let u = s.step(
                        &Contract::<MlpOutDm, Direct<Main>>::new(),
                        (&mtrf, &g_asc, &w_up, &u_wsc),
                    );
                    let g_asc_n = s.step(&Transfer::<MlpActScDm, Switch<Sub>>::new(), &msc_next);
                    let msc_n2 = s.step(&Scale::<Fp8Channel, ActScDm, Direct<Sub>>::new(), &mn_n2);
                    let msc_vn2 = s.step(&Transfer::<ActScVrf, Direct<Sub>>::new(), &msc_n2);
                    let mc_n2 = s.step(
                        &Encode::<Fp8Channel, ActCodesDm, Direct<Sub>>::new(),
                        (&mn_n2, &msc_vn2),
                    );
                    let mr_n2 = s.step(&Transfer::<ActRouteDm, Tdma>::new(), &mc_n2);
                    let sw = s.step(&SwiGlu, (&g, &u));
                    let da_loc = s.step(&Magnitude::<Intermediate, DAmaxLocDm>::new(), &sw);
                    let da_tr = s.step(&Transfer::<DAmaxTrDm, Switch<Sub>>::new(), &da_loc);
                    let da_cl = s.step(&Max::<Intermediate, DAmaxClDm>::new(), &da_tr);
                    let da_peer = s.step(&Transfer::<DAmaxClDm, ClusterSwap>::new(), &da_cl);
                    let da = s.step(&Max::<Intermediate, DAmaxRepDm>::new(), (&da_cl, &da_peer));
                    let dsc_tr = s.step(&Scale::<Fp8Channel, DAmaxRepDm>::new(), &da);
                    let dsc_dm = s.step(&Transfer::<DScDm, Switch<Sub>>::new(), &dsc_tr);
                    let dsc_v = s.step(&Transfer::<DScEncVrf, Direct<Sub>>::new(), &dsc_dm);
                    let dc = s.step(&Encode::<Fp8Channel, DCodesDm>::new(), (&sw, &dsc_v));
                    let dsc_w = s.step(&Transfer::<DScWriteDm, Switch<Sub>>::new(), &dsc_tr);
                    let ch1 = s.step(&Transfer::<SwFp8Hbm, Tdma>::new(), (ch, t, &dc));
                    let sh1 = s.step(&Transfer::<RowScHbm, Tdma>::new(), (sh, t, &dsc_w));
                    ((ch1, sh1), ((mtrf_n, g_asc_n), (mr_n2, msc_n2)))
                },
            );
            let w_down: Handle<S, DownWeightDm> =
                load_scaled::<_, _, _, _, _, L>(s, &stack.mlp.down_proj, l);
            let g_asc_pv = s.step(&Transfer::<MlpActScVrf, Direct<Sub>>::new(), &g_asc_p);
            let g_wsc_p = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_gate);
            let g_p = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf_p, &g_asc_pv, &w_gate, &g_wsc_p),
            );
            let mtrf_e = s.step(&Transfer::<ActTrf, Switch<Sub>>::new(), &mr_e);
            let g_asc_e = s.step(&Transfer::<MlpActScDm, Switch<Sub>>::new(), &msc_e);
            let u_wsc_p = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_up);
            let u_p = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf_p, &g_asc_pv, &w_up, &u_wsc_p),
            );
            let (dc_p, dsc_p) = swiglu_quant(s, &g_p, &u_p);
            let ch_p = s.step(&Transfer::<SwFp8Hbm, Tdma>::new(), (ch_hbm, te_prev, &dc_p));
            let sh_p = s.step(
                &Transfer::<RowScHbm, Tdma>::new(),
                (sh_hbm, te_prev, &dsc_p),
            );
            let g_asc_ev = s.step(&Transfer::<MlpActScVrf, Direct<Sub>>::new(), &g_asc_e);
            let g_wsc_e = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_gate);
            let d_in0 = s.step(&Transfer::<DLoadCodesDm, Tdma>::new(), (&ch_p, t128.start));
            let d_asc0 = s.step(&Transfer::<DActScDm, Tdma>::new(), (&sh_p, t128.start));
            let d_in1 = s.step(
                &Transfer::<DLoadCodesDm, Tdma>::new(),
                (&ch_p, t128.start + 1),
            );
            let g_e = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf_e, &g_asc_ev, &w_gate, &g_wsc_e),
            );
            let u_wsc_e = s.step(&Transfer::<MlpWScVrf, Direct<Sub>>::new(), &w_up);
            let u_e = s.step(
                &Contract::<MlpOutDm, Direct<Main>>::new(),
                (&mtrf_e, &g_asc_ev, &w_up, &u_wsc_e),
            );
            let (dc_e, dsc_e) = swiglu_quant(s, &g_e, &u_e);
            let sw_fp8_all = s.step(&Transfer::<SwFp8Hbm, Tdma>::new(), (ch_p, te, &dc_e));
            let sw_sc_all = s.step(&Transfer::<RowScHbm, Tdma>::new(), (sh_p, te, &dsc_e));
            let d_trf0 = s.step(&Transfer::<DTrf, Direct<Sub>>::new(), &d_in0);
            let (xh_m, d_trf_p, d_asc_p, d_in_e) = s.fold(
                Range {
                    start: t128.start,
                    end: te_prev,
                },
                (x_hbm, d_trf0, d_asc0, d_in1),
                |s, t, (xh, d_trf, d_asc_dm, d_in_next)| {
                    let d_asc = s.step(&Transfer::<DActScVrf, Direct<Sub>>::new(), &d_asc_dm);
                    let d_wsc = s.step(&Transfer::<DownWScVrf, Direct<Sub>>::new(), &w_down);
                    let res = s.step(&Transfer::<OutHiddenDm, Tdma>::new(), (&mid_all, t));
                    let d_asc_n = s.step(&Transfer::<DActScDm, Tdma>::new(), (&sw_sc_all, t + 1));
                    let d = s.step(
                        &Contract::<OutHiddenDm, Direct<Main>>::new(),
                        (&d_trf, &d_asc, &w_down, &d_wsc),
                    );
                    let d_trf_n = s.step(&Transfer::<DTrf, Direct<Sub>>::new(), &d_in_next);
                    let sum = s.step(
                        &Target::<Add, OutHiddenDm, Direct<Main>>::default(),
                        (&res, &d),
                    );
                    let xh1 = s.step(&Transfer::<HiddenHbm, Tdma>::new(), (xh, t, &sum));
                    let d_in_n2 =
                        s.step(&Transfer::<DLoadCodesDm, Tdma>::new(), (&sw_fp8_all, t + 2));
                    (xh1, d_trf_n, d_asc_n, d_in_n2)
                },
            );
            let d_asc_pv = s.step(&Transfer::<DActScVrf, Direct<Sub>>::new(), &d_asc_p);
            let d_wsc = s.step(&Transfer::<DownWScVrf, Direct<Sub>>::new(), &w_down);
            let res_p = s.step(&Transfer::<OutHiddenDm, Tdma>::new(), (&mid_all, te_prev));
            let d_asc_e = s.step(&Transfer::<DActScDm, Tdma>::new(), (&sw_sc_all, te));
            let res_e = s.step(&Transfer::<OutHiddenDm, Tdma>::new(), (&mid_all, te));
            let (w_q_n, w_k_n, w_v_n) = s.branch(
                Condition::HasNext {
                    index: l,
                    range: layers,
                },
                (),
                |s, ()| {
                    let next = l + 1;
                    let wqn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.query.0, next);
                    let wkn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.key.0, next);
                    let wvn = load_scaled::<_, _, _, _, _, L>(s, &qkv.projection.value.0, next);
                    (wqn, wkn, wvn)
                },
                |s, ()| (s.empty(), s.empty(), s.empty()),
            );
            let d_p = s.step(
                &Contract::<OutHiddenDm, Direct<Main>>::new(),
                (&d_trf_p, &d_asc_pv, &w_down, &d_wsc),
            );
            let d_trf_e = s.step(&Transfer::<DTrf, Direct<Sub>>::new(), &d_in_e);
            let sum_p = s.step(
                &Target::<Add, OutHiddenDm, Direct<Main>>::default(),
                (&res_p, &d_p),
            );
            let xh_e = s.step(&Transfer::<HiddenHbm, Tdma>::new(), (xh_m, te_prev, &sum_p));
            let d_asc_ev = s.step(&Transfer::<DActScVrf, Direct<Sub>>::new(), &d_asc_e);
            let d_e = s.step(
                &Contract::<OutHiddenDm, Direct<Main>>::new(),
                (&d_trf_e, &d_asc_ev, &w_down, &d_wsc),
            );
            let sum_e = s.step(
                &Target::<Add, OutHiddenDm, Direct<Main>>::default(),
                (&res_e, &d_e),
            );
            let x_next = s.step(&Transfer::<HiddenHbm, Tdma>::new(), (xh_e, te, &sum_e));
            ((x_next, cache1), (w_q_n, w_k_n, w_v_n))
        },
    );
    (out_hbm, cache_out)
}

#[allow(clippy::too_many_arguments)]
pub fn run<'c, 'w, S: Sequencer, const L: usize>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    stack: &super::Layer<Layered<L, S::Mem>>,
    input: Handle<S, HiddenHbm>,
    rot_low: &Handle<S, RotHbm>,
    rot_high: &Handle<S, RotHbm>,
    cache: Handle<S, LayerCache<'c>>,
    work: &Handle<S, LayerWork<'w>>,
) -> Handle<S, HiddenHbm> {
    let (out, _cache) = s.branch(
        Condition::AtMost {
            range: rows,
            threshold: 32,
        },
        (input, cache),
        |s, (x, c)| run_small(s, layers, rows, stack, x, rot_low, rot_high, c, work),
        |s, (x, c)| {
            s.branch(
                Condition::AtMost {
                    range: rows,
                    threshold: 128,
                },
                (x, c),
                |s, (x, c)| run_medium(s, layers, rows, stack, x, rot_low, rot_high, c, work),
                |s, (x, c)| run_prefill(s, layers, rows, stack, x, rot_low, rot_high, c, work),
            )
        },
    );
    out
}
