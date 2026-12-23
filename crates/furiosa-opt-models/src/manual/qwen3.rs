#![allow(
    unused_imports,
    unused_variables,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use crate::models::qwen3::{Groups, Head, Heads, Hidden, Intermediate, QWidth, Reach, RowCap};
use crate::ops::prelude::ClusterSwap;
use crate::ops::prelude::*;
use crate::ops::scaled::Fp8ChannelHbm;
use crate::schedule::prelude::*;
use furiosa_opt_std::prelude::*;

axes![
    RowTile32 = 32,
    RowTile128 = 128,
    SwTiles = 8,
    OutGroups = 8,
    OutGroups4 = 4
];

pub mod mapping {
    use super::*;

    pub type ClRep = m![2];
    pub type ClQ = m![Heads / 4];
    pub type ClO = m![Hidden / 2048];
    pub type ClInter = m![Intermediate / 6144];
    pub type ClDown = m![Hidden / 2048];

    pub type QS = m![Heads % 4, Groups / 2, Hidden / 128];
    pub type QE = m![Groups % 2, Head, Hidden % 128];
    pub type QScS = m![Heads % 4, Groups, 16];
    pub type QWeightHbm = Fp8ChannelHbm<m![{ ClQ }, { QS }, { QE }], m![Heads, Groups, Head]>;
    pub type QWeightDm = Scaled<
        DmTensor<f8e4m3, m![1], ClQ, QS, QE>,
        DmTensor<f32, m![1], ClQ, QScS, m![Head]>,
        Fp8Channel,
    >;
    pub type QSP = m![2, Heads % 4, Hidden / 128];
    pub type QEP = m![Groups, Head, Hidden % 128];
    pub type QScSP = m![2, Heads % 4, Groups, 8];
    pub type QWeightDmP = Scaled<
        DmTensor<f8e4m3, m![1], ClQ, QSP, QEP>,
        DmTensor<f32, m![1], ClQ, QScSP, m![Head]>,
        Fp8Channel,
    >;

    pub type KvS = m![Heads % 4, Hidden / 128];
    pub type KvDmS = m![1 # 2, Heads % 4, Hidden / 128];
    pub type KvScS = m![1 # 2, Heads % 4, 32];
    pub type KvDmSP = m![2, Heads % 4, Hidden / 128];
    pub type KvScSP = m![2, Heads % 4, 32];
    pub type KvWeightHbm = Fp8ChannelHbm<m![{ ClQ }, { KvS }, Head, Hidden % 128], m![Heads, Head]>;
    pub type KvWeightDm = Scaled<
        DmTensor<f8e4m3, m![1], ClQ, KvDmS, m![Head, Hidden % 128]>,
        DmTensor<f32, m![1], ClQ, KvScS, m![Head]>,
        Fp8Channel,
    >;
    pub type KvWeightDmP = Scaled<
        DmTensor<f8e4m3, m![1], ClQ, KvDmSP, m![Head, Hidden % 128]>,
        DmTensor<f32, m![1], ClQ, KvScSP, m![Head]>,
        Fp8Channel,
    >;

    pub type OS = m![Hidden % 2048 / 256, QWidth / 128];
    pub type OE = m![Hidden % 256, QWidth % 128];
    pub type OutScS = m![Hidden % 2048 / 128, 16];
    pub type OWeightHbm = Fp8ChannelHbm<m![{ ClO }, { OS }, { OE }], m![Hidden]>;
    pub type OWeightDm = Scaled<
        DmTensor<f8e4m3, m![1], ClO, OS, OE>,
        DmTensor<f32, m![1], ClO, OutScS, m![Hidden % 128]>,
        Fp8Channel,
    >;
    pub type OSP = m![2, Hidden % 2048 / 512, QWidth / 128];
    pub type OEP = m![Hidden % 512, QWidth % 128];
    pub type OutScSP = m![2, Hidden % 2048 / 128, 8];
    pub type OWeightDmP = Scaled<
        DmTensor<f8e4m3, m![1], ClO, OSP, OEP>,
        DmTensor<f32, m![1], ClO, OutScSP, m![Hidden % 128]>,
        Fp8Channel,
    >;

    pub type MlpS = m![Intermediate % 6144 / 768, Hidden / 128];
    pub type MlpE = m![Intermediate % 768, Hidden % 128];
    pub type MlpScS = m![Intermediate % 6144 / 768, Intermediate % 768 / 384, 16];
    pub type MlpWeightHbm = Fp8ChannelHbm<m![{ ClInter }, { MlpS }, { MlpE }], m![Intermediate]>;
    pub type MlpWeightDm = Scaled<
        DmTensor<f8e4m3, m![1], ClInter, MlpS, MlpE>,
        DmTensor<f32, m![1], ClInter, MlpScS, m![Intermediate % 384]>,
        Fp8Channel,
    >;

    pub type DownS = m![Hidden % 2048 / 512, Intermediate / 192];
    pub type DownE = m![Hidden % 512, Intermediate % 192];
    pub type DownWeightHbm = Fp8ChannelHbm<m![{ ClDown }, { DownS }, { DownE }], m![Hidden]>;
    pub type DownWeightDm = Scaled<
        DmTensor<f8e4m3, m![1], ClDown, DownS, DownE>,
        DmTensor<f32, m![1], ClDown, OutScS, m![Hidden % 128]>,
        Fp8Channel,
    >;

    pub type DownSI = m![Hidden / 512, Intermediate % 6144 / 192];
    pub type DownEI = m![Hidden % 512, Intermediate % 192];
    pub type DownScSI = m![Hidden / 256, 16];
    pub type DownWeightDmI = Scaled<
        DmTensor<f8e4m3, m![1], ClInter, DownSI, DownEI>,
        DmTensor<f32, m![1], ClInter, DownScSI, m![Hidden % 256]>,
        Fp8Channel,
    >;

    pub type QRowsHbm = HbmTensor<bf16, m![1], m![Reach, Heads, Groups, Head]>;
    pub type KvRowsHbm = HbmTensor<bf16, m![1], m![Reach, Heads, Head]>;
    pub type MidHbm = HbmTensor<
        bf16,
        m![1],
        m![
            SwTiles,
            Hidden / 128,
            RowTile128 / 8,
            RowTile128 % 8,
            Hidden % 128
        ],
    >;
    pub type ActFp8Hbm128 = HbmTensor<
        f8e4m3,
        m![1],
        m![
            SwTiles,
            Hidden / 128,
            RowTile128 / 8,
            RowTile128 % 8,
            Hidden % 128
        ],
    >;
    pub type OFp8Hbm128 = HbmTensor<
        f8e4m3,
        m![1],
        m![
            SwTiles,
            QWidth / 128,
            RowTile128 / 8,
            RowTile128 % 8,
            QWidth % 128
        ],
    >;
    pub type SwFp8Hbm = HbmTensor<
        f8e4m3,
        m![1],
        m![
            SwTiles,
            Intermediate / 384,
            RowTile128 / 8,
            RowTile128 % 8,
            Intermediate % 384
        ],
    >;
    pub type RowScHbm = HbmTensor<f32, m![1], m![RowCap, 1]>;

    pub type NormGainDm =
        DmTensor<bf16, m![1], ClRep, m![RowTile128 / 8, Hidden / 256], m![Hidden % 256]>;
    pub type QStoreS = m![Heads % 4, Groups, RowTile128 / 8];
    pub type KvStoreS = m![1 # 2, Heads % 4, RowTile128 / 8 # 32];
    pub type OutHiddenS = m![Hidden % 2048 / 128, RowTile128 / 8];
    pub type DownOutS128 = m![Hidden / 256, RowTile128 / 8];
    pub type MlpOutS = m![
        Intermediate % 6144 / 768,
        Intermediate % 768 / 384,
        RowTile128 / 8
    ];
    pub type QScaleS = m![OutGroups, Groups % 2, RowTile128 / 8];
    pub type KvScaleS = m![OutGroups, RowTile128 / 8 # 32];
    pub type MlpScaleS = m![OutGroups, Intermediate % 768 / 384, RowTile128 / 8];

    pub type QStoreSP = m![RowTile128 / 64, Heads % 4, Groups, RowTile128 % 64 / 8];
    pub type KvStoreSP = m![RowTile128 / 64, Heads % 4, 1 # 4, RowTile128 % 64 / 8];
    pub type OutHiddenSP = m![RowTile128 / 64, Hidden % 2048 / 128, RowTile128 % 64 / 8];
    pub type QScaleSP = m![RowTile128 / 64, OutGroups4, Groups, RowTile128 % 64 / 8];
    pub type KvScaleSP = m![RowTile128 / 64, OutGroups4, 1 # 4, RowTile128 % 64 / 8];
    pub type QNormDmP = DmTensor<bf16, m![1], ClQ, QStoreSP, m![Head]>;
    pub type KNormDmP = DmTensor<bf16, m![1], ClQ, KvStoreSP, m![Head]>;
    pub type QWScVrfP = VrfTensor<f32, m![1], ClRep, QScaleSP, m![Head]>;
    pub type KvWScVrfP = VrfTensor<f32, m![1], ClRep, KvScaleSP, m![Head]>;
    pub type OWScVrfP = VrfTensor<f32, m![1], ClO, OutHiddenSP, m![Hidden % 128]>;
    pub type ActRouteDmP = DmTensor<
        f8e4m3,
        m![1],
        ClRep,
        m![RowTile128 / 64, RowTile128 % 64 / 8 % 4, Hidden / 128],
        m![RowTile128 % 8, RowTile128 % 64 / 32, Hidden % 128],
    >;
    pub type ActTrfP = TrfTensor<
        f8e4m3,
        m![1],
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
    pub type QActScDmP = DmTensor<
        f32,
        m![1],
        ClRep,
        m![RowTile128 / 64, 16, RowTile128 % 64 / 8],
        m![RowTile128 % 8],
    >;
    pub type QActScVrfP = VrfTensor<f32, m![1], ClRep, QScaleSP, m![RowTile128 % 8]>;
    pub type KvActScVrfP = VrfTensor<f32, m![1], ClRep, KvScaleSP, m![RowTile128 % 8]>;
    pub type QStoreDmP = DmTensor<bf16, m![1], ClQ, QStoreSP, m![RowTile128 % 8, Head]>;
    pub type KvStoreDmP = DmTensor<bf16, m![1], ClQ, KvStoreSP, m![RowTile128 % 8, Head]>;
    pub type RopeCoeffDmP = DmTensor<
        bf16,
        m![1],
        ClRep,
        m![RowTile128 / 64, 16, RowTile128 % 64 / 8],
        m![RowTile128 % 8, Head],
    >;
    pub type ORouteDmP = DmTensor<
        f8e4m3,
        m![1],
        ClO,
        m![RowTile128 / 64, RowTile128 % 64 / 8 % 4, QWidth / 128],
        m![RowTile128 % 8, RowTile128 % 64 / 32, QWidth % 128],
    >;
    pub type OTrfP = TrfTensor<
        f8e4m3,
        m![1],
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
    pub type OActScRepDmP = DmTensor<
        f32,
        m![1],
        ClRep,
        m![RowTile128 / 64, 16, RowTile128 % 64 / 8],
        m![RowTile128 % 8],
    >;
    pub type OActScVrfP = VrfTensor<f32, m![1], ClO, OutHiddenSP, m![RowTile128 % 8]>;
    pub type OutHiddenDmP =
        DmTensor<bf16, m![1], ClO, OutHiddenSP, m![RowTile128 % 8, Hidden % 128]>;

    pub type QNormDm = DmTensor<bf16, m![1], ClQ, QStoreS, m![Head]>;
    pub type KNormDm = DmTensor<bf16, m![1], ClQ, KvStoreS, m![Head]>;
    pub type QWScVrf = VrfTensor<f32, m![1], ClRep, QScaleS, m![Head]>;
    pub type KvWScVrf = VrfTensor<f32, m![1], ClRep, KvScaleS, m![Head]>;
    pub type OWScVrf = VrfTensor<f32, m![1], ClO, OutHiddenS, m![Hidden % 128]>;
    pub type MlpWScVrf = VrfTensor<f32, m![1], ClRep, MlpScaleS, m![Intermediate % 384]>;
    pub type DownWScVrf = VrfTensor<f32, m![1], ClDown, OutHiddenS, m![Hidden % 128]>;
    pub type DownWScVrfI = VrfTensor<f32, m![1], ClInter, DownOutS128, m![Hidden % 256]>;

    pub type ActInS = m![RowTile128 / 8, Hidden / 256];
    pub type ActInDm = DmTensor<bf16, m![1], ClRep, ActInS, m![RowTile128 % 8, Hidden % 256]>;
    pub type ActScDm = DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
    pub type ActScWriteDm =
        DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 1 # 16], m![RowTile128 % 8]>;
    pub type ActScVrf = VrfTensor<f32, m![1], ClRep, ActInS, m![RowTile128 % 8]>;
    pub type ActCodesDm = DmTensor<f8e4m3, m![1], ClRep, ActInS, m![RowTile128 % 8, Hidden % 256]>;
    pub type ActRouteDm = DmTensor<
        f8e4m3,
        m![1],
        ClRep,
        m![RowTile128 / 8 % 8, Hidden / 128],
        m![RowTile128 % 8, RowTile128 / 64, Hidden % 128],
    >;
    pub type ActTrf = TrfTensor<
        f8e4m3,
        m![1],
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
    pub type ActLoad128 = DmTensor<
        f8e4m3,
        m![1],
        ClRep,
        m![OutGroups, Hidden / 128],
        m![RowTile128 % 8, RowTile128 / 8, Hidden % 128],
    >;
    pub type ActTrfDirect128 = TrfTensor<
        f8e4m3,
        m![1],
        ClRep,
        m![OutGroups, Hidden / 128],
        m![RowTile128 % 8],
        m![RowTile128 / 8, Hidden % 128],
    >;
    pub type QActScDm = DmTensor<f32, m![1], ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type QActScVrf = VrfTensor<f32, m![1], ClRep, QScaleS, m![RowTile128 % 8]>;
    pub type KvActScVrf = VrfTensor<f32, m![1], ClRep, KvScaleS, m![RowTile128 % 8]>;
    pub type QStoreDm = DmTensor<bf16, m![1], ClQ, QStoreS, m![RowTile128 % 8, Head]>;
    pub type KvStoreDm = DmTensor<bf16, m![1], ClQ, KvStoreS, m![RowTile128 % 8, Head]>;

    pub type OInS = m![RowTile128 / 8, QWidth / 256];
    pub type OInDm = DmTensor<bf16, m![1], ClRep, OInS, m![RowTile128 % 8, QWidth % 256]>;
    pub type OScDm = DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
    pub type OScWriteDm =
        DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 1 # 16], m![RowTile128 % 8]>;
    pub type OScVrf = VrfTensor<f32, m![1], ClRep, OInS, m![RowTile128 % 8]>;
    pub type OCodesDm = DmTensor<f8e4m3, m![1], ClRep, OInS, m![RowTile128 % 8, QWidth % 256]>;
    pub type ORouteDm = DmTensor<
        f8e4m3,
        m![1],
        ClO,
        m![RowTile128 / 8 % 8, QWidth / 128],
        m![RowTile128 % 8, RowTile128 / 64, QWidth % 128],
    >;
    pub type OTrf = TrfTensor<
        f8e4m3,
        m![1],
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
    pub type OLoad128 =
        DmTensor<f8e4m3, m![1], ClO, OS, m![RowTile128 % 8, RowTile128 / 8, QWidth % 128]>;
    pub type OTrfDirect128 =
        TrfTensor<f8e4m3, m![1], ClO, OS, m![RowTile128 % 8], m![RowTile128 / 8, QWidth % 128]>;
    pub type OActScDm = DmTensor<f32, m![1], ClO, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type OActScRepDm = DmTensor<f32, m![1], ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type OActScVrf = VrfTensor<f32, m![1], ClO, OutHiddenS, m![RowTile128 % 8]>;
    pub type OutHiddenDm = DmTensor<bf16, m![1], ClO, OutHiddenS, m![RowTile128 % 8, Hidden % 128]>;

    pub type MlpActScDm = DmTensor<f32, m![1], ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type MlpActScVrf = VrfTensor<f32, m![1], ClRep, MlpScaleS, m![RowTile128 % 8]>;
    pub type MlpOutDm =
        DmTensor<bf16, m![1], ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % 384]>;
    pub type DAmaxLocDm = DmTensor<f32, m![1], ClInter, MlpOutS, m![RowTile128 % 8]>;
    pub type DAmaxTrDm = DmTensor<
        f32,
        m![1],
        ClInter,
        m![RowTile128 / 8, Intermediate % 6144 / 384],
        m![RowTile128 % 8],
    >;
    pub type DAmaxClDm = DmTensor<f32, m![1], ClInter, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
    pub type DAmaxRepDm = DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 16], m![RowTile128 % 8]>;
    pub type DScWriteDm =
        DmTensor<f32, m![1], ClRep, m![RowTile128 / 8, 1 # 16], m![RowTile128 % 8]>;
    pub type DScDm = DmTensor<f32, m![1], ClRep, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type DScEncVrf = VrfTensor<f32, m![1], ClInter, MlpOutS, m![RowTile128 % 8]>;
    pub type DCodesDm =
        DmTensor<f8e4m3, m![1], ClInter, MlpOutS, m![RowTile128 % 8, Intermediate % 384]>;
    pub type DLoadCodesDm = DmTensor<
        f8e4m3,
        m![1],
        ClDown,
        m![4, Intermediate / 192],
        m![RowTile128 % 8, RowTile128 / 8, Intermediate % 192],
    >;
    pub type DTrf = TrfTensor<
        f8e4m3,
        m![1],
        ClDown,
        DownS,
        m![RowTile128 % 8],
        m![RowTile128 / 8, Intermediate % 192],
    >;
    pub type DActScDm = DmTensor<f32, m![1], ClDown, m![16, RowTile128 / 8], m![RowTile128 % 8]>;
    pub type DActScVrf = VrfTensor<f32, m![1], ClDown, OutHiddenS, m![RowTile128 % 8]>;

    pub type DRoute128I = DmTensor<
        f8e4m3,
        m![1],
        ClInter,
        m![RowTile128 / 8 % 8, Intermediate % 6144 / 192],
        m![RowTile128 % 8, RowTile128 / 64, Intermediate % 192],
    >;
    pub type DTrf128I = TrfTensor<
        f8e4m3,
        m![1],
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
    pub type DActScVrf128I = VrfTensor<f32, m![1], ClInter, DownOutS128, m![RowTile128 % 8]>;
    pub type DownPart128 =
        DmTensor<bf16, m![1], ClInter, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;
    pub type DownFull128 =
        DmTensor<bf16, m![1], ClRep, DownOutS128, m![RowTile128 % 8, Hidden % 256]>;

    pub type NormGain32 =
        DmTensor<bf16, m![1], ClRep, m![RowTile32 / 8, 2, Hidden / 128], m![Hidden % 128]>;
    pub type QStoreS32 = m![Heads % 4, Groups, RowTile32 / 8 # 16];
    pub type KvStoreS32 = m![1 # 2, Heads % 4, RowTile32 / 8 # 32];
    pub type OutHiddenS32 = m![Hidden % 2048 / 128, RowTile32 / 8 # 16];
    pub type DownOutS32 = m![Hidden / 256, RowTile32 / 8 # 16];
    pub type MlpOutS32 =
        m![Intermediate % 6144 / 768, Intermediate % 768 / 384, RowTile32 / 8 # 16];
    pub type QScaleS32 = m![OutGroups, Groups % 2, RowTile32 / 8 # 16];
    pub type KvScaleS32 = m![OutGroups, RowTile32 / 8 # 32];
    pub type MlpScaleS32 = m![OutGroups, Intermediate % 768 / 384, RowTile32 / 8 # 16];

    pub type QNorm32 = DmTensor<bf16, m![1], ClQ, QStoreS32, m![Head]>;
    pub type KNorm32 = DmTensor<bf16, m![1], ClQ, KvStoreS32, m![Head]>;
    pub type QWSc32 = VrfTensor<f32, m![1], ClRep, QScaleS32, m![Head]>;
    pub type KvWSc32 = VrfTensor<f32, m![1], ClRep, KvScaleS32, m![Head]>;
    pub type OWSc32 = VrfTensor<f32, m![1], ClO, OutHiddenS32, m![Hidden % 128]>;
    pub type MlpWSc32 = VrfTensor<f32, m![1], ClRep, MlpScaleS32, m![Intermediate % 384]>;
    pub type DownWSc32I = VrfTensor<f32, m![1], ClInter, DownOutS32, m![Hidden % 256]>;

    pub type ActInS32 = m![RowTile32 / 8, 2, Hidden / 128];
    pub type ActIn32 = DmTensor<bf16, m![1], ClRep, ActInS32, m![RowTile32 % 8, Hidden % 128]>;
    pub type ActSc32 = DmTensor<f32, m![1], ClRep, m![RowTile32 / 8, 64], m![RowTile32 % 8]>;
    pub type ActScVrf32 = VrfTensor<f32, m![1], ClRep, ActInS32, m![RowTile32 % 8]>;
    pub type ActCodes32 = DmTensor<f8e4m3, m![1], ClRep, ActInS32, m![RowTile32 % 8, Hidden % 128]>;
    pub type ActTrf32 = TrfTensor<
        f8e4m3,
        m![1],
        ClRep,
        m![OutGroups, Hidden / 128],
        m![RowTile32 % 8],
        m![Hidden % 128 / 32, RowTile32 / 8, Hidden % 32],
    >;
    pub type QActScDm32 = DmTensor<f32, m![1], ClRep, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
    pub type QActScVrf32 = VrfTensor<f32, m![1], ClRep, QScaleS32, m![RowTile32 % 8]>;
    pub type KvActScVrf32 = VrfTensor<f32, m![1], ClRep, KvScaleS32, m![RowTile32 % 8]>;
    pub type QStore32 = DmTensor<bf16, m![1], ClQ, QStoreS32, m![RowTile32 % 8, Head]>;
    pub type KvStore32 = DmTensor<bf16, m![1], ClQ, KvStoreS32, m![RowTile32 % 8, Head]>;

    pub type OInS32 = m![RowTile32 / 8, 2, QWidth / 128];
    pub type OIn32 = DmTensor<bf16, m![1], ClO, OInS32, m![RowTile32 % 8, QWidth % 128]>;
    pub type OSc32 = DmTensor<f32, m![1], ClO, m![RowTile32 / 8, 64], m![RowTile32 % 8]>;
    pub type OScVrf32 = VrfTensor<f32, m![1], ClO, OInS32, m![RowTile32 % 8]>;
    pub type OCodes32 = DmTensor<f8e4m3, m![1], ClO, OInS32, m![RowTile32 % 8, QWidth % 128]>;
    pub type OTrf32 = TrfTensor<
        f8e4m3,
        m![1],
        ClO,
        OS,
        m![RowTile32 % 8],
        m![QWidth % 128 / 32, RowTile32 / 8, QWidth % 32],
    >;
    pub type OActScDm32 = DmTensor<f32, m![1], ClO, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
    pub type OActScVrf32 = VrfTensor<f32, m![1], ClO, OutHiddenS32, m![RowTile32 % 8]>;
    pub type OutHidden32 =
        DmTensor<bf16, m![1], ClO, OutHiddenS32, m![RowTile32 % 8, Hidden % 128]>;

    pub type MlpActScDm32 = DmTensor<f32, m![1], ClRep, m![64, RowTile32 / 8], m![RowTile32 % 8]>;
    pub type MlpActScVrf32 = VrfTensor<f32, m![1], ClRep, MlpScaleS32, m![RowTile32 % 8]>;
    pub type MlpOut32 =
        DmTensor<bf16, m![1], ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % 384]>;
    pub type DAmaxLoc32 = DmTensor<f32, m![1], ClInter, MlpOutS32, m![RowTile32 % 8]>;
    pub type DAmaxTr32 = DmTensor<
        f32,
        m![1],
        ClInter,
        m![RowTile32 / 8 # 16, Intermediate % 6144 / 384],
        m![RowTile32 % 8],
    >;
    pub type DAmaxCl32 =
        DmTensor<f32, m![1], ClInter, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
    pub type DAmaxRep32 =
        DmTensor<f32, m![1], ClRep, m![RowTile32 / 8 # 16, 16], m![RowTile32 % 8]>;
    pub type DScDm32 = DmTensor<f32, m![1], ClRep, m![16, RowTile32 / 8 # 16], m![RowTile32 % 8]>;
    pub type DScEncVrf32 = VrfTensor<f32, m![1], ClInter, MlpOutS32, m![RowTile32 % 8]>;
    pub type DCodes32 =
        DmTensor<f8e4m3, m![1], ClInter, MlpOutS32, m![RowTile32 % 8, Intermediate % 384]>;
    pub type DRoute32I = DmTensor<
        f8e4m3,
        m![1],
        ClInter,
        m![RowTile32 / 8 # 8, Intermediate % 6144 / 192],
        m![RowTile32 % 8, Intermediate % 192],
    >;
    pub type DTrf32I = TrfTensor<
        f8e4m3,
        m![1],
        ClInter,
        DownSI,
        m![RowTile32 % 8],
        m![Intermediate % 192 / 32, RowTile32 / 8, Intermediate % 32],
    >;
    pub type DActScVrf32I = VrfTensor<f32, m![1], ClInter, DownOutS32, m![RowTile32 % 8]>;
    pub type DownPart32 =
        DmTensor<bf16, m![1], ClInter, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;
    pub type DownFull32 = DmTensor<bf16, m![1], ClRep, DownOutS32, m![RowTile32 % 8, Hidden % 256]>;
}

fn swiglu_quant_128<S: Sequencer>(
    s: &mut S,
    g: &Handle<S, mapping::MlpOutDm>,
    u: &Handle<S, mapping::MlpOutDm>,
) -> (Handle<S, mapping::DCodesDm>, Handle<S, mapping::DScWriteDm>) {
    let sw = s.op(SwiGlu::new(), (g, u));
    let da_loc = s.op(Magnitude::<Intermediate, mapping::DAmaxLocDm>::new(), &sw);
    let da_tr = s.op(Transfer::<mapping::DAmaxTrDm, Switch<Sub>>::new(), &da_loc);
    let da_cl = s.op(Max::<Intermediate, mapping::DAmaxClDm>::new(), &da_tr);
    let da_peer = s.op(Transfer::<mapping::DAmaxClDm, ClusterSwap>::new(), &da_cl);
    let da = s.op(
        Max::<Intermediate, mapping::DAmaxRepDm>::new(),
        (&da_cl, &da_peer),
    );
    let dsc_tr = s.op(Scale::<Fp8Channel, mapping::DAmaxRepDm>::new(), &da);
    let dsc_dm = s.op(Transfer::<mapping::DScDm, Switch<Sub>>::new(), &dsc_tr);
    let dsc_v = s.op(Transfer::<mapping::DScEncVrf, Direct<Sub>>::new(), &dsc_dm);
    let dc = s.op(
        Encode::<Fp8Channel, mapping::DCodesDm>::new(),
        (&sw, &dsc_v),
    );
    let dsc_w = s.op(Transfer::<mapping::DScWriteDm, Switch<Sub>>::new(), &dsc_tr);
    (dc, dsc_w)
}

pub fn forward<S: Sequencer, I0, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11, I12, I13, I14, I15>(
    s: &mut S,
    layers: Range<Layer>,
    rows: Range<Row>,
    v0: Handle<S, I0>,
    v1: Handle<S, I1>,
    v2: Handle<S, I2>,
    v3: Handle<S, I3>,
    v4: Handle<S, I4>,
    v5: Handle<S, I5>,
    v6: Handle<S, I6>,
    v7: Handle<S, I7>,
    v8: Handle<S, I8>,
    v9: Handle<S, I9>,
    v10: Handle<S, I10>,
    v11: Handle<S, I11>,
    v12: Handle<S, I12>,
    v13: Handle<S, I13>,
    v14: Handle<S, I14>,
    v15: Handle<S, I15>,
) -> Handle<S, I11>
where
    I0: TensorDesc,
    I1: TensorDesc,
    I2: TensorDesc,
    I3: TensorDesc,
    I4: TensorDesc,
    I5: TensorDesc,
    I6: TensorDesc,
    I7: TensorDesc,
    I8: TensorDesc,
    I9: TensorDesc,
    I10: TensorDesc,
    I11: SingleTensor,
    I12: TensorDesc,
    I13: TensorDesc,
    I14: SingleTensor,
    I15: TensorDesc,
    Transfer<mapping::NormGainDm, Tdma>: for<'a> Op<(&'a I0, usize), Output = mapping::NormGainDm>
        + for<'a> DescribeOp<(&'a I0, usize)>
        + for<'a> Op<(&'a I7, usize), Output = mapping::NormGainDm>
        + for<'a> DescribeOp<(&'a I7, usize)>,
    Transfer<mapping::NormGain32, Tdma>: for<'a> Op<(&'a I0, usize), Output = mapping::NormGain32>
        + for<'a> DescribeOp<(&'a I0, usize)>
        + for<'a> Op<(&'a I7, usize), Output = mapping::NormGain32>
        + for<'a> DescribeOp<(&'a I7, usize)>,
    Transfer<mapping::QNormDm, Tdma>: for<'a> Op<(&'a I1, usize), Output = mapping::QNormDm>
        + for<'a> DescribeOp<(&'a I1, usize)>,
    Transfer<mapping::KNormDm, Tdma>: for<'a> Op<(&'a I2, usize), Output = mapping::KNormDm>
        + for<'a> DescribeOp<(&'a I2, usize)>,
    Transfer<mapping::QNormDmP, Tdma>: for<'a> Op<(&'a I1, usize), Output = mapping::QNormDmP>
        + for<'a> DescribeOp<(&'a I1, usize)>,
    Transfer<mapping::KNormDmP, Tdma>: for<'a> Op<(&'a I2, usize), Output = mapping::KNormDmP>
        + for<'a> DescribeOp<(&'a I2, usize)>,
    Transfer<mapping::QNorm32, Tdma>: for<'a> Op<(&'a I1, usize), Output = mapping::QNorm32>
        + for<'a> DescribeOp<(&'a I1, usize)>,
    Transfer<mapping::KNorm32, Tdma>: for<'a> Op<(&'a I2, usize), Output = mapping::KNorm32>
        + for<'a> DescribeOp<(&'a I2, usize)>,
    Transfer<mapping::QWeightDm, Tdma>: for<'a> Op<(&'a I3, usize), Output = mapping::QWeightDm>
        + for<'a> DescribeOp<(&'a I3, usize)>,
    Transfer<mapping::QWeightDmP, Tdma>: for<'a> Op<(&'a I3, usize), Output = mapping::QWeightDmP>
        + for<'a> DescribeOp<(&'a I3, usize)>,
    Transfer<mapping::KvWeightDm, Tdma>: for<'a> Op<(&'a I4, usize), Output = mapping::KvWeightDm>
        + for<'a> DescribeOp<(&'a I4, usize)>
        + for<'a> Op<(&'a I5, usize), Output = mapping::KvWeightDm>
        + for<'a> DescribeOp<(&'a I5, usize)>,
    Transfer<mapping::KvWeightDmP, Tdma>: for<'a> Op<(&'a I4, usize), Output = mapping::KvWeightDmP>
        + for<'a> DescribeOp<(&'a I4, usize)>
        + for<'a> Op<(&'a I5, usize), Output = mapping::KvWeightDmP>
        + for<'a> DescribeOp<(&'a I5, usize)>,
    Transfer<mapping::OWeightDm, Tdma>: for<'a> Op<(&'a I6, usize), Output = mapping::OWeightDm>
        + for<'a> DescribeOp<(&'a I6, usize)>,
    Transfer<mapping::OWeightDmP, Tdma>: for<'a> Op<(&'a I6, usize), Output = mapping::OWeightDmP>
        + for<'a> DescribeOp<(&'a I6, usize)>,
    Transfer<mapping::MlpWeightDm, Tdma>: for<'a> Op<(&'a I8, usize), Output = mapping::MlpWeightDm>
        + for<'a> DescribeOp<(&'a I8, usize)>
        + for<'a> Op<(&'a I9, usize), Output = mapping::MlpWeightDm>
        + for<'a> DescribeOp<(&'a I9, usize)>,
    Transfer<mapping::DownWeightDm, Tdma>: for<'a> Op<(&'a I10, usize), Output = mapping::DownWeightDm>
        + for<'a> DescribeOp<(&'a I10, usize)>,
    Transfer<mapping::DownWeightDmI, Tdma>: for<'a> Op<(&'a I10, usize), Output = mapping::DownWeightDmI>
        + for<'a> DescribeOp<(&'a I10, usize)>,
    Transfer<mapping::ActInDm, Tdma>: for<'a> Op<(&'a I11, usize), Output = mapping::ActInDm>
        + for<'a> DescribeOp<(&'a I11, usize)>,
    Transfer<mapping::OutHiddenDm, Tdma>: for<'a> Op<(&'a I11, usize), Output = mapping::OutHiddenDm>
        + for<'a> DescribeOp<(&'a I11, usize)>,
    Transfer<mapping::OutHiddenDmP, Tdma>: for<'a> Op<(&'a I11, usize), Output = mapping::OutHiddenDmP>
        + for<'a> DescribeOp<(&'a I11, usize)>,
    Transfer<mapping::ActIn32, Tdma>: for<'a> Op<(&'a I11, usize), Output = mapping::ActIn32>
        + for<'a> DescribeOp<(&'a I11, usize)>,
    Transfer<mapping::OutHidden32, Tdma>: for<'a> Op<(&'a I11, usize), Output = mapping::OutHidden32>
        + for<'a> DescribeOp<(&'a I11, usize)>,
    Transfer<I11, Tdma>: for<'a> Op<(I11, usize, &'a mapping::OutHiddenDm), Output = I11>
        + for<'a> DescribeOp<(I11, usize, &'a mapping::OutHiddenDm)>,
    Transfer<I11, Tdma>: for<'a> Op<(I11, usize, &'a mapping::OutHiddenDmP), Output = I11>
        + for<'a> DescribeOp<(I11, usize, &'a mapping::OutHiddenDmP)>,
    Transfer<I11, Tdma>: for<'a> Op<(I11, usize, &'a mapping::OutHidden32), Output = I11>
        + for<'a> DescribeOp<(I11, usize, &'a mapping::OutHidden32)>,
    Transfer<mapping::RopeCoeffDmP, Tdma>: for<'a> Op<(&'a I12, usize), Output = mapping::RopeCoeffDmP>
        + for<'a> DescribeOp<(&'a I12, usize)>,
    Transfer<mapping::RopeCoeffDmP, Tdma>: for<'a> Op<(&'a I13, usize), Output = mapping::RopeCoeffDmP>
        + for<'a> DescribeOp<(&'a I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::QStoreDm, &'b I12, &'c I13, usize),
            Output = mapping::QStoreDm,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::QStoreDm, &'b I12, &'c I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::KvStoreDm, &'b I12, &'c I13, usize),
            Output = mapping::KvStoreDm,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::KvStoreDm, &'b I12, &'c I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::QStoreDmP, &'b I12, &'c I13, usize),
            Output = mapping::QStoreDmP,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::QStoreDmP, &'b I12, &'c I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::KvStoreDmP, &'b I12, &'c I13, usize),
            Output = mapping::KvStoreDmP,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::KvStoreDmP, &'b I12, &'c I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::QStore32, &'b I12, &'c I13, usize),
            Output = mapping::QStore32,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::QStore32, &'b I12, &'c I13, usize)>,
    Rotary<Head, Head>: for<'a, 'b, 'c> Op<
            (&'a mapping::KvStore32, &'b I12, &'c I13, usize),
            Output = mapping::KvStore32,
        > + for<'a, 'b, 'c> DescribeOp<(&'a mapping::KvStore32, &'b I12, &'c I13, usize)>,
    Scatter: for<'a, 'b, 'c> Op<
            (
                I14,
                &'a mapping::KvRowsHbm,
                &'b mapping::KvRowsHbm,
                &'c I15,
                usize,
            ),
            Output = I14,
        > + for<'a, 'b, 'c> DescribeOp<(
            I14,
            &'a mapping::KvRowsHbm,
            &'b mapping::KvRowsHbm,
            &'c I15,
            usize,
        )>,
    PagedAttend<Heads, Groups, Head, 1035273459>: for<'a, 'b, 'c, 'd, 'e> Op<
            (
                &'a I14,
                &'b mapping::QRowsHbm,
                &'c mapping::KvRowsHbm,
                &'d mapping::KvRowsHbm,
                &'e I15,
                usize,
            ),
            Output = mapping::QRowsHbm,
        > + for<'a, 'b, 'c, 'd, 'e> DescribeOp<(
            &'a I14,
            &'b mapping::QRowsHbm,
            &'c mapping::KvRowsHbm,
            &'d mapping::KvRowsHbm,
            &'e I15,
            usize,
        )>,
{
    let t32 = rows.tiled::<32>();
    let t128 = rows.tiled::<128>();
    let (out_hbm, _cache) = s.branch(
        rows,
        32,
        (v11, v14),
        |s, (x_in, c_in)| {
            let t = t32.start;
            let w_q0 = s.op(
                Transfer::<mapping::QWeightDm, Tdma>::new(),
                (&v3, layers.start),
            );
            let w_k0 = s.op(
                Transfer::<mapping::KvWeightDm, Tdma>::new(),
                (&v4, layers.start),
            );
            let w_v0 = s.op(
                Transfer::<mapping::KvWeightDm, Tdma>::new(),
                (&v5, layers.start),
            );
            let (x_out, c_out, _wq, _wk, _wv) = s.fold(
                layers,
                (x_in, c_in, w_q0, w_k0, w_v0),
                |s, l, (x_hbm, cache, w_q, w_k, w_v)| {
                    let q_init = s.empty::<mapping::QRowsHbm>();
                    let k_init = s.empty::<mapping::KvRowsHbm>();
                    let v_init = s.empty::<mapping::KvRowsHbm>();

                    let x = s.op(Transfer::<mapping::ActIn32, Tdma>::new(), (&x_hbm, t));
                    let res0 = s.op(Transfer::<mapping::OutHidden32, Tdma>::new(), (&x_hbm, t));
                    let w_n = s.op(Transfer::<mapping::NormGain32, Tdma>::new(), (&v0, l));
                    let w_nq = s.op(Transfer::<mapping::QNorm32, Tdma>::new(), (&v1, l));
                    let w_nk = s.op(Transfer::<mapping::KNorm32, Tdma>::new(), (&v2, l));
                    let w_o = s.op(Transfer::<mapping::OWeightDm, Tdma>::new(), (&v6, l));
                    let w_nm = s.op(Transfer::<mapping::NormGain32, Tdma>::new(), (&v7, l));
                    let xn = s.op(Normalize::<Hidden, 897988541>::new(), (&x, &w_n));
                    let xsc = s.op(Scale::<Fp8Channel, mapping::ActSc32>::new(), &xn);
                    let xsc_v = s.op(Transfer::<mapping::ActScVrf32, Direct<Sub>>::new(), &xsc);
                    let xc = s.op(
                        Encode::<Fp8Channel, mapping::ActCodes32>::new(),
                        (&xn, &xsc_v),
                    );
                    let xtrf = s.op(Transfer::<mapping::ActTrf32, Switch<Sub>>::new(), &xc);
                    let q_asc_dm = s.op(Transfer::<mapping::QActScDm32, Switch<Sub>>::new(), &xsc);
                    let q_asc = s.op(
                        Transfer::<mapping::QActScVrf32, Direct<Sub>>::new(),
                        &q_asc_dm,
                    );
                    let q_wsc = s.op(Transfer::<mapping::QWSc32, Direct<Sub>>::new(), &w_q);
                    let kv_asc = s.op(
                        Transfer::<mapping::KvActScVrf32, Direct<Sub>>::new(),
                        &q_asc_dm,
                    );
                    let k_wsc = s.op(Transfer::<mapping::KvWSc32, Direct<Sub>>::new(), &w_k);
                    let v_wsc = s.op(Transfer::<mapping::KvWSc32, Direct<Sub>>::new(), &w_v);
                    let q = s.op(
                        Contract::<mapping::QStore32, Direct<Main>>::new(),
                        (&xtrf, &q_asc, &w_q, &q_wsc),
                    );
                    let k = s.op(
                        Contract::<mapping::KvStore32, Direct<Main>>::new(),
                        (&xtrf, &kv_asc, &w_k, &k_wsc),
                    );
                    let v = s.op(
                        Contract::<mapping::KvStore32, Direct<Main>>::new(),
                        (&xtrf, &kv_asc, &w_v, &v_wsc),
                    );
                    let qn = s.op(Normalize::<Head, 897988541>::new(), (&q, &w_nq));
                    let qr = s.op(Rotary::<Head, Head>::new(), (&qn, &v12, &v13, t));
                    let q_all = s.op(Transfer::<mapping::QRowsHbm, Tdma>::new(), (q_init, t, &qr));
                    let kn = s.op(Normalize::<Head, 897988541>::new(), (&k, &w_nk));
                    let kr = s.op(Rotary::<Head, Head>::new(), (&kn, &v12, &v13, t));
                    let k_all = s.op(
                        Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                        (k_init, t, &kr),
                    );
                    let v_all = s.op(Transfer::<mapping::KvRowsHbm, Tdma>::new(), (v_init, t, &v));

                    let cache1 = s.op(Scatter, (cache, &k_all, &v_all, &v15, l));
                    let att = s.op(
                        PagedAttend::<Heads, Groups, Head, 1035273459>::new(),
                        (&cache1, &q_all, &k_all, &v_all, &v15, l),
                    );

                    let a = s.op(Transfer::<mapping::OIn32, Tdma>::new(), (&att, t));
                    let w_gate = s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v8, l));
                    let osc = s.op(Scale::<Fp8Channel, mapping::OSc32>::new(), &a);
                    let osc_v = s.op(Transfer::<mapping::OScVrf32, Direct<Sub>>::new(), &osc);
                    let oc = s.op(Encode::<Fp8Channel, mapping::OCodes32>::new(), (&a, &osc_v));
                    let otrf = s.op(Transfer::<mapping::OTrf32, Switch<Sub>>::new(), &oc);
                    let o_asc_dm = s.op(Transfer::<mapping::OActScDm32, Switch<Sub>>::new(), &osc);
                    let o_asc = s.op(
                        Transfer::<mapping::OActScVrf32, Direct<Sub>>::new(),
                        &o_asc_dm,
                    );
                    let o_wsc = s.op(Transfer::<mapping::OWSc32, Direct<Sub>>::new(), &w_o);
                    let o = s.op(
                        Contract::<mapping::OutHidden32, Direct<Main>>::new(),
                        (&otrf, &o_asc, &w_o, &o_wsc),
                    );
                    let sum0 = s.op(Add::<Direct<Sub>>::default(), (&res0, &o));
                    let m = s.op(Transfer::<mapping::ActIn32, Tdma>::new(), &sum0);
                    let w_up = s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v9, l));
                    let w_down = s.op(Transfer::<mapping::DownWeightDmI, Tdma>::new(), (&v10, l));
                    let mn = s.op(Normalize::<Hidden, 897988541>::new(), (&m, &w_nm));
                    let msc = s.op(Scale::<Fp8Channel, mapping::ActSc32>::new(), &mn);
                    let msc_v = s.op(Transfer::<mapping::ActScVrf32, Direct<Sub>>::new(), &msc);
                    let mc = s.op(
                        Encode::<Fp8Channel, mapping::ActCodes32>::new(),
                        (&mn, &msc_v),
                    );
                    let mtrf = s.op(Transfer::<mapping::ActTrf32, Switch<Sub>>::new(), &mc);
                    let g_asc_dm =
                        s.op(Transfer::<mapping::MlpActScDm32, Switch<Sub>>::new(), &msc);
                    let g_asc = s.op(
                        Transfer::<mapping::MlpActScVrf32, Direct<Sub>>::new(),
                        &g_asc_dm,
                    );
                    let g_wsc = s.op(Transfer::<mapping::MlpWSc32, Direct<Sub>>::new(), &w_gate);
                    let g = s.op(
                        Contract::<mapping::MlpOut32, Direct<Main>>::new(),
                        (&mtrf, &g_asc, &w_gate, &g_wsc),
                    );
                    let u_wsc = s.op(Transfer::<mapping::MlpWSc32, Direct<Sub>>::new(), &w_up);
                    let u = s.op(
                        Contract::<mapping::MlpOut32, Direct<Main>>::new(),
                        (&mtrf, &g_asc, &w_up, &u_wsc),
                    );
                    let sw = s.op(SwiGlu::new(), (&g, &u));

                    let da_loc = s.op(Magnitude::<Intermediate, mapping::DAmaxLoc32>::new(), &sw);
                    let da_tr = s.op(Transfer::<mapping::DAmaxTr32, Switch<Sub>>::new(), &da_loc);
                    let da_cl = s.op(Max::<Intermediate, mapping::DAmaxCl32>::new(), &da_tr);
                    let da_peer = s.op(Transfer::<mapping::DAmaxCl32, ClusterSwap>::new(), &da_cl);
                    let da = s.op(
                        Max::<Intermediate, mapping::DAmaxRep32>::new(),
                        (&da_cl, &da_peer),
                    );
                    let dsc_tr = s.op(Scale::<Fp8Channel, mapping::DAmaxRep32>::new(), &da);
                    let dsc_dm = s.op(Transfer::<mapping::DScDm32, Switch<Sub>>::new(), &dsc_tr);
                    let dsc_v = s.op(
                        Transfer::<mapping::DScEncVrf32, Direct<Sub>>::new(),
                        &dsc_dm,
                    );
                    let dc = s.op(
                        Encode::<Fp8Channel, mapping::DCodes32>::new(),
                        (&sw, &dsc_v),
                    );
                    let dr = s.op(Transfer::<mapping::DRoute32I, Tdma>::new(), &dc);
                    let (w_q_n, w_k_n, w_v_n) = s.branch(
                        Range {
                            start: l + 1,
                            end: layers.end,
                        },
                        0,
                        (w_q, w_k, w_v),
                        |_, prev| prev,
                        |s, _| {
                            let wqn =
                                s.op(Transfer::<mapping::QWeightDm, Tdma>::new(), (&v3, l + 1));
                            let wkn =
                                s.op(Transfer::<mapping::KvWeightDm, Tdma>::new(), (&v4, l + 1));
                            let wvn =
                                s.op(Transfer::<mapping::KvWeightDm, Tdma>::new(), (&v5, l + 1));
                            (wqn, wkn, wvn)
                        },
                    );
                    let d_trf = s.op(Transfer::<mapping::DTrf32I, Switch<Sub>>::new(), &dr);
                    let d_asc = s.op(
                        Transfer::<mapping::DActScVrf32I, Direct<Sub>>::new(),
                        &dsc_dm,
                    );
                    let d_wsc = s.op(Transfer::<mapping::DownWSc32I, Direct<Sub>>::new(), &w_down);
                    let d_part = s.op(
                        Contract::<mapping::DownPart32, Direct<Main>>::new(),
                        (&d_trf, &d_asc, &w_down, &d_wsc),
                    );
                    let d_peer = s.op(Transfer::<mapping::DownPart32, ClusterSwap>::new(), &d_part);
                    let d_full = s.op(
                        Sum::<Intermediate, mapping::DownFull32, Direct<Main>>::new(),
                        (&d_part, &d_peer),
                    );
                    let d = s.op(Transfer::<mapping::OutHidden32, Tdma>::new(), &d_full);
                    let sum1 = s.op(Add::<Direct<Sub>>::default(), (&sum0, &d));
                    let x_next = s.op(Transfer::<I11, Tdma>::new(), (x_hbm, t, &sum1));
                    (x_next, cache1, w_q_n, w_k_n, w_v_n)
                },
            );
            (x_out, c_out)
        },
        |s, (x_in, c_in)| {
            s.branch(
                rows,
                128,
                (x_in, c_in),
                |s, (x_in, c_in)| {
                    let t = t128.start;
                    let w_q0 = s.op(
                        Transfer::<mapping::QWeightDm, Tdma>::new(),
                        (&v3, layers.start),
                    );
                    let w_k0 = s.op(
                        Transfer::<mapping::KvWeightDm, Tdma>::new(),
                        (&v4, layers.start),
                    );
                    let w_v0 = s.op(
                        Transfer::<mapping::KvWeightDm, Tdma>::new(),
                        (&v5, layers.start),
                    );
                    let (x_out, c_out, _wq, _wk, _wv) = s.fold(
                        layers,
                        (x_in, c_in, w_q0, w_k0, w_v0),
                        |s, l, (x_hbm, cache, w_q, w_k, w_v)| {
                            let q_init = s.empty::<mapping::QRowsHbm>();
                            let k_init = s.empty::<mapping::KvRowsHbm>();
                            let v_init = s.empty::<mapping::KvRowsHbm>();

                            let x = s.op(Transfer::<mapping::ActInDm, Tdma>::new(), (&x_hbm, t));
                            let res0 =
                                s.op(Transfer::<mapping::OutHiddenDm, Tdma>::new(), (&x_hbm, t));
                            let w_n = s.op(Transfer::<mapping::NormGainDm, Tdma>::new(), (&v0, l));
                            let w_nq = s.op(Transfer::<mapping::QNormDm, Tdma>::new(), (&v1, l));
                            let w_nk = s.op(Transfer::<mapping::KNormDm, Tdma>::new(), (&v2, l));
                            let xn = s.op(Normalize::<Hidden, 897988541>::new(), (&x, &w_n));
                            let xsc = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &xn);
                            let xsc_v =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &xsc);
                            let xc = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&xn, &xsc_v),
                            );
                            let xr = s.op(Transfer::<mapping::ActRouteDm, Tdma>::new(), &xc);
                            let w_o = s.op(Transfer::<mapping::OWeightDm, Tdma>::new(), (&v6, l));
                            let w_nm = s.op(Transfer::<mapping::NormGainDm, Tdma>::new(), (&v7, l));
                            let xtrf = s.op(Transfer::<mapping::ActTrf, Switch<Sub>>::new(), &xr);
                            let q_asc_dm =
                                s.op(Transfer::<mapping::QActScDm, Switch<Sub>>::new(), &xsc);
                            let q_asc = s.op(
                                Transfer::<mapping::QActScVrf, Direct<Sub>>::new(),
                                &q_asc_dm,
                            );
                            let q_wsc =
                                s.op(Transfer::<mapping::QWScVrf, Direct<Sub>>::new(), &w_q);
                            let kv_asc = s.op(
                                Transfer::<mapping::KvActScVrf, Direct<Sub>>::new(),
                                &q_asc_dm,
                            );
                            let k_wsc =
                                s.op(Transfer::<mapping::KvWScVrf, Direct<Sub>>::new(), &w_k);
                            let v_wsc =
                                s.op(Transfer::<mapping::KvWScVrf, Direct<Sub>>::new(), &w_v);
                            let q = s.op(
                                Contract::<mapping::QStoreDm, Direct<Main>>::new(),
                                (&xtrf, &q_asc, &w_q, &q_wsc),
                            );
                            let k = s.op(
                                Contract::<mapping::KvStoreDm, Direct<Main>>::new(),
                                (&xtrf, &kv_asc, &w_k, &k_wsc),
                            );
                            let v = s.op(
                                Contract::<mapping::KvStoreDm, Direct<Main>>::new(),
                                (&xtrf, &kv_asc, &w_v, &v_wsc),
                            );
                            let qn = s.op(Normalize::<Head, 897988541>::new(), (&q, &w_nq));
                            let qr = s.op(Rotary::<Head, Head>::new(), (&qn, &v12, &v13, t));
                            let q_all =
                                s.op(Transfer::<mapping::QRowsHbm, Tdma>::new(), (q_init, t, &qr));
                            let kn = s.op(Normalize::<Head, 897988541>::new(), (&k, &w_nk));
                            let kr = s.op(Rotary::<Head, Head>::new(), (&kn, &v12, &v13, t));
                            let k_all = s.op(
                                Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                (k_init, t, &kr),
                            );
                            let v_all =
                                s.op(Transfer::<mapping::KvRowsHbm, Tdma>::new(), (v_init, t, &v));

                            let cache1 = s.op(Scatter, (cache, &k_all, &v_all, &v15, l));
                            let att = s.op(
                                PagedAttend::<Heads, Groups, Head, 1035273459>::new(),
                                (&cache1, &q_all, &k_all, &v_all, &v15, l),
                            );

                            let a = s.op(Transfer::<mapping::OInDm, Tdma>::new(), (&att, t));
                            let osc = s.op(Scale::<Fp8Channel, mapping::OScDm>::new(), &a);
                            let osc_v = s.op(Transfer::<mapping::OScVrf, Direct<Sub>>::new(), &osc);
                            let oc =
                                s.op(Encode::<Fp8Channel, mapping::OCodesDm>::new(), (&a, &osc_v));
                            let or = s.op(Transfer::<mapping::ORouteDm, Tdma>::new(), &oc);
                            let w_gate =
                                s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v8, l));
                            let otrf = s.op(Transfer::<mapping::OTrf, Switch<Sub>>::new(), &or);
                            let o_asc_dm =
                                s.op(Transfer::<mapping::OActScRepDm, Switch<Sub>>::new(), &osc);
                            let o_asc = s.op(
                                Transfer::<mapping::OActScVrf, Direct<Sub>>::new(),
                                &o_asc_dm,
                            );
                            let o_wsc =
                                s.op(Transfer::<mapping::OWScVrf, Direct<Sub>>::new(), &w_o);
                            let o = s.op(
                                Contract::<mapping::OutHiddenDm, Direct<Main>>::new(),
                                (&otrf, &o_asc, &w_o, &o_wsc),
                            );
                            let sum0 = s.op(Add::<Direct<Sub>>::default(), (&res0, &o));
                            let m = s.op(Transfer::<mapping::ActInDm, Tdma>::new(), &sum0);
                            let mn = s.op(Normalize::<Hidden, 897988541>::new(), (&m, &w_nm));
                            let msc = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &mn);
                            let msc_v =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &msc);
                            let mc = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&mn, &msc_v),
                            );
                            let mr = s.op(Transfer::<mapping::ActRouteDm, Tdma>::new(), &mc);
                            let w_up =
                                s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v9, l));
                            let w_down =
                                s.op(Transfer::<mapping::DownWeightDmI, Tdma>::new(), (&v10, l));
                            let mtrf = s.op(Transfer::<mapping::ActTrf, Switch<Sub>>::new(), &mr);
                            let g_asc_dm =
                                s.op(Transfer::<mapping::MlpActScDm, Switch<Sub>>::new(), &msc);
                            let g_asc = s.op(
                                Transfer::<mapping::MlpActScVrf, Direct<Sub>>::new(),
                                &g_asc_dm,
                            );
                            let g_wsc =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_gate);
                            let g = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf, &g_asc, &w_gate, &g_wsc),
                            );
                            let u_wsc =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_up);
                            let u = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf, &g_asc, &w_up, &u_wsc),
                            );
                            let sw = s.op(SwiGlu::new(), (&g, &u));

                            let da_loc =
                                s.op(Magnitude::<Intermediate, mapping::DAmaxLocDm>::new(), &sw);
                            let da_tr =
                                s.op(Transfer::<mapping::DAmaxTrDm, Switch<Sub>>::new(), &da_loc);
                            let da_cl =
                                s.op(Max::<Intermediate, mapping::DAmaxClDm>::new(), &da_tr);
                            let da_peer =
                                s.op(Transfer::<mapping::DAmaxClDm, ClusterSwap>::new(), &da_cl);
                            let da = s.op(
                                Max::<Intermediate, mapping::DAmaxRepDm>::new(),
                                (&da_cl, &da_peer),
                            );
                            let dsc_tr = s.op(Scale::<Fp8Channel, mapping::DAmaxRepDm>::new(), &da);
                            let dsc_dm =
                                s.op(Transfer::<mapping::DScDm, Switch<Sub>>::new(), &dsc_tr);
                            let dsc_v =
                                s.op(Transfer::<mapping::DScEncVrf, Direct<Sub>>::new(), &dsc_dm);
                            let dc = s.op(
                                Encode::<Fp8Channel, mapping::DCodesDm>::new(),
                                (&sw, &dsc_v),
                            );
                            let dr = s.op(Transfer::<mapping::DRoute128I, Tdma>::new(), &dc);
                            let (w_q_n, w_k_n, w_v_n) = s.branch(
                                Range {
                                    start: l + 1,
                                    end: layers.end,
                                },
                                0,
                                (w_q, w_k, w_v),
                                |_, prev| prev,
                                |s, _| {
                                    let wqn = s.op(
                                        Transfer::<mapping::QWeightDm, Tdma>::new(),
                                        (&v3, l + 1),
                                    );
                                    let wkn = s.op(
                                        Transfer::<mapping::KvWeightDm, Tdma>::new(),
                                        (&v4, l + 1),
                                    );
                                    let wvn = s.op(
                                        Transfer::<mapping::KvWeightDm, Tdma>::new(),
                                        (&v5, l + 1),
                                    );
                                    (wqn, wkn, wvn)
                                },
                            );
                            let d_trf =
                                s.op(Transfer::<mapping::DTrf128I, Switch<Sub>>::new(), &dr);
                            let d_asc = s.op(
                                Transfer::<mapping::DActScVrf128I, Direct<Sub>>::new(),
                                &dsc_dm,
                            );
                            let d_wsc = s.op(
                                Transfer::<mapping::DownWScVrfI, Direct<Sub>>::new(),
                                &w_down,
                            );
                            let d_part = s.op(
                                Contract::<mapping::DownPart128, Direct<Main>>::new(),
                                (&d_trf, &d_asc, &w_down, &d_wsc),
                            );
                            let d_peer = s.op(
                                Transfer::<mapping::DownPart128, ClusterSwap>::new(),
                                &d_part,
                            );
                            let d_full = s.op(
                                Sum::<Intermediate, mapping::DownFull128, Direct<Main>>::new(),
                                (&d_part, &d_peer),
                            );
                            let d = s.op(Transfer::<mapping::OutHiddenDm, Tdma>::new(), &d_full);
                            let sum1 = s.op(Add::<Direct<Sub>>::default(), (&sum0, &d));
                            let x_next = s.op(Transfer::<I11, Tdma>::new(), (x_hbm, t, &sum1));
                            (x_next, cache1, w_q_n, w_k_n, w_v_n)
                        },
                    );
                    (x_out, c_out)
                },
                |s, (x_in, c_in)| {
                    let w_q0 = s.op(
                        Transfer::<mapping::QWeightDmP, Tdma>::new(),
                        (&v3, layers.start),
                    );
                    let w_k0 = s.op(
                        Transfer::<mapping::KvWeightDmP, Tdma>::new(),
                        (&v4, layers.start),
                    );
                    let w_v0 = s.op(
                        Transfer::<mapping::KvWeightDmP, Tdma>::new(),
                        (&v5, layers.start),
                    );
                    let (out_hbm, cache_out, _wq, _wk, _wv) = s.fold(
                        layers,
                        (x_in, c_in, w_q0, w_k0, w_v0),
                        |s, l, (x_hbm, cache, w_q, w_k, w_v)| {
                            let q_init = s.empty::<mapping::QRowsHbm>();
                            let k_init = s.empty::<mapping::KvRowsHbm>();
                            let v_init = s.empty::<mapping::KvRowsHbm>();
                            let mid_init = s.empty::<mapping::MidHbm>();
                            let sw_fp8_init = s.empty::<mapping::SwFp8Hbm>();
                            let sw_sc_init = s.empty::<mapping::RowScHbm>();

                            let w_n = s.op(Transfer::<mapping::NormGainDm, Tdma>::new(), (&v0, l));
                            let w_nq = s.op(Transfer::<mapping::QNormDmP, Tdma>::new(), (&v1, l));
                            let w_nk = s.op(Transfer::<mapping::KNormDmP, Tdma>::new(), (&v2, l));
                            let te = t128.end - 1;
                            let te_prev = te - 1;

                            let x0 = s.op(
                                Transfer::<mapping::ActInDm, Tdma>::new(),
                                (&x_hbm, t128.start),
                            );
                            let xn0 = s.op(Normalize::<Hidden, 897988541>::new(), (&x0, &w_n));
                            let xsc0 = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &xn0);
                            let xsc_v0 =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &xsc0);
                            let xc0 = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&xn0, &xsc_v0),
                            );
                            let xr0 = s.op(Transfer::<mapping::ActRouteDmP, Tdma>::new(), &xc0);
                            let x1 = s.op(
                                Transfer::<mapping::ActInDm, Tdma>::new(),
                                (&x_hbm, t128.start + 1),
                            );
                            let xn1 = s.op(Normalize::<Hidden, 897988541>::new(), (&x1, &w_n));
                            let xsc1 = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &xn1);
                            let xsc_v1 =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &xsc1);
                            let xc1 = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&xn1, &xsc_v1),
                            );
                            let xr1 = s.op(Transfer::<mapping::ActRouteDmP, Tdma>::new(), &xc1);
                            let xtrf0 =
                                s.op(Transfer::<mapping::ActTrfP, Switch<Sub>>::new(), &xr0);
                            let q_asc0 =
                                s.op(Transfer::<mapping::QActScDmP, Switch<Sub>>::new(), &xsc0);

                            let (q_hbm, k_hbm, v_hbm, xtrf_p, q_asc_p, xr_e, xsc_e) = s.fold(
                                Range {
                                    start: t128.start,
                                    end: te_prev,
                                },
                                (q_init, k_init, v_init, xtrf0, q_asc0, xr1, xsc1),
                                |s, t, (qh, kh, vh, xtrf, q_asc_dm, xr_next, xsc_next)| {
                                    let q_asc = s.op(
                                        Transfer::<mapping::QActScVrfP, Direct<Sub>>::new(),
                                        &q_asc_dm,
                                    );
                                    let q_wsc = s.op(
                                        Transfer::<mapping::QWScVrfP, Direct<Sub>>::new(),
                                        &w_q,
                                    );
                                    let kv_asc = s.op(
                                        Transfer::<mapping::KvActScVrfP, Direct<Sub>>::new(),
                                        &q_asc_dm,
                                    );
                                    let k_wsc = s.op(
                                        Transfer::<mapping::KvWScVrfP, Direct<Sub>>::new(),
                                        &w_k,
                                    );
                                    let v_wsc = s.op(
                                        Transfer::<mapping::KvWScVrfP, Direct<Sub>>::new(),
                                        &w_v,
                                    );
                                    let x_n2 = s.op(
                                        Transfer::<mapping::ActInDm, Tdma>::new(),
                                        (&x_hbm, t + 2),
                                    );
                                    let r_lo = s.op(
                                        Transfer::<mapping::RopeCoeffDmP, Tdma>::new(),
                                        (&v12, t),
                                    );
                                    let r_hi = s.op(
                                        Transfer::<mapping::RopeCoeffDmP, Tdma>::new(),
                                        (&v13, t),
                                    );
                                    let q = s.op(
                                        Contract::<mapping::QStoreDmP, Direct<Main>>::new(),
                                        (&xtrf, &q_asc, &w_q, &q_wsc),
                                    );
                                    let xtrf_n = s.op(
                                        Transfer::<mapping::ActTrfP, Switch<Sub>>::new(),
                                        &xr_next,
                                    );
                                    let k = s.op(
                                        Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                        (&xtrf, &kv_asc, &w_k, &k_wsc),
                                    );
                                    let v = s.op(
                                        Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                        (&xtrf, &kv_asc, &w_v, &v_wsc),
                                    );
                                    let vh1 = s.op(
                                        Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                        (vh, t, &v),
                                    );
                                    let qn = s.op(Normalize::<Head, 897988541>::new(), (&q, &w_nq));
                                    let qr = s.op(Rotary::<Head, Head>::new(), (&qn, &r_lo, &r_hi));
                                    let qh1 = s.op(
                                        Transfer::<mapping::QRowsHbm, Tdma>::new(),
                                        (qh, t, &qr),
                                    );
                                    let kn = s.op(Normalize::<Head, 897988541>::new(), (&k, &w_nk));
                                    let kr = s.op(Rotary::<Head, Head>::new(), (&kn, &r_lo, &r_hi));
                                    let kh1 = s.op(
                                        Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                        (kh, t, &kr),
                                    );
                                    let q_asc_n = s.op(
                                        Transfer::<mapping::QActScDmP, Switch<Sub>>::new(),
                                        &xsc_next,
                                    );
                                    let xn_n2 =
                                        s.op(Normalize::<Hidden, 897988541>::new(), (&x_n2, &w_n));
                                    let xsc_n2 =
                                        s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &xn_n2);
                                    let xsc_vn2 = s.op(
                                        Transfer::<mapping::ActScVrf, Direct<Sub>>::new(),
                                        &xsc_n2,
                                    );
                                    let xc_n2 = s.op(
                                        Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                        (&xn_n2, &xsc_vn2),
                                    );
                                    let xr_n2 =
                                        s.op(Transfer::<mapping::ActRouteDmP, Tdma>::new(), &xc_n2);
                                    (qh1, kh1, vh1, xtrf_n, q_asc_n, xr_n2, xsc_n2)
                                },
                            );
                            let q_asc_pv = s.op(
                                Transfer::<mapping::QActScVrfP, Direct<Sub>>::new(),
                                &q_asc_p,
                            );
                            let q_wsc =
                                s.op(Transfer::<mapping::QWScVrfP, Direct<Sub>>::new(), &w_q);
                            let kv_asc_pv = s.op(
                                Transfer::<mapping::KvActScVrfP, Direct<Sub>>::new(),
                                &q_asc_p,
                            );
                            let k_wsc =
                                s.op(Transfer::<mapping::KvWScVrfP, Direct<Sub>>::new(), &w_k);
                            let v_wsc =
                                s.op(Transfer::<mapping::KvWScVrfP, Direct<Sub>>::new(), &w_v);
                            let r_lo_p = s.op(
                                Transfer::<mapping::RopeCoeffDmP, Tdma>::new(),
                                (&v12, te_prev),
                            );
                            let r_hi_p = s.op(
                                Transfer::<mapping::RopeCoeffDmP, Tdma>::new(),
                                (&v13, te_prev),
                            );
                            let q_p = s.op(
                                Contract::<mapping::QStoreDmP, Direct<Main>>::new(),
                                (&xtrf_p, &q_asc_pv, &w_q, &q_wsc),
                            );
                            let xtrf_e =
                                s.op(Transfer::<mapping::ActTrfP, Switch<Sub>>::new(), &xr_e);
                            let k_p = s.op(
                                Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                (&xtrf_p, &kv_asc_pv, &w_k, &k_wsc),
                            );
                            let v_p = s.op(
                                Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                (&xtrf_p, &kv_asc_pv, &w_v, &v_wsc),
                            );
                            let q_asc_e =
                                s.op(Transfer::<mapping::QActScDmP, Switch<Sub>>::new(), &xsc_e);
                            let v_hbm_p = s.op(
                                Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                (v_hbm, te_prev, &v_p),
                            );
                            let r_lo_e =
                                s.op(Transfer::<mapping::RopeCoeffDmP, Tdma>::new(), (&v12, te));
                            let r_hi_e =
                                s.op(Transfer::<mapping::RopeCoeffDmP, Tdma>::new(), (&v13, te));
                            let qn_p = s.op(Normalize::<Head, 897988541>::new(), (&q_p, &w_nq));
                            let qr_p = s.op(Rotary::<Head, Head>::new(), (&qn_p, &r_lo_p, &r_hi_p));
                            let q_hbm_p = s.op(
                                Transfer::<mapping::QRowsHbm, Tdma>::new(),
                                (q_hbm, te_prev, &qr_p),
                            );
                            let kn_p = s.op(Normalize::<Head, 897988541>::new(), (&k_p, &w_nk));
                            let kr_p = s.op(Rotary::<Head, Head>::new(), (&kn_p, &r_lo_p, &r_hi_p));
                            let k_hbm_p = s.op(
                                Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                (k_hbm, te_prev, &kr_p),
                            );

                            let w_o = s.op(Transfer::<mapping::OWeightDmP, Tdma>::new(), (&v6, l));
                            let w_nm = s.op(Transfer::<mapping::NormGainDm, Tdma>::new(), (&v7, l));
                            let q_asc_ev = s.op(
                                Transfer::<mapping::QActScVrfP, Direct<Sub>>::new(),
                                &q_asc_e,
                            );
                            let kv_asc_ev = s.op(
                                Transfer::<mapping::KvActScVrfP, Direct<Sub>>::new(),
                                &q_asc_e,
                            );
                            let q_e = s.op(
                                Contract::<mapping::QStoreDmP, Direct<Main>>::new(),
                                (&xtrf_e, &q_asc_ev, &w_q, &q_wsc),
                            );
                            let k_e = s.op(
                                Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                (&xtrf_e, &kv_asc_ev, &w_k, &k_wsc),
                            );
                            let v_e = s.op(
                                Contract::<mapping::KvStoreDmP, Direct<Main>>::new(),
                                (&xtrf_e, &kv_asc_ev, &w_v, &v_wsc),
                            );
                            let qn_e = s.op(Normalize::<Head, 897988541>::new(), (&q_e, &w_nq));
                            let qr_e = s.op(Rotary::<Head, Head>::new(), (&qn_e, &r_lo_e, &r_hi_e));
                            let kn_e = s.op(Normalize::<Head, 897988541>::new(), (&k_e, &w_nk));
                            let kr_e = s.op(Rotary::<Head, Head>::new(), (&kn_e, &r_lo_e, &r_hi_e));
                            let v_all = s.op(
                                Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                (v_hbm_p, te, &v_e),
                            );
                            let q_all = s.op(
                                Transfer::<mapping::QRowsHbm, Tdma>::new(),
                                (q_hbm_p, te, &qr_e),
                            );
                            let k_all = s.op(
                                Transfer::<mapping::KvRowsHbm, Tdma>::new(),
                                (k_hbm_p, te, &kr_e),
                            );

                            let cache1 = s.op(Scatter, (cache, &k_all, &v_all, &v15, l));
                            let att = s.op(
                                PagedAttend::<Heads, Groups, Head, 1035273459>::new(),
                                (&cache1, &q_all, &k_all, &v_all, &v15, l),
                            );

                            let a0 =
                                s.op(Transfer::<mapping::OInDm, Tdma>::new(), (&att, t128.start));
                            let a1 = s.op(
                                Transfer::<mapping::OInDm, Tdma>::new(),
                                (&att, t128.start + 1),
                            );
                            let a2 = s.op(
                                Transfer::<mapping::OInDm, Tdma>::new(),
                                (&att, t128.start + 2),
                            );
                            let osc0 = s.op(Scale::<Fp8Channel, mapping::OScDm>::new(), &a0);
                            let osc_v0 =
                                s.op(Transfer::<mapping::OScVrf, Direct<Sub>>::new(), &osc0);
                            let oc0 = s.op(
                                Encode::<Fp8Channel, mapping::OCodesDm>::new(),
                                (&a0, &osc_v0),
                            );
                            let or0 = s.op(Transfer::<mapping::ORouteDmP, Tdma>::new(), &oc0);
                            let osc1 = s.op(Scale::<Fp8Channel, mapping::OScDm>::new(), &a1);
                            let osc_v1 =
                                s.op(Transfer::<mapping::OScVrf, Direct<Sub>>::new(), &osc1);
                            let oc1 = s.op(
                                Encode::<Fp8Channel, mapping::OCodesDm>::new(),
                                (&a1, &osc_v1),
                            );
                            let or1 = s.op(Transfer::<mapping::ORouteDmP, Tdma>::new(), &oc1);
                            let otrf0 = s.op(Transfer::<mapping::OTrfP, Switch<Sub>>::new(), &or0);
                            let o_asc0 =
                                s.op(Transfer::<mapping::OActScRepDmP, Switch<Sub>>::new(), &osc0);

                            let te_o = te_prev - 1;
                            let (mid_hbm, otrf_p2, o_asc_p2, or_p, osc_p, a_p) = s.fold(
                                Range {
                                    start: t128.start,
                                    end: te_o,
                                },
                                (mid_init, otrf0, o_asc0, or1, osc1, a2),
                                |s, t, (mh, otrf, o_asc_dm, or_next, osc_next, a_cur)| {
                                    let o_asc = s.op(
                                        Transfer::<mapping::OActScVrfP, Direct<Sub>>::new(),
                                        &o_asc_dm,
                                    );
                                    let o_wsc = s.op(
                                        Transfer::<mapping::OWScVrfP, Direct<Sub>>::new(),
                                        &w_o,
                                    );
                                    let o = s.op(
                                        Contract::<mapping::OutHiddenDmP, Direct<Main>>::new(),
                                        (&otrf, &o_asc, &w_o, &o_wsc),
                                    );
                                    let otrf_n = s.op(
                                        Transfer::<mapping::OTrfP, Switch<Sub>>::new(),
                                        &or_next,
                                    );
                                    let o_asc_n = s.op(
                                        Transfer::<mapping::OActScRepDmP, Switch<Sub>>::new(),
                                        &osc_next,
                                    );
                                    let res = s.op(
                                        Transfer::<mapping::OutHiddenDmP, Tdma>::new(),
                                        (&x_hbm, t),
                                    );
                                    let osc_n2 =
                                        s.op(Scale::<Fp8Channel, mapping::OScDm>::new(), &a_cur);
                                    let osc_vn2 = s.op(
                                        Transfer::<mapping::OScVrf, Direct<Sub>>::new(),
                                        &osc_n2,
                                    );
                                    let oc_n2 = s.op(
                                        Encode::<Fp8Channel, mapping::OCodesDm>::new(),
                                        (&a_cur, &osc_vn2),
                                    );
                                    let or_n2 =
                                        s.op(Transfer::<mapping::ORouteDmP, Tdma>::new(), &oc_n2);
                                    let a_n3 = s
                                        .op(Transfer::<mapping::OInDm, Tdma>::new(), (&att, t + 3));
                                    let sum = s.op(Add::<Direct<Sub>>::default(), (&res, &o));
                                    let mh1 = s.op(
                                        Transfer::<mapping::MidHbm, Tdma>::new(),
                                        (mh, t, &sum),
                                    );
                                    (mh1, otrf_n, o_asc_n, or_n2, osc_n2, a_n3)
                                },
                            );
                            let o_asc_p2v = s.op(
                                Transfer::<mapping::OActScVrfP, Direct<Sub>>::new(),
                                &o_asc_p2,
                            );
                            let o_wsc =
                                s.op(Transfer::<mapping::OWScVrfP, Direct<Sub>>::new(), &w_o);
                            let m0 = s.op(
                                Transfer::<mapping::ActInDm, Tdma>::new(),
                                (&mid_hbm, t128.start),
                            );
                            let m1 = s.op(
                                Transfer::<mapping::ActInDm, Tdma>::new(),
                                (&mid_hbm, t128.start + 1),
                            );
                            let o_p2 = s.op(
                                Contract::<mapping::OutHiddenDmP, Direct<Main>>::new(),
                                (&otrf_p2, &o_asc_p2v, &w_o, &o_wsc),
                            );
                            let otrf_p =
                                s.op(Transfer::<mapping::OTrfP, Switch<Sub>>::new(), &or_p);
                            let o_asc_p = s.op(
                                Transfer::<mapping::OActScRepDmP, Switch<Sub>>::new(),
                                &osc_p,
                            );
                            let res_p2 = s.op(
                                Transfer::<mapping::OutHiddenDmP, Tdma>::new(),
                                (&x_hbm, te_o),
                            );
                            let osc_e = s.op(Scale::<Fp8Channel, mapping::OScDm>::new(), &a_p);
                            let osc_ve =
                                s.op(Transfer::<mapping::OScVrf, Direct<Sub>>::new(), &osc_e);
                            let oc_e = s.op(
                                Encode::<Fp8Channel, mapping::OCodesDm>::new(),
                                (&a_p, &osc_ve),
                            );
                            let or_e = s.op(Transfer::<mapping::ORouteDmP, Tdma>::new(), &oc_e);
                            let mn0 = s.op(Normalize::<Hidden, 897988541>::new(), (&m0, &w_nm));
                            let msc0 = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &mn0);
                            let msc_v0 =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &msc0);
                            let mc0 = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&mn0, &msc_v0),
                            );
                            let mr0 = s.op(Transfer::<mapping::ActRouteDm, Tdma>::new(), &mc0);
                            let mn1 = s.op(Normalize::<Hidden, 897988541>::new(), (&m1, &w_nm));
                            let msc1 = s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &mn1);
                            let msc_v1 =
                                s.op(Transfer::<mapping::ActScVrf, Direct<Sub>>::new(), &msc1);
                            let mc1 = s.op(
                                Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                (&mn1, &msc_v1),
                            );
                            let mr1 = s.op(Transfer::<mapping::ActRouteDm, Tdma>::new(), &mc1);
                            let sum_p2 = s.op(Add::<Direct<Sub>>::default(), (&res_p2, &o_p2));
                            let mid_hbm_p2 = s.op(
                                Transfer::<mapping::MidHbm, Tdma>::new(),
                                (mid_hbm, te_o, &sum_p2),
                            );

                            let o_asc_pv = s.op(
                                Transfer::<mapping::OActScVrfP, Direct<Sub>>::new(),
                                &o_asc_p,
                            );
                            let res_p = s.op(
                                Transfer::<mapping::OutHiddenDmP, Tdma>::new(),
                                (&x_hbm, te_prev),
                            );
                            let res_e =
                                s.op(Transfer::<mapping::OutHiddenDmP, Tdma>::new(), (&x_hbm, te));
                            let w_gate =
                                s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v8, l));
                            let o_p = s.op(
                                Contract::<mapping::OutHiddenDmP, Direct<Main>>::new(),
                                (&otrf_p, &o_asc_pv, &w_o, &o_wsc),
                            );
                            let otrf_e =
                                s.op(Transfer::<mapping::OTrfP, Switch<Sub>>::new(), &or_e);
                            let o_asc_e = s.op(
                                Transfer::<mapping::OActScRepDmP, Switch<Sub>>::new(),
                                &osc_e,
                            );
                            let sum_p = s.op(Add::<Direct<Sub>>::default(), (&res_p, &o_p));
                            let mid_hbm_p = s.op(
                                Transfer::<mapping::MidHbm, Tdma>::new(),
                                (mid_hbm_p2, te_prev, &sum_p),
                            );

                            let o_asc_ev = s.op(
                                Transfer::<mapping::OActScVrfP, Direct<Sub>>::new(),
                                &o_asc_e,
                            );
                            let o_e = s.op(
                                Contract::<mapping::OutHiddenDmP, Direct<Main>>::new(),
                                (&otrf_e, &o_asc_ev, &w_o, &o_wsc),
                            );
                            let mtrf0 = s.op(Transfer::<mapping::ActTrf, Switch<Sub>>::new(), &mr0);
                            let g_asc0 =
                                s.op(Transfer::<mapping::MlpActScDm, Switch<Sub>>::new(), &msc0);
                            let sum_e = s.op(Add::<Direct<Sub>>::default(), (&res_e, &o_e));
                            let mid_all = s.op(
                                Transfer::<mapping::MidHbm, Tdma>::new(),
                                (mid_hbm_p, te, &sum_e),
                            );
                            let w_up =
                                s.op(Transfer::<mapping::MlpWeightDm, Tdma>::new(), (&v9, l));

                            let (ch_hbm, sh_hbm, mtrf_p, g_asc_p, mr_e, msc_e) = s.fold(
                                Range {
                                    start: t128.start,
                                    end: te_prev,
                                },
                                (sw_fp8_init, sw_sc_init, mtrf0, g_asc0, mr1, msc1),
                                |s, t, (ch, sh, mtrf, g_asc_dm, mr_next, msc_next)| {
                                    let g_asc = s.op(
                                        Transfer::<mapping::MlpActScVrf, Direct<Sub>>::new(),
                                        &g_asc_dm,
                                    );
                                    let g_wsc = s.op(
                                        Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(),
                                        &w_gate,
                                    );
                                    let m_n2 = s.op(
                                        Transfer::<mapping::ActInDm, Tdma>::new(),
                                        (&mid_all, t + 2),
                                    );
                                    let g = s.op(
                                        Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                        (&mtrf, &g_asc, &w_gate, &g_wsc),
                                    );
                                    let mtrf_n = s.op(
                                        Transfer::<mapping::ActTrf, Switch<Sub>>::new(),
                                        &mr_next,
                                    );
                                    let u_wsc = s.op(
                                        Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(),
                                        &w_up,
                                    );
                                    let u = s.op(
                                        Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                        (&mtrf, &g_asc, &w_up, &u_wsc),
                                    );
                                    let g_asc_n = s.op(
                                        Transfer::<mapping::MlpActScDm, Switch<Sub>>::new(),
                                        &msc_next,
                                    );
                                    let sw = s.op(SwiGlu::new(), (&g, &u));
                                    let da_loc = s.op(
                                        Magnitude::<Intermediate, mapping::DAmaxLocDm>::new(),
                                        &sw,
                                    );
                                    let da_tr = s.op(
                                        Transfer::<mapping::DAmaxTrDm, Switch<Sub>>::new(),
                                        &da_loc,
                                    );
                                    let mn_n2 =
                                        s.op(Normalize::<Hidden, 897988541>::new(), (&m_n2, &w_nm));
                                    let da_cl = s
                                        .op(Max::<Intermediate, mapping::DAmaxClDm>::new(), &da_tr);
                                    let da_peer = s.op(
                                        Transfer::<mapping::DAmaxClDm, ClusterSwap>::new(),
                                        &da_cl,
                                    );
                                    let msc_n2 =
                                        s.op(Scale::<Fp8Channel, mapping::ActScDm>::new(), &mn_n2);
                                    let msc_vn2 = s.op(
                                        Transfer::<mapping::ActScVrf, Direct<Sub>>::new(),
                                        &msc_n2,
                                    );
                                    let da = s.op(
                                        Max::<Intermediate, mapping::DAmaxRepDm>::new(),
                                        (&da_cl, &da_peer),
                                    );
                                    let dsc_tr =
                                        s.op(Scale::<Fp8Channel, mapping::DAmaxRepDm>::new(), &da);
                                    let dsc_dm = s.op(
                                        Transfer::<mapping::DScDm, Switch<Sub>>::new(),
                                        &dsc_tr,
                                    );
                                    let mc_n2 = s.op(
                                        Encode::<Fp8Channel, mapping::ActCodesDm>::new(),
                                        (&mn_n2, &msc_vn2),
                                    );
                                    let mr_n2 =
                                        s.op(Transfer::<mapping::ActRouteDm, Tdma>::new(), &mc_n2);
                                    let dsc_v = s.op(
                                        Transfer::<mapping::DScEncVrf, Direct<Sub>>::new(),
                                        &dsc_dm,
                                    );
                                    let dc = s.op(
                                        Encode::<Fp8Channel, mapping::DCodesDm>::new(),
                                        (&sw, &dsc_v),
                                    );
                                    let dsc_w = s.op(
                                        Transfer::<mapping::DScWriteDm, Switch<Sub>>::new(),
                                        &dsc_tr,
                                    );
                                    let ch1 = s.op(
                                        Transfer::<mapping::SwFp8Hbm, Tdma>::new(),
                                        (ch, t, &dc),
                                    );
                                    let sh1 = s.op(
                                        Transfer::<mapping::RowScHbm, Tdma>::new(),
                                        (sh, t, &dsc_w),
                                    );
                                    (ch1, sh1, mtrf_n, g_asc_n, mr_n2, msc_n2)
                                },
                            );
                            let w_down =
                                s.op(Transfer::<mapping::DownWeightDm, Tdma>::new(), (&v10, l));
                            let g_asc_pv = s.op(
                                Transfer::<mapping::MlpActScVrf, Direct<Sub>>::new(),
                                &g_asc_p,
                            );
                            let g_wsc_p =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_gate);
                            let g_p = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf_p, &g_asc_pv, &w_gate, &g_wsc_p),
                            );
                            let mtrf_e =
                                s.op(Transfer::<mapping::ActTrf, Switch<Sub>>::new(), &mr_e);
                            let g_asc_e =
                                s.op(Transfer::<mapping::MlpActScDm, Switch<Sub>>::new(), &msc_e);
                            let u_wsc_p =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_up);
                            let u_p = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf_p, &g_asc_pv, &w_up, &u_wsc_p),
                            );
                            let (dc_p, dsc_p) = swiglu_quant_128(s, &g_p, &u_p);
                            let ch_p = s.op(
                                Transfer::<mapping::SwFp8Hbm, Tdma>::new(),
                                (ch_hbm, te_prev, &dc_p),
                            );
                            let sh_p = s.op(
                                Transfer::<mapping::RowScHbm, Tdma>::new(),
                                (sh_hbm, te_prev, &dsc_p),
                            );
                            let g_asc_ev = s.op(
                                Transfer::<mapping::MlpActScVrf, Direct<Sub>>::new(),
                                &g_asc_e,
                            );
                            let g_wsc_e =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_gate);
                            let d_in0 = s.op(
                                Transfer::<mapping::DLoadCodesDm, Tdma>::new(),
                                (&ch_p, t128.start),
                            );
                            let d_asc0 = s.op(
                                Transfer::<mapping::DActScDm, Tdma>::new(),
                                (&sh_p, t128.start),
                            );
                            let d_in1 = s.op(
                                Transfer::<mapping::DLoadCodesDm, Tdma>::new(),
                                (&ch_p, t128.start + 1),
                            );
                            let g_e = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf_e, &g_asc_ev, &w_gate, &g_wsc_e),
                            );
                            let u_wsc_e =
                                s.op(Transfer::<mapping::MlpWScVrf, Direct<Sub>>::new(), &w_up);
                            let u_e = s.op(
                                Contract::<mapping::MlpOutDm, Direct<Main>>::new(),
                                (&mtrf_e, &g_asc_ev, &w_up, &u_wsc_e),
                            );
                            let (dc_e, dsc_e) = swiglu_quant_128(s, &g_e, &u_e);
                            let sw_fp8_all = s.op(
                                Transfer::<mapping::SwFp8Hbm, Tdma>::new(),
                                (ch_p, te, &dc_e),
                            );
                            let sw_sc_all = s.op(
                                Transfer::<mapping::RowScHbm, Tdma>::new(),
                                (sh_p, te, &dsc_e),
                            );
                            let d_trf0 =
                                s.op(Transfer::<mapping::DTrf, Direct<Sub>>::new(), &d_in0);
                            let (xh_m, d_trf_p, d_asc_p, d_in_e) = s.fold(
                                Range {
                                    start: t128.start,
                                    end: te_prev,
                                },
                                (x_hbm, d_trf0, d_asc0, d_in1),
                                |s, t, (xh, d_trf, d_asc_dm, d_in_next)| {
                                    let d_asc = s.op(
                                        Transfer::<mapping::DActScVrf, Direct<Sub>>::new(),
                                        &d_asc_dm,
                                    );
                                    let d_wsc = s.op(
                                        Transfer::<mapping::DownWScVrf, Direct<Sub>>::new(),
                                        &w_down,
                                    );
                                    let res = s.op(
                                        Transfer::<mapping::OutHiddenDm, Tdma>::new(),
                                        (&mid_all, t),
                                    );
                                    let d = s.op(
                                        Contract::<mapping::OutHiddenDm, Direct<Main>>::new(),
                                        (&d_trf, &d_asc, &w_down, &d_wsc),
                                    );
                                    let d_trf_n = s.op(
                                        Transfer::<mapping::DTrf, Direct<Sub>>::new(),
                                        &d_in_next,
                                    );
                                    let d_in_n2 = s.op(
                                        Transfer::<mapping::DLoadCodesDm, Tdma>::new(),
                                        (&sw_fp8_all, t + 2),
                                    );
                                    let d_asc_n = s.op(
                                        Transfer::<mapping::DActScDm, Tdma>::new(),
                                        (&sw_sc_all, t + 1),
                                    );
                                    let sum = s.op(Add::<Direct<Sub>>::default(), (&res, &d));
                                    let xh1 = s.op(Transfer::<I11, Tdma>::new(), (xh, t, &sum));
                                    (xh1, d_trf_n, d_asc_n, d_in_n2)
                                },
                            );
                            let d_asc_pv =
                                s.op(Transfer::<mapping::DActScVrf, Direct<Sub>>::new(), &d_asc_p);
                            let d_wsc =
                                s.op(Transfer::<mapping::DownWScVrf, Direct<Sub>>::new(), &w_down);
                            let res_p = s.op(
                                Transfer::<mapping::OutHiddenDm, Tdma>::new(),
                                (&mid_all, te_prev),
                            );
                            let d_asc_e =
                                s.op(Transfer::<mapping::DActScDm, Tdma>::new(), (&sw_sc_all, te));
                            let res_e = s.op(
                                Transfer::<mapping::OutHiddenDm, Tdma>::new(),
                                (&mid_all, te),
                            );
                            let (w_q_n, w_k_n, w_v_n) = s.branch(
                                Range {
                                    start: l + 1,
                                    end: layers.end,
                                },
                                0,
                                (w_q, w_k, w_v),
                                |_, prev| prev,
                                |s, _| {
                                    let wqn = s.op(
                                        Transfer::<mapping::QWeightDmP, Tdma>::new(),
                                        (&v3, l + 1),
                                    );
                                    let wkn = s.op(
                                        Transfer::<mapping::KvWeightDmP, Tdma>::new(),
                                        (&v4, l + 1),
                                    );
                                    let wvn = s.op(
                                        Transfer::<mapping::KvWeightDmP, Tdma>::new(),
                                        (&v5, l + 1),
                                    );
                                    (wqn, wkn, wvn)
                                },
                            );
                            let d_p = s.op(
                                Contract::<mapping::OutHiddenDm, Direct<Main>>::new(),
                                (&d_trf_p, &d_asc_pv, &w_down, &d_wsc),
                            );
                            let d_trf_e =
                                s.op(Transfer::<mapping::DTrf, Direct<Sub>>::new(), &d_in_e);
                            let sum_p = s.op(Add::<Direct<Sub>>::default(), (&res_p, &d_p));
                            let xh_e = s.op(Transfer::<I11, Tdma>::new(), (xh_m, te_prev, &sum_p));
                            let d_asc_ev =
                                s.op(Transfer::<mapping::DActScVrf, Direct<Sub>>::new(), &d_asc_e);
                            let d_e = s.op(
                                Contract::<mapping::OutHiddenDm, Direct<Main>>::new(),
                                (&d_trf_e, &d_asc_ev, &w_down, &d_wsc),
                            );
                            let sum_e = s.op(Add::<Direct<Sub>>::default(), (&res_e, &d_e));
                            let x_next = s.op(Transfer::<I11, Tdma>::new(), (xh_e, te, &sum_e));
                            (x_next, cache1, w_q_n, w_k_n, w_v_n)
                        },
                    );
                    (out_hbm, cache_out)
                },
            )
        },
    );
    out_hbm
}
