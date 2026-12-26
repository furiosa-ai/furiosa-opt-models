//! The attention stage's tensors: a slice multiplies 64 rows, for all of a head's groups.

use furiosa_opt_std::prelude::*;

use super::super::super::{super::HeadGain, ClO, ClQ, Groups, Hidden, KvHeads, QWidth};
use super::super::{
    map::*,
    whole::tile::{R, Tiles},
};
use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

axes![OutPairs = 4];

/// A tile's half, over half the slices.
type Half = m![R / 64];
type Groups8 = m![R % 64 / 8];

// # Weights, a copy for each half
pub(super) type QWeightDm = Weight<
    ClQ,
    m![2, KvHeads % 4, Hidden / 128],
    m![Groups, Head, Hidden % 128],
    m![2, KvHeads % 4, Groups, 8],
    m![Head],
>;
pub(super) type KvWeightDm = Weight<
    ClQ,
    m![2, KvHeads % 4, Hidden / 128],
    m![Head, Hidden % 128],
    m![2, KvHeads % 4, 32],
    m![Head],
>;
pub(super) type OWeightDm = Weight<
    ClO,
    m![2, Hidden % 2048 / 512, QWidth / 128],
    m![Hidden % 512, QWidth % 128],
    m![2, Hidden % 2048 / 128, 8],
    m![Hidden % 128],
>;

// # Slices of a projection's output
pub(super) type QStoreS = m![{ Half }, KvHeads % 4, Groups, { Groups8 }];
pub(super) type KvStoreS = m![{ Half }, KvHeads % 4, 1 # 4, { Groups8 }];
pub(super) type OutHiddenS = m![{ Half }, Hidden % 2048 / 128, { Groups8 }];
pub(super) type QScaleS = m![{ Half }, OutPairs, Groups, { Groups8 }];
pub(super) type KvScaleS = m![{ Half }, OutPairs, 1 # 4, { Groups8 }];

// # Outputs, and the factors that scale them
pub(super) type QStore = Rows<bf16, ClQ, QStoreS, R, m![Head]>;
pub(super) type KvStore = Rows<bf16, ClQ, KvStoreS, R, m![Head]>;
pub(super) type OutHidden = Rows<bf16, ClO, OutHiddenS, R, m![Hidden % 128]>;
pub(super) type QOutFactors = OutFactors<ClRep, QScaleS, m![Head]>;
pub(super) type KvOutFactors = OutFactors<ClRep, KvScaleS, m![Head]>;
pub(super) type OOutFactors = OutFactors<ClO, OutHiddenS, m![Hidden % 128]>;
pub(super) type QNorm = HeadGain<QStoreS>;
pub(super) type KNorm = HeadGain<KvStoreS>;
pub(super) type Turn = Rows<bf16, ClRep, m![{ Half }, 16, { Groups8 }], R, m![Head]>;
/// A tile's scales in every slice.
pub(super) type Everywhere = RowScales<ClRep, m![{ Half }, 16, { Groups8 }], R>;

// # The registers of the rows a projection multiplies
pub(super) type HiddenRoute = Rows<
    f8e4m3,
    ClRep,
    m![{ Half }, R % 64 / 8 % 4, Hidden / 128],
    R,
    m![R % 64 / 32, Hidden % 128],
>;
pub(super) type HiddenTrf = RowCodes<
    ClRep,
    m![{ Half }, OutPairs, Hidden / 128],
    R,
    m![R % 64 / 32, Hidden % 128 / 32, R % 64 / 8 % 4, Hidden % 32],
>;
pub(super) type AttendedRoute =
    Rows<f8e4m3, ClO, m![{ Half }, R % 64 / 8 % 4, QWidth / 128], R, m![R % 64 / 32, QWidth % 128]>;
pub(super) type AttendedTrf = RowCodes<
    ClO,
    m![{ Half }, Hidden % 2048 / 512, QWidth / 128],
    R,
    m![R % 64 / 32, QWidth % 128 / 32, R % 64 / 8 % 4, QWidth % 32],
>;

/// The residual stream between attention and the feed-forward.
pub(super) type MiddleHbm =
    HbmTensor<bf16, Chip, m![Tiles, Hidden / 128, R / 8, R % 8, Hidden % 128]>;
