//! How a layer's tensors lie over clusters, slices and a slice's memory, `R` rows a tile.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{
    ClDown, ClInter, ClO, ClQ, DownE, DownS, EPSILON, Groups, Hidden, Inter16th, Inter32nd,
    InterHalf, Intermediate, KvHeads, MlpE, MlpS, OE, OS, QE, QS, Reach, SCALE,
};
use crate::Module;
use crate::models::decoder::attention::Head;
use crate::ops::{
    attention,
    linear::{
        contract::Contract,
        scale::{Encode, Magnitude, Quantize, Scale},
    },
    method::{Direct, Main, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{SwiGlu, add::Add},
    reduction::Max,
    transfer::{ClusterSwap, Transfer},
};
use crate::tensor::{
    parallel::Chip,
    scalar::F32,
    scaled::{Fp8Channel, Scaled},
};

/// A tensor by DMA, to or from HBM or between slices.
pub type Move<Dst> = Transfer<Dst, Tdma>;
/// A slice's own rows into its register or memory.
pub type Fill<Dst> = Transfer<Dst, Direct<Sub>>;
/// Rows into the register or memory of other slices.
pub type Spread<Dst> = Transfer<Dst, Switch<Sub>>;
pub type Project<Dst> = Contract<Dst, Direct<Main>>;
pub type Codes<Dst, Scales> = Quantize<Fp8Channel, Dst, Scales>;
pub type Residual<Dst, Unit> = Target<Add, Dst, Direct<Unit>>;
pub type HiddenNorm = RmsNorm<Hidden, EPSILON, Chip, ()>;
pub type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;

axes![OutGroups = 8];

/// Both clusters hold a copy.
pub type ClRep = m![2];

/// A tile's rows, `E` of each in a slice of `S`.
pub type Rows<D, C, S, R, E> = DmTensor<D, Chip, C, S, m![R % 8, { E }]>;
/// One scale a row.
pub type RowScales<C, S, R> = DmTensor<f32, Chip, C, S, m![R % 8]>;
/// One scale a row, beside the rows it scales.
pub type RowFactors<C, S, R> = VrfTensor<f32, Chip, C, S, m![R % 8]>;
/// One scale an output, beside the outputs it scales.
pub type OutFactors<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
/// Rows' codes as a contraction multiplies them.
pub type RowCodes<C, S, R, E> = TrfTensor<f8e4m3, Chip, C, S, m![R % 8], E>;
/// A projection's codes and one scale an output.
pub type Weight<C, S, E, ScaleS, Out> =
    Scaled<DmTensor<f8e4m3, Chip, C, S, E>, DmTensor<f32, Chip, C, ScaleS, Out>, Fp8Channel>;

// # Weights
type KvWeightS = m![1 # 2, KvHeads % 4, Hidden / 128];
type OutScaleS = m![Hidden % 2048 / 128, 16];
type InterScaleS = m![
    Intermediate % InterHalf / Inter16th,
    Intermediate % Inter16th / Inter32nd,
    16
];
pub type QWeightDm = Weight<ClQ, QS, QE, m![KvHeads % 4, Groups, 16], m![Head]>;
pub type KvWeightDm =
    Weight<ClQ, KvWeightS, m![Head, Hidden % 128], m![1 # 2, KvHeads % 4, 32], m![Head]>;
pub type OWeightDm = Weight<ClO, OS, OE, OutScaleS, m![Hidden % 128]>;
pub type InterWeightDm = Weight<ClInter, MlpS, MlpE, InterScaleS, m![Intermediate % Inter32nd]>;
pub type DownWeightDm = Weight<ClDown, DownS, DownE, OutScaleS, m![Hidden % 128]>;

// # Rows between stages
pub type QRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
pub type KvRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;

// # Slices of a projection's output
pub type QStoreS<R> = m![KvHeads % 4, Groups, R / 8 # 16];
pub type KvStoreS<R> = m![1 # 2, KvHeads % 4, R / 8 # 32];
pub type OutHiddenS<R> = m![Hidden % 2048 / 128, R / 8 # 16];
pub type InterOutS<R> =
    m![Intermediate % InterHalf / Inter16th, Intermediate % Inter16th / Inter32nd, R / 8 # 16];
// The same slices, as every cluster's half of the outputs names them.
pub type QScaleS<R> = m![OutGroups, Groups % 2, R / 8 # 16];
pub type KvScaleS<R> = m![OutGroups, R / 8 # 32];
pub type InterScalesS<R> = m![OutGroups, Intermediate % Inter16th / Inter32nd, R / 8 # 16];

// # Outputs, and the factors that scale them
pub type QStore<R> = Rows<bf16, ClQ, QStoreS<R>, R, m![Head]>;
pub type KvStore<R> = Rows<bf16, ClQ, KvStoreS<R>, R, m![Head]>;
pub type OutHidden<R> = Rows<bf16, ClO, OutHiddenS<R>, R, m![Hidden % 128]>;
pub type InterOut<R> = Rows<bf16, ClInter, InterOutS<R>, R, m![Intermediate % Inter32nd]>;
pub type QOutFactors<R> = OutFactors<ClRep, QScaleS<R>, m![Head]>;
pub type KvOutFactors<R> = OutFactors<ClRep, KvScaleS<R>, m![Head]>;
pub type OOutFactors<R> = OutFactors<ClO, OutHiddenS<R>, m![Hidden % 128]>;
pub type InterOutFactors<R> = OutFactors<ClRep, InterScalesS<R>, m![Intermediate % Inter32nd]>;

// # The gated product's codes
/// Each row's largest magnitude of a slice's share, then of a cluster's.
type SliceMax<R> = RowScales<ClInter, InterOutS<R>, R>;
type TileMax<R> = RowScales<ClInter, m![R / 8 # 16, Intermediate % InterHalf / Inter32nd], R>;
type ClusterMax<R> = RowScales<ClInter, m![R / 8 # 16, 16], R>;
pub type TileScales<R> = RowScales<ClRep, m![R / 8 # 16, 16], R>;
pub type SliceScales<R> = RowScales<ClRep, m![16, R / 8 # 16], R>;
pub type InterCodes<R> = Rows<f8e4m3, ClInter, InterOutS<R>, R, m![Intermediate % Inter32nd]>;

/// The gated product of a tile, its rows scaled across both clusters: the codes, and the scales by
/// row tile and in every slice.
pub struct Gated<R>(PhantomData<fn() -> R>);

impl<R> Gated<R> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<R: AxisName> Module<(&InterOut<R>, &InterOut<R>)> for Gated<R> {
    type Output = (InterCodes<R>, TileScales<R>, SliceScales<R>);

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (&InterOut<R>, &InterOut<R>),
    ) -> Self::Output {
        let product = SwiGlu.forward(device, (gate, up));
        let max = Magnitude::<Intermediate, SliceMax<R>>::new().forward(device, &product);
        let max = Spread::<TileMax<R>>::new().forward(device, &max);
        let max = Max::<Intermediate, ClusterMax<R>>::new().forward(device, &max);
        let peer = Transfer::<ClusterMax<R>, ClusterSwap>::new().forward(device, &max);
        let max = Max::<Intermediate, TileScales<R>>::new().forward(device, (&max, &peer));
        let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
        let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
        let factors =
            Fill::<RowFactors<ClInter, InterOutS<R>, R>>::new().forward(device, &everywhere);
        let codes =
            Encode::<Fp8Channel, InterCodes<R>>::new().forward(device, (&product, &factors));
        (codes, scales, everywhere)
    }
}
