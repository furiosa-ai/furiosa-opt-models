//! How a layer's tensors lie over clusters, slices and a slice's memory, `R` rows a tile.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{
    ClDown, ClInter, ClO, ClQ, DownE, DownS, Groups, Hidden, Inter16th, Inter32nd, InterHalf,
    Intermediate, MlpE, MlpS, OE, OS, QE, QS, Reach, Spec,
};
use crate::Module;
use crate::models::decoder::catalog::{Head, KvHeads};
use crate::models::decoder::launch::SCALE;
use crate::ops::functional::activation::SwiGlu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention;
use crate::ops::functional::linear::axis::Max;
use crate::ops::functional::linear::dot::Contract;
use crate::ops::functional::linear::scale::{Encode, Magnitude, Quantize, Scale};
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::contramap::ClusterSwap;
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
type SliceMax<C, R> = RowScales<ClInter<C>, InterOutS<C, R>, R>;
type TileMax<C, R> = RowScales<
    ClInter<C>,
    m![
        R / 8 # 16,
        { Symbol<Intermediate<C>> } % ({ Symbol<InterHalf<C>> }) / ({ Symbol<Inter32nd<C>> })
    ],
    R,
>;
type ClusterMax<C, R> = RowScales<ClInter<C>, m![R / 8 # 16, 16], R>;
pub(super) type TileScales<R> = RowScales<ClRep, m![R / 8 # 16, 16], R>;
pub(super) type SliceScales<R> = RowScales<ClRep, m![16, R / 8 # 16], R>;
pub(super) type InterCodes<C, R> = Rows<
    f8e4m3,
    ClInter<C>,
    InterOutS<C, R>,
    R,
    m![{ Symbol<Intermediate<C>> } % ({ Symbol<Inter32nd<C>> })],
>;

/// The gated product of a tile, its rows scaled across both clusters: the codes, and the scales by
/// row tile and in every slice.
pub(super) struct Gated<C, R>(PhantomData<fn() -> (C, R)>);

impl<C, R> Gated<C, R> {
    pub(super) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<C: Spec, R: AxisName> Module<(&InterOut<C, R>, &InterOut<C, R>)> for Gated<C, R> {
    type Output = (InterCodes<C, R>, TileScales<R>, SliceScales<R>);

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (&InterOut<C, R>, &InterOut<C, R>),
    ) -> Self::Output {
        let product = SwiGlu.forward(device, (gate, up));
        let max = Magnitude::<Intermediate<C>, SliceMax<C, R>>::new().forward(device, &product);
        let max = Spread::<TileMax<C, R>>::new().forward(device, &max);
        let max = Max::<Intermediate<C>, ClusterMax<C, R>>::new().forward(device, &max);
        let peer = Contramap::<ClusterMax<C, R>, ClusterSwap>::new().forward(device, &max);
        let max = Max::<Intermediate<C>, TileScales<R>>::new().forward(device, (&max, &peer));
        let scales = Scale::<Fp8Channel, TileScales<R>>::new().forward(device, &max);
        let everywhere = Spread::<SliceScales<R>>::new().forward(device, &scales);
        let factors =
            Fill::<RowFactors<ClInter<C>, InterOutS<C, R>, R>>::new().forward(device, &everywhere);
        let codes =
            Encode::<Fp8Channel, InterCodes<C, R>>::new().forward(device, (&product, &factors));
        (codes, scales, everywhere)
    }
}
