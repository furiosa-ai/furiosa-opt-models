use super::launch::Normalized;
use super::{Cluster, Output, Tile};
pub(crate) use super::{
    PairLocal, PairSlices, Pairs, Queries, QueryLocal, QuerySlices, QuerySpread, Reduced,
};
use crate::ops::functional::linear::query::group::Group;
use crate::ops::functional::normalization::Scaled;
use crate::ops::primitives::fold::dot::products::{Between, Products, Stay, Turned};
use crate::ops::primitives::{Fold, Monoid, Packets, Prefix};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;
use crate::{Module, ops::functional::linear::Affine};
pub(crate) use activation::{Fill, Quantize, RowScales};
use furiosa_opt_std::prelude::*;
pub(crate) use spread::{PairRows, PairScales, Stage};
use std::marker::PhantomData;
pub(crate) use to_dm::ToDm;

mod activation;
pub mod channel;
mod produce;
mod sink;
pub(crate) mod source;
mod spread;
mod to_dm;
pub(crate) mod value;

pub(crate) type Slice<Hidden, Heads> = m![
    Heads % (Heads / 2) / (Heads / 4),
    Heads % (Heads / 4) / (Heads / 8),
    Hidden / 64
];
pub(crate) type Weight<Hidden, Heads, Head> = DmTensor<
    f8e4m3,
    Chip,
    Cluster<Heads>,
    Slice<Hidden, Heads>,
    m![Head / 64, Heads % (Heads / 8), Head % 64, Hidden % 64],
>;
pub type Layout<Hidden, Heads, Head> = m![
    Heads / (Heads / 2),
    Heads % (Heads / 2) / (Heads / 4),
    Heads % (Heads / 4) / (Heads / 8),
    Hidden / 64,
    Head / 64,
    Heads % (Heads / 8),
    Head % 64,
    Hidden % 64
];
pub type Stored<Hidden, Heads, Head> = HbmTensor<f8e4m3, Chip, Layout<Hidden, Heads, Head>>;
pub type StoredIn<Hidden, Heads, Head, X = Hbm> =
    <X as Memory>::Tensor<f8e4m3, Chip, Layout<Hidden, Heads, Head>>;
/// A head projection's stored weight: its codes, with `S` the row scales it keeps, if any.
pub type Weights<Hidden, Heads, Head, S = ()> = crate::tensor::quant::fp8::ChannelScaled<
    m![Hidden],
    m![Heads, Head],
    Stored<Hidden, Heads, Head>,
    S,
>;
pub type WeightsIn<Hidden, Heads, Head, S = (), X = Hbm> = crate::tensor::quant::fp8::ChannelScaled<
    m![Hidden],
    m![Heads, Head],
    StoredIn<Hidden, Heads, Head, X>,
    S,
>;
/// The value projection's row scales, its heads' scales.
pub type HeadScales<Heads, Head, D = f32> = HbmTensor<D, Chip, m![Heads, Head]>;
pub type HeadScalesIn<Heads, Head, D = f32, X = Hbm> =
    <X as Memory>::Tensor<D, Chip, m![Heads, Head]>;
pub(crate) type Input<Hidden, G> =
    DmTensor<f8e4m3, Chip, m![2], m![4, Hidden / 64], m![G, Tile, Hidden % 64]>;
pub(crate) type Lanes<Hidden, G, Heads> = TrfTensor<
    f8e4m3,
    Chip,
    Cluster<Heads>,
    Slice<Hidden, Heads>,
    m![Tile % 8],
    m![G, Tile / 8, Hidden % 64],
>;
pub(crate) type ValueScale<Hidden, Heads, Head, D = f32> =
    DmTensor<D, Chip, Cluster<Heads>, Slice<Hidden, Heads>, m![Heads % (Heads / 8), Head]>;
pub(crate) type RowGroups<G, Heads, D = bf16> =
    DmTensor<D, Chip, Cluster<Heads>, Reduced<G, Heads, <G as Group>::Copies>, m![Tile % 8]>;
pub(crate) type HeadScale<G, Heads, Head> = VrfTensor<
    f32,
    Chip,
    Cluster<Heads>,
    Reduced<G, Heads, <G as Group>::Copies>,
    m![Heads % (Heads / 8), Head],
>;

type Outputs<Heads, Head> = m![Heads % (Heads / 8), Head / 64, Head % 64];

pub(crate) struct Counted<'a, Hidden: AxisName, G: Group, Heads: AxisName, Spread: M, Local: M> {
    pub(crate) lanes: &'a Lanes<Hidden, G, Heads>,
    pub(crate) groups: usize,
    pub(crate) output: PhantomData<(Spread, Local)>,
}

/// The projection of a period's rows, known up to each row's scale and each head's, which the
/// head norm cancels.
impl<Hidden: AxisName, Head: AxisName, G: Group, Heads: AxisName, Spread: M, Local: M>
    Module<Counted<'_, Hidden, G, Heads, Spread, Local>>
    for Affine<&Weight<Hidden, Heads, Head>, ()>
{
    type Output = Scaled<Output<G, Heads, Head, Spread, Local>>;

    fn forward(
        &self,
        context: &mut Device,
        input: Counted<'_, Hidden, G, Heads, Spread, Local>,
    ) -> Self::Output {
        let (weight, lanes, groups) = (self.weight, input.lanes, input.groups);
        let mut output: DmTensor<
            bf16,
            Chip,
            Cluster<Heads>,
            Reduced<G, Heads, Spread>,
            m![{ Local }, Tile % 8, Head],
        > = DmTensor::new();
        let products = Fold::<
            { Monoid::Sum },
            DmTensor<bf16, _, _, Reduced<G, Heads, Spread>, m![1]>,
            Products<
                Packets<Outputs<Heads, Head>, m![Hidden % 64]>,
                Packets<m![{ Outputs<Heads, Head> }, Hidden % 64 / 32], m![Hidden % 32]>,
                Packets<m![{ Outputs<Heads, Head> }, G, Tile / 8], m![Hidden % 64]>,
                Packets<m![{ Outputs<Heads, Head> }, G, Tile / 8], m![1]>,
                Packets<m![{ Outputs<Heads, Head> }, G, Tile / 8], m![Tile % 8]>,
            >,
        >::products(
            Stay,
            LaneMode::Interleaved,
            Turned::<_, m![{ Local }, Head / 64, Head % 64 / 4, Tile % 8], m![Head % 4]>::new(
                Between::<m![{ Local }, Head / 64, Head % 64]>::new(),
            ),
        );
        if const { G::SIZE == 1 } {
            let live = Prefix::<m![Tile / 8]>::new(groups);
            products.forward(
                &mut *context,
                (weight.view(), lanes, (output.view_mut(), live)),
            );
        } else {
            products.forward(&mut *context, (weight.view(), lanes, output.view_mut()));
        }
        // SAFETY: BF16's slice names for Reduced's slices; no sum moves.
        Scaled::new(unsafe { output.reshape() })
    }
}
