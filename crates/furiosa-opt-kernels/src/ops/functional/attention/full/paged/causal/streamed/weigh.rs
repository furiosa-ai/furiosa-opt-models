//! Attention weights and the values they sum.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::primitives::fold::dot::products::{Plain, Products, Through};
use crate::ops::primitives::{Bare, Fold, Main, Monoid, Packets, ZipWith};

/// Weights `exp(scale * score - peak)` of the keys each query sees.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Exponents;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<(
        f32,
        &Scores<Chips, KvHeads, Groups>,
        &Hidden<Chips, KvHeads, Groups>,
        &Top<Chips, KvHeads, Groups>,
    )> for Exponents
{
    type Output = Weights<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, raw, hidden, top): (
            f32,
            &Scores<Chips, KvHeads, Groups>,
            &Hidden<Chips, KvHeads, Groups>,
            &Top<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        ZipWith::<Weights<Chips, KvHeads, Groups>>::eights(Main, |x, (hidden, top)| {
            let seen = Bare::tagged(x, hidden).select(HIDDEN, const { f32::from_bits(LOWEST) });
            seen.narrow().fma_neg_scale(top, scale).neg_exp().widen()
        })
        .forward(device, (raw.view(), (hidden, top)))
    }
}

/// Fills the operand registers with a block's weights.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterWeights;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>
    Module<&Weights<Chips, KvHeads, Groups>> for RegisterWeights
{
    type Output = WeightRegister<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        weights: &Weights<Chips, KvHeads, Groups>,
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(device, weights.view())
    }
}

/// Sums a span's values and ones by the resident weights.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Weigh;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        &Values<Chips, KvHeads, Head>,
        &WeightRegister<Chips, KvHeads, Groups>,
    )> for Weigh
{
    type Output = Product<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (value, weights): (
            &Values<Chips, KvHeads, Head>,
            &WeightRegister<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        type Spread<KvHeads, Head> = m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4];
        Fold::<
            { Monoid::Sum },
            Product<Chips, KvHeads, Groups, Head>,
            Products<
                Packets<m![{ C<Head> } / 32, { K<KvHeads> } % 4], m![{ C<Head> } % 32]>,
                Packets<m![{ Spread<KvHeads, Head> }, { C<Head> } % 32 / 16], m![{ C<Head> } % 16]>,
                Packets<
                    m![{ Spread<KvHeads, Head> }, { Q<KvHeads> } % 4 / 2],
                    m![{ C<Head> } % 32],
                >,
                Packets<m![{ C<Head> } / 32, { Q<KvHeads> } % 4 / 2], m![{ C<Head> } % 32]>,
                Packets<
                    m![
                        { C<Head> } / 32,
                        { Q<KvHeads> } % 4 / 2,
                        { Q<KvHeads> } % 2,
                        Groups,
                        { C<Head> } % 32 / 8
                    ],
                    m![{ C<Head> } % 8],
                >,
            >,
        >::products(
            Through::<Spread<KvHeads, Head>>::new(SwitchConfig::Broadcast01 {
                slice1: Keys::<KvHeads>::SIZE / 4,
                slice0: 1,
                time0: 4,
            }),
            LaneMode::Sequential,
            Plain,
        )
        .forward(device, (value.view(), weights, ()))
    }
}
