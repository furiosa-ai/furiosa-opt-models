//! Attention weights and the values they sum.

use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve;
use crate::primitives::hardware::ve::{Packets, Routed};
use crate::primitives::{Contract, Transport, ZipWith, contract, contramap, zip_with};
use furiosa_opt_std::prelude::*;

use super::*;

/// Weights `exp(scale * score - peak)` of the keys each query sees.
pub fn exponents<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    scale: f32,
    raw: &Scores<Chips, KvHeads, Groups>,
    hidden: &Hidden<Chips, KvHeads, Groups>,
    top: &Top<Chips, KvHeads, Groups>,
) -> Weights<Chips, KvHeads, Groups> {
    zip_with(
        device,
        ZipWith::<Weights<Chips, KvHeads, Groups>>::eights(|x, (hidden, top)| {
            let seen =
                ve::Value::tagged(x, hidden).select(HIDDEN, const { f32::from_bits(LOWEST) });
            seen.narrow().fma_neg_scale(top, scale).neg_exp().widen()
        }),
        (raw.view(), (hidden, top)),
    )
}

/// Fills the operand registers with a block's weights.
pub fn register_weights<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    weights: &Weights<Chips, KvHeads, Groups>,
) -> WeightRegister<Chips, KvHeads, Groups> {
    contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        weights.view(),
    )
}

/// Sums a span's values and ones by the resident weights.
pub fn weigh<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    value: &Values<Chips, KvHeads, Head>,
    weights: &WeightRegister<Chips, KvHeads, Groups>,
) -> Product<Chips, KvHeads, Groups, Head> {
    type Spread<KvHeads, Head> = m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4];
    contract(
        device,
        Contract::<
            Product<Chips, KvHeads, Groups, Head>,
            { Transport::Switch(Tu::Main) },
            Nest<
                Routed<
                    Spread<KvHeads, Head>,
                    Packets<
                        m![{ Spread<KvHeads, Head> }, { C<Head> } % 32 / 16],
                        m![{ C<Head> } % 16],
                        m![{ C<Head> } % 16],
                        m![{ C<Head> } / 32, { K<KvHeads> } % 4],
                        m![{ C<Head> } % 32],
                    >,
                >,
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
        >::new(LaneMode::Sequential),
        (
            (
                value.view(),
                SwitchConfig::Broadcast01 {
                    slice1: Keys::<KvHeads>::SIZE / 4,
                    slice0: 1,
                    time0: 4,
                },
            ),
            weights,
            (),
        ),
    )
}
