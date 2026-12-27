//! Attention weights and the values they sum.

use furiosa_opt_std::prelude::*;

use super::score::masked;
use super::*;
use crate::Module;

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
        masked(device, (raw, hidden))
        .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (top, -scale))
        .vector_fp_unary(FpUnaryOp::NegExp)
        .vector_widen_concat::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 8],
            m![{ K<KvHeads> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ K<KvHeads> } % 8 # 16]>()
        .commit_trim::<m![{ K<KvHeads> } % 8]>()
        .commit()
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
        device
        .sub
        .begin(weights.view())
        .fetch::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 16],
            m![{ K<KvHeads> } % 16],
        >()
        .collect::<
            m![{ Q<KvHeads> } % 2, Groups, { Q<KvHeads> } % 4 / 2, { K<KvHeads> } / 16],
            m![{ K<KvHeads> } % 16],
        >()
        .to_trf()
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
        device
        .main
        .begin(value.view())
        .fetch::<m![{ C<Head> } / 32, { K<KvHeads> } % 4], m![{ C<Head> } % 32]>()
        .switch::<Slices<KvHeads>, m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4]>(
            SwitchConfig::Broadcast01 {
                slice1: Keys::<KvHeads>::SIZE / 4,
                slice0: 1,
                time0: 4,
            },
        )
        .collect::<
            m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4, { C<Head> } % 32 / 16],
            m![{ C<Head> } % 16],
        >()
        .contract_outer::<
            m![{ C<Head> } / 32, { K<KvHeads> } / 4, { K<KvHeads> } % 4, { Q<KvHeads> } % 4 / 2],
            m![{ C<Head> } % 32],
            _,
            _,
            _,
        >(weights)
        .contract_packet::<m![{ C<Head> } % 32]>()
        .contract_time::<m![{ C<Head> } / 32, { Q<KvHeads> } % 4 / 2]>()
        .contract_lane::<
            m![
                { C<Head> } / 32,
                { Q<KvHeads> } % 4 / 2,
                { Q<KvHeads> } % 2,
                Groups,
                { C<Head> } % 32 / 8
            ],
            m![{ C<Head> } % 8],
        >(LaneMode::Sequential)
        .commit_trim::<m![{ C<Head> } % 8]>()
        .commit()
    }
}
