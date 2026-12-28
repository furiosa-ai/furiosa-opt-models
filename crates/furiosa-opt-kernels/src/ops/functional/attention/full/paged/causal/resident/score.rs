//! Query-key scores of a resident span.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;
use crate::ops::primitives::fold::dot::products::{Products, Through};
use crate::ops::primitives::{Fold, Monoid, Packets};

/// A query pair's rows, once for each half of the keys, in every slice that holds keys.
type Stream<Groups, Head> = m![
    { RowPair },
    Keys % { SLICE_KEYS } / 16,
    { RowGroup },
    Groups,
    Head / 16
];
type Sums<Groups> = m![
    { RowPair },
    Keys % { SLICE_KEYS } / 16,
    { RowGroup },
    Groups,
    Keys % 16 / 8
];

/// The product of every query of a block with the resident keys, stored in `Dst`.
type Scoring<Dst, Groups, Head> = Fold<
    { Monoid::Sum },
    Dst,
    Products<
        Packets<m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16], m![Queries % 2, Head % 16]>,
        Packets<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>,
        Packets<m![{ Stream<Groups, Head> }, Keys % 16 / 8], m![Queries % 2, Head % 16]>,
        Packets<Sums<Groups>, m![Queries % 2]>,
        Packets<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>,
    >,
>;

const SPREAD: SwitchConfig = SwitchConfig::Broadcast01 {
    slice1: Keys::SIZE / SLICE_KEYS,
    slice0: 1,
    time0: 8,
};

/// Fills the operand registers with head `.1` of a span's keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterKeys;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(&Key<Chips, KvHeads, Head>, usize)> for RegisterKeys
{
    type Output = KeyRegister<Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (key, head): (&Key<Chips, KvHeads, Head>, usize),
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(
            device,
            key.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                ),
        )
    }
}
/// Fills the operand registers with head `.1` of a span's values and ones.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegisterValues;

impl<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>
    Module<(&Value<Chips, KvHeads, Head>, usize)> for RegisterValues
{
    type Output = ValueRegister<Chips, KvHeads, Head>;

    fn forward(
        &self,
        device: &mut Device,
        (value, head): (&Value<Chips, KvHeads, Head>, usize),
    ) -> Self::Output {
        Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new().forward(device, value
                .view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, { Ch<Head> }, Keys % { SLICE_KEYS }]>(
                    head,
                ))
    }
}
/// Scaled product of every query of a block with the resident keys.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Score;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        f32,
        &Query<Chips, KvHeads, Groups, Head>,
        &KeyRegister<Chips, KvHeads, Head>,
    )> for Score
{
    type Output = Scores<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, query, key): (
            f32,
            &Query<Chips, KvHeads, Groups, Head>,
            &KeyRegister<Chips, KvHeads, Head>,
        ),
    ) -> Self::Output {
        Scoring::<Scores<Chips, KvHeads, Groups>, Groups, Head>::mapped(
            Through::<Stream<Groups, Head>>::new(SPREAD),
            LaneMode::Interleaved,
            |x| x.narrow().mul(scale).widen(),
        )
        .forward(device, (query.view(), key, ()))
    }
}

/// Writes `exp(scale * score - base)` as the weights of head `.5`, all of whose keys are visible.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ScoreExponents;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        f32,
        &Query<Chips, KvHeads, Groups, Head>,
        &KeyRegister<Chips, KvHeads, Head>,
        &Base<Chips, KvHeads, Groups>,
        &mut Weights<Chips, KvHeads, Groups>,
        usize,
    )> for ScoreExponents
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (scale, query, key, base, weights, head): (
            f32,
            &Query<Chips, KvHeads, Groups, Head>,
            &KeyRegister<Chips, KvHeads, Head>,
            &Base<Chips, KvHeads, Groups>,
            &mut Weights<Chips, KvHeads, Groups>,
            usize,
        ),
    ) -> Self::Output {
        Scoring::<Weights<Chips, KvHeads, Groups>, Groups, Head>::mapped(
            Through::<Stream<Groups, Head>>::new(SPREAD),
            LaneMode::Interleaved,
            |x| {
                let weights = x.narrow().fma_neg_scale(base, scale).neg_exp().widen();
                weights.min(CEILING)
            },
        )
        .forward(device, (query.view(), key, head_mut(weights, head)));
    }
}

/// As [`ScoreExponents`], into a tensor of its own for keys yet to be hidden.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ScoreShifted;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<(
        f32,
        &Query<Chips, KvHeads, Groups, Head>,
        &KeyRegister<Chips, KvHeads, Head>,
        &Base<Chips, KvHeads, Groups>,
    )> for ScoreShifted
{
    type Output = Scores<Chips, KvHeads, Groups>;

    fn forward(
        &self,
        device: &mut Device,
        (scale, query, key, base): (
            f32,
            &Query<Chips, KvHeads, Groups, Head>,
            &KeyRegister<Chips, KvHeads, Head>,
            &Base<Chips, KvHeads, Groups>,
        ),
    ) -> Self::Output {
        Scoring::<Scores<Chips, KvHeads, Groups>, Groups, Head>::mapped(
            Through::<Stream<Groups, Head>>::new(SPREAD),
            LaneMode::Interleaved,
            |x| {
                let weights = x.narrow().fma_neg_scale(base, scale).neg_exp().widen();
                weights.min(CEILING)
            },
        )
        .forward(device, (query.view(), key, ()))
    }
}

pub(super) fn head_mut<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName>(
    weights: &mut Weights<Chips, KvHeads, Groups>,
    head: usize,
) -> DmTensorViewMut<
    '_,
    bf16,
    Chips,
    Cluster<KvHeads>,
    Slices,
    m![KvHeads % 2 = 1 #{!} 2, Groups, Queries % { TILE_ROWS }, Keys % { SLICE_KEYS }],
> {
    weights.view_mut().tile::<m![KvHeads % 2], 1, m![
        KvHeads % 2 = 1 #{!} 2,
        Groups,
        Queries % { TILE_ROWS },
        Keys % { SLICE_KEYS }
    ]>(head)
}
