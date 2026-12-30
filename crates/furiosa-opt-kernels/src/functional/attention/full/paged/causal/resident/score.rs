//! Query-key scores of a resident span.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Packets, Routed};
use crate::primitives::{Contract, Transport, contract, contramap};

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
type Scoring<Dst, Groups, Head> = Contract<
    Dst,
    { Transport::Switch(Tu::Main) },
    Nest<
        Routed<
            Stream<Groups, Head>,
            Packets<
                m![{ Stream<Groups, Head> }, Queries % 2],
                m![Head % 16],
                m![Head % 16],
                m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16],
                m![Queries % 2, Head % 16],
            >,
        >,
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
pub fn register_keys<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    key: &Key<Chips, KvHeads, Head>,
    head: usize,
) -> KeyRegister<Chips, KvHeads, Head> {
    contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        key.view()
            .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(head),
    )
}

/// Fills the operand registers with head `.1` of a span's values and ones.
pub fn register_values<Chips: M + 'static, KvHeads: AxisName, Head: AxisName>(
    device: &mut Device,
    value: &Value<Chips, KvHeads, Head>,
    head: usize,
) -> ValueRegister<Chips, KvHeads, Head> {
    contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, value
                .view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, { Ch<Head> }, Keys % { SLICE_KEYS }]>(
                    head,
                ))
}

/// Scaled product of every query of a block with the resident keys.
pub fn score<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    scale: f32,
    query: &Query<Chips, KvHeads, Groups, Head>,
    key: &KeyRegister<Chips, KvHeads, Head>,
) -> Scores<Chips, KvHeads, Groups> {
    contract(
        device,
        Scoring::<Scores<Chips, KvHeads, Groups>, Groups, Head>::then(LaneMode::Interleaved, |x| {
            x.plain().narrow().mul(scale).widen()
        }),
        ((query.view(), SPREAD), key, ()),
    )
}

/// Writes `exp(scale * score - base)` as the weights of head `.5`, all of whose keys are visible.
pub fn score_exponents<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    scale: f32,
    query: &Query<Chips, KvHeads, Groups, Head>,
    key: &KeyRegister<Chips, KvHeads, Head>,
    base: &Base<Chips, KvHeads, Groups>,
    weights: &mut Weights<Chips, KvHeads, Groups>,
    head: usize,
) {
    contract(
        device,
        Scoring::<Weights<Chips, KvHeads, Groups>, Groups, Head>::then(
            LaneMode::Interleaved,
            |x| {
                let weights = x
                    .plain()
                    .narrow()
                    .fma_neg_scale(base, scale)
                    .neg_exp()
                    .widen();
                weights.min(CEILING)
            },
        ),
        ((query.view(), SPREAD), key, head_mut(weights, head)),
    );
}

/// As [`ScoreExponents`], into a tensor of its own for keys yet to be hidden.
pub fn score_shifted<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    scale: f32,
    query: &Query<Chips, KvHeads, Groups, Head>,
    key: &KeyRegister<Chips, KvHeads, Head>,
    base: &Base<Chips, KvHeads, Groups>,
) -> Scores<Chips, KvHeads, Groups> {
    contract(
        device,
        Scoring::<Scores<Chips, KvHeads, Groups>, Groups, Head>::then(LaneMode::Interleaved, |x| {
            let weights = x
                .plain()
                .narrow()
                .fma_neg_scale(base, scale)
                .neg_exp()
                .widen();
            weights.min(CEILING)
        }),
        ((query.view(), SPREAD), key, ()),
    )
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
