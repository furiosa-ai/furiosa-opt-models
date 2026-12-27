//! Query-key scores of a resident span.

use furiosa_opt_std::prelude::*;

use super::*;
use crate::Module;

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
        device
        .sub
        .begin(
            key.view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, Keys % { SLICE_KEYS }, Head]>(
                    head,
                ),
        )
        .fetch::<m![
            Keys % 8,
            Keys % { SLICE_KEYS } / 16,
            Head / 16,
            Keys % 16 / 8
        ], m![Head % 16]>()
        .collect::<m![
            Keys % 8,
            Keys % { SLICE_KEYS } / 16,
            Head / 16,
            Keys % 16 / 8
        ], m![Head % 16]>()
        .to_trf()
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
        device
        .sub
        .begin(
            value
                .view()
                .tile::<m![KvHeads % 2], 1, m![KvHeads % 2 = 1 # 2, { Ch<Head> }, Keys % { SLICE_KEYS }]>(
                    head,
                ),
        )
        .fetch::<
            m![{ Ch<Head> } % 8, { Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8],
            m![Keys % 16],
        >()
        .collect::<
            m![{ Ch<Head> } % 8, { Ch<Head> } / 16, Keys % { SLICE_KEYS } / 16, { Ch<Head> } % 16 / 8],
            m![Keys % 16],
        >()
        .to_trf()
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
        type Stream<Groups, Head> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Head / 16
        ];
        type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
        type Sums<Groups> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Keys % 16 / 8
        ];
        device
        .main
        .begin(query.view())
        .fetch::<m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16], m![Queries % 2, Head % 16]>()
        .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / SLICE_KEYS,
            slice0: 1,
            time0: 8,
        })
        .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(key)
        .contract_packet::<m![Queries % 2]>()
        .contract_time::<Sums<Groups>>()
        .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>().vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit()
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
        type Stream<Groups, Head> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Head / 16
        ];
        type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
        type Sums<Groups> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Keys % 16 / 8
        ];
        device
        .main
        .begin(query.view())
        .fetch::<m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16], m![Queries % 2, Head % 16]>()
        .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / SLICE_KEYS,
            slice0: 1,
            time0: 8,
        })
        .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(key)
        .contract_packet::<m![Queries % 2]>()
        .contract_time::<Sums<Groups>>()
        .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>().vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (base, -scale))
            .vector_fp_unary(FpUnaryOp::NegExp)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_clip(ClipBinaryOpF32::Min, CEILING)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit_view(head_mut(weights, head));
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
        type Stream<Groups, Head> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Head / 16
        ];
        type Steps<Groups, Head> = m![{ Stream<Groups, Head> }, Keys % 16 / 8];
        type Sums<Groups> = m![
            { RowPair },
            Keys % { SLICE_KEYS } / 16,
            { RowGroup },
            Groups,
            Keys % 16 / 8
        ];
        device
        .main
        .begin(query.view())
        .fetch::<m![{ RowPair }, Keys % { SLICE_KEYS } / 16, Head / 16], m![Queries % 2, Head % 16]>()
        .switch::<Slices, Stream<Groups, Head>>(SwitchConfig::Broadcast01 {
            slice1: Keys::SIZE / SLICE_KEYS,
            slice0: 1,
            time0: 8,
        })
        .collect::<m![{ Stream<Groups, Head> }, Queries % 2], m![Head % 16]>()
        .contract_outer::<Steps<Groups, Head>, m![Queries % 2, Head % 16], _, _, _>(key)
        .contract_packet::<m![Queries % 2]>()
        .contract_time::<Sums<Groups>>()
        .contract_lane::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Sums<Groups> }, Queries % 2, Keys % 8 / 4], m![Keys % 4]>().vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, (base, -scale))
            .vector_fp_unary(FpUnaryOp::NegExp)
            .vector_widen_concat::<m![{ Sums<Groups> }, Queries % 2], m![Keys % 8]>()
            .vector_clip(ClipBinaryOpF32::Min, CEILING)
            .vector_final()
            .commit_trim::<m![Keys % 8]>()
            .commit_cast::<bf16>()
            .commit()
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
