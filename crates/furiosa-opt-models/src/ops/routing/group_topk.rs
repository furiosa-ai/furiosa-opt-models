//! Packed-rank top-K expert selection and normalized weight emission for `route_group_weighted`.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::group_score::NORM_FLOOR;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

#[allow(clippy::too_many_arguments)]
pub(super) fn pick_topk<
    Experts: AxisName,
    TopK: AxisName,
    Chips: M,
    DCl: M,
    DSl: M,
    const SCALE: u32,
>(
    device: &mut Device,
    eligible: DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
    scores: DmTensor<f32, Chips, DCl, DSl, m![Experts]>,
    _ranks_dm: &DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
    ranks_vrf: &VrfTensor<i32, Chips, DCl, DSl, m![Experts]>,
) -> (
    DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
    DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
) {
    const {
        assert!(Experts::SIZE <= 256);
    }
    let scores_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
        .sub
        .begin(scores.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    drop(scores);

    let mut packed: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
        .main
        .begin(eligible.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, -256_i32)
        .vector_logic(LogicBinaryOpI32::BitOr, ranks_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(eligible);

    let mut chosen_packed: DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]> = DmTensor::new();
    let mut chosen_scores: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = DmTensor::new();
    for at in 0..TopK::SIZE {
        device
            .main
            .begin(packed.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                chosen_packed
                    .view_mut()
                    .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
            );
        let best_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
            .sub
            .begin(
                chosen_packed
                    .view()
                    .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
            )
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let diff: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(packed.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_vrf)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        drop(best_vrf);
        device
            .main
            .begin(diff.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<f32>()
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &scores_vrf))
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                chosen_scores
                    .view_mut()
                    .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
            );
        if at + 1 < TopK::SIZE {
            let prev_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Experts]> = device
                .sub
                .begin(packed.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            packed = device
                .main
                .begin(diff.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(NOT_MATCHED, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            drop(prev_vrf);
        }
        drop(diff);
    }
    drop(packed);
    drop(scores_vrf);

    let out_ids: DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
        .main
        .begin(chosen_packed.view())
        .fetch::<m![TopK], m![1 # 2]>()
        .collect::<m![TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0xFF_i32)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            (Experts::SIZE - 1) as i32,
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(chosen_packed);

    let total: DmTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
        .main
        .begin(chosen_scores.view())
        .fetch::<m![TopK], m![1 # 2]>()
        .collect::<m![TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<TopK, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let total_vrf: VrfTensor<f32, Chips, DCl, DSl, m![1 # 8]> = device
        .sub
        .begin(total.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(total);
    let out_w: DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]> = device
        .main
        .begin(chosen_scores.view())
        .fetch::<m![TopK], m![1 # 2]>()
        .collect::<m![TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), f32::from_bits(SCALE))
        .vector_fp_div(&total_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(total_vrf);
    drop(chosen_scores);
    (out_ids, out_w)
}
