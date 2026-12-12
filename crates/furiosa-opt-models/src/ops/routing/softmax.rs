//! Softmax top-K mixture-of-experts router (`logits = x @ router_w` -> `softmax` -> top-K).

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::Routes;
use super::group_score::{
    NORM_FLOOR, OpExpert, OpRow, PerExpert, PerRow, UNIT_SCALE, ordered_keys, select_topk,
};
use crate::load::Load;
use crate::ops::linear::Linear;
use crate::ops::pointwise::Float;
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

axes![PackRows = 4];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NEGATIVE: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const ZERO: TagGuard = TagGuard::matches([Ignore, One, Ignore, Ignore]);

type PackedExpert<D, R, E, C> = DmTensor<D, C, Cluster, m![R / PackRows # 256], m![PackRows, E]>;
type PackedExpertOp<D, R, E, C> = VrfTensor<D, C, Cluster, m![R / PackRows # 256], m![PackRows, E]>;
type PackedRow<D, R, C> = DmTensor<D, C, Cluster, m![R / PackRows # 256], m![PackRows, 1 # 8]>;
type PackedRowOp<D, R, C> = VrfTensor<D, C, Cluster, m![R / PackRows # 256], m![PackRows, 1 # 8]>;
type PackedSel<D, R, K, C> =
    DmTensor<D, C, Cluster, m![R / PackRows # 256], m![PackRows, K, 1 # 2]>;
type PackedRanksOp<R, E, C> = VrfTensor<i32, C, Cluster, m![R / PackRows # 256], m![E]>;

type RouterShape<E, K, H, C> = PhantomData<fn() -> (E, K, H, C)>;

#[derive(DeviceSend, Load, Residency)]
#[residency(children(Gate, Ranks))]
pub struct SoftmaxTopKRouter<
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    Chips: M = Chip,
    const RENORMALIZE: bool = true,
    const SCALE: u32 = UNIT_SCALE,
    Gate = Linear<Hidden, Experts, Chips>,
    Ranks = HbmTensor<i32, Chips, m![Experts]>,
> {
    pub gate: Gate,
    pub ranks: Ranks,
    shape: RouterShape<Experts, TopK, Hidden, Chips>,
}

impl<
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    Chips: M,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Gate,
    Ranks,
> SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
{
    pub const fn new(gate: Gate, ranks: Ranks) -> Self {
        Self {
            gate,
            ranks,
            shape: PhantomData,
        }
    }

    fn route_logits_chunk<D: Float, Chunk: AxisName>(
        &self,
        device: &mut Device,
        logits: DmTensorView<'_, D, Chips, Cluster, m![Chunk # 256], m![Experts]>,
        ranks_dm: &PerExpert<i32, Chunk, Experts, Chips>,
        ranks_vrf: &OpExpert<i32, Chunk, Experts, Chips>,
    ) -> Routes<Chunk, TopK, Chips> {
        let logits_f32: PerExpert<f32, Chunk, Experts, Chips> = device
            .main
            .begin(logits)
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let row_max: PerRow<f32, Chunk, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let row_max_vrf: OpRow<f32, Chunk, Chips> = device
            .sub
            .begin(row_max.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let exp_shifted: PerExpert<f32, Chunk, Experts, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &row_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let exp_sum: PerRow<f32, Chunk, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let exp_sum_vrf: OpRow<f32, Chunk, Chips> = device
            .sub
            .begin(exp_sum.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let probs: PerExpert<f32, Chunk, Experts, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_div(&exp_sum_vrf)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let eligible = ordered_keys::<Chunk, Experts, Chips>(device, &probs);
        select_topk::<Chunk, Experts, TopK, RENORMALIZE, SCALE, Chips>(
            device, &probs, eligible, ranks_dm, ranks_vrf,
        )
    }

    fn route_logits_packed<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Routes<Rows, TopK, Chips>
    where
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        // SAFETY: `Rows` is a multiple of `PackRows`.
        let logits_grouped = unsafe {
            logits
                .view()
                .reshape::<Chips, m![Rows / PackRows, PackRows, Experts]>()
        };
        let logits_dm: PackedExpert<D, Rows, Experts, Chips> =
            logits_grouped.to_dm(&mut device.tdma);
        let ranks_raw: DmTensor<i32, Chips, Cluster, m![256], m![Experts]> =
            self.ranks.borrow().to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same reversed-rank vector.
        let ranks_dm: DmTensor<i32, Chips, Cluster, m![Rows / PackRows # 256], m![Experts]> =
            unsafe { ranks_raw.reshape() };
        let ranks_vrf: PackedRanksOp<Rows, Experts, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        let logits_f32: PackedExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(logits_dm.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let row_max: PackedRow<f32, Rows, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![PackRows], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let row_max_vrf: PackedRowOp<f32, Rows, Chips> = device
            .sub
            .begin(row_max.view())
            .fetch::<m![PackRows], m![1 # 8]>()
            .collect::<m![PackRows], m![1 # 8]>()
            .to_vrf();

        let exp_shifted: PackedExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(logits_f32.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &row_max_vrf)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let exp_sum: PackedRow<f32, Rows, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
            .vector_intra_slice_reduce::<Experts, m![PackRows], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let exp_inv_vrf: PackedRowOp<f32, Rows, Chips> = device
            .sub
            .begin(exp_sum.view())
            .fetch::<m![PackRows], m![1 # 8]>()
            .collect::<m![PackRows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();

        let probs: PackedExpert<f32, Rows, Experts, Chips> = device
            .main
            .begin(exp_shifted.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &exp_inv_vrf)
            .vector_widen_concat::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let mut eligible: PackedExpert<i32, Rows, Experts, Chips> = device
            .main
            .begin(probs.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0),
                Cmp::Equal(0.0),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
            .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let ranks_packed: PackedExpert<i32, Rows, Experts, Chips> = device
            .main
            .begin(eligible.view())
            .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, &ranks_vrf)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let mut chosen_ids: PackedSel<i32, Rows, TopK, Chips> = DmTensor::new();
        let mut chosen_scores: PackedSel<f32, Rows, TopK, Chips> = DmTensor::new();
        let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);

        #[unroll]
        for at in 0..TopK::SIZE {
            let best_key: PackedRow<i32, Rows, Chips> = device
                .main
                .begin(eligible.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![PackRows], m![1 # 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let best_key: PackedRowOp<i32, Rows, Chips> = device
                .sub
                .begin(best_key.view())
                .fetch::<m![PackRows], m![1 # 8]>()
                .collect::<m![PackRows], m![1 # 8]>()
                .to_vrf();
            let key_diff: PackedExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(eligible.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            let best_rank: PackedRow<i32, Rows, Chips> = device
                .main
                .begin(key_diff.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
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
                    Branched::imm(not_matched, i32::MIN).rf(MATCHED, &ranks_vrf),
                )
                .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![PackRows], m![1 # 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            device
                .main
                .begin(best_rank.view())
                .fetch::<m![PackRows], m![1 # 8]>()
                .collect::<m![PackRows], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    (Experts::SIZE - 1) as i32,
                )
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    chosen_ids
                        .view_mut()
                        .tile::<m![TopK], 1, m![PackRows, TopK = 1 #{!} (TopK), 1 # 2]>(at),
                );
            let best_rank_vrf: PackedRowOp<i32, Rows, Chips> = device
                .sub
                .begin(best_rank.view())
                .fetch::<m![PackRows], m![1 # 8]>()
                .collect::<m![PackRows], m![1 # 8]>()
                .to_vrf();
            let rank_diff: PackedExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(ranks_packed.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            let scores_vrf: PackedExpertOp<f32, Rows, Experts, Chips> = device
                .sub
                .begin(probs.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .to_vrf();
            device
                .main
                .begin(rank_diff.view())
                .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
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
                .vector_narrow_split::<m![PackRows, Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![PackRows], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    chosen_scores
                        .view_mut()
                        .tile::<m![TopK], 1, m![PackRows, TopK = 1 #{!} (TopK), 1 # 2]>(at),
                );
            if at + 1 < TopK::SIZE {
                let prev: PackedExpertOp<i32, Rows, Experts, Chips> = device
                    .sub
                    .begin(eligible.view())
                    .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                    .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
                    .to_vrf();
                eligible = device
                    .main
                    .begin(rank_diff.view())
                    .fetch::<m![PackRows, Experts / 8], m![Experts % 8]>()
                    .collect::<m![PackRows, Experts / 8], m![Experts % 8]>()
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
                        Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev),
                    )
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
            }
        }

        let scale = f32::from_bits(SCALE);
        let weights: PackedSel<f32, Rows, TopK, Chips> = if const { RENORMALIZE } {
            let total: PackedRow<f32, Rows, Chips> = device
                .main
                .begin(chosen_scores.view())
                .fetch::<m![PackRows, TopK], m![1 # 2]>()
                .collect::<m![PackRows, TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<TopK, m![PackRows], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, f32::from_bits(NORM_FLOOR))
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inv_total: PackedRowOp<f32, Rows, Chips> = device
                .sub
                .begin(total.view())
                .fetch::<m![PackRows], m![1 # 8]>()
                .collect::<m![PackRows], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();
            device
                .main
                .begin(chosen_scores.view())
                .fetch::<m![PackRows, TopK], m![1 # 2]>()
                .collect::<m![PackRows, TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_total)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        } else {
            device
                .main
                .begin(chosen_scores.view())
                .fetch::<m![PackRows, TopK], m![1 # 2]>()
                .collect::<m![PackRows, TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        };

        // SAFETY: dense `2` keeps the `1 # 2` padding slot so TDMA emits one 256-B burst per slice.
        let ids_dense: DmTensor<
            i32,
            Chips,
            Cluster,
            m![Rows / PackRows # 256],
            m![PackRows, TopK, 2],
        > = unsafe { chosen_ids.reshape() };
        // SAFETY: dense `2` keeps the `1 # 2` padding slot so TDMA emits one 256-B burst per slice.
        let wts_dense: DmTensor<
            f32,
            Chips,
            Cluster,
            m![Rows / PackRows # 256],
            m![PackRows, TopK, 2],
        > = unsafe { weights.reshape() };
        let indices_grouped: HbmTensor<i32, Chips, m![Rows / PackRows, PackRows, TopK, 2]> =
            ids_dense.to_hbm(&mut device.tdma);
        let weights_grouped: HbmTensor<f32, Chips, m![Rows / PackRows, PackRows, TopK, 2]> =
            wts_dense.to_hbm(&mut device.tdma);
        // SAFETY: `(Rows / PackRows, PackRows) == Rows` and odd lanes of `2` are `1 # 2` padding.
        let indices = unsafe { indices_grouped.reshape() };
        // SAFETY: `(Rows / PackRows, PackRows) == Rows` and odd lanes of `2` are `1 # 2` padding.
        let weights = unsafe { weights_grouped.reshape() };
        Routes::new(indices, weights)
    }

    fn route_logits_dual<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Routes<Rows, TopK, Chips>
    where
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        type DualCl<R> = m![R / (R / 2)];
        type DualSl<R> = m![R % (R / 2) # 256];
        type DualExpert<T, R, E, C> = DmTensor<T, C, DualCl<R>, DualSl<R>, m![E]>;
        type DualExpertOp<T, R, E, C> = VrfTensor<T, C, DualCl<R>, DualSl<R>, m![E]>;
        type DualRow<T, R, C> = DmTensor<T, C, DualCl<R>, DualSl<R>, m![1 # 8]>;
        type DualRowOp<T, R, C> = VrfTensor<T, C, DualCl<R>, DualSl<R>, m![1 # 8]>;
        type DualSel<T, R, K, C> = DmTensor<T, C, DualCl<R>, DualSl<R>, m![K, 1 # 2]>;

        let logits_dm: DualExpert<D, Rows, Experts, Chips> = logits.to_dm(&mut device.tdma);
        let ranks_dm: DualExpert<i32, Rows, Experts, Chips> = if const { Rows::SIZE == 64 } {
            let r: DmTensor<i32, Chips, m![2], m![32 # 256], m![Experts]> =
                self.ranks.borrow().to_dm(&mut device.tdma);
            // SAFETY: Every active slice across both clusters holds the same reversed-rank vector.
            unsafe { r.reshape() }
        } else if const { Rows::SIZE == 256 } {
            let r: DmTensor<i32, Chips, m![2], m![128 # 256], m![Experts]> =
                self.ranks.borrow().to_dm(&mut device.tdma);
            // SAFETY: Every active slice across both clusters holds the same reversed-rank vector.
            unsafe { r.reshape() }
        } else {
            let r: DmTensor<i32, Chips, m![2], m![256], m![Experts]> =
                self.ranks.borrow().to_dm(&mut device.tdma);
            // SAFETY: Every cluster and slice holds the same reversed-rank vector.
            unsafe { r.reshape() }
        };

        let (chosen_ids, weights): (
            DualSel<i32, Rows, TopK, Chips>,
            DualSel<f32, Rows, TopK, Chips>,
        ) = if const { RENORMALIZE && size_of::<D>() == 2 && Experts::SIZE <= 256 } {
            let ranks_vrf: DualExpertOp<i32, Rows, Experts, Chips> = device
                .sub
                .begin(ranks_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            let ordered: DualExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(logits_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0),
                    Cmp::Equal(0.0),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            let mut packed: DualExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(ordered.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, -256_i32)
                .vector_logic(LogicBinaryOpI32::BitOr, &ranks_vrf)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            let mut chosen_packed: DualSel<i32, Rows, TopK, Chips> = DmTensor::new();
            let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);

            for at in 0..TopK::SIZE {
                device
                    .main
                    .begin(packed.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen_packed
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
                let best_vrf: DualRowOp<i32, Rows, Chips> = device
                    .sub
                    .begin(
                        chosen_packed
                            .view()
                            .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(at),
                    )
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let diff: DualExpert<i32, Rows, Experts, Chips> = device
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
                let prev: DualExpertOp<i32, Rows, Experts, Chips> = device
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
                        Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev),
                    )
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
            }

            let chosen_ids: DualSel<i32, Rows, TopK, Chips> = device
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
            let chosen_logits: DualSel<f32, Rows, TopK, Chips> = device
                .main
                .begin(chosen_packed.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0_i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                .vector_logic(LogicBinaryOpI32::BitAnd, -256_i32)
                .vector_reinterpret::<f32>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let top_max_vrf: DualRowOp<f32, Rows, Chips> = device
                .sub
                .begin(
                    chosen_logits
                        .view()
                        .tile::<m![TopK], 1, m![TopK = 1 # (TopK), 1 # 2]>(0),
                )
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let chosen_exps: DualSel<f32, Rows, TopK, Chips> = device
                .main
                .begin(chosen_logits.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &top_max_vrf)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let scale = f32::from_bits(SCALE);
            let total: DualRow<f32, Rows, Chips> = device
                .main
                .begin(chosen_exps.view())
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
            let inv_total: DualRowOp<f32, Rows, Chips> = device
                .sub
                .begin(total.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();
            let weights: DualSel<f32, Rows, TopK, Chips> = device
                .main
                .begin(chosen_exps.view())
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_total)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            (chosen_ids, weights)
        } else {
            let logits_f32: DualExpert<f32, Rows, Experts, Chips> = device
                .main
                .begin(logits_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            let row_max: DualRow<f32, Rows, Chips> = device
                .main
                .begin(logits_f32.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let row_max_vrf: DualRowOp<f32, Rows, Chips> = device
                .sub
                .begin(row_max.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();

            let exp_shifted: DualExpert<f32, Rows, Experts, Chips> = device
                .main
                .begin(logits_f32.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &row_max_vrf)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            let exp_sum: DualRow<f32, Rows, Chips> = device
                .main
                .begin(exp_shifted.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let exp_inv_vrf: DualRowOp<f32, Rows, Chips> = device
                .sub
                .begin(exp_sum.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .to_vrf();

            let probs: DualExpert<f32, Rows, Experts, Chips> = device
                .main
                .begin(exp_shifted.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &exp_inv_vrf)
                .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();

            let mut eligible: DualExpert<i32, Rows, Experts, Chips> = device
                .main
                .begin(probs.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0),
                    Cmp::Equal(0.0),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
                .vector_final()
                .commit_trim::<m![Experts % 8]>()
                .commit();
            let scores_vrf: DualExpertOp<f32, Rows, Experts, Chips> = device
                .sub
                .begin(probs.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            let ranks_vrf: DualExpertOp<i32, Rows, Experts, Chips> = device
                .sub
                .begin(ranks_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();

            let mut chosen_ids: DualSel<i32, Rows, TopK, Chips> = DmTensor::new();
            let mut chosen_scores: DualSel<f32, Rows, TopK, Chips> = DmTensor::new();
            let not_matched = TagGuard::matches([BitReq::Zero, Ignore, Ignore, Ignore]);

            #[unroll]
            for at in 0..TopK::SIZE {
                let best_key: DualRow<i32, Rows, Chips> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let best_key: DualRowOp<i32, Rows, Chips> = device
                    .sub
                    .begin(best_key.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let key_diff: DualExpert<i32, Rows, Experts, Chips> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key)
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                let best_rank: DualRow<i32, Rows, Chips> = device
                    .main
                    .begin(key_diff.view())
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
                        Branched::imm(not_matched, i32::MIN).rf(MATCHED, &ranks_vrf),
                    )
                    .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                device
                    .main
                    .begin(best_rank.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp_with_mode(
                        FxpBinaryOp::SubFxp,
                        BinaryArgMode::Mode10,
                        (Experts::SIZE - 1) as i32,
                    )
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen_ids
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
                let best_rank_vrf: DualRowOp<i32, Rows, Chips> = device
                    .sub
                    .begin(best_rank.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let rank_diff: DualExpert<i32, Rows, Experts, Chips> = device
                    .main
                    .begin(ranks_dm.view())
                    .fetch::<m![Experts / 8], m![Experts % 8]>()
                    .collect::<m![Experts / 8], m![Experts % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                    .vector_final()
                    .commit_trim::<m![Experts % 8]>()
                    .commit();
                device
                    .main
                    .begin(rank_diff.view())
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
                    .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit_view(
                        chosen_scores
                            .view_mut()
                            .tile::<m![TopK], 1, m![TopK = 1 #{!} (TopK), 1 # 2]>(at),
                    );
                if at + 1 < TopK::SIZE {
                    let prev: DualExpertOp<i32, Rows, Experts, Chips> = device
                        .sub
                        .begin(eligible.view())
                        .fetch::<m![Experts / 8], m![Experts % 8]>()
                        .collect::<m![Experts / 8], m![Experts % 8]>()
                        .to_vrf();
                    eligible = device
                        .main
                        .begin(rank_diff.view())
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
                            Branched::imm(MATCHED, i32::MIN).rf(not_matched, &prev),
                        )
                        .vector_final()
                        .commit_trim::<m![Experts % 8]>()
                        .commit();
                }
            }

            let scale = f32::from_bits(SCALE);
            let weights: DualSel<f32, Rows, TopK, Chips> = if const { RENORMALIZE } {
                let total: DualRow<f32, Rows, Chips> = device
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
                let inv_total: DualRowOp<f32, Rows, Chips> = device
                    .sub
                    .begin(total.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .to_vrf();
                device
                    .main
                    .begin(chosen_scores.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_total)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            } else {
                device
                    .main
                    .begin(chosen_scores.view())
                    .fetch::<m![TopK], m![1 # 2]>()
                    .collect::<m![TopK], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            };
            (chosen_ids, weights)
        };

        // SAFETY: dense `2` keeps the `1 # 2` padding slot so repacking emits 256-B HBM bursts.
        let ids_dense: DmTensor<i32, Chips, DualCl<Rows>, DualSl<Rows>, m![TopK, 2]> =
            unsafe { chosen_ids.reshape() };
        // SAFETY: dense `2` keeps the `1 # 2` padding slot so repacking emits 256-B HBM bursts.
        let wts_dense: DmTensor<f32, Chips, DualCl<Rows>, DualSl<Rows>, m![TopK, 2]> =
            unsafe { weights.reshape() };
        let mut ids_packed: DmTensor<
            i32,
            Chips,
            DualCl<Rows>,
            m![Rows % (Rows / 2) / PackRows # 256],
            m![Rows % PackRows, TopK, 2],
        > = DmTensor::new();
        let mut wts_packed: DmTensor<
            f32,
            Chips,
            DualCl<Rows>,
            m![Rows % (Rows / 2) / PackRows # 256],
            m![Rows % PackRows, TopK, 2],
        > = DmTensor::new();
        ids_dense
            .view()
            .to_dm_view(&mut device.tdma, ids_packed.view_mut());
        wts_dense
            .view()
            .to_dm_view(&mut device.tdma, wts_packed.view_mut());
        let indices_dense: HbmTensor<i32, Chips, m![Rows, TopK, 2]> =
            ids_packed.to_hbm(&mut device.tdma);
        let weights_dense: HbmTensor<f32, Chips, m![Rows, TopK, 2]> =
            wts_packed.to_hbm(&mut device.tdma);
        // SAFETY: odd lanes of `2` are `1 # 2` padding.
        let indices = unsafe { indices_dense.reshape() };
        // SAFETY: odd lanes of `2` are `1 # 2` padding.
        let weights = unsafe { weights_dense.reshape() };
        Routes::new(indices, weights)
    }

    pub(super) fn route_logits<D: Float, Rows: AxisName>(
        &self,
        device: &mut Device,
        logits: &HbmTensor<D, Chips, m![Rows, Experts]>,
    ) -> Routes<Rows, TopK, Chips>
    where
        Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
    {
        const {
            assert!(
                Rows::SIZE > 0 && (Rows::SIZE <= 256 || Rows::SIZE.is_multiple_of(256)),
                "rows must be <= 256 or a multiple of 256"
            );
            assert!(Experts::SIZE > 0 && Experts::SIZE <= 512 && Experts::SIZE.is_multiple_of(8));
            assert!(TopK::SIZE > 0 && TopK::SIZE <= Experts::SIZE);
        }

        if const {
            Rows::SIZE >= 2 * PackRows::SIZE
                && Rows::SIZE <= 512
                && Rows::SIZE.is_multiple_of(2 * PackRows::SIZE)
                && Experts::SIZE <= 256
        } {
            return self.route_logits_dual(device, logits);
        }

        if const {
            Rows::SIZE >= PackRows::SIZE
                && Rows::SIZE.is_multiple_of(PackRows::SIZE)
                && Rows::SIZE / PackRows::SIZE <= 256
                && Experts::SIZE <= 256
        } {
            return self.route_logits_packed(device, logits);
        }

        if const { Rows::SIZE <= 256 } {
            let logits_dm: PerExpert<D, Rows, Experts, Chips> = logits.to_dm(&mut device.tdma);
            let ranks_raw: DmTensor<i32, Chips, Cluster, m![256], m![Experts]> =
                self.ranks.borrow().to_dm(&mut device.tdma);
            // SAFETY: Every slice holds the same reversed-rank vector.
            let ranks_dm: PerExpert<i32, Rows, Experts, Chips> = unsafe { ranks_raw.reshape() };
            let ranks_vrf: OpExpert<i32, Rows, Experts, Chips> = device
                .sub
                .begin(ranks_dm.view())
                .fetch::<m![Experts / 8], m![Experts % 8]>()
                .collect::<m![Experts / 8], m![Experts % 8]>()
                .to_vrf();
            return self.route_logits_chunk(device, logits_dm.view(), &ranks_dm, &ranks_vrf);
        }

        #[derive(Clone, Debug)]
        struct ChunkRows<R>(PhantomData<R>);
        impl<R: AxisName> AxisName for ChunkRows<R> {
            const NAME: Ident = Ident::new("ChunkRows");
            const SIZE: usize = if R::SIZE > 256 && R::SIZE.is_multiple_of(256) {
                256
            } else {
                R::SIZE
            };
        }
        type Cr<R> = Symbol<ChunkRows<R>>;
        let ranks_raw: DmTensor<i32, Chips, Cluster, m![256], m![Experts]> =
            self.ranks.borrow().to_dm(&mut device.tdma);
        // SAFETY: Every slice holds the same reversed-rank vector.
        let ranks_dm: PerExpert<i32, ChunkRows<Rows>, Experts, Chips> =
            unsafe { ranks_raw.reshape() };
        let ranks_vrf: OpExpert<i32, ChunkRows<Rows>, Experts, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();

        // SAFETY: `Rows` is a multiple of `ChunkRows<Rows>`.
        let logits_chunks = unsafe {
            logits
                .view()
                .reshape::<Chips, m![Rows / ({ Cr<Rows> }), { Cr<Rows> }, Experts]>()
        };
        let mut indices =
            HbmTensor::<i32, Chips, m![Rows / ({ Cr<Rows> }), { Cr<Rows> }, TopK, 1 # 2]>::new();
        let mut weights =
            HbmTensor::<f32, Chips, m![Rows / ({ Cr<Rows> }), { Cr<Rows> }, TopK, 1 # 2]>::new();
        for c in 0..(Rows::SIZE / ChunkRows::<Rows>::SIZE) {
            let chunk_dm: PerExpert<D, ChunkRows<Rows>, Experts, Chips> = logits_chunks
                .tile::<m![Rows / ({ Cr<Rows> })], 1, m![
                    Rows / ({ Cr<Rows> }) = 1 # (Rows / ({ Cr<Rows> })),
                    { Cr<Rows> },
                    Experts
                ]>(c)
                .to_dm(&mut device.tdma);
            let sub = self.route_logits_chunk(device, chunk_dm.view(), &ranks_dm, &ranks_vrf);
            sub.indices.view().to_hbm_view(
                &mut device.tdma,
                indices.view_mut().tile::<m![Rows / ({ Cr<Rows> })], 1, m![
                    Rows / ({ Cr<Rows> }) = 1 #{!} (Rows / ({ Cr<Rows> })),
                    { Cr<Rows> },
                    TopK,
                    1 # 2
                ]>(c),
            );
            sub.weights.view().to_hbm_view(
                &mut device.tdma,
                weights.view_mut().tile::<m![Rows / ({ Cr<Rows> })], 1, m![
                    Rows / ({ Cr<Rows> }) = 1 #{!} (Rows / ({ Cr<Rows> })),
                    { Cr<Rows> },
                    TopK,
                    1 # 2
                ]>(c),
            );
        }
        // SAFETY: `(Rows / ChunkRows, ChunkRows) == Rows`.
        let indices = unsafe { indices.reshape() };
        // SAFETY: `(Rows / ChunkRows, ChunkRows) == Rows`.
        let weights = unsafe { weights.reshape() };
        Routes { indices, weights }
    }
}

impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Gate,
    Ranks,
> Op<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>
    for SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
where
    Gate: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Rows, Experts]>,
        >,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    ) -> Self::Output {
        let logits = self.gate.forward(&mut *device, input);
        self.route_logits(device, &logits)
    }
}

impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Ranks,
> Op<&HbmTensor<bf16, Chips, m![Rows, Experts]>>
    for SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, (), Ranks>
where
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        logits: &HbmTensor<bf16, Chips, m![Rows, Experts]>,
    ) -> Self::Output {
        self.route_logits(device, logits)
    }
}

impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Gate,
    Ranks,
> Op<&(HbmTensor<bf16, Chips, m![Rows, Hidden]>, &Value<Chips>)>
    for SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
where
    Gate: for<'a> Op<
            &'a HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            Output = HbmTensor<bf16, Chips, m![Rows, Experts]>,
        >,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _live): &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, &Value<Chips>),
    ) -> Self::Output {
        let logits = self.gate.forward(&mut *device, input);
        self.route_logits(device, &logits)
    }
}

impl<
    Rows: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    const RENORMALIZE: bool,
    const SCALE: u32,
    Chips: M,
    Gate,
    Ranks,
>
    Op<&(
        crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
        &Value<Chips>,
    )> for SoftmaxTopKRouter<Experts, TopK, Hidden, Chips, RENORMALIZE, SCALE, Gate, Ranks>
where
    Gate: for<'a> Op<
            &'a crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
            Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Experts]>>,
        >,
    Ranks: Borrow<HbmTensor<i32, Chips, m![Experts]>>,
{
    type Output = Routes<Rows, TopK, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _live): &(
            crate::tensor::live::Small<HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let logits_small = self.gate.forward(&mut *device, input);
        self.route_logits_dual(device, &logits_small.0)
    }
}

const fn check_method(context: Context, transfer: Transfer, quant: Quant) {
    assert!(matches!(context, Context::Main | Context::Sub));
    assert!(matches!(
        transfer,
        Transfer::Noop | Transfer::Tdma | Transfer::Switch
    ));
    assert!(matches!(quant, Quant::Bf16 | Quant::Inherit));
}

impl<R: AxisName, E: AxisName, K: AxisName, H: AxisName, const RN: bool, const S: u32, C: M, G, Rk>
    !Op<(&HbmTensor<bf16, C, m![R, H]>, &Value<C>)>
    for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
{
}

impl<
    R: AxisName,
    E: AxisName,
    K: AxisName,
    H: AxisName,
    const RN: bool,
    const S: u32,
    C: M,
    Cl: M,
    Sl: M,
    InSl: M,
    G,
    Rk,
> !Op<&DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>> for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
{
}

impl<
    R: AxisName,
    E: AxisName,
    K: AxisName,
    H: AxisName,
    const RN: bool,
    const S: u32,
    C: M,
    Cl: M,
    Sl: M,
    InSl: M,
    G,
    Rk,
> !Op<(&DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>, &Value<C>)>
    for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
{
}

impl<
    R: AxisName,
    E: AxisName,
    K: AxisName,
    H: AxisName,
    const RN: bool,
    const S: u32,
    C: M,
    G,
    Rk,
    const CTX: Context,
    const TR: Transfer,
    const Q: Quant,
> Module<(&HbmTensor<bf16, C, m![R, H]>, &Value<C>), Method<CTX, TR, Q>, &mut ()>
    for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
where
    G: for<'a> Op<&'a HbmTensor<bf16, C, m![R, H]>, Output = HbmTensor<bf16, C, m![R, E]>>,
    Rk: Borrow<HbmTensor<i32, C, m![E]>>,
{
    type Output = Routes<R, K, C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CTX, TR, Q>,
        _: &mut (),
        (input, _live): (&HbmTensor<bf16, C, m![R, H]>, &Value<C>),
    ) -> Self::Output {
        const { check_method(CTX, TR, Q) }
        let logits = self.gate.forward(&mut *device, input);
        self.route_logits(device, &logits)
    }
}

impl<
    R: AxisName,
    E: AxisName,
    K: AxisName,
    H: AxisName,
    const RN: bool,
    const S: u32,
    C: M,
    Cl: M,
    Sl: M,
    InSl: M,
    G,
    Rk,
    const CTX: Context,
    const TR: Transfer,
    const Q: Quant,
> Module<&DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>, Method<CTX, TR, Q>, &mut ()>
    for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
where
    G: for<'a> Op<&'a HbmTensor<bf16, C, m![R, H]>, Output = HbmTensor<bf16, C, m![R, E]>>,
    Rk: Borrow<HbmTensor<i32, C, m![E]>>,
{
    type Output = Routes<R, K, C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CTX, TR, Q>,
        _: &mut (),
        input: &DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>,
    ) -> Self::Output {
        const { check_method(CTX, TR, Q) }
        let hbm: HbmTensor<bf16, C, m![R, H]> = input.to_hbm(&mut device.tdma);
        let logits = self.gate.forward(&mut *device, &hbm);
        self.route_logits(device, &logits)
    }
}

impl<
    R: AxisName,
    E: AxisName,
    K: AxisName,
    H: AxisName,
    const RN: bool,
    const S: u32,
    C: M,
    Cl: M,
    Sl: M,
    InSl: M,
    G,
    Rk,
    const CTX: Context,
    const TR: Transfer,
    const Q: Quant,
> Module<(&DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>, &Value<C>), Method<CTX, TR, Q>, &mut ()>
    for SoftmaxTopKRouter<E, K, H, C, RN, S, G, Rk>
where
    G: for<'a> Op<&'a HbmTensor<bf16, C, m![R, H]>, Output = HbmTensor<bf16, C, m![R, E]>>,
    Rk: Borrow<HbmTensor<i32, C, m![E]>>,
{
    type Output = Routes<R, K, C>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CTX, TR, Q>,
        state: &mut (),
        (input, _live): (&DmTensor<bf16, C, Cl, Sl, m![R, { InSl }]>, &Value<C>),
    ) -> Self::Output {
        Module::forward(self, device, method, state, input)
    }
}

pub fn route_softmax_topk(
    logits: &[f32],
    top_k: usize,
    renormalize: bool,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    assert!(!logits.is_empty() && top_k > 0 && top_k <= logits.len());
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    order.truncate(top_k);

    let mut weights: Vec<f32> = order.iter().map(|&idx| probs[idx]).collect();
    if renormalize {
        let denom: f32 = weights.iter().sum::<f32>() + f32::from_bits(super::NORM_FLOOR);
        for w in &mut weights {
            *w /= denom;
        }
    }
    for w in &mut weights {
        *w *= scale;
    }
    (order.into_iter().map(|idx| idx as i32).collect(), weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Softmax top-K breaks exact ties toward the lower expert index and normalizes probabilities.
    #[test]
    fn softmax_topk_selects_lowest_index_on_tie_and_normalizes() {
        let logits = [0.0, 2.0, 2.0, -1.0, 2.0, 0.5, -2.0, 1.0];
        let (ids, weights) = route_softmax_topk(&logits, 3, true, 1.0);
        assert_eq!(ids, vec![1, 2, 4]);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((weights[0] - weights[1]).abs() < 1e-6);
    }
}
