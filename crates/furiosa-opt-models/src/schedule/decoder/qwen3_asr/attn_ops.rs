//! Core causal FlashAttention kernels shared by decode, prefill, and mixed launches.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::{
    ATTN_SCALE, AccDm, AttnCluster, AttnSlicesW, DecodeMask1024Dm, KvChunk, KvChunk256,
    MaxAsrKvChunks256, QTrf, ScalarDm, ScalarVrf, TalkGroups,
};

/// Convert an `i32` relative-position difference tensor (`k - pos`) into a float causal mask
/// (`0.0` where `diff <= 0`, `MASKED_ATTN` where `diff > 0`).
macro_rules! diff_to_causal_mask {
    ($device:expr, $diff_view:expr, $klen:ty $(, $outer:ty)?) => {{
        use BitReq::{Ignore, One};
        let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        $device
            .main
            .begin($diff_view)
            .fetch::<m![$($outer,)? $klen / 8], m![$klen % 8]>()
            .collect::<m![$($outer,)? $klen / 8], m![$klen % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![$($outer,)? $klen / 4], m![$klen % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, super::MASKED_ATTN))
            .vector_widen_concat::<m![$($outer,)? $klen / 8], m![$klen % 8]>()
            .vector_final()
            .commit_trim::<m![$klen % 8]>()
    }};
}
pub(crate) use diff_to_causal_mask;

/// Precompute `[MaxAsrKvChunks256=4, KvChunk256=256]` causal attention mask once per decode launch.
pub(crate) fn build_decode_mask_1024(
    device: &mut Device,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]>,
    offsets_256: &DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]>,
    max_chunks: usize,
) -> DecodeMask1024Dm {
    let n256 = max_chunks.div_ceil(4);
    let pos_vrf: VrfTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> = device
        .sub
        .begin(pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let mut diff_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> = device
        .main
        .begin(offsets_256.view())
        .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
        .vector_final()
        .commit_trim::<m![KvChunk256 % 8]>()
        .commit();

    let mut mask_all: DecodeMask1024Dm = DmTensor::new();
    diff_to_causal_mask!(device, diff_dm.view(), KvChunk256).commit_view(
        mask_all
            .view_mut()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 #{!} 4, KvChunk256]>(0),
    );

    #[unroll]
    for c256 in 1..MaxAsrKvChunks256::SIZE {
        if c256 < n256 {
            diff_dm = device
                .main
                .begin(diff_dm.view())
                .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, KvChunk256::SIZE as i32)
                .vector_final()
                .commit_trim::<m![KvChunk256 % 8]>()
                .commit();
            diff_to_causal_mask!(device, diff_dm.view(), KvChunk256).commit_view(
                mask_all
                    .view_mut()
                    .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 #{!} 4, KvChunk256]>(
                        c256,
                    ),
            );
        }
    }
    mask_all
}

#[inline(always)]
fn load_scalar_vrf<GHeads: AxisName, S: M>(
    device: &mut Device,
    dm: &ScalarDm<S, GHeads>,
) -> ScalarVrf<S, GHeads> {
    device
        .sub
        .begin(dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf()
}

/// Shared `exp(scores - max_vrf) -> bf16 probs` and `row_sum(probs)` used by both first & next steps.
#[inline(always)]
fn exp_probs_and_sum<GHeads: AxisName, KLen: AxisName, S: M, ScoresE: M>(
    device: &mut Device,
    scores: DmTensor<f32, Chip, AttnCluster, S, ScoresE>,
    max_vrf: &ScalarVrf<S, GHeads>,
) -> (
    DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, KLen]>,
    ScalarDm<S, GHeads>,
) {
    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, KLen]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .cast::<bf16, m![KLen % 8 # 16]>()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    drop(scores);
    let c_sum_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(probs.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    (probs, c_sum_dm)
}

#[inline(always)]
pub(crate) fn softmax_first_chunk<GHeads: AxisName, KLen: AxisName, S: M, ScoresE: M>(
    device: &mut Device,
    scores: DmTensor<f32, Chip, AttnCluster, S, ScoresE>,
) -> (
    ScalarDm<S, GHeads>,
    ScalarDm<S, GHeads>,
    DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, KLen]>,
) {
    let c_max_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_max_vrf = load_scalar_vrf(device, &c_max_dm);
    let (probs, c_sum_dm) = exp_probs_and_sum::<GHeads, KLen, S, _>(device, scores, &c_max_vrf);
    (c_max_dm, c_sum_dm, probs)
}

#[inline(always)]
pub(crate) fn softmax_next_chunk<GHeads: AxisName, KLen: AxisName, S: M, ScoresE: M>(
    device: &mut Device,
    scores: DmTensor<f32, Chip, AttnCluster, S, ScoresE>,
    running_max: ScalarDm<S, GHeads>,
    running_sum: ScalarDm<S, GHeads>,
    acc: AccDm<S, GHeads>,
) -> (
    ScalarDm<S, GHeads>,
    ScalarDm<S, GHeads>,
    DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, KLen]>,
    VrfTensor<f32, Chip, AttnCluster, S, m![Head / 32, GHeads # 8, Head % 32]>,
) {
    let prev_max_vrf = load_scalar_vrf(device, &running_max);
    let new_max_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf = load_scalar_vrf(device, &new_max_dm);

    let alpha_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(running_max.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let alpha_vrf = load_scalar_vrf(device, &alpha_dm);
    let (probs, c_sum_dm) = exp_probs_and_sum::<GHeads, KLen, S, _>(device, scores, &new_max_vrf);
    let c_sum_vrf = load_scalar_vrf(device, &c_sum_dm);

    let new_sum_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &c_sum_vrf)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(running_sum);
    drop(running_max);
    drop(c_sum_vrf);

    let alpha_pad_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![GHeads # 8, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![GHeads # 8], m![1 # 8]>()
        .collect::<m![GHeads # 8], m![1 # 8]>()
        .to_vrf();
    let scaled_acc: AccDm<S, GHeads> = device
        .main
        .begin(acc.view())
        .fetch::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, GHeads # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_pad_vrf)
        .vector_widen_concat::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    drop(acc);
    let scaled_acc_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![Head / 32, GHeads # 8, Head % 32]> =
        device
            .sub
            .begin(scaled_acc.view())
            .fetch::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
            .to_vrf();
    (new_max_dm, new_sum_dm, probs, scaled_acc_vrf)
}

#[inline(always)]
fn contract_pv_local<KLen: AxisName, S: M>(
    device: &mut Device,
    probs: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KLen]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
    scaled_acc_vrf: Option<
        &VrfTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
    >,
) -> AccDm<S, TalkGroups> {
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KLen / 16, KLen % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .collect::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .to_trf();
    let chain = device
        .main
        .begin(v_dm)
        .fetch::<m![Head / 32, KLen], m![Head % 32]>()
        .collect::<m![Head / 32, KLen, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, KLen], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero);
    if let Some(acc_vrf) = scaled_acc_vrf {
        chain
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, acc_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit()
    } else {
        chain.vector_final().commit_trim::<m![Head % 8]>().commit()
    }
}

/// Phase 1 of decode FlashAttention over `KLen in {64, 128, 256}` keys: scaled, masked `Q @ K^T`.
pub(crate) fn attend_decode_qk<KLen: AxisName, S: M, MaskE: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
    mask_view: DmTensorView<'_, f32, Chip, AttnCluster, S, MaskE>,
) -> DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]> {
    let q_trf: QTrf<S, TalkGroups> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![TalkGroups # 8, Head / 16], m![Head % 16]>()
        .collect::<m![TalkGroups # 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KLen]> = device
        .sub
        .begin(mask_view)
        .fetch::<m![KLen / 8], m![KLen % 8]>()
        .collect::<m![KLen / 8], m![KLen % 8]>()
        .to_vrf();
    let scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]> = device
        .main
        .begin(k_dm)
        .fetch::<m![KLen, Head / 16], m![Head % 16]>()
        .collect::<m![KLen, Head / 16], m![Head % 16 # 16]>()
        .contract_outer::<m![KLen, Head / 16], m![Head % 16 # 16], _, _, _>(&q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![KLen]>()
        .contract_lane::<m![KLen], m![TalkGroups # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![KLen, TalkGroups # 8 / 4], m![TalkGroups # 8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![KLen], m![TalkGroups # 8]>()
        .vector_final()
        .transpose::<m![KLen / 2, TalkGroups # 8], m![KLen % 2 # 8]>()
        .commit_trim::<m![KLen % 2]>()
        .commit();
    drop(q_trf);
    drop(mask_vrf);
    scores_pad
}

/// Phase 2 (first chunk) of decode FlashAttention: softmax + `probs @ V`.
pub(crate) fn attend_decode_pv_first<KLen: AxisName, S: M>(
    device: &mut Device,
    scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
) -> (
    ScalarDm<S, TalkGroups>,
    ScalarDm<S, TalkGroups>,
    AccDm<S, TalkGroups>,
) {
    let (c_max_dm, c_sum_dm, probs) =
        softmax_first_chunk::<TalkGroups, KLen, S, _>(device, scores_pad);
    let acc = contract_pv_local::<KLen, S>(device, &probs, v_dm, None);
    (c_max_dm, c_sum_dm, acc)
}

/// Phase 2 (subsequent chunk) of decode FlashAttention: online softmax rescale + `probs @ V`.
pub(crate) fn attend_decode_pv_next<KLen: AxisName, S: M>(
    device: &mut Device,
    scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
    running_max: ScalarDm<S, TalkGroups>,
    running_sum: ScalarDm<S, TalkGroups>,
    acc: AccDm<S, TalkGroups>,
) -> (
    ScalarDm<S, TalkGroups>,
    ScalarDm<S, TalkGroups>,
    AccDm<S, TalkGroups>,
) {
    let (new_max_dm, new_sum_dm, probs, scaled_acc_vrf) =
        softmax_next_chunk::<TalkGroups, KLen, S, _>(
            device,
            scores_pad,
            running_max,
            running_sum,
            acc,
        );
    let new_acc = contract_pv_local::<KLen, S>(device, &probs, v_dm, Some(&scaled_acc_vrf));
    (new_max_dm, new_sum_dm, new_acc)
}

#[inline(always)]
fn chunk_qk_local<S: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    diff_dm: &DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
) -> DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> {
    let mask_dm: DmTensor<f32, Chip, AttnCluster, S, m![KvChunk]> =
        diff_to_causal_mask!(device, diff_dm.view(), KvChunk).commit();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();
    let k_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![KvChunk % 8],
        m![KvChunk / 8, Head / 16, Head % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
        .collect::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();
    drop(k_dm);
    device
        .main
        .begin(q_dm.view())
        .fetch::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16]>()
        .collect::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
        .contract_outer::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16], _, _, _>(
            &k_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![TalkGroups, KvChunk / 8]>()
        .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 8, KvChunk % 8 / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit()
}

/// Fast first-chunk (`c == 0`) causal FlashAttention step for gathered prefill fallback.
pub(crate) fn attend_chunk_first<S: M, PosE: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    pos_dm: DmTensorView<'_, i32, Chip, AttnCluster, S, PosE>,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
) -> (
    ScalarDm<S, TalkGroups>,
    ScalarDm<S, TalkGroups>,
    AccDm<S, TalkGroups>,
    DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
) {
    let pos_vrf: VrfTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .sub
        .begin(pos_dm)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(offsets_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let scores = chunk_qk_local(device, q_dm, k_dm, &diff_dm);
    let (c_max_dm, c_sum_dm, probs) =
        softmax_first_chunk::<TalkGroups, KvChunk, S, _>(device, scores);
    let acc = contract_pv_local::<KvChunk, S>(device, &probs, v_dm.view(), None);
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

/// Fused subsequent-chunk (`c >= 1`) causal FlashAttention step for gathered prefill fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_chunk_next<S: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    diff_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    running_max: ScalarDm<S, TalkGroups>,
    running_sum: ScalarDm<S, TalkGroups>,
    acc: AccDm<S, TalkGroups>,
) -> (
    DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    ScalarDm<S, TalkGroups>,
    ScalarDm<S, TalkGroups>,
    AccDm<S, TalkGroups>,
) {
    let diff_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KvChunk::SIZE as i32)
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let scores = chunk_qk_local(device, q_dm, k_dm, &diff_dm);
    let (new_max_dm, new_sum_dm, probs, scaled_acc_vrf) =
        softmax_next_chunk::<TalkGroups, KvChunk, S, _>(
            device,
            scores,
            running_max,
            running_sum,
            acc,
        );
    let new_acc =
        contract_pv_local::<KvChunk, S>(device, &probs, v_dm.view(), Some(&scaled_acc_vrf));
    (diff_dm, new_max_dm, new_sum_dm, new_acc)
}

/// Fused single-pass attention finalization (`acc / (running_sum + 1e-6) -> bf16`).
pub(crate) fn finalize_attend_dm_g<GHeads: AxisName, S: M>(
    device: &mut Device,
    running_sum: &ScalarDm<S, GHeads>,
    acc: &AccDm<S, GHeads>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, Head]> {
    let mass_dm: ScalarDm<S, GHeads> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass_vrf = load_scalar_vrf(device, &mass_dm);
    device
        .main
        .begin(acc.view())
        .fetch::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, Head / 32, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_div(&mass_vrf)
        .vector_widen_concat::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit()
}
