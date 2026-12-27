//! Grouped (`G in {1, 2, 4}`) switch-broadcast (`ring_size = 64`) prefill FlashAttention steps.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::attn_ops::{diff_to_causal_mask, softmax_first_chunk, softmax_next_chunk};
use super::prefill_attn::AttnGroup;
use super::{
    ATTN_SCALE, AccDm, AttnCluster, KvChunk, KvSplitSlices, PrefillAttnSlices, PrefillPosDm,
    PrefillShape, QTrf, ScalarDm, TalkGroups, Tiles64,
};

macro_rules! split_g_qk_and_mask {
    ($device:expr, $q_trf:expr, $k_split:expr, $mask_dm:expr, $g:ty, $gheads:ty, $klen:ty, [$($ch:tt)*]) => {{
        let mask_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![$g, $($ch)* KvChunk]> = {
            // SAFETY: `KLen == Chunks * KvChunk` (or `KvChunk` when `Chunks` is omitted).
            let mask_view: DmTensorView<'_, f32, Chip, AttnCluster, PrefillAttnSlices, m![$g, $($ch)* KvChunk]> =
                unsafe { $mask_dm.view().reshape() };
            $device
                .sub
                .begin(mask_view)
                .fetch::<m![$g, $($ch)* KvChunk / 8], m![KvChunk % 8]>()
                .collect::<m![$g, $($ch)* KvChunk / 8], m![KvChunk % 8]>()
                .to_vrf()
        };

        let scores_raw: DmTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![$($ch)* $gheads # 8, KvChunk],
        > = $device
            .main
            .begin($k_split.view())
            .fetch::<m![$($ch)* Head / 16], m![Head % 16]>()
            .switch::<PrefillAttnSlices, m![$($ch)* Head / 16, KvChunk]>(
                SwitchConfig::CustomBroadcast { ring_size: 64 },
            )
            .collect::<m![$($ch)* Head / 16, KvChunk], m![Head % 16 # 16]>()
            .contract_outer::<m![$($ch)* Head / 16, KvChunk], m![Head % 16 # 16], _, _, _>($q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![$($ch)* KvChunk]>()
            .contract_lane::<m![$($ch)* KvChunk], m![$gheads # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$($ch)* KvChunk, $gheads # 8 / 4], m![$gheads # 8 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
            .vector_widen_concat::<m![$($ch)* KvChunk], m![$gheads # 8]>()
            .vector_final()
            .transpose::<m![$($ch)* KvChunk / 2, $gheads # 8], m![KvChunk % 2 # 8]>()
            .commit_trim::<m![KvChunk % 2]>()
            .commit();
        drop($k_split);

        // SAFETY: `GHeads == G * TalkGroups` (`(G # 4) * TalkGroups == GHeads # 8`).
        let scores_raw_g: DmTensorView<
            '_,
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![$($ch)* $g # 4, TalkGroups, KvChunk],
        > = unsafe { scores_raw.view().reshape() };
        let scores_g: DmTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![$g, TalkGroups, $($ch)* KvChunk],
        > = $device
            .main
            .begin(scores_raw_g)
            .fetch::<m![$g, TalkGroups, $($ch)* KvChunk / 8], m![KvChunk % 8]>()
            .collect::<m![$g, TalkGroups, $($ch)* KvChunk / 8], m![KvChunk % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![$g, TalkGroups, $($ch)* KvChunk / 4], m![KvChunk % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![$g, TalkGroups, $($ch)* KvChunk / 8], m![KvChunk % 8]>()
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit();
        drop(mask_vrf);
        // SAFETY: `G * TalkGroups == GHeads` and `Chunks * KvChunk == KLen`.
        let scores: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![$gheads, $klen]> =
            unsafe { scores_g.reshape() };
        scores
    }};
}

macro_rules! split_g_pv_contract {
    ($device:expr, $v_split:expr, $probs:expr, $gheads:ty, [$($ch:tt)*] $(, $scaled_acc_vrf:expr)?) => {{
        // SAFETY: `KLen == Chunks * KvChunk` (or `KvChunk` when `Chunks` is omitted).
        let probs_v: DmTensorView<'_, bf16, Chip, AttnCluster, PrefillAttnSlices, m![$gheads, $($ch)* KvChunk]> =
            unsafe { $probs.view().reshape() };
        let probs_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![$gheads # 8],
            m![$($ch)* KvChunk / 16, KvChunk % 16],
        > = $device
            .sub
            .begin(probs_v)
            .fetch::<m![$gheads # 8, $($ch)* KvChunk / 16], m![KvChunk % 16]>()
            .collect::<m![$gheads # 8, $($ch)* KvChunk / 16], m![KvChunk % 16]>()
            .to_trf();
        $device
            .main
            .begin($v_split.view())
            .fetch::<m![Head / 32, $($ch)*], m![Head % 32]>()
            .switch::<PrefillAttnSlices, m![Head / 32, $($ch)* KvChunk]>(
                SwitchConfig::CustomBroadcast { ring_size: 64 },
            )
            .collect::<m![Head / 32, $($ch)* KvChunk, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, $($ch)* KvChunk], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32]>()
            .contract_lane::<m![Head / 32, $gheads # 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            $(
                .vector_narrow_split::<m![Head / 32, $gheads # 8, Head % 32 / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, $scaled_acc_vrf)
                .vector_widen_concat::<m![Head / 32, $gheads # 8, Head % 32 / 8], m![Head % 8]>()
            )?
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit()
    }};
}

#[inline(always)]
fn init_split_g_diff<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    KLen: AxisName,
>(
    device: &mut Device,
    pos_all_dm: &PrefillPosDm<R>,
    b0: usize,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KLen]>,
) -> DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> {
    let mut diff_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> =
        DmTensor::new();
    #[unroll]
    for g in 0..Gr::COUNT {
        let pos_vrf: VrfTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
            .sub
            .begin(pos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                1 # 8
            ]>(b0 + g))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(offsets_dm.view())
            .fetch::<m![KLen / 8], m![KLen % 8]>()
            .collect::<m![KLen / 8], m![KLen % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
            .vector_final()
            .commit_trim::<m![KLen % 8]>()
            .commit_view(
                diff_dm
                    .view_mut()
                    .tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), KLen]>(g),
            );
    }
    diff_dm
}

pub(crate) fn attend_chunk_first_split_g<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
>(
    device: &mut Device,
    q_trf: &QTrf<PrefillAttnSlices, GHeads>,
    k_split: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]>,
    v_split: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]>,
    pos_all_dm: &PrefillPosDm<R>,
    b0: usize,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
) -> (
    ScalarDm<PrefillAttnSlices, GHeads>,
    ScalarDm<PrefillAttnSlices, GHeads>,
    AccDm<PrefillAttnSlices, GHeads>,
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]>,
) {
    let diff_dm =
        init_split_g_diff::<R, G, GHeads, Gr, KvChunk>(device, pos_all_dm, b0, offsets_dm);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]> =
        diff_to_causal_mask!(device, diff_dm.view(), KvChunk, G).commit();
    let scores = split_g_qk_and_mask!(device, q_trf, k_split, mask_dm, G, GHeads, KvChunk, []);
    let (c_max_dm, c_sum_dm, probs) =
        softmax_first_chunk::<GHeads, KvChunk, PrefillAttnSlices, _>(device, scores);
    let acc = split_g_pv_contract!(device, v_split, probs, GHeads, []);
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

/// 128-key (`TwoChunks * KvChunk`) first-chunk grouped switch-broadcast prefill FlashAttention.
pub(crate) fn attend_chunk_first_split_g_k<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    Chunks: AxisName,
    KLen: AxisName,
>(
    device: &mut Device,
    q_trf: &QTrf<PrefillAttnSlices, GHeads>,
    k_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    v_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    pos_all_dm: &PrefillPosDm<R>,
    b0: usize,
    offsets_128: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KLen]>,
) -> (
    ScalarDm<PrefillAttnSlices, GHeads>,
    ScalarDm<PrefillAttnSlices, GHeads>,
    AccDm<PrefillAttnSlices, GHeads>,
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]>,
) {
    let diff_dm = init_split_g_diff::<R, G, GHeads, Gr, KLen>(device, pos_all_dm, b0, offsets_128);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> =
        diff_to_causal_mask!(device, diff_dm.view(), KLen, G).commit();
    let scores = split_g_qk_and_mask!(device, q_trf, k_split2, mask_dm, G, GHeads, KLen, [Chunks,]);
    let (c_max_dm, c_sum_dm, probs) =
        softmax_first_chunk::<GHeads, KLen, PrefillAttnSlices, _>(device, scores);
    let acc = split_g_pv_contract!(device, v_split2, probs, GHeads, [Chunks,]);
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_chunk_next_split_g_k<
    G: AxisName,
    GHeads: AxisName,
    Chunks: AxisName,
    KLen: AxisName,
>(
    device: &mut Device,
    q_trf: &QTrf<PrefillAttnSlices, GHeads>,
    k_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    v_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    diff_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]>,
    running_max: ScalarDm<PrefillAttnSlices, GHeads>,
    running_sum: ScalarDm<PrefillAttnSlices, GHeads>,
    acc: AccDm<PrefillAttnSlices, GHeads>,
) -> (
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]>,
    ScalarDm<PrefillAttnSlices, GHeads>,
    ScalarDm<PrefillAttnSlices, GHeads>,
    AccDm<PrefillAttnSlices, GHeads>,
) {
    let diff_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![G, KLen / 8], m![KLen % 8]>()
        .collect::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KLen::SIZE as i32)
        .vector_final()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> =
        diff_to_causal_mask!(device, diff_dm.view(), KLen, G).commit();
    let scores = split_g_qk_and_mask!(device, q_trf, k_split2, mask_dm, G, GHeads, KLen, [Chunks,]);
    let (new_max_dm, new_sum_dm, probs, scaled_acc_vrf) =
        softmax_next_chunk::<GHeads, KLen, PrefillAttnSlices, _>(
            device,
            scores,
            running_max,
            running_sum,
            acc,
        );
    let new_acc = split_g_pv_contract!(device, v_split2, probs, GHeads, [Chunks,], &scaled_acc_vrf);
    (diff_dm, new_max_dm, new_sum_dm, new_acc)
}
