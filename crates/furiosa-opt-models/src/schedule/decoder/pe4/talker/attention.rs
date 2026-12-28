//! Online chunked GQA attention, KV scatter/gather, and wave-gated tile I/O for the 4-PE Talker.

use super::super::common::*;
use super::norm::{extract_pos_tile, head_norm_rope_dm, load_rope_vrf_tile};
use super::weights::{AttnSlices32, AttnSlicesW, HoistedAttnConsts, PrefillAttnSlices32};
use super::{
    ATTN_SCALE, AttnAllHbm, Blk64, HalfHead, KvChunk, KvLayerHbm, MASKED_ATTN, MaxKvChunks,
    PrefillQBatch32, QkvHalves, QkvKvView, QkvQView, QkvQuarters, TalkBatch32, TalkGroups,
    TalkKvHeads, TalkKvSlots32, TalkLayers, TalkQueries, TwoHalves, Wave8, Waves4,
};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::Tiles32;
use furiosa_opt_std::prelude::*;

/// Online softmax accumulator state held in on-chip DM across KV chunks.
pub(super) struct OnlineAttnState<S: M> {
    pub(super) running_max: Dm1<f32, S, m![TalkGroups, 1 # 8]>,
    pub(super) running_sum: Dm1<f32, S, m![TalkGroups, 1 # 8]>,
    pub(super) acc: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

impl<S: M> OnlineAttnState<S> {
    pub(super) fn from_consts(
        consts: &HoistedAttnConsts<S>,
        device: &mut Device,
        pos_dm: &Dm1<i32, S, m![1 # 8]>,
    ) -> (Self, Dm1<i32, S, m![1 # 8]>) {
        let (running_max, running_sum, acc, chunk_base_dm) = consts.init_state(device, pos_dm);
        (
            Self {
                running_max,
                running_sum,
                acc,
            },
            chunk_base_dm,
        )
    }
}

/// Slot and wave geometry for one 32-row prefill attention tile.
#[derive(Clone, Copy)]
pub(super) struct PrefillTileSpan {
    pub(super) slot: usize,
    pub(super) active_chunks: usize,
    pub(super) tile: usize,
    pub(super) active_waves: usize,
}

pub(super) struct PreparedKvOffsets<'a, B: AxisName> {
    idx1: Hbm1<i32, m![TalkKvHeads, Waves4 = 1, Wave8]>,
    idx2: Hbm1<i32, m![TalkKvHeads, Waves4 = 2, Wave8]>,
    idx3: Hbm1<i32, m![TalkKvHeads, Waves4 = 3, Wave8]>,
    full: &'a Hbm1<i32, m![TalkKvHeads, B]>,
}

impl<'a, B: AxisName> PreparedKvOffsets<'a, B> {
    pub(super) fn prepare(
        device: &mut Device,
        kv_write_offsets: &'a Hbm1<i32, m![TalkKvHeads, B]>,
        active_waves: usize,
    ) -> Self {
        let mut idx1: Hbm1<i32, m![TalkKvHeads, Waves4 = 1, Wave8]> = HbmTensor::new();
        let mut idx2: Hbm1<i32, m![TalkKvHeads, Waves4 = 2, Wave8]> = HbmTensor::new();
        let mut idx3: Hbm1<i32, m![TalkKvHeads, Waves4 = 3, Wave8]> = HbmTensor::new();
        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let off_w: HbmV1<'_, i32, m![TalkKvHeads, Waves4, Wave8]> =
            unsafe { kv_write_offsets.view().reshape() };
        macro_rules! copy_idx {
            ($w:tt, $dst:expr) => {
                off_w.tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0)
                    .to_hbm_view(&mut device.tdma, $dst.view_mut())
            };
        }
        waves_1234!(
            active_waves,
            copy_idx!(1, idx1),
            copy_idx!(2, idx2),
            copy_idx!(3, idx3),
            {}
        );
        Self {
            idx1,
            idx2,
            idx3,
            full: kv_write_offsets,
        }
    }
}

macro_rules! load_qkv_part_waves {
    ($device:expr, $src:expr, $R:ident, $tile:expr, $part_ax:ident, $part_n:tt, $part_idx:expr, $active_waves:expr, $FULL:expr, $elem:ty, [$($pre:tt)+]) => {{
        let part = tile32!(ro $src, $R, $tile, $part_ax, $($pre)+, Waves4, Wave8, Head)
            .tile::<m![$part_ax], 1, m![{ Tiles32<$R> } = 1 # ({ Tiles32<$R> }), $part_ax = 1 # $part_n, $($pre)+, Waves4, Wave8, Head]>($part_idx);
        let dm_w: Dm1<bf16, AttnSlicesW, $elem> = if const { $FULL } {
            part.to_dm(&mut $device.tdma)
        } else {
            let mut dm_w: Dm1<bf16, AttnSlicesW, $elem> = DmTensor::new();
            macro_rules! lw {
                ($w:tt) => {
                    part.tile::<m![Waves4], $w, m![{ Tiles32<$R> } = 1 # ({ Tiles32<$R> }), $part_ax = 1 # $part_n, $($pre)+, Waves4 = $w # 4, Wave8, Head]>(0)
                        .to_dm_view(&mut $device.tdma, dm_w.view_mut().slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w #{!} 4, Wave8]>(0))
                };
            }
            waves_1234!(@call $active_waves, lw, part.to_dm_view(&mut $device.tdma, dm_w.view_mut()));
            dm_w
        };
        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        unsafe { dm_w.reshape() }
    }};
}

pub(super) struct PrefillAttnCtx<'a, R: AxisName> {
    pub(super) qkv_q: &'a QkvQView<'a, R>,
    pub(super) qkv_kv: &'a QkvKvView<'a, R>,
    pub(super) q_w_dm: &'a DmV1<'a, bf16, PrefillAttnSlices32, m![TalkLayers = 1 # 28, Head]>,
    pub(super) k_w_dm: &'a DmV1<'a, bf16, PrefillAttnSlices32, m![TalkLayers = 1 # 28, Head]>,
    pub(super) cos_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pub(super) sin_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pub(super) pos_all_dm: &'a Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    pub(super) consts: &'a HoistedAttnConsts<PrefillAttnSlices32>,
}

pub(super) fn attend_chunk<S: M>(
    device: &mut Device,
    q_dm: &Dm1<bf16, S, m![TalkGroups, Head]>,
    (k_chunk, v_chunk): (
        Dm1<bf16, S, m![KvChunk, Head]>,
        Dm1<bf16, S, m![KvChunk, Head]>,
    ),
    pos_dm: &Dm1<i32, S, m![1 # 8]>,
    chunk_base_dm: &Dm1<i32, S, m![1 # 8]>,
    range_dm: &Dm1<i32, S, m![KvChunk]>,
    state: &mut OnlineAttnState<S>,
) {
    let running_max = &mut state.running_max;
    let running_sum = &mut state.running_sum;
    let acc = &mut state.acc;
    use BitReq::{Ignore, One};

    macro_rules! ac_sub {
        ($dm:expr, $f0:ty, $f1:ty) => {
            sub_vrf!(device, $dm.view(), $f0, $f1)
        };
    }
    macro_rules! ac_main {
        ($src:expr, $f0:ty, $f1:ty, $tag:expr, $(.$op:ident $(::<$($t:ty),+ $(,)?>)? ($($a:expr),* $(,)?))+) => {
            vec_main!(device, $src, $f0, $f1, $tag $(, .$op $(::<$($t),+>)? ($($a),*))+)
        };
    }
    macro_rules! ac_fp {
        ($src:expr, $f0:ty, $f1:ty, $n0:ty, $n1:ty, $op:expr, $rhs:expr) => {
            ac_main!(
                $src, $f0, $f1, TagMode::Zero,
                .vector_narrow_split::<$n0, $n1>()
                .vector_fp_binary($op, $rhs)
                .vector_widen_concat::<$f0, $f1>()
            )
            .commit_trim::<$f1>()
        };
    }
    let base_vrf: Vrf1<i32, S, m![1 # 8]> = ac_sub!(chunk_base_dm, m![1], m![1 # 8]);
    let rel_pos_dm: Dm1<i32, S, m![1 # 8]> =
        ac_main!(pos_dm.view(), m![1], m![1 # 8], TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &base_vrf))
            .commit_trim::<m![1 # 8]>().commit();
    let rel_pos_vrf: Vrf1<i32, S, m![1 # 8]> = ac_sub!(rel_pos_dm, m![1], m![1 # 8]);
    let diff_dm: Dm1<i32, S, m![KvChunk]> =
        ac_main!(range_dm.view(), m![KvChunk / 8], m![KvChunk % 8], TagMode::Zero, .vector_fxp(FxpBinaryOp::SubFxp, &rel_pos_vrf))
            .commit_trim::<m![KvChunk % 8]>().commit();
    let masked = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: Dm1<f32, S, m![KvChunk]> = ac_main!(
        diff_dm.view(), m![KvChunk / 8], m![KvChunk % 8],
        TagMode::Comparison([Cmp::Greater(0i32), Cmp::False, Cmp::False, Cmp::False]),
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(masked, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk / 8], m![KvChunk % 8]>()
    )
    .commit_trim::<m![KvChunk % 8]>()
    .commit();
    let mask_vrf: Vrf1<f32, S, m![KvChunk]> = ac_sub!(mask_dm, m![KvChunk / 8], m![KvChunk % 8]);
    let k_trf: Trf1<bf16, S, m![KvChunk % 8], m![KvChunk / 8, Head / 16, Head % 16]> = sub_trf!(
        device,
        k_chunk.view(),
        m![KvChunk % 8, KvChunk / 8, Head / 16],
        m![Head % 16]
    );

    let scores: Dm1<f32, S, m![TalkGroups, KvChunk]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
        .collect::<m![TalkGroups, Head / 16], m![Head % 16]>()
        .contract_outer::<m![TalkGroups, Head / 16, KvChunk / 8], m![Head % 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![TalkGroups, KvChunk / 8]>()
        .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();

    let c_max_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]> = ac_main!(
        scores.view(), m![TalkGroups, KvChunk / 8], m![KvChunk % 8], TagMode::Zero,
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
    )
    .commit_trim::<m![1 # 8]>()
    .commit();

    let old_max_vrf: Vrf1<f32, S, m![TalkGroups, 1 # 8]> =
        ac_sub!(running_max, m![TalkGroups], m![1 # 8]);
    let new_max_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]> = ac_main!(
        c_max_dm.view(), m![TalkGroups], m![1 # 8], TagMode::Zero,
        .vector_clip(ClipBinaryOpF32::Max, &old_max_vrf)
    )
    .commit_trim::<m![1 # 8]>()
    .commit();
    let new_max_vrf: Vrf1<f32, S, m![TalkGroups, 1 # 8]> =
        ac_sub!(new_max_dm, m![TalkGroups], m![1 # 8]);

    let alpha_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]> = ac_main!(
        running_max.view(), m![TalkGroups], m![1 # 8], TagMode::Zero,
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
    )
    .commit_trim::<m![1 # 8]>()
    .commit();
    let alpha_vrf: Vrf1<f32, S, m![TalkGroups, 1 # 8]> =
        ac_sub!(alpha_dm, m![TalkGroups], m![1 # 8]);

    let probs: Dm1<bf16, S, m![TalkGroups, KvChunk]> = ac_main!(
        scores.view(), m![TalkGroups, KvChunk / 8], m![KvChunk % 8], TagMode::Zero,
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
    )
    .cast::<bf16, m![KvChunk % 8 # 16]>()
    .commit_trim::<m![KvChunk % 8]>()
    .commit();

    let c_sum_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]> = vec_main!(cast device, probs.view(), m![TalkGroups, KvChunk / 8], m![KvChunk % 8], TagMode::Zero, .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>(), .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add), .vector_widen_pad::<m![1 # 8]>())
        .commit_trim::<m![1 # 8]>()
        .commit();
    let scaled_sum: Dm1<f32, S, m![TalkGroups, 1 # 8]> = ac_fp!(
        running_sum.view(),
        m![TalkGroups],
        m![1 # 8],
        m![TalkGroups, 1 # 4],
        m![1 # 4],
        FpBinaryOp::MulF(FpMulAlu::Mul0),
        &alpha_vrf
    )
    .commit();
    let c_sum_vrf: Vrf1<f32, S, m![TalkGroups, 1 # 8]> =
        ac_sub!(c_sum_dm, m![TalkGroups], m![1 # 8]);
    ac_fp!(
        scaled_sum.view(),
        m![TalkGroups],
        m![1 # 8],
        m![TalkGroups, 1 # 4],
        m![1 # 4],
        FpBinaryOp::AddF,
        &c_sum_vrf
    )
    .commit_view(running_sum.view_mut());
    new_max_dm
        .view()
        .to_dm_view(&mut device.tdma, running_max.view_mut());

    let alpha_pad_vrf: Vrf1<f32, S, m![TalkGroups # 8, 1 # 8]> =
        sub_vrf!(device, alpha_dm.view(), m![TalkGroups # 8], m![1 # 8]);
    let scaled_acc: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]> = ac_fp!(
        acc.view(),
        m![Head / 32, TalkGroups # 8, Head % 32 / 8],
        m![Head % 8],
        m![Head / 32, TalkGroups # 8, Head % 32 / 4],
        m![Head % 4],
        FpBinaryOp::MulF(FpMulAlu::Mul0),
        &alpha_pad_vrf
    )
    .commit();

    let probs_trf: Trf1<bf16, S, m![TalkGroups # 8], m![KvChunk / 16, KvChunk % 16]> = sub_trf!(
        device,
        probs.view(),
        m![TalkGroups # 8, KvChunk / 16],
        m![KvChunk % 16]
    );

    let chunk_out: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]> = device
        .main
        .begin(v_chunk.view())
        .fetch::<m![Head / 32, KvChunk], m![Head % 32]>()
        .collect::<m![Head / 32, KvChunk, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();

    let chunk_out_vrf: Vrf1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]> = ac_sub!(
        chunk_out,
        m![Head / 32, TalkGroups # 8, Head % 32 / 8],
        m![Head % 8]
    );
    ac_fp!(
        scaled_acc.view(),
        m![Head / 32, TalkGroups # 8, Head % 32 / 8],
        m![Head % 8],
        m![Head / 32, TalkGroups # 8, Head % 32 / 4],
        m![Head % 4],
        FpBinaryOp::AddF,
        &chunk_out_vrf
    )
    .commit_view(acc.view_mut());
}

pub(super) fn finalize_attend_dm<S: M>(
    device: &mut Device,
    running_sum: &Dm1<f32, S, m![TalkGroups, 1 # 8]>,
    acc: &Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) -> Dm1<bf16, S, m![TalkGroups, Head]> {
    let mass_dm: Dm1<f32, S, m![TalkGroups, 1 # 8]> = vec_main!(device, running_sum.view(), m![TalkGroups], m![1 # 8], TagMode::Zero, .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>(), .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32), .vector_widen_concat::<m![TalkGroups], m![1 # 8]>())
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass_vrf: Vrf1<f32, S, m![TalkGroups # 8, 1 # 8]> =
        sub_vrf!(device, mass_dm.view(), m![TalkGroups # 8], m![1 # 8]);

    let normed_f32: Dm1<f32, S, m![Head / 32, TalkGroups # 8, Head % 32]> = vec_main!(device, acc.view(), m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8], TagMode::Zero, .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>(), .vector_fp_div(&mass_vrf), .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>())
        .commit_trim::<m![Head % 8]>()
        .commit();

    vec_main!(
        device,
        normed_f32.view(),
        m![TalkGroups, Head / 32, Head % 32 / 8],
        m![Head % 8],
        TagMode::Zero
    )
    .cast::<bf16, m![Head % 8 # 16]>()
    .commit_trim::<m![Head % 8]>()
    .commit()
}

pub(super) fn finalize_attend_waves(
    device: &mut Device,
    running_sum: &Dm1<f32, AttnSlices32, m![TalkGroups, 1 # 8]>,
    acc: &Dm1<f32, AttnSlices32, m![Head / 32, TalkGroups # 8, Head % 32]>,
    active_waves: usize,
) -> Hbm1<bf16, Blk64<TalkBatch32, TalkQueries>> {
    let out_dm = finalize_attend_dm(device, running_sum, acc);
    // SAFETY: `TalkBatch32 == Waves4 * Wave8`, `Head == TwoHalves * HalfHead`.
    let out_w: Dm1<bf16, AttnSlicesW, m![TalkGroups, TwoHalves, HalfHead]> =
        unsafe { out_dm.reshape() };
    let mut out_blk: Hbm1<bf16, m![TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead]> =
        HbmTensor::new();
    macro_rules! store_w {
        ($w:literal) => {{
            out_w
                .view()
                .slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0)
                .to_hbm_view(
                    &mut device.tdma,
                    out_blk.view_mut().tile::<m![Waves4], $w, m![
                        TalkKvHeads, TalkGroups, TwoHalves, Waves4 = $w #{!} 4, Wave8, HalfHead
                    ]>(0),
                );
        }};
    }
    waves_1234!(@call active_waves, store_w,
        out_w
            .view()
            .to_hbm_view(&mut device.tdma, out_blk.view_mut())
    );
    // SAFETY: `Tiles32<TalkBatch32> == 1`, `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`, `Waves4 * Wave8 == Tile32`.
    unsafe { out_blk.reshape() }
}

pub(super) fn step_chunk_base_in_place<S: M>(
    device: &mut Device,
    chunk_base_dm: &mut Dm1<i32, S, m![1 # 8]>,
) {
    let next: Dm1<i32, S, m![1 # 8]> = vec_main!(device, chunk_base_dm.view(), m![1], m![1 # 8], TagMode::Zero, .vector_fxp(FxpBinaryOp::AddFxp, KvChunk::SIZE as i32))
        .commit_trim::<m![1 # 8]>()
        .commit();
    next.view()
        .to_dm_view(&mut device.tdma, chunk_base_dm.view_mut());
}

pub(super) fn scatter_kv_pair_prepared<B: AxisName>(
    device: &mut Device,
    k_layer: &mut KvLayerHbm,
    v_layer: &mut KvLayerHbm,
    k_dm: DmV1<'_, bf16, m![(TalkKvHeads, B) # 256], m![Head]>,
    v_dm: DmV1<'_, bf16, m![(TalkKvHeads, B) # 256], m![Head]>,
    prepared: &PreparedKvOffsets<'_, B>,
    active_waves: usize,
) {
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let k_flat: HbmVm1<'_, bf16, m![TalkKvSlots32, Head]> = unsafe { k_layer.view_mut().reshape() };
    let v_flat: HbmVm1<'_, bf16, m![TalkKvSlots32, Head]> = unsafe { v_layer.view_mut().reshape() };
    macro_rules! scatter_pair_w {
        ($w:literal, $idx:expr) => {{
            // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
            let k_w: DmV1<'_, bf16, AttnSlicesW, m![Head]> = unsafe { k_dm.reshape() };
            let v_w: DmV1<'_, bf16, AttnSlicesW, m![Head]> = unsafe { v_dm.reshape() };
            k_flat.scatter::<m![TalkKvSlots32], m![Head]>().by_byte_offsets($idx.view()).from_dm_view(
                &mut device.tdma,
                k_w.slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0),
            );
            v_flat.scatter::<m![TalkKvSlots32], m![Head]>().by_byte_offsets($idx.view()).from_dm_view(
                &mut device.tdma,
                v_w.slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0),
            );
        }};
    }
    waves_1234!(
        active_waves,
        scatter_pair_w!(1, prepared.idx1),
        scatter_pair_w!(2, prepared.idx2),
        scatter_pair_w!(3, prepared.idx3),
        {
            k_flat
                .scatter::<m![TalkKvSlots32], m![Head]>()
                .by_byte_offsets(prepared.full.view())
                .from_dm_view(&mut device.tdma, k_dm);
            v_flat
                .scatter::<m![TalkKvSlots32], m![Head]>()
                .by_byte_offsets(prepared.full.view())
                .from_dm_view(&mut device.tdma, v_dm);
        }
    );
}

pub(super) fn load_q_tile_waves<R: AxisName, S: M, const FULL: bool>(
    device: &mut Device,
    qkv_q: &QkvQView<'_, R>,
    tile: usize,
    active_waves: usize,
) -> Dm1<bf16, S, m![TalkGroups, Head]> {
    load_qkv_part_waves!(
        device,
        qkv_q,
        R,
        tile,
        QkvHalves,
        2,
        0,
        active_waves,
        FULL,
        m![TalkGroups, Head],
        [TalkKvHeads, TalkGroups]
    )
}

pub(super) fn load_kv_tile_waves<R: AxisName, S: M, const FULL: bool>(
    device: &mut Device,
    qkv_kv: &QkvKvView<'_, R>,
    tile: usize,
    quarter: usize,
    active_waves: usize,
) -> Dm1<bf16, S, m![Head]> {
    load_qkv_part_waves!(
        device,
        qkv_kv,
        R,
        tile,
        QkvQuarters,
        4,
        quarter,
        active_waves,
        FULL,
        m![Head],
        [TalkKvHeads]
    )
}

pub(super) fn store_attn_tile_waves<R: AxisName, const FULL: bool>(
    device: &mut Device,
    out_dm: Dm1<bf16, PrefillAttnSlices32, m![TalkGroups, Head]>,
    attn_all: &mut AttnAllHbm<R>,
    tile: usize,
    active_waves: usize,
) {
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let out_w: Dm1<bf16, AttnSlicesW, m![TalkGroups, TwoHalves, HalfHead]> =
        unsafe { out_dm.reshape() };
    let dst_tile = tile32!(mut attn_all.view_mut(), R, tile, TalkKvHeads, TalkGroups, TwoHalves, Waves4, Wave8, HalfHead);
    if const { FULL } {
        out_w.view().to_hbm_view(&mut device.tdma, dst_tile);
    } else {
        macro_rules! sw {
            ($w:tt) => {
                out_w.view().slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8]>(0).to_hbm_view(
                    &mut device.tdma,
                    tile32_w!(mut attn_all.view_mut(), R, tile, $w, [TalkKvHeads, TalkGroups, TwoHalves,], [Wave8, HalfHead]),
                )
            };
        }
        waves_1234!(@call active_waves, sw, out_w.view().to_hbm_view(&mut device.tdma, dst_tile));
    }
}

pub(super) fn load_qkv_norm_rope<R: AxisName, S: M, const FULL: bool>(
    device: &mut Device,
    (qkv_q, qkv_kv): (&QkvQView<'_, R>, &QkvKvView<'_, R>),
    (q_w_dm, k_w_dm): (
        &DmV1<'_, bf16, S, m![TalkLayers = 1 # 28, Head]>,
        &DmV1<'_, bf16, S, m![TalkLayers = 1 # 28, Head]>,
    ),
    (cos_vrf, sin_vrf): (Vrf1<f32, S, m![HalfHead]>, Vrf1<f32, S, m![HalfHead]>),
    tile: usize,
    active_waves: usize,
) -> (
    Dm1<bf16, S, m![TalkGroups, Head]>,
    Dm1<bf16, S, m![1, Head]>,
    Dm1<bf16, S, m![Head]>,
) {
    let q_in = load_q_tile_waves::<R, S, FULL>(device, qkv_q, tile, active_waves);
    let q_dm = head_norm_rope_dm::<m![TalkGroups], S>(device, q_in, q_w_dm, &cos_vrf, &sin_vrf);
    let k_1d = load_kv_tile_waves::<R, S, FULL>(device, qkv_kv, tile, 2, active_waves);
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let k_in: Dm1<bf16, S, m![1, Head]> = unsafe { k_1d.reshape() };
    let k_dm = head_norm_rope_dm::<m![1], S>(device, k_in, k_w_dm, &cos_vrf, &sin_vrf);
    drop(cos_vrf);
    drop(sin_vrf);
    let v_dm_1d = load_kv_tile_waves::<R, S, FULL>(device, qkv_kv, tile, 3, active_waves);
    (q_dm, k_dm, v_dm_1d)
}

pub(super) fn load_decode_kv_chunk_waves(
    device: &mut Device,
    kv_layer: &Hbm1<bf16, m![TalkKvHeads, TalkBatch32, MaxKvChunks, KvChunk, Head]>,
    c: usize,
    active_waves: usize,
) -> Dm1<bf16, AttnSlices32, m![KvChunk, Head]> {
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let kv_w: HbmV1<'_, bf16, m![TalkKvHeads, Waves4, Wave8, MaxKvChunks, KvChunk, Head]> =
        unsafe { kv_layer.view().reshape() };
    let mut dst_w: Dm1<bf16, AttnSlicesW, m![KvChunk, Head]> = DmTensor::new();
    macro_rules! load_c_w {
        ($w:literal) => {{
            kv_w.tile::<m![MaxKvChunks], 1, m![TalkKvHeads, Waves4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head]>(c)
                .tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w # 4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    dst_w.view_mut().slice_tile::<m![Waves4], $w, m![TalkKvHeads, Waves4 = $w #{!} 4, Wave8]>(0),
                );
        }};
    }
    waves_1234!(@call active_waves, load_c_w,
        kv_w.tile::<m![MaxKvChunks], 1, m![TalkKvHeads, Waves4, Wave8, MaxKvChunks = 1 # 36, KvChunk, Head]>(c)
            .to_dm_view(&mut device.tdma, dst_w.view_mut())
    );
    // SAFETY: `Waves4 * Wave8 == TalkBatch32`.
    unsafe { dst_w.reshape() }
}

pub(super) fn attend_decode_chunks<S: M>(
    device: &mut Device,
    (k_layer, v_layer): (&KvLayerHbm, &KvLayerHbm),
    q_dm: &Dm1<bf16, S, m![TalkGroups, Head]>,
    (pos_dm, consts): (&Dm1<i32, S, m![1 # 8]>, &HoistedAttnConsts<S>),
    (start_chunk, end_chunk, active_waves): (usize, usize, usize),
    state: &mut OnlineAttnState<S>,
    chunk_base_dm: &mut Dm1<i32, S, m![1 # 8]>,
) {
    for c in start_chunk..end_chunk {
        // SAFETY: `AttnSlices32` and `PrefillAttnSlices32` both span 256 slices (`TalkKvHeads * 32`).
        let k_chunk: Dm1<bf16, S, m![KvChunk, Head]> =
            unsafe { load_decode_kv_chunk_waves(device, k_layer, c, active_waves).reshape() };
        // SAFETY: `AttnSlices32` and `PrefillAttnSlices32` both span 256 slices (`TalkKvHeads * 32`).
        let v_chunk: Dm1<bf16, S, m![KvChunk, Head]> =
            unsafe { load_decode_kv_chunk_waves(device, v_layer, c, active_waves).reshape() };
        attend_chunk(
            device,
            q_dm,
            (k_chunk, v_chunk),
            pos_dm,
            chunk_base_dm,
            &consts.offsets_dm,
            state,
        );
        step_chunk_base_in_place(device, chunk_base_dm);
    }
}

pub(super) fn attend_prefill_slot(
    device: &mut Device,
    (k_layer, v_layer): (&KvLayerHbm, &KvLayerHbm),
    q_dm: &Dm1<bf16, PrefillAttnSlices32, m![TalkGroups, Head]>,
    pos_dm: &Dm1<i32, PrefillAttnSlices32, m![1 # 8]>,
    consts: &HoistedAttnConsts<PrefillAttnSlices32>,
    slot: usize,
    active_chunks: usize,
) -> Dm1<bf16, PrefillAttnSlices32, m![TalkGroups, Head]> {
    let k_slot = k_layer.view().tile::<m![TalkBatch32], 1, m![
        TalkKvHeads,
        TalkBatch32 = 1 # 32,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let v_slot = v_layer.view().tile::<m![TalkBatch32], 1, m![
        TalkKvHeads,
        TalkBatch32 = 1 # 32,
        MaxKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let (mut state, mut base) = OnlineAttnState::from_consts(consts, device, pos_dm);
    for c in 0..active_chunks {
        let k_chunk: Dm1<bf16, PrefillAttnSlices32, m![KvChunk, Head]> = k_slot
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch32 = 1 # 32,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        let v_chunk: Dm1<bf16, PrefillAttnSlices32, m![KvChunk, Head]> = v_slot
            .tile::<m![MaxKvChunks], 1, m![
                TalkKvHeads,
                TalkBatch32 = 1 # 32,
                MaxKvChunks = 1 # 36,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut device.tdma);
        attend_chunk(
            device,
            q_dm,
            (k_chunk, v_chunk),
            pos_dm,
            &base,
            &consts.offsets_dm,
            &mut state,
        );
        step_chunk_base_in_place(device, &mut base);
    }
    finalize_attend_dm(device, &state.running_sum, &state.acc)
}

pub(super) fn run_prefill_attn_tile<R: AxisName, const FULL: bool>(
    device: &mut Device,
    (k_layer, v_layer): (&mut KvLayerHbm, &mut KvLayerHbm),
    ctx: &PrefillAttnCtx<'_, R>,
    span: PrefillTileSpan,
    attn_all: &mut AttnAllHbm<R>,
    scatter_kv: impl FnOnce(
        &mut Device,
        &mut KvLayerHbm,
        &mut KvLayerHbm,
        DmV1<'_, bf16, PrefillAttnSlices32, m![Head]>,
        DmV1<'_, bf16, PrefillAttnSlices32, m![Head]>,
    ),
) {
    let cos_vrf = load_rope_vrf_tile(device, ctx.cos_all_dm, span.tile);
    let sin_vrf = load_rope_vrf_tile(device, ctx.sin_all_dm, span.tile);
    let (q_dm, k_dm, v_dm_1d) = load_qkv_norm_rope::<R, PrefillAttnSlices32, FULL>(
        device,
        (ctx.qkv_q, ctx.qkv_kv),
        (ctx.q_w_dm, ctx.k_w_dm),
        (cos_vrf, sin_vrf),
        span.tile,
        span.active_waves,
    );
    // SAFETY: `[1, Head]` reshapes trivially to `[Head]`.
    let k_dm_1d: DmV1<'_, bf16, PrefillAttnSlices32, m![Head]> = unsafe { k_dm.view().reshape() };
    scatter_kv(device, k_layer, v_layer, k_dm_1d, v_dm_1d.view());
    let pos_dm = extract_pos_tile(device, ctx.pos_all_dm, span.tile);
    let out_dm = attend_prefill_slot(
        device,
        (k_layer, v_layer),
        &q_dm,
        &pos_dm,
        ctx.consts,
        span.slot,
        span.active_chunks,
    );
    store_attn_tile_waves::<R, FULL>(device, out_dm, attn_all, span.tile, span.active_waves);
}

pub(super) fn scatter_kv_full(
    device: &mut Device,
    k_layer: &mut KvLayerHbm,
    v_layer: &mut KvLayerHbm,
    k_dm: DmV1<'_, bf16, PrefillAttnSlices32, m![Head]>,
    v_dm: DmV1<'_, bf16, PrefillAttnSlices32, m![Head]>,
    kv_write: &Hbm1<i32, m![TalkKvHeads, PrefillQBatch32]>,
) {
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let k_flat: HbmVm1<'_, bf16, m![TalkKvSlots32, Head]> = unsafe { k_layer.view_mut().reshape() };
    k_flat
        .scatter::<m![TalkKvSlots32], m![Head]>()
        .by_byte_offsets(kv_write.view())
        .from_dm_view(&mut device.tdma, k_dm);
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let v_flat: HbmVm1<'_, bf16, m![TalkKvSlots32, Head]> = unsafe { v_layer.view_mut().reshape() };
    v_flat
        .scatter::<m![TalkKvSlots32], m![Head]>()
        .by_byte_offsets(kv_write.view())
        .from_dm_view(&mut device.tdma, v_dm);
}
