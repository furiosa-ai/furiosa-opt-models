//! DM-resident RMSNorm, fused `HeadNormRope`, online attention, and KV-slot write helpers
//! for the 4-PE Code Predictor.

use super::super::common::*;
use super::{
    AttnSlices, HalfBatch, HalfHead, MaskStep, NormCluster, NormGroups, NormPart, NormSlices,
    NormSlicesSplit, OutputHalf, PredCluster, PredGroups, PredHidDm, PredHidRed, PredHidden,
    QkvHeads3, Seq16, TwoHalves,
};
use crate::models::decoder::attention::Head;
use crate::ops::normalization::{Lanes, Root, Scale, Squares};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub(super) type NormLanes = Lanes<
    m![PredHidden % 128 / 8],
    m![PredHidden % 8],
    m![PredHidden % 128 / 8, PredHidden % 8 / 4 % 2],
    m![PredHidden % 4],
>;

pub(super) fn hid_to_norm_dm(
    device: &mut Device,
    input: &PredHidDm,
    waves: usize,
) -> Dm1<bf16, NormSlices, NormPart> {
    let mut x_split: Dm1<bf16, NormSlicesSplit, NormPart> = DmTensor::new();
    pred_copy_waves!(
        device, waves,
        elem input.view() => (PredCluster, PredHidRed; [HalfBatch % 8, PredHidden % 64]),
        slice x_split.view_mut() => (NormCluster, NormPart; [HalfBatch % 8, PredHidden / 128])
    );
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    unsafe { x_split.reshape() }
}

/// 256/256-slice DM-resident per-row RmsNorm over `[HalfBatch=32, PredHidden=1024]`,
/// bit-exact with trunk `rms_norm_64` and zero HBM activation traffic.
pub(super) fn rms_norm_64_dm_with_sub<R>(
    device: &mut Device,
    input: &PredHidDm,
    w_dm: &Dm1<bf16, NormSlices, NormPart>,
    waves: usize,
    on_sub_free: impl FnOnce(&mut Device) -> R,
) -> (Dm1<bf16, NormSlices, NormPart>, R) {
    let x_dm = hid_to_norm_dm(device, input, waves);
    let mean: Dm1<f32, m![HalfBatch, NormGroups], m![1 # 8]> =
        Squares::<NormLanes, PredHidden, m![1], m![PredHidden / 128], EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_inter_slice_reduce::<m![HalfBatch, NormGroups], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: Every slice of a row holds the same reduced row mean square.
    let mean: Dm1<f32, NormSlices, m![1 # 8]> = unsafe { mean.reshape() };
    let inv: Vrf1<f32, NormSlices, m![1 # 8]> =
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    let w_vrf: Vrf1<f32, NormSlices, NormPart> = sub_vrf!(cast device, w_dm.view(), m![PredHidden % 128 / 16], m![PredHidden % 16] => m![PredHidden % 128 / 8], m![PredHidden % 8]);
    let sub_out = on_sub_free(device);
    let normed = Scale::<NormLanes>::of(&mut device.main, x_dm.view(), &inv, &w_vrf).commit();
    (normed, sub_out)
}

/// Step-0 (`pos = 0`, where `cos = 1, sin = 0`, so RoPE is exact identity) per-head RmsNorm
/// committing directly into `k_slot[0]` (`0` RoPE passes, `0` `write_head_view_to_slot` passes).
pub(super) fn head_norm_only_to_slot<X: M, W: M>(
    device: &mut Device,
    x_dm: DmV1<'_, bf16, AttnSlices, X>,
    w_dm: DmV1<'_, bf16, AttnSlices, W>,
    k_slot: &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
) {
    type HeadNormLanes1 = Lanes<
        m![1, Head / 8],
        m![Head % 8],
        m![1, Head / 4],
        m![Head % 4],
        m![1, Head / 16],
        m![Head % 16],
    >;
    let mean: Dm1<f32, AttnSlices, m![1, 1 # 8]> =
        Squares::<HeadNormLanes1, Head, m![1], m![1], EPSILON>::of(&mut device.main, x_dm.clone())
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
    let inv_rms_vrf: Vrf1<f32, AttnSlices, m![1, 1 # 8]> =
        Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();
    let w_vrf: Vrf1<f32, AttnSlices, m![1, Head]> = sub_vrf!(cast device, w_dm, m![1, Head / 16], m![Head % 16] => m![1, Head / 8], m![Head % 8]);
    Scale::<HeadNormLanes1>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit_view(
        k_slot
            .view_mut()
            .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(0),
    );
}

/// Fused 3-head (`Q0, Q1, K`, dropping wasted `V` head) per-head RmsNorm + single-pass SplitHalf
/// RoPE via `begin_interleaved::<OutputHalf>` + `vector_intra_slice_unzip::<TwoHalves>` (`100%`
/// bit-exact with 3-pass SplitHalf RoPE, `1 main + 2 sub` instead of `3 main + 4 sub`, zero TDMA).
pub(super) fn head_norm_rope_3_dm(
    device: &mut Device,
    x_dm: DmV1<'_, bf16, AttnSlices, m![QkvHeads3 # 4, Head]>,
    w_dm: DmV1<'_, bf16, AttnSlices, m![QkvHeads3, Head]>,
    low_dm: DmV1<'_, bf16, AttnSlices, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>,
    high_dm: DmV1<'_, bf16, AttnSlices, m![Seq16 = 1 # 16, OutputHalf, HalfHead]>,
) -> Dm1<bf16, AttnSlices, m![QkvHeads3, Head]> {
    type HeadNormLanes3 = Lanes<
        m![QkvHeads3, Head / 8],
        m![Head % 8],
        m![QkvHeads3, Head / 4],
        m![Head % 4],
        m![QkvHeads3, Head / 16],
        m![Head % 16],
    >;
    let mean: Dm1<f32, AttnSlices, m![QkvHeads3, 1 # 8]> =
        Squares::<HeadNormLanes3, Head, m![QkvHeads3], m![1], EPSILON>::of(
            &mut device.main,
            x_dm.clone(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: Vrf1<f32, AttnSlices, m![QkvHeads3, 1 # 8]> =
        Root::<m![QkvHeads3], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
            .to_vrf();

    macro_rules! sub_bf16_vrf {
        ($src:expr, $f0:ty, $f1:ty, $c0:ty, $c1:ty) => {
            device
                .sub
                .begin($src)
                .fetch::<$f0, $f1>()
                .fetch_cast::<f32>()
                .collect::<$c0, $c1>()
                .to_vrf()
        };
    }
    let w_vrf: Vrf1<f32, AttnSlices, m![QkvHeads3, Head]> = sub_bf16_vrf!(
        w_dm,
        m![QkvHeads3, Head / 16],
        m![Head % 16],
        m![QkvHeads3, Head / 8],
        m![Head % 8]
    );
    let xn_dm: Dm1<bf16, AttnSlices, m![QkvHeads3, Head]> =
        Scale::<HeadNormLanes3>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit();
    drop(inv_rms_vrf);
    drop(w_vrf);
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let xn_halves: Dm1<bf16, AttnSlices, m![QkvHeads3, TwoHalves, HalfHead]> =
        unsafe { xn_dm.reshape() };
    let low_vrf: Vrf1<f32, AttnSlices, m![OutputHalf, HalfHead]> = sub_bf16_vrf!(
        low_dm,
        m![OutputHalf, HalfHead / 16],
        m![HalfHead % 16],
        m![OutputHalf, HalfHead / 8],
        m![HalfHead % 8]
    );
    let high_vrf: Vrf1<f32, AttnSlices, m![OutputHalf, HalfHead]> = sub_bf16_vrf!(
        high_dm,
        m![OutputHalf, HalfHead / 16],
        m![HalfHead % 16],
        m![OutputHalf, HalfHead / 8],
        m![HalfHead % 8]
    );

    let out_halves: Dm1<bf16, AttnSlices, m![QkvHeads3, OutputHalf, HalfHead]> = device
        .main
        .begin_interleaved::<OutputHalf, _, _, _, _, _>(xn_halves.view(), xn_halves.view())
        .fetch::<m![QkvHeads3, OutputHalf, TwoHalves, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![QkvHeads3, OutputHalf, TwoHalves, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<TwoHalves, m![QkvHeads3, OutputHalf, HalfHead / 8]>()
        .vector_narrow_split::<m![QkvHeads3, OutputHalf, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &low_vrf, ())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &high_vrf)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![QkvHeads3, OutputHalf, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();

    // SAFETY: `OutputHalf * HalfHead == Head`.
    unsafe { out_halves.reshape() }
}

/// Direct per-(batch, kv_head) attention over DM-resident `[Seq16, Head]` cached keys/values
/// (zero HBM KV traffic, `40 KB/slice` across all 5 layers), returning DM-resident
/// `[PredGroups # 8, Head]` directly via Pass-5 BF16 Commit-Sequencer time-transpose (`5` main
/// dispatches instead of `6`, direct `row_max` VE->VRF store, and `on_sub_free` callback to
/// overlap `o_proj` `StoTrf` with Pass 5).
pub(super) fn pred_attend_dm_with_sub<R>(
    device: &mut Device,
    q_dm: DmV1<'_, bf16, AttnSlices, m![PredGroups # 3, Head]>,
    k_dm: &Dm1<bf16, AttnSlices, m![Seq16, Head]>,
    v_dm: &Dm1<bf16, AttnSlices, m![Seq16, Head]>,
    mask_dm: DmV1<'_, bf16, AttnSlices, m![MaskStep = 1 # 16, Seq16]>,
    on_sub_free: impl FnOnce(&mut Device) -> R,
) -> (Dm1<bf16, AttnSlices, m![PredGroups # 8, Head]>, R) {
    let k_trf: Trf1<bf16, AttnSlices, m![Seq16 % 8], m![Seq16 / 8, Head / 16, Head % 16]> = sub_trf!(
        device,
        k_dm.view(),
        m![Seq16 % 8, Seq16 / 8, Head / 16],
        m![Head % 16]
    );

    let mask_vrf: Vrf1<f32, AttnSlices, m![Seq16]> = sub_vrf!(cast device, mask_dm, m![Seq16 / 16], m![Seq16 % 16] => m![Seq16 / 8], m![Seq16 % 8]);

    const ATTN_SCALE: f32 = 0.088_388_346; // 1.0 / sqrt(128.0)
    let scores: Dm1<f32, AttnSlices, m![PredGroups, Seq16]> = device
        .main
        .begin(q_dm)
        .fetch::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16]>()
        .collect::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16]>()
        .contract_outer::<m![PredGroups, Seq16 / 8, Head / 16], m![Head % 16], _, _, _>(&k_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![PredGroups, Seq16 / 8]>()
        .contract_lane::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![PredGroups, Seq16 / 8, Seq16 % 8 / 4], m![Seq16 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>()
        .vector_final()
        .commit_trim::<m![Seq16 % 8]>()
        .commit();
    drop(k_trf);
    drop(mask_vrf);

    let row_max: Vrf1<f32, AttnSlices, m![PredGroups, 1 # 8]> = vec_main!(device, scores.view(), m![PredGroups, Seq16 / 8], m![Seq16 % 8], TagMode::Zero, .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>(), .vector_intra_slice_reduce::<Seq16, m![PredGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max), .vector_widen_pad::<m![1 # 8]>())
        .to_vrf(&mut device.sub);

    let probs: Dm1<bf16, AttnSlices, m![PredGroups, Seq16]> = vec_main!(device, scores.view(), m![PredGroups, Seq16 / 8], m![Seq16 % 8], TagMode::Zero, .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>(), .vector_fp_binary(FpBinaryOp::SubF, &row_max), .vector_fp_unary(FpUnaryOp::Exp), .vector_widen_concat::<m![PredGroups, Seq16 / 8], m![Seq16 % 8]>())
        .cast::<bf16, m![Seq16 % 8 # 16]>()
        .commit_trim::<m![Seq16 % 8]>()
        .commit();
    drop(row_max);

    let probs_trf: Trf1<bf16, AttnSlices, m![PredGroups # 8], m![Seq16 / 16, Seq16 % 16]> = sub_trf!(
        device,
        probs.view(),
        m![PredGroups # 8, Seq16 / 16],
        m![Seq16 % 16]
    );

    let mass_dm: Dm1<f32, AttnSlices, m![PredGroups, 1 # 8]> = vec_main!(cast device, probs.view(), m![PredGroups, Seq16 / 16], m![Seq16 % 16] => m![PredGroups, Seq16 / 8], m![Seq16 % 8], TagMode::Zero, .vector_narrow_split::<m![PredGroups, Seq16 / 4], m![Seq16 % 4]>(), .vector_intra_slice_reduce::<Seq16, m![PredGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add), .vector_widen_pad::<m![1 # 8]>(), .vector_clip(ClipBinaryOpF32::Add, 1e-6f32))
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass: Vrf1<f32, AttnSlices, m![PredGroups # 8, 1 # 8]> =
        sub_vrf!(device, mass_dm.view(), m![PredGroups # 8], m![1 # 8]);
    let sub_out = on_sub_free(device);

    // Direct Pass-5 BF16 Commit-Sequencer time-transpose `[Head / 32, PredGroups # 8, Head % 32 / 8]`
    // -> `[PredGroups # 8, Head]`, eliminating Pass 6 completely (`-75` main dispatches/launch).
    let out: Dm1<bf16, AttnSlices, m![PredGroups # 8, Head]> = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head / 32, Seq16], m![Head % 32]>()
        .collect::<m![Head / 32, Seq16, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, Seq16], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, PredGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, PredGroups # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_div(&mass)
        .vector_widen_concat::<m![Head / 32, PredGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit();

    (out, sub_out)
}

/// Writes a single DM-resident `[Head]` view into `slot[step]` via `device.main` (`commit_view`),
/// keeping `device.tdma` 100% free to overlap `gate_up` weight DMA with K/Q RoPE and attention.
pub(super) fn write_head_view_to_slot(
    device: &mut Device,
    src: DmV1<'_, bf16, AttnSlices, m![QkvHeads3 = 1 # 3, Head]>,
    slot: &mut Dm1<bf16, AttnSlices, m![Seq16, Head]>,
    step: usize,
) {
    vec_main!(cast device, src, m![Head / 16], m![Head % 16] => m![Head / 8], m![Head % 8], TagMode::Zero)
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(
            slot.view_mut()
                .tile::<m![Seq16], 1, m![Seq16 = 1 #{!} 16, Head]>(step),
        );
}
