//! 4-PE masked statistics pooling (`masked_mean`, `unweighted_mean_std`, and fused ASP
//! attention-weighted mean/std reduction).

use furiosa_opt_std::prelude::*;

use super::super::super::speaker::{Attention, Channels};
use super::*;

pub(super) fn to_vrf_16<S: M>(device: &mut Device, dm: &ChVec<S>) -> ChVrf<S> {
    device
        .sub
        .begin(dm.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .to_vrf()
}

fn dm_binop_16<S: M>(
    device: &mut Device,
    a: &ChVec<S>,
    b: &ChVec<S>,
    op: ClipBinaryOpF32,
) -> ChVec<S> {
    let b_vrf = to_vrf_16(device, b);
    device
        .main
        .begin(a.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(op, &b_vrf)
        .vector_final()
        .commit_trim::<Ch8>()
        .commit()
}

fn load_mask_vrf<T: AxisName>(device: &mut Device, dm: &MaskDm<T>) -> MaskVrf<T> {
    device
        .sub
        .begin(dm.view())
        .fetch::<m![T % ({ Div<T, 8> })], m![1 # 8]>()
        .collect::<m![T % ({ Div<T, 8> })], m![1 # 8]>()
        .to_vrf()
}

fn inter_reduce_16<InS: M, OutS: M>(
    device: &mut Device,
    src: &ChVec<InS>,
    op: InterSliceReduceOpF32,
) -> ChVec<OutS> {
    device
        .main
        .begin(src.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_inter_slice_reduce::<OutS, ChLanes>(op)
        .vector_final()
        .commit_trim::<Ch8>()
        .commit()
}

fn finalize_mean_all<T: AxisName>(
    device: &mut Device,
    mean_all: ChVec<StatAll>,
) -> (Hbm<bf16, m![Channels]>, ChVrf<StatSl<T>>) {
    // SAFETY: all 8 slices in each group hold identical mean values.
    let mean_sl: ChVec<StatSl<T>> = unsafe { mean_all.reshape() };
    let mean_bf16_sl: Dm<bf16, StatSl<T>, m![Channels % 16]> = device
        .main
        .begin(mean_sl.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<Ch8>()
        .commit();
    let mean_bf16_red: Dm<bf16, StatRed, m![Channels % 16]> = unsafe { mean_bf16_sl.reshape() };
    let mean_hbm = mean_bf16_red.to_hbm(&mut device.tdma);
    let mean_vrf = to_vrf_16(device, &mean_sl);
    (mean_hbm, mean_vrf)
}

fn sqrt_bf16_hbm(device: &mut Device, var_clamped: &ChVec<StatRed>) -> Hbm<bf16, m![Channels]> {
    let std_dm: Dm<bf16, StatRed, m![Channels % 16]> = device
        .main
        .begin(var_clamped.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<ChLanes, Ch8>()
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<Ch8>()
        .commit();
    std_dm.to_hbm(&mut device.tdma)
}

fn div_mass_clamp_std<S: M>(
    device: &mut Device,
    wvar: &ChVec<S>,
    mass_all: ChVec<StatAll>,
) -> Hbm<bf16, m![Channels]> {
    let mass_red: ChVec<StatRed> = unsafe { mass_all.reshape() };
    let mass_red_vrf = to_vrf_16(device, &mass_red);
    let var_clamped: ChVec<StatRed> = device
        .main
        .begin(wvar.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, ChLanes>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_div(&mass_red_vrf)
        .vector_widen_concat::<ChLanes, Ch8>()
        .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
        .vector_final()
        .commit_trim::<Ch8>()
        .commit();
    sqrt_bf16_hbm(device, &var_clamped)
}

// ---------------------------------------------------------------------------
// Layer 0 (First Conv) & SE-Res2Net Blocks

fn masked_reduce_dm<T: AxisName>(
    device: &mut Device,
    x_dm: &StatDm<T, bf16>,
    m_vrf: &MaskVrf<T>,
    mean_vrf: Option<&ChVrf<StatSl<T>>>,
) -> ChVec<StatSl<T>> {
    let ve = device
        .main
        .begin(x_dm.view())
        .fetch::<m![Channels % 16 / 8, T % ({ Div<T, 8> })], Ch8>()
        .fetch_cast::<f32>()
        .collect::<m![Channels % 16 / 8, T % ({ Div<T, 8> })], Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Channels % 16 / 8, T % ({ Div<T, 8> }), Channels % 8 / 4], m![Channels % 4]>();
    if let Some(m) = mean_vrf {
        ve.vector_fp_binary(FpBinaryOp::SubF, m)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<ChLanes, Ch8>()
            .vector_final()
            .commit_trim::<Ch8>()
            .commit()
    } else {
        ve.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), m_vrf)
            .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<ChLanes, Ch8>()
            .vector_final()
            .commit_trim::<Ch8>()
            .commit()
    }
}

fn load_stat_tile<R: AxisName, T: AxisName>(
    device: &mut Device,
    x_tiled: &HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]>,
    m_tiled: &HbmV<'_, f32, m![{ Tiles<R, T> }, T, 1 # 8]>,
    at: usize,
) -> (StatDm<T, bf16>, MaskVrf<T>) {
    let x_dm: StatDm<T, bf16> = tile_rt!(x_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
    let m_dm: MaskDm<T> = tile_rt!(m_tiled, at, R, T, 1 # 8).to_dm(&mut device.tdma);
    let m_vrf = load_mask_vrf::<T>(device, &m_dm);
    (x_dm, m_vrf)
}

/// 256-slice single-tile in-DM masked FP32 mean over `[R, 512]`, rounded once to BF16 `[512]`.
pub(super) fn masked_mean<R: AxisName, T: AxisName>(
    device: &mut Device,
    x: &Hbm<bf16, m![R, Channels]>,
    mean_mask: &Hbm<f32, m![R, 1 # 8]>,
) -> Hbm<bf16, m![Channels]> {
    let x_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> = unsafe { x.view().reshape() };
    let m_tiled: HbmV<'_, f32, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { mean_mask.view().reshape() };

    let (x0, m0) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, 0);
    let mut acc = masked_reduce_dm::<T>(device, &x0, &m0, None);
    if const { TilesAxis::<R, T>::SIZE > 1 } {
        for at in 1..TilesAxis::<R, T>::SIZE {
            let (xa, ma) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, at);
            let part = masked_reduce_dm::<T>(device, &xa, &ma, None);
            acc = dm_binop_16(device, &acc, &part, ClipBinaryOpF32::Add);
        }
    }

    let mean_dm: Dm<bf16, StatRed, m![Channels % 16]> = device
        .main
        .begin(acc.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, ChLanes>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<Ch8>()
        .commit();
    mean_dm.to_hbm(&mut device.tdma)
}

/// 256-slice in-DM unweighted masked FP32 mean and centered std (`sqrt(max(E[(x-m)^2], 1e-12))`):
/// single HBM read for Tiny/Mid/Short (`Tiles == 1`, keeping `x_dm` and `m_vrf` live in DM/VRF!).
pub(super) fn unweighted_mean_std<R: AxisName, T: AxisName>(
    device: &mut Device,
    x: &Hbm<bf16, m![R, Channels]>,
    mean_mask: &Hbm<f32, m![R, 1 # 8]>,
) -> (Hbm<bf16, m![Channels]>, Hbm<bf16, m![Channels]>) {
    let x_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> = unsafe { x.view().reshape() };
    let m_tiled: HbmV<'_, f32, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { mean_mask.view().reshape() };

    let (mean_hbm, var_acc) = if const { TilesAxis::<R, T>::SIZE == 1 } {
        let (x_dm, m_vrf) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, 0);
        let acc = masked_reduce_dm::<T>(device, &x_dm, &m_vrf, None);
        let mean_all =
            inter_reduce_16::<StatSl<T>, StatAll>(device, &acc, InterSliceReduceOpF32::Add);
        let (mean_hbm, mean_vrf) = finalize_mean_all::<T>(device, mean_all);
        let var_acc = masked_reduce_dm::<T>(device, &x_dm, &m_vrf, Some(&mean_vrf));
        (mean_hbm, var_acc)
    } else {
        let (x0, m0) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, 0);
        let mut acc = masked_reduce_dm::<T>(device, &x0, &m0, None);
        for at in 1..TilesAxis::<R, T>::SIZE {
            let (xa, ma) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, at);
            let part = masked_reduce_dm::<T>(device, &xa, &ma, None);
            acc = dm_binop_16(device, &acc, &part, ClipBinaryOpF32::Add);
        }
        let mean_all =
            inter_reduce_16::<StatSl<T>, StatAll>(device, &acc, InterSliceReduceOpF32::Add);
        let (mean_hbm, mean_vrf) = finalize_mean_all::<T>(device, mean_all);
        let (x0, m0) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, 0);
        let mut var_acc = masked_reduce_dm::<T>(device, &x0, &m0, Some(&mean_vrf));
        for at in 1..TilesAxis::<R, T>::SIZE {
            let (xa, ma) = load_stat_tile::<R, T>(device, &x_tiled, &m_tiled, at);
            let part = masked_reduce_dm::<T>(device, &xa, &ma, Some(&mean_vrf));
            var_acc = dm_binop_16(device, &var_acc, &part, ClipBinaryOpF32::Add);
        }
        (mean_hbm, var_acc)
    };

    let var_clamped: ChVec<StatRed> = device
        .main
        .begin(var_acc.view())
        .fetch::<ChLanes, Ch8>()
        .collect::<ChLanes, Ch8>()
        .vector_init()
        .vector_inter_slice_reduce::<StatRed, ChLanes>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, 1e-12_f32)
        .vector_final()
        .commit_trim::<Ch8>()
        .commit();
    (mean_hbm, sqrt_bf16_hbm(device, &var_clamped))
}

fn project_scores_dm<T: AxisName>(
    device: &mut Device,
    a_dm: &Dm<bf16, StatSl<T>, m![T % ({ Div<T, 8> }), Attention]>,
    sm_vrf: &MaskVrf<T>,
    w_trf: &Trf<bf16, StatSl<T>, Ch8, m![Channels % 16 / 8, Attention / 16, Attention % 16 # 16]>,
    bias_vrf: &ChVrf<StatSl<T>>,
) -> StatDm<T, f32> {
    device
        .main
        .begin(a_dm.view())
        .fetch::<m![T % ({ Div<T, 8> }), Channels % 16 / 8, Attention / 16], m![Attention % 16]>()
        .collect::<m![T % ({ Div<T, 8> }), Channels % 16 / 8, Attention / 16], m![Attention % 16 # 16]>()
        .contract_outer::<
            m![T % ({ Div<T, 8> }), Channels % 16 / 8, Attention / 16],
            m![Attention % 16 # 16],
            _,
            _,
            _,
        >(w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![T % ({ Div<T, 8> }), Channels % 16 / 8]>()
        .contract_lane::<m![T % ({ Div<T, 8> }), Channels % 16 / 8], Ch8>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % ({ Div<T, 8> }), Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, sm_vrf)
        .vector_widen_concat::<m![T % ({ Div<T, 8> }), Channels % 16 / 8], Ch8>()
        .vector_clip(ClipBinaryOpF32::Add, bias_vrf)
        .vector_final()
        .commit_trim::<Ch8>()
        .commit()
}

fn exp_masked_dm<T: AxisName>(
    device: &mut Device,
    s_dm: &StatDm<T, f32>,
    max_vrf: &ChVrf<StatSl<T>>,
    lm_vrf: &MaskVrf<T>,
) -> StatDm<T, f32> {
    device
        .main
        .begin(s_dm.view())
        .fetch::<m![T % ({ Div<T, 8> }), Channels % 16 / 8], Ch8>()
        .collect::<m![T % ({ Div<T, 8> }), Channels % 16 / 8], Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % ({ Div<T, 8> }), Channels % 16 / 4], m![Channels % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), lm_vrf)
        .vector_widen_concat::<m![T % ({ Div<T, 8> }), Channels % 16 / 8], Ch8>()
        .vector_final()
        .commit_trim::<Ch8>()
        .commit()
}

fn intra_reduce_f32_tile<T: AxisName>(
    device: &mut Device,
    src: &StatDm<T, f32>,
    op: IntraSliceReduceOpF32,
) -> ChVec<StatSl<T>> {
    device
        .main
        .begin(src.view())
        .fetch::<m![Channels % 16 / 8, T % ({ Div<T, 8> })], Ch8>()
        .collect::<m![Channels % 16 / 8, T % ({ Div<T, 8> })], Ch8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Channels % 16 / 8, T % ({ Div<T, 8> }), Channels % 8 / 4],
            m![Channels % 4],
        >()
        .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(op)
        .vector_widen_concat::<ChLanes, Ch8>()
        .vector_final()
        .commit_trim::<Ch8>()
        .commit()
}

fn dm_sum_weighted<T: AxisName, const RW_STAT: usize>(
    device: &mut Device,
    w_dm: &StatDm<T, f32>,
    x_dm: &StatDm<T, bf16>,
    mean_vrf: Option<&ChVrf<StatSl<T>>>,
) -> ChVec<StatSl<T>> {
    type RwS<T> = Div<T, 8>;
    let mut acc: ChVec<StatSl<T>> = DmTensor::new();
    #[unroll]
    for sub in 0..(RW_STAT / 32) {
        let w_vrf: Vrf<f32, StatSl<T>, m![T % 32, Channels % 16]> = device
            .sub
            .begin(w_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                T % 32,
                Channels % 16
            ]>(sub))
            .fetch::<m![T % 32, Channels % 16 / 8], Ch8>()
            .collect::<m![T % 32, Channels % 16 / 8], Ch8>()
            .to_vrf();
        let ve = device
            .main
            .begin(x_dm.view().tile::<m![T % ({ RwS<T> }) / 32], 1, m![
                T % ({ RwS<T> }) / 32 = 1 # ({ Div<T, 256> }),
                T % 32,
                Channels % 16
            ]>(sub))
            .fetch::<m![Channels % 16 / 8, T % 32], Ch8>()
            .fetch_cast::<f32>()
            .collect::<m![Channels % 16 / 8, T % 32], Ch8>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 8, T % 32, Channels % 8 / 4], m![Channels % 4]>();
        let part: ChVec<StatSl<T>> = if let Some(m) = mean_vrf {
            ve.vector_fp_binary(FpBinaryOp::SubF, m)
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
                .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<ChLanes, Ch8>()
                .vector_final()
                .commit_trim::<Ch8>()
                .commit()
        } else {
            ve.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_intra_slice_reduce::<T, m![Channels % 16 / 4], m![Channels % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_concat::<ChLanes, Ch8>()
                .vector_final()
                .commit_trim::<Ch8>()
                .commit()
        };
        acc = if sub == 0 {
            part
        } else {
            dm_binop_16(device, &acc, &part, ClipBinaryOpF32::Add)
        };
    }
    acc
}

/// Fused zero-HBM-roundtrip ASP score projection (`[R, 128] -> StatSl DM`) + overflow-safe softmax
/// + exact centered weighted mean & std (`[512]` BF16 each).
/// For `TinyPe4`, `MidPe4`, and `ShortPe4` (`Tiles == 1`), `scores` NEVER touches HBM, `Exp` runs
/// ONCE, and `agg[k]` is loaded ONCE!
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_asp_scores_and_stats<R: AxisName, T: AxisName, const RW_STAT: usize>(
    device: &mut Device,
    weight: &Hbm<bf16, m![Channels / 16, Channels % 16, Attention]>,
    bias: &Hbm<f32, m![Channels]>,
    attn_hidden: &Hbm<bf16, m![R, Attention]>,
    x: &Hbm<bf16, m![R, Channels]>,
    score_mask: &Hbm<f32, m![R, 1 # 8]>,
    live_mask: &Hbm<f32, m![R, 1 # 8]>,
) -> (Hbm<bf16, m![Channels]>, Hbm<bf16, m![Channels]>) {
    const { assert!(RW_STAT == T::SIZE / 8 && RW_STAT.is_multiple_of(32)) }
    type RwS<T> = Div<T, 8>;

    let bias_dm: ChVec<StatSl<T>> = bias.to_dm(&mut device.tdma);
    let bias_vrf = to_vrf_16(device, &bias_dm);
    let w_dm: Dm<bf16, StatSl<T>, m![Channels % 16, Attention]> = weight.to_dm(&mut device.tdma);
    let w_trf: Trf<
        bf16,
        StatSl<T>,
        Ch8,
        m![Channels % 16 / 8, Attention / 16, Attention % 16 # 16],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![Channels % 8, Channels % 16 / 8, Attention / 16], m![Attention % 16]>()
        .collect::<m![Channels % 8, Channels % 16 / 8, Attention / 16], m![Attention % 16 # 16]>()
        .to_trf();
    drop(w_dm);

    let a_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Attention]> =
        unsafe { attn_hidden.view().reshape() };
    let sm_tiled: HbmV<'_, f32, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { score_mask.view().reshape() };
    let lm_tiled: HbmV<'_, f32, m![{ Tiles<R, T> }, T, 1 # 8]> =
        unsafe { live_mask.view().reshape() };
    let x_tiled: HbmV<'_, bf16, m![{ Tiles<R, T> }, T, Channels]> = unsafe { x.view().reshape() };

    let div_wx_mean = |device: &mut Device, wx: &ChVec<StatSl<T>>, mass_all: &ChVec<StatAll>| {
        let mass_all_vrf = to_vrf_16(device, mass_all);
        let mean_all: ChVec<StatAll> = device
            .main
            .begin(wx.view())
            .fetch::<ChLanes, Ch8>()
            .collect::<ChLanes, Ch8>()
            .vector_init()
            .vector_inter_slice_reduce::<StatAll, ChLanes>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Channels % 16 / 4], m![Channels % 4]>()
            .vector_fp_div(&mass_all_vrf)
            .vector_widen_concat::<ChLanes, Ch8>()
            .vector_final()
            .commit_trim::<Ch8>()
            .commit();
        finalize_mean_all::<T>(device, mean_all)
    };

    if const { TilesAxis::<R, T>::SIZE == 1 } {
        let a_dm: Dm<bf16, StatSl<T>, m![T % ({ RwS<T> }), Attention]> =
            tile_rt!(a_tiled, 0, R, T, Attention).to_dm(&mut device.tdma);
        let sm_dm: MaskDm<T> = tile_rt!(sm_tiled, 0, R, T, 1 # 8).to_dm(&mut device.tdma);
        let sm_vrf = load_mask_vrf::<T>(device, &sm_dm);
        let s_dm = project_scores_dm::<T>(device, &a_dm, &sm_vrf, &w_trf, &bias_vrf);
        drop(a_dm);
        drop(sm_dm);

        let max_local = intra_reduce_f32_tile::<T>(device, &s_dm, IntraSliceReduceOpF32::Max);
        let max_all =
            inter_reduce_16::<StatSl<T>, StatAll>(device, &max_local, InterSliceReduceOpF32::Max);
        let max_sl: ChVec<StatSl<T>> = unsafe { max_all.reshape() };
        let max_vrf = to_vrf_16(device, &max_sl);

        let lm_dm: MaskDm<T> = tile_rt!(lm_tiled, 0, R, T, 1 # 8).to_dm(&mut device.tdma);
        let lm_vrf = load_mask_vrf::<T>(device, &lm_dm);
        let w_dm = exp_masked_dm::<T>(device, &s_dm, &max_vrf, &lm_vrf);
        drop(s_dm);
        drop(lm_dm);

        let mass_local = intra_reduce_f32_tile::<T>(device, &w_dm, IntraSliceReduceOpF32::Add);
        let mass_all =
            inter_reduce_16::<StatSl<T>, StatAll>(device, &mass_local, InterSliceReduceOpF32::Add);

        let x_dm: StatDm<T, bf16> = tile_rt!(x_tiled, 0, R, T, Channels).to_dm(&mut device.tdma);
        let wx_local = dm_sum_weighted::<T, RW_STAT>(device, &w_dm, &x_dm, None);
        let (mean_hbm, mean_vrf) = div_wx_mean(device, &wx_local, &mass_all);
        let wvar_local = dm_sum_weighted::<T, RW_STAT>(device, &w_dm, &x_dm, Some(&mean_vrf));
        drop(w_dm);
        drop(x_dm);
        return (mean_hbm, div_mass_clamp_std(device, &wvar_local, mass_all));
    }

    // Multi-tile path (`LongPe4`, `Tiles == 2`): project scores into HBM once, then 2-pass stats.
    let mut scores_tiled: Hbm<f32, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();
    let mut max_acc: ChVec<StatSl<T>> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let a_dm: Dm<bf16, StatSl<T>, m![T % ({ RwS<T> }), Attention]> =
            tile_rt!(a_tiled, at, R, T, Attention).to_dm(&mut device.tdma);
        let sm_dm: MaskDm<T> = tile_rt!(sm_tiled, at, R, T, 1 # 8).to_dm(&mut device.tdma);
        let sm_vrf = load_mask_vrf::<T>(device, &sm_dm);
        let s_dm = project_scores_dm::<T>(device, &a_dm, &sm_vrf, &w_trf, &bias_vrf);
        s_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut scores_tiled.view_mut(), at, R, T, Channels),
        );
        let m_part = intra_reduce_f32_tile::<T>(device, &s_dm, IntraSliceReduceOpF32::Max);
        max_acc = if at == 0 {
            m_part
        } else {
            dm_binop_16(device, &max_acc, &m_part, ClipBinaryOpF32::Max)
        };
    }

    let max_all =
        inter_reduce_16::<StatSl<T>, StatAll>(device, &max_acc, InterSliceReduceOpF32::Max);
    let max_sl: ChVec<StatSl<T>> = unsafe { max_all.reshape() };
    let max_vrf = to_vrf_16(device, &max_sl);

    let mut weights_tiled: Hbm<f32, m![{ Tiles<R, T> }, T, Channels]> = HbmTensor::new();
    let mut mass_acc: ChVec<StatSl<T>> = DmTensor::new();
    let mut wx_acc: ChVec<StatSl<T>> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let s_dm: StatDm<T, f32> = scores_tiled
            .view()
            .tile::<m![{ Tiles<R, T> }], 1, m![{ Tiles<R, T> } = 1 # ({ Tiles<R, T> }), T, Channels]>(at)
            .to_dm(&mut device.tdma);
        let lm_dm: MaskDm<T> = tile_rt!(lm_tiled, at, R, T, 1 # 8).to_dm(&mut device.tdma);
        let lm_vrf = load_mask_vrf::<T>(device, &lm_dm);
        let w_dm = exp_masked_dm::<T>(device, &s_dm, &max_vrf, &lm_vrf);
        w_dm.view().to_hbm_view(
            &mut device.tdma,
            tile_rt!(mut weights_tiled.view_mut(), at, R, T, Channels),
        );
        let mp = intra_reduce_f32_tile::<T>(device, &w_dm, IntraSliceReduceOpF32::Add);
        let x_dm: StatDm<T, bf16> = tile_rt!(x_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
        let wp = dm_sum_weighted::<T, RW_STAT>(device, &w_dm, &x_dm, None);
        mass_acc = if at == 0 {
            mp
        } else {
            dm_binop_16(device, &mass_acc, &mp, ClipBinaryOpF32::Add)
        };
        wx_acc = if at == 0 {
            wp
        } else {
            dm_binop_16(device, &wx_acc, &wp, ClipBinaryOpF32::Add)
        };
    }
    drop(scores_tiled);

    let mass_all =
        inter_reduce_16::<StatSl<T>, StatAll>(device, &mass_acc, InterSliceReduceOpF32::Add);
    let (mean_hbm, mean_vrf) = div_wx_mean(device, &wx_acc, &mass_all);

    let mut wvar_acc: ChVec<StatSl<T>> = DmTensor::new();
    for at in 0..TilesAxis::<R, T>::SIZE {
        let w_dm: StatDm<T, f32> = weights_tiled
            .view()
            .tile::<m![{ Tiles<R, T> }], 1, m![{ Tiles<R, T> } = 1 # ({ Tiles<R, T> }), T, Channels]>(at)
            .to_dm(&mut device.tdma);
        let x_dm: StatDm<T, bf16> = tile_rt!(x_tiled, at, R, T, Channels).to_dm(&mut device.tdma);
        let vp = dm_sum_weighted::<T, RW_STAT>(device, &w_dm, &x_dm, Some(&mean_vrf));
        wvar_acc = if at == 0 {
            vp
        } else {
            dm_binop_16(device, &wvar_acc, &vp, ClipBinaryOpF32::Add)
        };
    }
    (mean_hbm, div_mass_clamp_std(device, &wvar_acc, mass_all))
}
