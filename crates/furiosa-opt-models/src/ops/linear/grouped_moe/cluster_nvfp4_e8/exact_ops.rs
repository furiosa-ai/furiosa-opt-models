//! Clamped SwiGLU activation, BF16 down-projection, and prefix scatter helpers for [`ClusterE8`].

use furiosa_opt_std::prelude::*;

use super::{
    ActDm, C, ContribBf16Dm, DHeld, DRed, DownF8, E8, Fh512, I2, Out, Own, Pr, Sb2, Sb4,
    ScalarDRedVrf, ScalarRedVrf, SlotTableBf16, SumsDm,
};

const SWIGLU_CLAMP_LIMIT: f32 = 10.0;
const ACT_FP8_SCALE: f32 = 4.0;

pub(super) fn activate_clamped<R: AxisName, Chips: M>(
    device: &mut Device,
    sums: &SumsDm<R, Chips>,
    silu: &mut SumsDm<R, Chips>,
    act: &mut ActDm<R, Chips>,
    gate_scale: &ScalarRedVrf<R, Chips>,
    up_scale: &ScalarRedVrf<R, Chips>,
    quarters: usize,
) {
    let mut g_clamped: SumsDm<R, Chips> = DmTensor::new();
    device
        .main
        .begin(
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
        )
        .fetch::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_clip(ClipBinaryOpF32::Min, SWIGLU_CLAMP_LIMIT)
        .vector_final()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            g_clamped
                .view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fh512 % 32]>(0),
            quarters,
        );
    device
        .main
        .begin(
            g_clamped
                .view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
        )
        .fetch::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_final()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            silu.view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fh512 % 32]>(0),
            quarters,
        );
    device
        .main
        .begin(
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(1),
        )
        .fetch::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -SWIGLU_CLAMP_LIMIT)
        .vector_clip(ClipBinaryOpF32::Min, SWIGLU_CLAMP_LIMIT)
        .vector_final()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            g_clamped
                .view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fh512 % 32]>(1),
            quarters,
        );
    device
        .main
        .begin_interleaved::<I2, _, _, _, _, _>(
            silu.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
            g_clamped
                .view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(1),
        )
        .fetch::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I2, m![R / 32, R % 8, Fh512 % 32 / 8]>()
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), ACT_FP8_SCALE)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
        .vector_final()
        .cast::<f8e4m3, m![Fh512 % 8 # 32]>()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(act.view_mut(), quarters);
    drop(g_clamped);
}

pub(super) fn down_bf16<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &DownF8<Chips>,
    dheld: &DHeld<R, Chips>,
    down_scale: &ScalarDRedVrf<R, Chips>,
    dst: &mut ContribBf16Dm<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(w.view())
        .fetch::<m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, Out % 2], m![Fh512 % 32]>()
        .collect::<m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, Out % 2], m![Fh512 % 32]>()
        .contract_outer::<
            m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, R / 8 % 4],
            m![Out % 2, Fh512 % 32],
            _,
            _,
            _,
        >(dheld)
        .contract_packet::<m![Out % 2]>()
        .contract_time::<m![R / 32, Out / 256, Out % 256 / 2, R / 8 % 4]>()
        .contract_lane::<
            m![R / 32, Out / 256, Out % 256 / 2, R / 8 % 4, Out % 2],
            m![R % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<DRed<R>, m![R / 32, Out % 256]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, Out % 256, R % 8 / 4], m![R % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), down_scale)
        .vector_widen_concat::<m![R / 32, Out % 256], m![R % 8]>()
        .vector_final()
        .cast::<bf16, m![R % 8 # 16]>()
        .transpose::<m![R / 32, Out % 256 / 4, R % 8], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit_prefix::<m![R / 32], _, _>(dst.view_mut(), quarters);
}

pub(super) fn scatter_bf16<R: AxisName, S: AxisName, Chips: M + 'static>(
    device: &mut Device,
    out: &ContribBf16Dm<R, Chips>,
    slots: &mut SlotTableBf16<S, Chips>,
    scatter_grp: &HbmTensor<i32, Chips, m![R / 64, E8, R % 64]>,
    blocks64: usize,
) {
    let out_b: DmTensorView<
        '_,
        bf16,
        Chips,
        C,
        DRed<R>,
        m![R / 64, R % 64 / 32, R % 8, Out % 256],
    > = unsafe { out.view().reshape() };
    // Power-of-2 single-shot prefix scatter avoids per-64-row ClusterSync stalls on hardware scatter.
    if blocks64 <= 1 {
        let off: HbmTensor<i32, Chips, m![E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), E8, R % 64]>(0)
                .alias()
        };
        let dm = out_b
            .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), R % 64 / 32, R % 8, Out % 256]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![E8, R % 64]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else if blocks64 <= 2 {
        let off: HbmTensor<i32, Chips, m![Sb2, E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 128, Sb2, E8, R % 64]>()
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), Sb2, E8, R % 64]>(0)
                .alias()
        };
        let dm = unsafe {
            out_b
                .reshape::<Chips, C, DRed<R>, m![R / 128, Sb2, R % 64 / 32, R % 8, Out % 256]>()
                .tile::<
                    m![R / 128],
                    1,
                    m![R / 128 = 1 # (R / 128), Sb2, R % 64 / 32, R % 8, Out % 256],
                >(0)
        };
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sb2, E8, R % 64]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else if blocks64 <= 4 {
        let off: HbmTensor<i32, Chips, m![Sb4, E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 256, Sb4, E8, R % 64]>()
                .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), Sb4, E8, R % 64]>(0)
                .alias()
        };
        let dm = unsafe {
            out_b
                .reshape::<Chips, C, DRed<R>, m![R / 256, Sb4, R % 64 / 32, R % 8, Out % 256]>()
                .tile::<
                    m![R / 256],
                    1,
                    m![R / 256 = 1 # (R / 256), Sb4, R % 64 / 32, R % 8, Out % 256],
                >(0)
        };
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sb4, E8, R % 64]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else {
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![R / 64, E8, R % 64]>(scatter_grp.view())
            .from_dm_view(&mut device.tdma, out_b);
    }
}
