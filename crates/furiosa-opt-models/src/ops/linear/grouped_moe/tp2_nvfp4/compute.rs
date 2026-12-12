//! Gate/up contraction, clamped SwiGLU activation, down projection, and BF16 slot scatter.

use furiosa_opt_std::prelude::*;

use crate::ops::pointwise::cast::Finite;

use super::{
    ActDm, AllW, B2048, C, ContribDm, Cs8, DHeld, DSl, E4, Fw, GuVrf, Held, I2, K16, Kq, L8, Out,
    Own, P3w, P4w, PairSlotTableBf16, Pr, Red8, RedDown, ScalarVrf, Sl8, Sq2, Sq4, Sq8, SumsDm,
    Y512,
};

pub(super) fn load_pair_const<R: AxisName, Chips: M, const ROW: usize>(
    device: &mut Device,
    codes: &Cs8<Chips>,
) -> GuVrf<R, Chips> {
    let v: DmTensorView<'_, f32, Chips, C, Red8<R>, m![P4w, Y512, Pr # 8]> = unsafe {
        codes
            .view()
            .reinterpret::<f32, m![P4w, Y512, L8]>()
            .reshape()
    };
    let v = v
        .tile::<m![P4w], 1, m![P4w = 1 # 4, Y512, Pr # 8]>(3)
        .tile::<m![Y512], 1, m![P4w = 1 # 4, Y512 = 1 # 512, Pr # 8]>(ROW);
    device
        .sub
        .begin(v)
        .fetch::<m![1], m![Pr # 8]>()
        .collect::<m![1], m![Pr # 8]>()
        .to_vrf()
}

pub(super) fn load_scalar_const<R: AxisName, Chips: M, const ROW: usize>(
    device: &mut Device,
    codes: &Cs8<Chips>,
) -> ScalarVrf<R, Chips> {
    let v: DmTensorView<'_, f32, Chips, C, Red8<R>, m![P4w, Y512, 1 # 8]> = unsafe {
        codes
            .view()
            .reinterpret::<f32, m![P4w, Y512, L8]>()
            .reshape()
    };
    let v = v
        .tile::<m![P4w], 1, m![P4w = 1 # 4, Y512, 1 # 8]>(3)
        .tile::<m![Y512], 1, m![P4w = 1 # 4, Y512 = 1 # 512, 1 # 8]>(ROW);
    device
        .sub
        .begin(v)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

pub(super) fn gateup_all<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &AllW<Chips>,
    held: &Held<R, Chips>,
    upper: &GuVrf<R, Chips>,
    lower: &GuVrf<R, Chips>,
    sums: &mut SumsDm<R, Chips>,
    quarters: usize,
) {
    let w: DmTensorView<'_, f8e4m3, Chips, C, Sl8, m![Pr # 3, Fw / 64, Fw / 16 % 2, Fw % 16, Kq]> = unsafe {
        w.view()
            .tile::<m![P3w], 2, m![P3w = 2 # 3, B2048, K16]>(0)
            .reshape()
    };
    device
        .main
        .begin(w)
        .fetch::<m![R / 32, Pr, Fw / 64, Fw / 16 % 2, Fw % 16, Kq / 32], m![Kq % 32]>()
        .collect::<m![R / 32, Pr, Fw / 64, Fw / 16 % 2, Fw % 16, Kq / 32], m![Kq % 32]>()
        .contract_outer::<
            m![R / 32, Pr, Fw / 64, Fw / 16 % 2, Fw % 16, R / 8 % 4],
            m![Kq],
            _,
            _,
            _,
        >(held)
        .contract_packet::<m![1]>()
        .contract_time::<m![R / 32, Pr, Fw / 64, Fw / 16 % 2, Fw % 16, R / 8 % 4]>()
        .contract_lane::<m![R / 32, Pr, Fw / 64, Fw / 16 % 2, Fw % 16, R / 8 % 4], m![R % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<Red8<R>, m![R / 32, Pr, Fw / 16 % 2, Fw % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, lower)
        .vector_clip(ClipBinaryOpF32::Min, upper)
        .vector_final()
        .transpose::<m![R / 32, Pr, Fw % 32 / 2, R % 8], m![Fw % 2 # 8]>()
        .commit_trim::<m![Fw % 2]>()
        .commit_prefix::<m![R / 32], _, _>(sums.view_mut(), quarters);
}

pub(super) fn activate<R: AxisName, Chips: M>(
    device: &mut Device,
    sums: &SumsDm<R, Chips>,
    silu: &mut SumsDm<R, Chips>,
    act: &mut ActDm<R, Chips>,
    gate_scale: &ScalarVrf<R, Chips>,
    down_up_scale: &ScalarVrf<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fw % 32]>(0),
        )
        .fetch::<m![R / 32, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .collect::<m![R / 32, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fw % 32 / 4], m![Fw % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_widen_concat::<m![R / 32, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .vector_final()
        .commit_trim::<m![Fw % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            silu.view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fw % 32]>(0),
            quarters,
        );
    // Placing `I2` outside `R % 8, Fw % 32 / 8` avoids `WriteCache(1)` RAW stalls.
    device
        .main
        .begin_interleaved::<I2, _, _, _, _, _>(
            silu.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fw % 32]>(0),
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fw % 32]>(1),
        )
        .fetch::<m![R / 32, I2, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .collect::<m![R / 32, I2, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I2, m![R / 32, R % 8, Fw % 32 / 8]>()
        .vector_narrow_split::<m![R / 32, R % 8, Fw % 32 / 4], m![Fw % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), down_up_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fw % 32 / 8], m![Fw % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![Fw % 8 # 32]>()
        .commit_trim::<m![Fw % 8]>()
        .commit_prefix::<m![R / 32], _, _>(act.view_mut(), quarters);
}

pub(super) fn down_hold<R: AxisName, Chips: M>(
    device: &mut Device,
    act: &ActDm<R, Chips>,
    quarters: usize,
) -> DHeld<R, Chips> {
    device
        .sub
        .begin(act.view())
        .fetch::<m![R % 8, R / 32], m![Fw % 32]>()
        .switch::<DSl, m![R % 8, R / 32, Fw / 32 % 2, R / 8 % 4]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 16,
        })
        .collect::<m![R % 8, R / 32, Fw / 32 % 2, R / 8 % 4], m![Fw % 32]>()
        .to_trf_prefix::<m![R / 32], _, _>(quarters)
}

pub(super) fn down_all<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &AllW<Chips>,
    dheld: &DHeld<R, Chips>,
    out: &mut ContribDm<R, Chips>,
    quarters: usize,
) {
    let w: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        C,
        DSl,
        m![P3w = 1 # 3, Out / 2, Out % 2, Fw / 32 % 2, Fw % 32],
    > = unsafe {
        w.view()
            .tile::<m![P3w], 1, m![P3w = 1 # 3, B2048, K16]>(2)
            .reshape()
    };
    device
        .main
        .begin(w)
        .fetch::<m![R / 32, Out / 128, Out % 128 / 2, Fw / 32 % 2, Out % 2], m![Fw % 32]>()
        .collect::<m![R / 32, Out / 128, Out % 128 / 2, Fw / 32 % 2, Out % 2], m![Fw % 32]>()
        .contract_outer::<
            m![R / 32, Out / 128, Out % 128 / 2, Fw / 32 % 2, R / 8 % 4],
            m![Out % 2, Fw % 32],
            _,
            _,
            _,
        >(dheld)
        .contract_packet::<m![Out % 2]>()
        .contract_time::<m![R / 32, Out / 128, Out % 128 / 2, R / 8 % 4]>()
        .contract_lane::<m![R / 32, Out / 128, Out % 128 / 2, R / 8 % 4, Out % 2], m![R % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<RedDown<R>, m![R / 32, Out % 128]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, Out % 128, R % 8 / 4], m![R % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0.001953125f32)
        .vector_widen_concat::<m![R / 32, Out % 128], m![R % 8]>()
        .vector_final()
        .cast::<bf16, m![R % 8 # 16]>()
        .transpose::<m![R / 32, Out % 128 / 4, R % 8], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit_prefix::<m![R / 32], _, _>(out.view_mut(), quarters);
}

pub(super) fn scatter_bf16<R: AxisName, S: AxisName, Chips: M + 'static>(
    device: &mut Device,
    out: &ContribDm<R, Chips>,
    slots: &mut PairSlotTableBf16<S, Chips>,
    scatter_grp: &HbmTensor<i32, Chips, m![R / 32, E4, R % 32]>,
    quarters: usize,
) {
    // Power-of-2 prefix scatter preserves 256-B scatter atoms without loop-carried ClusterSync.
    if quarters <= 1 {
        let off: HbmTensor<i32, Chips, m![E4, R % 32]> = unsafe {
            scatter_grp
                .view()
                .tile::<m![R / 32], 1, m![R / 32 = 1 # (R / 32), E4, R % 32]>(0)
                .alias()
        };
        let dm = out
            .view()
            .tile::<m![R / 32], 1, m![R / 32 = 1 # (R / 32), R % 8, Out % 128]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![E4, R % 32]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else if quarters <= 2 {
        let off: HbmTensor<i32, Chips, m![Sq2, E4, R % 32]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 64, Sq2, E4, R % 32]>()
                .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), Sq2, E4, R % 32]>(0)
                .alias()
        };
        let dm = unsafe {
            out.view()
                .reshape::<Chips, C, RedDown<R>, m![R / 64, Sq2, R % 8, Out % 128]>()
        }
        .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), Sq2, R % 8, Out % 128]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sq2, E4, R % 32]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else if quarters <= 4 {
        let off: HbmTensor<i32, Chips, m![Sq4, E4, R % 32]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 128, Sq4, E4, R % 32]>()
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), Sq4, E4, R % 32]>(0)
                .alias()
        };
        let dm = unsafe {
            out.view()
                .reshape::<Chips, C, RedDown<R>, m![R / 128, Sq4, R % 8, Out % 128]>()
        }
        .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), Sq4, R % 8, Out % 128]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sq4, E4, R % 32]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else if quarters <= 8 {
        let off: HbmTensor<i32, Chips, m![Sq8, E4, R % 32]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 256, Sq8, E4, R % 32]>()
                .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), Sq8, E4, R % 32]>(0)
                .alias()
        };
        let dm = unsafe {
            out.view()
                .reshape::<Chips, C, RedDown<R>, m![R / 256, Sq8, R % 8, Out % 128]>()
        }
        .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), Sq8, R % 8, Out % 128]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sq8, E4, R % 32]>(off.view())
            .from_dm_view(&mut device.tdma, dm);
    } else {
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![R / 32, E4, R % 32]>(scatter_grp.view())
            .from_dm_view(&mut device.tdma, out.view());
    }
}
