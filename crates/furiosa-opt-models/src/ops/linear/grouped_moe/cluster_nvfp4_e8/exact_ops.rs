//! Clamped SwiGLU activation, BF16 down-projection, and prefix scatter helpers for [`ClusterE8`].

use furiosa_opt_std::prelude::*;

use super::{
    ActDm, C, ContribFp8Dm, DHeld, DRed, DispatchPlanE8, DownF8, E8, Fh512, GroupsPlus1, I2,
    LayerGroups, Out, Own, Pr, Sb2, Sb4, ScalarDRedVrf, SlotTableFp8, SumsDm,
};
use crate::ops::pointwise::cast::Finite;

pub(super) const SWIGLU_CLAMP_LIMIT: f32 = 10.0;

pub(super) fn activate_clamped<R: AxisName, Chips: M>(
    device: &mut Device,
    sums: &SumsDm<R, Chips>,
    silu: &mut SumsDm<R, Chips>,
    act: &mut ActDm<R, Chips>,
    act_scale: f32,
    quarters: usize,
) {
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
        .begin_interleaved::<I2, _, _, _, _, _>(
            silu.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(1),
        )
        .fetch::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I2, m![R / 32, R % 8, Fh512 % 32 / 8]>()
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
        .vector_final()
        .cast::<f8e4m3, m![Fh512 % 8 # 32]>()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(act.view_mut(), quarters);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn down_fp8<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &DownF8<Chips>,
    dheld: &DHeld<R, Chips>,
    down_scale: &ScalarDRedVrf<R, Chips>,
    slot_scale: f32,
    dst: &mut ContribFp8Dm<R, Chips>,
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), slot_scale)
        .vector_widen_concat::<m![R / 32, Out % 256], m![R % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![R % 8 # 32]>()
        .transpose::<m![R / 32, Out % 256 / 8, R % 8], m![Out % 8 # 32]>()
        .commit_trim::<m![Out % 8]>()
        .commit_prefix::<m![R / 32], _, _>(dst.view_mut(), quarters);
}

pub(super) fn scatter_fp8<R: AxisName, S: AxisName, Chips: M + 'static>(
    device: &mut Device,
    out: &ContribFp8Dm<R, Chips>,
    slots: &mut SlotTableFp8<S, Chips>,
    scatter_grp: &HbmTensor<i32, Chips, m![R / 64, E8, R % 64]>,
    blocks64: usize,
) {
    let out_b: DmTensorView<
        '_,
        f8e4m3,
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

#[inline(always)]
pub(super) fn plan_gu<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> HbmTensor<i32, Chips, m![E8]> {
    unsafe {
        plan.gu_offsets
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
            .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
            .alias()
    }
}

#[inline(always)]
pub(super) fn plan_dn<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> HbmTensor<i32, Chips, m![E8]> {
    unsafe {
        plan.dn_offsets
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
            .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
            .alias()
    }
}

#[inline(always)]
pub(super) fn plan_gather<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> HbmTensor<i32, Chips, m![E8, MaxRows]> {
    unsafe {
        plan.gather_offsets
            .view()
            .tile::<
                m![Layers],
                1,
                m![Layers = 1 # Layers, { Symbol<GroupsPlus1<MaxGroups>> }, E8, MaxRows],
            >(layer)
            .tile::<
                m![{ Symbol<GroupsPlus1<MaxGroups>> }],
                1,
                m![
                    Layers = 1 # Layers,
                    { Symbol<GroupsPlus1<MaxGroups>> } = 1 # ({ Symbol<GroupsPlus1<MaxGroups>> }),
                    E8,
                    MaxRows
                ],
            >(g)
            .alias()
    }
}

#[inline(always)]
pub(super) fn plan_scatter<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> HbmTensor<i32, Chips, m![MaxRows / 64, E8, MaxRows % 64]> {
    unsafe {
        plan.scatter_offsets
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64]>(layer)
            .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, MaxRows / 64, E8, MaxRows % 64]>(g)
            .alias()
    }
}

#[inline(always)]
pub(super) fn plan_lens<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> HbmTensor<i32, Chips, m![E8]> {
    unsafe {
        plan.row_lens
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
            .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
            .alias()
    }
}

#[inline(always)]
pub(super) fn plan_q<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> usize {
    let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
        plan.group_quarters
            .view()
            .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
            .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                    # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                E8
            ]>(layer * MaxGroups::SIZE + g)
            .alias()
    };
    t.extent::<m![MaxRows / 32]>()
}

#[inline(always)]
pub(super) fn plan_b<Layers: AxisName, MaxGroups: AxisName, MaxRows: AxisName, Chips: M>(
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    layer: usize,
    g: usize,
) -> usize {
    let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
        plan.group_blocks
            .view()
            .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
            .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                    # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                E8
            ]>(layer * MaxGroups::SIZE + g)
            .alias()
    };
    t.extent::<m![MaxRows / 64]>()
}
