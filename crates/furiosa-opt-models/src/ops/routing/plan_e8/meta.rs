//! Stage 4b: Emit `gu_offsets`, `dn_offsets`, `row_lens`, `group_quarters`, and `group_blocks`.

use furiosa_opt_std::prelude::*;

use super::{
    Chips4, GPlus1, Lone, LoneOp, OneCl, OneSl, PlanBlk8, PlanBuilderE8Workspace, PlanL8,
    dn_stride, gu_stride,
};
use crate::ops::linear::grouped_moe::cluster_nvfp4_e8::{DispatchPlanE8, E8};

pub(super) fn emit_meta<
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    Layers: AxisName,
>(
    device: &mut Device,
    ws: &PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    layer: usize,
    plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
) {
    let words_flat: Lone<Chips4, m![MaxGroups, E8]> = {
        let raw: Lone<Chips4, m![MaxGroups, E8, PlanBlk8, 1 # 8]> = unsafe {
            ws.words_ws
                .view()
                .reshape::<Chips4, m![MaxGroups # ({ GPlus1<MaxGroups> }), E8, PlanBlk8, PlanL8]>()
                .to_dm::<OneCl, OneSl, m![MaxGroups, E8, PlanBlk8, PlanL8]>(&mut device.tdma)
                .reshape()
        };
        device
            .main
            .begin(
                raw.view()
                    .tile::<m![PlanBlk8], 1, m![MaxGroups, E8, PlanBlk8 = 1 # 8, 1 # 8]>(0),
            )
            .fetch::<m![MaxGroups, E8], m![1 # 8]>()
            .collect::<m![MaxGroups, E8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![MaxGroups, E8 / 2], m![E8 % 2 # 8]>()
            .commit_trim::<m![E8 % 2]>()
            .commit()
    };

    let gu_dm: Lone<Chips4, m![MaxGroups, E8]> = device
        .main
        .begin(words_flat.view())
        .fetch::<m![MaxGroups], m![E8]>()
        .collect::<m![MaxGroups], m![E8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 255)
        .vector_fxp(FxpBinaryOp::MulInt, gu_stride())
        .vector_final()
        .commit_trim::<m![E8]>()
        .commit();
    gu_dm.view().to_hbm_view(
        &mut device.tdma,
        plan.gu_offsets
            .view_mut()
            .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8]>(layer),
    );
    drop(gu_dm);

    let dn_dm: Lone<Chips4, m![MaxGroups, E8]> = device
        .main
        .begin(words_flat.view())
        .fetch::<m![MaxGroups], m![E8]>()
        .collect::<m![MaxGroups], m![E8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 255)
        .vector_fxp(FxpBinaryOp::MulInt, dn_stride())
        .vector_final()
        .commit_trim::<m![E8]>()
        .commit();
    dn_dm.view().to_hbm_view(
        &mut device.tdma,
        plan.dn_offsets
            .view_mut()
            .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8]>(layer),
    );
    drop(dn_dm);

    let lens_dm: Lone<Chips4, m![MaxGroups, E8]> = device
        .main
        .begin(words_flat.view())
        .fetch::<m![MaxGroups], m![E8]>()
        .collect::<m![MaxGroups], m![E8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LogicRightShift, 8)
        .vector_final()
        .commit_trim::<m![E8]>()
        .commit();
    drop(words_flat);
    lens_dm.view().to_hbm_view(
        &mut device.tdma,
        plan.row_lens
            .view_mut()
            .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8]>(layer),
    );

    let g_max_vrf: LoneOp<Chips4, m![MaxGroups, 1 # 8]> = device
        .sub
        .begin(unsafe {
            lens_dm
                .view()
                .reshape::<Chips4, OneCl, OneSl, m![MaxGroups, 1 # 8]>()
        })
        .fetch::<m![MaxGroups], m![1 # 8]>()
        .collect::<m![MaxGroups], m![1 # 8]>()
        .to_vrf();

    let gq_dm: Lone<Chips4, m![MaxGroups, E8]> = device
        .main
        .begin(lens_dm.view())
        .fetch::<m![MaxGroups], m![E8]>()
        .collect::<m![MaxGroups], m![E8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, &g_max_vrf)
        .vector_fxp(FxpBinaryOp::AddFxp, 31)
        .vector_fxp(FxpBinaryOp::LogicRightShift, 5)
        .vector_clip(ClipBinaryOpI32::Max, 1i32)
        .vector_final()
        .commit_trim::<m![E8]>()
        .commit();
    gq_dm.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            plan.group_quarters
                .view_mut()
                .reshape::<Chips4, m![Layers, MaxGroups, E8]>()
        }
        .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8]>(layer),
    );
    drop(gq_dm);

    let gb_dm: Lone<Chips4, m![MaxGroups, E8]> = device
        .main
        .begin(lens_dm.view())
        .fetch::<m![MaxGroups], m![E8]>()
        .collect::<m![MaxGroups], m![E8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, &g_max_vrf)
        .vector_fxp(FxpBinaryOp::AddFxp, 63)
        .vector_fxp(FxpBinaryOp::LogicRightShift, 6)
        .vector_clip(ClipBinaryOpI32::Max, 1i32)
        .vector_final()
        .commit_trim::<m![E8]>()
        .commit();
    drop(lens_dm);
    drop(g_max_vrf);
    gb_dm.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            plan.group_blocks
                .view_mut()
                .reshape::<Chips4, m![Layers, MaxGroups, E8]>()
        }
        .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8]>(layer),
    );
    drop(gb_dm);
}
