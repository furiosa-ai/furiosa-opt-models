//! Dual-cluster `sqrt(softplus(x))` group-score top-K router (`route_group_weighted`, `route_group_plan`).

use furiosa_opt_std::prelude::*;

use super::group_select::{mask_groups, to_keys};
use super::group_topk::pick_topk;
use super::plan_e8::{
    Chips4, PlanBuilderE8Constants, PlanBuilderE8Workspace,
    pack_dm::{PackTile512, pack_tile_dm},
};
use super::{Lane, RouteSlots};
use crate::tensor::scalar::Value;

type DCl = m![PackTile512 / 256];
type DSl = m![PackTile512 % 256];

#[allow(clippy::too_many_arguments)]
fn run_group_tiles<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    Rows: AxisName,
    Chips: M,
    const SCALE: u32,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![Experts]>,
    ranks: &HbmTensor<i32, Chips, m![Experts]>,
    logits: &HbmTensor<f32, Chips, m![Rows, Experts]>,
    count: &Value<Chips>,
    all_tiles: bool,
    mut emit_tile: impl FnMut(
        &mut Device,
        usize,
        DmTensor<i32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
        DmTensor<f32, Chips, DCl, DSl, m![TopK, 1 # 2]>,
    ),
) {
    let live = count.extent::<m![Rows]>();
    if live == 0 {
        return;
    }
    let tiles = if all_tiles {
        Rows::SIZE / PackTile512::SIZE
    } else {
        (live + PackTile512::SIZE - 1) / PackTile512::SIZE
    };

    let bias_dm: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    drop(bias_dm);

    let ranks_dm: DmTensor<i32, Chips, DCl, DSl, m![Experts]> = ranks.to_dm(&mut device.tdma);
    let ranks_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Experts]> = device
        .sub
        .begin(ranks_dm.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();

    let tiled_logits = unsafe {
        logits
            .view()
            .reshape::<Chips, m![Rows / 512, PackTile512, Experts]>()
    };

    for t in 0..tiles {
        let log_dm: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = tiled_logits
            .clone()
            .tile::<m![Rows / 512], 1, m![Rows / 512 = 1 # (Rows / 512), PackTile512, Experts]>(t)
            .to_dm(&mut device.tdma);
        let raw_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .sub
            .begin(log_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .to_vrf();
        let clamped: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(log_dm.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Min, 20.0_f32)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        drop(log_dm);
        let exp1: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(clamped.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        drop(clamped);
        let sp: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(exp1.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_unary(FpUnaryOp::Log)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &raw_vrf)
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        drop(exp1);
        drop(raw_vrf);
        let scores: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(sp.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();
        drop(sp);

        let biased: DmTensor<f32, Chips, DCl, DSl, m![Experts]> = device
            .main
            .begin(scores.view())
            .fetch::<m![Experts / 8], m![Experts % 8]>()
            .collect::<m![Experts / 8], m![Experts % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts / 4], m![Experts % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
            .vector_widen_concat::<m![Experts / 8], m![Experts % 8]>()
            .vector_final()
            .commit_trim::<m![Experts % 8]>()
            .commit();

        let mut eligible = to_keys(device, &biased);
        if const { TopGroups::SIZE < Groups::SIZE } {
            eligible = mask_groups::<Experts, Groups, TopGroups, Chips, DCl, DSl>(
                device, &biased, &ranks_dm, eligible,
            );
        }
        drop(biased);

        let (out_ids_dm, out_w_dm) = pick_topk::<Experts, TopK, Chips, DCl, DSl, SCALE>(
            device, eligible, scores, &ranks_dm, &ranks_vrf,
        );
        emit_tile(device, t, out_ids_dm, out_w_dm);
    }
    drop(bias_vrf);
    drop(ranks_vrf);
    drop(ranks_dm);
}

#[allow(clippy::too_many_arguments)]
pub fn route_group_plan<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    const SCALE: u32,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips4, m![Experts]>,
    ranks: &HbmTensor<i32, Chips4, m![Experts]>,
    logits: &HbmTensor<f32, Chips4, m![LocalRows, Experts]>,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    count: &Value<Chips4>,
) {
    run_group_tiles::<Experts, Groups, TopGroups, TopK, LocalRows, Chips4, SCALE>(
        device,
        bias,
        ranks,
        logits,
        count,
        true,
        |dev, t, ids_dm, w_dm| {
            pack_tile_dm::<Experts, MaxGroups, MaxRows, LocalRows, TopK>(
                dev, consts, ws, ids_dm, w_dm, count, t,
            );
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub fn route_group_weighted<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    TopK: AxisName,
    Rows: AxisName,
    Chips: M,
    const SCALE: u32,
>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chips, m![Experts]>,
    ranks: &HbmTensor<i32, Chips, m![Experts]>,
    logits: &HbmTensor<f32, Chips, m![Rows, Experts]>,
    count: &Value<Chips>,
    out_indices: &mut RouteSlots<i32, Rows, TopK, Chips>,
    out_weights: &mut RouteSlots<f32, Rows, TopK, Chips>,
) {
    type PackSl = m![PackTile512 % 256 / 16, 1 # 16];
    run_group_tiles::<Experts, Groups, TopGroups, TopK, Rows, Chips, SCALE>(
        device,
        bias,
        ranks,
        logits,
        count,
        false,
        |dev, t, out_ids_dm, out_w_dm| {
            let ids_sw: DmTensor<i32, Chips, DCl, PackSl, m![TopK, PackTile512 % 16, 1 # 2]> = dev
                .sub
                .begin(unsafe {
                    out_ids_dm.view().reshape::<
                        Chips,
                        DCl,
                        m![PackTile512 % 256 / 16, PackTile512 % 16],
                        m![TopK, 1 # 2],
                    >()
                })
                .fetch::<m![TopK], m![1 # 2]>()
                .switch::<PackSl, m![TopK, PackTile512 % 16]>(SwitchConfig::Broadcast1 {
                    slice1: 16,
                    slice0: 1,
                })
                .collect::<m![TopK, PackTile512 % 16], m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit();
            drop(out_ids_dm);
            let ids_pack: DmTensor<i32, Chips, DCl, PackSl, m![PackTile512 % 16, TopK, 1 # 2]> =
                dev.main
                    .begin(ids_sw.view())
                    .fetch::<m![PackTile512 % 16, TopK], m![1 # 2]>()
                    .collect::<m![PackTile512 % 16, TopK], m![1 # 8]>()
                    .commit_trim::<m![1 # 2]>()
                    .commit();
            drop(ids_sw);
            let w_sw: DmTensor<f32, Chips, DCl, PackSl, m![TopK, PackTile512 % 16, 1 # 2]> = dev
                .sub
                .begin(unsafe {
                    out_w_dm.view().reshape::<
                        Chips,
                        DCl,
                        m![PackTile512 % 256 / 16, PackTile512 % 16],
                        m![TopK, 1 # 2],
                    >()
                })
                .fetch::<m![TopK], m![1 # 2]>()
                .switch::<PackSl, m![TopK, PackTile512 % 16]>(SwitchConfig::Broadcast1 {
                    slice1: 16,
                    slice0: 1,
                })
                .collect::<m![TopK, PackTile512 % 16], m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit();
            drop(out_w_dm);
            let w_pack: DmTensor<f32, Chips, DCl, PackSl, m![PackTile512 % 16, TopK, 1 # 2]> = dev
                .main
                .begin(w_sw.view())
                .fetch::<m![PackTile512 % 16, TopK], m![1 # 2]>()
                .collect::<m![PackTile512 % 16, TopK], m![1 # 8]>()
                .commit_trim::<m![1 # 2]>()
                .commit();
            drop(w_sw);
            unsafe {
                ids_pack
                    .view()
                    .reshape::<Chips, DCl, PackSl, m![PackTile512 % 16, TopK, Lane]>()
                    .to_hbm_view(
                        &mut dev.tdma,
                        out_indices
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, PackTile512, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), PackTile512, TopK, Lane],
                            >(t),
                    );
                w_pack
                    .view()
                    .reshape::<Chips, DCl, PackSl, m![PackTile512 % 16, TopK, Lane]>()
                    .to_hbm_view(
                        &mut dev.tdma,
                        out_weights
                            .view_mut()
                            .reshape::<Chips, m![Rows / 512, PackTile512, TopK, Lane]>()
                            .tile::<
                                m![Rows / 512],
                                1,
                                m![Rows / 512 = 1 #{!} (Rows / 512), PackTile512, TopK, Lane],
                            >(t),
                    );
            }
            drop(ids_pack);
            drop(w_pack);
        },
    );
}
