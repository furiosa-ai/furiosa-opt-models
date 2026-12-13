//! Stage 1: Pack local `(ids, weights)` with dead-row masking and 4-chip `Broadcast<4>`.

use furiosa_opt_std::prelude::BitReq::{Ignore, Zero};
use furiosa_opt_std::prelude::*;

use super::{
    Chips4, GlobalRows, PlanBuilderE8Constants, PlanBuilderE8Workspace, PlanL8, PlanLane2, PlanW16,
    dead_expert,
};
use crate::ops::routing::RouteSlots;
use crate::tensor::{parallel::Shard, scalar::Value};

type PackCl<L> = m![L / (L / 2)];
type PackSl<L> = m![L % (L / 2) / 8 # 256];
type PackRow<L> = m![L % 8];
type PackDm<D, L, E> = DmTensor<D, Chips4, PackCl<L>, PackSl<L>, E>;
type PackVrf<D, L, E> = VrfTensor<D, Chips4, PackCl<L>, PackSl<L>, E>;

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_keys<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    SlotRows: AxisName,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
    live_local: &Value<Chips4>,
) {
    const {
        assert!(Experts::SIZE >= 16 && Experts::SIZE.is_power_of_two() && Experts::SIZE <= 256);
        assert!(MaxRows::SIZE >= 64 && MaxRows::SIZE.is_power_of_two());
        assert!(LocalRows::SIZE >= 512 && LocalRows::SIZE.is_multiple_of(512));
        assert!(TopK::SIZE >= 2 && TopK::SIZE <= PlanL8::SIZE && TopK::SIZE.is_multiple_of(2));
        assert!(SlotRows::SIZE >= LocalRows::SIZE * 4);
        assert!(MaxGroups::SIZE >= 1);
    }

    let dead_shifted = dead_expert::<Experts>() << 16;

    let live_hbm: HbmTensor<i32, Chips4, m![1 # 8]> = live_local.to_hbm(&mut device.tdma);
    let live_dm: PackDm<i32, LocalRows, m![1 # 8]> = live_hbm.to_dm(&mut device.tdma);
    let live_vrf: PackVrf<i32, LocalRows, m![1 # 8]> = device
        .sub
        .begin(live_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(live_dm);

    let base_dm: PackDm<i32, LocalRows, m![1 # 8]> = consts.chip_row_base.to_dm(&mut device.tdma);
    let base_vrf: PackVrf<i32, LocalRows, m![1 # 8]> = device
        .sub
        .begin(base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(base_dm);

    let row_dm: PackDm<i32, LocalRows, PackRow<LocalRows>> =
        consts.pack_row_iota.to_dm(&mut device.tdma);
    let row_diff_dm: PackDm<i32, LocalRows, PackRow<LocalRows>> = device
        .main
        .begin(row_dm.view())
        .fetch::<m![1], PackRow<LocalRows>>()
        .collect::<m![1], PackRow<LocalRows>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &live_vrf)
        .vector_final()
        .commit_trim::<PackRow<LocalRows>>()
        .commit();
    drop(live_vrf);

    let dead_g = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let row_dead_dm: PackDm<i32, LocalRows, PackRow<LocalRows>> = device
        .main
        .begin(row_diff_dm.view())
        .fetch::<m![1], PackRow<LocalRows>>()
        .collect::<m![1], PackRow<LocalRows>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(dead_g, dead_shifted))
        .vector_final()
        .commit_trim::<PackRow<LocalRows>>()
        .commit();
    drop(row_diff_dm);

    let row_pay_dm: PackDm<i32, LocalRows, PackRow<LocalRows>> = device
        .main
        .begin(row_dm.view())
        .fetch::<m![1], PackRow<LocalRows>>()
        .collect::<m![1], PackRow<LocalRows>>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
        .vector_fxp(FxpBinaryOp::LeftShift, 3)
        .vector_clip(ClipBinaryOpI32::AddFxp, 8)
        .vector_final()
        .commit_trim::<PackRow<LocalRows>>()
        .commit();
    drop(base_vrf);
    drop(row_dm);

    let row_pay_vrf: PackVrf<i32, LocalRows, m![{ PackRow<LocalRows> }, 1 # 8]> = device
        .sub
        .begin(row_pay_dm.view())
        .fetch::<PackRow<LocalRows>, m![1 # 8]>()
        .collect::<PackRow<LocalRows>, m![1 # 8]>()
        .to_vrf();
    let row_dead_vrf: PackVrf<i32, LocalRows, m![{ PackRow<LocalRows> }, 1 # 8]> = device
        .sub
        .begin(row_dead_dm.view())
        .fetch::<PackRow<LocalRows>, m![1 # 8]>()
        .collect::<PackRow<LocalRows>, m![1 # 8]>()
        .to_vrf();
    drop(row_dead_dm);

    let ids_raw: PackDm<i32, LocalRows, m![{ PackRow<LocalRows> }, TopK, PlanLane2]> = unsafe {
        local_ids
            .view()
            .reshape::<Chips4, m![LocalRows, TopK, PlanLane2]>()
    }
    .to_dm(&mut device.tdma);
    let ids_dm: PackDm<i32, LocalRows, m![{ PackRow<LocalRows> }, TopK, 1 # 2]> =
        unsafe { ids_raw.reshape() };

    let keys_init: PackDm<i32, LocalRows, m![{ PackRow<LocalRows> }, 1 # 8]> = device
        .main
        .begin(row_pay_dm.view())
        .fetch::<PackRow<LocalRows>, m![1 # 8]>()
        .collect::<PackRow<LocalRows>, m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, dead_shifted)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(row_pay_dm);
    let mut keys_dm: PackDm<i32, LocalRows, m![{ PackRow<LocalRows> }, PlanL8]> =
        unsafe { keys_init.reshape() };

    device
        .main
        .begin(ids_dm.view())
        .fetch::<m![{ PackRow<LocalRows> }, TopK], m![1 # 2]>()
        .collect::<m![{ PackRow<LocalRows> }, TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, 16)
        .vector_logic(LogicBinaryOpI32::BitOr, &row_pay_vrf)
        .vector_fxp(FxpBinaryOp::AddFxp, &row_dead_vrf)
        .vector_final()
        .transpose::<m![{ PackRow<LocalRows> }, TopK / 2], m![TopK % 2 # 8]>()
        .commit_trim::<m![TopK % 2]>()
        .commit_view(unsafe {
            keys_dm.view_mut().reshape::<
                Chips4,
                PackCl<LocalRows>,
                PackSl<LocalRows>,
                m![{ PackRow<LocalRows> }, TopK / 2 # 4, TopK % 2],
            >()
        });
    drop(ids_dm);
    drop(row_pay_vrf);
    drop(row_dead_vrf);

    let k_dm: PackDm<i32, LocalRows, m![PlanL8]> = unsafe {
        consts
            .expert_iota
            .view()
            .reshape::<Chips4, m![PlanL8 # Experts]>()
    }
    .to_dm(&mut device.tdma);
    let k_vrf: PackVrf<i32, LocalRows, m![PlanL8]> = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![1], m![PlanL8]>()
        .collect::<m![1], m![PlanL8]>()
        .to_vrf();
    drop(k_dm);

    let keys_final: PackDm<i32, LocalRows, m![{ PackRow<LocalRows> }, PlanL8]> = device
        .main
        .begin(keys_dm.view())
        .fetch::<PackRow<LocalRows>, m![PlanL8]>()
        .collect::<PackRow<LocalRows>, m![PlanL8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, &k_vrf)
        .vector_final()
        .commit_trim::<m![PlanL8]>()
        .commit();
    drop(keys_dm);
    drop(k_vrf);

    keys_final
        .view()
        .to_hbm_view(&mut device.tdma, ws.local_keys.view_mut());
    drop(keys_final);
}

pub(super) fn pack_weights<
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
>(
    device: &mut Device,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
) {
    let wts_raw: PackDm<f32, LocalRows, m![{ PackRow<LocalRows> }, TopK, PlanLane2]> = unsafe {
        local_weights
            .view()
            .reshape::<Chips4, m![LocalRows, TopK, PlanLane2]>()
    }
    .to_dm(&mut device.tdma);
    let wts_dm: PackDm<f32, LocalRows, m![{ PackRow<LocalRows> }, TopK, 1 # 2]> =
        unsafe { wts_raw.reshape() };

    let w16_init: PackDm<f32, LocalRows, m![{ PackRow<LocalRows> }, TopK = 2, 1 # 8]> = device
        .main
        .begin(
            wts_dm
                .view()
                .tile::<m![TopK], 2, m![{ PackRow<LocalRows> }, TopK = 2 # TopK, 1 # 2]>(0),
        )
        .fetch::<m![{ PackRow<LocalRows> }, TopK = 2], m![1 # 2]>()
        .collect::<m![{ PackRow<LocalRows> }, TopK = 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut w16_dm: PackDm<f32, LocalRows, m![{ PackRow<LocalRows> }, PlanW16]> =
        unsafe { w16_init.reshape() };

    device
        .main
        .begin(wts_dm.view())
        .fetch::<m![{ PackRow<LocalRows> }, TopK], m![1 # 2]>()
        .collect::<m![{ PackRow<LocalRows> }, TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![{ PackRow<LocalRows> }, TopK / 2], m![TopK % 2 # 8]>()
        .commit_trim::<m![TopK % 2]>()
        .commit_view(unsafe {
            w16_dm.view_mut().reshape::<
                Chips4,
                PackCl<LocalRows>,
                PackSl<LocalRows>,
                m![{ PackRow<LocalRows> }, TopK / 2 # 8, TopK % 2],
            >()
        });
    drop(wts_dm);

    w16_dm
        .view()
        .to_hbm_view(&mut device.tdma, ws.local_w16.view_mut());
    drop(w16_dm);
}

pub(super) fn broadcast_keys_pdma<MaxGroups: AxisName, MaxRows: AxisName, LocalRows: AxisName>(
    device: &mut Device,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
) {
    ws.local_keys.view().to_hbm_view(&mut device.pdma, unsafe {
        ws.global_keys
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, LocalRows, PlanL8]>()
    });
}

pub(super) fn bcast_weights_pdma<MaxGroups: AxisName, MaxRows: AxisName, LocalRows: AxisName>(
    device: &mut Device,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    dst_global: &mut HbmTensor<f32, Chips4, m![{ GlobalRows<LocalRows> }, PlanW16]>,
) {
    ws.local_w16.view().to_hbm_view(&mut device.pdma, unsafe {
        dst_global
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, LocalRows, PlanW16]>()
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_broadcast<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    SlotRows: AxisName,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
    local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
    live_local: &Value<Chips4>,
    global_weights: &mut HbmTensor<f32, Chips4, m![SlotRows, PlanW16]>,
) {
    pack_keys::<Experts, MaxGroups, MaxRows, LocalRows, TopK, SlotRows>(
        device, consts, ws, local_ids, live_local,
    );
    pack_weights::<MaxGroups, MaxRows, LocalRows, TopK>(device, ws, local_weights);
    ws.local_keys.view().to_hbm_view(&mut device.tdma, unsafe {
        ws.global_keys
            .view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, LocalRows, PlanL8]>()
    });

    let mut gw: HbmTensor<f32, Chips4, m![{ GlobalRows<LocalRows> }, PlanW16]> = HbmTensor::new();
    ws.local_w16.view().to_hbm_view(&mut device.tdma, unsafe {
        gw.view_mut()
            .reshape::<Broadcast<4>, m![{ Symbol<Shard<4>> }, LocalRows, PlanW16]>()
    });
    gw.view().to_hbm_view(&mut device.tdma, unsafe {
        global_weights
            .view_mut()
            .reshape::<Chips4, m![{ GlobalRows<LocalRows> } #{!} SlotRows, PlanW16]>()
    });
    drop(gw);
}
