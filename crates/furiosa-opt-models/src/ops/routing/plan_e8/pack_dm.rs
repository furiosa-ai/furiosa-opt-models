//! Direct DM-to-plan key and weight packing from dual-cluster router outputs (`0` HBM round-trip).

use furiosa_opt_std::prelude::BitReq::{Ignore, Zero};
use furiosa_opt_std::prelude::*;

use super::{Chips4, PlanBuilderE8Constants, PlanBuilderE8Workspace, PlanL8, PlanW16, dead_expert};
use crate::tensor::scalar::Value;

axes![PackTile512 = 512];

type DualCl = m![PackTile512 / 256];
type DualSl = m![PackTile512 % 256];
type StrideSl = m![PackTile512 % 256 / 8, 1 # 8];
type PackRow8 = m![PackTile512 % 8];
type StrideDm<D, E> = DmTensor<D, Chips4, DualCl, StrideSl, E>;
type StrideVrf<D, E> = VrfTensor<D, Chips4, DualCl, StrideSl, E>;

/// Masks dead rows and writes `(ws.local_keys, ws.local_w16)` directly from dual-cluster DM tensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_tile_dm<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    ids_dm: DmTensor<i32, Chips4, DualCl, DualSl, m![TopK, 1 # 2]>,
    w_dm: DmTensor<f32, Chips4, DualCl, DualSl, m![TopK, 1 # 2]>,
    live_local: &Value<Chips4>,
    tile: usize,
) {
    const {
        assert!(Experts::SIZE >= 16 && Experts::SIZE.is_power_of_two() && Experts::SIZE <= 256);
        assert!(LocalRows::SIZE >= 512 && LocalRows::SIZE.is_multiple_of(512));
        assert!(TopK::SIZE >= 2 && TopK::SIZE <= PlanL8::SIZE && TopK::SIZE.is_multiple_of(2));
    }
    let dead_shifted = dead_expert::<Experts>() << 16;

    let ids_sw: StrideDm<i32, m![TopK, PackTile512 % 8, 1 # 2]> = device
        .sub
        .begin(unsafe {
            ids_dm
                .view()
                .reshape::<Chips4, DualCl, m![PackTile512 % 256 / 8, PackTile512 % 8], m![TopK, 1 # 2]>()
        })
        .fetch::<m![TopK], m![1 # 2]>()
        .switch::<StrideSl, m![TopK, PackTile512 % 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 1,
        })
        .collect::<m![TopK, PackTile512 % 8], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(ids_dm);

    let live_hbm: HbmTensor<i32, Chips4, m![1 # 8]> = live_local.to_hbm(&mut device.tdma);
    let live_dm: StrideDm<i32, m![1 # 8]> = live_hbm.to_dm(&mut device.tdma);
    let live_vrf: StrideVrf<i32, m![1 # 8]> = device
        .sub
        .begin(live_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(live_dm);

    let base_dm: StrideDm<i32, m![1 # 8]> = consts.chip_row_base.to_dm(&mut device.tdma);
    let base_vrf: StrideVrf<i32, m![1 # 8]> = device
        .sub
        .begin(base_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(base_dm);

    let row_dm: StrideDm<i32, PackRow8> = unsafe {
        consts
            .pack_row_iota
            .view()
            .reshape::<Chips4, m![LocalRows / 512, PackTile512]>()
    }
    .tile::<m![LocalRows / 512], 1, m![LocalRows / 512 = 1 # (LocalRows / 512), PackTile512]>(tile)
    .to_dm(&mut device.tdma);

    let row_diff_dm: StrideDm<i32, PackRow8> = device
        .main
        .begin(row_dm.view())
        .fetch::<m![1], PackRow8>()
        .collect::<m![1], PackRow8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &live_vrf)
        .vector_final()
        .commit_trim::<PackRow8>()
        .commit();
    drop(live_vrf);

    let dead_g = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let row_dead_dm: StrideDm<i32, PackRow8> = device
        .main
        .begin(row_diff_dm.view())
        .fetch::<m![1], PackRow8>()
        .collect::<m![1], PackRow8>()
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
        .commit_trim::<PackRow8>()
        .commit();
    drop(row_diff_dm);

    let row_pay_dm: StrideDm<i32, PackRow8> = device
        .main
        .begin(row_dm.view())
        .fetch::<m![1], PackRow8>()
        .collect::<m![1], PackRow8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &base_vrf)
        .vector_fxp(FxpBinaryOp::LeftShift, 3)
        .vector_clip(ClipBinaryOpI32::AddFxp, 8)
        .vector_final()
        .commit_trim::<PackRow8>()
        .commit();
    drop(base_vrf);
    drop(row_dm);

    let row_pay_vrf: StrideVrf<i32, m![PackTile512 % 8, 1 # 8]> = device
        .sub
        .begin(row_pay_dm.view())
        .fetch::<PackRow8, m![1 # 8]>()
        .collect::<PackRow8, m![1 # 8]>()
        .to_vrf();
    let row_dead_vrf: StrideVrf<i32, m![PackTile512 % 8, 1 # 8]> = device
        .sub
        .begin(row_dead_dm.view())
        .fetch::<PackRow8, m![1 # 8]>()
        .collect::<PackRow8, m![1 # 8]>()
        .to_vrf();
    drop(row_dead_dm);

    let keys_init: StrideDm<i32, m![PackTile512 % 8, 1 # 8]> = device
        .main
        .begin(row_pay_dm.view())
        .fetch::<PackRow8, m![1 # 8]>()
        .collect::<PackRow8, m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, dead_shifted)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(row_pay_dm);
    let mut keys_dm: StrideDm<i32, m![PackTile512 % 8, PlanL8]> = unsafe { keys_init.reshape() };

    device
        .main
        .begin(ids_sw.view())
        .fetch::<m![PackTile512 % 8, TopK], m![1 # 2]>()
        .collect::<m![PackTile512 % 8, TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, 16)
        .vector_logic(LogicBinaryOpI32::BitOr, &row_pay_vrf)
        .vector_fxp(FxpBinaryOp::AddFxp, &row_dead_vrf)
        .vector_final()
        .transpose::<m![PackTile512 % 8, TopK / 2], m![TopK % 2 # 8]>()
        .commit_trim::<m![TopK % 2]>()
        .commit_view(unsafe {
            keys_dm
                .view_mut()
                .reshape::<Chips4, DualCl, StrideSl, m![PackTile512 % 8, TopK / 2 # 4, TopK % 2]>()
        });
    drop(ids_sw);
    drop(row_pay_vrf);
    drop(row_dead_vrf);

    let k_dm: StrideDm<i32, m![PlanL8]> = unsafe {
        consts
            .expert_iota
            .view()
            .reshape::<Chips4, m![PlanL8 # Experts]>()
    }
    .to_dm(&mut device.tdma);
    let k_vrf: StrideVrf<i32, m![PlanL8]> = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![1], m![PlanL8]>()
        .collect::<m![1], m![PlanL8]>()
        .to_vrf();
    drop(k_dm);

    let keys_final: StrideDm<i32, m![PackTile512 % 8, PlanL8]> = device
        .main
        .begin(keys_dm.view())
        .fetch::<PackRow8, m![PlanL8]>()
        .collect::<PackRow8, m![PlanL8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, &k_vrf)
        .vector_final()
        .commit_trim::<m![PlanL8]>()
        .commit();
    drop(keys_dm);
    drop(k_vrf);

    keys_final.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            ws.local_keys
                .view_mut()
                .reshape::<Chips4, m![LocalRows / 512, PackTile512, PlanL8]>()
        }
        .tile::<
            m![LocalRows / 512],
            1,
            m![LocalRows / 512 = 1 #{!} (LocalRows / 512), PackTile512, PlanL8],
        >(tile),
    );
    drop(keys_final);

    let w_sw: StrideDm<f32, m![TopK, PackTile512 % 8, 1 # 2]> = device
        .sub
        .begin(unsafe {
            w_dm.view()
                .reshape::<Chips4, DualCl, m![PackTile512 % 256 / 8, PackTile512 % 8], m![TopK, 1 # 2]>()
        })
        .fetch::<m![TopK], m![1 # 2]>()
        .switch::<StrideSl, m![TopK, PackTile512 % 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 1,
        })
        .collect::<m![TopK, PackTile512 % 8], m![1 # 8]>()
        .commit_trim::<m![1 # 2]>()
        .commit();
    drop(w_dm);

    let w16_init: StrideDm<f32, m![PackTile512 % 8, TopK = 2, 1 # 8]> = device
        .main
        .begin(
            w_sw.view()
                .tile::<m![TopK], 2, m![TopK = 2 # TopK, PackTile512 % 8, 1 # 2]>(0),
        )
        .fetch::<m![PackTile512 % 8, TopK = 2], m![1 # 2]>()
        .collect::<m![PackTile512 % 8, TopK = 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut w16_dm: StrideDm<f32, m![PackTile512 % 8, PlanW16]> = unsafe { w16_init.reshape() };

    device
        .main
        .begin(w_sw.view())
        .fetch::<m![PackTile512 % 8, TopK], m![1 # 2]>()
        .collect::<m![PackTile512 % 8, TopK], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![PackTile512 % 8, TopK / 2], m![TopK % 2 # 8]>()
        .commit_trim::<m![TopK % 2]>()
        .commit_view(unsafe {
            w16_dm
                .view_mut()
                .reshape::<Chips4, DualCl, StrideSl, m![PackTile512 % 8, TopK / 2 # 8, TopK % 2]>()
        });
    drop(w_sw);

    w16_dm.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            ws.local_w16
                .view_mut()
                .reshape::<Chips4, m![LocalRows / 512, PackTile512, PlanW16]>()
        }
        .tile::<
            m![LocalRows / 512],
            1,
            m![LocalRows / 512 = 1 #{!} (LocalRows / 512), PackTile512, PlanW16],
        >(tile),
    );
    drop(w16_dm);
}
