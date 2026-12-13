//! Top-G group mask application for `group_select`.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::group_select::{Gw, to_keys};

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

pub(super) fn pick_top_groups<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    Chips: M,
    DCl: M,
    DSl: M,
>(
    device: &mut Device,
    mut gs_keys: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]>,
    g_id_dm: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]>,
    biased: &DmTensor<f32, Chips, DCl, DSl, m![Experts]>,
) -> DmTensor<i32, Chips, DCl, DSl, m![Experts]> {
    let g_id_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
        .sub
        .begin(g_id_dm.view())
        .fetch::<m![Groups], m![1 # 8]>()
        .collect::<m![Groups], m![1 # 8]>()
        .to_vrf();

    for _ in 0..TopGroups::SIZE {
        let best_g: DmTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
            .main
            .begin(gs_keys.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Groups, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let best_g_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
            .sub
            .begin(best_g.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(best_g);
        let gd: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .main
            .begin(gs_keys.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_g_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(best_g_vrf);
        let win_gid: DmTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
            .main
            .begin(gd.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, i32::MIN).rf(MATCHED, &g_id_vrf),
            )
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Groups, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(gd);
        let win_gid_vrf: VrfTensor<i32, Chips, DCl, DSl, m![1 # 8]> = device
            .sub
            .begin(win_gid.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        drop(win_gid);
        let gid_diff: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .main
            .begin(g_id_dm.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &win_gid_vrf)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(win_gid_vrf);
        let prev_gs: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .sub
            .begin(gs_keys.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .to_vrf();
        gs_keys = device
            .main
            .begin(gid_diff.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, i32::MIN).rf(NOT_MATCHED, &prev_gs),
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(gid_diff);
        drop(prev_gs);
    }
    drop(g_id_vrf);
    drop(g_id_dm);

    let g_mask: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
        .main
        .begin(gs_keys.view())
        .fetch::<m![Groups], m![1 # 8]>()
        .collect::<m![Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, i32::MIN)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(gs_keys);
    let g_mask_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
        .sub
        .begin(g_mask.view())
        .fetch::<m![Groups], m![1 # 8]>()
        .collect::<m![Groups], m![1 # 8]>()
        .to_vrf();
    drop(g_mask);

    let raw_g: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
        unsafe { to_keys(device, biased).reshape() };
    let raw_g_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
        .sub
        .begin(raw_g.view())
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .to_vrf();
    let exp_mask: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
        .main
        .begin(raw_g.view())
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, &g_mask_vrf)
        .vector_final()
        .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
        .commit();
    drop(raw_g);
    drop(g_mask_vrf);
    let masked: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
        .main
        .begin(exp_mask.view())
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NOT_MATCHED, i32::MIN).rf(MATCHED, &raw_g_vrf),
        )
        .vector_final()
        .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
        .commit();
    drop(exp_mask);
    drop(raw_g_vrf);
    unsafe { masked.reshape() }
}
