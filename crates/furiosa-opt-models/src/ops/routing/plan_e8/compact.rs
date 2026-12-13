//! Stage 2: Hardware `vector_filter` per-expert histogram and dense row compaction.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::{
    Chips4, CountDm, ExpCl, ExpSl, GlobalRows, KeyStream, ListDm, PlanBuilderE8Constants,
    PlanBuilderE8Workspace, PlanGlobalRows, PlanI2, PlanKeyStream, PlanL8, PlanRow64,
};

fn filter_lists<
    Experts: AxisName,
    Rows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    const GATHER_SHIFT: i32,
>(
    device: &mut Device,
    distance: DmTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![{ KeyStream<Rows> }]>,
    expert_dump_base: &HbmTensor<i32, Chips4, m![Experts, PlanL8]>,
    row_dump_off: &HbmTensor<i32, Chips4, m![PlanRow64]>,
    count: &mut CountDm<Chips4, Experts>,
    dispatch: &mut ListDm<Chips4, Experts, LocalRows>,
    scatter: &mut ListDm<Chips4, Experts, LocalRows>,
) {
    const {
        assert!(TopK::SIZE == 6);
        assert!(GATHER_SHIFT == 11 || GATHER_SHIFT == 12);
    }
    let mine = || TagMode::Comparison([Cmp::Less(0), Cmp::Less(1 << 16), Cmp::False, Cmp::False]);
    let kept = || TagGuard::matches([Zero, One, Ignore, Ignore]);

    device
        .main
        .begin(distance.view())
        .fetch::<m![{ KeyStream<Rows> } / 8], m![{ KeyStream<Rows> } % 8]>()
        .collect::<m![{ KeyStream<Rows> } / 8], m![{ KeyStream<Rows> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(mine())
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(kept(), 1))
        .vector_narrow_split::<m![{ KeyStream<Rows> } / 4], m![{ KeyStream<Rows> } % 4]>()
        .vector_intra_slice_reduce::<PlanKeyStream<Rows>, m![1], m![1 # 4]>(
            IntraSliceReduceOpI32::AddSat,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(count.view_mut());

    // Zero-init `payload` so flits past `ceil(count / 8)` stay zero (`vector_filter` leaves them).
    let mut payload: ListDm<Chips4, Experts, LocalRows> = {
        let init: DmTensor<
            i32,
            Chips4,
            ExpCl<Experts>,
            ExpSl<Experts>,
            m![{ GlobalRows<LocalRows> } / 8, 1 # 8],
        > = device
            .main
            .begin(count.view())
            .fetch::<m![{ GlobalRows<LocalRows> } / 8], m![1 # 8]>()
            .collect::<m![{ GlobalRows<LocalRows> } / 8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        unsafe { init.reshape() }
    };

    device
        .main
        .begin(distance.view())
        .fetch::<m![{ KeyStream<Rows> } / 8], m![{ KeyStream<Rows> } % 8]>()
        .collect::<m![{ KeyStream<Rows> } / 8], m![{ KeyStream<Rows> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(mine())
        .vector_filter::<m![{ GlobalRows<LocalRows> } / 8]>(kept())
        .vector_final()
        .commit_trim::<m![{ GlobalRows<LocalRows> } % 8]>()
        .commit_view(payload.view_mut());
    drop(distance);

    device
        .main
        .begin(payload.view())
        .fetch::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .collect::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LogicRightShift, 3)
        .vector_fxp(FxpBinaryOp::SubFxp, 1)
        .vector_fxp(FxpBinaryOp::LeftShift, GATHER_SHIFT)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_final()
        .commit_trim::<m![{ GlobalRows<LocalRows> } % 8]>()
        .commit_view(dispatch.view_mut());

    // `6*r + k = p - (((p >> 2) & -2) + 6)` for live `p = 8*(r+1) + k`; `< 0` for dead `p = 0`.
    let half: ListDm<Chips4, Experts, LocalRows> = device
        .main
        .begin(payload.view())
        .fetch::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .collect::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LogicRightShift, 2)
        .vector_logic(LogicBinaryOpI32::BitAnd, -2)
        .vector_fxp(FxpBinaryOp::AddFxp, TopK::SIZE as i32)
        .vector_final()
        .commit_trim::<m![{ GlobalRows<LocalRows> } % 8]>()
        .commit();

    let live_slot: ListDm<Chips4, Experts, LocalRows> = device
        .main
        .begin_interleaved::<PlanI2, _, _, _, _, _>(payload.view(), half.view())
        .fetch::<m![{ GlobalRows<LocalRows> } / 8, PlanI2], m![{ GlobalRows<LocalRows> } % 8]>()
        .collect::<m![{ GlobalRows<LocalRows> } / 8, PlanI2], m![{ GlobalRows<LocalRows> } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<PlanI2, m![{ GlobalRows<LocalRows> } / 8]>()
        .vector_fxp_zip(FxpBinaryOp::SubFxp)
        .vector_final()
        .commit_trim::<m![{ GlobalRows<LocalRows> } % 8]>()
        .commit();
    drop(half);
    drop(payload);

    let dbase_dm: DmTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanL8]> =
        expert_dump_base.to_dm(&mut device.tdma);
    let dbase_vrf_l8: VrfTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanL8]> = device
        .sub
        .begin(dbase_dm.view())
        .fetch::<m![1], m![PlanL8]>()
        .collect::<m![1], m![PlanL8]>()
        .to_vrf();
    drop(dbase_dm);
    let dump_base_vrf: VrfTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![1 # 8]> =
        unsafe { dbase_vrf_l8.reshape() };

    let rdump_dm: DmTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanRow64]> =
        row_dump_off.to_dm(&mut device.tdma);
    let row_dump_vrf: VrfTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanRow64]> =
        device
            .sub
            .begin(rdump_dm.view())
            .fetch::<m![PlanRow64 / 8], m![PlanRow64 % 8]>()
            .collect::<m![PlanRow64 / 8], m![PlanRow64 % 8]>()
            .to_vrf();
    drop(rdump_dm);

    let dump_g = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let dump_slots: DmTensor<
        i32,
        Chips4,
        ExpCl<Experts>,
        ExpSl<Experts>,
        m![{ GlobalRows<LocalRows> } / 64, PlanRow64],
    > = device
        .main
        .begin(unsafe {
            live_slot.view().reshape::<
                Chips4,
                ExpCl<Experts>,
                ExpSl<Experts>,
                m![{ GlobalRows<LocalRows> } / 64, PlanRow64],
            >()
        })
        .fetch::<m![{ GlobalRows<LocalRows> } / 64, PlanRow64 / 8], m![PlanRow64 % 8]>()
        .collect::<m![{ GlobalRows<LocalRows> } / 64, PlanRow64 / 8], m![PlanRow64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(dump_g, 0))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(dump_g, &dump_base_vrf))
        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::rf(dump_g, &row_dump_vrf))
        .vector_final()
        .commit_trim::<m![PlanRow64 % 8]>()
        .commit();
    drop(dump_base_vrf);
    drop(row_dump_vrf);
    drop(live_slot);

    device
        .main
        .begin(unsafe {
            dump_slots
                .view()
                .reshape::<Chips4, ExpCl<Experts>, ExpSl<Experts>, m![{ GlobalRows<LocalRows> }]>()
        })
        .fetch::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .collect::<m![{ GlobalRows<LocalRows> } / 8], m![{ GlobalRows<LocalRows> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, GATHER_SHIFT)
        .vector_final()
        .commit_trim::<m![{ GlobalRows<LocalRows> } % 8]>()
        .commit_view(scatter.view_mut());
}

fn broadcast_dist<Experts: AxisName, Rows: AxisName>(
    device: &mut Device,
    expert_shift: &HbmTensor<i32, Chips4, m![Experts, PlanL8]>,
    global_keys: &HbmTensor<i32, Chips4, m![Rows, PlanL8]>,
) -> DmTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![{ KeyStream<Rows> }]> {
    let shift_dm: DmTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanL8]> =
        expert_shift.to_dm(&mut device.tdma);
    let shift_exp: VrfTensor<i32, Chips4, ExpCl<Experts>, ExpSl<Experts>, m![PlanL8]> = device
        .sub
        .begin(shift_dm.view())
        .fetch::<m![1], m![PlanL8]>()
        .collect::<m![1], m![PlanL8]>()
        .to_vrf();
    drop(shift_dm);

    if const { Experts::SIZE == 64 } {
        let rowed: DmTensor<
            i32,
            Chips4,
            m![2],
            m![Rows / (Rows / 32) # 256],
            m![Rows % (Rows / 32), PlanL8],
        > = global_keys.to_dm(&mut device.tdma);
        let shift_vrf: VrfTensor<i32, Chips4, m![2], m![1 # 8, 8, 4], m![1 # 8]> =
            unsafe { shift_exp.reshape() };
        let dist_64: DmTensor<
            i32,
            Chips4,
            m![2],
            m![1 # 8, 8, 4],
            m![
                Rows % (Rows / 32),
                Rows / (Rows / 8),
                Rows / (Rows / 32) % 4,
                PlanL8
            ],
        > = device
            .main
            .begin(rowed.view())
            .fetch::<m![Rows % (Rows / 32)], m![PlanL8]>()
            .switch::<m![1 # 8, 8, 4], m![
                Rows % (Rows / 32),
                Rows / (Rows / 8),
                Rows / (Rows / 32) % 4
            ]>(SwitchConfig::Broadcast01 {
                slice1: 8,
                slice0: 4,
                time0: 1,
            })
            .collect::<m![
                Rows % (Rows / 32),
                Rows / (Rows / 8),
                Rows / (Rows / 32) % 4
            ], m![PlanL8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &shift_vrf)
            .vector_final()
            .commit_trim::<m![PlanL8]>()
            .commit();
        drop(shift_vrf);
        drop(rowed);
        return unsafe { dist_64.reshape() };
    }

    let rowed: DmTensor<
        i32,
        Chips4,
        m![2],
        m![Rows / (Rows / 256)],
        m![Rows % (Rows / 256), PlanL8],
    > = global_keys.to_dm(&mut device.tdma);
    let shift_vrf: VrfTensor<i32, Chips4, m![2], m![16, 16], m![1 # 8]> =
        unsafe { shift_exp.reshape() };
    let dist_every: DmTensor<
        i32,
        Chips4,
        m![2],
        m![16, 16],
        m![
            Rows % (Rows / 256),
            Rows / (Rows / 16),
            Rows / (Rows / 256) % 16,
            PlanL8
        ],
    > = device
        .main
        .begin(rowed.view())
        .fetch::<m![Rows % (Rows / 256)], m![PlanL8]>()
        .switch::<m![16, 16], m![
            Rows % (Rows / 256),
            Rows / (Rows / 16),
            Rows / (Rows / 256) % 16
        ]>(SwitchConfig::Broadcast01 {
            slice1: 16,
            slice0: 16,
            time0: 1,
        })
        .collect::<m![
            Rows % (Rows / 256),
            Rows / (Rows / 16),
            Rows / (Rows / 256) % 16
        ], m![PlanL8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &shift_vrf)
        .vector_final()
        .commit_trim::<m![PlanL8]>()
        .commit();
    drop(shift_vrf);
    drop(rowed);
    unsafe { dist_every.reshape() }
}

pub(super) fn compact_experts<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    const GATHER_SHIFT: i32,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
) -> (
    CountDm<Chips4, Experts>,
    ListDm<Chips4, Experts, LocalRows>,
    ListDm<Chips4, Experts, LocalRows>,
) {
    let mut count: CountDm<Chips4, Experts> = DmTensor::new();
    let mut dispatch_list: ListDm<Chips4, Experts, LocalRows> = DmTensor::new();
    let mut scatter_list: ListDm<Chips4, Experts, LocalRows> = DmTensor::new();

    let keys_flat: HbmTensor<i32, Chips4, m![{ GlobalRows<LocalRows> }, PlanL8]> = unsafe {
        ws.global_keys
            .view()
            .reshape::<Chips4, m![{ GlobalRows<LocalRows> }, PlanL8]>()
            .alias()
    };
    let dist = broadcast_dist::<Experts, PlanGlobalRows<LocalRows>>(
        device,
        &consts.expert_shift,
        &keys_flat,
    );
    filter_lists::<Experts, PlanGlobalRows<LocalRows>, LocalRows, TopK, GATHER_SHIFT>(
        device,
        dist,
        &consts.expert_dump_base,
        &consts.row_dump_off,
        &mut count,
        &mut dispatch_list,
        &mut scatter_list,
    );

    (count, dispatch_list, scatter_list)
}
