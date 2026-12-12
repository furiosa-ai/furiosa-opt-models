//! Stage 3: Descending block-length sort (`order_e8`) into `E8` dispatch slots.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::rank::{ahead_rank, compact_lane0, lone_fxp, lone_keyed, lone_reduce, lone_vrf};
use super::{
    Chips4, CountDm, ListBlocks, Lone, LoneOp, OneCl, OneSl, PlanBuilderE8Constants, PlanI2,
};
use crate::ops::linear::grouped_moe::cluster_nvfp4_e8::{DispatchPlanE8, E8};

pub(super) struct OrderedSlots<Experts: AxisName, LocalRows: AxisName, MaxRows: AxisName> {
    pub slot_eb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]>,
    pub word_eb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]>,
    pub rounds_hbm: HbmTensor<i32, Chips4, m![1 # 8]>,
}

pub(super) fn order_groups<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    Layers: AxisName,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    count: CountDm<Chips4, Experts>,
    layer: usize,
    plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
) -> OrderedSlots<Experts, LocalRows, MaxRows> {
    let blk_shift = const { MaxRows::SIZE.trailing_zeros() as i32 };
    let blk_mask = const { (MaxRows::SIZE - 1) as i32 };

    let count_hbm: HbmTensor<i32, Chips4, m![Experts, 1 # 8]> = count.to_hbm(&mut device.tdma);
    drop(count);
    let c = compact_lane0::<Experts>(device, count_hbm.view());
    drop(count_hbm);

    let iota_dm: Lone<Chips4, m![Experts]> = consts.expert_iota.to_dm(&mut device.tdma);
    let iota = lone_vrf::<Experts>(device, &iota_dm);

    let nf = lone_fxp::<Experts>(device, &c, FxpBinaryOp::LogicRightShift, blk_shift);
    let nb: Lone<Chips4, m![Experts]> = device
        .main
        .begin(c.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, blk_mask)
        .vector_fxp(FxpBinaryOp::LogicRightShift, blk_shift)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let rem: Lone<Chips4, m![Experts]> = device
        .main
        .begin(c.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, blk_mask)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();

    let kf = lone_keyed::<Experts>(device, &c, &iota);
    let kr = lone_keyed::<Experts>(device, &rem, &iota);
    drop(rem);

    let p = ahead_rank::<Experts>(device, &kf, Some(&nf));
    drop(kf);
    let rank = ahead_rank::<Experts>(device, &kr, None);
    drop(kr);

    let nft_dm = lone_reduce::<Experts>(device, &nf, IntraSliceReduceOpI32::AddSat);
    let live_tot = lone_reduce::<Experts>(device, &nb, IntraSliceReduceOpI32::AddSat);
    let most_dm = lone_reduce::<Experts>(device, &nb, IntraSliceReduceOpI32::Max);
    let rounds_hbm: HbmTensor<i32, Chips4, m![1 # 8]> = most_dm.to_hbm(&mut device.tdma);
    drop(most_dm);

    let active_g_dm: Lone<Chips4, m![1 # 8]> = device
        .main
        .begin(live_tot.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (E8::SIZE - 1) as i32 })
        .vector_fxp(
            FxpBinaryOp::LogicRightShift,
            const { E8::SIZE.trailing_zeros() as i32 },
        )
        .vector_clip(ClipBinaryOpI32::Min, MaxGroups::SIZE as i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(live_tot);
    unsafe { active_g_dm.view().reshape::<Chips4, OneCl, OneSl, m![E8]>() }.to_hbm_view(
        &mut device.tdma,
        unsafe {
            plan.active_groups
                .view_mut()
                .reshape::<Chips4, m![Layers, E8]>()
        }
        .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, E8]>(layer),
    );
    drop(active_g_dm);

    let nft_vrf: LoneOp<Chips4, m![1 # 8]> = device
        .sub
        .begin(nft_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    drop(nft_dm);

    let tail: Lone<Chips4, m![Experts]> = device
        .main
        .begin(rank.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &nft_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(rank);
    drop(nft_vrf);

    let p_op = lone_vrf::<Experts>(device, &p);
    drop(p);
    let base_full: Lone<Chips4, m![Experts]> = device
        .main
        .begin(nf.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &p_op)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(p_op);

    let max_live_slots = (MaxGroups::SIZE * E8::SIZE) as i32;
    let dump_slot_e: Lone<Chips4, m![Experts]> = device
        .main
        .begin(iota_dm.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, (E8::SIZE - 1) as i32)
        .vector_fxp(FxpBinaryOp::AddFxp, max_live_slots)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    drop(iota_dm);

    let nfo = lone_vrf::<Experts>(device, &nf);
    let nbo = lone_vrf::<Experts>(device, &nb);
    let base_op = lone_vrf::<Experts>(device, &base_full);
    let tail_op = lone_vrf::<Experts>(device, &tail);
    let dump_op = lone_vrf::<Experts>(device, &dump_slot_e);
    drop(nf);
    drop(nb);
    drop(base_full);
    drop(tail);
    drop(dump_slot_e);

    let grid: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> =
        consts.expert_grid.to_dm(&mut device.tdma);

    let less_nf: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(grid.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &nfo)
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(nfo);

    let full_g = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let nonfull_g = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let slot_raw: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(less_nf.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(nonfull_g, 0))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(full_g, &base_op))
        .vector_clip(ClipBinaryOpI32::AddFxp, Branched::rf(nonfull_g, &tail_op))
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(less_nf);
    drop(base_op);
    drop(tail_op);

    let less_nb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(grid.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &nbo)
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(nbo);

    let dead_bump: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(less_nb.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(nonfull_g, max_live_slots),
        )
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(less_nb);

    let slot_tagged: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin_interleaved::<PlanI2, _, _, _, _, _>(slot_raw.view(), dead_bump.view())
        .fetch::<m![Experts, PlanI2], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts, PlanI2], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_unzip::<PlanI2, m![Experts]>()
        .vector_fxp_zip(FxpBinaryOp::AddFxp)
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(slot_raw);
    drop(dead_bump);

    let oob_g = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
    let slot_eb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(slot_tagged.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(max_live_slots),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(oob_g, 0))
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(oob_g, &dump_op))
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(slot_tagged);
    drop(dump_op);

    let c_op = lone_vrf::<Experts>(device, &c);
    drop(c);
    let rows_eb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(grid.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, blk_shift)
        .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, &c_op)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_clip(ClipBinaryOpI32::Min, MaxRows::SIZE as i32)
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(c_op);
    drop(grid);

    let word_eb: Lone<Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> = device
        .main
        .begin(rows_eb.view())
        .fetch::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .collect::<m![Experts], m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, 8)
        .vector_logic(LogicBinaryOpI32::BitOr, &iota)
        .vector_final()
        .commit_trim::<m![{ ListBlocks<LocalRows, MaxRows> }]>()
        .commit();
    drop(rows_eb);
    drop(iota);

    OrderedSlots {
        slot_eb,
        word_eb,
        rounds_hbm,
    }
}
