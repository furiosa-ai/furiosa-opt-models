//! Stage 4a: Runtime-round scatter and `gather_offsets` / `scatter_offsets` transposition.

use furiosa_opt_std::prelude::*;

use super::meta::emit_meta;
use super::order::OrderedSlots;
use super::{
    Chips4, ExpCl, ExpSl, FlatSlots, GPlus1, ListBlocks, ListDm, Lone, PlanBlk8,
    PlanBuilderE8Constants, PlanBuilderE8Workspace, PlanListBlocks, PlanRow64,
};
use crate::ops::linear::grouped_moe::cluster_nvfp4_e8::{DispatchPlanE8, E8};

fn block_major<E: AxisName, B: AxisName>(
    device: &mut Device,
    v: &Lone<Chips4, m![E, B]>,
) -> Lone<Chips4, m![B, E]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![B, E], m![1 # 8]>()
        .collect::<m![B, E], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![B, E / 2], m![E % 2 # 8]>()
        .commit_trim::<m![E % 2]>()
        .commit()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn place_plan<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    Layers: AxisName,
>(
    device: &mut Device,
    consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
    ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    ordered: OrderedSlots<Experts, LocalRows, MaxRows>,
    dispatch_list: ListDm<Chips4, Experts, LocalRows>,
    scatter_list: ListDm<Chips4, Experts, LocalRows>,
    layer: usize,
    plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
) {
    let OrderedSlots {
        slot_eb,
        word_eb,
        rounds_hbm,
    } = ordered;

    let word_eb_hbm: HbmTensor<i32, Chips4, m![Experts, { ListBlocks<LocalRows, MaxRows> }]> =
        word_eb.to_hbm(&mut device.tdma);
    drop(word_eb);
    let word_exp_dm: DmTensor<
        i32,
        Chips4,
        ExpCl<Experts>,
        ExpSl<Experts>,
        m![{ ListBlocks<LocalRows, MaxRows> }],
    > = word_eb_hbm.to_dm(&mut device.tdma);
    drop(word_eb_hbm);
    let word_exp_pad: DmTensor<
        i32,
        Chips4,
        ExpCl<Experts>,
        ExpSl<Experts>,
        m![{ ListBlocks<LocalRows, MaxRows> }, PlanBlk8, 1 # 8],
    > = device
        .main
        .begin(word_exp_dm.view())
        .fetch::<m![{ ListBlocks<LocalRows, MaxRows> }, PlanBlk8], m![1 # 8]>()
        .collect::<m![{ ListBlocks<LocalRows, MaxRows> }, PlanBlk8], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(word_exp_dm);
    let word_exp_r64: DmTensor<
        i32,
        Chips4,
        ExpCl<Experts>,
        ExpSl<Experts>,
        m![{ ListBlocks<LocalRows, MaxRows> }, PlanRow64],
    > = unsafe { word_exp_pad.reshape() };

    let slot_bm = block_major::<Experts, PlanListBlocks<LocalRows, MaxRows>>(device, &slot_eb);
    drop(slot_eb);

    let word_shift = const { (PlanRow64::SIZE * 4).trailing_zeros() as i32 };
    let gather_shift = const { (MaxRows::SIZE * 4).trailing_zeros() as i32 };

    let at_word_dm: Lone<Chips4, m![{ ListBlocks<LocalRows, MaxRows> }, Experts]> = device
        .main
        .begin(slot_bm.view())
        .fetch::<m![{ ListBlocks<LocalRows, MaxRows> }, Experts / 8], m![Experts % 8]>()
        .collect::<m![{ ListBlocks<LocalRows, MaxRows> }, Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, word_shift)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let at_word_hbm: HbmTensor<i32, Chips4, m![{ ListBlocks<LocalRows, MaxRows> }, Experts]> =
        at_word_dm.to_hbm(&mut device.tdma);
    drop(at_word_dm);

    let at_gather_dm: Lone<Chips4, m![{ ListBlocks<LocalRows, MaxRows> }, Experts]> = device
        .main
        .begin(slot_bm.view())
        .fetch::<m![{ ListBlocks<LocalRows, MaxRows> }, Experts / 8], m![Experts % 8]>()
        .collect::<m![{ ListBlocks<LocalRows, MaxRows> }, Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, gather_shift)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let at_gather_hbm: HbmTensor<i32, Chips4, m![{ ListBlocks<LocalRows, MaxRows> }, Experts]> =
        at_gather_dm.to_hbm(&mut device.tdma);
    drop(at_gather_dm);
    drop(slot_bm);

    consts
        .blank_words
        .view()
        .to_hbm_view(&mut device.tdma, ws.words_ws.view_mut());
    consts
        .blank_gather
        .view()
        .to_hbm_view(&mut device.tdma, unsafe {
            ws.gather_ws
                .view_mut()
                .reshape::<Chips4, m![MaxGroups #{!} ({ GPlus1<MaxGroups> }), E8, MaxRows]>()
        });
    consts
        .blank_scatter
        .view()
        .to_hbm_view(&mut device.tdma, unsafe {
            ws.scatter_ws
                .view_mut()
                .reshape::<Chips4, m![MaxGroups #{!} ({ GPlus1<MaxGroups> }), E8, MaxRows]>()
        });

    let n_rounds = rounds_hbm.extent::<m![{ ListBlocks<LocalRows, MaxRows> }]>();
    for b in 0..n_rounds {
        let idx_w: HbmTensor<i32, Chips4, m![Experts]> = unsafe {
            at_word_hbm
                .view()
                .tile::<
                    m![{ ListBlocks<LocalRows, MaxRows> }],
                    1,
                    m![{ ListBlocks<LocalRows, MaxRows> } = 1 # ({ ListBlocks<LocalRows, MaxRows> }), Experts],
                >(b)
                .alias()
        };
        let w_src = word_exp_r64.view().tile::<
            m![{ ListBlocks<LocalRows, MaxRows> }],
            1,
            m![{ ListBlocks<LocalRows, MaxRows> } = 1 # ({ ListBlocks<LocalRows, MaxRows> }), PlanRow64],
        >(b);
        unsafe {
            ws.words_ws
                .view_mut()
                .reshape::<Chips4, m![{ FlatSlots<MaxGroups> }, PlanRow64]>()
        }
        .scatter::<m![{ FlatSlots<MaxGroups> }], m![PlanRow64]>()
        .by_byte_offsets::<m![Experts]>(idx_w.view())
        .from_dm_view(&mut device.tdma, w_src);

        let idx_g: HbmTensor<i32, Chips4, m![Experts]> = unsafe {
            at_gather_hbm
                .view()
                .tile::<
                    m![{ ListBlocks<LocalRows, MaxRows> }],
                    1,
                    m![{ ListBlocks<LocalRows, MaxRows> } = 1 # ({ ListBlocks<LocalRows, MaxRows> }), Experts],
                >(b)
                .alias()
        };
        let dv = unsafe {
            dispatch_list
                .view()
                .reshape::<
                    Chips4,
                    ExpCl<Experts>,
                    ExpSl<Experts>,
                    m![{ ListBlocks<LocalRows, MaxRows> }, MaxRows],
                >()
                .tile::<
                    m![{ ListBlocks<LocalRows, MaxRows> }],
                    1,
                    m![{ ListBlocks<LocalRows, MaxRows> } = 1 # ({ ListBlocks<LocalRows, MaxRows> }), MaxRows],
                >(b)
        };
        unsafe {
            ws.gather_ws
                .view_mut()
                .reshape::<Chips4, m![{ FlatSlots<MaxGroups> }, MaxRows]>()
        }
        .scatter::<m![{ FlatSlots<MaxGroups> }], m![MaxRows]>()
        .by_byte_offsets::<m![Experts]>(idx_g.view())
        .from_dm_view(&mut device.tdma, dv);

        let sv = unsafe {
            scatter_list
                .view()
                .reshape::<
                    Chips4,
                    ExpCl<Experts>,
                    ExpSl<Experts>,
                    m![{ ListBlocks<LocalRows, MaxRows> }, MaxRows],
                >()
                .tile::<
                    m![{ ListBlocks<LocalRows, MaxRows> }],
                    1,
                    m![{ ListBlocks<LocalRows, MaxRows> } = 1 # ({ ListBlocks<LocalRows, MaxRows> }), MaxRows],
                >(b)
        };
        unsafe {
            ws.scatter_ws
                .view_mut()
                .reshape::<Chips4, m![{ FlatSlots<MaxGroups> }, MaxRows]>()
        }
        .scatter::<m![{ FlatSlots<MaxGroups> }], m![MaxRows]>()
        .by_byte_offsets::<m![Experts]>(idx_g.view())
        .from_dm_view(&mut device.tdma, sv);
    }
    drop(word_exp_r64);
    drop(dispatch_list);
    drop(scatter_list);
    drop(at_word_hbm);
    drop(at_gather_hbm);
    drop(rounds_hbm);

    unsafe {
        ws.gather_ws
            .view()
            .reshape::<Chips4, m![MaxGroups # ({ GPlus1<MaxGroups> }), E8, MaxRows]>()
    }
    .to_hbm_view(
        &mut device.tdma,
        plan.gather_offsets
            .view_mut()
            .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, MaxGroups, E8, MaxRows]>(layer),
    );

    let sc_t: DmTensor<
        i32,
        Chips4,
        m![E8 / 4],
        m![E8 % 4, MaxRows / 64 # 64],
        m![MaxGroups, MaxRows % 64],
    > = unsafe {
        ws.scatter_ws.view().reshape::<
            Chips4,
            m![MaxGroups # ({ GPlus1<MaxGroups> }), E8, MaxRows / 64, MaxRows % 64],
        >()
    }
    .to_dm(&mut device.tdma);
    sc_t.view().to_hbm_view(
        &mut device.tdma,
        plan.scatter_offsets.view_mut().tile::<
            m![Layers],
            1,
            m![Layers = 1 #{!} Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64],
        >(layer),
    );
    drop(sc_t);

    emit_meta::<MaxGroups, MaxRows, LocalRows, Layers>(device, ws, layer, plan);
}
