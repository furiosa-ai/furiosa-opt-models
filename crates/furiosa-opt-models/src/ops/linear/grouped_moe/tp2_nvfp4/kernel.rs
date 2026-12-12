//! Zero-phi 2-buffer ping-pong `TP2 E4` NVFP4 MoE layer driver.

use furiosa_opt_std::prelude::*;

use super::compute::scatter_bf16;
use super::restore::{land_x, load_cs, make_shift_dm, restore_all, scales_all};
use super::step::LayerCtx;
use super::{
    AllW, B1, ContribDm, Cs8, DispatchPlanE4, E4, Fw, Kh, LayeredTp2Nvfp4, PairActFp8,
    PairSlotTableBf16, Q55, RowsDm,
};

/// Runs layer `layer` of `TP2-local E4` (`Inter_local = 1,024`) into BF16 `slots`.
#[allow(clippy::too_many_arguments)]
pub fn run_tp2_layer<
    Layers: AxisName,
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    PairRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
    const SHIFT_DOWN: bool,
>(
    device: &mut Device,
    weights: &LayeredTp2Nvfp4<Layers, Experts, Chips>,
    layer: usize,
    x8: &PairActFp8<PairRows, Chips>,
    plan: &DispatchPlanE4<Layers, MaxGroups, MaxRows, Chips>,
    slots: &mut PairSlotTableBf16<Slots, Chips>,
) {
    const {
        assert!(Experts::SIZE >= E4::SIZE && Experts::SIZE.is_multiple_of(E4::SIZE));
        assert!(MaxRows::SIZE == 512);
    }
    let active_t: HbmTensor<i32, Chips, m![E4]> = unsafe {
        plan.active_groups
            .view()
            .reshape::<Chips, m![Layers, E4]>()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, E4]>(layer)
            .alias()
    };
    let n_groups = active_t.extent::<m![MaxGroups]>();
    if n_groups == 0 {
        return;
    }

    let layer_tbl: HbmTensor<i8, Chips, m![Experts, Fw / 32 % 2, Kh, Q55, B1]> = unsafe {
        weights
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Fw / 32 % 2, Kh, Q55, B1]>(
                layer,
            )
            .alias()
    };

    let mut cs_a: Cs8<Chips> = DmTensor::new();
    let mut cs_b: Cs8<Chips> = DmTensor::new();
    let mut w_a: AllW<Chips> = DmTensor::new();
    let mut w_b: AllW<Chips> = DmTensor::new();
    let mut rows: RowsDm<MaxRows, Chips> = DmTensor::new();
    let mut out: ContribDm<MaxRows, Chips> = DmTensor::new();

    let ctx_init = LayerCtx {
        layer_tbl: &layer_tbl,
        x8,
        plan,
        layer,
        shift_dm: None,
    };
    load_cs::<Experts, Chips>(device, &layer_tbl, &ctx_init.exp_off(0), &mut cs_a);
    land_x::<PairRows, MaxRows, Chips>(
        device,
        x8,
        &ctx_init.gather(0),
        &ctx_init.lens(0),
        &mut rows,
    );
    let shift_dm = if const { SHIFT_DOWN } {
        Some(make_shift_dm::<Chips>(device, &cs_a))
    } else {
        None
    };
    let ctx = LayerCtx {
        layer_tbl: &layer_tbl,
        x8,
        plan,
        layer,
        shift_dm: shift_dm.as_ref(),
    };
    {
        let sc0 = scales_all::<Chips>(device, &cs_a);
        restore_all::<Chips, SHIFT_DOWN>(device, &cs_a, &sc0, ctx.shift_dm, &mut w_a);
    }

    if n_groups == 1 {
        ctx.step_group::<Slots, SHIFT_DOWN, false, false, false>(
            device, 0, &mut cs_a, &cs_b, &w_a, &mut w_b, &mut rows, &mut out, slots,
        );
        scatter_bf16::<MaxRows, Slots, Chips>(
            device,
            &out,
            slots,
            &ctx.scatter(0),
            ctx.quarters(0),
        );
    } else if n_groups == 2 {
        load_cs::<Experts, Chips>(device, &layer_tbl, &ctx.exp_off(1), &mut cs_b);
        ctx.step_group::<Slots, SHIFT_DOWN, false, true, false>(
            device, 0, &mut cs_a, &cs_b, &w_a, &mut w_b, &mut rows, &mut out, slots,
        );
        ctx.step_group::<Slots, SHIFT_DOWN, true, false, false>(
            device, 1, &mut cs_b, &cs_a, &w_b, &mut w_a, &mut rows, &mut out, slots,
        );
        scatter_bf16::<MaxRows, Slots, Chips>(
            device,
            &out,
            slots,
            &ctx.scatter(1),
            ctx.quarters(1),
        );
    } else {
        load_cs::<Experts, Chips>(device, &layer_tbl, &ctx.exp_off(1), &mut cs_b);
        ctx.step_group::<Slots, SHIFT_DOWN, false, true, true>(
            device, 0, &mut cs_a, &cs_b, &w_a, &mut w_b, &mut rows, &mut out, slots,
        );
        let mid_pairs = (n_groups - 3) / 2;
        for p in 0..mid_pairs {
            let g1 = 1 + p * 2;
            ctx.step_group::<Slots, SHIFT_DOWN, true, true, true>(
                device, g1, &mut cs_b, &cs_a, &w_b, &mut w_a, &mut rows, &mut out, slots,
            );
            ctx.step_group::<Slots, SHIFT_DOWN, true, true, true>(
                device,
                g1 + 1,
                &mut cs_a,
                &cs_b,
                &w_a,
                &mut w_b,
                &mut rows,
                &mut out,
                slots,
            );
        }
        let rem = 1 + mid_pairs * 2;
        if rem + 2 == n_groups {
            ctx.step_group::<Slots, SHIFT_DOWN, true, true, false>(
                device, rem, &mut cs_b, &cs_a, &w_b, &mut w_a, &mut rows, &mut out, slots,
            );
            ctx.step_group::<Slots, SHIFT_DOWN, true, false, false>(
                device,
                rem + 1,
                &mut cs_a,
                &cs_b,
                &w_a,
                &mut w_b,
                &mut rows,
                &mut out,
                slots,
            );
            scatter_bf16::<MaxRows, Slots, Chips>(
                device,
                &out,
                slots,
                &ctx.scatter(rem + 1),
                ctx.quarters(rem + 1),
            );
        } else {
            ctx.step_group::<Slots, SHIFT_DOWN, true, true, true>(
                device, rem, &mut cs_b, &cs_a, &w_b, &mut w_a, &mut rows, &mut out, slots,
            );
            ctx.step_group::<Slots, SHIFT_DOWN, true, true, false>(
                device,
                rem + 1,
                &mut cs_a,
                &cs_b,
                &w_a,
                &mut w_b,
                &mut rows,
                &mut out,
                slots,
            );
            ctx.step_group::<Slots, SHIFT_DOWN, true, false, false>(
                device,
                rem + 2,
                &mut cs_b,
                &cs_a,
                &w_b,
                &mut w_a,
                &mut rows,
                &mut out,
                slots,
            );
            scatter_bf16::<MaxRows, Slots, Chips>(
                device,
                &out,
                slots,
                &ctx.scatter(rem + 2),
                ctx.quarters(rem + 2),
            );
        }
    }
}
