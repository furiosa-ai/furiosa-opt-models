//! Checkpoint-exact `TP4 E8` executor (`ActRows8E8`, `swiglu_limit = 10.0`, `SlotTableFp8`).

use furiosa_opt_std::prelude::*;

use super::exact_ops::{
    SWIGLU_CLAMP_LIMIT, activate_clamped, down_fp8, plan_b, plan_dn, plan_gather, plan_gu,
    plan_lens, plan_q, plan_scatter, scatter_fp8,
};
use super::kernel::{
    down_hold, gateup, hold_x, land_x8, load_dn, load_gu, load_scalar_dred, load_scalar_pair,
    load_scales_dn, load_scales_gu, restore_dn, restore_gu,
};
use super::{
    ActDm, ActRows8E8, B1, ClusterE8, ContribFp8Dm, CsDn, CsGu, DispatchPlanE8, DownF8, E8, Fh512,
    GateUpF8, Kh, LayeredDnE8, LayeredGuE8, Own, Q18, Q37, Rows8Dm, SlotTableFp8, SumsDm,
};

impl ClusterE8 {
    /// Preloads group-0 gate-up + down NVFP4 weights during `Broadcast<4>` (`0` `StoTab` barrier).
    #[allow(clippy::too_many_arguments)]
    pub fn preload_g0<
        Layers: AxisName,
        PlanLayers: AxisName,
        Experts: AxisName,
        MaxGroups: AxisName,
        MaxRows: AxisName,
        Chips: M + 'static,
    >(
        &self,
        device: &mut Device,
        gu_layers: &LayeredGuE8<Layers, Experts, Chips>,
        dn_layers: &LayeredDnE8<Layers, Experts, Chips>,
        layer: usize,
        plan: &DispatchPlanE8<PlanLayers, MaxGroups, MaxRows, Chips>,
        plan_layer: usize,
        gu0: &mut CsGu<Chips>,
        dn0: &mut CsDn<Chips>,
    ) {
        let active_t: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.active_groups
                .view()
                .reshape::<Chips, m![PlanLayers, E8]>()
                .tile::<m![PlanLayers], 1, m![PlanLayers = 1 # PlanLayers, E8]>(plan_layer)
                .alias()
        };
        if active_t.extent::<m![MaxGroups]>() == 0 {
            return;
        }
        let gu_layer: HbmTensor<i8, Chips, m![Experts, Kh, Q37, B1]> = unsafe {
            gu_layers
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Kh, Q37, B1]>(layer)
                .alias()
        };
        let dn_layer: HbmTensor<i8, Chips, m![Experts, Own, Fh512 / 64, Q18, B1]> = unsafe {
            dn_layers
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Own, Fh512 / 64, Q18, B1]>(
                    layer,
                )
                .alias()
        };
        let off_gu0: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.gu_offsets
                .view()
                .tile::<m![PlanLayers], 1, m![PlanLayers = 1 # PlanLayers, MaxGroups, E8]>(plan_layer)
                .tile::<m![MaxGroups], 1, m![PlanLayers = 1 # PlanLayers, MaxGroups = 1 # MaxGroups, E8]>(0)
                .alias()
        };
        let off_dn0: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.dn_offsets
                .view()
                .tile::<m![PlanLayers], 1, m![PlanLayers = 1 # PlanLayers, MaxGroups, E8]>(plan_layer)
                .tile::<m![MaxGroups], 1, m![PlanLayers = 1 # PlanLayers, MaxGroups = 1 # MaxGroups, E8]>(0)
                .alias()
        };
        load_gu::<Experts, Chips>(device, &gu_layer, &off_gu0, gu0);
        load_dn::<Experts, Chips>(device, &dn_layer, &off_dn0, dn0);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_exact<
        Layers: AxisName,
        PlanLayers: AxisName,
        Experts: AxisName,
        MaxGroups: AxisName,
        MaxRows: AxisName,
        GlobalRows: AxisName,
        Slots: AxisName,
        Chips: M + 'static,
    >(
        &self,
        device: &mut Device,
        gu_layers: &LayeredGuE8<Layers, Experts, Chips>,
        dn_layers: &LayeredDnE8<Layers, Experts, Chips>,
        layer: usize,
        x8: &ActRows8E8<GlobalRows, Chips>,
        plan: &DispatchPlanE8<PlanLayers, MaxGroups, MaxRows, Chips>,
        plan_layer: usize,
        mut gu_a: CsGu<Chips>,
        dn0: CsDn<Chips>,
        act_scale: f32,
        slot_scale: f32,
        slots: &mut SlotTableFp8<Slots, Chips>,
    ) {
        const {
            assert!(Experts::SIZE >= E8::SIZE && Experts::SIZE.is_multiple_of(E8::SIZE));
            assert!(MaxRows::SIZE == 512);
        }
        let active_t: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.active_groups
                .view()
                .reshape::<Chips, m![PlanLayers, E8]>()
                .tile::<m![PlanLayers], 1, m![PlanLayers = 1 # PlanLayers, E8]>(plan_layer)
                .alias()
        };
        let n_groups = active_t.extent::<m![MaxGroups]>();
        if n_groups == 0 {
            drop(gu_a);
            drop(dn0);
            return;
        }
        let gu_layer: HbmTensor<i8, Chips, m![Experts, Kh, Q37, B1]> = unsafe {
            gu_layers
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Kh, Q37, B1]>(layer)
                .alias()
        };
        let dn_layer: HbmTensor<i8, Chips, m![Experts, Own, Fh512 / 64, Q18, B1]> = unsafe {
            dn_layers
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Own, Fh512 / 64, Q18, B1]>(
                    layer,
                )
                .alias()
        };
        let mut gu_b = CsGu::<Chips>::new();
        let (mut r8_a, mut r8_b) = (
            Rows8Dm::<MaxRows, Chips>::new(),
            Rows8Dm::<MaxRows, Chips>::new(),
        );
        let (mut out_a, mut out_b) = (
            ContribFp8Dm::<MaxRows, Chips>::new(),
            ContribFp8Dm::<MaxRows, Chips>::new(),
        );

        let run_group = |dev: &mut Device,
                         g: usize,
                         has_prev: bool,
                         has_next: bool,
                         gu_cur: &CsGu<Chips>,
                         cur_dn: CsDn<Chips>,
                         gu_next: &mut CsGu<Chips>,
                         r8_cur: &Rows8Dm<MaxRows, Chips>,
                         r8_next: &mut Rows8Dm<MaxRows, Chips>,
                         out_prev: &ContribFp8Dm<MaxRows, Chips>,
                         out_cur: &mut ContribFp8Dm<MaxRows, Chips>,
                         slots: &mut SlotTableFp8<Slots, Chips>| {
            let quarters = plan_q(plan, plan_layer, g);
            let blocks64 = plan_b(plan, plan_layer, g);
            let mut w_gu: GateUpF8<Chips> = DmTensor::new();
            let (held, gu_sc, d_sc) = {
                let sc_gu = load_scales_gu::<Chips>(dev, gu_cur);
                restore_gu::<Chips>(dev, gu_cur, &sc_gu, &mut w_gu);
                drop(sc_gu);
                let gsc = load_scalar_pair::<MaxRows, Chips>(dev, gu_cur);
                let dsc = load_scalar_dred::<MaxRows, Chips, 130>(dev, gu_cur);
                let h = hold_x::<MaxRows, Chips>(dev, r8_cur, blocks64);
                (h, gsc, dsc)
            };
            if has_prev {
                scatter_fp8::<MaxRows, Slots, Chips>(
                    dev,
                    out_prev,
                    slots,
                    &plan_scatter(plan, plan_layer, g - 1),
                    plan_b(plan, plan_layer, g - 1),
                );
            }
            let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
            gateup::<MaxRows, Chips>(
                dev,
                &w_gu,
                &held,
                &gu_sc,
                SWIGLU_CLAMP_LIMIT,
                &mut sums,
                quarters,
            );
            drop(gu_sc);
            drop(held);
            drop(w_gu);
            if has_next {
                land_x8::<GlobalRows, MaxRows, Chips>(
                    dev,
                    x8,
                    &plan_gather(plan, plan_layer, g + 1),
                    &plan_lens(plan, plan_layer, g + 1),
                    r8_next,
                );
                load_gu::<Experts, Chips>(
                    dev,
                    &gu_layer,
                    &plan_gu(plan, plan_layer, g + 1),
                    gu_next,
                );
            }
            let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
            {
                let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
                activate_clamped::<MaxRows, Chips>(
                    dev, &sums, &mut silu, &mut act, act_scale, quarters,
                );
            }
            drop(sums);
            let mut w_dn: DownF8<Chips> = DmTensor::new();
            let dheld = {
                let sc_dn = load_scales_dn::<Chips>(dev, &cur_dn);
                restore_dn::<Chips>(dev, &cur_dn, &sc_dn, &mut w_dn);
                let dh = down_hold::<MaxRows, Chips>(dev, &act, quarters);
                drop(sc_dn);
                dh
            };
            drop(cur_dn);
            down_fp8::<MaxRows, Chips>(dev, &w_dn, &dheld, &d_sc, slot_scale, out_cur, quarters);
            drop(dheld);
            drop(act);
            drop(w_dn);
        };

        land_x8::<GlobalRows, MaxRows, Chips>(
            device,
            x8,
            &plan_gather(plan, plan_layer, 0),
            &plan_lens(plan, plan_layer, 0),
            &mut r8_a,
        );
        run_group(
            device,
            0,
            false,
            n_groups > 1,
            &gu_a,
            dn0,
            &mut gu_b,
            &r8_a,
            &mut r8_b,
            &out_b,
            &mut out_a,
            slots,
        );

        let rem = n_groups - 1;
        let pairs = rem / 2;
        for p in 0..pairs {
            let g1 = 1 + p * 2;
            let g2 = g1 + 1;
            let mut dn1: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(device, &dn_layer, &plan_dn(plan, plan_layer, g1), &mut dn1);
            run_group(
                device, g1, true, true, &gu_b, dn1, &mut gu_a, &r8_b, &mut r8_a, &out_a,
                &mut out_b, slots,
            );
            let mut dn2: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(device, &dn_layer, &plan_dn(plan, plan_layer, g2), &mut dn2);
            run_group(
                device,
                g2,
                true,
                g2 + 1 < n_groups,
                &gu_a,
                dn2,
                &mut gu_b,
                &r8_a,
                &mut r8_b,
                &out_b,
                &mut out_a,
                slots,
            );
        }
        if rem % 2 == 1 {
            let last = n_groups - 1;
            let mut dn_last: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(
                device,
                &dn_layer,
                &plan_dn(plan, plan_layer, last),
                &mut dn_last,
            );
            run_group(
                device, last, true, false, &gu_b, dn_last, &mut gu_a, &r8_b, &mut r8_a, &out_a,
                &mut out_b, slots,
            );
            scatter_fp8::<MaxRows, Slots, Chips>(
                device,
                &out_b,
                slots,
                &plan_scatter(plan, plan_layer, last),
                plan_b(plan, plan_layer, last),
            );
        } else {
            let last = n_groups - 1;
            scatter_fp8::<MaxRows, Slots, Chips>(
                device,
                &out_a,
                slots,
                &plan_scatter(plan, plan_layer, last),
                plan_b(plan, plan_layer, last),
            );
        }
    }
}
