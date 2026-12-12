//! Checkpoint-exact `TP4 E8` executor (`ActRows8E8`, `swiglu_limit = 10.0`, `SlotTableBf16`).

use furiosa_opt_std::prelude::*;

use super::exact_ops::{activate_clamped, down_bf16, scatter_bf16};
use super::kernel::{
    down_hold, gateup, hold_x, land_x8, load_dn, load_gu, load_scalar, load_scalar_dred,
    load_scales_dn, load_scales_gu, restore_dn, restore_gu,
};
use super::{
    ActDm, ActRows8E8, B1, ClusterE8, ContribBf16Dm, CsDn, CsGu, DispatchPlanE8, DownF8, E8, Fh512,
    GateUpF8, Kh, LayerGroups, LayeredDnE8, LayeredGuE8, Own, Q18, Q37, Rows8Dm, SlotTableBf16,
    SumsDm,
};

impl ClusterE8 {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_exact<
        Layers: AxisName,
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
        plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
        slots: &mut SlotTableBf16<Slots, Chips>,
    ) {
        const {
            assert!(Experts::SIZE >= E8::SIZE && Experts::SIZE.is_multiple_of(E8::SIZE));
            assert!(MaxRows::SIZE == 512);
        }
        let active_t: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.active_groups
                .view()
                .reshape::<Chips, m![Layers, E8]>()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, E8]>(layer)
                .alias()
        };
        let n_groups = active_t.extent::<m![MaxGroups]>();
        if n_groups == 0 {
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
        let get_gu = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
            unsafe {
                plan.gu_offsets
                    .view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                    .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(
                        g,
                    )
                    .alias()
            }
        };
        let get_dn = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
            unsafe {
                plan.dn_offsets
                    .view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                    .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(
                        g,
                    )
                    .alias()
            }
        };
        let get_gather = |g: usize| -> HbmTensor<i32, Chips, m![E8, MaxRows]> {
            unsafe {
                plan.gather_offsets
                    .view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8, MaxRows]>(layer)
                    .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8, MaxRows]>(g)
                    .alias()
            }
        };
        let get_scatter = |g: usize| -> HbmTensor<i32, Chips, m![MaxRows / 64, E8, MaxRows % 64]> {
            unsafe {
                plan.scatter_offsets
                    .view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64]>(layer)
                    .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, MaxRows / 64, E8, MaxRows % 64]>(g)
                    .alias()
            }
        };
        let get_lens = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
            unsafe {
                plan.row_lens
                    .view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                    .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(
                        g,
                    )
                    .alias()
            }
        };
        let get_q = |g: usize| -> usize {
            let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
                plan.group_quarters
                    .view()
                    .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
                    .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                        { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                            # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                        E8
                    ]>(layer * MaxGroups::SIZE + g)
                    .alias()
            };
            t.extent::<m![MaxRows / 32]>()
        };
        let get_b = |g: usize| -> usize {
            let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
                plan.group_blocks
                    .view()
                    .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
                    .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                        { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                            # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                        E8
                    ]>(layer * MaxGroups::SIZE + g)
                    .alias()
            };
            t.extent::<m![MaxRows / 64]>()
        };

        let (mut gu_a, mut gu_b) = (CsGu::<Chips>::new(), CsGu::<Chips>::new());
        let (mut r8_a, mut r8_b) = (
            Rows8Dm::<MaxRows, Chips>::new(),
            Rows8Dm::<MaxRows, Chips>::new(),
        );
        let (mut out_a, mut out_b) = (
            ContribBf16Dm::<MaxRows, Chips>::new(),
            ContribBf16Dm::<MaxRows, Chips>::new(),
        );

        load_gu::<Experts, Chips>(device, &gu_layer, &get_gu(0), &mut gu_a);
        land_x8::<GlobalRows, MaxRows, Chips>(device, x8, &get_gather(0), &get_lens(0), &mut r8_a);

        let run_group = |dev: &mut Device,
                         g: usize,
                         has_prev: bool,
                         has_next: bool,
                         gu_cur: &CsGu<Chips>,
                         gu_next: &mut CsGu<Chips>,
                         r8_cur: &Rows8Dm<MaxRows, Chips>,
                         r8_next: &mut Rows8Dm<MaxRows, Chips>,
                         out_prev: &ContribBf16Dm<MaxRows, Chips>,
                         out_cur: &mut ContribBf16Dm<MaxRows, Chips>,
                         slots: &mut SlotTableBf16<Slots, Chips>| {
            let quarters = get_q(g);
            let blocks64 = get_b(g);
            let mut cur_dn: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(dev, &dn_layer, &get_dn(g), &mut cur_dn);

            let mut w_gu: GateUpF8<Chips> = DmTensor::new();
            let held = {
                let sc_gu = load_scales_gu::<Chips>(dev, gu_cur);
                restore_gu::<Chips>(dev, gu_cur, &sc_gu, &mut w_gu);
                drop(sc_gu);
                hold_x::<MaxRows, Chips>(dev, r8_cur, blocks64)
            };
            if has_prev {
                scatter_bf16::<MaxRows, Slots, Chips>(
                    dev,
                    out_prev,
                    slots,
                    &get_scatter(g - 1),
                    get_b(g - 1),
                );
            }
            let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
            gateup::<MaxRows, Chips>(dev, &w_gu, &held, &mut sums, quarters);
            let g_sc = load_scalar::<MaxRows, Chips, 128>(dev, gu_cur);
            let u_sc = load_scalar::<MaxRows, Chips, 129>(dev, gu_cur);
            let d_sc = load_scalar_dred::<MaxRows, Chips, 130>(dev, gu_cur);
            drop(held);
            drop(w_gu);
            if has_next {
                land_x8::<GlobalRows, MaxRows, Chips>(
                    dev,
                    x8,
                    &get_gather(g + 1),
                    &get_lens(g + 1),
                    r8_next,
                );
                load_gu::<Experts, Chips>(dev, &gu_layer, &get_gu(g + 1), gu_next);
            }
            let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
            {
                let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
                activate_clamped::<MaxRows, Chips>(
                    dev, &sums, &mut silu, &mut act, &g_sc, &u_sc, quarters,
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
            down_bf16::<MaxRows, Chips>(dev, &w_dn, &dheld, &d_sc, out_cur, quarters);
            drop(dheld);
            drop(act);
            drop(w_dn);
        };

        let pairs = n_groups / 2;
        for p in 0..pairs {
            let g0 = p * 2;
            let g1 = g0 + 1;
            run_group(
                device,
                g0,
                g0 > 0,
                true,
                &gu_a,
                &mut gu_b,
                &r8_a,
                &mut r8_b,
                &out_b,
                &mut out_a,
                slots,
            );
            run_group(
                device,
                g1,
                true,
                g1 + 1 < n_groups,
                &gu_b,
                &mut gu_a,
                &r8_b,
                &mut r8_a,
                &out_a,
                &mut out_b,
                slots,
            );
        }
        if n_groups % 2 == 1 {
            let last = n_groups - 1;
            run_group(
                device,
                last,
                last > 0,
                false,
                &gu_a,
                &mut gu_b,
                &r8_a,
                &mut r8_b,
                &out_b,
                &mut out_a,
                slots,
            );
            scatter_bf16::<MaxRows, Slots, Chips>(
                device,
                &out_a,
                slots,
                &get_scatter(last),
                get_b(last),
            );
        } else {
            let last = n_groups - 1;
            scatter_bf16::<MaxRows, Slots, Chips>(
                device,
                &out_b,
                slots,
                &get_scatter(last),
                get_b(last),
            );
        }
    }
}
