//! Per-group dispatch plan indexing and single-group `TP2 E4` step execution.

use furiosa_opt_std::prelude::*;

use super::compute::{
    activate, down_all, down_hold, gateup_all, load_pair_const, load_scalar_const, scatter_bf16,
};
use super::restore::{hold_x, land_x, load_cs, restore_all, scales_all};
use super::{
    ActDm, AllW, B1, ContribDm, Cs8, DispatchPlanE4, E4, Fw, Kh, LayerGroupsE4, PairActFp8,
    PairSlotTableBf16, Q55, RowsDm, ShiftDm, SumsDm,
};

pub(super) struct LayerCtx<
    'a,
    Layers: AxisName,
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    PairRows: AxisName,
    Chips: M + 'static,
> {
    pub(super) layer_tbl: &'a HbmTensor<i8, Chips, m![Experts, Fw / 32 % 2, Kh, Q55, B1]>,
    pub(super) x8: &'a PairActFp8<PairRows, Chips>,
    pub(super) plan: &'a DispatchPlanE4<Layers, MaxGroups, MaxRows, Chips>,
    pub(super) layer: usize,
    pub(super) shift_dm: Option<&'a ShiftDm<Chips>>,
}

impl<
    Layers: AxisName,
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    PairRows: AxisName,
    Chips: M + 'static,
> LayerCtx<'_, Layers, Experts, MaxGroups, MaxRows, PairRows, Chips>
{
    pub(super) fn exp_off(&self, g: usize) -> HbmTensor<i32, Chips, m![E4]> {
        unsafe {
            self.plan
                .exp_offsets
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E4]>(self.layer)
                .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E4]>(g)
                .alias()
        }
    }

    pub(super) fn gather(&self, g: usize) -> HbmTensor<i32, Chips, m![E4, MaxRows]> {
        unsafe {
            self.plan
                .gather_offsets
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E4, MaxRows]>(self.layer)
                .tile::<
                    m![MaxGroups],
                    1,
                    m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E4, MaxRows],
                >(g)
                .alias()
        }
    }

    pub(super) fn lens(&self, g: usize) -> HbmTensor<i32, Chips, m![E4]> {
        unsafe {
            self.plan
                .row_lens
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E4]>(self.layer)
                .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E4]>(g)
                .alias()
        }
    }

    pub(super) fn scatter(
        &self,
        g: usize,
    ) -> HbmTensor<i32, Chips, m![MaxRows / 32, E4, MaxRows % 32]> {
        unsafe {
            self.plan
                .scatter_offsets
                .view()
                .tile::<
                    m![Layers],
                    1,
                    m![Layers = 1 # Layers, MaxGroups, MaxRows / 32, E4, MaxRows % 32],
                >(self.layer)
                .tile::<
                    m![MaxGroups],
                    1,
                    m![
                        Layers = 1 # Layers,
                        MaxGroups = 1 # MaxGroups,
                        MaxRows / 32,
                        E4,
                        MaxRows % 32
                    ],
                >(g)
                .alias()
        }
    }

    pub(super) fn quarters(&self, g: usize) -> usize {
        let flat_idx = self.layer * MaxGroups::SIZE + g;
        let t: HbmTensor<i32, Chips, m![E4]> = unsafe {
            self.plan
                .group_quarters
                .view()
                .reshape::<Chips, m![{ Symbol<LayerGroupsE4<Layers, MaxGroups>> }, E4]>()
                .tile::<m![{ Symbol<LayerGroupsE4<Layers, MaxGroups>> }], 1, m![
                    { Symbol<LayerGroupsE4<Layers, MaxGroups>> } = 1
                        # ({ Symbol<LayerGroupsE4<Layers, MaxGroups>> }),
                    E4
                ]>(flat_idx)
                .alias()
        };
        t.extent::<m![MaxRows / 32]>()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_group<
        Slots: AxisName,
        const SHIFT_DOWN: bool,
        const HAS_PREV: bool,
        const HAS_NEXT: bool,
        const HAS_PLUS2: bool,
    >(
        &self,
        dev: &mut Device,
        g: usize,
        cs_cur: &mut Cs8<Chips>,
        cs_next: &Cs8<Chips>,
        w_cur: &AllW<Chips>,
        w_next: &mut AllW<Chips>,
        rows: &mut RowsDm<MaxRows, Chips>,
        out: &mut ContribDm<MaxRows, Chips>,
        slots: &mut PairSlotTableBf16<Slots, Chips>,
    ) {
        let quarters = self.quarters(g);
        let pq = if const { HAS_PREV } {
            self.quarters(g - 1)
        } else {
            0
        };
        let held = hold_x::<MaxRows, Chips>(dev, rows, quarters);
        let upper = load_pair_const::<MaxRows, Chips, 193>(dev, cs_cur);
        let lower = load_pair_const::<MaxRows, Chips, 196>(dev, cs_cur);
        let down_up_sc = load_scalar_const::<MaxRows, Chips, 194>(dev, cs_cur);
        let gate_sc = load_scalar_const::<MaxRows, Chips, 195>(dev, cs_cur);

        let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
        gateup_all::<MaxRows, Chips>(dev, w_cur, &held, &upper, &lower, &mut sums, quarters);
        drop(held);
        drop(upper);
        drop(lower);

        if const { HAS_PREV } {
            scatter_bf16::<MaxRows, Slots, Chips>(dev, out, slots, &self.scatter(g - 1), pq);
        }
        // Issue next-group DMAs after scatter_bf16 so its prefix branch never stalls load_cs(g+2).
        if const { HAS_NEXT } {
            land_x::<PairRows, MaxRows, Chips>(
                dev,
                self.x8,
                &self.gather(g + 1),
                &self.lens(g + 1),
                rows,
            );
        }
        if const { HAS_PLUS2 } {
            load_cs::<Experts, Chips>(dev, self.layer_tbl, &self.exp_off(g + 2), cs_cur);
        }

        let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
        {
            let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
            activate::<MaxRows, Chips>(
                dev,
                &sums,
                &mut silu,
                &mut act,
                &gate_sc,
                &down_up_sc,
                quarters,
            );
        }
        drop(sums);
        drop(gate_sc);
        drop(down_up_sc);

        let dheld = if const { HAS_NEXT } {
            let sc_next = scales_all::<Chips>(dev, cs_next);
            restore_all::<Chips, SHIFT_DOWN>(dev, cs_next, &sc_next, self.shift_dm, w_next);
            let dh = down_hold::<MaxRows, Chips>(dev, &act, quarters);
            drop(sc_next);
            dh
        } else {
            down_hold::<MaxRows, Chips>(dev, &act, quarters)
        };
        drop(act);
        down_all::<MaxRows, Chips>(dev, w_cur, &dheld, out, quarters);
        drop(dheld);
    }
}
