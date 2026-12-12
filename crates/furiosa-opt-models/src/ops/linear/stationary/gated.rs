//! Stationary 4-panel in-DM fused Gate/Up + FP32 SwiGLU -> FP8 Spill projection (`Wide = 256`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Block, Chunk, Cluster, FillIdx, Filled, Fills, Grain, Panel, PanelCount, PanelIndex, Parts,
    Projected, Reduced, Replicas, ScaleTensor, ScaleVrf, Slabs, Spill, SpillTile, StationaryWeight,
    Weights, Wide, contract_panel_bf16, fill_trf, load_fill, load_tile_into,
};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::{Module, Op};

axes![Factor = 2];

type Sums32<In, I, Chips, Tile = Wide> = DmTensor<
    f32,
    Chips,
    Cluster<I>,
    Reduced<In, I, Tile>,
    m![I % ({ Block<In, I> }) / 4, I % 4, Tile % 8],
>;

type Product<In, I, DownOut, Chips, Tile = Wide> = DmTensor<
    f8e4m3,
    Chips,
    Cluster<I>,
    Reduced<In, I, Tile>,
    m![
        I % ({ Block<In, I> }) / ({ Chunk<I, DownOut> }),
        Tile % 8,
        I % ({ Chunk<I, DownOut> })
    ],
>;

#[derive(DeviceSend)]
pub struct StationaryGated<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    Chips: M,
    const DOWN_INV_SCALE: usize,
> {
    pub gate: StationaryWeight<In, I, Chips>,
    pub up: StationaryWeight<In, I, Chips>,
    down: PhantomData<DownOut>,
}

impl<In: AxisName, I: AxisName, DownOut: AxisName, Chips: M, const DOWN_INV_SCALE: usize>
    StationaryGated<In, I, DownOut, Chips, DOWN_INV_SCALE>
{
    pub fn new(
        gate: HbmTensor<f8e4m3, Chips, Slabs<In, I>>,
        up: HbmTensor<f8e4m3, Chips, Slabs<In, I>>,
        gate_scale: ScaleTensor<Chips>,
        up_scale: ScaleTensor<Chips>,
    ) -> Self {
        Self {
            gate: StationaryWeight::new(gate, gate_scale),
            up: StationaryWeight::new(up, up_scale),
            down: PhantomData,
        }
    }
}

impl<In: AxisName, I: AxisName, DownOut: AxisName, const DOWN_INV_SCALE: usize>
    StationaryGated<In, I, DownOut, super::halves::TwoChips, DOWN_INV_SCALE>
{
    pub(crate) fn forward_down_tile<Tile: AxisName>(
        &self,
        device: &mut Device,
        broadcast: impl FnOnce(&mut Device, &mut SpillTile<In, I, super::halves::TwoChips, Tile>),
        down: &StationaryWeight<I, DownOut, super::halves::TwoChips>,
    ) -> Projected<I, DownOut, super::halves::TwoChips, Tile> {
        use super::halves::TwoChips;
        const {
            assert!(PanelCount::<In, I>::SIZE == 2);
            assert!(PanelCount::<I, DownOut>::SIZE == 2);
        }
        let inv_scale = const { f32::from_bits(DOWN_INV_SCALE as u32) };
        let mut spill: SpillTile<In, I, TwoChips, Tile> = HbmTensor::new();
        broadcast(device, &mut spill);
        let gate_s = self.gate.load_scale_tile::<Tile>(device);
        let up_s_dm: DmTensor<f32, TwoChips, Cluster<I>, Reduced<In, I, Tile>, m![1 # 8]> =
            self.up.scale.to_dm(&mut device.tdma);
        let mut gate_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut up_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut g: Sums32<In, I, TwoChips, Tile> = DmTensor::new();
        let mut u: Sums32<In, I, TwoChips, Tile> = DmTensor::new();
        let mut out_spill: SpillTile<I, DownOut, TwoChips, Tile> = HbmTensor::new();
        let mut r: Replicas<In, I, TwoChips, Tile> = DmTensor::new();

        self.gate.land_panel(device, &mut gate_w, 0);
        load_tile_into(device, &spill, &mut r);
        let l0 = fill_trf(device, &r);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 0, &mut g);
        self.gate.land_panel(device, &mut gate_w, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 1, &mut g);
        drop(gate_w);
        self.up.land_panel(device, &mut up_w, 0);
        let up_s: ScaleVrf<In, I, TwoChips, Tile> = device
            .sub
            .begin(up_s_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        contract_panel_f32(device, &up_w, &l0, &up_s, 0, &mut u);
        self.up.land_panel(device, &mut up_w, 1);
        let mut down_w: Weights<I, DownOut, TwoChips> = DmTensor::new();
        down.land_panel(device, &mut down_w, 0);
        let down_s_dm: DmTensor<
            f32,
            TwoChips,
            Cluster<DownOut>,
            Reduced<I, DownOut, Tile>,
            m![1 # 8],
        > = down.scale.to_dm(&mut device.tdma);
        contract_panel_f32(device, &up_w, &l0, &up_s, 1, &mut u);
        drop(up_w);
        swiglu_to_tile_spill(device, &g, &u, inv_scale, &mut out_spill);
        let mut down_r0: Replicas<I, DownOut, TwoChips, Tile> = DmTensor::new();
        load_tile_into(device, &out_spill, &mut down_r0);
        let down_s: ScaleVrf<I, DownOut, TwoChips, Tile> = device
            .sub
            .begin(down_s_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let down_l0 = fill_trf(device, &down_r0);
        let mut down_proj: Projected<I, DownOut, TwoChips, Tile> = DmTensor::new();
        contract_panel_bf16(device, &down_w, &down_l0, &down_s, 0, &mut down_proj);
        down.land_panel(device, &mut down_w, 1);
        contract_panel_bf16(device, &down_w, &down_l0, &down_s, 1, &mut down_proj);
        down_proj
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_land_down_wide<R: AxisName>(
        &self,
        device: &mut Device,
        coded: &super::halves::CodedHalf<R, In, I>,
        down: &StationaryWeight<I, DownOut, super::halves::TwoChips>,
        fills: usize,
    ) -> (
        Spill<I, DownOut, R, super::halves::TwoChips>,
        Weights<I, DownOut, super::halves::TwoChips>,
        ScaleVrf<I, DownOut, super::halves::TwoChips, Wide>,
        Replicas<I, DownOut, super::halves::TwoChips, Wide>,
    ) {
        use super::halves::{TwoChips, broadcast_half_fill};
        const {
            assert!(PanelCount::<In, I>::SIZE == 2);
            assert!(PanelCount::<I, DownOut>::SIZE == 2);
            assert!(Fills::<R>::SIZE >= 4 && Fills::<R>::SIZE.is_multiple_of(2));
        }
        let inv_scale = const { f32::from_bits(DOWN_INV_SCALE as u32) };
        let fills = fills.max(4).min(Fills::<R>::SIZE);
        let pairs = fills / 2;
        let mut spill: Spill<In, I, R, TwoChips> = HbmTensor::new();
        broadcast_half_fill(device, coded, &mut spill, 0);
        let gate_s = self.gate.load_scale(device);
        let up_s = self.up.load_scale(device);
        let mut gate_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut up_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut g0: Sums32<In, I, TwoChips, Wide> = DmTensor::new();
        let mut g1: Sums32<In, I, TwoChips, Wide> = DmTensor::new();
        let mut u0: Sums32<In, I, TwoChips, Wide> = DmTensor::new();
        let mut u1: Sums32<In, I, TwoChips, Wide> = DmTensor::new();
        let mut out_spill: Spill<I, DownOut, R, TwoChips> = HbmTensor::new();

        self.gate.land_panel(device, &mut gate_w, 0);
        let mut r0 = load_fill(device, &spill, 0);
        let l0 = fill_trf(device, &r0);
        broadcast_half_fill(device, coded, &mut spill, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 0, &mut g0);
        self.gate.land_panel(device, &mut gate_w, 1);
        let mut r1 = load_fill(device, &spill, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 1, &mut g0);
        self.up.land_panel(device, &mut up_w, 0);
        let l1 = fill_trf(device, &r1);
        broadcast_half_fill(device, coded, &mut spill, 2);
        contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
        self.up.land_panel(device, &mut up_w, 1);
        contract_panel_f32(device, &up_w, &l0, &up_s, 0, &mut u0);
        broadcast_half_fill(device, coded, &mut spill, 3);
        contract_panel_f32(device, &up_w, &l0, &up_s, 1, &mut u0);
        super::load_fill_into(device, &spill, 2, &mut r0);
        super::load_fill_into(device, &spill, 3, &mut r1);
        contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);

        let mid = pairs - pairs.min(2);
        for m in 0..mid {
            let pair = m + 1;
            let (prev_low, prev_high) = (2 * (pair - 1), 2 * (pair - 1) + 1);
            let l0 = fill_trf(device, &r0);
            let l1 = fill_trf(device, &r1);
            swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, prev_low);
            broadcast_half_fill(device, coded, &mut spill, 2 * (pair + 1));
            contract_all_f32(device, &gate_w, &l0, &gate_s, &mut g0);
            swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, prev_high);
            contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
            broadcast_half_fill(device, coded, &mut spill, 2 * (pair + 1) + 1);
            contract_all_f32(device, &up_w, &l0, &up_s, &mut u0);
            super::load_fill_into(device, &spill, 2 * (pair + 1), &mut r0);
            super::load_fill_into(device, &spill, 2 * (pair + 1) + 1, &mut r1);
            contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
        }

        let l0 = fill_trf(device, &r0);
        let l1 = fill_trf(device, &r1);
        swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, fills - 4);
        contract_all_f32(device, &gate_w, &l0, &gate_s, &mut g0);
        swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, fills - 3);
        contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
        drop(gate_w);
        let mut down_w: Weights<I, DownOut, TwoChips> = DmTensor::new();
        let down_s = down.load_scale(device);
        contract_all_f32(device, &up_w, &l0, &up_s, &mut u0);
        down.land_panel(device, &mut down_w, 0);
        down.land_panel(device, &mut down_w, 1);
        swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, fills - 2);
        contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
        let mut down_r0: Replicas<I, DownOut, TwoChips, Wide> = DmTensor::new();
        super::load_fill_into(device, &out_spill, 0, &mut down_r0);
        swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, fills - 1);
        (out_spill, down_w, down_s, down_r0)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn forward_land_down<R: AxisName>(
        &self,
        device: &mut Device,
        coded: &super::halves::CodedHalf<R, In, I>,
        down: &StationaryWeight<I, DownOut, super::halves::TwoChips>,
    ) -> (
        Spill<I, DownOut, R, super::halves::TwoChips>,
        Weights<I, DownOut, super::halves::TwoChips>,
        super::ScaleVrf<I, DownOut, super::halves::TwoChips>,
        Replicas<I, DownOut, super::halves::TwoChips>,
    ) {
        self.forward_land_down_wide(device, coded, down, Fills::<R>::SIZE)
    }

    fn forward_with_broadcast<R: AxisName>(
        &self,
        device: &mut Device,
        broadcast_fill: impl Fn(&mut Device, &mut Spill<In, I, R, super::halves::TwoChips>, usize),
    ) -> Spill<I, DownOut, R, super::halves::TwoChips> {
        use super::halves::TwoChips;
        const {
            assert!(PanelCount::<In, I>::SIZE == 2);
            assert!(Fills::<R>::SIZE >= 2 && Fills::<R>::SIZE.is_multiple_of(2));
        }
        let inv_scale = const { f32::from_bits(DOWN_INV_SCALE as u32) };
        let fills = Fills::<R>::SIZE;
        let mut spill: Spill<In, I, R, TwoChips> = HbmTensor::new();
        broadcast_fill(device, &mut spill, 0);
        let gate_s = self.gate.load_scale(device);
        let up_s = self.up.load_scale(device);
        let mut gate_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut up_w: Weights<In, I, TwoChips> = DmTensor::new();
        let mut g0: Sums32<In, I, TwoChips> = DmTensor::new();
        let mut g1: Sums32<In, I, TwoChips> = DmTensor::new();
        let mut u0: Sums32<In, I, TwoChips> = DmTensor::new();
        let mut u1: Sums32<In, I, TwoChips> = DmTensor::new();
        let mut out_spill: Spill<I, DownOut, R, TwoChips> = HbmTensor::new();

        self.gate.land_panel(device, &mut gate_w, 0);
        let mut r0 = load_fill(device, &spill, 0);
        let l0 = fill_trf(device, &r0);
        broadcast_fill(device, &mut spill, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 0, &mut g0);
        self.gate.land_panel(device, &mut gate_w, 1);
        let mut r1 = load_fill(device, &spill, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 1, &mut g0);
        self.up.land_panel(device, &mut up_w, 0);
        let l1 = fill_trf(device, &r1);
        if fills > 2 {
            broadcast_fill(device, &mut spill, 2);
        }
        contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
        self.up.land_panel(device, &mut up_w, 1);
        contract_panel_f32(device, &up_w, &l0, &up_s, 0, &mut u0);
        if fills > 2 {
            broadcast_fill(device, &mut spill, 3);
        }
        contract_panel_f32(device, &up_w, &l0, &up_s, 1, &mut u0);
        if fills > 2 {
            super::load_fill_into(device, &spill, 2, &mut r0);
        }
        contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
        if fills > 2 {
            super::load_fill_into(device, &spill, 3, &mut r1);
        }

        for pair in 1..fills / 2 {
            let (prev_low, prev_high) = (2 * (pair - 1), 2 * (pair - 1) + 1);
            let l0 = fill_trf(device, &r0);
            let l1 = fill_trf(device, &r1);
            swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, prev_low);
            contract_all_f32(device, &gate_w, &l0, &gate_s, &mut g0);
            if pair + 1 < fills / 2 {
                broadcast_fill(device, &mut spill, 2 * (pair + 1));
            }
            swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, prev_high);
            contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
            if pair + 1 < fills / 2 {
                broadcast_fill(device, &mut spill, 2 * (pair + 1) + 1);
            }
            contract_all_f32(device, &up_w, &l0, &up_s, &mut u0);
            if pair + 1 < fills / 2 {
                super::load_fill_into(device, &spill, 2 * (pair + 1), &mut r0);
            } else {
                swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, fills - 2);
            }
            contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
            if pair + 1 < fills / 2 {
                super::load_fill_into(device, &spill, 2 * (pair + 1) + 1, &mut r1);
            }
        }
        if fills == 2 {
            swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, 0);
        }
        swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, fills - 1);
        out_spill
    }
}

impl<In: AxisName, I: AxisName, DownOut: AxisName, R: AxisName, const DOWN_INV_SCALE: usize>
    !Op<&super::halves::CodedHalf<R, In, I>>
    for StationaryGated<In, I, DownOut, super::halves::TwoChips, DOWN_INV_SCALE>
{
}

impl<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&super::halves::CodedHalf<R, In, I>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryGated<In, I, DownOut, super::halves::TwoChips, DOWN_INV_SCALE>
{
    type Output = Spill<I, DownOut, R, super::halves::TwoChips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        coded: &super::halves::CodedHalf<R, In, I>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryGated executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryGated requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryGated requires Quant::Inherit or Quant::Fp8"
            );
        }
        self.forward_with_broadcast(device, |dev, spill, at| {
            super::halves::broadcast_half_fill(dev, coded, spill, at);
        })
    }
}

impl<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&super::halves::CodedHalf<R, In, I>, PlainEnvArg, &mut ()>
    for StationaryGated<In, I, DownOut, super::halves::TwoChips, DOWN_INV_SCALE>
{
    type Output = Spill<I, DownOut, R, super::halves::TwoChips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &super::halves::CodedHalf<R, In, I>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    R: AxisName,
    Chips: M,
    const DOWN_INV_SCALE: usize,
> !Op<&Spill<In, I, R, Chips>> for StationaryGated<In, I, DownOut, Chips, DOWN_INV_SCALE>
{
}

impl<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    R: AxisName,
    Chips: M,
    const DOWN_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Spill<In, I, R, Chips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryGated<In, I, DownOut, Chips, DOWN_INV_SCALE>
{
    type Output = Spill<I, DownOut, R, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        spill: &Spill<In, I, R, Chips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryGated executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryGated requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryGated requires Quant::Inherit or Quant::Fp8"
            );
            assert!(PanelCount::<In, I>::SIZE == 2);
            assert!(Fills::<R>::SIZE >= 2 && Fills::<R>::SIZE.is_multiple_of(2));
        }
        let inv_scale = const { f32::from_bits(DOWN_INV_SCALE as u32) };
        let gate_s = self.gate.load_scale(device);
        let up_s = self.up.load_scale(device);
        let mut gate_w: Weights<In, I, Chips> = DmTensor::new();
        let mut up_w: Weights<In, I, Chips> = DmTensor::new();
        let mut g0: Sums32<In, I, Chips> = DmTensor::new();
        let mut g1: Sums32<In, I, Chips> = DmTensor::new();
        let mut u0: Sums32<In, I, Chips> = DmTensor::new();
        let mut u1: Sums32<In, I, Chips> = DmTensor::new();
        let mut out_spill: Spill<I, DownOut, R, Chips> = HbmTensor::new();

        // Pair 0: 4-panel pipelined landing overlapped with Gate/Up contractions.
        let mut r0 = load_fill(device, spill, 0);
        self.gate.land_panel(device, &mut gate_w, 0);
        let l0 = fill_trf(device, &r0);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 0, &mut g0);
        self.gate.land_panel(device, &mut gate_w, 1);
        let mut r1 = load_fill(device, spill, 1);
        contract_panel_f32(device, &gate_w, &l0, &gate_s, 1, &mut g0);
        self.up.land_panel(device, &mut up_w, 0);
        let l1 = fill_trf(device, &r1);
        contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
        self.up.land_panel(device, &mut up_w, 1);
        contract_panel_f32(device, &up_w, &l0, &up_s, 0, &mut u0);
        contract_panel_f32(device, &up_w, &l0, &up_s, 1, &mut u0);
        if Fills::<R>::SIZE > 2 {
            super::load_fill_into(device, spill, 2, &mut r0);
        }
        contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
        if Fills::<R>::SIZE > 2 {
            super::load_fill_into(device, spill, 3, &mut r1);
        }

        // Remaining pairs: overlap previous pair's SwiGLU spill DMA behind next pair's Gate contractions.
        let fills = Fills::<R>::SIZE;
        for pair in 1..fills / 2 {
            let (prev_low, prev_high) = (2 * (pair - 1), 2 * (pair - 1) + 1);
            let l0 = fill_trf(device, &r0);
            let l1 = fill_trf(device, &r1);
            swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, prev_low);
            contract_all_f32(device, &gate_w, &l0, &gate_s, &mut g0);
            swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, prev_high);
            contract_all_f32(device, &gate_w, &l1, &gate_s, &mut g1);
            if pair + 1 < fills / 2 {
                super::load_fill_into(device, spill, 2 * (pair + 1), &mut r0);
            }
            contract_all_f32(device, &up_w, &l0, &up_s, &mut u0);
            if pair + 1 < fills / 2 {
                super::load_fill_into(device, spill, 2 * (pair + 1) + 1, &mut r1);
            } else {
                swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, fills - 2);
            }
            contract_all_f32(device, &up_w, &l1, &up_s, &mut u1);
        }
        if fills == 2 {
            swiglu_to_spill(device, &g0, &u0, inv_scale, &mut out_spill, 0);
        }
        swiglu_to_spill(device, &g1, &u1, inv_scale, &mut out_spill, fills - 1);
        out_spill
    }
}

impl<
    In: AxisName,
    I: AxisName,
    DownOut: AxisName,
    R: AxisName,
    Chips: M,
    const DOWN_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&Spill<In, I, R, Chips>, PlainEnvArg, &mut ()>
    for StationaryGated<In, I, DownOut, Chips, DOWN_INV_SCALE>
{
    type Output = Spill<I, DownOut, R, Chips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Spill<In, I, R, Chips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

fn contract_panel_f32<In: AxisName, I: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    weights: &Weights<In, I, Chips>,
    lanes: &Filled<In, I, Chips, Tile>,
    scale: &ScaleVrf<In, I, Chips, Tile>,
    panel: usize,
    out: &mut Sums32<In, I, Chips, Tile>,
) {
    type Src<In, I> = m![
        { PanelIndex<In, I> } = 1 # ({ PanelIndex<In, I> }),
        I % ({ Panel<In, I> }) / 4,
        In % ({ Chunk<In, I> }) / 16,
        I % 4,
        In % 16
    ];
    type Feed<In, I> = m![
        I % ({ Panel<In, I> }) / 4,
        In % ({ Chunk<In, I> }) / ({ Grain<In, I> }),
        In % ({ Grain<In, I> }) / 16
    ];
    type PanelSums<In, I, Tile> = m![I % ({ Panel<In, I> }) / 4, Tile / 8, I % 4];
    type PanelKept<In, I> = m![I % ({ Panel<In, I> }) / 4, I % 4];
    type Dst<In, I, Tile> = m![
        { PanelIndex<In, I> } = 1 #{!} ({ PanelIndex<In, I> }),
        I % ({ Panel<In, I> }) / 4,
        I % 4,
        Tile % 8
    ];
    let weight = weights
        .view()
        .tile::<PanelIndex<In, I>, 1, Src<In, I>>(panel);
    device
        .main
        .begin(weight)
        .fetch::<Feed<In, I>, m![I % 4, In % 16]>()
        .collect::<m![{ Feed<In, I> }, I % 4 / 2], m![I % 2, In % 16]>()
        .contract_outer::<m![{ Feed<In, I> }, Tile / 8], m![I % 4, In % 16], _, _, _>(lanes)
        .contract_packet::<m![I % 4]>()
        .contract_time::<m![I % ({ Panel<In, I> }) / 4, Tile / 8]>()
        .contract_lane::<PanelSums<In, I, Tile>, m![Tile % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Reduced<In, I, Tile>, PanelKept<In, I>>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ PanelKept<In, I> }, Tile % 8 / 4], m![Tile % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<PanelKept<In, I>, m![Tile % 8]>()
        .vector_final()
        .commit_trim::<m![Tile % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<PanelIndex<In, I>, 1, Dst<In, I, Tile>>(panel),
        );
}

fn contract_all_f32<In: AxisName, I: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    weights: &Weights<In, I, Chips>,
    lanes: &Filled<In, I, Chips, Tile>,
    scale: &ScaleVrf<In, I, Chips, Tile>,
    out: &mut Sums32<In, I, Chips, Tile>,
) {
    type Feed<In, I> = m![
        I % ({ Block<In, I> }) / 4,
        In % ({ Chunk<In, I> }) / ({ Grain<In, I> }),
        In % ({ Grain<In, I> }) / 16
    ];
    type Sums<In, I, Tile> = m![I % ({ Block<In, I> }) / 4, Tile / 8, I % 4];
    type Kept<In, I> = m![I % ({ Block<In, I> }) / 4, I % 4];
    device
        .main
        .begin(weights.view())
        .fetch::<Feed<In, I>, m![I % 4, In % 16]>()
        .collect::<m![{ Feed<In, I> }, I % 4 / 2], m![I % 2, In % 16]>()
        .contract_outer::<m![{ Feed<In, I> }, Tile / 8], m![I % 4, In % 16], _, _, _>(lanes)
        .contract_packet::<m![I % 4]>()
        .contract_time::<m![I % ({ Block<In, I> }) / 4, Tile / 8]>()
        .contract_lane::<Sums<In, I, Tile>, m![Tile % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Reduced<In, I, Tile>, Kept<In, I>>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Kept<In, I> }, Tile % 8 / 4], m![Tile % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<Kept<In, I>, m![Tile % 8]>()
        .vector_final()
        .commit_trim::<m![Tile % 8]>()
        .commit_view(out.view_mut());
}

fn swiglu_product<In: AxisName, I: AxisName, DownOut: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    gate: &Sums32<In, I, Chips, Tile>,
    up: &Sums32<In, I, Chips, Tile>,
    down_inv_scale: f32,
) -> Product<In, I, DownOut, Chips, Tile> {
    type Time<In, I> = m![I % ({ Block<In, I> }) / 4, I % 4];
    type Split<In, I, Tile> = m![{ Time<In, I> }, Tile % 8 / 4];
    let silu: Sums32<In, I, Chips, Tile> = device
        .main
        .begin(gate.view())
        .fetch::<Time<In, I>, m![Tile % 8]>()
        .collect::<Time<In, I>, m![Tile % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Split<In, I, Tile>, m![Tile % 4]>()
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Fma), Stash)
        .vector_widen_concat::<Time<In, I>, m![Tile % 8]>()
        .vector_final()
        .commit_trim::<m![Tile % 8]>()
        .commit();
    let coded: DmTensor<
        f8e4m3,
        Chips,
        Cluster<I>,
        Reduced<In, I, Tile>,
        m![I % ({ Block<In, I> }) / 8, I % 8, Tile % 8],
    > = device
        .main
        .begin_interleaved::<Factor, _, _, _, _, _>(silu.view(), up.view())
        .fetch::<m![{ Time<In, I> }, Factor], m![Tile % 8]>()
        .collect::<m![{ Time<In, I> }, Factor], m![Tile % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Factor, Time<In, I>>()
        .vector_narrow_split::<Split<In, I, Tile>, m![Tile % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), down_inv_scale)
        .vector_widen_concat::<Time<In, I>, m![Tile % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Tile % 8 # 32]>()
        .commit_trim::<m![Tile % 8]>()
        .commit();
    type Block8<In, I> = m![I % ({ Block<In, I> }) / 8];
    let chunked: DmTensor<
        f8e4m3,
        Chips,
        Cluster<I>,
        Reduced<In, I, Tile>,
        m![{ Block8<In, I> }, Tile % 8, I % 8],
    > = device
        .main
        .begin(coded.view())
        .fetch::<m![{ Block8<In, I> }, I % 8], m![Tile % 8 # 32]>()
        .collect::<m![{ Block8<In, I> }, I % 8], m![Tile % 8 # 32]>()
        .transpose::<m![{ Block8<In, I> }, Tile % 8], m![I % 8 # 32]>()
        .commit_trim::<m![I % 8]>()
        .commit();
    type Parted<In, I, DownOut, Tile> = m![
        I % ({ Block<In, I> }) / ({ Chunk<I, DownOut> }),
        Tile % 8,
        I % ({ Chunk<I, DownOut> }) / 8
    ];
    let mut product: Product<In, I, DownOut, Chips, Tile> = DmTensor::new();
    device
        .main
        .begin(chunked.view())
        .fetch::<Parted<In, I, DownOut, Tile>, m![I % 8 # 32]>()
        .collect::<Parted<In, I, DownOut, Tile>, m![I % 8 # 32]>()
        .commit_trim::<m![I % 8]>()
        .commit_view(product.view_mut());
    product
}

fn swiglu_to_spill<In: AxisName, I: AxisName, DownOut: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    gate: &Sums32<In, I, Chips, Wide>,
    up: &Sums32<In, I, Chips, Wide>,
    down_inv_scale: f32,
    spill: &mut Spill<I, DownOut, R, Chips>,
    at: usize,
) {
    let product = swiglu_product::<In, I, DownOut, Chips, Wide>(device, gate, up, down_inv_scale);
    let tile = spill.view_mut().tile::<m![{ FillIdx<R> }], 1, m![
        { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
        { Parts<I, DownOut> },
        Wide,
        I % ({ Chunk<I, DownOut> })
    ]>(at);
    product.view().to_hbm_view(&mut device.tdma, tile);
}

fn swiglu_to_tile_spill<In: AxisName, I: AxisName, DownOut: AxisName, Chips: M, Tile: AxisName>(
    device: &mut Device,
    gate: &Sums32<In, I, Chips, Tile>,
    up: &Sums32<In, I, Chips, Tile>,
    down_inv_scale: f32,
    spill: &mut SpillTile<I, DownOut, Chips, Tile>,
) {
    let product = swiglu_product::<In, I, DownOut, Chips, Tile>(device, gate, up, down_inv_scale);
    product
        .view()
        .to_hbm_view(&mut device.tdma, spill.view_mut());
}
