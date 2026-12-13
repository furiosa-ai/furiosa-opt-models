//! Generic 2-chip D-sharded `Halves` leaves for `Wide = 256` stationary projections:
//! DM-resident per-fill `CodedHalf` (`R / Wide` in-slice across both clusters), halved `RmsNorm`
//! (`Peers::total` 4 KB stat exchange), per-fill `Broadcast<2>` overlapped with `QKV` / `O_half` /
//! `Gated` contractions, and 2-panel stationary `Down` with overlapped `Broadcast<2>` ReduceScatter.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Block, Chunk, FillIdx, Fills, GroupedOut, NARROW_LIMIT, NARROW16_LIMIT, NARROW32_LIMIT,
    NARROW64_LIMIT, NARROW128_LIMIT, Narrow16, Narrow32, Narrow64, Narrow128, PanelCount,
    Projected, Replicas, ScaleTensor, ScaleVrf, Slabs, Spill, SpillTile, StationaryGrouped,
    StationaryLinear, StationaryWeight, Weights, Wide, contract_bf16, contract_panel_bf16,
    fill_trf, load_fill_into, load_tile_into,
};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::parallel::{Part, Shard};
use crate::{Module, Op};

pub type TwoChips = m![{ Symbol<Shard<2>> }];
axes![Owner = 2, Term = 2];

pub type HalfRows<R, H> = HbmTensor<bf16, TwoChips, m![R, { Symbol<Part<H, 2>> }]>;

/// Contiguous chip-local FP8 attention head output matching `Spill` chunk layout (`256 B` bursts).
pub type LocalHeadSpill<Q, LocalQ, Out, R, Chips> = HbmTensor<
    f8e4m3,
    Chips,
    m![R / Wide, LocalQ / ({ Chunk<Q, Out> }), R % Wide, LocalQ % ({ Chunk<Q, Out> })],
>;

#[derive(Clone, Debug)]
struct HalfPartBcast<H, Out>(PhantomData<(H, Out)>);
impl<H: AxisName, Out: AxisName> AxisName for HalfPartBcast<H, Out> {
    const NAME: Ident = Ident::new("HalfPartBcast");
    const SIZE: usize = Part::<H, 2>::SIZE / super::PartInputs::<H, Out>::SIZE;
}

pub(crate) type HalfH<H> = Symbol<Part<H, 2>>;
pub(crate) type HalfParts<H, Out> = m![{ HalfH<H> } / ({ Chunk<H, Out> })];
type HalfBcast<H, Out> = Symbol<HalfPartBcast<H, Out>>;
pub(crate) type FillCluster<R> = m![R % Wide / 128];
pub(crate) type FillRowSlices<R> = m![R % 128 / 16];
pub(crate) type NormSlices<R, H, Out> = m![{ FillRowSlices<R> }, { HalfParts<H, Out> }];
type ReducedNormSlices<R, H, Out> = m![{ FillRowSlices<R> }, { HalfBcast<H, Out> }];
pub(crate) type NormElem<R, H, Out> = m![R / Wide, R % 16, { HalfH<H> } % ({ Chunk<H, Out> })];
pub(crate) type NormDm<D, R, H, Out> =
    DmTensor<D, TwoChips, FillCluster<R>, NormSlices<R, H, Out>, NormElem<R, H, Out>>;

/// DM-resident per-fill FP8 half-width activations ready for overlapped per-fill `Broadcast<2>`.
pub type CodedHalf<R, H, Out> = NormDm<f8e4m3, R, H, Out>;

/// DM-resident per-fill BF16 half-width residual matching `CodedHalf` slice geometry.
pub type ResidualHalf<R, H, Out> = NormDm<bf16, R, H, Out>;

#[derive(DeviceSend)]
pub struct HalvesRmsNorm<H: AxisName, Out: AxisName, const EPSILON: usize, const INV_SCALE: usize> {
    pub weight: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    out: PhantomData<Out>,
}

impl<H: AxisName, Out: AxisName, const EPSILON: usize, const INV_SCALE: usize>
    HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    pub fn new(weight: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>) -> Self {
        Self {
            weight,
            out: PhantomData,
        }
    }
}

impl<H: AxisName, Out: AxisName, R: AxisName, const EPSILON: usize, const INV_SCALE: usize>
    !Op<&HalfRows<R, H>> for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
}

impl<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HalfRows<R, H>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &HalfRows<R, H>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "HalvesRmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesRmsNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesRmsNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let rows: NormDm<bf16, R, H, Out> = input.to_dm(&mut device.tdma);
        norm_dm_to_coded::<H, Out, R, EPSILON, INV_SCALE>(device, &rows, &self.weight)
    }
}

impl<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&HalfRows<R, H>, PlainEnvArg, &mut ()> for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HalfRows<R, H>,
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
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
> !Op<&GroupedOut<In, Part<H, 2>, R, TwoChips>> for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&GroupedOut<In, Part<H, 2>, R, TwoChips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &GroupedOut<In, Part<H, 2>, R, TwoChips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "HalvesRmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesRmsNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesRmsNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        // SAFETY: `GroupedOut` stores `R` rows x `HalfH` in contiguous `8 x Block` bursts.
        let flat = unsafe {
            input.view().reshape::<TwoChips, m![
                R / Wide,
                { super::Cluster<Part<H, 2>> },
                { super::Blocks<In, Part<H, 2>> },
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<In, Part<H, 2>> })
            ]>()
        };
        let rows: NormDm<bf16, R, H, Out> = flat.to_dm(&mut device.tdma);
        norm_dm_to_coded::<H, Out, R, EPSILON, INV_SCALE>(device, &rows, &self.weight)
    }
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&GroupedOut<In, Part<H, 2>, R, TwoChips>, PlainEnvArg, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &GroupedOut<In, Part<H, 2>, R, TwoChips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Stages chip-local `LocalHeadSpill` into DM `CodedHalf` for overlapped per-fill `Broadcast<2>`
/// inside the following `O_half` projection.
#[derive(DeviceSend)]
pub struct HalvesHeadGather<Q: AxisName, Out: AxisName>(PhantomData<(Q, Out)>);

impl<Q: AxisName, Out: AxisName> Default for HalvesHeadGather<Q, Out> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Q: AxisName, LocalQ: AxisName, Out: AxisName, R: AxisName>
    !Op<&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>> for HalvesHeadGather<Q, Out>
{
}

impl<
    Q: AxisName,
    LocalQ: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for HalvesHeadGather<Q, Out>
{
    type Output = CodedHalf<R, Q, Out>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>,
    ) -> Self::Output {
        type Ch<Q, Out> = Chunk<Q, Out>;
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub | Context::Tdma),
                "HalvesHeadGather executes on Main, Sub, or Tdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesHeadGather requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesHeadGather requires Quant::Inherit or Quant::Fp8"
            );
            assert!(LocalQ::SIZE * 2 == Q::SIZE);
            assert!(R::SIZE.is_multiple_of(Wide::SIZE));
            assert!(LocalQ::SIZE.is_multiple_of(super::PartInputs::<Q, Out>::SIZE));
            assert!(
                (LocalQ::SIZE / super::PartInputs::<Q, Out>::SIZE) * 8 == crate::specialize::SLICES
            );
        }
        // SAFETY: `LocalQ` has the same size and contiguous chunk layout as `Part<Q, 2>`.
        let view = unsafe {
            input.view().reshape::<TwoChips, m![
                R / Wide,
                { HalfParts<Q, Out> },
                R % Wide,
                { HalfH<Q> } % ({ Ch<Q, Out> })
            ]>()
        };
        view.to_dm(&mut device.tdma)
    }
}

impl<Q: AxisName, LocalQ: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, PlainEnvArg, &mut ()>
    for HalvesHeadGather<Q, Out>
{
    type Output = CodedHalf<R, Q, Out>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Overlapped per-fill `Broadcast<2>` + `StationaryLinear` (hides fill `f+1` PCIe behind fill `f` contraction).
impl<In: AxisName, Out: AxisName, R: AxisName> !Op<&CodedHalf<R, In, Out>>
    for StationaryLinear<In, Out, TwoChips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&CodedHalf<R, In, Out>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryLinear<In, Out, TwoChips>
{
    type Output = HbmTensor<bf16, TwoChips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        coded: &CodedHalf<R, In, Out>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryLinear executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryLinear requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryLinear requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut spill: Spill<In, Out, R, TwoChips> = HbmTensor::new();
        broadcast_half_fill(device, coded, &mut spill, 0);
        let scale = self.weight.load_scale(device);
        let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
        let mut output: HbmTensor<bf16, TwoChips, m![R, Out]> = HbmTensor::new();
        let mut proj_a: Projected<In, Out, TwoChips> = DmTensor::new();
        let mut proj_b: Projected<In, Out, TwoChips> = DmTensor::new();
        let fills = Fills::<R>::SIZE;
        let write_fill = |device: &mut Device,
                          src: &Projected<In, Out, TwoChips>,
                          dst: &mut HbmTensor<bf16, TwoChips, m![R, Out]>,
                          at: usize| {
            // SAFETY: `R == Fills * Wide` and `Out == 2 * Blocks * Block`, preserving cells.
            let tile = unsafe {
                dst.view_mut().reshape::<TwoChips, m![
                    { FillIdx<R> },
                    Wide / 8,
                    Wide % 8,
                    { super::Cluster<Out> },
                    { super::Blocks<In, Out> },
                    Out % ({ Block<In, Out> })
                ]>()
            }
            .tile::<m![{ FillIdx<R> }], 1, m![
                { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                Wide / 8,
                Wide % 8,
                { super::Cluster<Out> },
                { super::Blocks<In, Out> },
                Out % ({ Block<In, Out> })
            ]>(at);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
        let mut r_a: Replicas<In, Out, TwoChips> = DmTensor::new();
        let mut r_b: Replicas<In, Out, TwoChips> = DmTensor::new();
        if const { PanelCount::<In, Out>::SIZE == 2 } {
            self.weight.land_panel(device, &mut weights, 0);
            load_fill_into(device, &spill, 0, &mut r_a);
            let l0 = fill_trf(device, &r_a);
            super::contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj_a);
            self.weight.land_panel(device, &mut weights, 1);
            if fills > 1 {
                broadcast_half_fill(device, coded, &mut spill, 1);
            }
            super::contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj_a);
        } else {
            weights = self.weight.land_all(device);
            load_fill_into(device, &spill, 0, &mut r_a);
            let l0 = fill_trf(device, &r_a);
            if fills > 1 {
                broadcast_half_fill(device, coded, &mut spill, 1);
            }
            contract_bf16(device, &weights, &l0, &scale, &mut proj_a);
        }
        if fills > 1 {
            load_fill_into(device, &spill, 1, &mut r_b);
        }
        if fills > 2 {
            broadcast_half_fill(device, coded, &mut spill, 2);
        }
        #[unroll]
        for f in 1..fills {
            let cur_r = if f % 2 == 1 { &r_b } else { &r_a };
            let l = fill_trf(device, cur_r);
            let (prev_proj, cur_proj) = if f % 2 == 1 {
                (&proj_a, &mut proj_b)
            } else {
                (&proj_b, &mut proj_a)
            };
            contract_bf16(device, &weights, &l, &scale, cur_proj);
            write_fill(device, prev_proj, &mut output, f - 1);
            if f + 1 < fills {
                if f % 2 == 1 {
                    load_fill_into(device, &spill, f + 1, &mut r_a);
                } else {
                    load_fill_into(device, &spill, f + 1, &mut r_b);
                }
            }
            if f + 2 < fills {
                broadcast_half_fill(device, coded, &mut spill, f + 2);
            }
        }
        let last_proj = if (fills - 1) % 2 == 1 {
            &proj_b
        } else {
            &proj_a
        };
        write_fill(device, last_proj, &mut output, fills - 1);
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<&CodedHalf<R, In, Out>, PlainEnvArg, &mut ()> for StationaryLinear<In, Out, TwoChips>
{
    type Output = HbmTensor<bf16, TwoChips, m![R, Out]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &CodedHalf<R, In, Out>,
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

/// Overlapped per-fill `Broadcast<2>` + `StationaryGrouped` (for `O_half` FP8 head-gather).
impl<In: AxisName, Out: AxisName, R: AxisName> !Op<&CodedHalf<R, In, Out>>
    for StationaryGrouped<In, Out, TwoChips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&CodedHalf<R, In, Out>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryGrouped<In, Out, TwoChips>
{
    type Output = GroupedOut<In, Out, R, TwoChips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        coded: &CodedHalf<R, In, Out>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryGrouped executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryGrouped requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryGrouped requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut spill: Spill<In, Out, R, TwoChips> = HbmTensor::new();
        broadcast_half_fill(device, coded, &mut spill, 0);
        let scale = self.weight.load_scale(device);
        let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
        let mut output: GroupedOut<In, Out, R, TwoChips> = HbmTensor::new();
        let mut proj_a: Projected<In, Out, TwoChips> = DmTensor::new();
        let mut proj_b: Projected<In, Out, TwoChips> = DmTensor::new();
        let fills = Fills::<R>::SIZE;
        let write_fill = |device: &mut Device,
                          src: &Projected<In, Out, TwoChips>,
                          dst: &mut GroupedOut<In, Out, R, TwoChips>,
                          at: usize| {
            let tile = dst.view_mut().tile::<m![{ FillIdx<R> }], 1, m![
                { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                { super::Cluster<Out> },
                { super::Blocks<In, Out> },
                Wide / 8,
                Wide % 8,
                Out % ({ Block<In, Out> })
            ]>(at);
            src.view().to_hbm_view(&mut device.tdma, tile);
        };
        let mut r_a: Replicas<In, Out, TwoChips> = DmTensor::new();
        let mut r_b: Replicas<In, Out, TwoChips> = DmTensor::new();
        if const { PanelCount::<In, Out>::SIZE == 2 } {
            self.weight.land_panel(device, &mut weights, 0);
            load_fill_into(device, &spill, 0, &mut r_a);
            let l0 = fill_trf(device, &r_a);
            super::contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj_a);
            self.weight.land_panel(device, &mut weights, 1);
            if fills > 1 {
                broadcast_half_fill(device, coded, &mut spill, 1);
            }
            super::contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj_a);
        } else {
            weights = self.weight.land_all(device);
            load_fill_into(device, &spill, 0, &mut r_a);
            let l0 = fill_trf(device, &r_a);
            if fills > 1 {
                broadcast_half_fill(device, coded, &mut spill, 1);
            }
            contract_bf16(device, &weights, &l0, &scale, &mut proj_a);
        }
        if fills > 1 {
            load_fill_into(device, &spill, 1, &mut r_b);
        }
        if fills > 2 {
            broadcast_half_fill(device, coded, &mut spill, 2);
        }
        #[unroll]
        for f in 1..fills {
            let cur_r = if f % 2 == 1 { &r_b } else { &r_a };
            let l = fill_trf(device, cur_r);
            let (prev_proj, cur_proj) = if f % 2 == 1 {
                (&proj_a, &mut proj_b)
            } else {
                (&proj_b, &mut proj_a)
            };
            contract_bf16(device, &weights, &l, &scale, cur_proj);
            write_fill(device, prev_proj, &mut output, f - 1);
            if f + 1 < fills {
                if f % 2 == 1 {
                    load_fill_into(device, &spill, f + 1, &mut r_a);
                } else {
                    load_fill_into(device, &spill, f + 1, &mut r_b);
                }
            }
            if f + 2 < fills {
                broadcast_half_fill(device, coded, &mut spill, f + 2);
            }
        }
        let last_proj = if (fills - 1) % 2 == 1 {
            &proj_b
        } else {
            &proj_a
        };
        write_fill(device, last_proj, &mut output, fills - 1);
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<&CodedHalf<R, In, Out>, PlainEnvArg, &mut ()> for StationaryGrouped<In, Out, TwoChips>
{
    type Output = GroupedOut<In, Out, R, TwoChips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &CodedHalf<R, In, Out>,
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

#[derive(DeviceSend)]
pub struct StationaryDownHalves<I: AxisName, H: AxisName, NextOut: AxisName> {
    pub weight: StationaryWeight<I, H, TwoChips>,
    next: PhantomData<NextOut>,
}

impl<I: AxisName, H: AxisName, NextOut: AxisName> StationaryDownHalves<I, H, NextOut> {
    pub fn new(
        codes: HbmTensor<f8e4m3, TwoChips, Slabs<I, H>>,
        scale: ScaleTensor<TwoChips>,
    ) -> Self {
        Self {
            weight: StationaryWeight::new(codes, scale),
            next: PhantomData,
        }
    }
}

impl<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName> !Op<&Spill<I, H, R, TwoChips>>
    for StationaryDownHalves<I, H, NextOut>
{
}

impl<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Spill<I, H, R, TwoChips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryDownHalves<I, H, NextOut>
{
    type Output = HalfRows<R, H>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        spill: &Spill<I, H, R, TwoChips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryDownHalves executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryDownHalves requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "StationaryDownHalves requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let summed = down_reduce_to_dm::<I, H, NextOut, R>(device, &self.weight, spill);
        let mut out: HalfRows<R, H> = HbmTensor::new();
        summed.view().to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<&Spill<I, H, R, TwoChips>, PlainEnvArg, &mut ()>
    for StationaryDownHalves<I, H, NextOut>
{
    type Output = HalfRows<R, H>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Spill<I, H, R, TwoChips>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(DeviceSend)]
pub struct StationaryDownHalvesNorm<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
> {
    pub weight: StationaryWeight<I, H, TwoChips>,
    pub norm: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    next: PhantomData<NextOut>,
}

impl<I: AxisName, H: AxisName, NextOut: AxisName, const EPSILON: usize, const INV_SCALE: usize>
    StationaryDownHalvesNorm<I, H, NextOut, EPSILON, INV_SCALE>
{
    pub fn new(
        codes: HbmTensor<f8e4m3, TwoChips, Slabs<I, H>>,
        scale: ScaleTensor<TwoChips>,
        norm: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    ) -> Self {
        Self {
            weight: StationaryWeight::new(codes, scale),
            norm,
            next: PhantomData,
        }
    }
}

impl<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
> !Op<&Spill<I, H, R, TwoChips>> for StationaryDownHalvesNorm<I, H, NextOut, EPSILON, INV_SCALE>
{
}

impl<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Spill<I, H, R, TwoChips>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryDownHalvesNorm<I, H, NextOut, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        spill: &Spill<I, H, R, TwoChips>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryDownHalvesNorm executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryDownHalvesNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryDownHalvesNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let summed = down_reduce_to_dm::<I, H, NextOut, R>(device, &self.weight, spill);
        norm_dm_to_coded::<H, NextOut, R, EPSILON, INV_SCALE>(device, &summed, &self.norm)
    }
}

impl<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&Spill<I, H, R, TwoChips>, PlainEnvArg, &mut ()>
    for StationaryDownHalvesNorm<I, H, NextOut, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Spill<I, H, R, TwoChips>,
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

#[derive(DeviceSend)]
pub struct StationaryMlpHalves<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    const DOWN_INV_SCALE: usize,
> {
    pub gated: super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
    pub down: StationaryWeight<I, H, TwoChips>,
    next: PhantomData<NextOut>,
}

impl<H: AxisName, I: AxisName, NextOut: AxisName, const DOWN_INV_SCALE: usize>
    StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    pub fn new(
        gated: super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
        down_codes: HbmTensor<f8e4m3, TwoChips, Slabs<I, H>>,
        down_scale: ScaleTensor<TwoChips>,
    ) -> Self {
        Self {
            gated,
            down: StationaryWeight::new(down_codes, down_scale),
            next: PhantomData,
        }
    }
}

impl<H: AxisName, I: AxisName, NextOut: AxisName, R: AxisName, const DOWN_INV_SCALE: usize>
    !Op<&CodedHalf<R, H, I>> for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&CodedHalf<R, H, I>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        coded: &CodedHalf<R, H, I>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalves executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalves requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "StationaryMlpHalves requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let (spill, down_w, down_s, down_r0) =
            self.gated.forward_land_down(device, coded, &self.down);
        let summed = down_reduce_preloaded_to_dm::<I, H, NextOut, R>(
            device, down_w, down_s, down_r0, &spill,
        );
        let mut out: HalfRows<R, H> = HbmTensor::new();
        summed.view().to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&CodedHalf<R, H, I>, PlainEnvArg, &mut ()>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &CodedHalf<R, H, I>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

#[derive(DeviceSend)]
pub struct StationaryMlpHalvesNorm<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
> {
    pub gated: super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
    pub down: StationaryWeight<I, H, TwoChips>,
    pub norm: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    next: PhantomData<NextOut>,
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
> StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    pub fn new(
        gated: super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
        down_codes: HbmTensor<f8e4m3, TwoChips, Slabs<I, H>>,
        down_scale: ScaleTensor<TwoChips>,
        norm: HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    ) -> Self {
        Self {
            gated,
            down: StationaryWeight::new(down_codes, down_scale),
            norm,
            next: PhantomData,
        }
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
> !Op<&CodedHalf<R, H, I>>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&CodedHalf<R, H, I>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        coded: &CodedHalf<R, H, I>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalvesNorm executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalvesNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryMlpHalvesNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let (spill, down_w, down_s, down_r0) =
            self.gated.forward_land_down(device, coded, &self.down);
        let summed = down_reduce_preloaded_to_dm::<I, H, NextOut, R>(
            device, down_w, down_s, down_r0, &spill,
        );
        norm_dm_to_coded::<H, NextOut, R, EPSILON, NEXT_INV_SCALE>(device, &summed, &self.norm)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<&CodedHalf<R, H, I>, PlainEnvArg, &mut ()>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &CodedHalf<R, H, I>,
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

fn wide_fills<R: AxisName>(live: usize) -> usize {
    (live.div_ceil(Wide::SIZE).div_ceil(2) * 2)
        .max(2)
        .min(Fills::<R>::SIZE)
}

impl<H: AxisName, Out: AxisName, R: AxisName, const EPSILON: usize, const INV_SCALE: usize>
    !Op<(&HalfRows<R, H>, usize)> for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
}

impl<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&HalfRows<R, H>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = (ResidualHalf<R, H, Out>, CodedHalf<R, H, Out>);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&HalfRows<R, H>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "HalvesRmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesRmsNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesRmsNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut res_out: ResidualHalf<R, H, Out> = DmTensor::new();
        let mut out: CodedHalf<R, H, Out> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            load_tile_res::<H, Out, R, Narrow16>(device, input, &mut res_out);
            norm_tile_view::<H, Out, R, Narrow16, EPSILON, INV_SCALE>(
                device,
                Narrow16::slice_norm(res_out.view()),
                &self.weight,
                &mut out,
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                load_tile_res::<H, Out, R, Narrow32>(device, input, &mut res_out);
                norm_tile_view::<H, Out, R, Narrow32, EPSILON, INV_SCALE>(
                    device,
                    Narrow32::slice_norm(res_out.view()),
                    &self.weight,
                    &mut out,
                );
            } else {
                load_tile_res::<H, Out, R, Narrow64>(device, input, &mut res_out);
                norm_tile_view::<H, Out, R, Narrow64, EPSILON, INV_SCALE>(
                    device,
                    Narrow64::slice_norm(res_out.view()),
                    &self.weight,
                    &mut out,
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            load_wide_half_rows::<H, Out, R>(device, input, &mut res_out, fills);
            norm_dm_live_to_coded_into::<H, Out, R, EPSILON, INV_SCALE>(
                device,
                &res_out,
                &self.weight,
                fills,
                &mut out,
            );
        } else if live <= NARROW128_LIMIT {
            load_tile_res::<H, Out, R, Narrow128>(device, input, &mut res_out);
            norm_tile_view::<H, Out, R, Narrow128, EPSILON, INV_SCALE>(
                device,
                Narrow128::slice_norm(res_out.view()),
                &self.weight,
                &mut out,
            );
        } else {
            load_tile_res::<H, Out, R, Wide>(device, input, &mut res_out);
            norm_tile_view::<H, Out, R, Wide, EPSILON, INV_SCALE>(
                device,
                Wide::slice_norm(res_out.view()),
                &self.weight,
                &mut out,
            );
        }
        (res_out, out)
    }
}

impl<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&HalfRows<R, H>, usize), PlainEnvArg, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = (ResidualHalf<R, H, Out>, CodedHalf<R, H, Out>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&HalfRows<R, H>, usize),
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
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
> !Op<(&GroupedOut<In, Part<H, 2>, R, TwoChips>, usize)>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&GroupedOut<In, Part<H, 2>, R, TwoChips>, usize),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&GroupedOut<In, Part<H, 2>, R, TwoChips>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "HalvesRmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesRmsNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesRmsNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut out: CodedHalf<R, H, Out> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            let rows = load_grouped_out_tile::<In, H, Out, R, Narrow16>(device, input);
            norm_tile_to_coded_into::<H, Out, R, Narrow16, EPSILON, INV_SCALE>(
                device,
                &rows,
                &self.weight,
                &mut out,
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                let rows = load_grouped_out_tile::<In, H, Out, R, Narrow32>(device, input);
                norm_tile_to_coded_into::<H, Out, R, Narrow32, EPSILON, INV_SCALE>(
                    device,
                    &rows,
                    &self.weight,
                    &mut out,
                );
            } else {
                let rows = load_grouped_out_tile::<In, H, Out, R, Narrow64>(device, input);
                norm_tile_to_coded_into::<H, Out, R, Narrow64, EPSILON, INV_SCALE>(
                    device,
                    &rows,
                    &self.weight,
                    &mut out,
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            norm_grouped_wide_to_coded_into::<In, H, Out, R, EPSILON, INV_SCALE>(
                device,
                input,
                &self.weight,
                fills,
                &mut out,
            );
        } else if live <= NARROW128_LIMIT {
            let rows = load_grouped_out_tile::<In, H, Out, R, Narrow128>(device, input);
            norm_tile_to_coded_into::<H, Out, R, Narrow128, EPSILON, INV_SCALE>(
                device,
                &rows,
                &self.weight,
                &mut out,
            );
        } else {
            let rows = load_grouped_out_tile::<In, H, Out, R, Wide>(device, input);
            norm_tile_to_coded_into::<H, Out, R, Wide, EPSILON, INV_SCALE>(
                device,
                &rows,
                &self.weight,
                &mut out,
            );
        }
        out
    }
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&GroupedOut<In, Part<H, 2>, R, TwoChips>, usize), PlainEnvArg, &mut ()>
    for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = CodedHalf<R, H, Out>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&GroupedOut<In, Part<H, 2>, R, TwoChips>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    PrevOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>
    !Op<(
        &GroupedOut<In, Part<H, 2>, R, TwoChips>,
        &ResidualHalf<R, H, PrevOut>,
        usize,
    )> for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    PrevOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &GroupedOut<In, Part<H, 2>, R, TwoChips>,
            &ResidualHalf<R, H, PrevOut>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = (ResidualHalf<R, H, Out>, CodedHalf<R, H, Out>);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, residual, live): (
            &GroupedOut<In, Part<H, 2>, R, TwoChips>,
            &ResidualHalf<R, H, PrevOut>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "HalvesRmsNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesRmsNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesRmsNorm requires Quant::Inherit or Quant::Fp8"
            );
            assert!(
                super::PartInputs::<H, PrevOut>::SIZE == super::PartInputs::<H, Out>::SIZE,
                "HalvesRmsNorm residual requires matching input chunk width"
            );
        }
        // SAFETY: `PartInputs::<H, PrevOut>::SIZE == PartInputs::<H, Out>::SIZE`.
        let prev_view: DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        > = unsafe { residual.view().reshape() };
        let mut res_out: ResidualHalf<R, H, Out> = DmTensor::new();
        let mut out: CodedHalf<R, H, Out> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            residual_norm_tile::<In, H, Out, R, Narrow16, EPSILON, INV_SCALE>(
                device,
                (input, prev_view, &self.weight),
                (&mut res_out, &mut out),
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                residual_norm_tile::<In, H, Out, R, Narrow32, EPSILON, INV_SCALE>(
                    device,
                    (input, prev_view, &self.weight),
                    (&mut res_out, &mut out),
                );
            } else {
                residual_norm_tile::<In, H, Out, R, Narrow64, EPSILON, INV_SCALE>(
                    device,
                    (input, prev_view, &self.weight),
                    (&mut res_out, &mut out),
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            residual_norm_wide::<In, H, Out, R, EPSILON, INV_SCALE>(
                device,
                (input, prev_view, &self.weight, fills),
                (&mut res_out, &mut out),
            );
        } else if live <= NARROW128_LIMIT {
            residual_norm_tile::<In, H, Out, R, Narrow128, EPSILON, INV_SCALE>(
                device,
                (input, prev_view, &self.weight),
                (&mut res_out, &mut out),
            );
        } else {
            residual_norm_tile::<In, H, Out, R, Wide, EPSILON, INV_SCALE>(
                device,
                (input, prev_view, &self.weight),
                (&mut res_out, &mut out),
            );
        }
        (res_out, out)
    }
}

impl<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    PrevOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &GroupedOut<In, Part<H, 2>, R, TwoChips>,
            &ResidualHalf<R, H, PrevOut>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for HalvesRmsNorm<H, Out, EPSILON, INV_SCALE>
{
    type Output = (ResidualHalf<R, H, Out>, CodedHalf<R, H, Out>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &GroupedOut<In, Part<H, 2>, R, TwoChips>,
            &ResidualHalf<R, H, PrevOut>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<Q: AxisName, LocalQ: AxisName, Out: AxisName, R: AxisName>
    !Op<(&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, usize)> for HalvesHeadGather<Q, Out>
{
}

impl<
    Q: AxisName,
    LocalQ: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, usize),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for HalvesHeadGather<Q, Out>
{
    type Output = CodedHalf<R, Q, Out>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (input, live): (&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, usize),
    ) -> Self::Output {
        type Ch<Q, Out> = Chunk<Q, Out>;
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub | Context::Tdma),
                "HalvesHeadGather executes on Main, Sub, or Tdma"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "HalvesHeadGather requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "HalvesHeadGather requires Quant::Inherit or Quant::Fp8"
            );
            assert!(LocalQ::SIZE * 2 == Q::SIZE);
            assert!(R::SIZE.is_multiple_of(Wide::SIZE));
            assert!(LocalQ::SIZE.is_multiple_of(super::PartInputs::<Q, Out>::SIZE));
            assert!(
                (LocalQ::SIZE / super::PartInputs::<Q, Out>::SIZE) * 8 == crate::specialize::SLICES
            );
        }
        let mut out: CodedHalf<R, Q, Out> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            head_gather_tile::<Q, LocalQ, Out, R, Narrow16>(device, input, &mut out);
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                head_gather_tile::<Q, LocalQ, Out, R, Narrow32>(device, input, &mut out);
            } else {
                head_gather_tile::<Q, LocalQ, Out, R, Narrow64>(device, input, &mut out);
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            // SAFETY: `LocalQ` has the same size and contiguous chunk layout as `Part<Q, 2>`.
            let view = unsafe {
                input.view().reshape::<TwoChips, m![
                    R / Wide,
                    { HalfParts<Q, Out> },
                    R % Wide,
                    { HalfH<Q> } % ({ Ch<Q, Out> })
                ]>()
            };
            for f in 0..fills {
                let src = view.tile::<m![R / Wide], 1, m![
                    R / Wide = 1 # (R / Wide),
                    { HalfParts<Q, Out> },
                    R % Wide,
                    { HalfH<Q> } % ({ Ch<Q, Out> })
                ]>(f);
                let dst = out.view_mut().tile::<m![R / Wide], 1, m![
                    R / Wide = 1 #{!} (R / Wide),
                    R % 16,
                    { HalfH<Q> } % ({ Ch<Q, Out> })
                ]>(f);
                src.to_dm_view(&mut device.tdma, dst);
            }
        } else if live <= NARROW128_LIMIT {
            head_gather_tile::<Q, LocalQ, Out, R, Narrow128>(device, input, &mut out);
        } else {
            head_gather_tile::<Q, LocalQ, Out, R, Wide>(device, input, &mut out);
        }
        out
    }
}

impl<Q: AxisName, LocalQ: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<(&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, usize), PlainEnvArg, &mut ()>
    for HalvesHeadGather<Q, Out>
{
    type Output = CodedHalf<R, Q, Out>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Sub }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName> !Op<(&CodedHalf<R, In, Out>, usize)>
    for StationaryLinear<In, Out, TwoChips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&CodedHalf<R, In, Out>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryLinear<In, Out, TwoChips>
{
    type Output = HbmTensor<bf16, TwoChips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, live): (&CodedHalf<R, In, Out>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryLinear executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryLinear requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryLinear requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut spill: Spill<In, Out, R, TwoChips> = HbmTensor::new();
        let mut output: HbmTensor<bf16, TwoChips, m![R, Out]> = HbmTensor::new();
        if live <= NARROW16_LIMIT {
            linear_tile::<In, Out, R, Narrow16>(&self.weight, device, coded, &mut output);
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                linear_tile::<In, Out, R, Narrow32>(&self.weight, device, coded, &mut output);
            } else {
                linear_tile::<In, Out, R, Narrow64>(&self.weight, device, coded, &mut output);
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let write_fill = |device: &mut Device,
                              src: &Projected<In, Out, TwoChips, Wide>,
                              dst: &mut HbmTensor<bf16, TwoChips, m![R, Out]>,
                              at: usize| {
                // SAFETY: `R == Fills * Wide` and `Out == 2 * Blocks * Block`, preserving cells.
                let tile = unsafe {
                    dst.view_mut().reshape::<TwoChips, m![
                        { FillIdx<R> },
                        Wide / 8,
                        Wide % 8,
                        { super::Cluster<Out> },
                        { super::Blocks<In, Out> },
                        Out % ({ Block<In, Out> })
                    ]>()
                }
                .tile::<m![{ FillIdx<R> }], 1, m![
                    { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                    Wide / 8,
                    Wide % 8,
                    { super::Cluster<Out> },
                    { super::Blocks<In, Out> },
                    Out % ({ Block<In, Out> })
                ]>(at);
                src.view().to_hbm_view(&mut device.tdma, tile);
            };
            broadcast_half_fill(device, coded, &mut spill, 0);
            let scale = self.weight.load_scale(device);
            let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
            let mut proj_a: Projected<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut proj_b: Projected<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut r_a: Replicas<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut r_b: Replicas<In, Out, TwoChips, Wide> = DmTensor::new();
            if const { PanelCount::<In, Out>::SIZE == 2 } {
                self.weight.land_panel(device, &mut weights, 0);
                load_fill_into(device, &spill, 0, &mut r_a);
                let l0 = fill_trf(device, &r_a);
                contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj_a);
                self.weight.land_panel(device, &mut weights, 1);
                broadcast_half_fill(device, coded, &mut spill, 1);
                contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj_a);
            } else {
                weights = self.weight.land_all(device);
                load_fill_into(device, &spill, 0, &mut r_a);
                let l0 = fill_trf(device, &r_a);
                broadcast_half_fill(device, coded, &mut spill, 1);
                contract_bf16(device, &weights, &l0, &scale, &mut proj_a);
            }
            load_fill_into(device, &spill, 1, &mut r_b);
            if fills == 2 {
                let l1 = fill_trf(device, &r_b);
                contract_bf16(device, &weights, &l1, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, 0);
                write_fill(device, &proj_b, &mut output, 1);
            } else {
                broadcast_half_fill(device, coded, &mut spill, 2);
                let mid_pairs = (fills - 4) / 2;
                for p in 0..mid_pairs {
                    let f1 = 2 * p + 1;
                    let l1 = fill_trf(device, &r_b);
                    contract_bf16(device, &weights, &l1, &scale, &mut proj_b);
                    write_fill(device, &proj_a, &mut output, f1 - 1);
                    load_fill_into(device, &spill, f1 + 1, &mut r_a);
                    broadcast_half_fill(device, coded, &mut spill, f1 + 2);
                    let f2 = f1 + 1;
                    let l2 = fill_trf(device, &r_a);
                    contract_bf16(device, &weights, &l2, &scale, &mut proj_a);
                    write_fill(device, &proj_b, &mut output, f2 - 1);
                    load_fill_into(device, &spill, f2 + 1, &mut r_b);
                    broadcast_half_fill(device, coded, &mut spill, f2 + 2);
                }
                let f_a = fills - 3;
                let la = fill_trf(device, &r_b);
                contract_bf16(device, &weights, &la, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, f_a - 1);
                load_fill_into(device, &spill, f_a + 1, &mut r_a);
                broadcast_half_fill(device, coded, &mut spill, f_a + 2);

                let f_b = fills - 2;
                let lb = fill_trf(device, &r_a);
                contract_bf16(device, &weights, &lb, &scale, &mut proj_a);
                write_fill(device, &proj_b, &mut output, f_b - 1);
                load_fill_into(device, &spill, f_b + 1, &mut r_b);

                let f_c = fills - 1;
                let lc = fill_trf(device, &r_b);
                contract_bf16(device, &weights, &lc, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, f_c - 1);
                write_fill(device, &proj_b, &mut output, f_c);
            }
        } else if live <= NARROW128_LIMIT {
            linear_tile::<In, Out, R, Narrow128>(&self.weight, device, coded, &mut output);
        } else {
            linear_tile::<In, Out, R, Wide>(&self.weight, device, coded, &mut output);
        }
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<(&CodedHalf<R, In, Out>, usize), PlainEnvArg, &mut ()>
    for StationaryLinear<In, Out, TwoChips>
{
    type Output = HbmTensor<bf16, TwoChips, m![R, Out]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, In, Out>, usize),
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

impl<In: AxisName, Out: AxisName, R: AxisName> !Op<(&CodedHalf<R, In, Out>, usize)>
    for StationaryGrouped<In, Out, TwoChips>
{
}

impl<
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&CodedHalf<R, In, Out>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryGrouped<In, Out, TwoChips>
{
    type Output = GroupedOut<In, Out, R, TwoChips>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, live): (&CodedHalf<R, In, Out>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryGrouped executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryGrouped requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryGrouped requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut spill: Spill<In, Out, R, TwoChips> = HbmTensor::new();
        let mut output: GroupedOut<In, Out, R, TwoChips> = HbmTensor::new();
        if live <= NARROW16_LIMIT {
            grouped_tile::<In, Out, R, Narrow16>(&self.weight, device, coded, &mut output);
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                grouped_tile::<In, Out, R, Narrow32>(&self.weight, device, coded, &mut output);
            } else {
                grouped_tile::<In, Out, R, Narrow64>(&self.weight, device, coded, &mut output);
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let write_fill = |device: &mut Device,
                              src: &Projected<In, Out, TwoChips, Wide>,
                              dst: &mut GroupedOut<In, Out, R, TwoChips>,
                              at: usize| {
                let tile = dst.view_mut().tile::<m![{ FillIdx<R> }], 1, m![
                    { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
                    { super::Cluster<Out> },
                    { super::Blocks<In, Out> },
                    Wide / 8,
                    Wide % 8,
                    Out % ({ Block<In, Out> })
                ]>(at);
                src.view().to_hbm_view(&mut device.tdma, tile);
            };
            broadcast_half_fill(device, coded, &mut spill, 0);
            let scale = self.weight.load_scale(device);
            let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
            let mut proj_a: Projected<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut proj_b: Projected<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut r_a: Replicas<In, Out, TwoChips, Wide> = DmTensor::new();
            let mut r_b: Replicas<In, Out, TwoChips, Wide> = DmTensor::new();
            if const { PanelCount::<In, Out>::SIZE == 2 } {
                self.weight.land_panel(device, &mut weights, 0);
                load_fill_into(device, &spill, 0, &mut r_a);
                let l0 = fill_trf(device, &r_a);
                contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj_a);
                self.weight.land_panel(device, &mut weights, 1);
                broadcast_half_fill(device, coded, &mut spill, 1);
                contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj_a);
            } else {
                weights = self.weight.land_all(device);
                load_fill_into(device, &spill, 0, &mut r_a);
                let l0 = fill_trf(device, &r_a);
                broadcast_half_fill(device, coded, &mut spill, 1);
                contract_bf16(device, &weights, &l0, &scale, &mut proj_a);
            }
            load_fill_into(device, &spill, 1, &mut r_b);
            let mut l_b = fill_trf(device, &r_b);
            if fills == 2 {
                contract_bf16(device, &weights, &l_b, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, 0);
                write_fill(device, &proj_b, &mut output, 1);
            } else {
                broadcast_half_fill(device, coded, &mut spill, 2);
                let mid_pairs = (fills - 4) / 2;
                for p in 0..mid_pairs {
                    let f1 = 2 * p + 1;
                    contract_bf16(device, &weights, &l_b, &scale, &mut proj_b);
                    write_fill(device, &proj_a, &mut output, f1 - 1);
                    load_fill_into(device, &spill, f1 + 1, &mut r_a);
                    let l_a = fill_trf(device, &r_a);
                    broadcast_half_fill(device, coded, &mut spill, f1 + 2);
                    let f2 = f1 + 1;
                    contract_bf16(device, &weights, &l_a, &scale, &mut proj_a);
                    write_fill(device, &proj_b, &mut output, f2 - 1);
                    load_fill_into(device, &spill, f2 + 1, &mut r_b);
                    l_b = fill_trf(device, &r_b);
                    broadcast_half_fill(device, coded, &mut spill, f2 + 2);
                }
                let f_a = fills - 3;
                contract_bf16(device, &weights, &l_b, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, f_a - 1);
                load_fill_into(device, &spill, f_a + 1, &mut r_a);
                let l_a = fill_trf(device, &r_a);
                broadcast_half_fill(device, coded, &mut spill, f_a + 2);

                let f_b = fills - 2;
                contract_bf16(device, &weights, &l_a, &scale, &mut proj_a);
                write_fill(device, &proj_b, &mut output, f_b - 1);
                load_fill_into(device, &spill, f_b + 1, &mut r_b);
                let l_c = fill_trf(device, &r_b);

                let f_c = fills - 1;
                contract_bf16(device, &weights, &l_c, &scale, &mut proj_b);
                write_fill(device, &proj_a, &mut output, f_c - 1);
                write_fill(device, &proj_b, &mut output, f_c);
            }
        } else if live <= NARROW128_LIMIT {
            grouped_tile::<In, Out, R, Narrow128>(&self.weight, device, coded, &mut output);
        } else {
            grouped_tile::<In, Out, R, Wide>(&self.weight, device, coded, &mut output);
        }
        output
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, PlainEnvArg: PlainEnv>
    Module<(&CodedHalf<R, In, Out>, usize), PlainEnvArg, &mut ()>
    for StationaryGrouped<In, Out, TwoChips>
{
    type Output = GroupedOut<In, Out, R, TwoChips>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, In, Out>, usize),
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

impl<H: AxisName, I: AxisName, NextOut: AxisName, R: AxisName, const DOWN_INV_SCALE: usize>
    !Op<(&CodedHalf<R, H, I>, usize)> for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&CodedHalf<R, H, I>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, live): (&CodedHalf<R, H, I>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalves executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalves requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "StationaryMlpHalves requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let mut out: HalfRows<R, H> = HbmTensor::new();
        if live <= NARROW16_LIMIT {
            let proj = self.gated.forward_down_tile::<Narrow16>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Narrow16>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow16>(device, &proj);
            store_half_rows_tile::<H, NextOut, R, Narrow16>(device, &sum, &mut out);
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                let proj = self.gated.forward_down_tile::<Narrow32>(
                    device,
                    |d, s| broadcast_half_tile::<H, I, R, Narrow32>(d, coded, s),
                    &self.down,
                );
                let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow32>(device, &proj);
                store_half_rows_tile::<H, NextOut, R, Narrow32>(device, &sum, &mut out);
            } else {
                let proj = self.gated.forward_down_tile::<Narrow64>(
                    device,
                    |d, s| broadcast_half_tile::<H, I, R, Narrow64>(d, coded, s),
                    &self.down,
                );
                let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow64>(device, &proj);
                store_half_rows_tile::<H, NextOut, R, Narrow64>(device, &sum, &mut out);
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let (spill, down_w, down_s, down_r0) = self
                .gated
                .forward_land_down_wide(device, coded, &self.down, fills);
            let summed = down_reduce_wide_preloaded_to_dm::<I, H, NextOut, R>(
                device, down_w, down_s, down_r0, &spill, fills,
            );
            store_wide_half_rows::<H, NextOut, R>(device, &summed, &mut out, fills);
        } else if live <= NARROW128_LIMIT {
            let proj = self.gated.forward_down_tile::<Narrow128>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Narrow128>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow128>(device, &proj);
            store_half_rows_tile::<H, NextOut, R, Narrow128>(device, &sum, &mut out);
        } else {
            let proj = self.gated.forward_down_tile::<Wide>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Wide>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Wide>(device, &proj);
            store_half_rows_tile::<H, NextOut, R, Wide>(device, &sum, &mut out);
        }
        out
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&CodedHalf<R, H, I>, usize), PlainEnvArg, &mut ()>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, H, I>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
> !Op<(&CodedHalf<R, H, I>, usize)>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&CodedHalf<R, H, I>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, live): (&CodedHalf<R, H, I>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalvesNorm executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalvesNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryMlpHalvesNorm requires Quant::Inherit or Quant::Fp8"
            );
        }
        let mut out: CodedHalf<R, H, NextOut> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            let proj = self.gated.forward_down_tile::<Narrow16>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Narrow16>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow16>(device, &proj);
            norm_tile_to_coded_into::<H, NextOut, R, Narrow16, EPSILON, NEXT_INV_SCALE>(
                device, &sum, &self.norm, &mut out,
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                let proj = self.gated.forward_down_tile::<Narrow32>(
                    device,
                    |d, s| broadcast_half_tile::<H, I, R, Narrow32>(d, coded, s),
                    &self.down,
                );
                let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow32>(device, &proj);
                norm_tile_to_coded_into::<H, NextOut, R, Narrow32, EPSILON, NEXT_INV_SCALE>(
                    device, &sum, &self.norm, &mut out,
                );
            } else {
                let proj = self.gated.forward_down_tile::<Narrow64>(
                    device,
                    |d, s| broadcast_half_tile::<H, I, R, Narrow64>(d, coded, s),
                    &self.down,
                );
                let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow64>(device, &proj);
                norm_tile_to_coded_into::<H, NextOut, R, Narrow64, EPSILON, NEXT_INV_SCALE>(
                    device, &sum, &self.norm, &mut out,
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let (spill, down_w, down_s, down_r0) = self
                .gated
                .forward_land_down_wide(device, coded, &self.down, fills);
            down_reduce_wide_preloaded_to_coded_into::<I, H, NextOut, R, EPSILON, NEXT_INV_SCALE>(
                device, down_w, down_s, down_r0, &spill, &self.norm, fills, &mut out,
            );
        } else if live <= NARROW128_LIMIT {
            let proj = self.gated.forward_down_tile::<Narrow128>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Narrow128>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Narrow128>(device, &proj);
            norm_tile_to_coded_into::<H, NextOut, R, Narrow128, EPSILON, NEXT_INV_SCALE>(
                device, &sum, &self.norm, &mut out,
            );
        } else {
            let proj = self.gated.forward_down_tile::<Wide>(
                device,
                |d, s| broadcast_half_tile::<H, I, R, Wide>(d, coded, s),
                &self.down,
            );
            let sum = down_reduce_tile_to_dm::<I, H, NextOut, Wide>(device, &proj);
            norm_tile_to_coded_into::<H, NextOut, R, Wide, EPSILON, NEXT_INV_SCALE>(
                device, &sum, &self.norm, &mut out,
            );
        }
        out
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&CodedHalf<R, H, I>, usize), PlainEnvArg, &mut ()>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = CodedHalf<R, H, NextOut>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, H, I>, usize),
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

impl<H: AxisName, I: AxisName, NextOut: AxisName, R: AxisName, const DOWN_INV_SCALE: usize>
    !Op<(&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize)>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, residual, live): (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalves executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalves requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "StationaryMlpHalves requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(
                super::PartInputs::<H, I>::SIZE == super::PartInputs::<H, NextOut>::SIZE,
                "StationaryMlpHalves residual requires matching input chunk width"
            );
        }
        // SAFETY: `PartInputs::<H, I>::SIZE == PartInputs::<H, NextOut>::SIZE`.
        let prev_view: DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        > = unsafe { residual.view().reshape() };
        let mut out: HalfRows<R, H> = HbmTensor::new();
        if live <= NARROW16_LIMIT {
            mlp_tail_tile::<H, I, NextOut, R, Narrow16, DOWN_INV_SCALE>(
                device,
                (&self.gated, &self.down),
                (coded, prev_view, &mut out),
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                mlp_tail_tile::<H, I, NextOut, R, Narrow32, DOWN_INV_SCALE>(
                    device,
                    (&self.gated, &self.down),
                    (coded, prev_view, &mut out),
                );
            } else {
                mlp_tail_tile::<H, I, NextOut, R, Narrow64, DOWN_INV_SCALE>(
                    device,
                    (&self.gated, &self.down),
                    (coded, prev_view, &mut out),
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let (spill, down_w, down_s, down_r0) = self
                .gated
                .forward_land_down_wide(device, coded, &self.down, fills);
            let sum = down_reduce_wide_res::<I, H, NextOut, R>(
                device,
                (down_w, down_s, down_r0),
                (&spill, prev_view, fills),
            );
            store_wide_half_rows::<H, NextOut, R>(device, &sum, &mut out, fills);
        } else if live <= NARROW128_LIMIT {
            mlp_tail_tile::<H, I, NextOut, R, Narrow128, DOWN_INV_SCALE>(
                device,
                (&self.gated, &self.down),
                (coded, prev_view, &mut out),
            );
        } else {
            mlp_tail_tile::<H, I, NextOut, R, Wide, DOWN_INV_SCALE>(
                device,
                (&self.gated, &self.down),
                (coded, prev_view, &mut out),
            );
        }
        out
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const DOWN_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize), PlainEnvArg, &mut ()>
    for StationaryMlpHalves<H, I, NextOut, DOWN_INV_SCALE>
{
    type Output = HalfRows<R, H>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Bf16 }>>::default(),
            state,
            input,
        )
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
> !Op<(&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize)>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = (ResidualHalf<R, H, NextOut>, CodedHalf<R, H, NextOut>);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (coded, residual, live): (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StationaryMlpHalvesNorm executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StationaryMlpHalvesNorm requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Fp8),
                "StationaryMlpHalvesNorm requires Quant::Inherit or Quant::Fp8"
            );
            assert!(
                super::PartInputs::<H, I>::SIZE == super::PartInputs::<H, NextOut>::SIZE,
                "StationaryMlpHalvesNorm residual requires matching input chunk width"
            );
        }
        // SAFETY: `PartInputs::<H, I>::SIZE == PartInputs::<H, NextOut>::SIZE`.
        let prev_view: DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        > = unsafe { residual.view().reshape() };
        let mut res_out: ResidualHalf<R, H, NextOut> = DmTensor::new();
        let mut out: CodedHalf<R, H, NextOut> = DmTensor::new();
        if live <= NARROW16_LIMIT {
            mlp_norm_tile::<H, I, NextOut, R, Narrow16, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>(
                device,
                (&self.gated, &self.down, &self.norm),
                (coded, prev_view),
                (&mut res_out, &mut out),
            );
        } else if live <= NARROW64_LIMIT {
            if live <= NARROW32_LIMIT {
                mlp_norm_tile::<H, I, NextOut, R, Narrow32, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>(
                    device,
                    (&self.gated, &self.down, &self.norm),
                    (coded, prev_view),
                    (&mut res_out, &mut out),
                );
            } else {
                mlp_norm_tile::<H, I, NextOut, R, Narrow64, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>(
                    device,
                    (&self.gated, &self.down, &self.norm),
                    (coded, prev_view),
                    (&mut res_out, &mut out),
                );
            }
        } else if live > NARROW_LIMIT {
            let fills = wide_fills::<R>(live);
            let (spill, down_w, down_s, down_r0) = self
                .gated
                .forward_land_down_wide(device, coded, &self.down, fills);
            down_reduce_wide_norm::<I, H, NextOut, R, EPSILON, NEXT_INV_SCALE>(
                device,
                (down_w, down_s, down_r0),
                (&spill, prev_view, &self.norm, fills),
                (&mut res_out, &mut out),
            );
        } else if live <= NARROW128_LIMIT {
            mlp_norm_tile::<H, I, NextOut, R, Narrow128, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>(
                device,
                (&self.gated, &self.down, &self.norm),
                (coded, prev_view),
                (&mut res_out, &mut out),
            );
        } else {
            mlp_norm_tile::<H, I, NextOut, R, Wide, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>(
                device,
                (&self.gated, &self.down, &self.norm),
                (coded, prev_view),
                (&mut res_out, &mut out),
            );
        }
        (res_out, out)
    }
}

impl<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
    PlainEnvArg: PlainEnv,
> Module<(&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize), PlainEnvArg, &mut ()>
    for StationaryMlpHalvesNorm<H, I, NextOut, EPSILON, DOWN_INV_SCALE, NEXT_INV_SCALE>
{
    type Output = (ResidualHalf<R, H, NextOut>, CodedHalf<R, H, NextOut>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&CodedHalf<R, H, I>, &ResidualHalf<R, H, I>, usize),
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

/// Broadcast a single 256-row fill `at` from `coded` into both chips' `spill` (`Broadcast<2>`).
pub(crate) fn broadcast_half_fill<In: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    coded: &CodedHalf<R, In, Out>,
    spill: &mut Spill<In, Out, R, TwoChips>,
    at: usize,
) {
    type Ch<In, Out> = Chunk<In, Out>;
    let fill_view = coded.view().tile::<m![R / Wide], 1, m![
        R / Wide = 1 # (R / Wide),
        R % 16,
        { HalfH<In> } % ({ Ch<In, Out> })
    ]>(at);
    // SAFETY: each chip writes its own `In/2` half of fill `at` directly into both chips' `Spill`.
    let dst = unsafe {
        spill.view_mut().reshape::<Broadcast<2>, m![
            R / Wide,
            { Symbol<Shard<2>> },
            { HalfParts<In, Out> },
            R % Wide,
            { HalfH<In> } % ({ Ch<In, Out> })
        ]>()
    }
    .tile::<m![R / Wide], 1, m![
        R / Wide = 1 #{!} (R / Wide),
        { Symbol<Shard<2>> },
        { HalfParts<In, Out> },
        R % Wide,
        { HalfH<In> } % ({ Ch<In, Out> })
    ]>(at);
    fill_view.to_hbm_view(&mut device.tdma, dst);
}

fn norm_dm_to_coded<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    rows: &NormDm<bf16, R, H, Out>,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
) -> CodedHalf<R, H, Out> {
    type Ch<H, Out> = Chunk<H, Out>;
    const {
        assert!(R::SIZE.is_multiple_of(Wide::SIZE));
        assert!(Part::<H, 2>::SIZE.is_multiple_of(super::PartInputs::<H, Out>::SIZE));
        assert!(
            (Part::<H, 2>::SIZE / super::PartInputs::<H, Out>::SIZE) * 8
                == crate::specialize::SLICES
        );
    }
    let inv_scale = const { f32::from_bits(INV_SCALE as u32) };
    let inv_h = const { 1.0_f32 / (H::SIZE as f32) };

    let gain_dm: DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> })],
    > = weight.to_dm(&mut device.tdma);
    let gain: VrfTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8, { HalfH<H> } % 8],
    > = device
        .sub
        .begin(gain_dm.view())
        .fetch::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .to_vrf();

    let local_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(rows.view())
        .fetch::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Part<H, 2>, m![R / Wide, R % 16], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(
            ClipBinaryOpF32::Add,
            const {
                f32::from_bits(EPSILON as u32)
                    / ((H::SIZE / super::PartInputs::<H, Out>::SIZE) as f32)
            },
        )
        .vector_inter_slice_reduce::<ReducedNormSlices<R, H, Out>, m![R / Wide, R % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // Exchange only 1 slice per row-group (`Peers::total`: 32x less PCIe than replicating).
    let mut terms: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        m![{ FillRowSlices<R> }, Term # ({ HalfBcast<H, Out> })],
        m![R / Wide, R % 16, 1 # 8],
    > = DmTensor::new();
    let first = || {
        local_sq
            .view()
            .slice_tile::<m![{ HalfBcast<H, Out> }], 1, m![
                { FillRowSlices<R> },
                { HalfBcast<H, Out> } = 1 # ({ HalfBcast<H, Out> })
            ]>(0)
    };
    first().to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { FillRowSlices<R> },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(0),
    );
    first().chip_shuffle([1, 0]).to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { FillRowSlices<R> },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(1),
    );

    let total_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(terms.view())
        .fetch::<m![R / Wide, R % 16], m![1 # 8]>()
        .collect::<m![R / Wide, R % 16], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<ReducedNormSlices<R, H, Out>, m![R / Wide, R % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // SAFETY: every `HalfBcast` slice holds the identical row total, matching `HalfParts`.
    let total_view: DmTensorView<
        '_,
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = unsafe { total_sq.view().reshape() };
    let inv_rms: VrfTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(total_view)
        .fetch::<m![R / Wide, R % 16], m![1 # 8]>()
        .collect::<m![R / Wide, R % 16], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    device
        .main
        .begin(rows.view())
        .fetch::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain)
        .vector_widen_concat::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![{ HalfH<H> } % 8 # 32]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit()
}

fn down_reduce_to_dm<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName>(
    device: &mut Device,
    weight: &StationaryWeight<I, H, TwoChips>,
    spill: &Spill<I, H, R, TwoChips>,
) -> NormDm<bf16, R, H, NextOut> {
    const {
        assert!(PanelCount::<I, H>::SIZE == 2);
        assert!(Fills::<R>::SIZE >= 2 && Fills::<R>::SIZE.is_multiple_of(2));
    }
    let scale = weight.load_scale(device);
    let mut weights: Weights<I, H, TwoChips> = DmTensor::new();
    let mut proj: Projected<I, H, TwoChips> = DmTensor::new();
    let mut r_a: Replicas<I, H, TwoChips> = DmTensor::new();
    weight.land_panel(device, &mut weights, 0);
    load_fill_into(device, spill, 0, &mut r_a);
    let l0 = fill_trf(device, &r_a);
    contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj);
    weight.land_panel(device, &mut weights, 1);
    contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj);
    down_reduce_tail::<I, H, NextOut, R>(device, weights, scale, proj, r_a, spill)
}

fn down_reduce_preloaded_to_dm<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName>(
    device: &mut Device,
    weights: Weights<I, H, TwoChips>,
    scale: ScaleVrf<I, H, TwoChips>,
    r_a: Replicas<I, H, TwoChips>,
    spill: &Spill<I, H, R, TwoChips>,
) -> NormDm<bf16, R, H, NextOut> {
    const {
        assert!(PanelCount::<I, H>::SIZE == 2);
        assert!(Fills::<R>::SIZE >= 2 && Fills::<R>::SIZE.is_multiple_of(2));
    }
    let mut proj: Projected<I, H, TwoChips> = DmTensor::new();
    let l0 = fill_trf(device, &r_a);
    contract_bf16(device, &weights, &l0, &scale, &mut proj);
    down_reduce_tail::<I, H, NextOut, R>(device, weights, scale, proj, r_a, spill)
}

fn down_reduce_tail<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName>(
    device: &mut Device,
    weights: Weights<I, H, TwoChips>,
    scale: ScaleVrf<I, H, TwoChips>,
    mut proj: Projected<I, H, TwoChips>,
    mut r_a: Replicas<I, H, TwoChips>,
    spill: &Spill<I, H, R, TwoChips>,
) -> NormDm<bf16, R, H, NextOut> {
    type HalfBlocks<I, H> = m![{ HalfH<H> } / ({ Block<I, H> })];
    type PeerAllGrouped<I, H, R> = HbmTensor<
        bf16,
        TwoChips,
        m![
            Owner,
            { FillIdx<R> },
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ],
    >;
    type OwnGrouped<I, H, R> = HbmTensor<
        bf16,
        TwoChips,
        m![
            { FillIdx<R> },
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ],
    >;
    let mut own_hbm: OwnGrouped<I, H, R> = HbmTensor::new();
    let mut peer_all_hbm: PeerAllGrouped<I, H, R> = HbmTensor::new();
    let emit_fill = |device: &mut Device,
                     src: &Projected<I, H, TwoChips>,
                     own_dst: &mut OwnGrouped<I, H, R>,
                     peer_dst: &mut PeerAllGrouped<I, H, R>,
                     at: usize| {
        // SAFETY: `Cluster<H> == Owner` (`2`) and `HalfH == H/2`, naming every output by `HalfH`.
        let src_view = unsafe {
            src.view().reshape::<
                TwoChips,
                m![Owner],
                m![{ HalfBlocks<I, H> }, Wide / 8 # ({ super::Parts<I, H> })],
                m![Wide % 8, { HalfH<H> } % ({ Block<I, H> })],
            >()
        };
        type Sh = Symbol<Shard<2>>;
        type OwnTile<I, H, R> = m![
            { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ];
        type PeerTile<I, H, R> = m![
            { Sh },
            { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ];
        type SendDm<I, H> = DmTensor<
            bf16,
            TwoChips,
            m![1 # 2],
            m![{ HalfBlocks<I, H> }, Wide / 8 # ({ super::Parts<I, H> })],
            m![Wide % 8, { HalfH<H> } % ({ Block<I, H> })],
        >;
        // Each chip writes its own cluster directly to local HBM (zero cross-chip sync).
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
            .to_hbm_view(
                &mut device.tdma,
                own_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0)
                    .tile::<m![{ FillIdx<R> }], 1, OwnTile<I, H, R>>(at),
            );
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
            .to_hbm_view(
                &mut device.tdma,
                own_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1)
                    .tile::<m![{ FillIdx<R> }], 1, OwnTile<I, H, R>>(at),
            );
        let mut send_dm: SendDm<I, H> = DmTensor::new();
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
            .to_dm_view(
                &mut device.tdma,
                send_dm
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
            .to_dm_view(
                &mut device.tdma,
                send_dm
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
        // SAFETY: `Broadcast<2>` writes each sender's peer half into `Owner = sender_chip` with
        // zero pre-barrier, overlapping PCIe directly behind the next contraction.
        let every = unsafe {
            peer_dst.view_mut().reshape::<Broadcast<2>, m![
                { Sh },
                { FillIdx<R> },
                { HalfBlocks<I, H> },
                Wide / 8,
                Wide % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>()
        }
        .tile::<m![{ FillIdx<R> }], 1, PeerTile<I, H, R>>(at);
        send_dm.view().to_hbm_view(&mut device.tdma, every);
    };

    let mut proj_b: Projected<I, H, TwoChips> = DmTensor::new();
    let mut r_b: Replicas<I, H, TwoChips> = DmTensor::new();
    load_fill_into(device, spill, 1, &mut r_b);

    let fills = Fills::<R>::SIZE;
    #[unroll]
    for f in 1..fills {
        let cur_r = if f % 2 == 1 { &r_b } else { &r_a };
        let l = fill_trf(device, cur_r);
        let (prev_proj, cur_proj) = if f % 2 == 1 {
            (&proj, &mut proj_b)
        } else {
            (&proj_b, &mut proj)
        };
        contract_bf16(device, &weights, &l, &scale, cur_proj);
        emit_fill(device, prev_proj, &mut own_hbm, &mut peer_all_hbm, f - 1);
        if f + 1 < fills {
            if f % 2 == 1 {
                load_fill_into(device, spill, f + 1, &mut r_a);
            } else {
                load_fill_into(device, spill, f + 1, &mut r_b);
            }
        }
    }
    let last_proj = if (fills - 1) % 2 == 1 { &proj_b } else { &proj };
    emit_fill(
        device,
        last_proj,
        &mut own_hbm,
        &mut peer_all_hbm,
        fills - 1,
    );

    // SAFETY: `OwnGrouped` is `[FillIdx, HalfBlocks, Wide/8, Wide%8, HalfH%Block]`.
    let own: NormDm<bf16, R, H, NextOut> = unsafe {
        own_hbm.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    }
    .to_dm(&mut device.tdma);
    type Sh = Symbol<Shard<2>>;
    type PeerReadTile<I, H, R> = m![
        Owner = 1 # 2,
        R / Wide,
        { HalfH<H> } / ({ Block<I, H> }),
        R % Wide / 8,
        R % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    let mut peer: NormDm<bf16, R, H, NextOut> = DmTensor::new();
    // SAFETY: `PeerAllGrouped` holds sender 0's peer half at `Owner=0`, sender 1's at `Owner=1`.
    let peer_hbm = unsafe {
        peer_all_hbm.view().reshape::<TwoChips, m![
            Owner,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    peer_hbm
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
        .tile::<m![Owner], 1, PeerReadTile<I, H, R>>(1)
        .to_dm_view(
            &mut device.tdma,
            peer.view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
        );
    peer_hbm
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
        .tile::<m![Owner], 1, PeerReadTile<I, H, R>>(0)
        .to_dm_view(
            &mut device.tdma,
            peer.view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
        );
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(own.view(), peer.view())
        .fetch::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_unzip::<
            Term,
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
        >()
        .vector_narrow_split::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit()
}

#[derive(Clone, Debug)]
struct CodedSlots<R, T>(PhantomData<(R, T)>);
impl<R: AxisName, T: NormTile> AxisName for CodedSlots<R, T> {
    const NAME: Ident = Ident::new("CodedSlots");
    const SIZE: usize = ((R::SIZE / Wide::SIZE) * 16) / <T::RowElem as M>::SIZE;
}

type TileSlices<T, H, Out> = m![{ <T as NormTile>::RowSlices }, { HalfParts<H, Out> }];
type TileReducedSlices<T, H, Out> = m![{ <T as NormTile>::RowSlices }, { HalfBcast<H, Out> }];
type TileElem<T, H, Out> = m![{ <T as NormTile>::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })];
type TileElemCoded<R, T, H, Out> = m![
    { Symbol<CodedSlots<R, T>> } = 1 # ({ Symbol<CodedSlots<R, T>> }),
    { <T as NormTile>::RowElem },
    { HalfH<H> } % ({ Chunk<H, Out> })
];
type TileElemCodedMut<R, T, H, Out> = m![
    { Symbol<CodedSlots<R, T>> } = 1 #{!} ({ Symbol<CodedSlots<R, T>> }),
    { <T as NormTile>::RowElem },
    { HalfH<H> } % ({ Chunk<H, Out> })
];
type TileDm<D, T, H, Out> =
    DmTensor<D, TwoChips, <T as NormTile>::Cluster, TileSlices<T, H, Out>, TileElem<T, H, Out>>;
type TileDmView<'a, D, R, T, H, Out> = DmTensorView<
    'a,
    D,
    TwoChips,
    <T as NormTile>::Cluster,
    TileSlices<T, H, Out>,
    TileElemCoded<R, T, H, Out>,
>;
type TileDmViewMut<'a, D, R, T, H, Out> = DmTensorViewMut<
    'a,
    D,
    TwoChips,
    <T as NormTile>::Cluster,
    TileSlices<T, H, Out>,
    TileElemCodedMut<R, T, H, Out>,
>;

trait NormTile: AxisName {
    type Cluster: M;
    type RowSlices: M;
    type RowElem: M;

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out>;

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out>;

    fn slice_coded<'a, R: AxisName, H: AxisName, Out: AxisName>(
        coded: &'a CodedHalf<R, H, Out>,
    ) -> TileDmView<'a, f8e4m3, R, Self, H, Out> {
        Self::slice_norm(coded.view())
    }

    fn slice_coded_mut<'a, R: AxisName, H: AxisName, Out: AxisName>(
        coded: &'a mut CodedHalf<R, H, Out>,
    ) -> TileDmViewMut<'a, f8e4m3, R, Self, H, Out> {
        Self::slice_norm_mut(coded)
    }
}

impl NormTile for Narrow16 {
    type Cluster = m![Narrow16 / 8];
    type RowSlices = m![Narrow16 % 8 / 4 # 8];
    type RowElem = m![Narrow16 % 4];

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 16 rows across 2 clusters x 2 row-slices x contiguous 4 rows/slice.
        unsafe {
            norm.slice_tile::<m![R % 128 / 16], 2, m![R % 128 / 16 = 2 # 8, { HalfParts<H, Out> }]>(
                0,
            )
            .reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCoded<R, Self, H, Out>>(0)
    }

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 16 rows across 2 clusters x 2 row-slices x contiguous 4 rows/slice.
        unsafe {
            norm.view_mut()
                .slice_tile::<
                    m![R % 128 / 16],
                    2,
                    m![R % 128 / 16 = 2 #{!} 8, { HalfParts<H, Out> }],
                >(0)
                .reshape::<
                    TwoChips,
                    Self::Cluster,
                    TileSlices<Self, H, Out>,
                    m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
                >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCodedMut<R, Self, H, Out>>(0)
    }
}

impl NormTile for Narrow32 {
    type Cluster = m![Narrow32 / 16];
    type RowSlices = m![Narrow32 % 16 / 8 # 8];
    type RowElem = m![Narrow32 % 8];

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 32 rows across 2 clusters x 2 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.slice_tile::<m![R % 128 / 16], 2, m![R % 128 / 16 = 2 # 8, { HalfParts<H, Out> }]>(
                0,
            )
            .reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCoded<R, Self, H, Out>>(0)
    }

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 32 rows across 2 clusters x 2 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.view_mut()
                .slice_tile::<
                    m![R % 128 / 16],
                    2,
                    m![R % 128 / 16 = 2 #{!} 8, { HalfParts<H, Out> }],
                >(0)
                .reshape::<
                    TwoChips,
                    Self::Cluster,
                    TileSlices<Self, H, Out>,
                    m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
                >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCodedMut<R, Self, H, Out>>(0)
    }
}

impl NormTile for Narrow64 {
    type Cluster = m![Narrow64 / 32];
    type RowSlices = m![Narrow64 % 32 / 8 # 8];
    type RowElem = m![Narrow64 % 8];

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 64 rows across 2 clusters x 4 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.slice_tile::<m![R % 128 / 16], 4, m![R % 128 / 16 = 4 # 8, { HalfParts<H, Out> }]>(
                0,
            )
            .reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCoded<R, Self, H, Out>>(0)
    }

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 64 rows across 2 clusters x 4 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.view_mut()
                .slice_tile::<
                    m![R % 128 / 16],
                    4,
                    m![R % 128 / 16 = 4 #{!} 8, { HalfParts<H, Out> }],
                >(0)
                .reshape::<
                    TwoChips,
                    Self::Cluster,
                    TileSlices<Self, H, Out>,
                    m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
                >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCodedMut<R, Self, H, Out>>(0)
    }
}

impl NormTile for Narrow128 {
    type Cluster = m![Narrow128 / 64];
    type RowSlices = m![Narrow128 % 64 / 8];
    type RowElem = m![Narrow128 % 8];

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 128 rows across all 2 clusters x 8 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCoded<R, Self, H, Out>>(0)
    }

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out> {
        // SAFETY: distributes 128 rows across all 2 clusters x 8 row-slices x contiguous 8 rows/slice.
        unsafe {
            norm.view_mut().reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCodedMut<R, Self, H, Out>>(0)
    }
}

impl NormTile for Wide {
    type Cluster = m![Wide / 128];
    type RowSlices = m![Wide % 128 / 16];
    type RowElem = m![Wide % 16];

    fn slice_norm<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: DmTensorView<
            'a,
            D,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
    ) -> TileDmView<'a, D, R, Self, H, Out> {
        // SAFETY: leading 256 rows occupy both clusters, all 8 row-slices, fill 0.
        unsafe {
            norm.reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCoded<R, Self, H, Out>>(0)
    }

    fn slice_norm_mut<'a, D: Scalar, R: AxisName, H: AxisName, Out: AxisName>(
        norm: &'a mut NormDm<D, R, H, Out>,
    ) -> TileDmViewMut<'a, D, R, Self, H, Out> {
        // SAFETY: leading 256 rows occupy both clusters, all 8 row-slices, fill 0.
        unsafe {
            norm.view_mut().reshape::<
                TwoChips,
                Self::Cluster,
                TileSlices<Self, H, Out>,
                m![{ Symbol<CodedSlots<R, Self>> }, { Self::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> })],
            >()
        }
        .tile::<m![{ Symbol<CodedSlots<R, Self>> }], 1, TileElemCodedMut<R, Self, H, Out>>(0)
    }
}

fn broadcast_half_tile<In: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    coded: &CodedHalf<R, In, Out>,
    spill: &mut SpillTile<In, Out, TwoChips, Tile>,
) {
    type Ch<In, Out> = Chunk<In, Out>;
    let src = Tile::slice_coded(coded);
    // SAFETY: each chip writes its own `In/2` half of leading `Tile` rows into both chips' `SpillTile`.
    let dst = unsafe {
        spill.view_mut().reshape::<Broadcast<2>, m![
            { Symbol<Shard<2>> },
            { HalfParts<In, Out> },
            Tile,
            { HalfH<In> } % ({ Ch<In, Out> })
        ]>()
    };
    src.to_hbm_view(&mut device.tdma, dst);
}

fn load_tile_res<H: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    input: &HalfRows<R, H>,
    res_out: &mut ResidualHalf<R, H, Out>,
) {
    // SAFETY: `R == (R / Tile) * Tile`, selecting leading `Tile` rows in row-major order.
    let src = unsafe {
        input
            .view()
            .reshape::<TwoChips, m![R / Tile, Tile, { HalfH<H> }]>()
    }
    .tile::<m![R / Tile], 1, m![R / Tile = 1 # (R / Tile), Tile, { HalfH<H> }]>(0);
    src.to_dm_view(&mut device.tdma, Tile::slice_norm_mut(res_out));
}

fn store_half_rows_tile<H: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    rows: &TileDm<bf16, Tile, H, Out>,
    out: &mut HalfRows<R, H>,
) {
    // SAFETY: `R == (R / Tile) * Tile`, writing leading `Tile` rows in row-major order.
    let dst = unsafe {
        out.view_mut()
            .reshape::<TwoChips, m![R / Tile, Tile, { HalfH<H> }]>()
    }
    .tile::<m![R / Tile], 1, m![R / Tile = 1 #{!} (R / Tile), Tile, { HalfH<H> }]>(0);
    rows.view().to_hbm_view(&mut device.tdma, dst);
}

fn load_grouped_out_tile<In: AxisName, H: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    input: &GroupedOut<In, Part<H, 2>, R, TwoChips>,
) -> TileDm<bf16, Tile, H, Out> {
    // SAFETY: `Wide == (Wide / Tile) * Tile`, selecting fill 0's leading `Tile` rows per block.
    let src = unsafe {
        input.view().reshape::<TwoChips, m![
            R / Wide,
            { super::Cluster<Part<H, 2>> },
            { super::Blocks<In, Part<H, 2>> },
            Wide / Tile,
            Tile / 8,
            Tile % 8,
            { HalfH<H> } % ({ Block<In, Part<H, 2>> })
        ]>()
    }
    .tile::<m![R / Wide], 1, m![
        R / Wide = 1 # (R / Wide),
        { super::Cluster<Part<H, 2>> },
        { super::Blocks<In, Part<H, 2>> },
        Wide / Tile,
        Tile / 8,
        Tile % 8,
        { HalfH<H> } % ({ Block<In, Part<H, 2>> })
    ]>(0)
    .tile::<m![Wide / Tile], 1, m![
        R / Wide = 1 # (R / Wide),
        { super::Cluster<Part<H, 2>> },
        { super::Blocks<In, Part<H, 2>> },
        Wide / Tile = 1 # (Wide / Tile),
        Tile / 8,
        Tile % 8,
        { HalfH<H> } % ({ Block<In, Part<H, 2>> })
    ]>(0);
    src.to_dm(&mut device.tdma)
}

fn head_gather_tile<Q: AxisName, LocalQ: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    input: &LocalHeadSpill<Q, LocalQ, Out, R, TwoChips>,
    out: &mut CodedHalf<R, Q, Out>,
) {
    type Ch<Q, Out> = Chunk<Q, Out>;
    // SAFETY: `LocalQ` matches `Part<Q, 2>` with contiguous `Tile`-row slice in fill 0.
    let src = unsafe {
        input.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfParts<Q, Out> },
            Wide / Tile,
            Tile,
            { HalfH<Q> } % ({ Ch<Q, Out> })
        ]>()
    }
    .tile::<m![R / Wide], 1, m![
        R / Wide = 1 # (R / Wide),
        { HalfParts<Q, Out> },
        Wide / Tile,
        Tile,
        { HalfH<Q> } % ({ Ch<Q, Out> })
    ]>(0)
    .tile::<m![Wide / Tile], 1, m![
        R / Wide = 1 # (R / Wide),
        { HalfParts<Q, Out> },
        Wide / Tile = 1 # (Wide / Tile),
        Tile,
        { HalfH<Q> } % ({ Ch<Q, Out> })
    ]>(0);
    src.to_dm_view(&mut device.tdma, Tile::slice_coded_mut(out));
}

fn linear_tile<In: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    weight: &StationaryWeight<In, Out, TwoChips>,
    device: &mut Device,
    coded: &CodedHalf<R, In, Out>,
    output: &mut HbmTensor<bf16, TwoChips, m![R, Out]>,
) {
    let mut spill: SpillTile<In, Out, TwoChips, Tile> = HbmTensor::new();
    broadcast_half_tile::<In, Out, R, Tile>(device, coded, &mut spill);
    let scale = weight.load_scale_tile::<Tile>(device);
    let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
    let mut proj: Projected<In, Out, TwoChips, Tile> = DmTensor::new();
    let mut r: Replicas<In, Out, TwoChips, Tile> = DmTensor::new();
    if const { PanelCount::<In, Out>::SIZE == 2 } {
        weight.land_panel(device, &mut weights, 0);
        load_tile_into(device, &spill, &mut r);
        let l0 = fill_trf(device, &r);
        contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj);
        weight.land_panel(device, &mut weights, 1);
        contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj);
    } else {
        weights = weight.land_all(device);
        load_tile_into(device, &spill, &mut r);
        let l0 = fill_trf(device, &r);
        contract_bf16(device, &weights, &l0, &scale, &mut proj);
    }
    // SAFETY: `R == (R / Tile) * Tile` and `Out == 2 * Blocks * Block`, preserving cells.
    let dst = unsafe {
        output.view_mut().reshape::<TwoChips, m![
            R / Tile,
            Tile / 8,
            Tile % 8,
            { super::Cluster<Out> },
            { super::Blocks<In, Out> },
            Out % ({ Block<In, Out> })
        ]>()
    }
    .tile::<m![R / Tile], 1, m![
        R / Tile = 1 #{!} (R / Tile),
        Tile / 8,
        Tile % 8,
        { super::Cluster<Out> },
        { super::Blocks<In, Out> },
        Out % ({ Block<In, Out> })
    ]>(0);
    proj.view().to_hbm_view(&mut device.tdma, dst);
}

fn grouped_tile<In: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    weight: &StationaryWeight<In, Out, TwoChips>,
    device: &mut Device,
    coded: &CodedHalf<R, In, Out>,
    output: &mut GroupedOut<In, Out, R, TwoChips>,
) {
    let mut spill: SpillTile<In, Out, TwoChips, Tile> = HbmTensor::new();
    broadcast_half_tile::<In, Out, R, Tile>(device, coded, &mut spill);
    let scale = weight.load_scale_tile::<Tile>(device);
    let mut weights: Weights<In, Out, TwoChips> = DmTensor::new();
    let mut proj: Projected<In, Out, TwoChips, Tile> = DmTensor::new();
    let mut r: Replicas<In, Out, TwoChips, Tile> = DmTensor::new();
    if const { PanelCount::<In, Out>::SIZE == 2 } {
        weight.land_panel(device, &mut weights, 0);
        load_tile_into(device, &spill, &mut r);
        let l0 = fill_trf(device, &r);
        contract_panel_bf16(device, &weights, &l0, &scale, 0, &mut proj);
        weight.land_panel(device, &mut weights, 1);
        contract_panel_bf16(device, &weights, &l0, &scale, 1, &mut proj);
    } else {
        weights = weight.land_all(device);
        load_tile_into(device, &spill, &mut r);
        let l0 = fill_trf(device, &r);
        contract_bf16(device, &weights, &l0, &scale, &mut proj);
    }
    // SAFETY: `Wide / 8 == (Wide / Tile) * (Tile / 8)`, preserving fill 0 leading `Tile` cells.
    let dst = unsafe {
        output.view_mut().reshape::<TwoChips, m![
            { FillIdx<R> },
            { super::Cluster<Out> },
            { super::Blocks<In, Out> },
            Wide / Tile,
            Tile / 8,
            Tile % 8,
            Out % ({ Block<In, Out> })
        ]>()
    }
    .tile::<m![{ FillIdx<R> }], 1, m![
        { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
        { super::Cluster<Out> },
        { super::Blocks<In, Out> },
        Wide / Tile,
        Tile / 8,
        Tile % 8,
        Out % ({ Block<In, Out> })
    ]>(0)
    .tile::<m![Wide / Tile], 1, m![
        { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
        { super::Cluster<Out> },
        { super::Blocks<In, Out> },
        Wide / Tile = 1 #{!} (Wide / Tile),
        Tile / 8,
        Tile % 8,
        Out % ({ Block<In, Out> })
    ]>(0);
    proj.view().to_hbm_view(&mut device.tdma, dst);
}

fn down_tile_halves<I: AxisName, H: AxisName, NextOut: AxisName, Tile: NormTile>(
    device: &mut Device,
    proj: &Projected<I, H, TwoChips, Tile>,
) -> (
    TileDm<bf16, Tile, H, NextOut>,
    TileDm<bf16, Tile, H, NextOut>,
) {
    type HalfBlocks<I, H> = m![{ HalfH<H> } / ({ Block<I, H> })];
    type Sh = Symbol<Shard<2>>;
    type OwnTileHbm<I, H, Tile> = HbmTensor<
        bf16,
        TwoChips,
        m![{ HalfBlocks<I, H> }, Tile / 8, Tile % 8, { HalfH<H> } % ({ Block<I, H> })],
    >;
    type PeerTileHbm<I, H, Tile> = HbmTensor<
        bf16,
        TwoChips,
        m![Owner, { HalfBlocks<I, H> }, Tile / 8, Tile % 8, { HalfH<H> } % ({ Block<I, H> })],
    >;
    type SendDm<I, H, Tile> = DmTensor<
        bf16,
        TwoChips,
        m![1 # 2],
        m![{ HalfBlocks<I, H> }, Tile / 8 # ({ super::Parts<I, H> })],
        m![Tile % 8, { HalfH<H> } % ({ Block<I, H> })],
    >;
    // SAFETY: `Cluster<H> == Owner` (`2`) and `HalfH == H/2`, naming every output by `HalfH`.
    let src_view = unsafe {
        proj.view().reshape::<
            TwoChips,
            m![Owner],
            m![{ HalfBlocks<I, H> }, Tile / 8 # ({ super::Parts<I, H> })],
            m![Tile % 8, { HalfH<H> } % ({ Block<I, H> })],
        >()
    };
    let mut own: TileDm<bf16, Tile, H, NextOut> = DmTensor::new();
    let mut peer: TileDm<bf16, Tile, H, NextOut> = DmTensor::new();
    let mut own_hbm: OwnTileHbm<I, H, Tile> = HbmTensor::new();
    let mut peer_all_hbm: PeerTileHbm<I, H, Tile> = HbmTensor::new();
    let mut send_dm: SendDm<I, H, Tile> = DmTensor::new();
    src_view
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
        .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
        .to_dm_view(
            &mut device.tdma,
            send_dm
                .view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
        );
    src_view
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
        .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
        .to_dm_view(
            &mut device.tdma,
            send_dm
                .view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
        );
    // SAFETY: `Broadcast<2>` writes each sender's peer half into `Owner = sender_chip`.
    let every = unsafe {
        peer_all_hbm.view_mut().reshape::<Broadcast<2>, m![
            { Sh },
            { HalfBlocks<I, H> },
            Tile / 8,
            Tile % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    send_dm.view().to_hbm_view(&mut device.tdma, every);
    src_view
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
        .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
        .to_hbm_view(
            &mut device.tdma,
            own_hbm
                .view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
        );
    src_view
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
        .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
        .to_hbm_view(
            &mut device.tdma,
            own_hbm
                .view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
        );
    own_hbm.view().to_dm_view(&mut device.tdma, own.view_mut());
    type PeerRead<I, H, Tile> = m![
        Owner = 1 # 2,
        { HalfBlocks<I, H> },
        Tile / 8,
        Tile % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    peer_all_hbm
        .view()
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
        .tile::<m![Owner], 1, PeerRead<I, H, Tile>>(1)
        .to_dm_view(
            &mut device.tdma,
            peer.view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
        );
    peer_all_hbm
        .view()
        .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
        .tile::<m![Owner], 1, PeerRead<I, H, Tile>>(0)
        .to_dm_view(
            &mut device.tdma,
            peer.view_mut()
                .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
        );
    (own, peer)
}

fn down_reduce_tile_to_dm<I: AxisName, H: AxisName, NextOut: AxisName, Tile: NormTile>(
    device: &mut Device,
    proj: &Projected<I, H, TwoChips, Tile>,
) -> TileDm<bf16, Tile, H, NextOut> {
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    let (own, peer) = down_tile_halves::<I, H, NextOut, Tile>(device, proj);
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(own.view(), peer.view())
        .fetch::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_unzip::<
            Term,
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
        >()
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit()
}

fn norm_tile_to_coded_into<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    Tile: NormTile,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    rows: &TileDm<bf16, Tile, H, Out>,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    out: &mut CodedHalf<R, H, Out>,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let inv_scale = const { f32::from_bits(INV_SCALE as u32) };
    let inv_h = const { 1.0_f32 / (H::SIZE as f32) };

    let local_sq: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileReducedSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .main
        .begin(rows.view())
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Part<H, 2>, Tile::RowElem, m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(
            ClipBinaryOpF32::Add,
            const {
                f32::from_bits(EPSILON as u32)
                    / ((H::SIZE / super::PartInputs::<H, Out>::SIZE) as f32)
            },
        )
        .vector_inter_slice_reduce::<TileReducedSlices<Tile, H, Out>, Tile::RowElem>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let gain_dm: DmTensor<
        bf16,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> })],
    > = weight.to_dm(&mut device.tdma);

    let mut terms: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        m![{ Tile::RowSlices }, Term # ({ HalfBcast<H, Out> })],
        m![{ Tile::RowElem }, 1 # 8],
    > = DmTensor::new();
    let first = || {
        local_sq
            .view()
            .slice_tile::<m![{ HalfBcast<H, Out> }], 1, m![
                { Tile::RowSlices },
                { HalfBcast<H, Out> } = 1 # ({ HalfBcast<H, Out> })
            ]>(0)
    };
    first().to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { Tile::RowSlices },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(0),
    );
    first().chip_shuffle([1, 0]).to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { Tile::RowSlices },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(1),
    );

    let inv_rms_dm: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileReducedSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .main
        .begin(terms.view())
        .fetch::<Tile::RowElem, m![1 # 8]>()
        .collect::<Tile::RowElem, m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<TileReducedSlices<Tile, H, Out>, Tile::RowElem>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let gain: VrfTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8, { HalfH<H> } % 8],
    > = device
        .sub
        .begin(gain_dm.view())
        .fetch::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .to_vrf();

    // SAFETY: every `HalfBcast` slice holds the identical row inverse RMS, matching `HalfParts`.
    let inv_view: DmTensorView<
        '_,
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = unsafe { inv_rms_dm.view().reshape() };
    let inv_rms: VrfTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .sub
        .begin(inv_view)
        .fetch::<Tile::RowElem, m![1 # 8]>()
        .collect::<Tile::RowElem, m![1 # 8]>()
        .to_vrf();

    device
        .main
        .begin(rows.view())
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain)
        .vector_widen_concat::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![{ HalfH<H> } % 8 # 32]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit_view(Tile::slice_coded_mut(out));
}

type TileGainDm<T, H, Out> = DmTensor<
    bf16,
    TwoChips,
    <T as NormTile>::Cluster,
    TileSlices<T, H, Out>,
    m![{ HalfH<H> } % ({ Chunk<H, Out> })],
>;

type TileVrf<T, H, Out> = VrfTensor<
    f32,
    TwoChips,
    <T as NormTile>::Cluster,
    TileSlices<T, H, Out>,
    m![{ <T as NormTile>::RowElem }, { HalfH<H> } % ({ Chunk<H, Out> }) / 8, { HalfH<H> } % 8],
>;

fn load_tile_vrf<H: AxisName, Out: AxisName, R: AxisName, Tile: NormTile>(
    device: &mut Device,
    src: TileDmView<'_, bf16, R, Tile, H, Out>,
) -> TileVrf<Tile, H, Out> {
    type Ch<H, Out> = Chunk<H, Out>;
    device
        .sub
        .begin(src)
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .to_vrf()
}

fn norm_tile_gain<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    Tile: NormTile,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    rows: TileDmView<'_, bf16, R, Tile, H, Out>,
    gain_dm: &TileGainDm<Tile, H, Out>,
    out: &mut CodedHalf<R, H, Out>,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let inv_scale = const { f32::from_bits(INV_SCALE as u32) };
    let inv_h = const { 1.0_f32 / (H::SIZE as f32) };

    let local_sq: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileReducedSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .main
        .begin(rows.clone())
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Part<H, 2>, Tile::RowElem, m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(
            ClipBinaryOpF32::Add,
            const {
                f32::from_bits(EPSILON as u32)
                    / ((H::SIZE / super::PartInputs::<H, Out>::SIZE) as f32)
            },
        )
        .vector_inter_slice_reduce::<TileReducedSlices<Tile, H, Out>, Tile::RowElem>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let mut terms: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        m![{ Tile::RowSlices }, Term # ({ HalfBcast<H, Out> })],
        m![{ Tile::RowElem }, 1 # 8],
    > = DmTensor::new();
    let first = || {
        local_sq
            .view()
            .slice_tile::<m![{ HalfBcast<H, Out> }], 1, m![
                { Tile::RowSlices },
                { HalfBcast<H, Out> } = 1 # ({ HalfBcast<H, Out> })
            ]>(0)
    };
    first().chip_shuffle([1, 0]).to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { Tile::RowSlices },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(1),
    );
    first().to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { Tile::RowSlices },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(0),
    );

    let gain: VrfTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8, { HalfH<H> } % 8],
    > = device
        .sub
        .begin(gain_dm.view())
        .fetch::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .to_vrf();

    let inv_rms_dm: DmTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileReducedSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .main
        .begin(terms.view())
        .fetch::<Tile::RowElem, m![1 # 8]>()
        .collect::<Tile::RowElem, m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<TileReducedSlices<Tile, H, Out>, Tile::RowElem>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // SAFETY: every `HalfBcast` slice holds the identical row inverse RMS, matching `HalfParts`.
    let inv_view: DmTensorView<
        '_,
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = unsafe { inv_rms_dm.view().reshape() };
    let inv_rms: VrfTensor<
        f32,
        TwoChips,
        Tile::Cluster,
        TileSlices<Tile, H, Out>,
        m![{ Tile::RowElem }, 1 # 8],
    > = device
        .sub
        .begin(inv_view)
        .fetch::<Tile::RowElem, m![1 # 8]>()
        .collect::<Tile::RowElem, m![1 # 8]>()
        .to_vrf();

    device
        .main
        .begin(rows)
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain)
        .vector_widen_concat::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![{ HalfH<H> } % 8 # 32]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit_view(Tile::slice_coded_mut(out));
}

fn norm_tile_view<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    Tile: NormTile,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    rows: TileDmView<'_, bf16, R, Tile, H, Out>,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    out: &mut CodedHalf<R, H, Out>,
) {
    let gain_dm: TileGainDm<Tile, H, Out> = weight.to_dm(&mut device.tdma);
    norm_tile_gain::<H, Out, R, Tile, EPSILON, INV_SCALE>(device, rows, &gain_dm, out);
}

fn residual_norm_tile<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    Tile: NormTile,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    (input, prev_view, weight): (
        &GroupedOut<In, Part<H, 2>, R, TwoChips>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
        &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    ),
    (res_out, out): (&mut ResidualHalf<R, H, Out>, &mut CodedHalf<R, H, Out>),
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let prev_vrf = load_tile_vrf::<H, Out, R, Tile>(device, Tile::slice_norm(prev_view));
    let branch = load_grouped_out_tile::<In, H, Out, R, Tile>(device, input);
    let gain_dm: TileGainDm<Tile, H, Out> = weight.to_dm(&mut device.tdma);
    device
        .main
        .begin(branch.view())
        .fetch::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 16], m![{ HalfH<H> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
        .vector_final()
        .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit_view(Tile::slice_norm_mut(res_out));
    drop(prev_vrf);
    norm_tile_gain::<H, Out, R, Tile, EPSILON, INV_SCALE>(
        device,
        Tile::slice_norm(res_out.view()),
        &gain_dm,
        out,
    );
}

fn residual_norm_wide<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    (input, prev_view, weight, fills): (
        &GroupedOut<In, Part<H, 2>, R, TwoChips>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            NormElem<R, H, Out>,
        >,
        &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
        usize,
    ),
    (res_out, out): (&mut ResidualHalf<R, H, Out>, &mut CodedHalf<R, H, Out>),
) {
    type Ch<H, Out> = Chunk<H, Out>;
    type FillDm<R, H, Out> = DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R % 16, { HalfH<H> } % ({ Ch<H, Out> })],
    >;
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    // SAFETY: `GroupedOut` stores `R` rows x `HalfH` in contiguous `8 x Block` bursts.
    let flat = unsafe {
        input.view().reshape::<TwoChips, m![
            R / Wide,
            { super::Cluster<Part<H, 2>> },
            { super::Blocks<In, Part<H, 2>> },
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<In, Part<H, 2>> })
        ]>()
    };
    let load_branch = |device: &mut Device, dst: &mut FillDm<R, H, Out>, f: usize| {
        flat.tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            { super::Cluster<Part<H, 2>> },
            { super::Blocks<In, Part<H, 2>> },
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<In, Part<H, 2>> })
        ]>(f)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let add_and_sq = |device: &mut Device,
                      branch: &FillDm<R, H, Out>,
                      res_out: &mut ResidualHalf<R, H, Out>,
                      local_sq: &mut DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    >,
                      f: usize| {
        let prev_vrf: VrfTensor<
            f32,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, Out>,
            m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8, { HalfH<H> } % 8],
        > = device
            .sub
            .begin(prev_view.tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                R % 16,
                { HalfH<H> } % ({ Ch<H, Out> })
            ]>(f))
            .fetch::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
            .to_vrf();
        let dst = res_out.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, Out> })
        ]>(f);
        device
            .main
            .begin(branch.view())
            .fetch::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit_view(dst);
        drop(prev_vrf);
        let sq_src = res_out.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, Out> })
        ]>(f);
        local_sq_fill::<H, Out, R, EPSILON>(device, sq_src, local_sq, f);
    };
    let mut buf_a: FillDm<R, H, Out> = DmTensor::new();
    let mut buf_b: FillDm<R, H, Out> = DmTensor::new();
    let mut local_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = DmTensor::new();
    load_branch(device, &mut buf_a, 0);
    let pairs = fills / 2;
    for p in 0..(pairs - 1) {
        let f0 = 2 * p;
        let f1 = f0 + 1;
        add_and_sq(device, &buf_a, res_out, &mut local_sq, f0);
        load_branch(device, &mut buf_b, f1);
        add_and_sq(device, &buf_b, res_out, &mut local_sq, f1);
        load_branch(device, &mut buf_a, f1 + 1);
    }
    let f_prev = fills - 2;
    let f_last = fills - 1;
    add_and_sq(device, &buf_a, res_out, &mut local_sq, f_prev);
    load_branch(device, &mut buf_b, f_last);
    add_and_sq(device, &buf_b, res_out, &mut local_sq, f_last);
    let gain = load_norm_gain_wide::<H, Out, R>(device, weight);
    norm_finish_wide::<H, Out, R, INV_SCALE>(device, res_out, &gain, &local_sq, fills, out);
}

fn mlp_tail_tile<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    Tile: NormTile,
    const DOWN_INV_SCALE: usize,
>(
    device: &mut Device,
    (gated, down): (
        &super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
        &StationaryWeight<I, H, TwoChips>,
    ),
    (coded, prev_view, out): (
        &CodedHalf<R, H, I>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        >,
        &mut HalfRows<R, H>,
    ),
) {
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    let proj = gated.forward_down_tile::<Tile>(
        device,
        |d, s| broadcast_half_tile::<H, I, R, Tile>(d, coded, s),
        down,
    );
    let prev_vrf = load_tile_vrf::<H, NextOut, R, Tile>(device, Tile::slice_norm(prev_view));
    let (own, peer) = down_tile_halves::<I, H, NextOut, Tile>(device, &proj);
    let sum: TileDm<bf16, Tile, H, NextOut> = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(own.view(), peer.view())
        .fetch::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_unzip::<
            Term,
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
        >()
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
        .vector_final()
        .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit();
    drop(prev_vrf);
    store_half_rows_tile::<H, NextOut, R, Tile>(device, &sum, out);
}

fn mlp_norm_tile<
    H: AxisName,
    I: AxisName,
    NextOut: AxisName,
    R: AxisName,
    Tile: NormTile,
    const EPSILON: usize,
    const DOWN_INV_SCALE: usize,
    const NEXT_INV_SCALE: usize,
>(
    device: &mut Device,
    (gated, down, norm): (
        &super::gated::StationaryGated<H, I, H, TwoChips, DOWN_INV_SCALE>,
        &StationaryWeight<I, H, TwoChips>,
        &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    ),
    (coded, prev_view): (
        &CodedHalf<R, H, I>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        >,
    ),
    (res_out, out): (
        &mut ResidualHalf<R, H, NextOut>,
        &mut CodedHalf<R, H, NextOut>,
    ),
) {
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    let proj = gated.forward_down_tile::<Tile>(
        device,
        |d, s| broadcast_half_tile::<H, I, R, Tile>(d, coded, s),
        down,
    );
    let prev_vrf = load_tile_vrf::<H, NextOut, R, Tile>(device, Tile::slice_norm(prev_view));
    let (own, peer) = down_tile_halves::<I, H, NextOut, Tile>(device, &proj);
    let gain_dm: TileGainDm<Tile, H, NextOut> = norm.to_dm(&mut device.tdma);
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(own.view(), peer.view())
        .fetch::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
            m![{ HalfH<H> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_unzip::<
            Term,
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
        >()
        .vector_narrow_split::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<
            m![{ Tile::RowElem }, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
        .vector_final()
        .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit_view(Tile::slice_norm_mut(res_out));
    drop(prev_vrf);
    norm_tile_gain::<H, NextOut, R, Tile, EPSILON, NEXT_INV_SCALE>(
        device,
        Tile::slice_norm(res_out.view()),
        &gain_dm,
        out,
    );
}

fn load_wide_half_rows<H: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    input: &HalfRows<R, H>,
    rows: &mut NormDm<bf16, R, H, Out>,
    fills: usize,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    for f in 0..fills {
        let src = input.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % Wide,
            { HalfH<H> }
        ]>(f);
        let dst = rows.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, Out> })
        ]>(f);
        src.to_dm_view(&mut device.tdma, dst);
    }
}

fn store_wide_half_rows<H: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    rows: &NormDm<bf16, R, H, Out>,
    out: &mut HalfRows<R, H>,
    fills: usize,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    for f in 0..fills {
        let src = rows.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, Out> })
        ]>(f);
        let dst = out.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % Wide,
            { HalfH<H> }
        ]>(f);
        src.to_hbm_view(&mut device.tdma, dst);
    }
}

fn norm_finish_wide<H: AxisName, Out: AxisName, R: AxisName, const INV_SCALE: usize>(
    device: &mut Device,
    rows: &NormDm<bf16, R, H, Out>,
    gain: &VrfTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![{ HalfH<H> } % ({ Chunk<H, Out> }) / 8, { HalfH<H> } % 8],
    >,
    local_sq: &DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    >,
    _fills: usize,
    out: &mut CodedHalf<R, H, Out>,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let inv_scale = const { f32::from_bits(INV_SCALE as u32) };

    let mut terms: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        m![{ FillRowSlices<R> }, Term # ({ HalfBcast<H, Out> })],
        m![R / Wide, R % 16, 1 # 8],
    > = DmTensor::new();
    let first = || {
        local_sq
            .view()
            .slice_tile::<m![{ HalfBcast<H, Out> }], 1, m![
                { FillRowSlices<R> },
                { HalfBcast<H, Out> } = 1 # ({ HalfBcast<H, Out> })
            ]>(0)
    };
    first().to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { FillRowSlices<R> },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(0),
    );
    first().chip_shuffle([1, 0]).to_dm_view(
        &mut device.tdma,
        terms.view_mut().slice_tile::<m![Term], 1, m![
            { FillRowSlices<R> },
            Term = 1 #{!} 2 # ({ HalfBcast<H, Out> })
        ]>(1),
    );

    let total_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(terms.view())
        .fetch::<m![R / Wide, R % 16], m![1 # 8]>()
        .collect::<m![R / Wide, R % 16], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<ReducedNormSlices<R, H, Out>, m![R / Wide, R % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every `HalfBcast` slice holds the identical row total, matching `HalfParts`.
    let total_view: DmTensorView<
        '_,
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = unsafe { total_sq.view().reshape() };
    let inv_rms: VrfTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(total_view)
        .fetch::<m![R / Wide, R % 16], m![1 # 8]>()
        .collect::<m![R / Wide, R % 16], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);

    device
        .main
        .begin(rows.view())
        .fetch::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
        .vector_widen_concat::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8],
            m![{ HalfH<H> } % 8],
        >()
        .vector_final()
        .cast::<f8e4m3, m![{ HalfH<H> } % 8 # 32]>()
        .commit_trim::<m![{ HalfH<H> } % 8]>()
        .commit_view(out.view_mut());
}

fn load_norm_gain_wide<H: AxisName, Out: AxisName, R: AxisName>(
    device: &mut Device,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
) -> VrfTensor<
    f32,
    TwoChips,
    FillCluster<R>,
    NormSlices<R, H, Out>,
    m![{ HalfH<H> } % ({ Chunk<H, Out> }) / 8, { HalfH<H> } % 8],
> {
    type Ch<H, Out> = Chunk<H, Out>;
    let gain_dm: DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![{ HalfH<H> } % ({ Ch<H, Out> })],
    > = weight.to_dm(&mut device.tdma);
    device
        .sub
        .begin(gain_dm.view())
        .fetch::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .to_vrf()
}

fn local_sq_fill<H: AxisName, Out: AxisName, R: AxisName, const EPSILON: usize>(
    device: &mut Device,
    src: DmTensorView<
        '_,
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, Out>,
        m![R / Wide = 1 # (R / Wide), R % 16, { HalfH<H> } % ({ Chunk<H, Out> })],
    >,
    local_sq: &mut DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    >,
    f: usize,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let inv_h = const { 1.0_f32 / (H::SIZE as f32) };
    let dst = local_sq.view_mut().tile::<m![R / Wide], 1, m![
        R / Wide = 1 #{!} (R / Wide),
        R % 16,
        1 # 8
    ]>(f);
    device
        .main
        .begin(src)
        .fetch::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Part<H, 2>, m![R % 16], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(
            ClipBinaryOpF32::Add,
            const {
                f32::from_bits(EPSILON as u32)
                    / ((H::SIZE / super::PartInputs::<H, Out>::SIZE) as f32)
            },
        )
        .vector_inter_slice_reduce::<ReducedNormSlices<R, H, Out>, m![R % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(dst);
}

fn norm_dm_live_to_coded_into<
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    rows: &NormDm<bf16, R, H, Out>,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    fills: usize,
    out: &mut CodedHalf<R, H, Out>,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    const {
        assert!(R::SIZE.is_multiple_of(Wide::SIZE));
        assert!(Part::<H, 2>::SIZE.is_multiple_of(super::PartInputs::<H, Out>::SIZE));
        assert!(
            (Part::<H, 2>::SIZE / super::PartInputs::<H, Out>::SIZE) * 8
                == crate::specialize::SLICES
        );
    }
    let gain = load_norm_gain_wide::<H, Out, R>(device, weight);
    let mut local_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = DmTensor::new();
    for f in 0..fills {
        let src = rows.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, Out> })
        ]>(f);
        local_sq_fill::<H, Out, R, EPSILON>(device, src, &mut local_sq, f);
    }
    norm_finish_wide::<H, Out, R, INV_SCALE>(device, rows, &gain, &local_sq, fills, out);
}

fn norm_grouped_wide_to_coded_into<
    In: AxisName,
    H: AxisName,
    Out: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    input: &GroupedOut<In, Part<H, 2>, R, TwoChips>,
    weight: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    fills: usize,
    out: &mut CodedHalf<R, H, Out>,
) {
    type Ch<H, Out> = Chunk<H, Out>;
    let mut rows: NormDm<bf16, R, H, Out> = DmTensor::new();
    // SAFETY: `GroupedOut` stores `R` rows x `HalfH` in contiguous `8 x Block` bursts.
    let flat = unsafe {
        input.view().reshape::<TwoChips, m![
            R / Wide,
            { super::Cluster<Part<H, 2>> },
            { super::Blocks<In, Part<H, 2>> },
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<In, Part<H, 2>> })
        ]>()
    };
    if fills == Fills::<R>::SIZE {
        flat.to_dm_view(&mut device.tdma, rows.view_mut());
    } else {
        for f in 0..fills {
            let src = flat.tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                { super::Cluster<Part<H, 2>> },
                { super::Blocks<In, Part<H, 2>> },
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<In, Part<H, 2>> })
            ]>(f);
            let dst = rows.view_mut().tile::<m![R / Wide], 1, m![
                R / Wide = 1 #{!} (R / Wide),
                R % 16,
                { HalfH<H> } % ({ Ch<H, Out> })
            ]>(f);
            src.to_dm_view(&mut device.tdma, dst);
        }
    }
    let gain = load_norm_gain_wide::<H, Out, R>(device, weight);
    let inv_h = const { 1.0_f32 / (H::SIZE as f32) };
    let local_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, Out>,
        m![R / Wide, R % 16, 1 # 8],
    > = device
        .main
        .begin(rows.view())
        .fetch::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 8], m![{ HalfH<H> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, Out> }) / 4],
            m![{ HalfH<H> } % 4],
        >()
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
        .vector_intra_slice_reduce::<Part<H, 2>, m![R / Wide, R % 16], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(
            ClipBinaryOpF32::Add,
            const {
                f32::from_bits(EPSILON as u32)
                    / ((H::SIZE / super::PartInputs::<H, Out>::SIZE) as f32)
            },
        )
        .vector_inter_slice_reduce::<ReducedNormSlices<R, H, Out>, m![R / Wide, R % 16]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    norm_finish_wide::<H, Out, R, INV_SCALE>(device, &rows, &gain, &local_sq, fills, out);
}

type OwnGroupedWide<I, H, R> = HbmTensor<
    bf16,
    TwoChips,
    m![
        { FillIdx<R> },
        { HalfH<H> } / ({ Block<I, H> }),
        Wide / 8,
        Wide % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ],
>;
type PeerGroupedWide<I, H, R> = HbmTensor<
    bf16,
    TwoChips,
    m![
        Owner,
        { FillIdx<R> },
        { HalfH<H> } / ({ Block<I, H> }),
        Wide / 8,
        Wide % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ],
>;

fn down_contract_wide_to_hbm<I: AxisName, H: AxisName, R: AxisName>(
    device: &mut Device,
    weights: Weights<I, H, TwoChips>,
    scale: ScaleVrf<I, H, TwoChips, Wide>,
    mut r_a: Replicas<I, H, TwoChips, Wide>,
    spill: &Spill<I, H, R, TwoChips>,
    fills: usize,
) -> (OwnGroupedWide<I, H, R>, PeerGroupedWide<I, H, R>) {
    type HalfBlocks<I, H> = m![{ HalfH<H> } / ({ Block<I, H> })];
    type Sh = Symbol<Shard<2>>;
    const {
        assert!(PanelCount::<I, H>::SIZE == 2);
        assert!(Fills::<R>::SIZE >= 2 && Fills::<R>::SIZE.is_multiple_of(2));
    }
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    let mut proj_a: Projected<I, H, TwoChips, Wide> = DmTensor::new();
    let l0 = fill_trf(device, &r_a);
    contract_bf16(device, &weights, &l0, &scale, &mut proj_a);

    let mut own_hbm: OwnGroupedWide<I, H, R> = HbmTensor::new();
    let mut peer_all_hbm: PeerGroupedWide<I, H, R> = HbmTensor::new();
    let emit_fill = |device: &mut Device,
                     src: &Projected<I, H, TwoChips, Wide>,
                     own_dst: &mut OwnGroupedWide<I, H, R>,
                     peer_dst: &mut PeerGroupedWide<I, H, R>,
                     at: usize| {
        // SAFETY: `Cluster<H> == Owner` (`2`) and `HalfH == H/2`, naming every output by `HalfH`.
        let src_view = unsafe {
            src.view().reshape::<
                TwoChips,
                m![Owner],
                m![{ HalfBlocks<I, H> }, Wide / 8 # ({ super::Parts<I, H> })],
                m![Wide % 8, { HalfH<H> } % ({ Block<I, H> })],
            >()
        };
        type OwnTile<I, H, R> = m![
            { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ];
        type PeerTile<I, H, R> = m![
            { Sh },
            { FillIdx<R> } = 1 #{!} ({ FillIdx<R> }),
            { HalfBlocks<I, H> },
            Wide / 8,
            Wide % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ];
        type SendDm<I, H> = DmTensor<
            bf16,
            TwoChips,
            m![1 # 2],
            m![{ HalfBlocks<I, H> }, Wide / 8 # ({ super::Parts<I, H> })],
            m![Wide % 8, { HalfH<H> } % ({ Block<I, H> })],
        >;
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
            .to_hbm_view(
                &mut device.tdma,
                own_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0)
                    .tile::<m![{ FillIdx<R> }], 1, OwnTile<I, H, R>>(at),
            );
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
            .to_hbm_view(
                &mut device.tdma,
                own_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1)
                    .tile::<m![{ FillIdx<R> }], 1, OwnTile<I, H, R>>(at),
            );
        let mut send_dm: SendDm<I, H> = DmTensor::new();
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(1)
            .to_dm_view(
                &mut device.tdma,
                send_dm
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        src_view
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .cluster_tile::<m![Owner], 1, m![Owner = 1 # 2]>(0)
            .to_dm_view(
                &mut device.tdma,
                send_dm
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
        // SAFETY: `Broadcast<2>` writes each sender's peer half into `Owner = sender_chip`.
        let every = unsafe {
            peer_dst.view_mut().reshape::<Broadcast<2>, m![
                { Sh },
                { FillIdx<R> },
                { HalfBlocks<I, H> },
                Wide / 8,
                Wide % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>()
        }
        .tile::<m![{ FillIdx<R> }], 1, PeerTile<I, H, R>>(at);
        send_dm.view().to_hbm_view(&mut device.tdma, every);
    };

    let mut proj_b: Projected<I, H, TwoChips, Wide> = DmTensor::new();
    let mut r_b: Replicas<I, H, TwoChips, Wide> = DmTensor::new();
    load_fill_into(device, spill, 1, &mut r_b);
    let mut l_b = fill_trf(device, &r_b);

    let mid_pairs = (fills - 2) / 2;
    for p in 0..mid_pairs {
        let f1 = 2 * p + 1;
        contract_bf16(device, &weights, &l_b, &scale, &mut proj_b);
        load_fill_into(device, spill, f1 + 1, &mut r_a);
        let l_a = fill_trf(device, &r_a);
        emit_fill(device, &proj_a, &mut own_hbm, &mut peer_all_hbm, f1 - 1);
        let f2 = f1 + 1;
        contract_bf16(device, &weights, &l_a, &scale, &mut proj_a);
        load_fill_into(device, spill, f2 + 1, &mut r_b);
        l_b = fill_trf(device, &r_b);
        emit_fill(device, &proj_b, &mut own_hbm, &mut peer_all_hbm, f2 - 1);
    }
    let last = fills - 1;
    contract_bf16(device, &weights, &l_b, &scale, &mut proj_b);
    emit_fill(device, &proj_a, &mut own_hbm, &mut peer_all_hbm, last - 1);
    emit_fill(device, &proj_b, &mut own_hbm, &mut peer_all_hbm, last);
    (own_hbm, peer_all_hbm)
}

fn down_reduce_wide_preloaded_to_dm<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName>(
    device: &mut Device,
    weights: Weights<I, H, TwoChips>,
    scale: ScaleVrf<I, H, TwoChips, Wide>,
    r_a: Replicas<I, H, TwoChips, Wide>,
    spill: &Spill<I, H, R, TwoChips>,
    fills: usize,
) -> NormDm<bf16, R, H, NextOut> {
    type Sh = Symbol<Shard<2>>;
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    type FillDm<R, H, NextOut> = DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, NextOut>,
        m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> })],
    >;
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    let (own_hbm, peer_all_hbm) =
        down_contract_wide_to_hbm(device, weights, scale, r_a, spill, fills);
    // SAFETY: `OwnGroupedWide` is `[FillIdx, HalfBlocks, Wide/8, Wide%8, HalfH%Block]`.
    let own_flat = unsafe {
        own_hbm.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    // SAFETY: `PeerGroupedWide` holds sender 0's peer half at `Owner=0`, sender 1's at `Owner=1`.
    let peer_hbm = unsafe {
        peer_all_hbm.view().reshape::<TwoChips, m![
            Owner,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    type PeerFillTile<I, H, R> = m![
        Owner = 1 # 2,
        R / Wide = 1 # (R / Wide),
        { HalfH<H> } / ({ Block<I, H> }),
        R % Wide / 8,
        R % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    let load_pair = |device: &mut Device,
                     own_dst: &mut FillDm<R, H, NextOut>,
                     peer_dst: &mut FillDm<R, H, NextOut>,
                     f: usize| {
        own_flat
            .tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(f)
            .to_dm_view(&mut device.tdma, own_dst.view_mut());
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(1)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(0)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
    };
    let add_fill = |device: &mut Device,
                    own_src: &FillDm<R, H, NextOut>,
                    peer_src: &FillDm<R, H, NextOut>,
                    out: &mut NormDm<bf16, R, H, NextOut>,
                    f: usize| {
        let dst = out.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(own_src.view(), peer_src.view())
            .fetch::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Term,
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            >()
            .vector_narrow_split::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit_view(dst);
    };
    let mut own_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut own_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut out: NormDm<bf16, R, H, NextOut> = DmTensor::new();
    load_pair(device, &mut own_a, &mut peer_a, 0);
    let pairs = fills / 2;
    for p in 0..(pairs - 1) {
        let f0 = 2 * p;
        let f1 = f0 + 1;
        add_fill(device, &own_a, &peer_a, &mut out, f0);
        load_pair(device, &mut own_b, &mut peer_b, f1);
        add_fill(device, &own_b, &peer_b, &mut out, f1);
        load_pair(device, &mut own_a, &mut peer_a, f1 + 1);
    }
    let f_prev = fills - 2;
    let f_last = fills - 1;
    add_fill(device, &own_a, &peer_a, &mut out, f_prev);
    load_pair(device, &mut own_b, &mut peer_b, f_last);
    add_fill(device, &own_b, &peer_b, &mut out, f_last);
    out
}

#[allow(clippy::too_many_arguments)]
fn down_reduce_wide_preloaded_to_coded_into<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    weights: Weights<I, H, TwoChips>,
    scale: ScaleVrf<I, H, TwoChips, Wide>,
    r_a: Replicas<I, H, TwoChips, Wide>,
    spill: &Spill<I, H, R, TwoChips>,
    norm: &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
    fills: usize,
    out: &mut CodedHalf<R, H, NextOut>,
) {
    type Sh = Symbol<Shard<2>>;
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    type FillDm<R, H, NextOut> = DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, NextOut>,
        m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> })],
    >;
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    let (own_hbm, peer_all_hbm) =
        down_contract_wide_to_hbm(device, weights, scale, r_a, spill, fills);
    // SAFETY: `OwnGroupedWide` is `[FillIdx, HalfBlocks, Wide/8, Wide%8, HalfH%Block]`.
    let own_flat = unsafe {
        own_hbm.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    // SAFETY: `PeerGroupedWide` holds sender 0's peer half at `Owner=0`, sender 1's at `Owner=1`.
    let peer_hbm = unsafe {
        peer_all_hbm.view().reshape::<TwoChips, m![
            Owner,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    type PeerFillTile<I, H, R> = m![
        Owner = 1 # 2,
        R / Wide = 1 # (R / Wide),
        { HalfH<H> } / ({ Block<I, H> }),
        R % Wide / 8,
        R % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    let load_pair = |device: &mut Device,
                     own_dst: &mut FillDm<R, H, NextOut>,
                     peer_dst: &mut FillDm<R, H, NextOut>,
                     f: usize| {
        own_flat
            .tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(f)
            .to_dm_view(&mut device.tdma, own_dst.view_mut());
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(1)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(0)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
    };
    let add_and_sq = |device: &mut Device,
                      own_src: &FillDm<R, H, NextOut>,
                      peer_src: &FillDm<R, H, NextOut>,
                      sum: &mut NormDm<bf16, R, H, NextOut>,
                      local_sq: &mut DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, NextOut>,
        m![R / Wide, R % 16, 1 # 8],
    >,
                      f: usize| {
        let dst = sum.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(own_src.view(), peer_src.view())
            .fetch::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Term,
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            >()
            .vector_narrow_split::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit_view(dst);
        let sq_src = sum.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        local_sq_fill::<H, NextOut, R, EPSILON>(device, sq_src, local_sq, f);
    };

    if fills == Fills::<R>::SIZE {
        let own: NormDm<bf16, R, H, NextOut> = own_flat.to_dm(&mut device.tdma);
        let mut peer: NormDm<bf16, R, H, NextOut> = DmTensor::new();
        type PeerReadAll<I, H, R> = m![
            Owner = 1 # 2,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ];
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .tile::<m![Owner], 1, PeerReadAll<I, H, R>>(1)
            .to_dm_view(
                &mut device.tdma,
                peer.view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .tile::<m![Owner], 1, PeerReadAll<I, H, R>>(0)
            .to_dm_view(
                &mut device.tdma,
                peer.view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
        let sum: NormDm<bf16, R, H, NextOut> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(own.view(), peer.view())
            .fetch::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Term,
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            >()
            .vector_narrow_split::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit();
        let gain = load_norm_gain_wide::<H, NextOut, R>(device, norm);
        let inv_h = const { 1.0_f32 / (H::SIZE as f32) };
        let local_sq: DmTensor<
            f32,
            TwoChips,
            FillCluster<R>,
            ReducedNormSlices<R, H, NextOut>,
            m![R / Wide, R % 16, 1 # 8],
        > = device
            .main
            .begin(sum.view())
            .fetch::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![R / Wide, R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
            .vector_intra_slice_reduce::<Part<H, 2>, m![R / Wide, R % 16], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(
                ClipBinaryOpF32::Add,
                const {
                    f32::from_bits(EPSILON as u32)
                        / ((H::SIZE / super::PartInputs::<H, NextOut>::SIZE) as f32)
                },
            )
            .vector_inter_slice_reduce::<ReducedNormSlices<R, H, NextOut>, m![R / Wide, R % 16]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        norm_finish_wide::<H, NextOut, R, INV_SCALE>(device, &sum, &gain, &local_sq, fills, out);
    } else {
        let mut own_a: FillDm<R, H, NextOut> = DmTensor::new();
        let mut peer_a: FillDm<R, H, NextOut> = DmTensor::new();
        let mut own_b: FillDm<R, H, NextOut> = DmTensor::new();
        let mut peer_b: FillDm<R, H, NextOut> = DmTensor::new();
        let mut sum: NormDm<bf16, R, H, NextOut> = DmTensor::new();
        let mut local_sq: DmTensor<
            f32,
            TwoChips,
            FillCluster<R>,
            ReducedNormSlices<R, H, NextOut>,
            m![R / Wide, R % 16, 1 # 8],
        > = DmTensor::new();
        load_pair(device, &mut own_a, &mut peer_a, 0);
        let pairs = fills / 2;
        for p in 0..(pairs - 1) {
            let f0 = 2 * p;
            let f1 = f0 + 1;
            add_and_sq(device, &own_a, &peer_a, &mut sum, &mut local_sq, f0);
            load_pair(device, &mut own_b, &mut peer_b, f1);
            add_and_sq(device, &own_b, &peer_b, &mut sum, &mut local_sq, f1);
            load_pair(device, &mut own_a, &mut peer_a, f1 + 1);
        }
        let f_prev = fills - 2;
        let f_last = fills - 1;
        add_and_sq(device, &own_a, &peer_a, &mut sum, &mut local_sq, f_prev);
        load_pair(device, &mut own_b, &mut peer_b, f_last);
        add_and_sq(device, &own_b, &peer_b, &mut sum, &mut local_sq, f_last);

        let gain = load_norm_gain_wide::<H, NextOut, R>(device, norm);
        norm_finish_wide::<H, NextOut, R, INV_SCALE>(device, &sum, &gain, &local_sq, fills, out);
    }
}

fn down_reduce_wide_res<I: AxisName, H: AxisName, NextOut: AxisName, R: AxisName>(
    device: &mut Device,
    (weights, scale, r_a): (
        Weights<I, H, TwoChips>,
        ScaleVrf<I, H, TwoChips, Wide>,
        Replicas<I, H, TwoChips, Wide>,
    ),
    (spill, prev_view, fills): (
        &Spill<I, H, R, TwoChips>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        >,
        usize,
    ),
) -> ResidualHalf<R, H, NextOut> {
    type Sh = Symbol<Shard<2>>;
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    type FillDm<R, H, NextOut> = DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, NextOut>,
        m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> })],
    >;
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    let (own_hbm, peer_all_hbm) =
        down_contract_wide_to_hbm(device, weights, scale, r_a, spill, fills);
    // SAFETY: `OwnGroupedWide` is `[FillIdx, HalfBlocks, Wide/8, Wide%8, HalfH%Block]`.
    let own_flat = unsafe {
        own_hbm.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    // SAFETY: `PeerGroupedWide` holds sender 0's peer half at `Owner=0`, sender 1's at `Owner=1`.
    let peer_hbm = unsafe {
        peer_all_hbm.view().reshape::<TwoChips, m![
            Owner,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    type PeerFillTile<I, H, R> = m![
        Owner = 1 # 2,
        R / Wide = 1 # (R / Wide),
        { HalfH<H> } / ({ Block<I, H> }),
        R % Wide / 8,
        R % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    let load_pair = |device: &mut Device,
                     own_dst: &mut FillDm<R, H, NextOut>,
                     peer_dst: &mut FillDm<R, H, NextOut>,
                     f: usize| {
        own_flat
            .tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(f)
            .to_dm_view(&mut device.tdma, own_dst.view_mut());
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(1)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(0)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
    };
    let add_fill = |device: &mut Device,
                    own_src: &FillDm<R, H, NextOut>,
                    peer_src: &FillDm<R, H, NextOut>,
                    out: &mut ResidualHalf<R, H, NextOut>,
                    f: usize| {
        let prev_vrf: VrfTensor<
            f32,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, { HalfH<H> } % 8],
        > = device
            .sub
            .begin(prev_view.tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                R % 16,
                { HalfH<H> } % ({ Ch<H, NextOut> })
            ]>(f))
            .fetch::<m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8], m![{ HalfH<H> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8], m![{ HalfH<H> } % 8]>()
            .to_vrf();
        let dst = out.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(own_src.view(), peer_src.view())
            .fetch::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Term,
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            >()
            .vector_narrow_split::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit_view(dst);
    };
    let mut own_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut own_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut out: ResidualHalf<R, H, NextOut> = DmTensor::new();
    load_pair(device, &mut own_a, &mut peer_a, 0);
    let pairs = fills / 2;
    for p in 0..(pairs - 1) {
        let f0 = 2 * p;
        let f1 = f0 + 1;
        add_fill(device, &own_a, &peer_a, &mut out, f0);
        load_pair(device, &mut own_b, &mut peer_b, f1);
        add_fill(device, &own_b, &peer_b, &mut out, f1);
        load_pair(device, &mut own_a, &mut peer_a, f1 + 1);
    }
    let f_prev = fills - 2;
    let f_last = fills - 1;
    add_fill(device, &own_a, &peer_a, &mut out, f_prev);
    load_pair(device, &mut own_b, &mut peer_b, f_last);
    add_fill(device, &own_b, &peer_b, &mut out, f_last);
    out
}

fn down_reduce_wide_norm<
    I: AxisName,
    H: AxisName,
    NextOut: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const INV_SCALE: usize,
>(
    device: &mut Device,
    (weights, scale, r_a): (
        Weights<I, H, TwoChips>,
        ScaleVrf<I, H, TwoChips, Wide>,
        Replicas<I, H, TwoChips, Wide>,
    ),
    (spill, prev_view, norm, fills): (
        &Spill<I, H, R, TwoChips>,
        DmTensorView<
            '_,
            bf16,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            NormElem<R, H, NextOut>,
        >,
        &HbmTensor<bf16, TwoChips, m![{ HalfH<H> }]>,
        usize,
    ),
    (res_out, out): (
        &mut ResidualHalf<R, H, NextOut>,
        &mut CodedHalf<R, H, NextOut>,
    ),
) {
    type Sh = Symbol<Shard<2>>;
    type Ch<H, NextOut> = Chunk<H, NextOut>;
    type FillDm<R, H, NextOut> = DmTensor<
        bf16,
        TwoChips,
        FillCluster<R>,
        NormSlices<R, H, NextOut>,
        m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> })],
    >;
    let fills = fills.max(2).min(Fills::<R>::SIZE);
    let (own_hbm, peer_all_hbm) =
        down_contract_wide_to_hbm(device, weights, scale, r_a, spill, fills);
    // SAFETY: `OwnGroupedWide` is `[FillIdx, HalfBlocks, Wide/8, Wide%8, HalfH%Block]`.
    let own_flat = unsafe {
        own_hbm.view().reshape::<TwoChips, m![
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    // SAFETY: `PeerGroupedWide` holds sender 0's peer half at `Owner=0`, sender 1's at `Owner=1`.
    let peer_hbm = unsafe {
        peer_all_hbm.view().reshape::<TwoChips, m![
            Owner,
            R / Wide,
            { HalfH<H> } / ({ Block<I, H> }),
            R % Wide / 8,
            R % 8,
            { HalfH<H> } % ({ Block<I, H> })
        ]>()
    };
    type PeerFillTile<I, H, R> = m![
        Owner = 1 # 2,
        R / Wide = 1 # (R / Wide),
        { HalfH<H> } / ({ Block<I, H> }),
        R % Wide / 8,
        R % 8,
        { HalfH<H> } % ({ Block<I, H> })
    ];
    let load_pair = |device: &mut Device,
                     own_dst: &mut FillDm<R, H, NextOut>,
                     peer_dst: &mut FillDm<R, H, NextOut>,
                     f: usize| {
        own_flat
            .tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(f)
            .to_dm_view(&mut device.tdma, own_dst.view_mut());
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(0)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(1)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(0),
            );
        peer_hbm
            .chip_tile::<TwoChips, 1, m![{ Sh } = 1 # 2]>(1)
            .tile::<m![Owner], 1, m![
                Owner = 1 # 2,
                R / Wide,
                { HalfH<H> } / ({ Block<I, H> }),
                R % Wide / 8,
                R % 8,
                { HalfH<H> } % ({ Block<I, H> })
            ]>(0)
            .tile::<m![R / Wide], 1, PeerFillTile<I, H, R>>(f)
            .to_dm_view(
                &mut device.tdma,
                peer_dst
                    .view_mut()
                    .chip_tile::<TwoChips, 1, m![{ Sh } = 1 #{!} 2]>(1),
            );
    };
    let add_and_sq = |device: &mut Device,
                      own_src: &FillDm<R, H, NextOut>,
                      peer_src: &FillDm<R, H, NextOut>,
                      res_out: &mut ResidualHalf<R, H, NextOut>,
                      local_sq: &mut DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, NextOut>,
        m![R / Wide, R % 16, 1 # 8],
    >,
                      f: usize| {
        let prev_vrf: VrfTensor<
            f32,
            TwoChips,
            FillCluster<R>,
            NormSlices<R, H, NextOut>,
            m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, { HalfH<H> } % 8],
        > = device
            .sub
            .begin(prev_view.tile::<m![R / Wide], 1, m![
                R / Wide = 1 # (R / Wide),
                R % 16,
                { HalfH<H> } % ({ Ch<H, NextOut> })
            ]>(f))
            .fetch::<m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8], m![{ HalfH<H> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8], m![{ HalfH<H> } % 8]>()
            .to_vrf();
        let dst = res_out.view_mut().tile::<m![R / Wide], 1, m![
            R / Wide = 1 #{!} (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(own_src.view(), peer_src.view())
            .fetch::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8, Term],
                m![{ HalfH<H> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_unzip::<
                Term,
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
            >()
            .vector_narrow_split::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 4],
                m![{ HalfH<H> } % 4],
            >()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<
                m![R % 16, { HalfH<H> } % ({ Ch<H, NextOut> }) / 8],
                m![{ HalfH<H> } % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &prev_vrf)
            .vector_final()
            .cast::<bf16, m![{ HalfH<H> } % 8 # 16]>()
            .commit_trim::<m![{ HalfH<H> } % 8]>()
            .commit_view(dst);
        drop(prev_vrf);
        let sq_src = res_out.view().tile::<m![R / Wide], 1, m![
            R / Wide = 1 # (R / Wide),
            R % 16,
            { HalfH<H> } % ({ Ch<H, NextOut> })
        ]>(f);
        local_sq_fill::<H, NextOut, R, EPSILON>(device, sq_src, local_sq, f);
    };
    let mut own_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_a: FillDm<R, H, NextOut> = DmTensor::new();
    let mut own_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut peer_b: FillDm<R, H, NextOut> = DmTensor::new();
    let mut local_sq: DmTensor<
        f32,
        TwoChips,
        FillCluster<R>,
        ReducedNormSlices<R, H, NextOut>,
        m![R / Wide, R % 16, 1 # 8],
    > = DmTensor::new();
    load_pair(device, &mut own_a, &mut peer_a, 0);
    let pairs = fills / 2;
    for p in 0..(pairs - 1) {
        let f0 = 2 * p;
        let f1 = f0 + 1;
        add_and_sq(device, &own_a, &peer_a, res_out, &mut local_sq, f0);
        load_pair(device, &mut own_b, &mut peer_b, f1);
        add_and_sq(device, &own_b, &peer_b, res_out, &mut local_sq, f1);
        load_pair(device, &mut own_a, &mut peer_a, f1 + 1);
    }
    let f_prev = fills - 2;
    let f_last = fills - 1;
    add_and_sq(device, &own_a, &peer_a, res_out, &mut local_sq, f_prev);
    load_pair(device, &mut own_b, &mut peer_b, f_last);
    add_and_sq(device, &own_b, &peer_b, res_out, &mut local_sq, f_last);

    let gain = load_norm_gain_wide::<H, NextOut, R>(device, norm);
    norm_finish_wide::<H, NextOut, R, INV_SCALE>(device, res_out, &gain, &local_sq, fills, out);
}
