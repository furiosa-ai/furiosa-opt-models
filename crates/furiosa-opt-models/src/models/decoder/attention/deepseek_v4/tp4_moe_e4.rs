//! Full-dimension 4-chip `REAP64` (`Hidden=4096`, `Inter=2048`, `16` local / `64` global experts)
//! DeepSeek-V4 `E4 Kp=128 Q28` NVFP4 cluster-parallel MoE driver over verbatim `@generated` schedules.

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{Chips, Reduce};
use crate::ops::{
    hyper::{RowVecHbm, RowsHbm},
    linear::grouped_moe::{
        ActRows8, ClusterNvfp4SwiGlu, DispatchPlan, EpSlotCombine, PackedNvfp4Experts, PipeState,
        SlotTable,
    },
};
use crate::tensor::{axis::Sixteen, scalar::Value};

axes![
    ProdHidden = 4096,
    ProdInter = 2048,
    ProdLocalExperts = 16,
    ProdGlobalExperts = 64,
    ProdTopK = 6,
    ProdTopK2 = 12,
    ProdMaxRows = 384,
    ProdGlobalRows = 4096,
    ProdSlotRows = 4160,
    ProdSlots = 49920
];

pub type ProdActRows8 = ActRows8<ProdGlobalRows, Chips>;
pub type ProdSlotTable = SlotTable<ProdSlots, Chips>;
pub type ProdDispatchPlan = DispatchPlan<ProdLocalExperts, ProdMaxRows, Chips>;
pub type ProdRouteWeights = RowVecHbm<Chips, ProdSlotRows, Sixteen>;
pub type ProdOutRows = RowsHbm<Chips, ProdSlotRows, ProdHidden>;
pub type ProdLive = Value<Chips>;
pub type ProdPackedWeights = PackedNvfp4Experts<ProdLocalExperts, ProdHidden, ProdInter, Chips>;
pub type ProdRoutedExperts = ClusterNvfp4SwiGlu<
    ProdLocalExperts,
    ProdHidden,
    ProdInter,
    ProdMaxRows,
    ProdGlobalRows,
    ProdSlots,
    Chips,
>;
pub type ProdCombine = EpSlotCombine<ProdSlotRows, ProdTopK2, ProdHidden, ProdSlots, Chips>;

pub type ProdPipeState = PipeState<ProdMaxRows, ProdSlots, Chips>;

/// One full-dimension `REAP64` 4-chip `E4 Kp=128 Q28` MoE layer (`routed -> combine -> reduce`).
#[derive(DeviceSend)]
pub struct Tp4MoeE4Layer {
    pub routed: ProdRoutedExperts,
    pub routed_step: Tp4MoeE4RoutedStep,
    pub combine: ProdCombine,
    pub reduce: Reduce,
}

/// Borrowed HBM inputs for one rolled `40L` iteration (`0` pinned outer DM pages).
pub struct Tp4MoeE4Input<'a> {
    pub x: &'a ProdActRows8,
    pub plan: &'a ProdDispatchPlan,
}

/// Single-layer step wrapper delegating into a shared HBM `ProdSlotTable` state across rolled `40L`.
#[derive(DeviceSend)]
pub struct Tp4MoeE4RoutedStep {
    pub routed: ProdRoutedExperts,
}

impl<Env: Copy> Module<&Tp4MoeE4Input<'_>, Env, &mut ProdSlotTable> for Tp4MoeE4RoutedStep {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut ProdSlotTable,
        input: &Tp4MoeE4Input<'_>,
    ) {
        self.routed.run_into(device, input.x, input.plan, state);
    }
}

impl<Env: Copy> Module<&Tp4MoeE4Input<'_>, Env, &mut ProdPipeState> for Tp4MoeE4RoutedStep {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut ProdPipeState,
        input: &Tp4MoeE4Input<'_>,
    ) {
        self.routed.step_pipe(device, input.x, input.plan, state);
    }
}

/// Rolled 40-layer routed MoE model container driven verbatim by `tp4_moe_e4_40l_schedule`.
#[derive(DeviceSend)]
pub struct Tp4MoeE4Rolled {
    pub routed_step: Tp4MoeE4RoutedStep,
}

/// 4-chip `E4 Kp=128 Q28` routed MoE kernel (`1L`, full `4096/2048` `REAP64`, zero schedule hand-edits).
#[device(chip = 4)]
pub fn dsv4_tp4_moe_e4_routed(
    device: &mut Device,
    layer: &Tp4MoeE4Layer,
    x: &ProdActRows8,
    plan: &ProdDispatchPlan,
) -> ProdSlotTable {
    super::tp4_moe_e4_routed_schedule::moe_e4_routed_step(device, layer, &mut (), x, plan)
}

/// 4-chip `E4 Kp=128 Q28` full `EP4` MoE + weighted combine + `AllReduce<Parallel<4>>` (`0` hand-edits).
#[device(chip = 4)]
pub fn dsv4_tp4_moe_e4_ep4(
    device: &mut Device,
    layer: &Tp4MoeE4Layer,
    slots: &mut ProdSlotTable,
    x: &ProdActRows8,
    plan: &ProdDispatchPlan,
    weights: &ProdRouteWeights,
    live: &ProdLive,
) -> ProdOutRows {
    let input = Tp4MoeE4Input { x, plan };
    super::tp4_moe_e4_ep4_schedule::moe_e4_ep4_step(device, layer, slots, &input, weights, live)
}

/// 4-chip rolled `40L` `E4` routed MoE (cross-layer pipelined, `0` hand-edits).
#[device(chip = 4)]
pub fn dsv4_tp4_moe_e4_40l(
    device: &mut Device,
    model: &Tp4MoeE4Rolled,
    x: &ProdActRows8,
    plan: &ProdDispatchPlan,
) -> ProdSlotTable {
    let mut state = model.routed_step.routed.begin_pipe(device, x, plan);
    let input = Tp4MoeE4Input { x, plan };
    super::tp4_moe_e4_40l_schedule::moe_e4_40l_step(device, model, &mut state, &input);
    model.routed_step.routed.finish_pipe(device, plan, state)
}
