//! On-device 4-stage `E8` grouped MoE dispatch plan builder (`PlanBuilderE8`).
//!
//! - `pack`: masks dead local rows and broadcasts `(keys, weights)` across 4 chips.
//! - `compact`: hardware `vector_filter` per-expert histogram and dense row compaction.
//! - `order`: descending full-block and remainder expert ordering into `E8` groups.
//! - `place`: runtime-round scatter into `DispatchPlanE8` with dump-guarded scratchpad.

mod compact;
mod meta;
mod order;
mod pack;
pub(crate) mod pack_dm;
mod place;
mod rank;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::RouteSlots;
use crate::ops::collective::{Pieces, TokenDispatch};
use crate::ops::linear::grouped_moe::cluster_nvfp4_e8::{
    B1, DispatchPlanE8, E8, Fh512, Kh, Own, Q18, Q37,
};
use crate::tensor::{parallel::Shard, scalar::Value};

pub type Chips4 = m![{ Symbol<Shard<4>> }];

axes![
    PlanL8 = 8,
    PlanW16 = 16,
    PlanBlk8 = 8,
    PlanRow64 = 64,
    PlanI2 = 2,
    PlanPeers4 = 4,
    PlanLane2 = 2
];

/// Sentinel expert ID used to mask dead rows (`>= live_local`) and dead lanes (`>= TopK`).
pub const fn dead_expert<Experts: AxisName>() -> i32 {
    (Experts::SIZE * 2) as i32
}

/// First round-robin dump slot index past `4 * LocalRows * TopK` live slots.
pub const fn dump_base<LocalRows: AxisName, TopK: AxisName>() -> i32 {
    (LocalRows::SIZE * PlanPeers4::SIZE * TopK::SIZE) as i32
}

/// Number of round-robin dump slots in the `(SlotRows - 4 * LocalRows)` tail.
pub const fn dump_span<LocalRows: AxisName, TopK: AxisName, SlotRows: AxisName>() -> i32 {
    ((SlotRows::SIZE - LocalRows::SIZE * PlanPeers4::SIZE) * TopK::SIZE) as i32
}

/// Byte stride per expert in gate/up weight storage.
pub const fn gu_stride() -> i32 {
    (Kh::SIZE * Q37::SIZE * B1::SIZE) as i32
}

/// Byte stride per expert in down weight storage.
pub const fn dn_stride() -> i32 {
    (Own::SIZE * (Fh512::SIZE / 64) * Q18::SIZE * B1::SIZE) as i32
}

/// Byte stride per FP8 slot row (`Hidden` bytes).
pub const fn slot_stride<Hidden: AxisName>() -> i32 {
    Hidden::SIZE as i32
}

#[derive(Clone, Copy, Debug)]
pub struct PlanGroupsPlus1<MaxGroups>(PhantomData<MaxGroups>);

impl<MaxGroups: AxisName> AxisName for PlanGroupsPlus1<MaxGroups> {
    const NAME: Ident = Ident::new("PlanGroupsPlus1");
    const SIZE: usize = MaxGroups::SIZE + 1;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanFlatSlots<MaxGroups>(PhantomData<MaxGroups>);

impl<MaxGroups: AxisName> AxisName for PlanFlatSlots<MaxGroups> {
    const NAME: Ident = Ident::new("PlanFlatSlots");
    const SIZE: usize = (MaxGroups::SIZE + 1) * E8::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanFlatChunks<MaxGroups>(PhantomData<MaxGroups>);

impl<MaxGroups: AxisName> AxisName for PlanFlatChunks<MaxGroups> {
    const NAME: Ident = Ident::new("PlanFlatChunks");
    const SIZE: usize = (MaxGroups::SIZE + 1) * PlanBlk8::SIZE * E8::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanRival<E>(PhantomData<E>);

impl<E: AxisName> AxisName for PlanRival<E> {
    const NAME: Ident = Ident::new("PlanRival");
    const SIZE: usize = E::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanGlobalRows<LocalRows>(PhantomData<LocalRows>);

impl<LocalRows: AxisName> AxisName for PlanGlobalRows<LocalRows> {
    const NAME: Ident = Ident::new("PlanGlobalRows");
    const SIZE: usize = LocalRows::SIZE * PlanPeers4::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanKeyStream<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for PlanKeyStream<Rows> {
    const NAME: Ident = Ident::new("PlanKeyStream");
    const SIZE: usize = Rows::SIZE * PlanL8::SIZE;
}

#[derive(Clone, Copy, Debug)]
pub struct PlanListBlocks<LocalRows, MaxRows>(PhantomData<(LocalRows, MaxRows)>);

impl<LocalRows: AxisName, MaxRows: AxisName> AxisName for PlanListBlocks<LocalRows, MaxRows> {
    const NAME: Ident = Ident::new("PlanListBlocks");
    const SIZE: usize = (LocalRows::SIZE * PlanPeers4::SIZE) / MaxRows::SIZE;
}

pub(super) type Rivals<E> = Symbol<PlanRival<E>>;
pub(super) type GPlus1<G> = Symbol<PlanGroupsPlus1<G>>;
pub(super) type FlatSlots<G> = Symbol<PlanFlatSlots<G>>;
pub type GlobalRows<L> = Symbol<PlanGlobalRows<L>>;
pub(super) type KeyStream<R> = Symbol<PlanKeyStream<R>>;
pub(super) type ListBlocks<L, M> = Symbol<PlanListBlocks<L, M>>;

pub(super) type OneCl = m![1 # 2];
pub(super) type OneSl = m![1 # 256];
pub(super) type Lone<Chips, X> = DmTensor<i32, Chips, OneCl, OneSl, X>;
pub(super) type LoneOp<Chips, X> = VrfTensor<i32, Chips, OneCl, OneSl, X>;

pub(super) type ExpCl<E> = m![E % 2];
pub(super) type ExpSl<E> = m![E / 2 # 256];
pub(super) type CountDm<Chips, E> = DmTensor<i32, Chips, ExpCl<E>, ExpSl<E>, m![1 # 8]>;
pub(super) type ListDm<Chips, E, LocalRows> =
    DmTensor<i32, Chips, ExpCl<E>, ExpSl<E>, m![{ GlobalRows<LocalRows> }]>;

/// Precomputed static HBM constants uploaded once at load time.
#[derive(DeviceSend)]
pub struct PlanBuilderE8Constants<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    Chips: M + 'static = Chips4,
> {
    pub chip_row_base: HbmTensor<i32, Chips, m![1 # 8]>,
    pub pack_row_iota: HbmTensor<i32, Chips, m![LocalRows]>,
    pub expert_shift: HbmTensor<i32, Chips, m![Experts, PlanL8]>,
    pub expert_dump_base: HbmTensor<i32, Chips, m![Experts, PlanL8]>,
    pub row_dump_off: HbmTensor<i32, Chips, m![PlanRow64]>,
    pub expert_iota: HbmTensor<i32, Chips, m![Experts]>,
    pub expert_grid: HbmTensor<i32, Chips, m![Experts, PlanBlk8]>,
    pub blank_gather: HbmTensor<i32, Chips, m![MaxGroups, E8, MaxRows]>,
    pub blank_scatter: HbmTensor<i32, Chips, m![MaxGroups, E8, MaxRows]>,
    pub blank_words: HbmTensor<i32, Chips, m![{ GPlus1<MaxGroups> }, E8, PlanRow64]>,
}

/// Reusable per-chip HBM scratchpad for [`PlanBuilderE8`].
#[derive(DeviceSend)]
pub struct PlanBuilderE8Workspace<
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    Chips: M + 'static = Chips4,
> {
    pub local_keys: HbmTensor<i32, Chips, m![LocalRows, PlanL8]>,
    pub local_w16: HbmTensor<f32, Chips, m![LocalRows, PlanW16]>,
    pub global_keys: HbmTensor<i32, Chips, m![{ Symbol<Pieces<LocalRows, 4>> }, PlanL8]>,
    pub gather_ws: HbmTensor<i32, Chips, m![{ GPlus1<MaxGroups> }, E8, MaxRows]>,
    pub scatter_ws: HbmTensor<i32, Chips, m![{ GPlus1<MaxGroups> }, E8, MaxRows]>,
    pub words_ws: HbmTensor<i32, Chips, m![{ GPlus1<MaxGroups> }, E8, PlanRow64]>,
}

/// On-device 4-stage `E8` grouped MoE dispatch plan builder.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlanBuilderE8<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    SlotRows: AxisName,
    const GATHER_SHIFT: i32 = 12,
>(PhantomData<fn() -> (Experts, MaxGroups, MaxRows, LocalRows, TopK, SlotRows)>);

impl<
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    LocalRows: AxisName,
    TopK: AxisName,
    SlotRows: AxisName,
    const GATHER_SHIFT: i32,
> PlanBuilderE8<Experts, MaxGroups, MaxRows, LocalRows, TopK, SlotRows, GATHER_SHIFT>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn bcast_keys_pdma(
        &self,
        device: &mut Device,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
    ) {
        pack::broadcast_keys_pdma::<MaxGroups, MaxRows, LocalRows>(device, ws);
    }

    pub fn bcast_weights_pdma(
        &self,
        device: &mut Device,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        dst_global: &mut HbmTensor<f32, Chips4, m![{ GlobalRows<LocalRows> }, PlanW16]>,
    ) {
        pack::bcast_weights_pdma::<MaxGroups, MaxRows, LocalRows>(device, ws, dst_global);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_keys_pdma(
        &self,
        device: &mut Device,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
        live_local: &Value<Chips4>,
    ) {
        pack::pack_keys::<Experts, MaxGroups, MaxRows, LocalRows, TopK, SlotRows>(
            device, consts, ws, local_ids, live_local,
        );
        pack::broadcast_keys_pdma::<MaxGroups, MaxRows, LocalRows>(device, ws);
    }

    pub fn pack_weights_pdma(
        &self,
        device: &mut Device,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
        dst_global: &mut HbmTensor<f32, Chips4, m![{ GlobalRows<LocalRows> }, PlanW16]>,
    ) {
        pack::pack_weights::<MaxGroups, MaxRows, LocalRows, TopK>(device, ws, local_weights);
        pack::bcast_weights_pdma::<MaxGroups, MaxRows, LocalRows>(device, ws, dst_global);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage_broadcast(
        &self,
        device: &mut Device,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
        local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
        live_local: &Value<Chips4>,
        global_weights: &mut HbmTensor<f32, Chips4, m![SlotRows, PlanW16]>,
    ) {
        pack::pack_broadcast::<Experts, MaxGroups, MaxRows, LocalRows, TopK, SlotRows>(
            device,
            consts,
            ws,
            local_ids,
            local_weights,
            live_local,
            global_weights,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_plan<Layers: AxisName>(
        &self,
        device: &mut Device,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        _live_local: &Value<Chips4>,
        layer: usize,
        plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
    ) {
        let (count, dispatch_list, scatter_list) =
            compact::compact_experts::<Experts, MaxGroups, MaxRows, LocalRows, TopK, GATHER_SHIFT>(
                device, consts, ws,
            );
        let ordered = order::order_groups::<Experts, MaxGroups, MaxRows, LocalRows, Layers>(
            device, consts, count, layer, plan,
        );
        place::place_plan::<Experts, MaxGroups, MaxRows, LocalRows, Layers>(
            device,
            consts,
            ws,
            ordered,
            dispatch_list,
            scatter_list,
            layer,
            plan,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_into<Layers: AxisName>(
        &self,
        device: &mut Device,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
        local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
        live_local: &Value<Chips4>,
        layer: usize,
        plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
        global_weights: &mut HbmTensor<f32, Chips4, m![SlotRows, PlanW16]>,
    ) {
        self.stage_broadcast(
            device,
            consts,
            ws,
            local_ids,
            local_weights,
            live_local,
            global_weights,
        );
        self.build_plan(device, consts, ws, live_local, layer, plan);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_overlapped<Layers: AxisName, Hidden: AxisName>(
        &self,
        device: &mut Device,
        consts: &PlanBuilderE8Constants<Experts, MaxGroups, MaxRows, LocalRows, Chips4>,
        ws: &mut PlanBuilderE8Workspace<MaxGroups, MaxRows, LocalRows, Chips4>,
        local_ids: &RouteSlots<i32, LocalRows, TopK, Chips4>,
        local_weights: &RouteSlots<f32, LocalRows, TopK, Chips4>,
        local_x: &HbmTensor<f8e4m3, Chips4, m![LocalRows, Hidden]>,
        live_local: &Value<Chips4>,
        layer: usize,
        plan: &mut DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips4>,
        global_weights: &mut HbmTensor<f32, Chips4, m![SlotRows, PlanW16]>,
        global_x: &mut HbmTensor<f8e4m3, Chips4, m![{ Symbol<Pieces<LocalRows, 4>> }, Hidden]>,
    ) {
        TokenDispatch::<LocalRows, Hidden>::new().dispatch_chunks(
            device,
            local_x,
            live_local,
            global_x,
            |dev, c, chunks| {
                let last = chunks - 1;
                if c == 1usize.min(last) {
                    self.stage_broadcast(
                        dev,
                        consts,
                        ws,
                        local_ids,
                        local_weights,
                        live_local,
                        global_weights,
                    );
                }
                if c == last {
                    self.build_plan(dev, consts, ws, live_local, layer, plan);
                }
            },
        );
    }
}
