//! Bucket-free two-chip FP8 (`W8A8`) wiring for Mistral-NeMo-12B: one rolled 40-layer step over
//! shared `StationaryWeight` slabs and verbatim `furiosa-opt-core` schedules (`live = 1..=2048`).

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{Head, Hidden, NORM_EPSILON, SCORE_SCALE};
use crate::ops::attention::full::paged::{
    CausalChunkPages, HybridPagedAttend, Items, ItemsShape, ReadItemsShape, Records, Waves,
    WideTime128,
};
use crate::ops::attention::geometry::{QueryGroups, QueryWidth};
use crate::ops::linear::stationary::halves::{
    CodedHalf, HalfRows, HalvesHeadGather, HalvesRmsNorm, ResidualHalf, StationaryMlpHalves,
    StationaryMlpHalvesNorm,
};
use crate::ops::linear::stationary::{StationaryGrouped, StationaryLinear};
use crate::ops::linear::{ColumnSlice, ExtractUnits, ReadLive};
use crate::ops::rotary::{Rotary, Rotation};
use crate::tensor::cache::Blocks;
use crate::tensor::parallel::{Part, Shard};
use crate::tensor::scalar::Value;

#[allow(clippy::let_and_return)]
pub mod layer_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_schedule;
#[allow(clippy::let_and_return)]
pub mod tail_schedule;

axes![
    MaxRows = 2048,
    LocalKvHeads = 4,
    LocalKvWidth = 1024,
    LocalQkvWidth = 3072,
    LocalIntermediate = 7168,
    SplitUnit = 1024,
    AttnWindows = 16
];

pub const STATIC_INV_SCALE: usize = 1.0_f32.to_bits() as usize;

pub type Chips = m![{ Symbol<Shard<2>> }];
pub type LiveCount = Value<Chips>;
pub type LocalQueries = QueryWidth<2048>;
pub type TotalQueries = QueryWidth<4096>;
pub type HalfHidden = Part<Hidden, 2>;
pub type HalvesOut = HalfRows<MaxRows, Hidden>;
pub type HalvesRes = ResidualHalf<MaxRows, Hidden, LocalQkvWidth>;
pub type HalvesSpillQkv = CodedHalf<MaxRows, Hidden, LocalQkvWidth>;
pub type LayerCarry = (HalvesRes, HalvesSpillQkv);
pub type KvRows = HbmTensor<bf16, Chips, m![MaxRows, LocalKvWidth]>;
pub type AttnRotation = Rotation<Head, Chips, MaxRows>;
pub type AttnBlocks = Blocks<LocalKvHeads, Head, f8e4m3, Chips>;
pub type DecodeItems =
    Items<LocalKvHeads, QueryGroups<4>, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
pub type AttnPages = CausalChunkPages<AttnWindows, Chips>;
pub type NemoRotary = ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>;
pub type NemoAttend = HybridPagedAttend<
    LocalKvHeads,
    QueryGroups<4>,
    Head,
    TotalQueries,
    HalfHidden,
    SCORE_SCALE,
    STATIC_INV_SCALE,
>;

#[derive(DeviceSend)]
pub struct Layer {
    pub qkv_proj: StationaryLinear<Hidden, LocalQkvWidth, Chips>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub head_gather: HalvesHeadGather<TotalQueries, HalfHidden>,
    pub o_proj: StationaryGrouped<TotalQueries, HalfHidden, Chips>,
    pub o_norm: HalvesRmsNorm<Hidden, LocalIntermediate, NORM_EPSILON, STATIC_INV_SCALE>,
    pub mlp_down_norm: StationaryMlpHalvesNorm<
        Hidden,
        LocalIntermediate,
        LocalQkvWidth,
        NORM_EPSILON,
        STATIC_INV_SCALE,
        STATIC_INV_SCALE,
    >,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a HalvesRes,
            &'a HalvesSpillQkv,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a DecodeItems,
            &'a DecodeShape,
            &'a AttnPages,
            usize,
        ),
        Env,
        &mut (),
    > for Layer
{
    type Output = (LayerCarry, KvRows);

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (res, x, rotation, cache, items, shape, pages, live_n): (
            &'a HalvesRes,
            &'a HalvesSpillQkv,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a DecodeItems,
            &'a DecodeShape,
            &'a AttnPages,
            usize,
        ),
    ) -> Self::Output {
        layer_schedule::nemo_layer_step(
            device,
            self,
            &mut (),
            res,
            x,
            rotation,
            cache,
            items,
            shape,
            pages,
            live_n,
        )
    }
}

#[derive(DeviceSend)]
pub struct TailLayer {
    pub qkv_proj: StationaryLinear<Hidden, LocalQkvWidth, Chips>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub head_gather: HalvesHeadGather<TotalQueries, HalfHidden>,
    pub o_proj: StationaryGrouped<TotalQueries, HalfHidden, Chips>,
    pub o_norm: HalvesRmsNorm<Hidden, LocalIntermediate, NORM_EPSILON, STATIC_INV_SCALE>,
    pub mlp_down: StationaryMlpHalves<Hidden, LocalIntermediate, LocalQkvWidth, STATIC_INV_SCALE>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a HalvesRes,
            &'a HalvesSpillQkv,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a DecodeItems,
            &'a DecodeShape,
            &'a AttnPages,
            usize,
        ),
        Env,
        &mut (),
    > for TailLayer
{
    type Output = (HalvesOut, KvRows);

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (res, x, rotation, cache, items, shape, pages, live_n): (
            &'a HalvesRes,
            &'a HalvesSpillQkv,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a DecodeItems,
            &'a DecodeShape,
            &'a AttnPages,
            usize,
        ),
    ) -> Self::Output {
        tail_schedule::nemo_tail_step(
            device,
            self,
            &mut (),
            res,
            x,
            rotation,
            cache,
            items,
            shape,
            pages,
            live_n,
        )
    }
}

#[derive(DeviceSend)]
pub struct Step40L {
    pub read_live: ReadLive<MaxRows>,
    pub read_items: ReadItemsShape,
    pub entry_norm: HalvesRmsNorm<Hidden, LocalQkvWidth, NORM_EPSILON, STATIC_INV_SCALE>,
    pub layers: [Layer; 39],
    pub tail: TailLayer,
}
