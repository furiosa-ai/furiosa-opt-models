//! Two-chip sequence-parallel FP8 (`W8A8`) wiring for Mistral-NeMo-12B over generic leaves and
//! verbatim `furiosa-opt-core` schedules (`R = 256` and `R = 1024`, 1-layer and rolled 40-layer).

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{Head, Hidden, NORM_EPSILON, SCORE_SCALE};
use crate::ops::attention::full::paged::{
    CausalChunkAttend, CausalChunkPages, Items, ItemsShape, PagedItems, ReadItemsShape, Records,
    Waves, WideTime64, WideTime128,
};
use crate::ops::attention::geometry::{QueryGroups, QueryWidth};
use crate::ops::collective::{
    AllGather, AllReduce, AllReduceSmallNorm, GatherLinear, LinearScatter, LinearScatterNorm,
    LocalRemote, LocalRemoteQuarters, Pieces,
};
pub use crate::ops::linear::SmallRows;
use crate::ops::linear::{
    C0Dp, C0DpBlocks, ColumnSlice, ExtractUnits, GroupedFp8, Linear, QuantizeRows, Quantized,
    QuantizedRows,
};
use crate::ops::normalization::{RmsNorm, SmallRmsNorm, TiledRmsNorm};
use crate::ops::pointwise::SwiGlu;
use crate::ops::rotary::{Rotary, Rotation};
use crate::ops::swiglu::{GateUp, SmallSwiGlu};
use crate::tensor::cache::Blocks;
use crate::tensor::memory::Dm;
use crate::tensor::parallel::{Parallel, Shard};

#[allow(clippy::let_and_return)]
pub mod decode_r128_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r128_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r128_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r256_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r32_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r32_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r32_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r64_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r64_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r64_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r8_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r8_schedule;
#[allow(clippy::let_and_return)]
pub mod decode_r8_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod r1024_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod r1024_layer_schedule;
#[allow(clippy::let_and_return)]
pub mod r1024_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod r2048_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod r2048_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod r256_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod r256_layer_schedule;
#[allow(clippy::let_and_return)]
pub mod r256_tail_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode128_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode128_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode256_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode32_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode32_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode64_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode64_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode8_fused_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_decode8_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_r1024_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_r2048_schedule;
#[allow(clippy::let_and_return)]
pub mod step_40l_r256_schedule;

axes![
    DecodeRows32Axis = 32,
    DecodeRows64Axis = 64,
    DecodeRows128Axis = 128,
    DecodeRows256Axis = 256,
    ShardRows = 128,
    ShardRows1k = 512,
    ShardRows2k = 1024,
    LocalKvHeads = 4,
    LocalKvWidth = 1024,
    LocalQkvWidth = 3072,
    LocalIntermediate = 7168,
    SplitUnit = 1024,
    AttnWindows = 20,
    AttnWindows1k = 16
];

pub type Placement = Parallel<2>;
pub type Chips = m![{ Symbol<Shard<2>> }];
pub type Fp8Linear<In, Out> = Linear<In, Out, Chips, GroupedFp8<In, Out, Chips>>;
pub type DpFp8Linear<In, Out> = C0Dp<Fp8Linear<In, Out>>;
pub type DpBlocksFp8Linear<In, Out> = C0DpBlocks<Fp8Linear<In, Out>>;
pub type Gather = AllGather<Placement>;
pub type LocalQueries = QueryWidth<2048>;

pub type LayerRowAxis = Pieces<ShardRows, 2>;
pub type LayerRowAxis1k = Pieces<ShardRows1k, 2>;
pub type ShardLayerRows = HbmTensor<bf16, Chips, m![ShardRows, Hidden]>;
pub type ShardLayerRows1k = HbmTensor<bf16, Chips, m![ShardRows1k, Hidden]>;
pub type ShardQuantRows = QuantizedRows<ShardRows, Hidden, 64, Chips>;
pub type ShardQuantRows1k = QuantizedRows<ShardRows1k, Hidden, 64, Chips>;
pub type KvRows = HbmTensor<bf16, Chips, m![LayerRowAxis, LocalKvWidth]>;
pub type KvRows1k = HbmTensor<bf16, Chips, m![LayerRowAxis1k, LocalKvWidth]>;
pub type AttnRotation = Rotation<Head, Chips, LayerRowAxis>;
pub type AttnRotation1k = Rotation<Head, Chips, LayerRowAxis1k>;
pub type AttnBlocks = Blocks<LocalKvHeads, Head, f8e4m3, Chips>;
pub type DecodeItems =
    Items<LocalKvHeads, QueryGroups<4>, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
pub type AttnPages = DecodeItems;
pub type AttnPages1k = CausalChunkPages<AttnWindows1k, Chips>;
pub type DecodeRows8 = HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, Hidden]>;
pub type DecodeKv8 =
    HbmTensor<bf16, Chips, m![{ Symbol<crate::tensor::axis::Eight> }, LocalKvWidth]>;
pub type DecodePages8 =
    Items<LocalKvHeads, QueryGroups<4>, Head, Waves<16>, Chips, WideTime64, f8e4m3>;
pub type DecodeRows32 = HbmTensor<bf16, Chips, m![DecodeRows32Axis, Hidden]>;
pub type DecodeKv32 = HbmTensor<bf16, Chips, m![DecodeRows32Axis, LocalKvWidth]>;
pub type DecodePages32 = DecodeItems;
pub type DecodeRows64 = HbmTensor<bf16, Chips, m![DecodeRows64Axis, Hidden]>;
pub type DecodeKv64 = HbmTensor<bf16, Chips, m![DecodeRows64Axis, LocalKvWidth]>;
pub type DecodePages64 = DecodeItems;
pub type DecodeRows128 = HbmTensor<bf16, Chips, m![DecodeRows128Axis, Hidden]>;
pub type DecodeKv128 = HbmTensor<bf16, Chips, m![DecodeRows128Axis, LocalKvWidth]>;
pub type DecodePages128 = DecodeItems;
pub type DecodeRows256 = HbmTensor<bf16, Chips, m![DecodeRows256Axis, Hidden]>;
pub type DecodeKv256 = HbmTensor<bf16, Chips, m![DecodeRows256Axis, LocalKvWidth]>;
pub type DecodePages256 = DecodeItems;

pub type OutScatterNorm = LinearScatterNorm<
    Fp8Linear<LocalQueries, Hidden>,
    Placement,
    Hidden,
    NORM_EPSILON,
    64,
    Chips,
    HbmTensor<bf16, Chips, m![Hidden]>,
    LocalRemote,
>;
pub type DownScatter =
    LinearScatter<Fp8Linear<LocalIntermediate, Hidden>, Placement, LocalRemoteQuarters>;
pub type DownScatterNorm = LinearScatterNorm<
    Fp8Linear<LocalIntermediate, Hidden>,
    Placement,
    Hidden,
    NORM_EPSILON,
    64,
    Chips,
    HbmTensor<bf16, Chips, m![Hidden]>,
    LocalRemoteQuarters,
>;
pub type GatherQkv = GatherLinear<Fp8Linear<Hidden, LocalQkvWidth>, Placement>;
pub type GatherGateUp = GatherLinear<Dm<Fp8Linear<Hidden, GateUp<LocalIntermediate>>>, Placement>;
pub type NemoRotary = ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>;
pub type NemoAttend = CausalChunkAttend<LocalKvHeads, QueryGroups<4>, Head, SCORE_SCALE>;
pub type NemoItemsAttend = PagedItems<LocalKvHeads, QueryGroups<4>, Head, SCORE_SCALE>;

#[derive(DeviceSend)]
pub struct NemoLayer256 {
    pub attn_norm: Quantized<RmsNorm<Hidden, NORM_EPSILON, Chips>, 64>,
    pub attn_gather: Gather,
    pub qkv_proj: Fp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoItemsAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

#[derive(DeviceSend)]
pub struct NemoFusedLayer256 {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoItemsAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoFusedLayer256
{
    type Output = ShardQuantRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages, shape): (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a DecodeShape,
        ),
    ) -> ShardQuantRows {
        r256_fused_schedule::nemo_r256_fused_step(
            device,
            self,
            &mut (),
            x,
            rotation,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailLayer256 {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoItemsAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoTailLayer256
{
    type Output = ShardLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages, shape): (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a DecodeShape,
        ),
    ) -> ShardLayerRows {
        r256_tail_schedule::nemo_r256_tail_step(
            device,
            self,
            &mut (),
            x,
            rotation,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40L256 {
    pub entry_norm: Quantized<RmsNorm<Hidden, NORM_EPSILON, Chips>, 64>,
    pub read_pages: ReadItemsShape,
    pub layer: NemoFusedLayer256,
    pub tail: NemoTailLayer256,
}

#[derive(DeviceSend)]
pub struct NemoLayer1k {
    pub attn_norm: Quantized<RmsNorm<Hidden, NORM_EPSILON, Chips>, 64>,
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

#[derive(DeviceSend)]
pub struct NemoFusedLayer1k {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
        Env,
        &mut (),
    > for NemoFusedLayer1k
{
    type Output = ShardQuantRows1k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages): (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardQuantRows1k {
        r1024_fused_schedule::nemo_r1024_fused_step(
            device,
            self,
            &mut (),
            x,
            rotation,
            cache,
            pages,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailLayer1k {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
        Env,
        &mut (),
    > for NemoTailLayer1k
{
    type Output = ShardLayerRows1k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages): (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardLayerRows1k {
        r1024_tail_schedule::nemo_r1024_tail_step(device, self, &mut (), x, rotation, cache, pages)
            .0
    }
}

#[derive(DeviceSend)]
pub struct Step40L1k {
    pub entry_norm: Quantized<RmsNorm<Hidden, NORM_EPSILON, Chips>, 64>,
    pub layer: NemoFusedLayer1k,
    pub tail: NemoTailLayer1k,
}

#[derive(DeviceSend)]
pub struct NemoDecodeLayer32 {
    pub attn_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce: AllReduce<Placement>,
    pub mlp_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy> Module<(&'a DecodeRows32, &'a AttnBlocks, &'a DecodePages32), Env, &mut ()>
    for NemoDecodeLayer32
{
    type Output = DecodeRows32;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages): (&'a DecodeRows32, &'a AttnBlocks, &'a DecodePages32),
    ) -> DecodeRows32 {
        decode_r32_schedule::nemo_decode_r32_step(device, self, &mut (), x, cache, pages).0
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a SmallRows,
        ),
        Env,
        &mut (),
    > for NemoDecodeLayer32
{
    type Output = DecodeRows8;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, small): (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a SmallRows,
        ),
    ) -> DecodeRows8 {
        decode_r8_schedule::nemo_decode_r8_step(device, self, &mut (), x, cache, pages, small).0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode32 {
    pub layer: NemoDecodeLayer32,
}

#[derive(DeviceSend)]
pub struct NemoDecodeLayer64 {
    pub attn_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce: AllReduce<Placement>,
    pub mlp_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy> Module<(&'a DecodeRows64, &'a AttnBlocks, &'a DecodePages64), Env, &mut ()>
    for NemoDecodeLayer64
{
    type Output = DecodeRows64;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages): (&'a DecodeRows64, &'a AttnBlocks, &'a DecodePages64),
    ) -> DecodeRows64 {
        decode_r64_schedule::nemo_decode_r64_step(device, self, &mut (), x, cache, pages).0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode64 {
    pub layer: NemoDecodeLayer64,
}

#[derive(DeviceSend)]
pub struct NemoDecodeLayer128 {
    pub attn_norm: TiledRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub qkv_proj: DpBlocksFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpBlocksFp8Linear<LocalQueries, Hidden>,
    pub o_reduce: AllReduce<Placement>,
    pub mlp_norm: TiledRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpBlocksFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SwiGlu,
    pub down_proj: DpBlocksFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy> Module<(&'a DecodeRows128, &'a AttnBlocks, &'a DecodePages128), Env, &mut ()>
    for NemoDecodeLayer128
{
    type Output = DecodeRows128;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages): (&'a DecodeRows128, &'a AttnBlocks, &'a DecodePages128),
    ) -> DecodeRows128 {
        decode_r128_schedule::nemo_decode_r128_step(device, self, &mut (), x, cache, pages).0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode128 {
    pub layer: NemoDecodeLayer128,
}

#[derive(DeviceSend)]
pub struct NemoDecodeLayer256 {
    pub attn_norm: TiledRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub qkv_proj: DpBlocksFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpBlocksFp8Linear<LocalQueries, Hidden>,
    pub o_reduce: AllReduce<Placement>,
    pub mlp_norm: TiledRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpBlocksFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SwiGlu,
    pub down_proj: DpBlocksFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy> Module<(&'a DecodeRows256, &'a AttnBlocks, &'a DecodePages256), Env, &mut ()>
    for NemoDecodeLayer256
{
    type Output = DecodeRows256;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages): (&'a DecodeRows256, &'a AttnBlocks, &'a DecodePages256),
    ) -> DecodeRows256 {
        decode_r256_schedule::nemo_decode_r256_step(device, self, &mut (), x, cache, pages).0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode256 {
    pub layer: NemoDecodeLayer256,
}

#[derive(DeviceSend)]
pub struct NemoFusedDecodeLayer8 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages8,
            &'a DecodeShape,
            &'a SmallRows,
        ),
        Env,
        &mut (),
    > for NemoFusedDecodeLayer8
{
    type Output = DecodeRows8;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape, small): (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages8,
            &'a DecodeShape,
            &'a SmallRows,
        ),
    ) -> DecodeRows8 {
        decode_r8_fused_schedule::nemo_decode_r8_fused_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
            small,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailDecodeLayer8 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages8,
            &'a DecodeShape,
            &'a SmallRows,
        ),
        Env,
        &mut (),
    > for NemoTailDecodeLayer8
{
    type Output = DecodeRows8;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape, small): (
            &'a DecodeRows8,
            &'a AttnBlocks,
            &'a DecodePages8,
            &'a DecodeShape,
            &'a SmallRows,
        ),
    ) -> DecodeRows8 {
        decode_r8_tail_schedule::nemo_decode_r8_tail_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
            small,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode8 {
    pub read_pages: ReadItemsShape,
    pub entry_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub layer: NemoFusedDecodeLayer8,
    pub tail: NemoTailDecodeLayer8,
}

#[derive(DeviceSend)]
pub struct NemoFusedDecodeLayer32 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows32,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoFusedDecodeLayer32
{
    type Output = DecodeRows32;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows32,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a DecodeShape,
        ),
    ) -> DecodeRows32 {
        decode_r32_fused_schedule::nemo_decode_r32_fused_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailDecodeLayer32 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows32,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoTailDecodeLayer32
{
    type Output = DecodeRows32;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows32,
            &'a AttnBlocks,
            &'a DecodePages32,
            &'a DecodeShape,
        ),
    ) -> DecodeRows32 {
        decode_r32_tail_schedule::nemo_decode_r32_tail_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode32Fused {
    pub read_pages: ReadItemsShape,
    pub entry_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub layer: NemoFusedDecodeLayer32,
    pub tail: NemoTailDecodeLayer32,
}

#[derive(DeviceSend)]
pub struct NemoFusedDecodeLayer64 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows64,
            &'a AttnBlocks,
            &'a DecodePages64,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoFusedDecodeLayer64
{
    type Output = DecodeRows64;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows64,
            &'a AttnBlocks,
            &'a DecodePages64,
            &'a DecodeShape,
        ),
    ) -> DecodeRows64 {
        decode_r64_fused_schedule::nemo_decode_r64_fused_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailDecodeLayer64 {
    pub qkv_proj: DpFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows64,
            &'a AttnBlocks,
            &'a DecodePages64,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoTailDecodeLayer64
{
    type Output = DecodeRows64;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows64,
            &'a AttnBlocks,
            &'a DecodePages64,
            &'a DecodeShape,
        ),
    ) -> DecodeRows64 {
        decode_r64_tail_schedule::nemo_decode_r64_tail_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode64Fused {
    pub read_pages: ReadItemsShape,
    pub entry_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub layer: NemoFusedDecodeLayer64,
    pub tail: NemoTailDecodeLayer64,
}

#[derive(DeviceSend)]
pub struct NemoFusedDecodeLayer128 {
    pub qkv_proj: DpBlocksFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpBlocksFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpBlocksFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpBlocksFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows128,
            &'a AttnBlocks,
            &'a DecodePages128,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoFusedDecodeLayer128
{
    type Output = DecodeRows128;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows128,
            &'a AttnBlocks,
            &'a DecodePages128,
            &'a DecodeShape,
        ),
    ) -> DecodeRows128 {
        decode_r128_fused_schedule::nemo_decode_r128_fused_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailDecodeLayer128 {
    pub qkv_proj: DpBlocksFp8Linear<Hidden, LocalQkvWidth>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub extract_q: ExtractUnits<LocalQueries, SplitUnit, 0, 2>,
    pub attend: NemoItemsAttend,
    pub o_proj: DpBlocksFp8Linear<LocalQueries, Hidden>,
    pub o_reduce_norm: AllReduceSmallNorm<Placement, Hidden, NORM_EPSILON, Chips>,
    pub gate_up: DpBlocksFp8Linear<Hidden, GateUp<LocalIntermediate>>,
    pub swiglu: SmallSwiGlu,
    pub down_proj: DpBlocksFp8Linear<LocalIntermediate, Hidden>,
    pub down_reduce: AllReduce<Placement>,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a DecodeRows128,
            &'a AttnBlocks,
            &'a DecodePages128,
            &'a DecodeShape,
        ),
        Env,
        &mut (),
    > for NemoTailDecodeLayer128
{
    type Output = DecodeRows128;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, cache, pages, shape): (
            &'a DecodeRows128,
            &'a AttnBlocks,
            &'a DecodePages128,
            &'a DecodeShape,
        ),
    ) -> DecodeRows128 {
        decode_r128_tail_schedule::nemo_decode_r128_tail_step(
            device,
            self,
            &mut (),
            x,
            cache,
            pages,
            shape,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40LDecode128Fused {
    pub read_pages: ReadItemsShape,
    pub entry_norm: SmallRmsNorm<Hidden, NORM_EPSILON, Chips>,
    pub layer: NemoFusedDecodeLayer128,
    pub tail: NemoTailDecodeLayer128,
}

pub type LayerRowAxis2k = Pieces<ShardRows2k, 2>;
pub type ShardLayerRows2k = HbmTensor<bf16, Chips, m![ShardRows2k, Hidden]>;
pub type ShardQuantRows2k = QuantizedRows<ShardRows2k, Hidden, 64, Chips>;
pub type KvRows2k = HbmTensor<bf16, Chips, m![LayerRowAxis2k, LocalKvWidth]>;
pub type AttnRotation2k = Rotation<Head, Chips, LayerRowAxis2k>;

#[derive(DeviceSend)]
pub struct NemoFusedLayer2k {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows2k,
            &'a AttnRotation2k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
        Env,
        &mut (),
    > for NemoFusedLayer2k
{
    type Output = ShardQuantRows2k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages): (
            &'a ShardQuantRows2k,
            &'a AttnRotation2k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardQuantRows2k {
        r2048_fused_schedule::nemo_r2048_fused_step(
            device,
            self,
            &mut (),
            x,
            rotation,
            cache,
            pages,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct NemoTailLayer2k {
    pub qkv_proj: GatherQkv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 2, 1>,
    pub rotary: NemoRotary,
    pub attend: NemoAttend,
    pub quant_o: QuantizeRows<16>,
    pub o_scatter_norm: OutScatterNorm,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a ShardQuantRows2k,
            &'a AttnRotation2k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
        Env,
        &mut (),
    > for NemoTailLayer2k
{
    type Output = ShardLayerRows2k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (x, rotation, cache, pages): (
            &'a ShardQuantRows2k,
            &'a AttnRotation2k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardLayerRows2k {
        r2048_tail_schedule::nemo_r2048_tail_step(device, self, &mut (), x, rotation, cache, pages)
            .0
    }
}

#[derive(DeviceSend)]
pub struct Step40L2k {
    pub entry_norm: Quantized<RmsNorm<Hidden, NORM_EPSILON, Chips>, 64>,
    pub layer: NemoFusedLayer2k,
    pub tail: NemoTailLayer2k,
}
