//! Full-attention (`10/40L`) and gated-delta (`30/40L`) 2-chip hybrid MoE layer wiring over
//! generic leaves and verbatim Wave 12 scheduler-emitted schedules (`R = 256` and `R = 512`).

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{
    Chips, EPSILON, Experts, Fp8Linear, Head, Hidden, LayerRows, LocalIntermediate, LocalKeyHeads,
    MoeWave, Placement, Q36Routed, Q36Router, Reduce, RoutedExperts, Scatter, Selected,
    ShardLayerRows, ShardRows, attn_moe_fused_r512_schedule, attn_moe_fused_schedule,
    attn_moe_r512_schedule, attn_moe_schedule, attn_moe_small_schedule,
    full_step_40l_r512_schedule, full_step_40l_schedule, gdn_moe_fused_r512_schedule,
    gdn_moe_fused_schedule, gdn_moe_r512_schedule, gdn_moe_schedule, gdn_moe_small_schedule,
    layer_schedule, moe_schedule, step_40l_r512_schedule, step_40l_schedule,
};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::attention::gqa::{Pages, Windowed};
use crate::ops::collective::{
    AllGather, GatherLinear, GatherLinearPair, LinearScatter, LinearScatterNorm, LinearScatterRms,
    Pieces,
};
use crate::ops::convolution::causal::{CausalConv1d, ConvState};
use crate::ops::linear::grouped_moe::{StackedSwiGlu, WithResidual};
use crate::ops::linear::rows::{DequantizeRows, KChunk, QuantizedRows};
use crate::ops::linear::{ColumnSlice, Linear, Quantized, RowSelectedLmHead};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::SwiGlu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::gated::SigmoidMul;
use crate::ops::recurrent::gated_delta::{ChunkWy, GdnGates, GdnState};
use crate::ops::reduction::ArgmaxSampler;
use crate::ops::rotary::{Rotary, Rotation};
use crate::ops::routing::{SoftmaxTopKRouter, UNIT_SCALE};
use crate::ops::swiglu::GateUp;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Small;
use crate::tensor::scalar::Value;

axes![
    LocalKvHeads = 1,
    LocalKvWidth = 512,
    AttnQGate = 4096,
    AttnWindows = 16,
    LocalValWidth = 2048,
    LocalQkvzWidth = 6144,
    DeltaGroups = 2,
    DeltaKeyHead = 128,
    DeltaValHead = 128,
    DeltaChunks = 4,
    DeltaChunks512 = 8,
    DeltaChunkLen = 64,
    ShardRows512 = 256,
    MoeWave512 = 16,
    SmallRows = 64,
    ConvTaps = 4,
    SelectedRows = 32,
    LocalVocabulary = 131072
];

pub type Gather = AllGather<Placement>;
pub type LocalQueries = QueryWidth<2048>;
pub type LayerRowAxis = Pieces<ShardRows, 2>;
pub type LayerRowAxis512 = Pieces<ShardRows512, 2>;
pub type ShardLayerRows512 = HbmTensor<bf16, Chips, m![ShardRows512, Hidden]>;
pub type SmallLayerRows = Small<HbmTensor<bf16, Chips, m![SmallRows, Hidden]>>;
pub type SmallKvRows = Small<HbmTensor<bf16, Chips, m![SmallRows, LocalKvWidth]>>;
pub type GdnConv = CausalConv1d<ConvTaps, LocalQkvzWidth, Chips>;
pub type GdnConvState = ConvState<ConvTaps, LocalQkvzWidth, Chips>;
pub type GdnFullState = (GdnLayerState, GdnConvState);
pub type SelectedOffsets = HbmTensor<i32, Chips, m![SelectedRows]>;
pub type SelectedTokens = HbmTensor<i32, Chips, m![SelectedRows, 1 # 4]>;
pub type QuantizedShardRows = QuantizedRows<ShardRows, Hidden, 16, Chips>;
pub type QuantizedShardRows512 = QuantizedRows<ShardRows512, Hidden, 16, Chips>;
pub type QuantizedShardCodes = HbmTensor<
    f8e4m3,
    Chips,
    m![
        ShardRows / 128,
        Hidden / ({ Symbol<KChunk<Hidden, 16>> }),
        ShardRows % 128,
        Hidden % ({ Symbol<KChunk<Hidden, 16>> })
    ],
>;
pub type QuantizedShardScales = HbmTensor<f32, Chips, m![ShardRows]>;
pub type QuantizedShardCodes512 = HbmTensor<
    f8e4m3,
    Chips,
    m![
        ShardRows512 / 128,
        Hidden / ({ Symbol<KChunk<Hidden, 16>> }),
        ShardRows512 % 128,
        Hidden % ({ Symbol<KChunk<Hidden, 16>> })
    ],
>;
pub type QuantizedShardScales512 = HbmTensor<f32, Chips, m![ShardRows512]>;
pub type KvRows = HbmTensor<bf16, Chips, m![LayerRowAxis, LocalKvWidth]>;
pub type KvRows512 = HbmTensor<bf16, Chips, m![LayerRowAxis512, LocalKvWidth]>;
pub type AttnRotation = Rotation<Head, Chips, LayerRowAxis>;
pub type AttnRotation512 = Rotation<Head, Chips, LayerRowAxis512>;
pub type AttnBlocks = Blocks<LocalKvHeads, Head, bf16, Chips>;
pub type AttnPages = Pages<LayerRowAxis, AttnWindows, Chips>;
pub type AttnPages512 = Pages<LayerRowAxis512, AttnWindows, Chips>;
pub type GdnLayerState = GdnState<LocalKeyHeads, DeltaGroups, DeltaKeyHead, DeltaValHead, Chips>;
pub type GdnLayerGates = GdnGates<DeltaChunks, LocalKeyHeads, DeltaGroups, Chips>;
pub type GdnLayerGates512 = GdnGates<DeltaChunks512, LocalKeyHeads, DeltaGroups, Chips>;
pub type Q36Routed512 =
    StackedSwiGlu<LayerRowAxis512, Hidden, LocalIntermediate, Experts, Selected, MoeWave512, Chips>;
pub type Q36LogitRouter = SoftmaxTopKRouter<Experts, Selected, Hidden, Chips, true, UNIT_SCALE, ()>;
pub type MlpPrep = GatherLinearPair<
    Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    Linear<Hidden, Experts, Chips>,
    Placement,
>;

pub const ATTN_SCALE: usize = geometry::scale(Head::SIZE);

#[derive(DeviceSend)]
pub struct NpuLayer {
    pub norm1: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: Fp8Linear<Hidden, QueryWidth<2048>>,
    pub o_proj: Fp8Linear<QueryWidth<2048>, Hidden>,
    pub reduce: Reduce,
    pub norm2: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub scatter: Scatter,
}

#[device(chip = 2)]
pub fn q36_layer(device: &mut Device, layer: &NpuLayer, input: &LayerRows) -> ShardLayerRows {
    layer_schedule::layer_step(device, layer, &mut (), input)
}

#[derive(DeviceSend)]
pub struct NpuMoeLayer {
    pub norm1: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: Fp8Linear<Hidden, QueryWidth<2048>>,
    pub o_proj: Fp8Linear<QueryWidth<2048>, Hidden>,
    pub reduce: Reduce,
    pub norm2: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q36Router, Q36Routed>,
    pub add: Add,
    pub scatter: Scatter,
}

#[device(chip = 2)]
pub fn q36_moe_layer(
    device: &mut Device,
    layer: &NpuMoeLayer,
    input: &LayerRows,
) -> ShardLayerRows {
    moe_schedule::moe_step(device, layer, &mut (), input)
}

#[derive(DeviceSend)]
pub struct GdnMoeLayer {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub qkvz_proj: GatherLinear<Fp8Linear<Hidden, LocalQkvzWidth>, Placement>,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks,
        DeltaChunkLen,
        LocalValWidth,
        2,
    >,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalValWidth, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter:
        LinearScatter<WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed>>, Placement>,
}

#[device(chip = 2)]
pub fn q36_gdn_moe_layer(
    device: &mut Device,
    layer: &GdnMoeLayer,
    state: &mut GdnLayerState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
) -> ShardLayerRows {
    let _ = MoeWave::SIZE;
    gdn_moe_schedule::gdn_moe_step(device, layer, state, input, gates)
}

#[derive(DeviceSend)]
pub struct AttnMoeLayer {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub attn_gather: Gather,
    pub q_gate: Fp8Linear<Hidden, AttnQGate>,
    pub kv_proj: Fp8Linear<Hidden, LocalKvWidth>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 2048, 2>,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalQueries, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter:
        LinearScatter<WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed>>, Placement>,
}

#[device(chip = 2)]
pub fn q36_attn_moe_layer(
    device: &mut Device,
    layer: &AttnMoeLayer,
    input: &ShardLayerRows,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
) -> (ShardLayerRows, KvRows) {
    attn_moe_schedule::attn_moe_step(device, layer, &mut (), input, rotation, cache, pages)
}

#[derive(DeviceSend)]
pub struct GdnMoeLayer512 {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub qkvz_proj: GatherLinear<Fp8Linear<Hidden, LocalQkvzWidth>, Placement>,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks512,
        DeltaChunkLen,
        LocalValWidth,
        2,
    >,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalValWidth, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter:
        LinearScatter<WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed512>>, Placement>,
}

#[device(chip = 2)]
pub fn q36_gdn_moe_layer_r512(
    device: &mut Device,
    layer: &GdnMoeLayer512,
    state: &mut GdnLayerState,
    input: &ShardLayerRows512,
    gates: &GdnLayerGates512,
) -> ShardLayerRows512 {
    gdn_moe_r512_schedule::gdn_moe_step_r512(device, layer, state, input, gates)
}

#[derive(DeviceSend)]
pub struct AttnMoeLayer512 {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub attn_gather: Gather,
    pub q_gate: Fp8Linear<Hidden, AttnQGate>,
    pub kv_proj: Fp8Linear<Hidden, LocalKvWidth>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 2048, 2>,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalQueries, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter:
        LinearScatter<WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed512>>, Placement>,
}

#[device(chip = 2)]
pub fn q36_attn_moe_layer_r512(
    device: &mut Device,
    layer: &AttnMoeLayer512,
    input: &ShardLayerRows512,
    rotation: &AttnRotation512,
    cache: &AttnBlocks,
    pages: &AttnPages512,
) -> (ShardLayerRows512, KvRows512) {
    attn_moe_r512_schedule::attn_moe_step_r512(
        device,
        layer,
        &mut (),
        input,
        rotation,
        cache,
        pages,
    )
}

#[derive(DeviceSend)]
pub struct GdnMoeFused {
    pub qkvz_proj: GatherLinear<Fp8Linear<Hidden, LocalQkvzWidth>, Placement>,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks,
        DeltaChunkLen,
        LocalValWidth,
        2,
    >,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalValWidth, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter_norm: LinearScatterNorm<
        WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed>>,
        Placement,
        Hidden,
        EPSILON,
        16,
        Chips,
    >,
}

impl<'a, Env: Copy>
    Module<(&'a QuantizedShardRows, &'a GdnLayerGates, &'a Value<Chips>), Env, &mut GdnFullState>
    for GdnMoeFused
{
    type Output = QuantizedShardRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates, live_rows): (&'a QuantizedShardRows, &'a GdnLayerGates, &'a Value<Chips>),
    ) -> QuantizedShardRows {
        gdn_moe_fused_schedule::gdn_moe_fused_step(device, self, state, input, gates, live_rows)
    }
}

impl<'a, Env: Copy>
    Module<(&'a SmallLayerRows, &'a GdnLayerGates, &'a Value<Chips>), Env, &mut GdnFullState>
    for GdnMoeFused
{
    type Output = SmallLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates, live_rows): (&'a SmallLayerRows, &'a GdnLayerGates, &'a Value<Chips>),
    ) -> SmallLayerRows {
        gdn_moe_small_schedule::gdn_moe_small_step(device, self, state, input, gates, live_rows)
    }
}

#[derive(DeviceSend)]
pub struct AttnMoeFused {
    pub attn_gather: Gather,
    pub q_gate: Fp8Linear<Hidden, AttnQGate>,
    pub kv_proj: Fp8Linear<Hidden, LocalKvWidth>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 2048, 2>,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalQueries, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter_norm: LinearScatterNorm<
        WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed>>,
        Placement,
        Hidden,
        EPSILON,
        16,
        Chips,
    >,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a QuantizedShardRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for AttnMoeFused
{
    type Output = QuantizedShardRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages, live_rows): (
            &'a QuantizedShardRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a Value<Chips>,
        ),
    ) -> QuantizedShardRows {
        attn_moe_fused_schedule::attn_moe_fused_step(
            device,
            self,
            &mut (),
            input,
            rotation,
            cache,
            pages,
            live_rows,
        )
        .0
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for AttnMoeFused
{
    type Output = SmallLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages, live_rows): (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
            &'a Value<Chips>,
        ),
    ) -> SmallLayerRows {
        attn_moe_small_schedule::attn_moe_small_step(
            device,
            self,
            &mut (),
            input,
            rotation,
            cache,
            pages,
            live_rows,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40L {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub gdn: GdnMoeFused,
    pub attn: AttnMoeFused,
    pub dequant: DequantizeRows,
}

#[device(chip = 2)]
pub fn q36_step_40l(
    device: &mut Device,
    model: &Step40L,
    state: &mut GdnFullState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
    live_rows: &Value<Chips>,
) -> ShardLayerRows {
    step_40l_schedule::step_40l(
        device, model, state, input, gates, rotation, cache, pages, live_rows,
    )
}

#[derive(DeviceSend)]
pub struct FullStep40L {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub gdn: GdnMoeFused,
    pub attn: AttnMoeFused,
    pub dequant: DequantizeRows,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub final_gather: Gather,
    pub lm_head: RowSelectedLmHead<Fp8Linear<Hidden, LocalVocabulary>>,
    pub sampler: ArgmaxSampler<LocalVocabulary, Chips>,
}

#[device(chip = 2)]
pub fn q36_full_step_40l(
    device: &mut Device,
    model: &FullStep40L,
    state: &mut GdnFullState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
    live_rows: &Value<Chips>,
    select_offsets: &SelectedOffsets,
) -> SelectedTokens {
    full_step_40l_schedule::full_step_40l(
        device,
        model,
        state,
        input,
        gates,
        rotation,
        cache,
        pages,
        live_rows,
        select_offsets,
    )
}

#[derive(DeviceSend)]
pub struct GdnMoeFused512 {
    pub qkvz_proj: GatherLinear<Fp8Linear<Hidden, LocalQkvzWidth>, Placement>,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks512,
        DeltaChunkLen,
        LocalValWidth,
        2,
    >,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalValWidth, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter_norm: LinearScatterNorm<
        WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed512>>,
        Placement,
        Hidden,
        EPSILON,
        16,
        Chips,
    >,
}

impl<'a, Env: Copy>
    Module<(&'a QuantizedShardRows512, &'a GdnLayerGates512), Env, &mut GdnFullState>
    for GdnMoeFused512
{
    type Output = QuantizedShardRows512;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates): (&'a QuantizedShardRows512, &'a GdnLayerGates512),
    ) -> QuantizedShardRows512 {
        gdn_moe_fused_r512_schedule::gdn_moe_fused_step_r512(device, self, state, input, gates)
    }
}

#[derive(DeviceSend)]
pub struct AttnMoeFused512 {
    pub attn_gather: Gather,
    pub q_gate: Fp8Linear<Hidden, AttnQGate>,
    pub kv_proj: Fp8Linear<Hidden, LocalKvWidth>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 2>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 2048, 2>,
    pub out_scatter_norm:
        LinearScatterRms<Fp8Linear<LocalQueries, Hidden>, Placement, Hidden, EPSILON, Chips>,
    pub mlp_prep: MlpPrep,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe_scatter_norm: LinearScatterNorm<
        WithResidual<RoutedExperts<Q36LogitRouter, Q36Routed512>>,
        Placement,
        Hidden,
        EPSILON,
        16,
        Chips,
    >,
}

impl<'a, Env: Copy>
    Module<
        (
            &'a QuantizedShardRows512,
            &'a AttnRotation512,
            &'a AttnBlocks,
            &'a AttnPages512,
        ),
        Env,
        &mut (),
    > for AttnMoeFused512
{
    type Output = QuantizedShardRows512;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a QuantizedShardRows512,
            &'a AttnRotation512,
            &'a AttnBlocks,
            &'a AttnPages512,
        ),
    ) -> QuantizedShardRows512 {
        attn_moe_fused_r512_schedule::attn_moe_fused_step_r512(
            device,
            self,
            &mut (),
            input,
            rotation,
            cache,
            pages,
        )
        .0
    }
}

#[derive(DeviceSend)]
pub struct Step40L512 {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub gdn: GdnMoeFused512,
    pub attn: AttnMoeFused512,
    pub dequant: DequantizeRows,
}

#[device(chip = 2)]
pub fn q36_step_40l_r512(
    device: &mut Device,
    model: &Step40L512,
    state: &mut GdnFullState,
    input: &ShardLayerRows512,
    gates: &GdnLayerGates512,
    rotation: &AttnRotation512,
    cache: &AttnBlocks,
    pages: &AttnPages512,
) -> ShardLayerRows512 {
    step_40l_r512_schedule::step_40l_r512(
        device, model, state, input, gates, rotation, cache, pages,
    )
}

#[derive(DeviceSend)]
pub struct FullStep40L512 {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub gdn: GdnMoeFused512,
    pub attn: AttnMoeFused512,
    pub dequant: DequantizeRows,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub final_gather: Gather,
    pub lm_head: RowSelectedLmHead<Fp8Linear<Hidden, LocalVocabulary>>,
    pub sampler: ArgmaxSampler<LocalVocabulary, Chips>,
}

#[device(chip = 2)]
pub fn q36_full_step_40l_r512(
    device: &mut Device,
    model: &FullStep40L512,
    state: &mut GdnFullState,
    input: &ShardLayerRows512,
    gates: &GdnLayerGates512,
    rotation: &AttnRotation512,
    cache: &AttnBlocks,
    pages: &AttnPages512,
    select_offsets: &SelectedOffsets,
) -> SelectedTokens {
    full_step_40l_r512_schedule::full_step_40l_r512(
        device,
        model,
        state,
        input,
        gates,
        rotation,
        cache,
        pages,
        select_offsets,
    )
}
