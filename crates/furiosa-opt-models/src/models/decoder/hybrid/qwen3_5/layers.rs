//! Full-attention and gated-delta 2-chip layer wiring over generic leaves and verbatim
//! scheduler-emitted schedules for Qwen3.5 Dense 27B (`R = 256` and `R = 1024`).

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{
    Chips, EPSILON, Fp8Linear, Gather, Head, Hidden, LocalIntermediate, LocalKeyHeads, Placement,
    ShardLayerRows, ShardRows, attn_fused_r1024_schedule, attn_fused_schedule, attn_r1024_schedule,
    attn_schedule, attn_small_schedule, attn_tail_r1024_schedule, attn_tail_schedule,
    attn_tail_small_schedule, full_step_64l_r1024_schedule, full_step_64l_schedule,
    gdn_fused_r1024_schedule, gdn_fused_schedule, gdn_r1024_schedule, gdn_schedule,
    gdn_small_schedule, step_64l_r1024_schedule, step_64l_schedule,
};
use crate::ops::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::attention::gqa::{Pages, Windowed};
use crate::ops::collective::{GatherLinear, LinearScatter, LinearScatterNorm, LocalRemote, Pieces};
use crate::ops::convolution::causal::{CausalConv1d, ConvState};
use crate::ops::linear::{
    ColumnSlice, DequantizeRows, ExtractUnits, QuantizeRows, Quantized, QuantizedRows,
    RowSelectedLmHead,
};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::{SwiGlu, gated::SigmoidMul};
use crate::ops::recurrent::gated_delta::{ChunkWy, GdnGates, GdnState};
use crate::ops::reduction::ArgmaxSampler;
use crate::ops::rotary::{Rotary, Rotation};
use crate::ops::swiglu::GateUp;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Small;
use crate::tensor::memory::Dm;
use crate::tensor::scalar::Value;

axes![
    LocalKvHeads = 2,
    LocalKvWidth = 1024,
    AttnQkvGate = 7168,
    SplitUnit = 1024,
    AttnWindows = 64,
    AttnWindows1k = 4,
    LocalKeyWidth = 1024,
    LocalValWidth = 3072,
    LocalQkvzWidth = 8192,
    DeltaGroups = 3,
    DeltaKeyHead = 128,
    DeltaValHead = 128,
    DeltaChunks = 4,
    DeltaChunks1k = 16,
    DeltaChunkLen = 64,
    ShardRows1k = 512,
    SmallRows = 8,
    ConvTaps = 4,
    SelectedRows = 32,
    LocalVocabulary = 124928
];

pub type SmallLayerRows = Small<HbmTensor<bf16, Chips, m![SmallRows, Hidden]>>;
pub type GdnConv = CausalConv1d<ConvTaps, LocalQkvzWidth, Chips>;
pub type GdnConvState = ConvState<ConvTaps, LocalQkvzWidth, Chips>;
pub type GdnFullState = (GdnLayerState, GdnConvState);
pub type SelectedOffsets = HbmTensor<i32, Chips, m![SelectedRows]>;
pub type SelectedTokens = HbmTensor<i32, Chips, m![SelectedRows, 1 # 4]>;

pub type LocalQueries = QueryWidth<3072>;
pub type LayerRowAxis = Pieces<ShardRows, 2>;
pub type LayerRowAxis1k = Pieces<ShardRows1k, 2>;
pub type ShardLayerRows1k = HbmTensor<bf16, Chips, m![ShardRows1k, Hidden]>;
pub type ShardQuantRows = QuantizedRows<ShardRows, Hidden, 64, Chips>;
pub type ShardQuantRows1k = QuantizedRows<ShardRows1k, Hidden, 64, Chips>;
pub type KvRows = HbmTensor<bf16, Chips, m![LayerRowAxis, LocalKvWidth]>;
pub type KvRows1k = HbmTensor<bf16, Chips, m![LayerRowAxis1k, LocalKvWidth]>;
pub type AttnRotation = Rotation<Head, Chips, LayerRowAxis>;
pub type AttnRotation1k = Rotation<Head, Chips, LayerRowAxis1k>;
pub type AttnBlocks = Blocks<LocalKvHeads, Head, bf16, Chips>;
pub type AttnPages = Pages<LayerRowAxis, AttnWindows, Chips>;
pub type AttnPages1k = Pages<LayerRowAxis1k, AttnWindows1k, Chips>;
pub type GdnLayerState = GdnState<LocalKeyHeads, DeltaGroups, DeltaKeyHead, DeltaValHead, Chips>;
pub type GdnLayerGates = GdnGates<DeltaChunks, LocalKeyHeads, DeltaGroups, Chips>;
pub type GdnLayerGates1k = GdnGates<DeltaChunks1k, LocalKeyHeads, DeltaGroups, Chips>;

pub type OutScatterNorm<In> =
    LinearScatterNorm<Fp8Linear<In, Hidden>, Placement, Hidden, EPSILON, 64, Chips>;
pub type OutScatterNorm1k<In> =
    LinearScatterNorm<Fp8Linear<In, Hidden>, Placement, Hidden, EPSILON, 64, Chips>;
pub type DownScatter =
    LinearScatter<Fp8Linear<LocalIntermediate, Hidden>, Placement, LocalRemote<false>>;
pub type DownScatter1k =
    LinearScatter<Fp8Linear<LocalIntermediate, Hidden>, Placement, LocalRemote<true>>;
pub type DownScatterNorm = LinearScatterNorm<
    Fp8Linear<LocalIntermediate, Hidden>,
    Placement,
    Hidden,
    EPSILON,
    64,
    Chips,
    HbmTensor<bf16, Chips, m![Hidden]>,
    LocalRemote<false>,
>;
pub type DownScatterNorm1k = LinearScatterNorm<
    Fp8Linear<LocalIntermediate, Hidden>,
    Placement,
    Hidden,
    EPSILON,
    64,
    Chips,
    HbmTensor<bf16, Chips, m![Hidden]>,
    LocalRemote<true>,
>;
pub type GatherQkvz = GatherLinear<Fp8Linear<Hidden, LocalQkvzWidth>, Placement>;
pub type GatherQGateKv = GatherLinear<Fp8Linear<Hidden, AttnQkvGate>, Placement>;
pub type GatherGateUp = GatherLinear<Dm<Fp8Linear<Hidden, GateUp<LocalIntermediate>>>, Placement>;

pub const ATTN_SCALE: usize = geometry::scale(Head::SIZE);

#[derive(DeviceSend)]
pub struct AttnLayer {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub attn_gather: Gather,
    pub q_gate_kv: Fp8Linear<Hidden, AttnQkvGate>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm<LocalQueries>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

#[device(chip = 2)]
pub fn q27_attn_layer(
    device: &mut Device,
    layer: &AttnLayer,
    input: &ShardLayerRows,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
) -> (ShardLayerRows, KvRows) {
    attn_schedule::attn_step(device, layer, &mut (), input, rotation, cache, pages)
}

#[derive(DeviceSend)]
pub struct GdnLayer {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub attn_gather: Gather,
    pub qkvz_proj: Fp8Linear<Hidden, LocalQkvzWidth>,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks,
        DeltaChunkLen,
        LocalValWidth,
        3,
    >,
    pub quant_out: QuantizeRows<32>,
    pub out_scatter_norm: OutScatterNorm<LocalValWidth>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter,
}

#[device(chip = 2)]
pub fn q27_gdn_layer(
    device: &mut Device,
    layer: &GdnLayer,
    state: &mut GdnFullState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
) -> ShardLayerRows {
    gdn_schedule::gdn_step(device, layer, state, input, gates)
}

#[derive(DeviceSend)]
pub struct AttnLayer1k {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub q_gate_kv: GatherQGateKv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm1k<LocalQueries>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter1k,
}

#[device(chip = 2)]
pub fn q27_attn_layer_r1024(
    device: &mut Device,
    layer: &AttnLayer1k,
    input: &ShardLayerRows1k,
    rotation: &AttnRotation1k,
    cache: &AttnBlocks,
    pages: &AttnPages1k,
) -> (ShardLayerRows1k, KvRows1k) {
    attn_r1024_schedule::attn_step_r1024(device, layer, &mut (), input, rotation, cache, pages)
}

#[derive(DeviceSend)]
pub struct GdnLayer1k {
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub qkvz_proj: GatherQkvz,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks1k,
        DeltaChunkLen,
        LocalValWidth,
        3,
    >,
    pub quant_out: QuantizeRows<32>,
    pub out_scatter_norm: OutScatterNorm1k<LocalValWidth>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter1k,
}

#[device(chip = 2)]
pub fn q27_gdn_layer_r1024(
    device: &mut Device,
    layer: &GdnLayer1k,
    state: &mut GdnFullState,
    input: &ShardLayerRows1k,
    gates: &GdnLayerGates1k,
) -> ShardLayerRows1k {
    gdn_r1024_schedule::gdn_step_r1024(device, layer, state, input, gates)
}

#[derive(DeviceSend)]
pub struct GdnFusedLayer {
    pub attn_gather: Gather,
    pub qkvz_proj: Fp8Linear<Hidden, LocalQkvzWidth>,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks,
        DeltaChunkLen,
        LocalValWidth,
        3,
    >,
    pub quant_out: QuantizeRows<32>,
    pub out_scatter_norm: OutScatterNorm<LocalValWidth>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm,
}

impl<'a, Env: Copy> Module<(&'a ShardQuantRows, &'a GdnLayerGates), Env, &mut GdnFullState>
    for GdnFusedLayer
{
    type Output = ShardQuantRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates): (&'a ShardQuantRows, &'a GdnLayerGates),
    ) -> ShardQuantRows {
        gdn_fused_schedule::gdn_fused_step(device, self, state, input, gates)
    }
}

impl<'a, Env: Copy> Module<(&'a SmallLayerRows, &'a GdnLayerGates), Env, &mut GdnFullState>
    for GdnFusedLayer
{
    type Output = SmallLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates): (&'a SmallLayerRows, &'a GdnLayerGates),
    ) -> SmallLayerRows {
        gdn_small_schedule::gdn_small_step(device, self, state, input, gates)
    }
}

#[derive(DeviceSend)]
pub struct AttnFusedLayer {
    pub attn_gather: Gather,
    pub q_gate_kv: Fp8Linear<Hidden, AttnQkvGate>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm<LocalQueries>,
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
        ),
        Env,
        &mut (),
    > for AttnFusedLayer
{
    type Output = ShardQuantRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
    ) -> ShardQuantRows {
        attn_fused_schedule::attn_fused_step(device, self, &mut (), input, rotation, cache, pages).0
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
        Env,
        &mut (),
    > for AttnFusedLayer
{
    type Output = SmallLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
    ) -> SmallLayerRows {
        attn_small_schedule::attn_small_step(device, self, &mut (), input, rotation, cache, pages)
    }
}

#[derive(DeviceSend)]
pub struct AttnTailLayer {
    pub attn_gather: Gather,
    pub q_gate_kv: Fp8Linear<Hidden, AttnQkvGate>,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm<LocalQueries>,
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
        ),
        Env,
        &mut (),
    > for AttnTailLayer
{
    type Output = ShardLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a ShardQuantRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
    ) -> ShardLayerRows {
        attn_tail_schedule::attn_tail_step(device, self, &mut (), input, rotation, cache, pages).0
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
        Env,
        &mut (),
    > for AttnTailLayer
{
    type Output = ShardLayerRows;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a SmallLayerRows,
            &'a AttnRotation,
            &'a AttnBlocks,
            &'a AttnPages,
        ),
    ) -> ShardLayerRows {
        let small = attn_tail_small_schedule::attn_tail_small_step(
            device,
            self,
            &mut (),
            input,
            rotation,
            cache,
            pages,
        );
        let mut out: ShardLayerRows = HbmTensor::new();
        #[unroll]
        for t in 0..ShardRows::SIZE / SmallRows::SIZE {
            // SAFETY: `ShardRows == 4 * SmallRows` splits each shard into four `SmallRows` tiles.
            let tiles = unsafe {
                out.view_mut()
                    .reshape::<Chips, m![ShardRows / SmallRows, SmallRows, Hidden]>()
            };
            small.0.view().to_hbm_view(
                &mut device.tdma,
                tiles.tile::<m![ShardRows / SmallRows], 1, m![
                    ShardRows / SmallRows = 1 #{!} (ShardRows / SmallRows),
                    SmallRows,
                    Hidden
                ]>(t),
            );
        }
        out
    }
}

#[derive(DeviceSend)]
pub struct Step64L {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub gdn: GdnFusedLayer,
    pub attn: AttnFusedLayer,
    pub dequant: DequantizeRows,
}

#[device(chip = 2)]
pub fn q27_step_64l(
    device: &mut Device,
    model: &Step64L,
    state: &mut GdnFullState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
    live_rows: &Value<Chips>,
) -> ShardLayerRows {
    step_64l_schedule::step_64l(
        device, model, state, input, gates, rotation, cache, pages, live_rows,
    )
}

#[derive(DeviceSend)]
pub struct FullStep64L {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub gdn: GdnFusedLayer,
    pub attn: AttnFusedLayer,
    pub dequant: DequantizeRows,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub final_gather: Gather,
    pub lm_head: RowSelectedLmHead<Fp8Linear<Hidden, LocalVocabulary>>,
    pub sampler: ArgmaxSampler<LocalVocabulary, Chips>,
}

#[device(chip = 2)]
pub fn q27_full_step_64l(
    device: &mut Device,
    model: &FullStep64L,
    state: &mut GdnFullState,
    input: &ShardLayerRows,
    gates: &GdnLayerGates,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
    live_rows: &Value<Chips>,
    select_offsets: &SelectedOffsets,
) -> SelectedTokens {
    full_step_64l_schedule::full_step_64l(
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
pub struct GdnFusedLayer1k {
    pub qkvz_proj: GatherQkvz,
    pub conv: GdnConv,
    pub recurrence: ChunkWy<
        LocalKeyHeads,
        DeltaGroups,
        DeltaKeyHead,
        DeltaValHead,
        DeltaChunks1k,
        DeltaChunkLen,
        LocalValWidth,
        3,
    >,
    pub quant_out: QuantizeRows<32>,
    pub out_scatter_norm: OutScatterNorm1k<LocalValWidth>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm1k,
}

impl<'a, Env: Copy> Module<(&'a ShardQuantRows1k, &'a GdnLayerGates1k), Env, &mut GdnFullState>
    for GdnFusedLayer1k
{
    type Output = ShardQuantRows1k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnFullState,
        (input, gates): (&'a ShardQuantRows1k, &'a GdnLayerGates1k),
    ) -> ShardQuantRows1k {
        gdn_fused_r1024_schedule::gdn_fused_step_r1024(device, self, state, input, gates)
    }
}

#[derive(DeviceSend)]
pub struct AttnFusedLayer1k {
    pub q_gate_kv: GatherQGateKv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm1k<LocalQueries>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter_norm: DownScatterNorm1k,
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
    > for AttnFusedLayer1k
{
    type Output = ShardQuantRows1k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardQuantRows1k {
        attn_fused_r1024_schedule::attn_fused_step_r1024(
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
pub struct AttnTailLayer1k {
    pub q_gate_kv: GatherQGateKv,
    pub extract_kv: ExtractUnits<LocalKvWidth, SplitUnit, 6, 1>,
    pub rotary: ColumnSlice<Rotary<Head, Head, bf16, Chips>, LocalQueries, 0, 3>,
    pub attend: Windowed<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>,
    pub gate_mul: ColumnSlice<SigmoidMul, LocalQueries, 3072, 3>,
    pub quant_o: QuantizeRows<32>,
    pub o_scatter_norm: OutScatterNorm1k<LocalQueries>,
    pub gate_up: GatherGateUp,
    pub swiglu: Quantized<SwiGlu, 64>,
    pub down_scatter: DownScatter1k,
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
    > for AttnTailLayer1k
{
    type Output = ShardLayerRows1k;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (input, rotation, cache, pages): (
            &'a ShardQuantRows1k,
            &'a AttnRotation1k,
            &'a AttnBlocks,
            &'a AttnPages1k,
        ),
    ) -> ShardLayerRows1k {
        attn_tail_r1024_schedule::attn_tail_step_r1024(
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
pub struct Step64L1k {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub gdn: GdnFusedLayer1k,
    pub attn: AttnFusedLayer1k,
    pub dequant: DequantizeRows,
}

#[device(chip = 2)]
pub fn q27_step_64l_r1024(
    device: &mut Device,
    model: &Step64L1k,
    state: &mut GdnFullState,
    input: &ShardLayerRows1k,
    gates: &GdnLayerGates1k,
    rotation: &AttnRotation1k,
    cache: &AttnBlocks,
    pages: &AttnPages1k,
) -> ShardLayerRows1k {
    step_64l_r1024_schedule::step_64l_r1024(
        device, model, state, input, gates, rotation, cache, pages,
    )
}

#[derive(DeviceSend)]
pub struct FullStep64L1k {
    pub entry_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 64>,
    pub gdn: GdnFusedLayer1k,
    pub attn: AttnFusedLayer1k,
    pub dequant: DequantizeRows,
    pub final_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub final_gather: Gather,
    pub lm_head: RowSelectedLmHead<Fp8Linear<Hidden, LocalVocabulary>>,
    pub sampler: ArgmaxSampler<LocalVocabulary, Chips>,
}

#[device(chip = 2)]
pub fn q27_full_step_64l_r1024(
    device: &mut Device,
    model: &FullStep64L1k,
    state: &mut GdnFullState,
    input: &ShardLayerRows1k,
    gates: &GdnLayerGates1k,
    rotation: &AttnRotation1k,
    cache: &AttnBlocks,
    pages: &AttnPages1k,
    select_offsets: &SelectedOffsets,
) -> SelectedTokens {
    full_step_64l_r1024_schedule::full_step_64l_r1024(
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

#[device(chip = 2)]
pub fn q27_conv1d_small(
    device: &mut Device,
    conv: &GdnConv,
    state: &mut GdnConvState,
    input: &HbmTensor<bf16, Chips, m![SmallRows, LocalQkvzWidth]>,
) -> HbmTensor<bf16, Chips, m![SmallRows, LocalQkvzWidth]> {
    let mut owned: HbmTensor<bf16, Chips, m![SmallRows, LocalQkvzWidth]> = HbmTensor::new();
    input.view().to_hbm_view(&mut device.tdma, owned.view_mut());
    conv.forward(device, (), state, &Small(owned)).0
}

#[device(chip = 2)]
pub fn q27_conv1d_r256(
    device: &mut Device,
    conv: &GdnConv,
    state: &mut GdnConvState,
    input: &HbmTensor<bf16, Chips, m![LayerRowAxis, LocalQkvzWidth]>,
) -> HbmTensor<bf16, Chips, m![LayerRowAxis, LocalQkvzWidth]> {
    conv.forward(device, (), state, input)
}

#[device(chip = 2)]
pub fn q27_conv1d_r1024(
    device: &mut Device,
    conv: &GdnConv,
    state: &mut GdnConvState,
    input: &HbmTensor<bf16, Chips, m![LayerRowAxis1k, LocalQkvzWidth]>,
) -> HbmTensor<bf16, Chips, m![LayerRowAxis1k, LocalQkvzWidth]> {
    conv.forward(device, (), state, input)
}
