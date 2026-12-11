//! 2-chip TP2 GDN (`30/40L`), block-paged QSA (`10/40L`), and rolled 40-layer step wiring over
//! generic `GatedResidual`, `ChunkWy`, `PagedGqaBlocks`, and 256E top-8 MoE leaves.

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{
    Chips, EPSILON, Experts, Fp8Linear, Head, Hidden, INDEXER_BUDGET, IndexerHeadDim, IndexerHeads,
    LayerRows, LocalIntermediate, LocalKeyHeads, LowRank, MoeWave, Q4Routed, Q4Router, Reduce,
    Rotated, RoutedExperts, Scatter, Selected, ShardLayerRows, ShardRows, Streams,
    gdn_block_r512_schedule, gdn_block_schedule, gdn_r512_schedule, gdn_schedule,
    qsa_block_r512_schedule, qsa_block_schedule, qsa_r512_schedule, qsa_schedule,
    step_40l_r512_schedule, step_40l_schedule,
};
use crate::ops::attention::geometry;
use crate::ops::attention::sparse::{
    BlockIndexTable, IndexQuery, IndexSelect, PagedGqaBlocks, PagedKeyBlocks, SparseLatentAttend,
};
use crate::ops::collective::Pieces;
use crate::ops::hyper::{GatedResidualRead, GatedResidualWrite, StreamExpand};
use crate::ops::linear::grouped_moe::StackedSwiGlu;
use crate::ops::linear::{Linear, Quantized};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::SwiGlu;
use crate::ops::pointwise::add::Add;
use crate::ops::recurrent::gated_delta::{ChunkWy, GdnGates, GdnState};
use crate::ops::swiglu::GateUp;
use crate::tensor::scalar::{F32, Value};

axes![
    LocalQHeads = 8,
    LocalKvHeads = 1,
    LocalQWidth = 2048,
    LocalValWidth = 2048,
    LocalQkvzWidth = 6144,
    DeltaGroups = 2,
    DeltaKeyHead = 128,
    DeltaValHead = 128,
    DeltaChunks = 4,
    DeltaChunks512 = 8,
    DeltaChunkLen = 64,
    SparseBlock = 64,
    SparsePages = 64,
    ShardRows512 = 256,
    MoeWave512 = 16
];

pub const QSA_SCALE: usize = geometry::scale(Head::SIZE);

pub type LayerRowAxis = Pieces<ShardRows, 2>;
pub type LayerRowAxis512 = Pieces<ShardRows512, 2>;
pub type LayerRows512 = HbmTensor<bf16, Chips, m![LayerRowAxis512, Hidden]>;
pub type ShardLayerRows512 = HbmTensor<bf16, Chips, m![ShardRows512, Hidden]>;
pub type LayerStreams = HbmTensor<bf16, Chips, m![LayerRowAxis, Streams, Hidden]>;
pub type LayerStreams512 = HbmTensor<bf16, Chips, m![LayerRowAxis512, Streams, Hidden]>;

pub type Q4GatedRead = GatedResidualRead<Streams, LowRank, Hidden, EPSILON, Chips>;
pub type Q4GatedWrite = GatedResidualWrite<Streams, Hidden, EPSILON, Chips>;

pub type GdnLayerState = GdnState<LocalKeyHeads, DeltaGroups, DeltaKeyHead, DeltaValHead, Chips>;
pub type GdnLayerGates = GdnGates<DeltaChunks, LocalKeyHeads, DeltaGroups, Chips>;
pub type GdnLayerGates512 = GdnGates<DeltaChunks512, LocalKeyHeads, DeltaGroups, Chips>;

pub type Q4IndexQuery = IndexQuery<LayerRowAxis, IndexerHeads, IndexerHeadDim, Chips>;
pub type Q4IndexQuery512 = IndexQuery<LayerRowAxis512, IndexerHeads, IndexerHeadDim, Chips>;
pub type Q4IndexKeys = PagedKeyBlocks<SparsePages, SparseBlock, IndexerHeadDim, Chips>;
pub type Q4IndexTable = BlockIndexTable<LayerRowAxis, SparsePages, Chips>;
pub type Q4IndexTable512 = BlockIndexTable<LayerRowAxis512, SparsePages, Chips>;
pub type Q4QsaCache = PagedGqaBlocks<SparsePages, SparseBlock, LocalKvHeads, Head, Chips>;
pub type Q4IndexSelect = IndexSelect<INDEXER_BUDGET, IndexerHeads, IndexerHeadDim>;
pub type Q4QsaAttend =
    SparseLatentAttend<LocalQHeads, Head, Rotated, INDEXER_BUDGET, F32<QSA_SCALE>>;

pub type Q4Routed512 =
    StackedSwiGlu<LayerRowAxis512, Hidden, LocalIntermediate, Experts, Selected, MoeWave512, Chips>;

#[derive(DeviceSend)]
pub struct GdnLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: Q4GatedRead,
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub qkvz_proj: Fp8Linear<Hidden, LocalQkvzWidth>,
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
    pub out_proj: Fp8Linear<LocalValWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: Q4GatedWrite,
    pub moe_pre: Q4GatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q4Router, Q4Routed>,
    pub add: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: Q4GatedWrite,
    pub collapse: Q4GatedRead,
    pub scatter: Scatter,
}

#[device(chip = 2)]
pub fn qwen4_35b_gdn_layer(
    device: &mut Device,
    layer: &GdnLayer,
    state: &mut GdnLayerState,
    input: &LayerRows,
    gates: &GdnLayerGates,
    live: &Value<Chips>,
) -> ShardLayerRows {
    let _ = MoeWave::SIZE;
    gdn_schedule::gdn_step(device, layer, state, input, gates, live)
}

#[derive(DeviceSend)]
pub struct QsaLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: Q4GatedRead,
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub q_proj: Fp8Linear<Hidden, LocalQWidth>,
    pub index_select: Q4IndexSelect,
    pub sparse_attend: Q4QsaAttend,
    pub o_proj: Fp8Linear<LocalQWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: Q4GatedWrite,
    pub moe_pre: Q4GatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q4Router, Q4Routed>,
    pub add: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: Q4GatedWrite,
    pub collapse: Q4GatedRead,
    pub scatter: Scatter,
}

#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
pub fn qwen4_35b_qsa_layer(
    device: &mut Device,
    layer: &QsaLayer,
    input: &LayerRows,
    index_query: &Q4IndexQuery,
    index_keys: &Q4IndexKeys,
    index_table: &Q4IndexTable,
    kv_cache: &Q4QsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows {
    qsa_schedule::qsa_step(
        device,
        layer,
        &mut (),
        input,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        live,
    )
}

impl<'a, Env: Copy>
    Module<(&'a LayerStreams, &'a GdnLayerGates, &'a Value<Chips>), Env, &mut GdnLayerState>
    for GdnLayer
{
    type Output = LayerStreams;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnLayerState,
        (streams, gates, live): (&'a LayerStreams, &'a GdnLayerGates, &'a Value<Chips>),
    ) -> LayerStreams {
        gdn_block_schedule::gdn_block(device, self, state, streams, gates, live)
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a LayerStreams,
            &'a Q4IndexQuery,
            &'a Q4IndexKeys,
            &'a Q4IndexTable,
            &'a Q4QsaCache,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for QsaLayer
{
    type Output = LayerStreams;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (streams, index_query, index_keys, index_table, kv_cache, live): (
            &'a LayerStreams,
            &'a Q4IndexQuery,
            &'a Q4IndexKeys,
            &'a Q4IndexTable,
            &'a Q4QsaCache,
            &'a Value<Chips>,
        ),
    ) -> LayerStreams {
        qsa_block_schedule::qsa_block(
            device,
            self,
            &mut (),
            streams,
            index_query,
            index_keys,
            index_table,
            kv_cache,
            live,
        )
    }
}

#[derive(DeviceSend)]
pub struct Step40L {
    pub gdn: GdnLayer,
    pub qsa: QsaLayer,
}

#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
pub fn qwen4_35b_step_40l(
    device: &mut Device,
    model: &Step40L,
    state: &mut GdnLayerState,
    input: &LayerRows,
    gates: &GdnLayerGates,
    index_query: &Q4IndexQuery,
    index_keys: &Q4IndexKeys,
    index_table: &Q4IndexTable,
    kv_cache: &Q4QsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows {
    step_40l_schedule::step_40l(
        device,
        model,
        state,
        input,
        gates,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        live,
    )
}

#[derive(DeviceSend)]
pub struct GdnLayer512 {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: Q4GatedRead,
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub qkvz_proj: Fp8Linear<Hidden, LocalQkvzWidth>,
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
    pub out_proj: Fp8Linear<LocalValWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: Q4GatedWrite,
    pub moe_pre: Q4GatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q4Router, Q4Routed512>,
    pub add: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: Q4GatedWrite,
    pub collapse: Q4GatedRead,
    pub scatter: Scatter,
}

#[device(chip = 2)]
pub fn qwen4_35b_gdn_layer_r512(
    device: &mut Device,
    layer: &GdnLayer512,
    state: &mut GdnLayerState,
    input: &LayerRows512,
    gates: &GdnLayerGates512,
    live: &Value<Chips>,
) -> ShardLayerRows512 {
    gdn_r512_schedule::gdn_step_r512(device, layer, state, input, gates, live)
}

#[derive(DeviceSend)]
pub struct QsaLayer512 {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: Q4GatedRead,
    pub attn_norm: Quantized<RmsNorm<Hidden, EPSILON, Chips>, 16>,
    pub q_proj: Fp8Linear<Hidden, LocalQWidth>,
    pub index_select: Q4IndexSelect,
    pub sparse_attend: Q4QsaAttend,
    pub o_proj: Fp8Linear<LocalQWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: Q4GatedWrite,
    pub moe_pre: Q4GatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub gate_up: Linear<Hidden, GateUp<LocalIntermediate>, Chips>,
    pub swiglu: Quantized<SwiGlu, 16>,
    pub down: Fp8Linear<LocalIntermediate, Hidden>,
    pub moe: RoutedExperts<Q4Router, Q4Routed512>,
    pub add: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: Q4GatedWrite,
    pub collapse: Q4GatedRead,
    pub scatter: Scatter,
}

#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
pub fn qwen4_35b_qsa_layer_r512(
    device: &mut Device,
    layer: &QsaLayer512,
    input: &LayerRows512,
    index_query: &Q4IndexQuery512,
    index_keys: &Q4IndexKeys,
    index_table: &Q4IndexTable512,
    kv_cache: &Q4QsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows512 {
    qsa_r512_schedule::qsa_step_r512(
        device,
        layer,
        &mut (),
        input,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        live,
    )
}

impl<'a, Env: Copy>
    Module<(&'a LayerStreams512, &'a GdnLayerGates512, &'a Value<Chips>), Env, &mut GdnLayerState>
    for GdnLayer512
{
    type Output = LayerStreams512;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        state: &mut GdnLayerState,
        (streams, gates, live): (&'a LayerStreams512, &'a GdnLayerGates512, &'a Value<Chips>),
    ) -> LayerStreams512 {
        gdn_block_r512_schedule::gdn_block_r512(device, self, state, streams, gates, live)
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a LayerStreams512,
            &'a Q4IndexQuery512,
            &'a Q4IndexKeys,
            &'a Q4IndexTable512,
            &'a Q4QsaCache,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for QsaLayer512
{
    type Output = LayerStreams512;

    fn forward(
        &self,
        device: &mut Device,
        _env: Env,
        _state: &mut (),
        (streams, index_query, index_keys, index_table, kv_cache, live): (
            &'a LayerStreams512,
            &'a Q4IndexQuery512,
            &'a Q4IndexKeys,
            &'a Q4IndexTable512,
            &'a Q4QsaCache,
            &'a Value<Chips>,
        ),
    ) -> LayerStreams512 {
        qsa_block_r512_schedule::qsa_block_r512(
            device,
            self,
            &mut (),
            streams,
            index_query,
            index_keys,
            index_table,
            kv_cache,
            live,
        )
    }
}

#[derive(DeviceSend)]
pub struct Step40L512 {
    pub gdn: GdnLayer512,
    pub qsa: QsaLayer512,
}

#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
pub fn qwen4_35b_step_40l_r512(
    device: &mut Device,
    model: &Step40L512,
    state: &mut GdnLayerState,
    input: &LayerRows512,
    gates: &GdnLayerGates512,
    index_query: &Q4IndexQuery512,
    index_keys: &Q4IndexKeys,
    index_table: &Q4IndexTable512,
    kv_cache: &Q4QsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows512 {
    step_40l_r512_schedule::step_40l_r512(
        device,
        model,
        state,
        input,
        gates,
        index_query,
        index_keys,
        index_table,
        kv_cache,
        live,
    )
}
