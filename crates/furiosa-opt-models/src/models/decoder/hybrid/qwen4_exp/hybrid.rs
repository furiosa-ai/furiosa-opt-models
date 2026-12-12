//! Full 4-chip Flash-Next hybrid layer over generic [`HyperMix`], [`GroupedMoe`], 128x128
//! block-FP8 experts, and K-grouped dense projections, driven verbatim by [`super::hybrid_schedule`].

use furiosa_opt_core::Module;
use furiosa_opt_std::prelude::*;

use super::{
    Chips, EPSILON, Experts, Head, Hidden, INDEXER_BUDGET, IndexerHeadDim, IndexerHeads,
    Intermediate, LayerRows, LayerTile, LocalExperts, LocalKeyHeads, LowRank, PackedFp8Linear,
    Reduce, Rotated, Scatter, Selected, ShardLayerRows, Streams,
};
use crate::ops::{
    attention::{
        geometry::QueryWidth,
        sparse::{
            BlockIndexTable, IndexQuery, IndexSelect, PagedGqaBlocks, PagedKeyBlocks,
            SparseLatentAttend,
        },
    },
    collective::Pieces,
    hyper::{
        Coefficients, GatedResidualRead, GatedResidualWrite, HeadWeights, ManifoldMix,
        SINKHORN_ITERS, StreamExpand, WeightedCollapse,
    },
    linear::{
        GroupedFp8, GroupedOut, Linear,
        grouped_moe::{
            DownBlockedPackets, DownScaleBlockLayout, GuBlockedPackets, GuScaleBlockLayout,
            StackedFp8, StackedSwiGlu,
        },
    },
    normalization::RmsNorm,
    pointwise::{SwiGlu, add::Add},
    recurrent::gated_delta::{ChunkWy, GdnGates, GdnState},
    routing::{GroupScoreRouter, UNIT_SCALE},
    swiglu::GateUp,
};
use crate::tensor::{
    memory::Dm,
    scalar::{F32, Value},
};

axes![
    RouteGroups = 1,
    DeltaKey = 128,
    DeltaVal = 128,
    GdnGroups = 3,
    GdnChunks = 1,
    GdnChunkLen = 128,
    GdnQkvzWidth = 4096,
    GdnValWidth = 1536,
    LocalQHeads = 6,
    LocalKvHeads = 1,
    LocalQWidth = 1536,
    SparseBlock = 64,
    SparsePages = 64,
    FlashWave = 16,
    PrefillWave = 32
];

pub const QSA_SCALE: usize = 0.0625_f32.to_bits() as usize;

pub type FlashStreams = HbmTensor<bf16, Chips, m![{ Symbol<LayerTile> }, Streams, Hidden]>;
pub type FlashGdnState = GdnState<LocalKeyHeads, GdnGroups, DeltaKey, DeltaVal, Chips>;
pub type FlashGdnGates = GdnGates<GdnChunks, LocalKeyHeads, GdnGroups, Chips>;
pub type FlashGdnScan =
    ChunkWy<LocalKeyHeads, GdnGroups, DeltaKey, DeltaVal, GdnChunks, GdnChunkLen, GdnValWidth, 3>;
pub type FlashIndexQuery = IndexQuery<LayerTile, IndexerHeads, IndexerHeadDim, Chips>;
pub type FlashIndexKeys = PagedKeyBlocks<SparsePages, SparseBlock, IndexerHeadDim, Chips>;
pub type FlashIndexTable = BlockIndexTable<LayerTile, SparsePages, Chips>;
pub type FlashQsaCache = PagedGqaBlocks<SparsePages, SparseBlock, LocalKvHeads, Head, Chips>;
pub type FlashIndexSelect = IndexSelect<INDEXER_BUDGET, IndexerHeads, IndexerHeadDim>;
pub type FlashQsaAttend =
    SparseLatentAttend<LocalQHeads, Head, Rotated, INDEXER_BUDGET, F32<QSA_SCALE>>;

pub type FlashPreBranch = WeightedCollapse<Streams, HeadWeights<Streams, Hidden, EPSILON, Chips>>;
pub type FlashPostMix =
    ManifoldMix<Streams, Coefficients<Streams, Hidden, SINKHORN_ITERS, EPSILON, Chips>>;
pub const HC_DOWN_SCALE: usize = (1.0_f32 / 5120.0_f32).to_bits() as usize;
pub const HC_UP_SCALE: usize = (1.0_f32 / 160.0_f32).to_bits() as usize;
pub type FlashGatedRead = GatedResidualRead<
    Streams,
    LowRank,
    Hidden,
    EPSILON,
    Chips,
    HbmTensor<bf16, Chips, m![Streams, Hidden]>,
    HbmTensor<f8e4m3, Chips, crate::ops::hyper::GatedDownLayout<Streams, LowRank, Hidden>>,
    HbmTensor<f8e4m3, Chips, crate::ops::hyper::GatedUpLayout<Streams, LowRank, Hidden>>,
    HC_DOWN_SCALE,
    HC_UP_SCALE,
>;
pub type FlashGatedWrite = GatedResidualWrite<Streams, Hidden, EPSILON, Chips>;
pub type FlashRouter =
    GroupScoreRouter<Experts, RouteGroups, RouteGroups, Selected, true, UNIT_SCALE, Chips>;
pub type FlashStackedFp8 = StackedFp8<
    LocalExperts,
    Hidden,
    Intermediate,
    Chips,
    HbmTensor<f8e4m3, Chips, GuBlockedPackets<LocalExperts, Hidden, Intermediate>>,
    HbmTensor<f32, Chips, GuScaleBlockLayout<LocalExperts, Hidden, Intermediate>>,
    HbmTensor<f8e4m3, Chips, DownBlockedPackets<LocalExperts, Hidden, Intermediate>>,
    HbmTensor<f32, Chips, DownScaleBlockLayout<LocalExperts, Hidden, Intermediate>>,
    true,
>;
pub type FlashRouted = StackedSwiGlu<
    LayerTile,
    Hidden,
    Intermediate,
    LocalExperts,
    Selected,
    FlashWave,
    Chips,
    FlashStackedFp8,
>;

/// Real 4-chip Flash-Next hybrid layer composing 4-stream hyper-connections, mixer projections,
/// and 512-expert (128/chip EP4) packed-FP8 grouped MoE with shared expert.
#[derive(DeviceSend)]
pub struct NpuHybridLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: FlashPreBranch,
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: GroupedOut<PackedFp8Linear<Hidden, QueryWidth<6144>>>,
    pub o_proj: PackedFp8Linear<QueryWidth<6144>, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: FlashPostMix,
    pub moe_pre: FlashPreBranch,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub router_proj: PackedFp8Linear<Hidden, Experts>,
    pub router: FlashRouter,
    pub routed: FlashRouted,
    pub shared_gate_up: Dm<PackedFp8Linear<Hidden, GateUp<Intermediate>>>,
    pub shared_swiglu: SwiGlu,
    pub shared_down: PackedFp8Linear<Intermediate, Hidden>,
    pub moe_combine: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: FlashPostMix,
    pub collapse: FlashPreBranch,
    pub scatter: Scatter,
}

/// Four-chip NPU kernel executing the scheduler-emitted Flash-Next hybrid layer verbatim.
#[device(chip = 4)]
pub fn flash_next_hybrid_layer(
    device: &mut Device,
    layer: &NpuHybridLayer,
    input: &LayerRows,
    live: &Value<Chips>,
) -> ShardLayerRows {
    super::hybrid_schedule::hybrid_step(device, layer, &mut (), input, live)
}

/// Real 4-chip Flash-Next GDN hybrid layer (`36/48L`) composing `GatedResidual`, `ChunkWy`
/// recurrence, and grouped FP8 MoE.
#[derive(DeviceSend)]
pub struct NpuGdnHybridLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: FlashGatedRead,
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub qkvz_proj: PackedFp8Linear<Hidden, GdnQkvzWidth>,
    pub gdn_scan: FlashGdnScan,
    pub o_proj: PackedFp8Linear<GdnValWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: FlashGatedWrite,
    pub moe_pre: FlashGatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub router_proj: PackedFp8Linear<Hidden, Experts>,
    pub router: FlashRouter,
    pub routed: FlashRouted,
    pub shared_gate_up: Dm<PackedFp8Linear<Hidden, GateUp<Intermediate>>>,
    pub shared_swiglu: SwiGlu,
    pub shared_down: PackedFp8Linear<Intermediate, Hidden>,
    pub moe_combine: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: FlashGatedWrite,
    pub collapse: FlashGatedRead,
    pub scatter: Scatter,
}

/// Four-chip NPU kernel executing the scheduler-emitted Flash-Next GDN hybrid layer verbatim.
#[device(chip = 4)]
pub fn flash_next_gdn_hybrid_layer(
    device: &mut Device,
    layer: &NpuGdnHybridLayer,
    input: &LayerRows,
    gates: &FlashGdnGates,
    state: &mut FlashGdnState,
    live: &Value<Chips>,
) -> ShardLayerRows {
    super::gdn_schedule::gdn_step(device, layer, state, input, gates, live)
}

/// Real 4-chip Flash-Next QSA hybrid layer (`12/48L`) composing `GatedResidual`, `IndexSelect`,
/// `SparseLatentAttend`, and grouped FP8 MoE.
#[derive(DeviceSend)]
pub struct NpuQsaHybridLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: FlashGatedRead,
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: PackedFp8Linear<Hidden, LocalQWidth>,
    pub index_select: FlashIndexSelect,
    pub sparse_attend: FlashQsaAttend,
    pub o_proj: PackedFp8Linear<LocalQWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: FlashGatedWrite,
    pub moe_pre: FlashGatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub router_proj: PackedFp8Linear<Hidden, Experts>,
    pub router: FlashRouter,
    pub routed: FlashRouted,
    pub shared_gate_up: Dm<PackedFp8Linear<Hidden, GateUp<Intermediate>>>,
    pub shared_swiglu: SwiGlu,
    pub shared_down: PackedFp8Linear<Intermediate, Hidden>,
    pub moe_combine: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: FlashGatedWrite,
    pub collapse: FlashGatedRead,
    pub scatter: Scatter,
}

/// Four-chip NPU kernel executing the scheduler-emitted Flash-Next QSA hybrid layer verbatim.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn flash_next_qsa_hybrid_layer(
    device: &mut Device,
    layer: &NpuQsaHybridLayer,
    input: &LayerRows,
    index_query: &FlashIndexQuery,
    index_keys: &FlashIndexKeys,
    index_table: &FlashIndexTable,
    kv_cache: &FlashQsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows {
    super::qsa_schedule::qsa_step(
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
    Module<(&'a FlashStreams, &'a FlashGdnGates, &'a Value<Chips>), Env, &mut FlashGdnState>
    for NpuGdnHybridLayer
{
    type Output = FlashStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut FlashGdnState,
        (streams, gates, live): (&'a FlashStreams, &'a FlashGdnGates, &'a Value<Chips>),
    ) -> FlashStreams {
        super::gdn_block_schedule::gdn_block(device, self, state, streams, gates, live)
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a FlashStreams,
            &'a FlashIndexQuery,
            &'a FlashIndexKeys,
            &'a FlashIndexTable,
            &'a FlashQsaCache,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for NpuQsaHybridLayer
{
    type Output = FlashStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        (streams, index_query, index_keys, index_table, kv_cache, live): (
            &'a FlashStreams,
            &'a FlashIndexQuery,
            &'a FlashIndexKeys,
            &'a FlashIndexTable,
            &'a FlashQsaCache,
            &'a Value<Chips>,
        ),
    ) -> FlashStreams {
        super::qsa_block_schedule::qsa_block(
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

/// Rolled 48-layer Flash-Next step model (`12 x [3 x GDN + 1 x QSA]`).
#[derive(DeviceSend)]
pub struct NpuStep48L {
    pub gdn: NpuGdnHybridLayer,
    pub qsa: NpuQsaHybridLayer,
}

/// Four-chip NPU kernel executing the scheduler-emitted rolled 48-layer step verbatim.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn flash_next_step_48l(
    device: &mut Device,
    model: &NpuStep48L,
    state: &mut FlashGdnState,
    input: &LayerRows,
    gates: &FlashGdnGates,
    index_query: &FlashIndexQuery,
    index_keys: &FlashIndexKeys,
    index_table: &FlashIndexTable,
    kv_cache: &FlashQsaCache,
    live: &Value<Chips>,
) -> ShardLayerRows {
    super::step_48l_schedule::step_48l(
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

axes![PrefillShardRows = 128, GdnPrefillChunks = 4];

pub type PrefillTile = Pieces<PrefillShardRows, 4>;
pub type PrefillRows = HbmTensor<bf16, Chips, m![{ Symbol<PrefillTile> }, Hidden]>;
pub type ShardPrefillRows = HbmTensor<bf16, Chips, m![PrefillShardRows, Hidden]>;
pub type PrefillStreams = HbmTensor<bf16, Chips, m![{ Symbol<PrefillTile> }, Streams, Hidden]>;
pub type PrefillFp8Linear<I, O> = Linear<I, O, Chips, GroupedFp8<I, O, Chips, PrefillTile>>;
pub type PrefillGdnGates = GdnGates<GdnPrefillChunks, LocalKeyHeads, GdnGroups, Chips>;
pub type PrefillGdnScan = ChunkWy<
    LocalKeyHeads,
    GdnGroups,
    DeltaKey,
    DeltaVal,
    GdnPrefillChunks,
    GdnChunkLen,
    GdnValWidth,
    3,
>;
pub type PrefillIndexQuery = IndexQuery<PrefillTile, IndexerHeads, IndexerHeadDim, Chips>;
pub type PrefillIndexTable = BlockIndexTable<PrefillTile, SparsePages, Chips>;
pub type PrefillRouted = StackedSwiGlu<
    PrefillTile,
    Hidden,
    Intermediate,
    LocalExperts,
    Selected,
    PrefillWave,
    Chips,
    FlashStackedFp8,
>;

/// Wide-tile (`R = 512`, `2 x 256` W8A8 blocks) 4-chip GDN hybrid layer amortizing all weights `4x`.
#[derive(DeviceSend)]
pub struct NpuGdnPrefillLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: FlashGatedRead,
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub qkvz_proj: PrefillFp8Linear<Hidden, GdnQkvzWidth>,
    pub gdn_scan: PrefillGdnScan,
    pub o_proj: PrefillFp8Linear<GdnValWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: FlashGatedWrite,
    pub moe_pre: FlashGatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub router_proj: PrefillFp8Linear<Hidden, Experts>,
    pub router: FlashRouter,
    pub routed: PrefillRouted,
    pub shared_gate_up: PrefillFp8Linear<Hidden, GateUp<Intermediate>>,
    pub shared_swiglu: SwiGlu,
    pub shared_down: PrefillFp8Linear<Intermediate, Hidden>,
    pub moe_combine: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: FlashGatedWrite,
    pub collapse: FlashGatedRead,
    pub scatter: Scatter,
}

/// Wide-tile (`R = 512`, `2 x 256` W8A8 blocks) 4-chip QSA hybrid layer amortizing all weights `4x`.
#[derive(DeviceSend)]
pub struct NpuQsaPrefillLayer {
    pub expand: StreamExpand<Streams>,
    pub attn_pre: FlashGatedRead,
    pub attn_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub q_proj: PrefillFp8Linear<Hidden, LocalQWidth>,
    pub index_select: FlashIndexSelect,
    pub sparse_attend: FlashQsaAttend,
    pub o_proj: PrefillFp8Linear<LocalQWidth, Hidden>,
    pub attn_reduce: Reduce,
    pub attn_mix: FlashGatedWrite,
    pub moe_pre: FlashGatedRead,
    pub moe_norm: RmsNorm<Hidden, EPSILON, Chips>,
    pub router_proj: PrefillFp8Linear<Hidden, Experts>,
    pub router: FlashRouter,
    pub routed: PrefillRouted,
    pub shared_gate_up: PrefillFp8Linear<Hidden, GateUp<Intermediate>>,
    pub shared_swiglu: SwiGlu,
    pub shared_down: PrefillFp8Linear<Intermediate, Hidden>,
    pub moe_combine: Add,
    pub moe_reduce: Reduce,
    pub moe_mix: FlashGatedWrite,
    pub collapse: FlashGatedRead,
    pub scatter: Scatter,
}

impl<'a, Env: Copy>
    Module<(&'a PrefillStreams, &'a PrefillGdnGates, &'a Value<Chips>), Env, &mut FlashGdnState>
    for NpuGdnPrefillLayer
{
    type Output = PrefillStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: &mut FlashGdnState,
        (streams, gates, live): (&'a PrefillStreams, &'a PrefillGdnGates, &'a Value<Chips>),
    ) -> PrefillStreams {
        super::gdn_prefill_block_schedule::gdn_prefill_block(
            device, self, state, streams, gates, live,
        )
    }
}

impl<'a, Env: Copy>
    Module<
        (
            &'a PrefillStreams,
            &'a PrefillIndexQuery,
            &'a FlashIndexKeys,
            &'a PrefillIndexTable,
            &'a FlashQsaCache,
            &'a Value<Chips>,
        ),
        Env,
        &mut (),
    > for NpuQsaPrefillLayer
{
    type Output = PrefillStreams;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        (streams, index_query, index_keys, index_table, kv_cache, live): (
            &'a PrefillStreams,
            &'a PrefillIndexQuery,
            &'a FlashIndexKeys,
            &'a PrefillIndexTable,
            &'a FlashQsaCache,
            &'a Value<Chips>,
        ),
    ) -> PrefillStreams {
        super::qsa_prefill_block_schedule::qsa_prefill_block(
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

/// Rolled 48-layer wide-tile (`R = 512`) prefill model (`12 x [3 x GDN + 1 x QSA]`).
#[derive(DeviceSend)]
pub struct NpuStep48LPrefill {
    pub gdn: NpuGdnPrefillLayer,
    pub qsa: NpuQsaPrefillLayer,
}

/// Four-chip NPU kernel executing the scheduler-emitted wide-tile (`R = 512`) 48-layer prefill step.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn flash_next_step_48l_prefill(
    device: &mut Device,
    model: &NpuStep48LPrefill,
    state: &mut FlashGdnState,
    input: &PrefillRows,
    gates: &PrefillGdnGates,
    index_query: &PrefillIndexQuery,
    index_keys: &FlashIndexKeys,
    index_table: &PrefillIndexTable,
    kv_cache: &FlashQsaCache,
    live: &Value<Chips>,
) -> ShardPrefillRows {
    super::step_48l_prefill_schedule::step_48l_prefill(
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
