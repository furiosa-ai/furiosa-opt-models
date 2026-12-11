//! Full rolled `43L + Tail` 4-chip DeepSeek-V4 (`REAP64`) serving-complete real-`8.7K` step
//! built strictly from `Method<Context, Transfer, Quant>`-typed atomic `ops/*` leaves (`0` `_: Env`,
//! `0` hand-edited schedules):
//! - `2× SWA` (`layers 0..2`, `128`-token window `Attend<1>`, `TableRouter`, `256`-expert Hash MoE),
//! - `1× C4` (`layer 2`, `KvCodec` + `2,176`-key `Key4` indexer + on-device `PageTopK` + `640`-entry
//!   `Attend<5>`, `TableRouter`, `256`-expert Hash MoE),
//! - `20× C128` (`odd layers 3..41`, `KvCodec` + `Attend<2>`, `4096->64` gate + `GroupScoreRouter`,
//!   `64`-expert Routed MoE),
//! - `20× C4` (`even layers 4..42`, `KvCodec` + `2,176`-key `Key4` indexer + on-device `PageTopK` +
//!   `640`-entry `Attend<5>`, `4096->64` gate + `GroupScoreRouter`, `64`-expert Routed MoE),
//! - Hoisted `Sinkhorn<20>` `ManifoldSite` 4-stream hyper-connections across all `86` sites,
//! - Lossless FP8 (`8-bit`) `o_lora=1024` AllReduce across all `43` layers,
//! - `VocabShard` `129,280` `1`-launch draws (`-inf` padding mask `129,280..131,072` + exact 4-chip
//!   `(global_max_f32, global_argmax_i32)`).

use furiosa_opt_core::{
    Context, Mapping, Method, Module, Quant, Transfer, fits_sram, is_legal_convert,
    is_legal_mapping,
};
use furiosa_opt_std::prelude::*;

use super::Chips;
use super::tp4_c4_1n1::{
    C4Experts, C4FullIters, C4GlobalRows, C4HeadDim, C4Hidden, C4IndexDim, C4IndexHeads, C4Inter,
    C4LocalHeads, C4LocalRows, C4LowRank, C4MaxGroups, C4MaxRows, C4OLora, C4OaIn, C4QLora, C4QOut,
    C4Rotary, C4SlotRows, C4Slots, C4SlotsPerRow, C4Streams, OA_SCALE, OB_SCALE, QB_SCALE,
    QKV_SCALE, QUANT_INV_SCALE, SHARED_DOWN_SCALE, SHARED_GATE_SCALE, SHARED_UP_SCALE,
    StrictAttendDmMap, StrictDispatchPlan, StrictDown, StrictExchanged4, StrictFp8DmMap,
    StrictFp8HbmMap, StrictInject, StrictLayerAxis, StrictLive, StrictLocalBf16, StrictLocalFp8,
    StrictMoeDmMap, StrictNorm, StrictRouteWeights, StrictSlotTable, StrictStreamsHbm,
    StrictStreamsHbmMap, StrictSyncHbmMap, StrictUp,
};
use crate::ops::{
    attention::{
        compressed::{Key4, RecordCodec, codec::Key4PairAxis as CodecHalves},
        sparse::{
            AttnOutFp8, BatchedIndexSelect, BatchedSparseLatentAttend, IndexCandKvPages,
            IndexQueryFp8, IndexSuper256Offsets, IndexTail32Offsets, PageBlockOffsets,
            PagedKey4Blocks, PagedKey4Blocks256, PagedLatentBlocks, QueryFp8,
            batched::{GrpPad, Key4Page, Key4Super256},
        },
    },
    collective::{FastAllReduceFp8, FastEpSlotCombine, Pieces},
    hyper::{Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout, Joined},
    linear::{
        fp8::{
            Bf16Rows, Fp8Rows, LayeredFp8Weight, VocabShardHead, WideDownWeight, WideFp8Linear,
            WideFp8Weight, WideProjWeightDm, forward_wide_gate_bf16, load_proj_weight,
            run_vocab_shard_tail, run_wide_shared_gate_up_raw4, shared_down_a2a, wide_pair_preload,
            wide_wob_loaded, wide_wqb_loaded,
        },
        grouped_moe::{
            ActRows4, DispatchPlanE8, LayeredDnE8, LayeredGuE8,
            cluster_nvfp4_e8::{Kh, Kq},
            run_cluster_e8_layer,
        },
    },
    routing::{GroupScoreRouter, RouteSlots, TableMapping, TableRouter},
};

pub use crate::ops::linear::fp8::vocab_head::{Peers4 as TailPeers4, TailLane};

axes![
    PhysPages30k = 30003,
    PhysSlots30k = 960096,
    PhysKeyPairs30k = 480048,
    PhysKey4Slots = 960256,
    PhysKey4Pairs = 480128,
    MaxTailLocal = 512,
    C4FullBlocks = 5,
    HashExperts = 256,
    HashMaxGroups = 32,
    HashVocab = 131072,
    C4RouterGroups = 8,
    C4RouterTopGroups = 4
];

pub const HEAD_SCALE: f32 = 1.0 / 64.0;
pub const ROUTER_GATE_SCALE: f32 = 1.0 / 64.0;

type LA<const L: usize> = Symbol<StrictLayerAxis<L>>;

pub type HashDispatchPlan<const L: usize> =
    DispatchPlanE8<StrictLayerAxis<L>, HashMaxGroups, C4MaxRows, Chips>;

pub struct StrictTailDmMap;
impl Mapping for StrictTailDmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![128, 64];
}

const _: () = {
    assert!(PhysPages30k::SIZE * 32 == PhysSlots30k::SIZE);
    assert!(PhysKeyPairs30k::SIZE * 2 == PhysSlots30k::SIZE);
    assert!(PhysKey4Pairs::SIZE * 2 == PhysKey4Slots::SIZE);
    assert!(PhysKey4Slots::SIZE.is_multiple_of(256));
    assert!(PhysKey4Slots::SIZE >= PhysSlots30k::SIZE);
    assert!(is_legal_mapping::<StrictStreamsHbmMap>());
    assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
    assert!(fits_sram::<f8e4m3, StrictAttendDmMap>());
    assert!(fits_sram::<i8, StrictMoeDmMap>());
    assert!(fits_sram::<f8e4m3, StrictTailDmMap>());
};

#[derive(DeviceSend)]
pub struct Strict43LHyperRead<const L: usize, const FROM_MID: bool = false> {
    pub norm: StrictNorm<L>,
    pub down: StrictDown<L>,
    pub up: StrictUp<L>,
}

#[derive(DeviceSend)]
pub struct Strict43LHyperBridge<const L: usize, const TO_MID: bool = true> {
    pub norm: StrictNorm<L>,
    pub inject: StrictInject<L>,
    pub read_norm: StrictNorm<L>,
}

#[derive(DeviceSend)]
pub struct Strict43LMlaQkv<const L: usize> {
    pub q_a: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4QLora, Chips>,
    pub kv_a: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4HeadDim, Chips>,
    pub wq_b: LayeredFp8Weight<StrictLayerAxis<L>, C4QLora, C4QOut, Chips>,
}

#[derive(DeviceSend)]
pub struct Strict43LMlaOut<const L: usize> {
    pub wo_a: WideFp8Weight<StrictLayerAxis<L>, C4OaIn, C4OLora, Chips>,
    pub wo_b: LayeredFp8Weight<StrictLayerAxis<L>, C4OLora, C4Hidden, Chips>,
}

#[derive(DeviceSend)]
pub struct Strict43LSharedExpert<const L: usize> {
    pub gate: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4Inter, Chips>,
    pub up: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4Inter, Chips>,
}

#[derive(DeviceSend)]
pub struct Strict43LMoeCombineA2a<const L: usize> {
    pub shared_down: WideDownWeight<StrictLayerAxis<L>, C4Inter, C4Hidden, Chips>,
}

#[derive(DeviceSend, Default)]
pub struct Strict43LKvCodecLeaf;

#[derive(DeviceSend)]
pub struct Strict43LIndexerTopKLeaf {
    pub cand_ranks: HbmTensor<i32, Chips, m![GrpPad]>,
}

#[derive(DeviceSend)]
pub struct Strict43LAttendLeaf<const BLOCKS: usize>;

impl<const BLOCKS: usize> Default for Strict43LAttendLeaf<BLOCKS> {
    fn default() -> Self {
        Self
    }
}

#[derive(DeviceSend)]
pub struct Strict43LHashRouterLeaf<const L: usize> {
    pub tables: HbmTensor<i32, Chips, m![{ LA<L> }, { TableMapping<HashVocab, C4SlotsPerRow> }]>,
}

#[derive(DeviceSend)]
pub struct Strict43LGroupRouterLeaf<const L: usize> {
    pub gate_w: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4Experts, Chips>,
    pub bias: HbmTensor<f32, Chips, m![{ LA<L> }, C4Experts]>,
    pub ranks: HbmTensor<i32, Chips, m![C4Experts]>,
}

#[derive(DeviceSend)]
pub struct Strict43LHashMoe<const L: usize, const KIND: usize> {
    pub gu: LayeredGuE8<StrictLayerAxis<L>, HashExperts, Chips>,
    pub dn: LayeredDnE8<StrictLayerAxis<L>, HashExperts, Chips>,
}

#[derive(DeviceSend)]
pub struct Strict43LRoutedMoe<const L: usize, const KIND: usize> {
    pub gu: LayeredGuE8<StrictLayerAxis<L>, C4Experts, Chips>,
    pub dn: LayeredDnE8<StrictLayerAxis<L>, C4Experts, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictTailLeaf {
    pub head: VocabShardHead<C4Hidden, Chips>,
}

#[derive(DeviceSend)]
pub struct Strict43LState {
    pub streams: StrictStreamsHbm,
    pub streams_mid: StrictStreamsHbm,
    pub branch_bf16: StrictLocalBf16,
    pub act_fp8: StrictLocalFp8,
    pub q_lora_fp8: Fp8Rows<C4LocalRows, C4QLora, Chips>,
    pub kv_a_fp8: Fp8Rows<C4LocalRows, C4HeadDim, Chips>,
    pub q_heads_fp8: Fp8Rows<C4LocalRows, C4QOut, Chips>,
    pub attn_out_fp8: AttnOutFp8<C4LocalRows, C4LocalHeads, C4HeadDim, Chips>,
    pub oa_fp8: Fp8Rows<C4LocalRows, C4OLora, Chips>,
    pub ar_olora_fp8: HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4OLora]>,
    pub oa_reduced_fp8: Fp8Rows<C4LocalRows, C4OLora, Chips>,
    pub router_logits: Bf16Rows<C4LocalRows, C4Experts, Chips>,
    pub hash_route_ids: RouteSlots<i32, C4LocalRows, C4SlotsPerRow, Chips>,
    pub hash_route_weights: RouteSlots<f32, C4LocalRows, C4SlotsPerRow, Chips>,
    pub routed_ids: RouteSlots<i32, C4LocalRows, C4SlotsPerRow, Chips>,
    pub routed_weights: RouteSlots<f32, C4LocalRows, C4SlotsPerRow, Chips>,
    pub local_x4: HbmTensor<i8, Chips, m![C4LocalRows, C4Hidden / 2]>,
    pub global_x4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub shared_mid_fp8: Fp8Rows<C4LocalRows, C4Inter, Chips>,
    pub shared_out_bf16: StrictLocalBf16,
    pub slots: StrictSlotTable,
    pub local_global_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub exchanged_4: StrictExchanged4,
    pub key4_pages: HbmTensor<i8, Chips, m![PhysKey4Pairs, CodecHalves, C4IndexDim / 2]>,
    pub c4_block_offsets: PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
    pub tail_local_fp8: Fp8Rows<MaxTailLocal, C4Hidden, Chips>,
    pub tail_global_fp8:
        HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }, C4Hidden]>,
    pub tail_local_max: HbmTensor<f32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_local_argmax: HbmTensor<i32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_gathered_max:
        HbmTensor<f32, Chips, m![TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_gathered_argmax:
        HbmTensor<i32, Chips, m![TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_global_max: HbmTensor<f32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_global_argmax: HbmTensor<i32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
}

pub struct Strict43LInput<'a> {
    pub kv_cache: &'a PagedLatentBlocks<PhysSlots30k, C4HeadDim, Chips>,
    pub block_offsets: &'a PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
    pub idx_queries: &'a IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    pub key4_in_bf16: &'a HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    pub key4_pair_offsets: &'a HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    pub idx_off_256: &'a IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    pub idx_off_32: &'a IndexTail32Offsets<C4LocalRows, Chips>,
    pub cand_kv_pages: &'a IndexCandKvPages<C4LocalRows, Chips>,
    pub token_ids: &'a HbmTensor<i32, Chips, m![C4LocalRows]>,
    pub swa_plan: &'a HashDispatchPlan<2>,
    pub c4h_plan: &'a HashDispatchPlan<1>,
    pub c128_plan: &'a StrictDispatchPlan<20>,
    pub c4_plan: &'a StrictDispatchPlan<20>,
    pub moe_weights: &'a StrictRouteWeights,
    pub live_local: &'a StrictLive,
    pub tail_live_local: &'a StrictLive,
}

impl<
    const L: usize,
    const FROM_MID: bool,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LHyperRead<L, FROM_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(is_legal_mapping::<StrictStreamsHbmMap>());
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        let norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    layer,
                )
                .alias()
        };
        let down: HbmTensor<f8e4m3, Chips, GatedDownLayout<C4Streams, C4LowRank, C4Hidden>> = unsafe {
            self.down
                .view()
                .tile::<
                    m![{ LA<L> }],
                    1,
                    m![{ LA<L> } = 1 # ({ LA<L> }), { GatedDownLayout<C4Streams, C4LowRank, C4Hidden> }],
                >(layer)
                .alias()
        };
        let up: HbmTensor<f8e4m3, Chips, GatedUpLayout<C4Streams, C4LowRank, C4Hidden>> = unsafe {
            self.up
                .view()
                .tile::<
                    m![{ LA<L> }],
                    1,
                    m![{ LA<L> } = 1 # ({ LA<L> }), { GatedUpLayout<C4Streams, C4LowRank, C4Hidden> }],
                >(layer)
                .alias()
        };
        let reader = GatedResidualRead::<
            C4Streams,
            C4LowRank,
            C4Hidden,
            { super::EPSILON },
            Chips,
            _,
            _,
            _,
        >::new(&norm, &down, &up);
        let src = if const { FROM_MID } {
            &state.streams_mid
        } else {
            &state.streams
        };
        reader.forward_into_fp8(
            device,
            src,
            input.live_local,
            QUANT_INV_SCALE,
            &mut state.act_fp8,
        );
    }
}

impl<
    const L: usize,
    const TO_MID: bool,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LHyperBridge<L, TO_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(is_legal_mapping::<StrictStreamsHbmMap>());
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        let norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    layer,
                )
                .alias()
        };
        let inject: HbmTensor<
            bf16,
            Chips,
            m![{ Symbol<Dest<C4Streams>> }, { Symbol<Joined<C4Streams, C4Hidden>> }],
        > = unsafe {
            self.inject
                .view()
                .tile::<m![{ LA<L> }], 1, m![
                    { LA<L> } = 1 # ({ LA<L> }),
                    { Symbol<Dest<C4Streams>> },
                    { Symbol<Joined<C4Streams, C4Hidden>> }
                ]>(layer)
                .alias()
        };
        let read_norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.read_norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    layer,
                )
                .alias()
        };
        let writer =
            GatedResidualWrite::<C4Streams, C4Hidden, { super::EPSILON }, Chips, _, _>::new(
                &norm, &inject,
            );
        if const { TO_MID } {
            writer.forward_write_and_read_fp8(
                device,
                &state.streams,
                &state.branch_bf16,
                &read_norm,
                input.live_local,
                QUANT_INV_SCALE,
                &mut state.streams_mid,
                &mut state.act_fp8,
            );
        } else {
            writer.forward_exchanged_bridge(
                device,
                &state.streams_mid,
                &state.exchanged_4,
                &state.shared_out_bf16,
                &read_norm,
                input.live_local,
                1.0f32,
                QUANT_INV_SCALE,
                &mut state.streams,
                &mut state.act_fp8,
            );
        }
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LMlaQkv<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        let mut wqb_dm: WideProjWeightDm<C4QLora, C4QOut, Chips> = DmTensor::new();
        wide_pair_preload::<StrictLayerAxis<L>, C4Hidden, C4QLora, C4HeadDim, C4LocalRows, Chips>(
            device,
            &self.q_a,
            &self.kv_a,
            layer,
            &state.act_fp8,
            input.live_local,
            QKV_SCALE,
            &mut state.q_lora_fp8,
            &mut state.kv_a_fp8,
            |dev| load_proj_weight(dev, &self.wq_b, layer, &mut wqb_dm),
        );
        wide_wqb_loaded::<C4QLora, C4QOut, C4LocalRows, Chips>(
            device,
            &wqb_dm,
            &state.q_lora_fp8,
            input.live_local,
            QB_SCALE,
            &mut state.q_heads_fp8,
        );
    }
}

impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LKvCodecLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (_layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main | Context::Sub));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Nvfp4 | Quant::Fp8 | Quant::Inherit));
        }
        RecordCodec::<C4IndexDim, C4Rotary, Key4<1>, Chips>::new().encode_and_scatter_128b(
            device,
            input.key4_in_bf16,
            input.key4_pair_offsets,
            input.live_local,
            &mut state.key4_pages,
        );
    }
}

impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LIndexerTopKLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (_layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Nvfp4 | Quant::Fp8 | Quant::Inherit));
            assert!(C4FullIters::SIZE * 1024 + 128 == 2176);
        }
        let keys_256: PagedKey4Blocks256<PhysKey4Slots, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![PhysKey4Slots / 256, Key4Super256, C4IndexDim / 2]>()
                .alias()
        };
        let keys_32: PagedKey4Blocks<PhysKey4Slots, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![PhysKey4Slots / 32, Key4Page, C4IndexDim / 2]>()
                .alias()
        };
        BatchedIndexSelect::<C4IndexHeads, C4IndexDim, C4LocalRows, Chips>::new()
            .score_key4_256_plus_tail_topk::<PhysKey4Slots, C4FullIters, C4Rotary, C4FullBlocks>(
                device,
                input.idx_queries,
                &keys_256,
                &keys_32,
                input.idx_off_256,
                input.idx_off_32,
                input.cand_kv_pages,
                &self.cand_ranks,
                input.live_local,
                0.0625f32,
                &mut state.c4_block_offsets,
            );
    }
}

impl<const BLOCKS: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LAttendLeaf<BLOCKS>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (_layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(BLOCKS >= 1 && BLOCKS <= C4FullBlocks::SIZE);
            assert!(fits_sram::<f8e4m3, StrictAttendDmMap>());
        }
        let q_3d: QueryFp8<C4LocalRows, C4LocalHeads, C4HeadDim, Chips> = unsafe {
            state
                .q_heads_fp8
                .view()
                .reshape::<Chips, m![C4LocalRows, C4HeadDim / 128, C4LocalHeads, C4HeadDim % 128]>()
                .alias()
        };
        let offsets = if const { BLOCKS == C4FullBlocks::SIZE } {
            &state.c4_block_offsets
        } else {
            input.block_offsets
        };
        BatchedSparseLatentAttend::<C4LocalHeads, C4HeadDim, C4LocalRows, Chips>::new()
            .attend_block_pages::<PhysSlots30k, C4FullBlocks, BLOCKS>(
                device,
                &q_3d,
                input.kv_cache,
                offsets,
                input.live_local,
                f32::from_bits(super::ATTN_SCALE as u32),
                &mut state.attn_out_fp8,
            );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LMlaOut<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main | Context::Pdma));
            assert!(matches!(TRANSFER, Transfer::Pdma));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(is_legal_convert::<StrictFp8HbmMap, StrictSyncHbmMap>(
                TRANSFER
            ));
        }
        let oa_in: Fp8Rows<C4LocalRows, C4OaIn, Chips> = unsafe {
            state
                .attn_out_fp8
                .view()
                .reshape::<Chips, m![C4LocalRows, C4OaIn]>()
                .alias()
        };
        WideFp8Linear::<C4OaIn, C4OLora, C4LocalRows, Chips>::new().forward_layer_fp8(
            device,
            &self.wo_a,
            layer,
            &oa_in,
            input.live_local,
            OA_SCALE,
            &mut state.oa_fp8,
        );
        let mut wob_dm: WideProjWeightDm<C4OLora, C4Hidden, Chips> = DmTensor::new();
        FastAllReduceFp8::<C4LocalRows, C4OLora>::new().reduce_into_overlap(
            device,
            &state.oa_fp8,
            input.live_local,
            0.25f32,
            &mut state.ar_olora_fp8,
            &mut state.oa_reduced_fp8,
            |dev| load_proj_weight(dev, &self.wo_b, layer, &mut wob_dm),
        );
        wide_wob_loaded::<C4OLora, C4Hidden, C4LocalRows, Chips>(
            device,
            &wob_dm,
            &state.oa_reduced_fp8,
            input.live_local,
            OB_SCALE,
            &mut state.branch_bf16,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LHashRouterLeaf<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Bf16 | Quant::Inherit));
        }
        let table: HbmTensor<i32, Chips, TableMapping<HashVocab, C4SlotsPerRow>> = unsafe {
            self.tables
                .view()
                .tile::<
                    m![{ LA<L> }],
                    1,
                    m![{ LA<L> } = 1 # ({ LA<L> }), { TableMapping<HashVocab, C4SlotsPerRow> }],
                >(layer)
                .alias()
        };
        TableRouter::<C4SlotsPerRow, HashVocab, { super::ROUTED_SCALE }, Chips, _>::new(&table)
            .forward_into(
                device,
                input.token_ids,
                input.live_local,
                &mut state.hash_route_ids,
                &mut state.hash_route_weights,
            );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LGroupRouterLeaf<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main));
            assert!(matches!(
                TRANSFER,
                Transfer::Noop | Transfer::Hbm | Transfer::Tdma
            ));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Bf16 | Quant::Inherit));
        }
        forward_wide_gate_bf16::<StrictLayerAxis<L>, C4Hidden, C4Experts, C4LocalRows, Chips>(
            device,
            &self.gate_w,
            layer,
            &state.act_fp8,
            input.live_local,
            ROUTER_GATE_SCALE,
            &mut state.router_logits,
        );
        let bias: HbmTensor<f32, Chips, m![C4Experts]> = unsafe {
            self.bias
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Experts]>(layer)
                .alias()
        };
        GroupScoreRouter::<
            C4Experts,
            C4RouterGroups,
            C4RouterTopGroups,
            C4SlotsPerRow,
            true,
            { super::ROUTED_SCALE },
            Chips,
            _,
            _,
        >::new(&bias, &self.ranks)
        .forward_dual_into(
            device,
            &state.router_logits,
            input.live_local,
            &mut state.routed_ids,
            &mut state.routed_weights,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LSharedExpert<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main | Context::Pdma));
            assert!(matches!(TRANSFER, Transfer::Pdma));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
        }
        run_wide_shared_gate_up_raw4::<StrictLayerAxis<L>, C4Hidden, C4Inter, C4LocalRows>(
            device,
            &self.gate,
            &self.up,
            layer,
            &state.act_fp8,
            input.live_local,
            SHARED_GATE_SCALE,
            SHARED_UP_SCALE,
            &mut state.local_x4,
            &mut state.global_x4,
            &mut state.shared_mid_fp8,
        );
    }
}

macro_rules! impl_strict_43l_hash_moe {
    ($L:literal, $KIND:literal, $plan_field:ident) => {
        impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
            Module<
                (usize, &Strict43LInput<'_>),
                Method<CONTEXT, TRANSFER, QUANT>,
                &mut Strict43LState,
            > for Strict43LHashMoe<$L, $KIND>
        {
            type Output = ();

            fn forward(
                &self,
                device: &mut Device,
                method: Method<CONTEXT, TRANSFER, QUANT>,
                state: &mut Strict43LState,
                (layer, input): (usize, &Strict43LInput<'_>),
            ) {
                let _ = method;
                const {
                    assert!(matches!(CONTEXT, Context::Main));
                    assert!(matches!(
                        TRANSFER,
                        Transfer::Noop | Transfer::Hbm | Transfer::Tdma
                    ));
                    assert!(matches!(QUANT, Quant::Nvfp4 | Quant::Inherit));
                    assert!(fits_sram::<i8, StrictMoeDmMap>());
                }
                let x4: ActRows4<C4GlobalRows, Chips> = unsafe {
                    state
                        .global_x4
                        .view()
                        .reshape::<Chips, m![C4GlobalRows, Kh / 8, Kh % 8, Kq / 2]>()
                        .alias()
                };
                run_cluster_e8_layer::<
                    StrictLayerAxis<$L>,
                    HashExperts,
                    HashMaxGroups,
                    C4MaxRows,
                    C4GlobalRows,
                    C4Slots,
                    Chips,
                >(
                    device,
                    &self.gu,
                    &self.dn,
                    layer,
                    &x4,
                    input.$plan_field,
                    &mut state.slots,
                );
            }
        }
    };
}

macro_rules! impl_strict_43l_moe {
    ($L:literal, $KIND:literal, $plan_field:ident) => {
        impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
            Module<
                (usize, &Strict43LInput<'_>),
                Method<CONTEXT, TRANSFER, QUANT>,
                &mut Strict43LState,
            > for Strict43LRoutedMoe<$L, $KIND>
        {
            type Output = ();

            fn forward(
                &self,
                device: &mut Device,
                method: Method<CONTEXT, TRANSFER, QUANT>,
                state: &mut Strict43LState,
                (layer, input): (usize, &Strict43LInput<'_>),
            ) {
                let _ = method;
                const {
                    assert!(matches!(CONTEXT, Context::Main));
                    assert!(matches!(
                        TRANSFER,
                        Transfer::Noop | Transfer::Hbm | Transfer::Tdma
                    ));
                    assert!(matches!(QUANT, Quant::Nvfp4 | Quant::Inherit));
                    assert!(fits_sram::<i8, StrictMoeDmMap>());
                }
                let x4: ActRows4<C4GlobalRows, Chips> = unsafe {
                    state
                        .global_x4
                        .view()
                        .reshape::<Chips, m![C4GlobalRows, Kh / 8, Kh % 8, Kq / 2]>()
                        .alias()
                };
                run_cluster_e8_layer::<
                    StrictLayerAxis<$L>,
                    C4Experts,
                    C4MaxGroups,
                    C4MaxRows,
                    C4GlobalRows,
                    C4Slots,
                    Chips,
                >(
                    device,
                    &self.gu,
                    &self.dn,
                    layer,
                    &x4,
                    input.$plan_field,
                    &mut state.slots,
                );
            }
        }
    };
}

impl_strict_43l_hash_moe!(2, 0, swa_plan);
impl_strict_43l_hash_moe!(1, 1, c4h_plan);
impl_strict_43l_moe!(20, 2, c128_plan);
impl_strict_43l_moe!(20, 3, c4_plan);

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &Strict43LInput<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for Strict43LMoeCombineA2a<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        (layer, input): (usize, &Strict43LInput<'_>),
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Pdma | Context::Main));
            assert!(matches!(TRANSFER, Transfer::Pdma));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Bf16 | Quant::Inherit));
        }
        let slots_3d: HbmTensor<f8e4m3, Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]> = unsafe {
            state
                .slots
                .view()
                .reshape::<Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]>()
                .alias()
        };
        FastEpSlotCombine::<C4SlotRows, C4SlotsPerRow, C4Hidden, Chips>::new().combine_fp8_to_4bit(
            device,
            &slots_3d,
            input.moe_weights,
            input.live_local,
            1.0f32,
            &mut state.local_global_4,
        );
        shared_down_a2a::<StrictLayerAxis<L>, C4Inter, C4Hidden, C4LocalRows>(
            device,
            &self.shared_down,
            layer,
            &state.shared_mid_fp8,
            &state.local_global_4,
            &mut state.shared_out_bf16,
            input.live_local,
            SHARED_DOWN_SCALE,
            &mut state.exchanged_4,
        );
    }
}

impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<&Strict43LInput<'_>, Method<CONTEXT, TRANSFER, QUANT>, &mut Strict43LState>
    for StrictTailLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut Strict43LState,
        input: &Strict43LInput<'_>,
    ) {
        let _ = method;
        const {
            assert!(matches!(CONTEXT, Context::Main | Context::Pdma));
            assert!(matches!(TRANSFER, Transfer::Pdma));
            assert!(matches!(QUANT, Quant::Fp8 | Quant::Inherit));
            assert!(fits_sram::<f8e4m3, StrictTailDmMap>());
            assert!(is_legal_convert::<StrictFp8HbmMap, StrictSyncHbmMap>(
                TRANSFER
            ));
        }
        run_vocab_shard_tail::<C4Streams, C4Hidden, C4LocalRows, MaxTailLocal>(
            device,
            &self.head,
            &state.streams,
            input.tail_live_local,
            f32::from_bits(super::EPSILON as u32),
            QUANT_INV_SCALE,
            HEAD_SCALE,
            &mut state.tail_local_fp8,
            &mut state.tail_global_fp8,
            &mut state.tail_local_max,
            &mut state.tail_local_argmax,
            &mut state.tail_gathered_max,
            &mut state.tail_gathered_argmax,
            &mut state.tail_global_max,
            &mut state.tail_global_argmax,
        );
    }
}

#[derive(DeviceSend)]
pub struct Tp4StrictSwaStack<const L: usize> {
    pub hc_attn_read: Strict43LHyperRead<L, false>,
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub attend: Strict43LAttendLeaf<1>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_bridge: Strict43LHyperBridge<L, true>,
    pub router: Strict43LHashRouterLeaf<L>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_hash: Strict43LHashMoe<L, 0>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_bridge: Strict43LHyperBridge<L, false>,
}

#[derive(DeviceSend)]
pub struct Tp4StrictC128Stack<const L: usize> {
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub kv_codec: Strict43LKvCodecLeaf,
    pub attend: Strict43LAttendLeaf<2>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_bridge: Strict43LHyperBridge<L, true>,
    pub router: Strict43LGroupRouterLeaf<L>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_routed: Strict43LRoutedMoe<L, 2>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_bridge: Strict43LHyperBridge<L, false>,
}

#[derive(DeviceSend)]
pub struct Tp4StrictC4HashStack<const L: usize> {
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub kv_codec: Strict43LKvCodecLeaf,
    pub indexer_topk: Strict43LIndexerTopKLeaf,
    pub attend: Strict43LAttendLeaf<5>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_bridge: Strict43LHyperBridge<L, true>,
    pub router: Strict43LHashRouterLeaf<L>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_hash: Strict43LHashMoe<L, 1>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_bridge: Strict43LHyperBridge<L, false>,
}

#[derive(DeviceSend)]
pub struct Tp4StrictC4RoutedStack<const L: usize> {
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub kv_codec: Strict43LKvCodecLeaf,
    pub indexer_topk: Strict43LIndexerTopKLeaf,
    pub attend: Strict43LAttendLeaf<5>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_bridge: Strict43LHyperBridge<L, true>,
    pub router: Strict43LGroupRouterLeaf<L>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_routed: Strict43LRoutedMoe<L, 3>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_bridge: Strict43LHyperBridge<L, false>,
}

#[derive(DeviceSend)]
pub struct Tp4Strict43LModel {
    pub swa_hash: Tp4StrictSwaStack<2>,
    pub c4_hash: Tp4StrictC4HashStack<1>,
    pub c128_routed: Tp4StrictC128Stack<20>,
    pub c4_routed: Tp4StrictC4RoutedStack<20>,
    pub tail: StrictTailLeaf,
}

#[inline(always)]
fn run_swa_layer(
    device: &mut Device,
    stack: &Tp4StrictSwaStack<2>,
    state: &mut Strict43LState,
    layer: usize,
    input: &Strict43LInput<'_>,
) {
    stack.mla_qkv.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.attend.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_attn_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.router.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
    stack.moe_shared.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_hash.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.moe_combine_a2a.forward(
        device,
        Method::<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
}

#[inline(always)]
fn run_c4_hash_layer(
    device: &mut Device,
    stack: &Tp4StrictC4HashStack<1>,
    state: &mut Strict43LState,
    layer: usize,
    input: &Strict43LInput<'_>,
) {
    stack.mla_qkv.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.kv_codec.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.indexer_topk.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.attend.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_attn_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.router.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
    stack.moe_shared.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_hash.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.moe_combine_a2a.forward(
        device,
        Method::<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
}

#[inline(always)]
fn run_c128_layer(
    device: &mut Device,
    stack: &Tp4StrictC128Stack<20>,
    state: &mut Strict43LState,
    layer: usize,
    input: &Strict43LInput<'_>,
) {
    stack.mla_qkv.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.kv_codec.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.attend.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_attn_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.router.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_shared.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_routed.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.moe_combine_a2a.forward(
        device,
        Method::<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
}

#[inline(always)]
fn run_c4_routed_layer(
    device: &mut Device,
    stack: &Tp4StrictC4RoutedStack<20>,
    state: &mut Strict43LState,
    layer: usize,
    input: &Strict43LInput<'_>,
) {
    stack.mla_qkv.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.kv_codec.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.indexer_topk.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.attend.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_attn_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.router.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_shared.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.moe_routed.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    stack.moe_combine_a2a.forward(
        device,
        Method::<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
}

#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_tp4_strict_43l_tail(
    device: &mut Device,
    model: &Tp4Strict43LModel,
    state: &mut Strict43LState,
    kv_cache: &PagedLatentBlocks<PhysSlots30k, C4HeadDim, Chips>,
    block_offsets: &PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_off_256: &IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    idx_off_32: &IndexTail32Offsets<C4LocalRows, Chips>,
    cand_kv_pages: &IndexCandKvPages<C4LocalRows, Chips>,
    token_ids: &HbmTensor<i32, Chips, m![C4LocalRows]>,
    swa_plan: &HashDispatchPlan<2>,
    c4h_plan: &HashDispatchPlan<1>,
    c128_plan: &StrictDispatchPlan<20>,
    c4_plan: &StrictDispatchPlan<20>,
    moe_weights: &StrictRouteWeights,
    live_local: &StrictLive,
    tail_live_local: &StrictLive,
) {
    let input = Strict43LInput {
        kv_cache,
        block_offsets,
        idx_queries,
        key4_in_bf16,
        key4_pair_offsets,
        idx_off_256,
        idx_off_32,
        cand_kv_pages,
        token_ids,
        swa_plan,
        c4h_plan,
        c128_plan,
        c4_plan,
        moe_weights,
        live_local,
        tail_live_local,
    };
    model.swa_hash.hc_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (0, &input),
    );
    for l in 0..2 {
        run_swa_layer(device, &model.swa_hash, state, l, &input);
    }
    run_c4_hash_layer(device, &model.c4_hash, state, 0, &input);
    for l in 0..20 {
        run_c128_layer(device, &model.c128_routed, state, l, &input);
        run_c4_routed_layer(device, &model.c4_routed, state, l, &input);
    }
    model.tail.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        &input,
    );
}
