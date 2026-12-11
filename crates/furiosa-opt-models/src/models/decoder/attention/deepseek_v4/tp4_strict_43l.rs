//! Full rolled `43L + Tail` 4-chip DeepSeek-V4 (`REAP64`) real-`8.7K` step built strictly from
//! `Method<Context, Transfer, Quant>`-typed atomic `ops/*` leaves (`0` `_: Env`, `0` hand-edited
//! schedules):
//! - `2× SWA` (`layers 0..2`, `128`-token window = `4` `16-KiB` pages, `Hash` MoE),
//! - `1× C4` (`layer 2`, `4:1` `2,176`-key `2,048-B` page indexer + `TopK=512` `16`-page attend, `Hash` MoE),
//! - `20× C128` (`odd layers 3..41`, `128` window + `68` `C128` entries = `8` `16-KiB` pages = `2` blocks, `Routed` MoE),
//! - `20× C4` (`even layers 4..42`, `2,176`-key indexer + `TopK=512` `16`-page attend, `Routed` MoE),
//! - `VocabShard` `129,280` Tail (`32,768` vocab/chip, online SRAM max + 4-chip AllGather),
//! - Real `30,003`-page (`960,096`-token) paged KV & `Key4` HBM pool.

use furiosa_opt_core::{
    Context, Mapping, Method, Module, Quant, Transfer, fits_sram, is_legal_convert,
    is_legal_mapping,
};
use furiosa_opt_std::prelude::*;

use super::Chips;
use super::tp4_c4_1n1::{
    C4CandIters, C4Experts, C4GlobalRows, C4HeadDim, C4Hidden, C4IndexDim, C4IndexHeads, C4Inter,
    C4LocalHeads, C4LocalRows, C4LowRank, C4MaxGroups, C4MaxRows, C4OLora, C4OaIn, C4QLora, C4QOut,
    C4Rotary, C4SlotRows, C4Slots, C4SlotsPerRow, C4Streams, C4TopKBlocks, OA_SCALE, OB_SCALE,
    QB_SCALE, QKV_SCALE, QUANT_INV_SCALE, SHARED_DOWN_SCALE, SHARED_GATE_SCALE, SHARED_UP_SCALE,
    StrictAttendDmMap, StrictDispatchPlan, StrictDown, StrictExchanged4, StrictFp8DmMap,
    StrictFp8HbmMap, StrictInject, StrictLayerAxis, StrictLive, StrictLocalBf16, StrictLocalFp8,
    StrictMoeDmMap, StrictNorm, StrictRouteWeights, StrictSlotTable, StrictStreamsHbm,
    StrictStreamsHbmMap, StrictSyncHbmMap, StrictUp,
};
use crate::ops::{
    attention::{
        compressed::{Key4, RecordCodec, codec::Key4PairAxis as CodecHalves},
        sparse::{
            AttnOutFp8, BatchedIndexSelect, BatchedSparseLatentAttend, IndexPageOffsets,
            IndexQueryFp8, IndexScoresBf16, PageBlockOffsets, PagedKey4Blocks, PagedLatentBlocks,
            QueryFp8, batched::Key4Page,
        },
    },
    collective::{FastAllReduceFp8, FastEpSlotCombine, Pieces},
    hyper::{Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout, Joined},
    linear::{
        fp8::{
            Fp8Rows, LayeredFp8Weight, LowMulticastWeight, VocabShardHead, WideDownWeight,
            WideFp8Linear, WideFp8Weight, forward_wide_qkv_pair, forward_wide_wob_bf16,
            forward_wide_wqb_fp8, run_shared_down_wide_and_alltoall, run_vocab_shard_tail,
            run_wide_shared_gate_up_raw4,
        },
        grouped_moe::{
            ActRows4, LayeredDnE8, LayeredGuE8,
            cluster_nvfp4_e8::{Kh, Kq},
            run_cluster_e8_layer,
        },
    },
};

pub use crate::ops::linear::fp8::vocab_head::Peers4 as TailPeers4;

axes![
    PhysPages30k = 30003,
    PhysSlots30k = 960096,
    PhysKeyPairs30k = 480048,
    MaxTailLocal = 512
];

pub const HEAD_SCALE: f32 = 1.0 / 64.0;

type LA<const L: usize> = Symbol<StrictLayerAxis<L>>;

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
    assert!(is_legal_mapping::<StrictStreamsHbmMap>());
    assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
    assert!(fits_sram::<f8e4m3, StrictAttendDmMap>());
    assert!(fits_sram::<i8, StrictMoeDmMap>());
    assert!(fits_sram::<f8e4m3, StrictTailDmMap>());
};

#[derive(DeviceSend)]
pub struct Strict43LGrRead<const L: usize, const FROM_MID: bool = false> {
    pub norm: StrictNorm<L>,
    pub down: StrictDown<L>,
    pub up: StrictUp<L>,
}

#[derive(DeviceSend)]
pub struct Strict43LGrWrite<const L: usize, const TO_MID: bool = false> {
    pub norm: StrictNorm<L>,
    pub inject: StrictInject<L>,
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
    pub wo_b: LowMulticastWeight<StrictLayerAxis<L>, C4OLora, C4Hidden, Chips>,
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

#[derive(DeviceSend, Default)]
pub struct Strict43LIndexerLeaf;

/// Parameterized sparse/compressed latent attention leaf (`1`=SWA, `2`=C128, `4`=C4 TopK=512).
#[derive(DeviceSend)]
pub struct Strict43LAttendLeaf<const BLOCKS: usize>;

impl<const BLOCKS: usize> Default for Strict43LAttendLeaf<BLOCKS> {
    fn default() -> Self {
        Self
    }
}

/// Indexed `L`-layer `TP4 E8` NVFP4 routed/hash expert weights (`KIND`: `0`=SWA, `1`=C4h, `2`=C128, `3`=C4).
#[derive(DeviceSend)]
pub struct Strict43LRoutedMoe<const L: usize, const KIND: usize> {
    pub gu: LayeredGuE8<StrictLayerAxis<L>, C4Experts, Chips>,
    pub dn: LayeredDnE8<StrictLayerAxis<L>, C4Experts, Chips>,
}

/// Final RMSNorm + `VocabShard` (`32,768/chip` = `131,072` padded / `129,280` vocab) FP8 LM Head.
#[derive(DeviceSend)]
pub struct StrictTailLeaf {
    pub head: VocabShardHead<C4Hidden, Chips>,
}

/// Shared HBM workspace carried across the rolled `43L + Tail` step (`0` pinned outer DM pages).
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
    pub oa_4: HbmTensor<i8, Chips, m![C4LocalRows, C4OLora / 2]>,
    pub ar4_olora_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4OLora / 2]>,
    pub oa_reduced_fp8: Fp8Rows<C4LocalRows, C4OLora, Chips>,
    pub local_x4: HbmTensor<i8, Chips, m![C4LocalRows, C4Hidden / 2]>,
    pub global_x4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub shared_mid_fp8: Fp8Rows<C4LocalRows, C4Inter, Chips>,
    pub shared_out_bf16: StrictLocalBf16,
    pub slots: StrictSlotTable,
    pub local_global_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub exchanged_4: StrictExchanged4,
    pub key4_pages: HbmTensor<i8, Chips, m![PhysKeyPairs30k, CodecHalves, C4IndexDim / 2]>,
    pub idx_scores: IndexScoresBf16<C4LocalRows, C4CandIters, Chips>,
    pub tail_local_fp8: Fp8Rows<MaxTailLocal, C4Hidden, Chips>,
    pub tail_global_fp8:
        HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }, C4Hidden]>,
    pub tail_local_max: HbmTensor<f32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_gathered_max:
        HbmTensor<f32, Chips, m![TailPeers4, { Symbol<Pieces<MaxTailLocal, 4>> }]>,
    pub tail_global_max: HbmTensor<f32, Chips, m![{ Symbol<Pieces<MaxTailLocal, 4>> }]>,
}

/// Borrowed per-step inputs: `30,003`-page paged KV, `16`-page TopK=512 offsets, `2,176`-key `C4`
/// page offsets, per-layer `TP4 E8` dispatch plans (`3× Hash` + `40× Routed`), and live row counts.
pub struct Strict43LInput<'a> {
    pub kv_cache: &'a PagedLatentBlocks<PhysSlots30k, C4HeadDim, Chips>,
    pub block_offsets: &'a PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    pub idx_queries: &'a IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    pub key4_in_bf16: &'a HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    pub key4_pair_offsets: &'a HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    pub idx_cand_offsets: &'a IndexPageOffsets<C4LocalRows, C4CandIters, Chips>,
    pub swa_plan: &'a StrictDispatchPlan<2>,
    pub c4h_plan: &'a StrictDispatchPlan<1>,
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
    for Strict43LGrRead<L, FROM_MID>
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
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictGrRead runs its norm and projection on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictGrRead requires local Hbm/Tdma/Noop transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictGrRead outputs FP8 activations"
            );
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
    for Strict43LGrWrite<L, TO_MID>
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
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictGrWrite executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictGrWrite requires local Hbm/Tdma/Noop transfer"
            );
            assert!(
                matches!(QUANT, Quant::Bf16 | Quant::Inherit),
                "StrictGrWrite updates BF16 streams"
            );
            assert!(is_legal_mapping::<StrictStreamsHbmMap>());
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
        let writer =
            GatedResidualWrite::<C4Streams, C4Hidden, { super::EPSILON }, Chips, _, _>::new(
                &norm, &inject,
            );
        if const { TO_MID } {
            writer.forward_into_fast(
                device,
                &state.streams,
                &state.branch_bf16,
                input.live_local,
                &mut state.streams_mid,
            );
        } else {
            writer.forward_into_fast(
                device,
                &state.streams_mid,
                &state.branch_bf16,
                input.live_local,
                &mut state.streams,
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
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictMlaQkv runs on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictMlaQkv requires Hbm/Tdma/Noop transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictMlaQkv contracts FP8 weights"
            );
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        forward_wide_qkv_pair::<StrictLayerAxis<L>, C4Hidden, C4QLora, C4HeadDim, C4LocalRows, Chips>(
            device,
            &self.q_a,
            &self.kv_a,
            layer,
            &state.act_fp8,
            input.live_local,
            QKV_SCALE,
            &mut state.q_lora_fp8,
            &mut state.kv_a_fp8,
        );
        forward_wide_wqb_fp8::<StrictLayerAxis<L>, C4QLora, C4QOut, C4LocalRows, Chips>(
            device,
            &self.wq_b,
            layer,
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
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "StrictKvCodecLeaf executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictKvCodecLeaf requires local transfer"
            );
            assert!(
                matches!(QUANT, Quant::Nvfp4 | Quant::Fp8 | Quant::Inherit),
                "StrictKvCodecLeaf encodes 4-bit Key4 records"
            );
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
    for Strict43LIndexerLeaf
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
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictIndexerLeaf contracts Key4 keys on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictIndexerLeaf requires local transfer"
            );
            assert!(
                matches!(QUANT, Quant::Nvfp4 | Quant::Fp8 | Quant::Inherit),
                "StrictIndexerLeaf decodes Key4 E2M1 into FP8 DPE"
            );
            assert!(C4CandIters::SIZE * 512 >= 2176);
        }
        let key4_blocks: PagedKey4Blocks<PhysSlots30k, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![PhysSlots30k / 32, Key4Page, C4IndexDim / 2]>()
                .alias()
        };
        BatchedIndexSelect::<C4IndexHeads, C4IndexDim, C4LocalRows, Chips>::new()
            .score_key4_pages::<PhysSlots30k, C4CandIters, C4Rotary>(
                device,
                input.idx_queries,
                &key4_blocks,
                input.idx_cand_offsets,
                input.live_local,
                C4CandIters::SIZE,
                0.0625f32,
                &mut state.idx_scores,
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
            assert!(
                matches!(CONTEXT, Context::Main),
                "Strict43LAttendLeaf executes QK/PV contractions on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "Strict43LAttendLeaf requires local transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "Strict43LAttendLeaf attends FP8 latent KV"
            );
            assert!(BLOCKS >= 1 && BLOCKS <= C4TopKBlocks::SIZE);
            assert!(fits_sram::<f8e4m3, StrictAttendDmMap>());
        }
        let q_3d: QueryFp8<C4LocalRows, C4LocalHeads, C4HeadDim, Chips> = unsafe {
            state
                .q_heads_fp8
                .view()
                .reshape::<Chips, m![C4LocalRows, C4HeadDim / 128, C4LocalHeads, C4HeadDim % 128]>()
                .alias()
        };
        BatchedSparseLatentAttend::<C4LocalHeads, C4HeadDim, C4LocalRows, Chips>::new()
            .attend_block_pages::<PhysSlots30k, C4TopKBlocks, BLOCKS>(
                device,
                &q_3d,
                input.kv_cache,
                input.block_offsets,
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
            assert!(
                matches!(CONTEXT, Context::Main | Context::Pdma),
                "StrictMlaOut runs Main projections with Pdma AllReduce"
            );
            assert!(
                matches!(TRANSFER, Transfer::Pdma),
                "StrictMlaOut crosses 4 chips via Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictMlaOut contracts FP8 weights"
            );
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
        FastAllReduceFp8::<C4LocalRows, C4OLora>::new().reduce_4bit_into(
            device,
            &state.oa_fp8,
            input.live_local,
            0.25f32,
            &mut state.oa_4,
            &mut state.ar4_olora_4,
            &mut state.oa_reduced_fp8,
        );
        forward_wide_wob_bf16::<StrictLayerAxis<L>, C4OLora, C4Hidden, C4LocalRows, Chips>(
            device,
            &self.wo_b,
            layer,
            &state.oa_reduced_fp8,
            input.live_local,
            OB_SCALE,
            &mut state.branch_bf16,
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
            assert!(
                matches!(CONTEXT, Context::Main | Context::Pdma),
                "StrictSharedExpert overlaps Broadcast<4> with Main gate/up"
            );
            assert!(
                matches!(TRANSFER, Transfer::Pdma),
                "StrictSharedExpert crosses 4 chips via Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictSharedExpert contracts FP8 gate/up weights"
            );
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
                    assert!(
                        matches!(CONTEXT, Context::Main),
                        "Strict43LRoutedMoe runs NVFP4 experts on Main"
                    );
                    assert!(
                        matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                        "Strict43LRoutedMoe uses local HBM/DM gathers"
                    );
                    assert!(
                        matches!(QUANT, Quant::Nvfp4 | Quant::Inherit),
                        "Strict43LRoutedMoe requires Quant::Nvfp4"
                    );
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

impl_strict_43l_moe!(2, 0, swa_plan);
impl_strict_43l_moe!(1, 1, c4h_plan);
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
            assert!(
                matches!(CONTEXT, Context::Pdma | Context::Main),
                "StrictMoeCombineA2a executes AllToAll + Shared down"
            );
            assert!(
                matches!(TRANSFER, Transfer::Pdma),
                "StrictMoeCombineA2a requires Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Bf16 | Quant::Inherit),
                "StrictMoeCombineA2a combines FP8/BF16 routed and shared outputs"
            );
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
        run_shared_down_wide_and_alltoall::<StrictLayerAxis<L>, C4Inter, C4Hidden, C4LocalRows>(
            device,
            &self.shared_down,
            layer,
            &state.shared_mid_fp8,
            &state.local_global_4,
            &mut state.shared_out_bf16,
            input.live_local,
            SHARED_DOWN_SCALE,
            1.0f32,
            &mut state.exchanged_4,
            &mut state.branch_bf16,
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
            assert!(
                matches!(CONTEXT, Context::Main | Context::Pdma),
                "StrictTailLeaf runs RMSNorm/LM Head on Main with Pdma AllGather"
            );
            assert!(
                matches!(TRANSFER, Transfer::Pdma),
                "StrictTailLeaf exchanges tail rows and global max across 4 chips via Transfer::Pdma"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictTailLeaf projects FP8 vocabulary shards"
            );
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
            &mut state.tail_gathered_max,
            &mut state.tail_global_max,
        );
    }
}

/// `2× SWA + Hash MoE` stack (`128`-token window = `4` `16-KiB` pages).
#[derive(DeviceSend)]
pub struct Tp4StrictSwaStack<const L: usize> {
    pub gr_attn_read: Strict43LGrRead<L, false>,
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub attend: Strict43LAttendLeaf<1>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_write: Strict43LGrWrite<L, true>,
    pub gr_moe_read: Strict43LGrRead<L, true>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_routed: Strict43LRoutedMoe<L, 0>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_write: Strict43LGrWrite<L, false>,
}

/// `20× C128 + Routed MoE` stack (`128` window + `68` `C128` entries = `8` `16-KiB` pages = `2` blocks).
#[derive(DeviceSend)]
pub struct Tp4StrictC128Stack<const L: usize> {
    pub gr_attn_read: Strict43LGrRead<L, false>,
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub kv_codec: Strict43LKvCodecLeaf,
    pub attend: Strict43LAttendLeaf<2>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_write: Strict43LGrWrite<L, true>,
    pub gr_moe_read: Strict43LGrRead<L, true>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_routed: Strict43LRoutedMoe<L, 2>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_write: Strict43LGrWrite<L, false>,
}

/// `C4` stack (`1× C4 + Hash` with `KIND=1`, `20× C4 + Routed` with `KIND=3`).
#[derive(DeviceSend)]
pub struct Tp4StrictC4FullStack<const L: usize, const KIND: usize> {
    pub gr_attn_read: Strict43LGrRead<L, false>,
    pub mla_qkv: Strict43LMlaQkv<L>,
    pub kv_codec: Strict43LKvCodecLeaf,
    pub indexer: Strict43LIndexerLeaf,
    pub attend: Strict43LAttendLeaf<4>,
    pub mla_out: Strict43LMlaOut<L>,
    pub gr_attn_write: Strict43LGrWrite<L, true>,
    pub gr_moe_read: Strict43LGrRead<L, true>,
    pub moe_shared: Strict43LSharedExpert<L>,
    pub moe_routed: Strict43LRoutedMoe<L, KIND>,
    pub moe_combine_a2a: Strict43LMoeCombineA2a<L>,
    pub gr_moe_write: Strict43LGrWrite<L, false>,
}

/// Complete `43L + Tail` 4-chip DeepSeek-V4 (`REAP64`) real-`8.7K` model container.
#[derive(DeviceSend)]
pub struct Tp4Strict43LModel {
    pub swa_hash: Tp4StrictSwaStack<2>,
    pub c4_hash: Tp4StrictC4FullStack<1, 1>,
    pub c128_routed: Tp4StrictC128Stack<20>,
    pub c4_routed: Tp4StrictC4FullStack<20, 3>,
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
    stack.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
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
    stack.gr_attn_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_read.forward(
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
    stack.gr_moe_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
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
    stack.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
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
    stack.gr_attn_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
    stack.gr_moe_read.forward(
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
    stack.gr_moe_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
}

macro_rules! define_run_c4_layer {
    ($fn_name:ident, $L:literal, $KIND:literal) => {
        #[inline(always)]
        fn $fn_name(
            device: &mut Device,
            stack: &Tp4StrictC4FullStack<$L, $KIND>,
            state: &mut Strict43LState,
            layer: usize,
            input: &Strict43LInput<'_>,
        ) {
            stack.gr_attn_read.forward(
                device,
                Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
                state,
                (layer, input),
            );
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
            stack.indexer.forward(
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
            stack.gr_attn_write.forward(
                device,
                Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
                state,
                (layer, input),
            );
            stack.gr_moe_read.forward(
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
            stack.gr_moe_write.forward(
                device,
                Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
                state,
                (layer, input),
            );
        }
    };
}

define_run_c4_layer!(run_c4_hash_layer, 1, 1);
define_run_c4_layer!(run_c4_routed_layer, 20, 3);

/// Full rolled `43L + Tail` 4-chip DeepSeek-V4 real-`8.7K` step:
/// `2× SWA (Hash)` -> `1× C4 (Hash)` -> `20× (C128 + C4) (Routed)` -> `VocabShard 129,280 Tail`.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_tp4_strict_43l_tail(
    device: &mut Device,
    model: &Tp4Strict43LModel,
    state: &mut Strict43LState,
    kv_cache: &PagedLatentBlocks<PhysSlots30k, C4HeadDim, Chips>,
    block_offsets: &PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_cand_offsets: &IndexPageOffsets<C4LocalRows, C4CandIters, Chips>,
    swa_plan: &StrictDispatchPlan<2>,
    c4h_plan: &StrictDispatchPlan<1>,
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
        idx_cand_offsets,
        swa_plan,
        c4h_plan,
        c128_plan,
        c4_plan,
        moe_weights,
        live_local,
        tail_live_local,
    };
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
