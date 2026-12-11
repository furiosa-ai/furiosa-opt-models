//! Real 4-chip DeepSeek-V4 `1 + n + 1` (`1 + 2 + 1 = 4L` and `1 + 1 + 1 = 3L`) `C4` step:
//! `Hidden=4096`, `TP4` `16` heads/chip, `8.7K` (`8,704`-page) paged KV `TopK=512` (`16` blocks
//! of `32` tokens), `8.7K`-key (`17 × 512`) `Key4` indexer, and `REAP64` NVFP4 MoE composed of
//! atomic `ops/*` leaves that consume `Method<Context, Transfer, Quant>` and 5-level `Mapping`.

use furiosa_opt_core::{
    Context, Mapping, Method, Module, Quant, Transfer, fits_sram, is_legal_convert,
    is_legal_mapping,
};
use furiosa_opt_std::prelude::*;

use super::Chips;
use crate::ops::{
    attention::{
        compressed::{Key4, RecordCodec, codec::Key4PairAxis as CodecHalves},
        sparse::{
            AttnOutFp8, BatchedIndexSelect, BatchedSparseLatentAttend, BlockOffsets,
            IndexCandOffsets, IndexQueryFp8, IndexScoresBf16, PagedKey4, PagedLatentFp8, QueryFp8,
            batched::Key4Grp,
        },
    },
    collective::{ExchangedFp4, FastAllReduceFp8, FastEpSlotCombine, Pieces},
    hyper::{
        Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout, Joined,
        StreamsHbm,
    },
    linear::{
        fp8::{
            BatchedFp8Linear, Bf16Rows, Fp8Rows, LayeredFp8Weight, WideFp8Linear, WideFp8Weight,
            forward_wide_qkv_pair, run_shared_down_and_alltoall, run_wide_shared_gate_up,
        },
        grouped_moe::{
            ActRows8, DispatchPlan, LayeredCsDnTable, LayeredCsGuTable, SlotTable,
            cluster_nvfp4::{Kh, Kq},
            run_cluster_nvfp4_layer,
        },
    },
};
use crate::tensor::scalar::Value;

axes![
    C4Hidden = 4096,
    C4Inter = 2048,
    C4HeadDim = 512,
    C4Rotary = 64,
    C4LocalHeads = 16,
    C4QLora = 1024,
    C4OLora = 1024,
    C4QOut = 8192,
    C4OaIn = 8192,
    C4IndexHeads = 64,
    C4IndexDim = 128,
    C4Streams = 4,
    C4LowRank = 64,
    C4LocalExperts = 16,
    C4MaxRows = 384,
    C4LocalRows = 1024,
    C4GlobalRows = 4096,
    C4SlotRows = 4160,
    C4SlotsPerRow = 4,
    C4Slots = 16640,
    // Real 8.7K paged KV pool (8,704 tokens = 17 x 512 = 68 x 128).
    C4Pages8k7 = 8704,
    C4KeyPairs8k7 = 4352,
    // TopK=512 (16 blocks x 32 tokens = 4 x 128-token gather/contract waves).
    C4TopKBlocks = 4,
    // Real 8.7K Key4 indexer scan (17 iters x 512 keys = 8,704 keys/row).
    C4CandIters8k7 = 17
];

/// Compile-time layer-count axis for indexed per-layer weight arrays (`4` for `1 + 2 + 1`).
#[derive(Clone, Copy, Debug)]
pub struct StrictLayerAxis<const L: usize>;

impl<const L: usize> AxisName for StrictLayerAxis<L> {
    const NAME: Ident = Ident::new("StrictLayers");
    const SIZE: usize = L;
}

type LA<const L: usize> = Symbol<StrictLayerAxis<L>>;

pub const QUANT_INV_SCALE: f32 = 1.0;
pub const QKV_SCALE: f32 = 1.0 / 64.0;
pub const QB_SCALE: f32 = 1.0 / 32.0;
pub const OA_SCALE: f32 = 1.0 / 64.0;
pub const OB_SCALE: f32 = 1.0 / 32.0;
pub const SHARED_GATE_SCALE: f32 = 1.0 / 64.0;
pub const SHARED_UP_SCALE: f32 = 1.0 / 64.0;
pub const SHARED_DOWN_SCALE: f32 = 1.0 / 64.0;

pub struct StrictStreamsHbmMap;
impl Mapping for StrictStreamsHbmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = m![1024, 4, 4096];
}

pub struct StrictFp8HbmMap;
impl Mapping for StrictFp8HbmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = m![1024, 4096];
}

pub struct StrictFp8DmMap;
impl Mapping for StrictFp8DmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![32, 256];
}

pub struct StrictAttendDmMap;
impl Mapping for StrictAttendDmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![16, 128];
}

pub struct StrictMoeDmMap;
impl Mapping for StrictMoeDmMap {
    type Sequence = m![4];
    type Chip = m![4];
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![73, 1024];
}

pub struct StrictSyncHbmMap;
impl Mapping for StrictSyncHbmMap {
    type Sequence = m![1];
    type Chip = m![4];
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = m![4096, 4096];
}

const _: () = {
    assert!(is_legal_mapping::<StrictStreamsHbmMap>());
    assert!(is_legal_mapping::<StrictFp8HbmMap>());
    assert!(is_legal_mapping::<StrictSyncHbmMap>());
    assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
    assert!(fits_sram::<f8e4m3, StrictAttendDmMap>());
    assert!(fits_sram::<i8, StrictMoeDmMap>());
    assert!(is_legal_convert::<StrictStreamsHbmMap, StrictFp8DmMap>(
        Transfer::Tdma
    ));
    assert!(is_legal_convert::<StrictFp8HbmMap, StrictFp8DmMap>(
        Transfer::Tdma
    ));
    assert!(is_legal_convert::<StrictFp8DmMap, StrictAttendDmMap>(
        Transfer::Switch
    ));
    assert!(is_legal_convert::<StrictFp8HbmMap, StrictSyncHbmMap>(
        Transfer::Pdma
    ));
};

pub type StrictStreamsHbm = StreamsHbm<Chips, C4LocalRows, C4Streams, C4Hidden>;
pub type StrictLocalBf16 = Bf16Rows<C4LocalRows, C4Hidden, Chips>;
pub type StrictLocalFp8 = Fp8Rows<C4LocalRows, C4Hidden, Chips>;
pub type StrictGlobalFp8 =
    HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>;
pub type StrictSlotTable = SlotTable<C4Slots, Chips>;
pub type StrictDispatchPlan = DispatchPlan<C4LocalExperts, C4MaxRows, Chips>;
pub type StrictRouteWeights = HbmTensor<f32, Chips, m![C4SlotRows, 16]>;
pub type StrictLive = Value<Chips>;
pub type StrictExchanged4 = ExchangedFp4<C4LocalRows, C4Hidden>;

pub type StrictNorm<const L: usize> = HbmTensor<bf16, Chips, m![{ LA<L> }, C4Streams, C4Hidden]>;
pub type StrictDown<const L: usize> =
    HbmTensor<f8e4m3, Chips, m![{ LA<L> }, { GatedDownLayout<C4Streams, C4LowRank, C4Hidden> }]>;
pub type StrictUp<const L: usize> =
    HbmTensor<f8e4m3, Chips, m![{ LA<L> }, { GatedUpLayout<C4Streams, C4LowRank, C4Hidden> }]>;
pub type StrictInject<const L: usize> = HbmTensor<
    bf16,
    Chips,
    m![{ LA<L> }, { Symbol<Dest<C4Streams>> }, { Symbol<Joined<C4Streams, C4Hidden>> }],
>;

#[derive(DeviceSend)]
pub struct StrictGrRead<const L: usize, const FROM_MID: bool = false> {
    pub norm: StrictNorm<L>,
    pub down: StrictDown<L>,
    pub up: StrictUp<L>,
}

#[derive(DeviceSend)]
pub struct StrictGrWrite<const L: usize, const TO_MID: bool = false> {
    pub norm: StrictNorm<L>,
    pub inject: StrictInject<L>,
}

#[derive(DeviceSend)]
pub struct StrictMlaQkv<const L: usize> {
    pub q_a: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4QLora, Chips>,
    pub kv_a: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4HeadDim, Chips>,
    pub wq_b: LayeredFp8Weight<StrictLayerAxis<L>, C4QLora, C4QOut, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictMlaOut<const L: usize> {
    pub wo_a: WideFp8Weight<StrictLayerAxis<L>, C4OaIn, C4OLora, Chips>,
    pub wo_b: LayeredFp8Weight<StrictLayerAxis<L>, C4OLora, C4Hidden, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictSharedExpert<const L: usize> {
    pub gate: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4Inter, Chips>,
    pub up: WideFp8Weight<StrictLayerAxis<L>, C4Hidden, C4Inter, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictRoutedMoe<const L: usize> {
    pub gu: LayeredCsGuTable<StrictLayerAxis<L>, C4LocalExperts, Chips>,
    pub dn: LayeredCsDnTable<StrictLayerAxis<L>, C4LocalExperts, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictMoeCombineA2a<const L: usize> {
    pub shared_down: LayeredFp8Weight<StrictLayerAxis<L>, C4Inter, C4Hidden, Chips>,
}

#[derive(DeviceSend, Default)]
pub struct StrictKvCodecLeaf;

#[derive(DeviceSend, Default)]
pub struct StrictIndexerLeaf;

#[derive(DeviceSend, Default)]
pub struct StrictAttendLeaf;

/// Shared HBM workspace carried across the rolled `1 + n + 1` step (`0` pinned outer DM pages).
#[derive(DeviceSend)]
pub struct StrictC4State {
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
    pub x_global_fp8: StrictGlobalFp8,
    pub shared_mid_fp8: Fp8Rows<C4LocalRows, C4Inter, Chips>,
    pub shared_out_bf16: StrictLocalBf16,
    pub slots: StrictSlotTable,
    pub local_global_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub exchanged_4: StrictExchanged4,
    pub key4_pages: HbmTensor<i8, Chips, m![C4KeyPairs8k7, CodecHalves, C4IndexDim / 2]>,
    pub idx_scores: IndexScoresBf16<C4LocalRows, C4CandIters8k7, Chips>,
}

/// Borrowed per-step inputs (real `8.7K` paged KV, `16`-block TopK=512 offsets, `8.7K` Key4 offsets, skewed REAP64 plan).
pub struct StrictC4Input<'a> {
    pub kv_cache: &'a PagedLatentFp8<C4Pages8k7, C4HeadDim, Chips>,
    pub block_offsets: &'a BlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    pub idx_queries: &'a IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    pub key4_in_bf16: &'a HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    pub key4_pair_offsets: &'a HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    pub idx_cand_offsets: &'a IndexCandOffsets<C4LocalRows, C4CandIters8k7, Chips>,
    pub moe_plan: &'a StrictDispatchPlan,
    pub moe_weights: &'a StrictRouteWeights,
    pub live_local: &'a StrictLive,
    pub live_global: &'a StrictLive,
}

impl<
    const L: usize,
    const FROM_MID: bool,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictGrRead<L, FROM_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
> Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictGrWrite<L, TO_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMlaQkv<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
        BatchedFp8Linear::<C4QLora, C4QOut, C4LocalRows, Chips>::new().forward_layer_fp8(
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
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictKvCodecLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_>),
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
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictIndexerLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_>),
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
            assert!(C4CandIters8k7::SIZE * 512 == C4Pages8k7::SIZE);
        }
        let key4_flat: PagedKey4<C4Pages8k7, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![C4Pages8k7 / 4, Key4Grp, C4IndexDim / 2]>()
                .alias()
        };
        BatchedIndexSelect::<C4IndexHeads, C4IndexDim, C4LocalRows, Chips>::new()
            .score_key4::<C4Pages8k7, C4CandIters8k7, C4Rotary>(
                device,
                input.idx_queries,
                &key4_flat,
                input.idx_cand_offsets,
                input.live_local,
                C4CandIters8k7::SIZE,
                0.0625f32,
                &mut state.idx_scores,
            );
    }
}

impl<const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictAttendLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_>),
    ) {
        let _ = method;
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictAttendLeaf executes QK/PV contractions on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictAttendLeaf requires local transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictAttendLeaf attends FP8 latent KV"
            );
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
            .attend_blocks::<C4Pages8k7, C4TopKBlocks, { C4TopKBlocks::SIZE }>(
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
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMlaOut<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
        BatchedFp8Linear::<C4OLora, C4Hidden, C4LocalRows, Chips>::new().forward_layer_bf16(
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
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictSharedExpert<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
        run_wide_shared_gate_up::<StrictLayerAxis<L>, C4Hidden, C4Inter, C4LocalRows>(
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
            &mut state.x_global_fp8,
            &mut state.shared_mid_fp8,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictRoutedMoe<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
    ) {
        let _ = method;
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictRoutedMoe runs NVFP4 experts on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictRoutedMoe uses local HBM/DM gathers"
            );
            assert!(
                matches!(QUANT, Quant::Nvfp4 | Quant::Inherit),
                "StrictRoutedMoe requires Quant::Nvfp4"
            );
            assert!(fits_sram::<i8, StrictMoeDmMap>());
        }
        let x_act: ActRows8<C4GlobalRows, Chips> = unsafe {
            state
                .x_global_fp8
                .view()
                .reshape::<Chips, m![C4GlobalRows, Kh, Kq]>()
                .alias()
        };
        run_cluster_nvfp4_layer::<
            StrictLayerAxis<L>,
            C4LocalExperts,
            C4Hidden,
            C4Inter,
            C4MaxRows,
            C4GlobalRows,
            C4Slots,
            Chips,
        >(
            device,
            &self.gu,
            &self.dn,
            layer,
            &x_act,
            input.moe_plan,
            &mut state.slots,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMoeCombineA2a<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_>),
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
        let slots_3d: HbmTensor<bf16, Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]> = unsafe {
            state
                .slots
                .view()
                .reshape::<Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]>()
                .alias()
        };
        FastEpSlotCombine::<C4SlotRows, C4SlotsPerRow, C4Hidden, Chips>::new().combine_to_4bit(
            device,
            &slots_3d,
            input.moe_weights,
            input.live_global,
            1.0f32,
            &mut state.local_global_4,
        );
        run_shared_down_and_alltoall::<StrictLayerAxis<L>, C4Inter, C4Hidden, C4LocalRows>(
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

/// Indexed `L`-layer 4-chip DeepSeek-V4 `C4` stack composed of `Method`-consuming atomic leaves.
#[derive(DeviceSend)]
pub struct Tp4StrictC4Stack<const L: usize> {
    pub gr_attn_read: StrictGrRead<L, false>,
    pub mla_qkv: StrictMlaQkv<L>,
    pub kv_codec: StrictKvCodecLeaf,
    pub indexer: StrictIndexerLeaf,
    pub attend: StrictAttendLeaf,
    pub mla_out: StrictMlaOut<L>,
    pub gr_attn_write: StrictGrWrite<L, true>,
    pub gr_moe_read: StrictGrRead<L, true>,
    pub moe_shared: StrictSharedExpert<L>,
    pub moe_routed: StrictRoutedMoe<L>,
    pub moe_combine_a2a: StrictMoeCombineA2a<L>,
    pub gr_moe_write: StrictGrWrite<L, false>,
}

/// Executes one layer `layer` through all `Method<Context, Transfer, Quant>`-typed atomic leaves.
#[inline(always)]
pub fn run_strict_c4_layer<const L: usize>(
    device: &mut Device,
    model: &Tp4StrictC4Stack<L>,
    state: &mut StrictC4State,
    layer: usize,
    input: &StrictC4Input<'_>,
) {
    model.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.mla_qkv.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.kv_codec.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    model.indexer.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    model.attend.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.gr_attn_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
    model.gr_moe_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.moe_shared.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.moe_routed.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Nvfp4 }>,
        state,
        (layer, input),
    );
    model.moe_combine_a2a.forward(
        device,
        Method::<{ Context::Pdma }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.gr_moe_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (layer, input),
    );
}

/// Real 4-chip DeepSeek-V4 `1 + 2 + 1` (`4L`) `C4` step: `1` prologue + rolled `0..2` + `1` epilogue.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_tp4_strict_c4_1n1(
    device: &mut Device,
    model: &Tp4StrictC4Stack<4>,
    state: &mut StrictC4State,
    kv_cache: &PagedLatentFp8<C4Pages8k7, C4HeadDim, Chips>,
    block_offsets: &BlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_cand_offsets: &IndexCandOffsets<C4LocalRows, C4CandIters8k7, Chips>,
    moe_plan: &StrictDispatchPlan,
    moe_weights: &StrictRouteWeights,
    live_local: &StrictLive,
    live_global: &StrictLive,
) {
    let input = StrictC4Input {
        kv_cache,
        block_offsets,
        idx_queries,
        key4_in_bf16,
        key4_pair_offsets,
        idx_cand_offsets,
        moe_plan,
        moe_weights,
        live_local,
        live_global,
    };
    // Prologue (layer 0)
    run_strict_c4_layer(device, model, state, 0, &input);
    // Steady-state rolled loop (n = 2: layers 1 and 2)
    for l in 0..2 {
        run_strict_c4_layer(device, model, state, l + 1, &input);
    }
    // Epilogue (layer 3)
    run_strict_c4_layer(device, model, state, 3, &input);
}

/// Real 4-chip DeepSeek-V4 `1 + 1 + 1` (`3L`) `C4` reference step for exact steady-state slope (`4L - 3L`).
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_tp4_strict_c4_1_1_1(
    device: &mut Device,
    model: &Tp4StrictC4Stack<4>,
    state: &mut StrictC4State,
    kv_cache: &PagedLatentFp8<C4Pages8k7, C4HeadDim, Chips>,
    block_offsets: &BlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_cand_offsets: &IndexCandOffsets<C4LocalRows, C4CandIters8k7, Chips>,
    moe_plan: &StrictDispatchPlan,
    moe_weights: &StrictRouteWeights,
    live_local: &StrictLive,
    live_global: &StrictLive,
) {
    let input = StrictC4Input {
        kv_cache,
        block_offsets,
        idx_queries,
        key4_in_bf16,
        key4_pair_offsets,
        idx_cand_offsets,
        moe_plan,
        moe_weights,
        live_local,
        live_global,
    };
    run_strict_c4_layer(device, model, state, 0, &input);
    for l in 0..1 {
        run_strict_c4_layer(device, model, state, l + 1, &input);
    }
    run_strict_c4_layer(device, model, state, 2, &input);
}
