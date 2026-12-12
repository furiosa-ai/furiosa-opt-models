//! Real 4-chip DeepSeek-V4 `1 + n + 1` (`1 + 2 + 1 = 4L` and `1 + 1 + 1 = 3L`) `C4` step:
//! `Hidden=4096`, `TP4` `16` heads/chip, `8.7K` (`8,704`-page) paged KV `TopK=512` (`16` blocks
//! of `32` tokens), `C4` 4:1 compressed `2,176`-key (`5 × 512`, `2,048-B` 32-key page gathers)
//! `Key4` indexer, and `TP4 E8` (`64` experts/chip, `Inter_local=512`, `256-B` 4-bit `land_x4`,
//! `256-B` FP8 `SlotTableFp8`) NVFP4 MoE composed of `Method`-consuming atomic `ops/*` leaves.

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
            AttnOutFp8, BatchedIndexSelect, BatchedSparseLatentAttend, IndexQueryFp8,
            IndexScores32Bf16, IndexScores256Bf16, IndexSuper256Offsets, IndexTail32Offsets,
            PageBlockOffsets, PagedKey4Blocks, PagedKey4Blocks256, PagedLatentBlocks, QueryFp8,
            batched::{Key4Page, Key4Super256},
        },
    },
    collective::{ExchangedFp4, FastAllReduceFp8, FastEpSlotCombine, Pieces, decode_exchanged_add},
    hyper::{
        Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout, Joined,
        StreamsHbm,
    },
    linear::{
        fp8::{
            Bf16Rows, Fp8Rows, LayeredFp8Weight, WideDownWeight, WideFp8Linear, WideFp8Weight,
            WideOutDm, WideProjWeightDm, load_proj_weight, run_wide_shared_gate_up_raw4,
            shared_down_a2a, wide_pair_preload, wide_wob_loaded_dm, wide_wqb_loaded,
        },
        grouped_moe::{
            ActRows4, DispatchPlanE8, LayeredDnE8, LayeredGuE8, SlotTableFp8,
            cluster_nvfp4_e8::{Kh, Kq},
            run_cluster_e8_layer,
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
    C4Experts = 64,
    C4MaxGroups = 16,
    C4MaxRows = 512,
    C4LocalRows = 1024,
    C4GlobalRows = 4096,
    C4SlotRows = 4160,
    C4SlotsPerRow = 6,
    C4Slots = 24960,
    C4Pages8k7 = 8704,
    C4Key4Pages = 2304,
    C4Key4Pairs = 1152,
    C4TopKBlocks = 4,
    C4FullIters = 2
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
    type Sequence = m![8];
    type Chip = m![4];
    type Cluster = m![2];
    type Slice = m![256];
    type InSlice = m![37, 1024];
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
pub type StrictSlotTable = SlotTableFp8<C4Slots, Chips>;
pub type StrictDispatchPlan<const L: usize> =
    DispatchPlanE8<StrictLayerAxis<L>, C4MaxGroups, C4MaxRows, Chips>;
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
pub struct StrictGrBridge<const L: usize, const TO_MID: bool = true> {
    pub norm: StrictNorm<L>,
    pub inject: StrictInject<L>,
    pub read_norm: StrictNorm<L>,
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
    pub gu: LayeredGuE8<StrictLayerAxis<L>, C4Experts, Chips>,
    pub dn: LayeredDnE8<StrictLayerAxis<L>, C4Experts, Chips>,
}

#[derive(DeviceSend)]
pub struct StrictMoeCombineA2a<const L: usize> {
    pub shared_down: WideDownWeight<StrictLayerAxis<L>, C4Inter, C4Hidden, Chips>,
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
    pub shared_mid_fp8: Fp8Rows<C4LocalRows, C4Inter, Chips>,
    pub shared_out_bf16: StrictLocalBf16,
    pub slots: StrictSlotTable,
    pub local_global_4: HbmTensor<i8, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden / 2]>,
    pub exchanged_4: StrictExchanged4,
    pub key4_pages: HbmTensor<i8, Chips, m![C4Key4Pairs, CodecHalves, C4IndexDim / 2]>,
    pub idx_scores_256: IndexScores256Bf16<C4LocalRows, C4FullIters, Chips>,
    pub idx_scores_32: IndexScores32Bf16<C4LocalRows, Chips>,
}

/// Borrowed per-step inputs (real `8.7K` paged KV, `16`-block TopK=512, `C4` `2,176`-key pages, `TP4 E8` plan).
pub struct StrictC4Input<'a, const L: usize> {
    pub kv_cache: &'a PagedLatentBlocks<C4Pages8k7, C4HeadDim, Chips>,
    pub block_offsets: &'a PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    pub idx_queries: &'a IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    pub key4_in_bf16: &'a HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    pub key4_pair_offsets: &'a HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    pub idx_off_256: &'a IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    pub idx_off_32: &'a IndexTail32Offsets<C4LocalRows, Chips>,
    pub moe_plan: &'a StrictDispatchPlan<L>,
    pub moe_weights: &'a StrictRouteWeights,
    pub live_local: &'a StrictLive,
}

impl<
    const L: usize,
    const FROM_MID: bool,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictGrRead<L, FROM_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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
> Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictGrWrite<L, TO_MID>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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
    Module<
        (
            usize,
            usize,
            &StrictC4Input<'_, L>,
            &WideOutDm<C4Hidden, C4LocalRows, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut StrictC4State,
    > for StrictGrBridge<L, true>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (write_layer, read_layer, input, branch_dm): (
            usize,
            usize,
            &StrictC4Input<'_, L>,
            &WideOutDm<C4Hidden, C4LocalRows, Chips>,
        ),
    ) {
        let _ = method;
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictGrBridge executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictGrBridge requires local Hbm/Tdma/Noop transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictGrBridge updates BF16 streams and outputs FP8 activations"
            );
            assert!(is_legal_mapping::<StrictStreamsHbmMap>());
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        let norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    write_layer,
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
                ]>(write_layer)
                .alias()
        };
        let read_norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.read_norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    read_layer,
                )
                .alias()
        };
        let writer =
            GatedResidualWrite::<C4Streams, C4Hidden, { super::EPSILON }, Chips, _, _>::new(
                &norm, &inject,
            );
        writer.forward_write_and_read_fp8_dm(
            device,
            &state.streams,
            branch_dm,
            &read_norm,
            input.live_local,
            QUANT_INV_SCALE,
            &mut state.streams_mid,
            &mut state.act_fp8,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<
        (usize, usize, &StrictC4Input<'_, L>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut StrictC4State,
    > for StrictGrBridge<L, false>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (write_layer, read_layer, input): (usize, usize, &StrictC4Input<'_, L>),
    ) {
        let _ = method;
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StrictGrBridge executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Hbm | Transfer::Tdma),
                "StrictGrBridge requires local Hbm/Tdma/Noop transfer"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StrictGrBridge updates BF16 streams and outputs FP8 activations"
            );
            assert!(is_legal_mapping::<StrictStreamsHbmMap>());
            assert!(fits_sram::<f8e4m3, StrictFp8DmMap>());
        }
        let norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    write_layer,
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
                ]>(write_layer)
                .alias()
        };
        let read_norm: HbmTensor<bf16, Chips, m![C4Streams, C4Hidden]> = unsafe {
            self.read_norm
                .view()
                .tile::<m![{ LA<L> }], 1, m![{ LA<L> } = 1 # ({ LA<L> }), C4Streams, C4Hidden]>(
                    read_layer,
                )
                .alias()
        };
        let writer =
            GatedResidualWrite::<C4Streams, C4Hidden, { super::EPSILON }, Chips, _, _>::new(
                &norm, &inject,
            );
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

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMlaQkv<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictKvCodecLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_, L>),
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

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictIndexerLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_, L>),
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
            assert!(C4Key4Pages::SIZE * 4 >= C4Pages8k7::SIZE);
            assert!(C4FullIters::SIZE * 1024 + 128 == C4Pages8k7::SIZE / 4);
        }
        let keys_256: PagedKey4Blocks256<C4Key4Pages, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![C4Key4Pages / 256, Key4Super256, C4IndexDim / 2]>()
                .alias()
        };
        let keys_32: PagedKey4Blocks<C4Key4Pages, C4IndexDim, Chips> = unsafe {
            state
                .key4_pages
                .view()
                .reshape::<Chips, m![C4Key4Pages / 32, Key4Page, C4IndexDim / 2]>()
                .alias()
        };
        BatchedIndexSelect::<C4IndexHeads, C4IndexDim, C4LocalRows, Chips>::new()
            .score_key4_256_plus_tail::<C4Key4Pages, C4FullIters, C4Rotary>(
                device,
                input.idx_queries,
                &keys_256,
                &keys_32,
                input.idx_off_256,
                input.idx_off_32,
                input.live_local,
                0.0625f32,
                &mut state.idx_scores_256,
                &mut state.idx_scores_32,
            );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictAttendLeaf
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (_layer, input): (usize, &StrictC4Input<'_, L>),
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
            .attend_block_pages::<C4Pages8k7, C4TopKBlocks, { C4TopKBlocks::SIZE }>(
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
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMlaOut<L>
{
    type Output = WideOutDm<C4Hidden, C4LocalRows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
    ) -> Self::Output {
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
        let mut wob_dm: WideProjWeightDm<C4OLora, C4Hidden, Chips> = DmTensor::new();
        FastAllReduceFp8::<C4LocalRows, C4OLora>::new().reduce_4bit_overlap(
            device,
            &state.oa_fp8,
            input.live_local,
            0.25f32,
            &mut state.oa_4,
            &mut state.ar4_olora_4,
            &mut state.oa_reduced_fp8,
            |dev| load_proj_weight(dev, &self.wo_b, layer, &mut wob_dm),
        );
        wide_wob_loaded_dm::<C4OLora, C4Hidden, C4LocalRows, Chips>(
            device,
            &wob_dm,
            &state.oa_reduced_fp8,
            input.live_local,
            OB_SCALE,
        )
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictSharedExpert<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictRoutedMoe<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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
        let x4: ActRows4<C4GlobalRows, Chips> = unsafe {
            state
                .global_x4
                .view()
                .reshape::<Chips, m![C4GlobalRows, Kh / 8, Kh % 8, Kq / 2]>()
                .alias()
        };
        run_cluster_e8_layer::<
            StrictLayerAxis<L>,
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
            input.moe_plan,
            &mut state.slots,
        );
    }
}

impl<const L: usize, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<(usize, &StrictC4Input<'_, L>), Method<CONTEXT, TRANSFER, QUANT>, &mut StrictC4State>
    for StrictMoeCombineA2a<L>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut StrictC4State,
        (layer, input): (usize, &StrictC4Input<'_, L>),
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

/// Indexed `L`-layer 4-chip DeepSeek-V4 `C4` stack composed of `Method`-consuming atomic leaves.
#[derive(DeviceSend)]
pub struct Tp4StrictC4Stack<const L: usize> {
    pub gr_attn_read: StrictGrRead<L, false>,
    pub mla_qkv: StrictMlaQkv<L>,
    pub kv_codec: StrictKvCodecLeaf,
    pub indexer: StrictIndexerLeaf,
    pub attend: StrictAttendLeaf,
    pub mla_out: StrictMlaOut<L>,
    pub gr_attn_bridge: StrictGrBridge<L, true>,
    pub moe_shared: StrictSharedExpert<L>,
    pub moe_routed: StrictRoutedMoe<L>,
    pub moe_combine_a2a: StrictMoeCombineA2a<L>,
    pub gr_moe_bridge: StrictGrBridge<L, false>,
    pub gr_moe_write: StrictGrWrite<L, false>,
}

#[inline(always)]
fn run_strict_c4_body<const L: usize>(
    device: &mut Device,
    model: &Tp4StrictC4Stack<L>,
    state: &mut StrictC4State,
    layer: usize,
    input: &StrictC4Input<'_, L>,
) {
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
    let branch_dm = model.mla_out.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Pdma }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    model.gr_attn_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>,
        state,
        (layer, layer, input, &branch_dm),
    );
    drop(branch_dm);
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
}

/// Executes one standalone layer `layer` through all `Method<Context, Transfer, Quant>`-typed atomic leaves.
#[inline(always)]
pub fn run_strict_c4_layer<const L: usize>(
    device: &mut Device,
    model: &Tp4StrictC4Stack<L>,
    state: &mut StrictC4State,
    layer: usize,
    input: &StrictC4Input<'_, L>,
) {
    model.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (layer, input),
    );
    run_strict_c4_body(device, model, state, layer, input);
    decode_exchanged_add::<C4LocalRows, C4Hidden>(
        device,
        &state.exchanged_4,
        &state.shared_out_bf16,
        input.live_local,
        1.0f32,
        &mut state.branch_bf16,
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
    kv_cache: &PagedLatentBlocks<C4Pages8k7, C4HeadDim, Chips>,
    block_offsets: &PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_off_256: &IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    idx_off_32: &IndexTail32Offsets<C4LocalRows, Chips>,
    moe_plan: &StrictDispatchPlan<4>,
    moe_weights: &StrictRouteWeights,
    live_local: &StrictLive,
) {
    let input = StrictC4Input {
        kv_cache,
        block_offsets,
        idx_queries,
        key4_in_bf16,
        key4_pair_offsets,
        idx_off_256,
        idx_off_32,
        moe_plan,
        moe_weights,
        live_local,
    };
    model.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (0, &input),
    );
    run_strict_c4_body(device, model, state, 0, &input);
    model.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (0, 1, &input),
    );
    for l in 0..2 {
        run_strict_c4_body(device, model, state, l + 1, &input);
        model.gr_moe_bridge.forward(
            device,
            Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
            state,
            (l + 1, l + 2, &input),
        );
    }
    run_strict_c4_body(device, model, state, 3, &input);
    decode_exchanged_add::<C4LocalRows, C4Hidden>(
        device,
        &state.exchanged_4,
        &state.shared_out_bf16,
        input.live_local,
        1.0f32,
        &mut state.branch_bf16,
    );
    model.gr_moe_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (3, &input),
    );
}

/// Real 4-chip DeepSeek-V4 `1 + 1 + 1` (`3L`) `C4` reference step for exact steady-state slope (`4L - 3L`).
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_tp4_strict_c4_1_1_1(
    device: &mut Device,
    model: &Tp4StrictC4Stack<4>,
    state: &mut StrictC4State,
    kv_cache: &PagedLatentBlocks<C4Pages8k7, C4HeadDim, Chips>,
    block_offsets: &PageBlockOffsets<C4LocalRows, C4TopKBlocks, Chips>,
    idx_queries: &IndexQueryFp8<C4LocalRows, C4IndexHeads, C4IndexDim, Chips>,
    key4_in_bf16: &HbmTensor<bf16, Chips, m![C4LocalRows, C4IndexDim]>,
    key4_pair_offsets: &HbmTensor<i32, Chips, m![C4LocalRows / 2]>,
    idx_off_256: &IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    idx_off_32: &IndexTail32Offsets<C4LocalRows, Chips>,
    moe_plan: &StrictDispatchPlan<4>,
    moe_weights: &StrictRouteWeights,
    live_local: &StrictLive,
) {
    let input = StrictC4Input {
        kv_cache,
        block_offsets,
        idx_queries,
        key4_in_bf16,
        key4_pair_offsets,
        idx_off_256,
        idx_off_32,
        moe_plan,
        moe_weights,
        live_local,
    };
    model.gr_attn_read.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (0, &input),
    );
    run_strict_c4_body(device, model, state, 0, &input);
    model.gr_moe_bridge.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
        state,
        (0, 1, &input),
    );
    for l in 0..1 {
        run_strict_c4_body(device, model, state, l + 1, &input);
        model.gr_moe_bridge.forward(
            device,
            Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Fp8 }>,
            state,
            (l + 1, l + 2, &input),
        );
    }
    run_strict_c4_body(device, model, state, 2, &input);
    decode_exchanged_add::<C4LocalRows, C4Hidden>(
        device,
        &state.exchanged_4,
        &state.shared_out_bf16,
        input.live_local,
        1.0f32,
        &mut state.branch_bf16,
    );
    model.gr_moe_write.forward(
        device,
        Method::<{ Context::Main }, { Transfer::Hbm }, { Quant::Bf16 }>,
        state,
        (2, &input),
    );
}
