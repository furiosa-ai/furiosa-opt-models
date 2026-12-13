//! Axes, constants, weight carriers, and state for the rolled 43-layer + Tail 4-chip step.

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail::{Exact43TailWeights, TailLane};
use crate::ops::{
    attention::sparse::{
        IndexCandKvPages, IndexSuper256Offsets, IndexTail32Offsets, MaskBiasBlocks,
        PageBlockOffsets, QueryFp8,
        batched::{GrpPad, IdxD128, IdxH64, IdxOut128},
    },
    collective::{ExchangedFp8, Pieces},
    hyper::{ManifoldSiteCache, SiteWeightsFast, StreamsHbm},
    linear::{
        fp8::{
            Bf16Rows, Bf16Weight, BlockFp8Scale, BlockFp8Weight, Fp8Rows, GroupedFp8Scale,
            GroupedFp8Weight,
        },
        grouped_moe::{DispatchPlanE8, LayeredDnE8, LayeredGuE8, SlotTableFp8},
    },
    routing::{PlanBuilderE8Constants, PlanBuilderE8Workspace, PlanW16, TableMapping},
};
use crate::tensor::scalar::Value;

axes![
    L1 = 1,
    L3 = 3,
    L20 = 20,
    L21 = 21,
    L40 = 40,
    L43 = 43,
    C4Hidden = 4096,
    C4Streams = 4,
    C4QLora = 1024,
    C4OLora = 1024,
    C4HeadDim = 512,
    C4Inter = 2048,
    C4IndexDim = 128,
    C4LocalRows = 512,
    C4GlobalRows = 2048,
    C4SlotRows = 2080,
    C4SlotsPerRow = 6,
    C4Slots = 12480,
    C4Experts = 64,
    C4MaxGroups = 16,
    C4MaxRows = 512,
    C4FullIters = 2,
    C4FullBlocks = 5,
    C4RouterGroups = 1,
    C4RouterTopGroups = 1,
    HashExperts = 256,
    HashMaxGroups = 40,
    HashVocab = 131072,
    ExactHeads64 = 64,
    ExactQOut = 32768,
    C4OGroups = 8,
    ExactOaOut = 8192,
    ExactIdxQOut = 8192,
    ExactCompC4Out = 1024,
    // 30,072 lanes.rs pages (30,003 run + 69 dump) * 40 slots/page = 1,202,880 slots (= 37,590 * 32).
    KvPoolSlots = 1202880,
    ExactKey4Slots = 32768,
    HeadPeer4 = 4
];

pub const SWIGLU_LIMIT: f32 = 10.0;
pub const ACT_FP8_SCALE: f32 = 8.0;
pub const INV_ACT_FP8_SCALE: f32 = 1.0 / ACT_FP8_SCALE;
pub const MOE_ACT_SCALE: f32 = 8.0;
pub const SHARED_MID_SCALE: f32 = 4.0;
pub const MOE_MID_SCALE: f32 = 4.0;
pub const MOE_SLOT_SCALE: f32 = 0.25;
pub const MOE_EXCH_SCALE: f32 = 0.25;
pub const KV_SCALE: f32 = 8.0;
pub const INDEX_WEIGHT_SCALE: f32 = 0.011_048_543;
pub const ATTN_SCALE_1_OVER_SQRT_512: f32 = 0.044_194_174;
pub const REAL_VOCAB: usize = 129_280;

pub type StrictLive = Value<Chips>;
pub type StrictLocalBf16 = Bf16Rows<C4LocalRows, C4Hidden, Chips>;
pub type StrictLocalFp8 = Fp8Rows<C4LocalRows, C4Hidden, Chips>;
pub type StrictStreamsHbm = StreamsHbm<Chips, C4LocalRows, C4Streams, C4Hidden>;
pub type StrictRouteWeights =
    HbmTensor<f32, Chips, m![{ crate::ops::routing::plan_e8::GlobalRows<C4LocalRows> }, PlanW16]>;
pub type ExactHashPlan = DispatchPlanE8<L1, HashMaxGroups, C4MaxRows, Chips>;
pub type ExactRoutedPlan = DispatchPlanE8<L1, C4MaxGroups, C4MaxRows, Chips>;
pub type KvPool43 = HbmTensor<f8e4m3, Chips, m![L43, KvPoolSlots, C4HeadDim]>;

#[derive(DeviceSend)]
pub struct Exact43AttnWeights {
    pub wq_a: BlockFp8Weight<L43, C4Hidden, C4QLora, Chips>,
    pub wq_a_sc: BlockFp8Scale<L43, C4Hidden, C4QLora, Chips>,
    pub q_norm: HbmTensor<bf16, Chips, m![L43, C4QLora]>,
    pub wkv: BlockFp8Weight<L43, C4Hidden, C4HeadDim, Chips>,
    pub wkv_sc: BlockFp8Scale<L43, C4Hidden, C4HeadDim, Chips>,
    pub kv_norm: HbmTensor<bf16, Chips, m![L43, C4HeadDim]>,
    pub wq_b: BlockFp8Weight<L43, C4QLora, ExactQOut, Chips>,
    pub wq_b_sc: BlockFp8Scale<L43, C4QLora, ExactQOut, Chips>,
    pub attn_sink: HbmTensor<f32, Chips, m![L43, ExactHeads64]>,
    pub wo_a: GroupedFp8Weight<L43, C4OGroups, C4Hidden, C4OLora, Chips>,
    pub wo_a_sc: GroupedFp8Scale<L43, C4OGroups, C4Hidden, C4OLora, Chips>,
    pub wo_b: BlockFp8Weight<L43, ExactOaOut, C4Hidden, Chips>,
    pub wo_b_sc: BlockFp8Scale<L43, ExactOaOut, C4Hidden, Chips>,
}

#[derive(DeviceSend)]
pub struct Exact43CompWeights {
    pub c128_wgate: Bf16Weight<L20, C4Hidden, C4HeadDim, Chips>,
    pub c128_wkv: Bf16Weight<L20, C4Hidden, C4HeadDim, Chips>,
    pub c128_norm: HbmTensor<bf16, Chips, m![L20, C4HeadDim]>,
    pub c4_wgate: Bf16Weight<L21, C4Hidden, ExactCompC4Out, Chips>,
    pub c4_wkv: Bf16Weight<L21, C4Hidden, ExactCompC4Out, Chips>,
    pub c4_norm: HbmTensor<bf16, Chips, m![L21, C4HeadDim]>,
    pub idx_wq_b: BlockFp8Weight<L21, C4QLora, ExactIdxQOut, Chips>,
    pub idx_wq_b_sc: BlockFp8Scale<L21, C4QLora, ExactIdxQOut, Chips>,
    pub idx_wp: Bf16Weight<L21, C4Hidden, ExactHeads64, Chips>,
    pub hadamard_128: HbmTensor<bf16, Chips, m![IdxOut128, IdxD128]>,
    pub cand_ranks: HbmTensor<i32, Chips, m![GrpPad]>,
}

#[derive(DeviceSend)]
pub struct Exact43MoeWeights {
    pub shared_w1: BlockFp8Weight<L43, C4Hidden, C4Inter, Chips>,
    pub shared_w1_sc: BlockFp8Scale<L43, C4Hidden, C4Inter, Chips>,
    pub shared_w3: BlockFp8Weight<L43, C4Hidden, C4Inter, Chips>,
    pub shared_w3_sc: BlockFp8Scale<L43, C4Hidden, C4Inter, Chips>,
    pub shared_w2: BlockFp8Weight<L43, C4Inter, C4Hidden, Chips>,
    pub shared_w2_sc: BlockFp8Scale<L43, C4Inter, C4Hidden, Chips>,
    pub hash_table: HbmTensor<i32, Chips, m![L3, { TableMapping<HashVocab, C4SlotsPerRow> }]>,
    pub hash_gate_w: Bf16Weight<L3, C4Hidden, HashExperts, Chips>,
    pub hash_iota: HbmTensor<i32, Chips, m![HashExperts]>,
    pub hash_gu: LayeredGuE8<L3, HashExperts, Chips>,
    pub hash_dn: LayeredDnE8<L3, HashExperts, Chips>,
    pub routed_gate_w: Bf16Weight<L40, C4Hidden, C4Experts, Chips>,
    pub routed_bias: HbmTensor<f32, Chips, m![L40, C4Experts]>,
    pub routed_ranks: HbmTensor<i32, Chips, m![C4Experts]>,
    pub routed_gu: LayeredGuE8<L40, C4Experts, Chips>,
    pub routed_dn: LayeredDnE8<L40, C4Experts, Chips>,
    pub plan_c256:
        PlanBuilderE8Constants<HashExperts, HashMaxGroups, C4MaxRows, C4LocalRows, Chips>,
    pub plan_c64: PlanBuilderE8Constants<C4Experts, C4MaxGroups, C4MaxRows, C4LocalRows, Chips>,
}

#[derive(DeviceSend)]
pub struct Exact43Weights {
    pub embed: HbmTensor<bf16, Chips, m![HashVocab, C4Hidden]>,
    pub attn_sites: SiteWeightsFast<L43, C4Streams, C4Hidden, Chips>,
    pub ffn_sites: SiteWeightsFast<L43, C4Streams, C4Hidden, Chips>,
    pub attn: Exact43AttnWeights,
    pub comp: Exact43CompWeights,
    pub moe: Exact43MoeWeights,
    pub tail: Exact43TailWeights,
}

#[derive(DeviceSend)]
pub struct Exact43CompState {
    pub comp_z_512: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]>,
    pub comp_v_512: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]>,
    pub comp_z_1024: HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]>,
    pub comp_v_1024: HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]>,
    pub comp_entry: HbmTensor<bf16, Chips, m![C4LocalRows / 4, C4HeadDim]>,
    pub idx_q_bf16: Bf16Rows<C4LocalRows, ExactIdxQOut, Chips>,
    pub idx_q_fp8: HbmTensor<f8e4m3, Chips, m![C4LocalRows, IdxH64, IdxD128]>,
    pub idx_w_f32: HbmTensor<f32, Chips, m![C4LocalRows, ExactHeads64]>,
    pub idx_w_eff: HbmTensor<f32, Chips, m![C4LocalRows, IdxH64]>,
    pub c4_block_offsets: PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
}

#[derive(DeviceSend)]
pub struct Exact43State {
    pub streams: StrictStreamsHbm,
    pub streams_mid: StrictStreamsHbm,
    pub attn_cache: ManifoldSiteCache<C4LocalRows, Chips>,
    pub ffn_cache: ManifoldSiteCache<C4LocalRows, Chips>,
    pub attn_act_bf16: StrictLocalBf16,
    pub act_bf16: StrictLocalBf16,
    pub act_fp8: StrictLocalFp8,
    pub q_lora_bf16: Bf16Rows<C4LocalRows, C4QLora, Chips>,
    pub q_lora_fp8: Fp8Rows<C4LocalRows, C4QLora, Chips>,
    pub kv_a_bf16: Bf16Rows<C4LocalRows, C4HeadDim, Chips>,
    pub q_heads_bf16: Bf16Rows<C4LocalRows, ExactQOut, Chips>,
    pub q_heads_fp8: QueryFp8<C4LocalRows, ExactHeads64, C4HeadDim, Chips>,
    pub attn_grp_fp8: HbmTensor<f8e4m3, Chips, m![C4LocalRows, C4OGroups, C4Hidden]>,
    pub oa_fp8: Fp8Rows<C4LocalRows, ExactOaOut, Chips>,
    pub attn_branch_bf16: StrictLocalBf16,
    pub hash_logits_f32: HbmTensor<f32, Chips, m![C4LocalRows, HashExperts]>,
    pub routed_logits_f32: HbmTensor<f32, Chips, m![C4LocalRows, C4Experts]>,
    pub moe_weights: StrictRouteWeights,
    pub plan_ws256: PlanBuilderE8Workspace<HashMaxGroups, C4MaxRows, C4LocalRows, Chips>,
    pub plan_ws64: PlanBuilderE8Workspace<C4MaxGroups, C4MaxRows, C4LocalRows, Chips>,
    pub hash_plan: ExactHashPlan,
    pub routed_plan: ExactRoutedPlan,
    pub local_x8: StrictLocalFp8,
    pub global_x8: HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>,
    pub shared_mid_fp8: Fp8Rows<C4LocalRows, C4Inter, Chips>,
    pub shared_out_bf16: StrictLocalBf16,
    pub slots_fp8: SlotTableFp8<C4Slots, Chips>,
    pub local_global_fp8:
        HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>,
    pub exchanged_fp8: ExchangedFp8<C4LocalRows, C4Hidden>,
    pub ffn_branch_bf16: StrictLocalBf16,
    pub comp: Exact43CompState,
    pub tail_pre: HbmTensor<f32, Chips, m![C4LocalRows, TailLane]>,
    pub tail_local_bf16: StrictLocalBf16,
    pub tail_local_fp8: StrictLocalFp8,
    pub tail_global_fp8: HbmTensor<f8e4m3, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }, C4Hidden]>,
    pub local_max_f32: HbmTensor<f32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
    pub local_argmax_i32: HbmTensor<i32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
    pub gathered_max_f32: HbmTensor<f32, Chips, m![HeadPeer4, { Symbol<Pieces<C4LocalRows, 4>> }]>,
    pub gathered_argmax_i32:
        HbmTensor<i32, Chips, m![HeadPeer4, { Symbol<Pieces<C4LocalRows, 4>> }]>,
    pub global_max_f32: HbmTensor<f32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
    pub global_argmax_i32: HbmTensor<i32, Chips, m![{ Symbol<Pieces<C4LocalRows, 4>> }]>,
}

#[derive(DeviceSend)]
pub struct Exact43Rope {
    pub swa_c: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub swa_s: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub swa_cb: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub swa_sb: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub cmp_c: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub cmp_s: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub cmp_cb: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub cmp_sb: HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub idx_c: HbmTensor<f32, Chips, m![C4LocalRows, C4IndexDim / 2]>,
    pub idx_s: HbmTensor<f32, Chips, m![C4LocalRows, C4IndexDim / 2]>,
}

pub struct Exact43Input<'a> {
    pub token_ids: &'a HbmTensor<i32, Chips, m![C4LocalRows]>,
    pub rope_c_swa: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_s_swa: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_c_swa_b: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_s_swa_b: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_c_cmp: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_s_cmp: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_c_cmp_b: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_s_cmp_b: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim / 2]>,
    pub rope_c_idx: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4IndexDim / 2]>,
    pub rope_s_idx: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4IndexDim / 2]>,
    pub win_write_offsets: &'a HbmTensor<i32, Chips, m![C4LocalRows]>,
    pub block_offsets: &'a PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
    pub mask_bias: &'a MaskBiasBlocks<C4LocalRows, C4FullBlocks, Chips>,
    pub comp_ape_512: &'a HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]>,
    pub comp_ape_1024: &'a HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]>,
    pub key4_pages: &'a HbmTensor<i8, Chips, m![ExactKey4Slots, C4IndexDim / 2]>,
    pub idx_off_256: &'a IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    pub idx_off_32: &'a IndexTail32Offsets<C4LocalRows, Chips>,
    pub cand_kv_pages: &'a IndexCandKvPages<C4LocalRows, Chips>,
    pub live_local: &'a StrictLive,
    pub live_close_c4: &'a StrictLive,
    pub live_close_c128: &'a StrictLive,
    pub n_local: usize,
    pub n_idx_iters: usize,
}
