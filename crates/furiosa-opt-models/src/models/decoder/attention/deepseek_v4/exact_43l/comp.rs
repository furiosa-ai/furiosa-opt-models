//! Layer-indexed `C128` and `C4` online KV compressors and `C4` `Key4` indexer.

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::types::{
    ACT_FP8_SCALE, C4FullBlocks, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4LocalRows,
    C4QLora, Exact43CompState, Exact43Input, Exact43Weights, ExactCompC4Out, ExactHeads64,
    ExactIdxQOut, ExactKey4Slots, INDEX_WEIGHT_SCALE, INV_ACT_FP8_SCALE, L20, L21, StrictLocalBf16,
};
use crate::ops::{
    attention::sparse::{
        BatchedIndexSelect, IndexPrep, IndexQueryFp8, PagedKey4Blocks, PagedKey4Blocks256,
        PoolCompress,
        batched::{Half64, IdxD128, IdxH64, Key4Page, Key4Super256, PoolHalf2},
    },
    linear::fp8::{Bf16Linear, BlockLinear, Fp8Rows},
};

axes![C4Rotary = 64];

pub fn run_c128_comp(
    device: &mut Device,
    weights: &Exact43Weights,
    c128_idx: usize,
    attn_act: &StrictLocalBf16,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
) {
    let norm: HbmTensor<bf16, Chips, m![C4HeadDim]> = unsafe {
        weights
            .comp
            .c128_norm
            .view()
            .tile::<m![L20], 1, m![L20 = 1 # 20, C4HeadDim]>(c128_idx)
            .alias()
    };
    Bf16Linear::<C4Hidden, C4HeadDim, C4LocalRows, Chips>::new().forward_pair(
        device,
        &weights.comp.c128_wgate,
        &weights.comp.c128_wkv,
        c128_idx,
        attn_act,
        input.live_close_c128,
        1.0,
        1.0,
        &mut comp.comp_z_512,
        &mut comp.comp_v_512,
    );
    PoolCompress::<128, C4LocalRows, C4HeadDim, Chips>::new().fold_single(
        device,
        &comp.comp_z_512,
        &comp.comp_v_512,
        input.comp_ape_512,
        &norm,
        input.live_close_c128,
        &mut comp.comp_entry,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_c4_prepq(
    device: &mut Device,
    weights: &Exact43Weights,
    c4_idx: usize,
    q_lora_fp8: &Fp8Rows<C4LocalRows, C4QLora, Chips>,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
) {
    BlockLinear::<C4QLora, ExactIdxQOut, C4LocalRows, Chips>::new().forward_layer_scaled(
        device,
        &weights.comp.idx_wq_b,
        &weights.comp.idx_wq_b_sc,
        c4_idx,
        q_lora_fp8,
        INV_ACT_FP8_SCALE,
        input.live_local,
        &mut comp.idx_q_bf16,
    );
}

pub fn run_c4_rot(
    device: &mut Device,
    weights: &Exact43Weights,
    c4_idx: usize,
    attn_act: &StrictLocalBf16,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
) {
    Bf16Linear::<C4Hidden, ExactHeads64, C4LocalRows, Chips>::new().forward(
        device,
        &weights.comp.idx_wp,
        c4_idx,
        attn_act,
        input.live_local,
        INDEX_WEIGHT_SCALE,
        &mut comp.idx_w_f32,
    );
    let iq_in: HbmTensor<bf16, Chips, m![C4LocalRows, IdxH64, IdxD128]> = unsafe {
        comp.idx_q_bf16
            .view()
            .reshape::<Chips, m![C4LocalRows, IdxH64, IdxD128]>()
            .alias()
    };
    let rc128: HbmTensor<f32, Chips, m![C4LocalRows, Half64]> = unsafe {
        input
            .rope_c_idx
            .view()
            .reshape::<Chips, m![C4LocalRows, Half64]>()
            .alias()
    };
    let rs128: HbmTensor<f32, Chips, m![C4LocalRows, Half64]> = unsafe {
        input
            .rope_s_idx
            .view()
            .reshape::<Chips, m![C4LocalRows, Half64]>()
            .alias()
    };
    let iw_in: HbmTensor<f32, Chips, m![C4LocalRows, IdxH64]> = unsafe {
        comp.idx_w_f32
            .view()
            .reshape::<Chips, m![C4LocalRows, IdxH64]>()
            .alias()
    };
    IndexPrep::<C4LocalRows, Chips>::new().forward(
        device,
        &iq_in,
        &rc128,
        &rs128,
        &weights.comp.hadamard_128,
        &iw_in,
        input.live_local,
        ACT_FP8_SCALE,
        &mut comp.idx_q_fp8,
        &mut comp.idx_w_eff,
    );
}

pub fn run_c4_pool(
    device: &mut Device,
    weights: &Exact43Weights,
    c4_idx: usize,
    attn_act: &StrictLocalBf16,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
) {
    let norm: HbmTensor<bf16, Chips, m![C4HeadDim]> = unsafe {
        weights
            .comp
            .c4_norm
            .view()
            .tile::<m![L21], 1, m![L21 = 1 # 21, C4HeadDim]>(c4_idx)
            .alias()
    };
    Bf16Linear::<C4Hidden, ExactCompC4Out, C4LocalRows, Chips>::new().forward_pair(
        device,
        &weights.comp.c4_wgate,
        &weights.comp.c4_wkv,
        c4_idx,
        attn_act,
        input.live_close_c4,
        1.0,
        1.0,
        &mut comp.comp_z_1024,
        &mut comp.comp_v_1024,
    );
    let z_h: HbmTensor<f32, Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]> = unsafe {
        comp.comp_z_1024
            .view()
            .reshape::<Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]>()
            .alias()
    };
    let v_h: HbmTensor<f32, Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]> = unsafe {
        comp.comp_v_1024
            .view()
            .reshape::<Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]>()
            .alias()
    };
    let a_h: HbmTensor<f32, Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]> = unsafe {
        input
            .comp_ape_1024
            .view()
            .reshape::<Chips, m![C4LocalRows, PoolHalf2, C4HeadDim]>()
            .alias()
    };
    PoolCompress::<4, C4LocalRows, C4HeadDim, Chips>::new().fold_halves(
        device,
        &z_h,
        &v_h,
        &a_h,
        &norm,
        input.live_close_c4,
        &mut comp.comp_entry,
    );
}

pub fn run_c4_waves(
    device: &mut Device,
    weights: &Exact43Weights,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
    w_start: usize,
    w_end: usize,
) {
    let idx_q_sel: IndexQueryFp8<C4LocalRows, ExactHeads64, C4IndexDim, Chips> = unsafe {
        comp.idx_q_fp8
            .view()
            .reshape::<Chips, m![C4LocalRows, ExactHeads64, C4IndexDim]>()
            .alias()
    };
    let keys_256: PagedKey4Blocks256<ExactKey4Slots, C4IndexDim, Chips> = unsafe {
        input
            .key4_pages
            .view()
            .reshape::<Chips, m![ExactKey4Slots / 256, Key4Super256, C4IndexDim / 2]>()
            .alias()
    };
    let keys_32: PagedKey4Blocks<ExactKey4Slots, C4IndexDim, Chips> = unsafe {
        input
            .key4_pages
            .view()
            .reshape::<Chips, m![ExactKey4Slots / 32, Key4Page, C4IndexDim / 2]>()
            .alias()
    };
    BatchedIndexSelect::<ExactHeads64, C4IndexDim, C4LocalRows, Chips>::new()
        .score_topk_waves::<ExactKey4Slots, C4FullIters, C4Rotary, C4FullBlocks>(
            device,
            &idx_q_sel,
            &keys_256,
            &keys_32,
            input.idx_off_256,
            input.idx_off_32,
            input.cand_kv_pages,
            &weights.comp.cand_ranks,
            w_start,
            w_end,
            INDEX_WEIGHT_SCALE,
            &mut comp.c4_block_offsets,
        );
}

pub fn run_c4_index(
    device: &mut Device,
    weights: &Exact43Weights,
    comp: &mut Exact43CompState,
    input: &Exact43Input<'_>,
) {
    let n_rows = input.live_local.extent::<m![C4LocalRows]>();
    let waves = (n_rows + 127) / 128;
    run_c4_waves(device, weights, comp, input, 0, waves);
}
