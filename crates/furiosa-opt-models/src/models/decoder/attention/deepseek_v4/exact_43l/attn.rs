//! Layer-indexed DP-attention (`BlockLinear` + `RotaryQuant` + `SparseAttend`).

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::types::{
    ACT_FP8_SCALE, ATTN_SCALE_1_OVER_SQRT_512, C4FullBlocks, C4HeadDim, C4Hidden, C4LocalRows,
    C4OGroups, C4OLora, C4QLora, Exact43Input, Exact43State, Exact43Weights, ExactHeads64,
    ExactOaOut, ExactQOut, INV_ACT_FP8_SCALE, KV_SCALE, KvPool43, KvPoolSlots, L43,
};
use crate::ops::{
    attention::sparse::{
        PagedLatentBlocks, RotaryQuant, SparseAttend,
        batched::{AttendKvTile, AttendMaskTile, AttendQTile, KvPage32, RotaryQTile, RotaryRTile},
    },
    linear::fp8::{BlockLinear, RmsQuant, block_fused::GroupedWdm, block_outcl::OutClWeightDm},
};

pub fn preload_wqb(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    wqb_dm: &mut OutClWeightDm<C4QLora, ExactQOut, Chips>,
) {
    BlockLinear::<C4QLora, ExactQOut, C4LocalRows, Chips>::new().preload_outcl_w(
        device,
        &weights.attn.wq_b,
        layer,
        wqb_dm,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn run_attn<const BLOCKS: usize, const IS_SWA: bool, const PRELOADED: bool>(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    kv_pool: &mut KvPool43,
    state: &mut Exact43State,
    input: &Exact43Input<'_>,
    mut wqb_dm: OutClWeightDm<C4QLora, ExactQOut, Chips>,
    on_wob_last_wave: impl FnMut(&mut Device),
) {
    let inv_kv_scale = 1.0 / KV_SCALE;
    let base_qk_scale = ATTN_SCALE_1_OVER_SQRT_512 * inv_kv_scale;
    let eps = f32::from_bits(super::super::EPSILON as u32);
    let (rope_c, rope_s, rope_c_b, rope_s_b) = if const { IS_SWA } {
        (
            input.rope_c_swa,
            input.rope_s_swa,
            input.rope_c_swa_b,
            input.rope_s_swa_b,
        )
    } else {
        (
            input.rope_c_cmp,
            input.rope_s_cmp,
            input.rope_c_cmp_b,
            input.rope_s_cmp_b,
        )
    };

    let q_norm: HbmTensor<bf16, Chips, m![C4QLora]> = unsafe {
        weights
            .attn
            .q_norm
            .view()
            .tile::<m![L43], 1, m![L43 = 1 # 43, C4QLora]>(layer)
            .alias()
    };
    let kv_norm: HbmTensor<bf16, Chips, m![C4HeadDim]> = unsafe {
        weights
            .attn
            .kv_norm
            .view()
            .tile::<m![L43], 1, m![L43 = 1 # 43, C4HeadDim]>(layer)
            .alias()
    };
    let attn_sink: HbmTensor<f32, Chips, m![ExactHeads64]> = unsafe {
        weights
            .attn
            .attn_sink
            .view()
            .tile::<m![L43], 1, m![L43 = 1 # 43, ExactHeads64]>(layer)
            .alias()
    };

    BlockLinear::<C4Hidden, C4QLora, C4LocalRows, Chips>::new()
        .forward_pair_half::<L43, C4HeadDim>(
            device,
            &weights.attn.wq_a,
            &weights.attn.wq_a_sc,
            &weights.attn.wkv,
            &weights.attn.wkv_sc,
            layer,
            &state.act_fp8,
            INV_ACT_FP8_SCALE,
            input.live_local,
            &mut state.q_lora_bf16,
            &mut state.kv_a_bf16,
        );

    if const { !PRELOADED } {
        preload_wqb(device, weights, layer, &mut wqb_dm);
    }

    RotaryQuant::<C4LocalRows, C4HeadDim, Chips>::new().append_kv_layer::<L43, KvPoolSlots>(
        device,
        &state.kv_a_bf16,
        &kv_norm,
        rope_c,
        rope_s,
        input.win_write_offsets,
        input.live_local,
        eps,
        KV_SCALE,
        layer,
        kv_pool,
    );
    let kv_layer: HbmTensor<f8e4m3, Chips, m![KvPoolSlots, C4HeadDim]> = unsafe {
        kv_pool
            .view()
            .tile::<m![L43], 1, m![L43 = 1 # 43, KvPoolSlots, C4HeadDim]>(layer)
            .alias()
    };
    RmsQuant::<C4LocalRows, C4QLora, Chips>::new().forward_scaled(
        device,
        &state.q_lora_bf16,
        &q_norm,
        input.live_local,
        eps,
        ACT_FP8_SCALE,
        &mut state.q_lora_fp8,
    );

    let wqb_sw = BlockLinear::<C4QLora, ExactQOut, C4LocalRows, Chips>::new().load_outcl_scales(
        device,
        &weights.attn.wq_b_sc,
        layer,
    );
    let mut rq0 = RotaryQTile::<ExactHeads64, C4HeadDim, Chips>::new();
    let mut rc0 = RotaryRTile::<C4HeadDim, Chips>::new();
    let mut rs0 = RotaryRTile::<C4HeadDim, Chips>::new();
    BlockLinear::<C4QLora, ExactQOut, C4LocalRows, Chips>::new().forward_preloaded_hook(
        device,
        wqb_dm,
        wqb_sw,
        &state.q_lora_fp8,
        INV_ACT_FP8_SCALE,
        input.live_local,
        &mut state.q_heads_bf16,
        |dev, q_bf| {
            let q3d: HbmTensor<bf16, Chips, m![C4LocalRows, ExactHeads64, C4HeadDim]> = unsafe {
                q_bf.view()
                    .reshape::<Chips, m![C4LocalRows, ExactHeads64, C4HeadDim]>()
                    .alias()
            };
            RotaryQuant::<C4LocalRows, C4HeadDim, Chips>::new().preload_q0_into::<ExactHeads64>(
                dev, &q3d, rope_c, rope_s, &mut rq0, &mut rc0, &mut rs0,
            );
        },
    );

    let q_heads_3d: HbmTensor<bf16, Chips, m![C4LocalRows, ExactHeads64, C4HeadDim]> = unsafe {
        state
            .q_heads_bf16
            .view()
            .reshape::<Chips, m![C4LocalRows, ExactHeads64, C4HeadDim]>()
            .alias()
    };
    let kv_blocks: PagedLatentBlocks<KvPoolSlots, C4HeadDim, Chips> = unsafe {
        kv_layer
            .view()
            .reshape::<Chips, m![KvPoolSlots / 32, KvPage32, C4HeadDim]>()
            .alias()
    };
    let mut aq0 = AttendQTile::<ExactHeads64, C4HeadDim, Chips>::new();
    let mut akv0 = AttendKvTile::<C4HeadDim, Chips>::new();
    let mut am0 = AttendMaskTile::<Chips>::new();
    RotaryQuant::<C4LocalRows, C4HeadDim, Chips>::new().quant_preloaded::<ExactHeads64>(
        device,
        rq0,
        rc0,
        rs0,
        &q_heads_3d,
        rope_c,
        rope_s,
        input.live_local,
        eps,
        ACT_FP8_SCALE,
        &mut state.q_heads_fp8,
        |dev, q_f8| {
            SparseAttend::<C4LocalRows, ExactHeads64, C4HeadDim, Chips>::new().preload_wave0_into(
                dev,
                q_f8,
                &kv_blocks,
                input.block_offsets,
                input.mask_bias,
                &mut aq0,
                &mut akv0,
                &mut am0,
            );
        },
    );

    let mut woa_dm = GroupedWdm::<C4Hidden, C4OLora, C4OGroups, Chips>::new();
    SparseAttend::<C4LocalRows, ExactHeads64, C4HeadDim, Chips>::new()
        .forward_fp8_preloaded::<KvPoolSlots, C4FullBlocks, C4OGroups, C4Hidden, BLOCKS, _>(
            device,
            aq0,
            akv0,
            am0,
            &state.q_heads_fp8,
            &attn_sink,
            &kv_blocks,
            input.block_offsets,
            input.mask_bias,
            rope_c_b,
            rope_s_b,
            input.live_local,
            base_qk_scale * INV_ACT_FP8_SCALE,
            inv_kv_scale * ACT_FP8_SCALE,
            &mut state.attn_grp_fp8,
            |dev| {
                BlockLinear::<C4Hidden, C4OLora, C4LocalRows, Chips>::new()
                    .preload_grouped::<L43, C4OGroups>(dev, &weights.attn.wo_a, layer, &mut woa_dm);
            },
        );

    let mut wob_dm = OutClWeightDm::<ExactOaOut, C4Hidden, Chips>::new();
    BlockLinear::<C4Hidden, C4OLora, C4LocalRows, Chips>::new()
        .forward_grouped::<L43, C4OGroups, ExactOaOut, _>(
            device,
            woa_dm,
            &weights.attn.wo_a_sc,
            layer,
            &state.attn_grp_fp8,
            INV_ACT_FP8_SCALE,
            ACT_FP8_SCALE,
            input.live_local,
            &mut state.oa_fp8,
            |dev| {
                BlockLinear::<ExactOaOut, C4Hidden, C4LocalRows, Chips>::new().preload_outcl_w(
                    dev,
                    &weights.attn.wo_b,
                    layer,
                    &mut wob_dm,
                );
            },
        );

    let wob_sw = BlockLinear::<ExactOaOut, C4Hidden, C4LocalRows, Chips>::new().load_outcl_scales(
        device,
        &weights.attn.wo_b_sc,
        layer,
    );
    let mut on_wob = on_wob_last_wave;
    BlockLinear::<ExactOaOut, C4Hidden, C4LocalRows, Chips>::new().forward_preloaded_hook(
        device,
        wob_dm,
        wob_sw,
        &state.oa_fp8,
        INV_ACT_FP8_SCALE,
        input.live_local,
        &mut state.attn_branch_bf16,
        |dev, _| on_wob(dev),
    );
}
