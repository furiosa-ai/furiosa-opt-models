//! Layer-indexed MoE execution: Router -> on-device `PlanBuilderE8` (overlapped behind `v17` `pdma`)
//! -> `ClusterE8` -> `SlotCombine` (`0` host syncs).

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::types::{
    C4Experts, C4GlobalRows, C4Hidden, C4Inter, C4LocalRows, C4MaxGroups, C4MaxRows,
    C4RouterGroups, C4RouterTopGroups, C4SlotRows, C4Slots, C4SlotsPerRow, Exact43Input,
    Exact43State, Exact43Weights, HashExperts, HashMaxGroups, HashVocab, L1, L3, L40, L43,
    MOE_ACT_SCALE, MOE_EXCH_SCALE, MOE_MID_SCALE, MOE_SLOT_SCALE, SHARED_MID_SCALE, SWIGLU_LIMIT,
};
use crate::ops::{
    collective::{SlotCombine, TokenDispatch},
    linear::{
        fp8::{Bf16Linear, BlockLinear},
        grouped_moe::{
            ActRows8E8, ClusterE8, CsDn, CsGu,
            cluster_nvfp4_e8::{Kh, Kq},
        },
    },
    routing::{PlanBuilderE8, TableMapping, TableRouter, route_group_plan},
};

fn run_shared(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    local_x8: &super::types::StrictLocalFp8,
    live_local: &super::types::StrictLive,
    shared_mid_fp8: &mut crate::ops::linear::fp8::Fp8Rows<C4LocalRows, C4Inter, Chips>,
) {
    BlockLinear::<C4Hidden, C4Inter, C4LocalRows, Chips>::new().forward_swiglu_fp8(
        device,
        &weights.moe.shared_w1,
        &weights.moe.shared_w1_sc,
        &weights.moe.shared_w3,
        &weights.moe.shared_w3_sc,
        layer,
        local_x8,
        1.0 / MOE_ACT_SCALE,
        SWIGLU_LIMIT,
        SHARED_MID_SCALE,
        live_local,
        shared_mid_fp8,
    );
}

fn run_combine(device: &mut Device, state: &mut Exact43State, input: &Exact43Input<'_>) {
    let slots_3d: HbmTensor<f8e4m3, Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]> = unsafe {
        state
            .slots_fp8
            .view()
            .reshape::<Chips, m![C4SlotRows, C4SlotsPerRow, C4Hidden]>()
            .alias()
    };
    let moe_w: HbmTensor<f32, Chips, m![C4GlobalRows, 16]> = unsafe {
        state
            .moe_weights
            .view()
            .reshape::<Chips, m![C4GlobalRows, 16]>()
            .alias()
    };
    SlotCombine::<C4SlotRows, C4SlotsPerRow, C4Hidden, C4LocalRows, Chips>::new()
        .fp8_rows_n::<C4GlobalRows>(
            device,
            &slots_3d,
            &moe_w,
            input.n_local,
            MOE_EXCH_SCALE / MOE_SLOT_SCALE,
            &mut state.local_global_fp8,
        );
}

pub fn run_hash_moe(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    state: &mut Exact43State,
    input: &Exact43Input<'_>,
    mut extra_pdma_work: impl FnMut(
        &mut Device,
        &crate::ops::linear::fp8::Fp8Rows<C4LocalRows, super::types::C4QLora, Chips>,
        &super::types::StrictLocalBf16,
        &mut super::types::Exact43CompState,
    ),
) {
    let table: HbmTensor<i32, Chips, TableMapping<HashVocab, C4SlotsPerRow>> = unsafe {
        weights
            .moe
            .hash_table
            .view()
            .tile::<m![L3], 1, m![L3 = 1 # 3, { TableMapping<HashVocab, C4SlotsPerRow> }]>(layer)
            .alias()
    };

    let pb = PlanBuilderE8::<
        HashExperts,
        HashMaxGroups,
        C4MaxRows,
        C4LocalRows,
        C4SlotsPerRow,
        C4SlotRows,
    >::new();
    Bf16Linear::<C4Hidden, HashExperts, C4LocalRows, Chips>::new().forward(
        device,
        &weights.moe.hash_gate_w,
        layer,
        &state.act_bf16,
        input.live_local,
        1.0,
        &mut state.hash_logits_f32,
    );
    TableRouter::<C4SlotsPerRow, HashVocab, { super::super::ROUTED_SCALE }, Chips, _>::new(&table)
        .route_plan::<C4LocalRows, HashExperts, HashMaxGroups, C4MaxRows>(
        device,
        input.token_ids,
        &state.hash_logits_f32,
        &weights.moe.hash_iota,
        &weights.moe.plan_c256,
        &mut state.plan_ws256,
        input.live_local,
    );
    pb.bcast_keys_pdma(device, &mut state.plan_ws256);

    let mut gu0 = CsGu::<Chips>::new();
    let mut dn0 = CsDn::<Chips>::new();
    TokenDispatch::<C4LocalRows, C4Hidden>::new().dispatch_prefix_n(
        device,
        &state.local_x8,
        input.n_local,
        &mut state.global_x8,
        |dev| {
            run_shared(
                dev,
                weights,
                layer,
                &state.local_x8,
                input.live_local,
                &mut state.shared_mid_fp8,
            );
            pb.build_plan::<L1>(
                dev,
                &weights.moe.plan_c256,
                &mut state.plan_ws256,
                input.live_local,
                0,
                &mut state.hash_plan,
            );
            ClusterE8::new().preload_g0::<L3, L1, HashExperts, HashMaxGroups, C4MaxRows, Chips>(
                dev,
                &weights.moe.hash_gu,
                &weights.moe.hash_dn,
                layer,
                &state.hash_plan,
                0,
                &mut gu0,
                &mut dn0,
            );
            extra_pdma_work(
                dev,
                &state.q_lora_fp8,
                &state.attn_act_bf16,
                &mut state.comp,
            );
        },
    );
    pb.bcast_weights_pdma(device, &mut state.plan_ws256, &mut state.moe_weights);
    let x8: ActRows8E8<C4GlobalRows, Chips> = unsafe {
        state
            .global_x8
            .view()
            .reshape::<Chips, m![C4GlobalRows, Kh / 8, Kh % 8, Kq]>()
            .alias()
    };
    ClusterE8::new()
        .forward_exact::<L3, L1, HashExperts, HashMaxGroups, C4MaxRows, C4GlobalRows, C4Slots, Chips>(
            device,
            &weights.moe.hash_gu,
            &weights.moe.hash_dn,
            layer,
            &x8,
            &state.hash_plan,
            0,
            gu0,
            dn0,
            MOE_MID_SCALE,
            MOE_SLOT_SCALE,
            &mut state.slots_fp8,
        );
    run_combine(device, state, input);
}

pub fn run_routed_moe(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    r_idx: usize,
    state: &mut Exact43State,
    input: &Exact43Input<'_>,
    mut extra_pdma_work: impl FnMut(
        &mut Device,
        &crate::ops::linear::fp8::Fp8Rows<C4LocalRows, super::types::C4QLora, Chips>,
        &super::types::StrictLocalBf16,
        &mut super::types::Exact43CompState,
    ),
) {
    let bias: HbmTensor<f32, Chips, m![C4Experts]> = unsafe {
        weights
            .moe
            .routed_bias
            .view()
            .tile::<m![L40], 1, m![L40 = 1 # 40, C4Experts]>(r_idx)
            .alias()
    };

    let pb = PlanBuilderE8::<
        C4Experts,
        C4MaxGroups,
        C4MaxRows,
        C4LocalRows,
        C4SlotsPerRow,
        C4SlotRows,
    >::new();
    Bf16Linear::<C4Hidden, C4Experts, C4LocalRows, Chips>::new().forward(
        device,
        &weights.moe.routed_gate_w,
        r_idx,
        &state.act_bf16,
        input.live_local,
        1.0,
        &mut state.routed_logits_f32,
    );
    route_group_plan::<
        C4Experts,
        C4RouterGroups,
        C4RouterTopGroups,
        C4SlotsPerRow,
        C4MaxGroups,
        C4MaxRows,
        C4LocalRows,
        { super::super::ROUTED_SCALE },
    >(
        device,
        &bias,
        &weights.moe.routed_ranks,
        &state.routed_logits_f32,
        &weights.moe.plan_c64,
        &mut state.plan_ws64,
        input.live_local,
    );
    pb.bcast_keys_pdma(device, &mut state.plan_ws64);

    let mut gu0 = CsGu::<Chips>::new();
    let mut dn0 = CsDn::<Chips>::new();
    TokenDispatch::<C4LocalRows, C4Hidden>::new().dispatch_prefix_n(
        device,
        &state.local_x8,
        input.n_local,
        &mut state.global_x8,
        |dev| {
            run_shared(
                dev,
                weights,
                layer,
                &state.local_x8,
                input.live_local,
                &mut state.shared_mid_fp8,
            );
            pb.build_plan::<L1>(
                dev,
                &weights.moe.plan_c64,
                &mut state.plan_ws64,
                input.live_local,
                0,
                &mut state.routed_plan,
            );
            ClusterE8::new().preload_g0::<L40, L1, C4Experts, C4MaxGroups, C4MaxRows, Chips>(
                dev,
                &weights.moe.routed_gu,
                &weights.moe.routed_dn,
                r_idx,
                &state.routed_plan,
                0,
                &mut gu0,
                &mut dn0,
            );
            extra_pdma_work(
                dev,
                &state.q_lora_fp8,
                &state.attn_act_bf16,
                &mut state.comp,
            );
        },
    );
    pb.bcast_weights_pdma(device, &mut state.plan_ws64, &mut state.moe_weights);
    let x8: ActRows8E8<C4GlobalRows, Chips> = unsafe {
        state
            .global_x8
            .view()
            .reshape::<Chips, m![C4GlobalRows, Kh / 8, Kh % 8, Kq]>()
            .alias()
    };
    ClusterE8::new()
        .forward_exact::<L40, L1, C4Experts, C4MaxGroups, C4MaxRows, C4GlobalRows, C4Slots, Chips>(
            device,
            &weights.moe.routed_gu,
            &weights.moe.routed_dn,
            r_idx,
            &x8,
            &state.routed_plan,
            0,
            gu0,
            dn0,
            MOE_MID_SCALE,
            MOE_SLOT_SCALE,
            &mut state.slots_fp8,
        );
    run_combine(device, state, input);
}

pub fn run_shared_down(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    shared_mid_fp8: &crate::ops::linear::fp8::Fp8Rows<C4LocalRows, C4Inter, Chips>,
    live_local: &super::types::StrictLive,
    shared_out: &mut super::types::StrictLocalBf16,
) {
    BlockLinear::<C4Inter, C4Hidden, C4LocalRows, Chips>::new().forward_layer_scaled::<L43>(
        device,
        &weights.moe.shared_w2,
        &weights.moe.shared_w2_sc,
        layer,
        shared_mid_fp8,
        1.0 / SHARED_MID_SCALE,
        live_local,
        shared_out,
    );
}
