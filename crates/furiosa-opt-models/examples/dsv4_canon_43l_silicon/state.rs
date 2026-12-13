//! Zero-initialized device state allocation and `30,072`-page `43`-lane KV pool.

use furiosa_opt_models::{
    models::decoder::attention::deepseek_v4::{
        Chips,
        exact_43l::{
            C4LocalRows, C4MaxRows, Exact43State, KvPoolSlots, L1,
            types::{Exact43CompState, ExactHashPlan, ExactRoutedPlan, KvPool43},
        },
    },
    ops::{
        hyper::ManifoldSiteCache, linear::grouped_moe::DispatchPlanE8,
        routing::PlanBuilderE8Workspace,
    },
};
use furiosa_opt_std::prelude::*;

use crate::pack::NUM_CHIPS;

pub async fn alloc_zero_dev<D: Scalar, C: M, E: M>(device: &mut Device) -> HbmTensor<D, C, E> {
    let bytes = D::size_in_bytes_from_length(E::SIZE);
    let host = HostBuffer::zero(NUM_CHIPS * bytes);
    let mut buf = HbmBuffer::alloc(device, bytes).expect("HbmBuffer::alloc");
    device
        .pdma
        .to_hbm([(host.slice(..).unwrap(), buf.slice_mut(.., ..).unwrap())])
        .await
        .unwrap();
    HbmTensor::try_from(buf).unwrap()
}

pub async fn alloc_shared_zero<D: Scalar, C: M, E: M>(device: &mut Device) -> HbmTensor<D, C, E> {
    let bytes = D::size_in_bytes_from_length(E::SIZE);
    let host = HostBuffer::zero(NUM_CHIPS * bytes);
    let mut buf = HbmBuffer::alloc_shared(device, bytes).expect("HbmBuffer::alloc_shared");
    device
        .pdma
        .to_hbm([(host.slice(..).unwrap(), buf.slice_mut(.., ..).unwrap())])
        .await
        .unwrap();
    HbmTensor::try_from(buf).unwrap()
}

async fn alloc_site_cache(device: &mut Device) -> ManifoldSiteCache<C4LocalRows, Chips> {
    ManifoldSiteCache {
        hc_logits: alloc_zero_dev(device).await,
        pre: alloc_zero_dev(device).await,
        mix_w: alloc_zero_dev(device).await,
    }
}

async fn alloc_plan_ws<G: AxisName>(
    device: &mut Device,
) -> PlanBuilderE8Workspace<G, C4MaxRows, C4LocalRows, Chips> {
    PlanBuilderE8Workspace {
        local_keys: alloc_shared_zero(device).await,
        local_w16: alloc_shared_zero(device).await,
        global_keys: alloc_shared_zero(device).await,
        gather_ws: alloc_zero_dev(device).await,
        scatter_ws: alloc_zero_dev(device).await,
        words_ws: alloc_zero_dev(device).await,
    }
}

async fn alloc_plan<G: AxisName>(device: &mut Device) -> DispatchPlanE8<L1, G, C4MaxRows, Chips> {
    DispatchPlanE8 {
        active_groups: alloc_zero_dev(device).await,
        gu_offsets: alloc_zero_dev(device).await,
        dn_offsets: alloc_zero_dev(device).await,
        gather_offsets: alloc_zero_dev(device).await,
        scatter_offsets: alloc_zero_dev(device).await,
        row_lens: alloc_zero_dev(device).await,
        group_quarters: alloc_zero_dev(device).await,
        group_blocks: alloc_zero_dev(device).await,
    }
}

pub async fn alloc_kv_pool(device: &mut Device) -> KvPool43 {
    let lane_bytes = KvPoolSlots::SIZE * 512;
    let total_bytes = 43 * lane_bytes;
    let mut buf = HbmBuffer::alloc(device, total_bytes).expect("alloc 30072-page 43-lane KvPool43");
    // Zero-clear active window pages 0..1024 on all 43 lanes so masked FP8 slots never hold NaN (0x7F/0xFF).
    let clear_bytes = 1024 * 32 * 512;
    let zeros = HostBuffer::zero(NUM_CHIPS * clear_bytes);
    for l in 0..43 {
        let off = l * lane_bytes;
        device
            .pdma
            .to_hbm([(
                zeros.slice(..).unwrap(),
                buf.slice_mut(.., off..off + clear_bytes).unwrap(),
            )])
            .await
            .unwrap();
    }
    HbmTensor::try_from(buf).unwrap()
}

pub async fn alloc_state(device: &mut Device) -> Exact43State {
    let hash_plan: ExactHashPlan = alloc_plan(device).await;
    let routed_plan: ExactRoutedPlan = alloc_plan(device).await;
    Exact43State {
        streams: alloc_zero_dev(device).await,
        streams_mid: alloc_zero_dev(device).await,
        attn_cache: alloc_site_cache(device).await,
        ffn_cache: alloc_site_cache(device).await,
        attn_act_bf16: alloc_zero_dev(device).await,
        act_bf16: alloc_zero_dev(device).await,
        act_fp8: alloc_zero_dev(device).await,
        q_lora_bf16: alloc_zero_dev(device).await,
        q_lora_fp8: alloc_zero_dev(device).await,
        kv_a_bf16: alloc_zero_dev(device).await,
        q_heads_bf16: alloc_zero_dev(device).await,
        q_heads_fp8: alloc_zero_dev(device).await,
        attn_grp_fp8: alloc_zero_dev(device).await,
        oa_fp8: alloc_zero_dev(device).await,
        attn_branch_bf16: alloc_zero_dev(device).await,
        hash_logits_f32: alloc_zero_dev(device).await,
        routed_logits_f32: alloc_zero_dev(device).await,
        moe_weights: alloc_shared_zero(device).await,
        plan_ws256: alloc_plan_ws(device).await,
        plan_ws64: alloc_plan_ws(device).await,
        hash_plan,
        routed_plan,
        local_x8: alloc_shared_zero(device).await,
        global_x8: alloc_shared_zero(device).await,
        shared_mid_fp8: alloc_zero_dev(device).await,
        shared_out_bf16: alloc_zero_dev(device).await,
        slots_fp8: alloc_zero_dev(device).await,
        local_global_fp8: alloc_shared_zero(device).await,
        exchanged_fp8: alloc_shared_zero(device).await,
        ffn_branch_bf16: alloc_zero_dev(device).await,
        comp: Exact43CompState {
            comp_z_512: alloc_zero_dev(device).await,
            comp_v_512: alloc_zero_dev(device).await,
            comp_z_1024: alloc_zero_dev(device).await,
            comp_v_1024: alloc_zero_dev(device).await,
            comp_entry: alloc_zero_dev(device).await,
            idx_q_bf16: alloc_zero_dev(device).await,
            idx_q_fp8: alloc_zero_dev(device).await,
            idx_w_f32: alloc_zero_dev(device).await,
            idx_w_eff: alloc_zero_dev(device).await,
            c4_block_offsets: alloc_zero_dev(device).await,
        },
        tail_pre: alloc_zero_dev(device).await,
        tail_local_bf16: alloc_zero_dev(device).await,
        tail_local_fp8: alloc_shared_zero(device).await,
        tail_global_fp8: alloc_shared_zero(device).await,
        local_max_f32: alloc_shared_zero(device).await,
        local_argmax_i32: alloc_shared_zero(device).await,
        gathered_max_f32: alloc_shared_zero(device).await,
        gathered_argmax_i32: alloc_shared_zero(device).await,
        global_max_f32: alloc_zero_dev(device).await,
        global_argmax_i32: alloc_zero_dev(device).await,
    }
}

pub fn free_hbm_gib(device: &mut Device) -> f64 {
    let mut lo = 0usize;
    let mut hi = 48 * 1024usize;
    while lo + 16 < hi {
        let mid = (lo + hi) / 2;
        if let Ok(b) = HbmBuffer::alloc(device, mid * 1024 * 1024) {
            drop(b);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo as f64 / 1024.0
}
