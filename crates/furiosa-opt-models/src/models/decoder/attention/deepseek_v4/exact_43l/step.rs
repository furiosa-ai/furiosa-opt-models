//! Single rolled 4-chip `#[device]` entry point for full `43L + Tail` (`dsv4_exact_43l`).

use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::attn::{preload_wqb, run_attn};
use super::comp::{
    run_c4_index, run_c4_pool, run_c4_prepq, run_c4_rot, run_c4_waves, run_c128_comp,
};
use super::embed::run_embed;
use super::moe::{run_hash_moe, run_routed_moe, run_shared_down};
use super::tail::run_tail;
use super::types::{
    ACT_FP8_SCALE, C4FullBlocks, C4FullIters, C4HeadDim, C4Hidden, C4IndexDim, C4LocalRows,
    C4QLora, C4Streams, Exact43CompState, Exact43Input, Exact43Rope, Exact43State, Exact43Weights,
    ExactCompC4Out, ExactKey4Slots, ExactQOut, KvPool43, L43, MOE_ACT_SCALE, MOE_EXCH_SCALE,
    StrictLive,
};
use crate::ops::{
    attention::sparse::{
        IndexCandKvPages, IndexSuper256Offsets, IndexTail32Offsets, MaskBiasBlocks,
        PageBlockOffsets,
    },
    collective::PeerExchange,
    hyper::{FastW32Dm, ManifoldSite},
    linear::fp8::block_outcl::OutClWeightDm,
};

fn run_bridge_intra(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    state: &mut Exact43State,
    input: &Exact43Input<'_>,
    bridge_w: FastW32Dm<C4Streams, C4Hidden, Chips>,
) {
    ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().bridge_fp8_preloaded(
        device,
        bridge_w,
        &state.streams,
        &state.attn_branch_bf16,
        &state.attn_cache,
        &weights.ffn_sites,
        layer,
        input.live_local,
        MOE_ACT_SCALE,
        &mut state.streams_mid,
        &mut state.ffn_cache,
        &mut state.act_bf16,
        &mut state.local_x8,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_bridge_inter(
    device: &mut Device,
    weights: &Exact43Weights,
    layer: usize,
    next_layer: usize,
    state: &mut Exact43State,
    input: &Exact43Input<'_>,
    mut work1: impl FnMut(&mut Device, &mut Exact43CompState),
    on_before_sinkhorn: impl FnMut(&mut Device),
) {
    let shared_mid = &state.shared_mid_fp8;
    let comp = &mut state.comp;
    PeerExchange::<C4LocalRows, C4Hidden>::new().exchange_bridge::<L43, C4Streams>(
        device,
        &state.local_global_fp8,
        &mut state.shared_out_bf16,
        &state.streams_mid,
        &state.ffn_cache,
        &weights.attn_sites,
        next_layer,
        input.live_local,
        input.n_local,
        1.0 / MOE_EXCH_SCALE,
        ACT_FP8_SCALE,
        &mut state.exchanged_fp8,
        &mut state.streams,
        &mut state.attn_cache,
        &mut state.attn_act_bf16,
        &mut state.act_fp8,
        |dev, sh| run_shared_down(dev, weights, layer, shared_mid, input.live_local, sh),
        |dev| work1(dev, comp),
        on_before_sinkhorn,
    );
}

#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn dsv4_exact_43l(
    device: &mut Device,
    weights: &Exact43Weights,
    kv_pool: &mut KvPool43,
    state: &mut Exact43State,
    token_ids: &HbmTensor<i32, Chips, m![C4LocalRows]>,
    rope: &Exact43Rope,
    win_write_offsets: &HbmTensor<i32, Chips, m![C4LocalRows]>,
    block_offsets: &PageBlockOffsets<C4LocalRows, C4FullBlocks, Chips>,
    mask_bias: &MaskBiasBlocks<C4LocalRows, C4FullBlocks, Chips>,
    comp_ape_512: &HbmTensor<f32, Chips, m![C4LocalRows, C4HeadDim]>,
    comp_ape_1024: &HbmTensor<f32, Chips, m![C4LocalRows, ExactCompC4Out]>,
    key4_pages: &HbmTensor<i8, Chips, m![ExactKey4Slots, C4IndexDim / 2]>,
    idx_off_256: &IndexSuper256Offsets<C4LocalRows, C4FullIters, Chips>,
    idx_off_32: &IndexTail32Offsets<C4LocalRows, Chips>,
    cand_kv_pages: &IndexCandKvPages<C4LocalRows, Chips>,
    live_local: &StrictLive,
    live_close_c4: &StrictLive,
    live_close_c128: &StrictLive,
    live_idx_iters: &StrictLive,
) {
    let n_local = live_local.extent::<m![C4LocalRows]>();
    let n_idx_iters = live_idx_iters.extent::<m![C4FullIters]>();
    let input = Exact43Input {
        token_ids,
        rope_c_swa: &rope.swa_c,
        rope_s_swa: &rope.swa_s,
        rope_c_swa_b: &rope.swa_cb,
        rope_s_swa_b: &rope.swa_sb,
        rope_c_cmp: &rope.cmp_c,
        rope_s_cmp: &rope.cmp_s,
        rope_c_cmp_b: &rope.cmp_cb,
        rope_s_cmp_b: &rope.cmp_sb,
        rope_c_idx: &rope.idx_c,
        rope_s_idx: &rope.idx_s,
        win_write_offsets,
        block_offsets,
        mask_bias,
        comp_ape_512,
        comp_ape_1024,
        key4_pages,
        idx_off_256,
        idx_off_32,
        cand_kv_pages,
        live_local,
        live_close_c4,
        live_close_c128,
        n_local,
        n_idx_iters,
    };

    run_embed(
        device,
        &weights.embed,
        token_ids,
        live_local,
        &mut state.streams,
    );

    ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().read_fp8(
        device,
        &weights.attn_sites,
        0,
        &state.streams,
        live_local,
        ACT_FP8_SCALE,
        &mut state.attn_cache,
        &mut state.attn_act_bf16,
        &mut state.act_fp8,
    );

    for l in 0..2 {
        let mut bw = FastW32Dm::<C4Streams, C4Hidden, Chips>::new();
        let wqb = OutClWeightDm::<C4QLora, ExactQOut, Chips>::new();
        run_attn::<1, true, false>(device, weights, l, kv_pool, state, &input, wqb, |dev| {
            ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().preload_hc(
                dev,
                &weights.ffn_sites,
                l,
                &mut bw,
            );
        });
        run_bridge_intra(device, weights, l, state, &input, bw);
        run_hash_moe(device, weights, l, state, &input, |_, _, _, _| {});
        run_bridge_inter(device, weights, l, l + 1, state, &input, |_, _| {}, |_| {});
    }

    let mut wqb0 = OutClWeightDm::<C4QLora, ExactQOut, Chips>::new();
    for l in 2..3 {
        let mut bw = FastW32Dm::<C4Streams, C4Hidden, Chips>::new();
        let wqb = OutClWeightDm::<C4QLora, ExactQOut, Chips>::new();
        run_attn::<5, false, false>(device, weights, l, kv_pool, state, &input, wqb, |dev| {
            ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().preload_hc(
                dev,
                &weights.ffn_sites,
                l,
                &mut bw,
            );
        });
        run_bridge_intra(device, weights, l, state, &input, bw);
        run_hash_moe(device, weights, l, state, &input, |dev, ql, _, comp| {
            run_c4_prepq(dev, weights, l - 2, ql, comp, &input);
        });
        let aa = unsafe { state.attn_act_bf16.view().alias() };
        run_bridge_inter(
            device,
            weights,
            l,
            l + 1,
            state,
            &input,
            |dev, comp| {
                run_c4_pool(dev, weights, l - 2, &aa, comp, &input);
                run_c4_rot(dev, weights, l - 2, &aa, comp, &input);
            },
            |dev| preload_wqb(dev, weights, l + 1, &mut wqb0),
        );
    }

    for pair in 0..20 {
        let l_c128 = 3 + pair * 2;
        let l_c4 = l_c128 + 1;
        let c4_idx = 1 + pair;

        let mut bw0 = FastW32Dm::<C4Streams, C4Hidden, Chips>::new();
        run_attn::<2, false, true>(
            device,
            weights,
            l_c128,
            kv_pool,
            state,
            &input,
            wqb0,
            |dev| {
                ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().preload_hc(
                    dev,
                    &weights.ffn_sites,
                    l_c128,
                    &mut bw0,
                );
            },
        );
        run_bridge_intra(device, weights, l_c128, state, &input, bw0);
        let n_idx_waves = (n_local + 127) / 128;
        run_routed_moe(
            device,
            weights,
            l_c128,
            pair * 2,
            state,
            &input,
            |_, _, _, _| {},
        );
        let aa0 = unsafe { state.attn_act_bf16.view().alias() };
        let mut wqb1 = OutClWeightDm::<C4QLora, ExactQOut, Chips>::new();
        run_bridge_inter(
            device,
            weights,
            l_c128,
            l_c4,
            state,
            &input,
            |dev, comp| {
                run_c128_comp(dev, weights, pair, &aa0, comp, &input);
                run_c4_waves(dev, weights, comp, &input, 0, n_idx_waves);
            },
            |dev| preload_wqb(dev, weights, l_c4, &mut wqb1),
        );

        let mut bw1 = FastW32Dm::<C4Streams, C4Hidden, Chips>::new();
        run_attn::<5, false, true>(device, weights, l_c4, kv_pool, state, &input, wqb1, |dev| {
            ManifoldSite::<L43, C4Streams, C4Hidden, C4LocalRows, Chips>::new().preload_hc(
                dev,
                &weights.ffn_sites,
                l_c4,
                &mut bw1,
            );
        });
        run_bridge_intra(device, weights, l_c4, state, &input, bw1);
        run_routed_moe(
            device,
            weights,
            l_c4,
            pair * 2 + 1,
            state,
            &input,
            |dev, ql, _, comp| {
                run_c4_prepq(dev, weights, c4_idx, ql, comp, &input);
            },
        );
        wqb0 = OutClWeightDm::<C4QLora, ExactQOut, Chips>::new();
        if pair + 1 < 20 {
            let aa1 = unsafe { state.attn_act_bf16.view().alias() };
            run_bridge_inter(
                device,
                weights,
                l_c4,
                l_c4 + 1,
                state,
                &input,
                |dev, comp| {
                    run_c4_pool(dev, weights, c4_idx, &aa1, comp, &input);
                    run_c4_rot(dev, weights, c4_idx, &aa1, comp, &input);
                },
                |dev| preload_wqb(dev, weights, l_c4 + 1, &mut wqb0),
            );
        } else {
            let shared_mid = &state.shared_mid_fp8;
            let aa1 = &state.attn_act_bf16;
            let comp = &mut state.comp;
            PeerExchange::<C4LocalRows, C4Hidden>::new().exchange_write::<C4Streams>(
                device,
                &state.local_global_fp8,
                &mut state.shared_out_bf16,
                &state.streams_mid,
                &state.ffn_cache,
                live_local,
                1.0 / MOE_EXCH_SCALE,
                &mut state.exchanged_fp8,
                &mut state.ffn_branch_bf16,
                &mut state.streams,
                |dev, sh| run_shared_down(dev, weights, l_c4, shared_mid, live_local, sh),
                |dev| {
                    run_c4_pool(dev, weights, c4_idx, aa1, comp, &input);
                    run_c4_rot(dev, weights, c4_idx, aa1, comp, &input);
                },
            );
        }
    }
    drop(wqb0);

    run_tail(device, &weights.tail, state, live_local, |dev, comp| {
        run_c4_index(dev, weights, comp, &input);
    });
}
