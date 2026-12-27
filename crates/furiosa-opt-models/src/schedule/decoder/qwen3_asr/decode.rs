//! Single-launch wave-sliced 28-layer Qwen3-ASR decode + fused LM head & greedy argmax.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::attn_ops::{
    attend_decode_pv_first, attend_decode_pv_next, attend_decode_qk, build_decode_mask_1024,
    finalize_attend_dm_g,
};
use super::decode_proj::{
    load_decode_res_dm_waves, qkv_run_staged_waves, residual_out4in64_waves,
    swiglu_run_three_thirds_waves,
};
use super::embed::gather_embed_decode_waves;
use super::kv_decode::{
    PreparedDecodeKvOffsets, load_decode_kv_256_next_selective_into, load_decode_kv_256_pass0_pair,
    load_decode_kv_chunk_k_waves, scatter_kv_decode_waves, store_attn_decode_waves,
};
use super::norm::rms_norm_blkw32_to_blk;
use super::rope::{head_norm_rope_dm_hoisted, load_rope_vrf_8pe};
use super::weights::{FastAsrDecoder, HoistedHeadNorms, HoistedSl464Norms};
use super::{
    AsrBatch, AsrKv, AsrKvCap, AsrW1, AsrW2, AsrW4, AsrWaves8, AttnCluster, AttnSlices,
    AttnSlicesW, BlkW32, DecodeMask1024Dm, DecodeResDm, DecodeWaveLayout, HalfHead, KvChunk,
    KvChunk128, KvChunk256, KvHbm, MaxAsrKvChunks, MaxAsrKvChunks128, MaxAsrKvChunks256,
    TalkGroups, TalkHidden, TalkInter, TalkKvHeads, TalkLayers, TalkQueries, hoist_extents,
};

pub(crate) type DecodeInput<'x> = (
    &'x HbmTensor<i32, Chip, m![AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![1]>,
    &'x HbmTensor<i32, Chip, m![1]>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
);

/// Single-launch 28-layer Qwen3-ASR decode + fused 151,936 LM head & greedy argmax specialized at
/// compile time for `WAVES in {1, 2, 4, 8}` (`B <= 8, 16, 32, 64` streams, zero runtime wave
/// barriers inside the 28-layer loop).
#[derive(DeviceSend)]
pub struct FastAsrDecodeLaunch<'a, const WAVES: usize> {
    pub model: &'a FastAsrDecoder,
}

impl<const WAVES: usize, X> !Op<X> for FastAsrDecodeLaunch<'_, WAVES> {}

impl<'x, const WAVES: usize, E> Module<DecodeInput<'x>, E, &mut AsrKv>
    for FastAsrDecodeLaunch<'_, WAVES>
{
    type Output = HbmTensor<i32, Chip, m![AsrBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut AsrKv,
        input: DecodeInput<'x>,
    ) -> Self::Output {
        if const { WAVES <= 1 } {
            run_asr_decode_all_layers::<AsrW1, 1>(self.model, device, kv, input)
        } else if const { WAVES <= 2 } {
            run_asr_decode_all_layers::<AsrW2, 2>(self.model, device, kv, input)
        } else if const { WAVES <= 4 } {
            run_asr_decode_all_layers::<AsrW4, 4>(self.model, device, kv, input)
        } else {
            run_asr_decode_all_layers::<AsrWaves8, 8>(self.model, device, kv, input)
        }
    }
}

struct DecodeStepCtx<'a> {
    cos_dm: &'a DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    sin_dm: &'a DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    mask_1024: &'a DecodeMask1024Dm,
    sl464_norms: &'a HoistedSl464Norms,
    head_norms: &'a HoistedHeadNorms<AttnSlices>,
    kv_offsets: &'a PreparedDecodeKvOffsets<'a>,
    active_chunks: usize,
    wave_chunks: [usize; 8],
    wasted_128_256: usize,
    kv_lanes: usize,
}

/// Shared selective-Pass-0 + `KvChunk256` K/V ping-pong decode attention used by both
/// `run_asr_decode_layer` (`active_chunks > 2`) and `FastAsrMixedLaunch` (`attend_asr_decode_dm_compact`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn attend_decode_256_pingpong<const WAVES: usize, P>(
    device: &mut Device,
    k_layer: &KvHbm,
    v_layer: &KvHbm,
    q_dm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    mask_1024: &DecodeMask1024Dm,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    wasted_128_256: usize,
    kv_lanes: usize,
    prefetch_last: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    P,
) {
    macro_rules! mask_tile {
        ($idx:literal) => {
            mask_1024
                .view()
                .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>($idx)
        };
    }

    if active_chunks <= 4 {
        let (k0, v0) = load_decode_kv_256_pass0_pair::<WAVES>(
            device,
            k_layer,
            v_layer,
            wasted_128_256,
            wave_chunks,
            kv_lanes,
        );
        let pref = prefetch_last(device);
        // SAFETY: `TwoChunks * KvChunk128 == KvChunk256`.
        let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
            device,
            q_dm_w,
            unsafe { k0.view().reshape() },
            mask_tile!(0),
        );
        drop(k0);
        let (_r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
                v0.view().reshape()
            });
        drop(v0);
        return (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            pref,
        );
    }

    let (mut k_buf, mut v_buf) = load_decode_kv_256_pass0_pair::<WAVES>(
        device,
        k_layer,
        v_layer,
        wasted_128_256,
        wave_chunks,
        kv_lanes,
    );
    // SAFETY: `TwoChunks * KvChunk128 == KvChunk256`.
    let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
        device,
        q_dm_w,
        unsafe { k_buf.view().reshape() },
        mask_tile!(0),
    );
    load_decode_kv_256_next_selective_into::<WAVES>(
        device,
        k_layer,
        &mut k_buf,
        1,
        active_chunks,
        wave_chunks,
        kv_lanes,
    );
    let (r_max, r_sum, acc) =
        attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
            v_buf.view().reshape()
        });
    load_decode_kv_256_next_selective_into::<WAVES>(
        device,
        v_layer,
        &mut v_buf,
        1,
        active_chunks,
        wave_chunks,
        kv_lanes,
    );

    macro_rules! pingpong_last {
        ($idx:literal, $r_max:expr, $r_sum:expr, $acc:expr) => {{
            let pref = prefetch_last(device);
            // SAFETY: `TwoChunks * KvChunk128 == KvChunk256`.
            let s = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                q_dm_w,
                unsafe { k_buf.view().reshape() },
                mask_tile!($idx),
            );
            drop(k_buf);
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s,
                unsafe { v_buf.view().reshape() },
                $r_max,
                $r_sum,
                $acc,
            );
            drop(r_max);
            drop(v_buf);
            (r_sum, acc, pref)
        }};
    }

    macro_rules! pingpong_mid {
        ($idx:literal, $next_idx:literal, $r_max:expr, $r_sum:expr, $acc:expr) => {{
            // SAFETY: `TwoChunks * KvChunk128 == KvChunk256`.
            let s = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                q_dm_w,
                unsafe { k_buf.view().reshape() },
                mask_tile!($idx),
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                k_layer,
                &mut k_buf,
                $next_idx,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s,
                unsafe { v_buf.view().reshape() },
                $r_max,
                $r_sum,
                $acc,
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                v_layer,
                &mut v_buf,
                $next_idx,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            (r_max, r_sum, acc)
        }};
    }

    let (r_sum, acc, pref) = if active_chunks <= 8 {
        pingpong_last!(1, r_max, r_sum, acc)
    } else {
        let (r_max, r_sum, acc) = pingpong_mid!(1, 2, r_max, r_sum, acc);
        if active_chunks <= 12 {
            pingpong_last!(2, r_max, r_sum, acc)
        } else {
            let (r_max, r_sum, acc) = pingpong_mid!(2, 3, r_max, r_sum, acc);
            pingpong_last!(3, r_max, r_sum, acc)
        }
    };
    (
        finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
        pref,
    )
}

/// Compact selective-wave decode attention for `FastAsrMixedLaunch` (`kv_lanes = 8`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn attend_asr_decode_dm_compact<const WAVES: usize, P>(
    device: &mut Device,
    k_layer: &KvHbm,
    v_layer: &KvHbm,
    q_dm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    mask_1024: &DecodeMask1024Dm,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    wasted_128_256: usize,
    prefetch_last: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    P,
) {
    attend_decode_256_pingpong::<WAVES, P>(
        device,
        k_layer,
        v_layer,
        q_dm_w,
        mask_1024,
        active_chunks,
        wave_chunks,
        wasted_128_256,
        8usize,
        prefetch_last,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_asr_decode_layer<W: DecodeWaveLayout, const WAVES: usize, N>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    l: usize,
    h: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    h_res_dm: DecodeResDm<W>,
    qkv_w: super::AsrQkvWeightDm,
    ctx: &DecodeStepCtx<'_>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    DecodeResDm<W>,
    N,
) {
    let layer = &model.layers[l];
    let in_norm_w = ctx.sl464_norms.in_view(l);
    let (q_dm_in, k_dm_1d_in, v_dm_1d, o_w) =
        qkv_run_staged_waves::<W, WAVES, _>(&layer.qkv_proj, device, qkv_w, &h, &in_norm_w, |d| {
            layer.o_proj.stage_weight(d)
        });
    let g0_w = layer.gate_up[0].stage_weight(device);

    let cos_vrf = load_rope_vrf_8pe(device, ctx.cos_dm);
    let sin_vrf = load_rope_vrf_8pe(device, ctx.sin_dm);
    let q_w_dm = ctx.head_norms.q_view(l);
    let k_w_dm = ctx.head_norms.k_view(l);
    let q_dm = head_norm_rope_dm_hoisted::<m![TalkGroups], AttnSlices>(
        device, q_dm_in, &q_w_dm, &cos_vrf, &sin_vrf,
    );
    // SAFETY: Prepending singleton outer axis `1` preserves element layout `[Head]`.
    let k_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![1, Head]> =
        unsafe { k_dm_1d_in.reshape() };
    let k_dm = head_norm_rope_dm_hoisted::<m![1], AttnSlices>(
        device, k_dm_in, &k_w_dm, &cos_vrf, &sin_vrf,
    );
    drop(cos_vrf);
    drop(sin_vrf);
    // SAFETY: Dropping singleton outer axis `1` preserves `[Head]`.
    let k_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
        unsafe { k_dm.view().reshape() };
    scatter_kv_decode_waves::<WAVES>(
        device,
        &mut kv.k[l],
        &mut kv.v[l],
        k_dm_1d,
        v_dm_1d.view(),
        ctx.kv_offsets,
        ctx.kv_lanes,
    );

    // SAFETY: `TalkBatch == AsrWaves8 * AsrWave8`.
    let q_dm_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]> =
        unsafe { q_dm.reshape() };

    macro_rules! attend_single_chunk {
        ($klen:ty, $max_chunks:ty, $n_chunks:literal) => {{
            // SAFETY: `TalkBatch == AsrWaves8 * AsrWave8` and `1024 == $n_chunks * $klen`.
            let k0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![$klen, Head]> = unsafe {
                load_decode_kv_chunk_k_waves::<$klen, $max_chunks, WAVES>(
                    device,
                    &kv.k[l],
                    0,
                    ctx.kv_lanes,
                )
                .reshape()
            };
            let v0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![$klen, Head]> = unsafe {
                load_decode_kv_chunk_k_waves::<$klen, $max_chunks, WAVES>(
                    device,
                    &kv.v[l],
                    0,
                    ctx.kv_lanes,
                )
                .reshape()
            };
            let g1_w = layer.gate_up[1].stage_weight(device);
            let mask_all: DmTensorView<
                '_,
                f32,
                Chip,
                AttnCluster,
                AttnSlicesW,
                m![$max_chunks, $klen],
            > = unsafe { ctx.mask_1024.view().reshape() };
            let m0 = mask_all
                .tile::<m![$max_chunks], 1, m![$max_chunks = 1 # $n_chunks, $klen]>(0);
            let s0 = attend_decode_qk::<$klen, AttnSlicesW, _>(device, &q_dm_w, k0.view(), m0);
            drop(k0);
            let (_r_max, r_sum, acc) =
                attend_decode_pv_first::<$klen, AttnSlicesW>(device, s0, v0.view());
            drop(v0);
            (
                finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
                g1_w,
            )
        }};
    }

    let (attn_out_dm_w, g1_w) = if ctx.active_chunks <= 1 {
        attend_single_chunk!(KvChunk, MaxAsrKvChunks, 16)
    } else if ctx.active_chunks <= 2 {
        attend_single_chunk!(KvChunk128, MaxAsrKvChunks128, 8)
    } else {
        attend_decode_256_pingpong::<WAVES, _>(
            device,
            &kv.k[l],
            &kv.v[l],
            &q_dm_w,
            ctx.mask_1024,
            ctx.active_chunks,
            &ctx.wave_chunks,
            ctx.wasted_128_256,
            ctx.kv_lanes,
            |d| layer.gate_up[1].stage_weight(d),
        )
    };
    drop(q_dm_w);
    // SAFETY: `AsrWaves8 * AsrWave8 == TalkBatch`.
    let attn_out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]> =
        unsafe { attn_out_dm_w.reshape() };
    let attn_out = store_attn_decode_waves::<W, WAVES>(device, attn_out_dm);

    let (h_mid, h_mid_res_dm, g2_w) = residual_out4in64_waves::<TalkQueries, W, WAVES, _>(
        &layer.o_proj,
        device,
        o_w,
        &attn_out,
        h_res_dm,
        |d| layer.gate_up[2].stage_weight(d),
    );
    drop(h);
    let post_norm_w = ctx.sl464_norms.post_view(l);
    let (act, down_w) = swiglu_run_three_thirds_waves::<W, WAVES, _>(
        device,
        [g0_w, g1_w, g2_w],
        &h_mid,
        &post_norm_w,
        |d| layer.down_proj.stage_weight(d),
    );
    drop(h_mid);
    residual_out4in64_waves::<TalkInter, W, WAVES, _>(
        &layer.down_proj,
        device,
        down_w,
        &act,
        h_mid_res_dm,
        prefetch_next,
    )
}

fn run_asr_decode_all_layers<W: DecodeWaveLayout, const WAVES: usize>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    (
        token_ids,
        positions,
        rope_offsets,
        kv_write_offsets,
        active_chunks_t,
        kv_lanes_t,
        wave_chunks_ts,
    ): DecodeInput<'_>,
) -> HbmTensor<i32, Chip, m![AsrBatch]> {
    let active_chunks = active_chunks_t.extent::<m![17]>();
    let kv_lanes = kv_lanes_t.extent::<m![9]>();
    let wave_chunks = hoist_extents!(wave_chunks_ts, m![17], 0, WAVES; 0, 1, 2, 3, 4, 5, 6, 7);
    let mut wasted_128_256 = 0usize;
    #[unroll]
    for w in 0..WAVES {
        if wave_chunks[w] <= 2 {
            wasted_128_256 += 1;
        }
    }

    let cos_tmp: DmTensor<bf16, Chip, m![1 # 2], m![AsrBatch # 256], m![HalfHead]> = model
        .rope_cos
        .view()
        .gather::<m![AsrKvCap], m![HalfHead]>()
        .by_byte_offsets(rope_offsets)
        .to_dm(&mut device.tdma);
    let sin_tmp: DmTensor<bf16, Chip, m![1 # 2], m![AsrBatch # 256], m![HalfHead]> = model
        .rope_sin
        .view()
        .gather::<m![AsrKvCap], m![HalfHead]>()
        .by_byte_offsets(rope_offsets)
        .to_dm(&mut device.tdma);
    let cos_rows: HbmTensor<bf16, Chip, m![AsrBatch, HalfHead]> = cos_tmp.to_hbm(&mut device.tdma);
    let sin_rows: HbmTensor<bf16, Chip, m![AsrBatch, HalfHead]> = sin_tmp.to_hbm(&mut device.tdma);
    let cos_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
        cos_rows.to_dm(&mut device.tdma);
    let sin_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
        sin_rows.to_dm(&mut device.tdma);
    let pos_dm_s: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]> =
        positions.to_dm(&mut device.tdma);
    // SAFETY: `TalkBatch == AsrWaves8 * AsrWave8`.
    let pos_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> =
        unsafe { pos_dm_s.reshape() };
    let offsets_256: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> =
        model.chunk_offsets_256.to_dm(&mut device.tdma);
    let mask_1024 = build_decode_mask_1024(device, &pos_dm, &offsets_256, active_chunks);
    drop(pos_dm);
    drop(offsets_256);

    let sl464_norms = HoistedSl464Norms::load(model, device);
    let head_norms = HoistedHeadNorms::<AttnSlices>::load(model, device);
    let kv_offsets = PreparedDecodeKvOffsets::prepare::<WAVES>(device, kv_write_offsets, kv_lanes);
    let ctx = DecodeStepCtx {
        cos_dm: &cos_dm,
        sin_dm: &sin_dm,
        mask_1024: &mask_1024,
        sl464_norms: &sl464_norms,
        head_norms: &head_norms,
        kv_offsets: &kv_offsets,
        active_chunks,
        wave_chunks,
        wasted_128_256,
        kv_lanes,
    };

    let mut h = gather_embed_decode_waves::<W, WAVES>(device, &model.embed_tokens, token_ids);
    let mut h_res_dm = load_decode_res_dm_waves::<W, WAVES>(device, &h);
    let mut qkv_w = model.layers[0].qkv_proj.stage_weight(device);

    for l in 0..TalkLayers::SIZE - 1 {
        let (h_next, h_next_res_dm, next_qkv_w) = run_asr_decode_layer::<W, WAVES, _>(
            model,
            device,
            kv,
            l,
            h,
            h_res_dm,
            qkv_w,
            &ctx,
            |d| model.layers[l + 1].qkv_proj.stage_weight(d),
        );
        h = h_next;
        h_res_dm = h_next_res_dm;
        qkv_w = next_qkv_w;
    }
    let (h_last, h_last_res_dm, lm_pass0_w) = run_asr_decode_layer::<W, WAVES, _>(
        model,
        device,
        kv,
        TalkLayers::SIZE - 1,
        h,
        h_res_dm,
        qkv_w,
        &ctx,
        |d| model.lm_head.stage_pass(d, 0),
    );
    drop(h_last_res_dm);

    let h_norm_blk = rms_norm_blkw32_to_blk::<W, WAVES>(device, &h_last, &model.norm);
    model
        .lm_head
        .run_waves_staged::<WAVES>(device, lm_pass0_w, &h_norm_blk)
}
