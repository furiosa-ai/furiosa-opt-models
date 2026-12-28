//! Fused single-launch 28-layer Qwen3-ASR mixed prefill (`0..R::BLOCKS-1` 64-row aligned blocks)
//! + active decode (`R::BLOCKS-1`, `WAVES in {1, 2, 4, 8}` waves) + unified 151,936 LM head & argmax.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::ops::index::gather::Gather;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::attn_ops::build_decode_mask_1024;
use super::decode::attend_asr_decode_dm_compact;
use super::embed::{assemble_prefill, blk_to_rowmajor, rowmajor_to_blk};
use super::kv_decode::scatter_kv_decode_mixed;
use super::kv_prefill::{
    store_kv_pair_128, store_kv_single_aligned, store_pair_to_attn_all, store_quad_to_attn_all,
    store_single_to_attn_all,
};
use super::norm::rms_norm_blk_waves;
use super::prefill_attn::{
    AttnGroup, AttnGroup1, AttnGroup2, AttnGroup4, PrefillAttnBase, hoist_prefill_rope_and_pos,
    load_and_rope_prefill_kv, run_group_q_only, run_prefill_post_attn,
};
use super::prefill_proj::prefill_qkv_staged;
use super::weights::{FastAsrDecoder, HoistedAsrAttnConsts, HoistedHeadNorms, HoistedSl464Norms};
use super::{
    AsrAudioBufCap, AsrBatch, AsrKv, AsrQkvWeightDm, AttnCluster, AttnG1, AttnG2, AttnG2Heads,
    AttnG4, AttnG4Heads, AttnSlices, AttnSlicesW, Blk32, DecodeMask1024Dm, KvChunk256,
    KvSplitAllView, MaxAsrKvChunks, PrefillAttnAllHbm, PrefillAttnSlices, PrefillPosDm,
    PrefillRopeDm, PrefillShape, QkvKvView, QkvQView, TalkGroups, TalkHidden, TalkKvHeads,
    TalkLayers, Tiles64, hoist_extents,
};

pub(crate) type MixedInput<'x, R> = (
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![AsrBatch]>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![1]>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x HbmTensor<i32, Chip, m![AsrBatch]>,
    &'x HbmTensor<i32, Chip, m![1]>,
);

/// Fused single-launch 28-layer Qwen3-ASR mixed prefill (`0..R::BLOCKS-1` 64-row aligned blocks)
/// and active decode (`R::BLOCKS-1`, `WAVES in {1, 2, 4, 8}` waves) with fused 151,936 LM head &
/// greedy argmax returning up to 64 tokens (decode next tokens + emitting prefill step-0 tokens).
#[derive(DeviceSend)]
pub struct FastAsrMixedLaunch<'a, R: PrefillShape, const WAVES: usize> {
    pub model: &'a FastAsrDecoder,
    pub _rows: PhantomData<R>,
}

impl<R: PrefillShape, const WAVES: usize, X> !Op<X> for FastAsrMixedLaunch<'_, R, WAVES> {}

impl<'x, R: PrefillShape, const WAVES: usize, E> Module<MixedInput<'x, R>, E, &mut AsrKv>
    for FastAsrMixedLaunch<'_, R, WAVES>
{
    type Output = HbmTensor<i32, Chip, m![AsrBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut AsrKv,
        (
            token_ids,
            audio_embeds,
            audio_offsets,
            positions,
            rope_offsets,
            dec_positions,
            pf_slot_ts,
            pf_aligned_chunk_ts,
            dec_kv_write_offsets,
            dec_active_chunks_t,
            dec_wave_chunks_ts,
            lm_row_offsets,
            lm_waves_t,
        ): MixedInput<'x, R>,
    ) -> Self::Output {
        // 1. Direct 1-DMA RoPE gather across all R rows (prefill blocks + decode block).
        let (cos_all_dm, sin_all_dm, pos_all_dm) =
            hoist_prefill_rope_and_pos::<R>(device, self.model, positions, rope_offsets);

        // 2. Hoist decode metadata and precompute 1024-key causal decode mask once.
        let dec_active_chunks = dec_active_chunks_t.extent::<m![17]>();
        let dec_wave_chunks =
            hoist_extents!(dec_wave_chunks_ts, m![17], 0, WAVES; 0, 1, 2, 3, 4, 5, 6, 7);
        let mut dec_wasted_128_256 = 0usize;
        #[unroll]
        for w in 0..WAVES {
            if dec_wave_chunks[w] <= 2 {
                dec_wasted_128_256 += 1;
            }
        }
        let dec_pos_s: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]> =
            dec_positions.to_dm(&mut device.tdma);
        // SAFETY: `TalkBatch == AsrWaves8 * AsrWave8`.
        let dec_pos_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> =
            unsafe { dec_pos_s.reshape() };
        let offsets_256: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> =
            self.model.chunk_offsets_256.to_dm(&mut device.tdma);
        let dec_mask_1024 =
            build_decode_mask_1024(device, &dec_pos_dm, &offsets_256, dec_active_chunks);
        drop(dec_pos_dm);
        drop(offsets_256);

        // 3. Hoist minimal prefill block metadata (pf_slot_ts & pf_aligned_chunk_ts die before loop).
        let meta = HoistedMixedMeta {
            slots: hoist_extents!(pf_slot_ts, m![65], AsrBatch::SIZE, R::BLOCKS - 1; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            aligned_chunks: hoist_extents!(pf_aligned_chunk_ts, m![17], MaxAsrKvChunks::SIZE, R::BLOCKS - 1; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
            pair_kv_flags: pf_aligned_chunk_ts[R::BLOCKS].extent::<m![32]>(),
            pair_attn_flags: pf_aligned_chunk_ts[R::BLOCKS + 1].extent::<m![32]>(),
            quad_flags: pf_aligned_chunk_ts[R::BLOCKS + 2].extent::<m![4]>(),
        };

        let consts = HoistedAsrAttnConsts::<PrefillAttnSlices>::load(self.model, device);
        let sl464_norms = HoistedSl464Norms::load(self.model, device);
        let head_norms = HoistedHeadNorms::<PrefillAttnSlices>::load(self.model, device);
        let ctx = MixedLaunchCtx {
            cos_all_dm: &cos_all_dm,
            sin_all_dm: &sin_all_dm,
            pos_all_dm: &pos_all_dm,
            dec_mask_1024: &dec_mask_1024,
            consts: &consts,
            sl464_norms: &sl464_norms,
            head_norms: &head_norms,
            meta: &meta,
            dec_kv_write_offsets,
            dec_active_chunks,
            dec_wave_chunks,
            dec_wasted_128_256,
        };

        let mut h = assemble_prefill(
            device,
            &self.model.embed_tokens,
            token_ids,
            audio_embeds,
            audio_offsets,
        );
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        for l in 0..TalkLayers::SIZE {
            let (h_next, next_qkv_w) =
                run_mixed_layer::<R, WAVES, _>(self.model, device, kv, l, h, qkv_w, &ctx, |d| {
                    if l + 1 < TalkLayers::SIZE {
                        self.model.layers[l + 1].qkv_proj.stage_weight(d)
                    } else {
                        self.model.layers[0].qkv_proj.stage_weight(d)
                    }
                });
            h = h_next;
            qkv_w = next_qkv_w;
        }
        drop(qkv_w);

        // 4. Unified Final RMSNorm + Fused 151,936 LM Head & Argmax for both decode + prefill emits.
        let h_rm = blk_to_rowmajor(device, &h);
        let kept_rm: HbmTensor<bf16, Chip, m![AsrBatch, TalkHidden]> =
            Op::forward(&Gather, &mut *device, (&h_rm, lm_row_offsets));
        let kept_blk = rowmajor_to_blk(device, &kept_rm);
        let pass0_w = self.model.lm_head.stage_pass(device, 0);
        let lm_waves = lm_waves_t.extent::<m![9]>();

        macro_rules! run_final_lm {
            ($w:literal) => {{
                let h_norm = rms_norm_blk_waves::<$w>(device, &kept_blk, &self.model.norm);
                self.model
                    .lm_head
                    .run_waves_staged::<$w>(device, pass0_w, &h_norm)
            }};
        }
        if lm_waves <= 1 {
            run_final_lm!(1)
        } else if lm_waves <= 2 {
            run_final_lm!(2)
        } else if lm_waves <= 4 {
            run_final_lm!(4)
        } else {
            run_final_lm!(8)
        }
    }
}

struct HoistedMixedMeta {
    slots: [usize; 11],
    aligned_chunks: [usize; 11],
    pair_kv_flags: usize,
    pair_attn_flags: usize,
    quad_flags: usize,
}

struct MixedLaunchCtx<'a, R: PrefillShape> {
    cos_all_dm: &'a PrefillRopeDm<R>,
    sin_all_dm: &'a PrefillRopeDm<R>,
    pos_all_dm: &'a PrefillPosDm<R>,
    dec_mask_1024: &'a DecodeMask1024Dm,
    consts: &'a HoistedAsrAttnConsts<PrefillAttnSlices>,
    sl464_norms: &'a HoistedSl464Norms,
    head_norms: &'a HoistedHeadNorms<PrefillAttnSlices>,
    meta: &'a HoistedMixedMeta,
    dec_kv_write_offsets: &'a HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    dec_active_chunks: usize,
    dec_wave_chunks: [usize; 8],
    dec_wasted_128_256: usize,
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_mixed_layer<R: PrefillShape, const WAVES: usize, N>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    qkv_w: AsrQkvWeightDm,
    ctx: &MixedLaunchCtx<'_, R>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let in_norm_w = ctx.sl464_norms.in_view(l);
    let (qkv, o_w) = prefill_qkv_staged::<R, _>(device, qkv_w, &h, &in_norm_w, |d| {
        layer.o_proj.stage_weight(d)
    });

    // SAFETY: Cluster-interleaved QKV layout matches `QkvQView` and `QkvKvView`.
    let qkv_q: QkvQView<'_, R> = unsafe { qkv.view().reshape() };
    let qkv_kv: QkvKvView<'_, R> = unsafe { qkv.view().reshape() };
    let q_w_dm = ctx.head_norms.q_view(l);
    let k_w_dm = ctx.head_norms.k_view(l);
    let mut attn_all: PrefillAttnAllHbm<R> = HbmTensor::new();

    let (k_all_2d, v_all_2d) =
        load_and_rope_prefill_kv::<R>(device, &qkv_kv, &k_w_dm, ctx.cos_all_dm, ctx.sin_all_dm);

    // --- KV STORE: prefill blocks 0..PF_BLOCKS (aligned pairs/singles) + decode DEC_BLK ---
    // SAFETY: `PrefillAttnSlices` and `KvSplitSlices` both map `[4, 64]` slices.
    let k_split_all: KvSplitAllView<'_, R> = unsafe { k_all_2d.view().reshape() };
    let v_split_all: KvSplitAllView<'_, R> = unsafe { v_all_2d.view().reshape() };

    let store_single_blk = |dev: &mut Device, kv_m: &mut AsrKv, b: usize| {
        let s = ctx.meta.slots[b];
        if s < AsrBatch::SIZE {
            store_kv_single_aligned::<R>(
                dev,
                k_split_all.clone(),
                v_split_all.clone(),
                kv_m,
                l,
                b,
                s,
                ctx.meta.aligned_chunks[b],
            );
        }
    };

    if const { R::BLOCKS >= 4 && R::BLOCKS <= 8 } {
        #[unroll]
        for p in 0..(R::BLOCKS - 1) / 2 {
            let b0 = 2 * p;
            let q_bit = ctx.meta.pair_kv_flags / (1usize << p);
            if q_bit % 2 == 1 {
                store_kv_pair_128::<R>(
                    device,
                    k_split_all.clone(),
                    v_split_all.clone(),
                    kv,
                    l,
                    b0,
                    ctx.meta.slots[b0],
                    ctx.meta.aligned_chunks[b0] / 2,
                );
            } else {
                store_single_blk(device, kv, b0);
                store_single_blk(device, kv, b0 + 1);
            }
        }
        store_single_blk(device, kv, R::BLOCKS - 2);
    } else {
        #[unroll]
        for b in 0..R::BLOCKS - 1 {
            store_single_blk(device, kv, b);
        }
    }

    // Decode block (`DEC_BLK = R::BLOCKS - 1`) scatter KV write.
    // SAFETY: Dropping singleton tiled block axis leaves `[Head]`; `PrefillQBatch == TalkBatch`.
    let k_dec: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> = unsafe {
        k_all_2d
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), Head]>(
                R::BLOCKS - 1,
            )
            .reshape()
    };
    let v_dec: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> = unsafe {
        v_all_2d
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), Head]>(
                R::BLOCKS - 1,
            )
            .reshape()
    };
    scatter_kv_decode_mixed(
        device,
        &mut kv.k[l],
        &mut kv.v[l],
        k_dec,
        v_dec,
        ctx.dec_kv_write_offsets,
    );
    drop(k_all_2d);
    drop(v_all_2d);

    // --- ATTENTION: Step A = Prefill blocks 0..PF_BLOCKS ---
    let base = PrefillAttnBase {
        k_layer: &kv.k[l],
        v_layer: &kv.v[l],
        qkv_q: &qkv_q,
        q_w_dm: &q_w_dm,
        cos_all_dm: ctx.cos_all_dm,
        sin_all_dm: ctx.sin_all_dm,
        pos_all_dm: ctx.pos_all_dm,
        consts: ctx.consts,
    };
    macro_rules! run_pf_single {
        ($b:expr) => {{
            let s = ctx.meta.slots[$b];
            if s < AsrBatch::SIZE {
                let o = run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                    device,
                    &base,
                    $b,
                    s,
                    ctx.meta.aligned_chunks[$b] + 1,
                    |_| (),
                )
                .0;
                store_single_to_attn_all::<R>(device, o, &mut attn_all, $b);
            }
        }};
    }
    macro_rules! run_pf_pair {
        ($p:expr) => {{
            let b0 = 2 * $p;
            let q_bit = ctx.meta.pair_attn_flags / (1usize << $p);
            if q_bit % 2 == 1 {
                let o = run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                    device,
                    &base,
                    b0,
                    ctx.meta.slots[b0],
                    ctx.meta.aligned_chunks[b0 + 1] + 1,
                    |_| (),
                )
                .0;
                store_pair_to_attn_all::<R>(device, o, &mut attn_all, b0);
            } else {
                run_pf_single!(b0);
                run_pf_single!(b0 + 1);
            }
        }};
    }
    macro_rules! run_pf_first_quad_or_pairs {
        () => {
            if ctx.meta.quad_flags % 2 == 1 {
                let oq = run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                    device,
                    &base,
                    0,
                    ctx.meta.slots[0],
                    ctx.meta.aligned_chunks[3] + 1,
                    |_| (),
                )
                .0;
                store_quad_to_attn_all::<R>(device, oq, &mut attn_all, 0);
            } else {
                run_pf_pair!(0);
                run_pf_pair!(1);
            }
        };
    }

    if const { R::BLOCKS == 2 } {
        run_pf_single!(0);
    } else if const { R::BLOCKS == 4 } {
        run_pf_pair!(0);
        run_pf_single!(2);
    } else if const { R::BLOCKS == 6 } {
        run_pf_first_quad_or_pairs!();
        run_pf_single!(4);
    } else if const { R::BLOCKS == 8 } {
        run_pf_first_quad_or_pairs!();
        run_pf_pair!(2);
        run_pf_single!(6);
    } else if const { R::BLOCKS == 10 } {
        run_pf_first_quad_or_pairs!();
        run_pf_pair!(2);
        run_pf_pair!(3);
        run_pf_single!(8);
    } else {
        run_pf_first_quad_or_pairs!();
        run_pf_pair!(2);
        run_pf_pair!(3);
        run_pf_pair!(4);
        run_pf_single!(10);
    }

    // --- ATTENTION: Step B = Decode block (DEC_BLK = R::BLOCKS - 1) overlapping g0_w ---
    let q_dec_g1 = AttnGroup1::load_and_rope_q_group::<R>(
        device,
        &qkv_q,
        &q_w_dm,
        ctx.cos_all_dm,
        ctx.sin_all_dm,
        R::BLOCKS - 1,
    );
    // SAFETY: `AttnG1 == 1` and `PrefillQBatch == AsrWaves8 * AsrWave8`.
    let q_dec_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]> =
        unsafe { q_dec_g1.reshape() };
    let (dec_out_w, g0_w) = attend_asr_decode_dm_compact::<WAVES, _>(
        device,
        &kv.k[l],
        &kv.v[l],
        &q_dec_w,
        ctx.dec_mask_1024,
        ctx.dec_active_chunks,
        &ctx.dec_wave_chunks,
        ctx.dec_wasted_128_256,
        |d| layer.gate_up[0].stage_weight(d),
    );
    drop(q_dec_w);
    // SAFETY: `AsrWaves8 * AsrWave8 == PrefillQBatch` and prepending singleton `AttnG1`.
    let dec_out_g1: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![AttnG1, TalkGroups, Head],
    > = unsafe { dec_out_w.reshape() };
    store_single_to_attn_all::<R>(device, dec_out_g1, &mut attn_all, R::BLOCKS - 1);

    run_prefill_post_attn::<R, N>(
        device,
        layer,
        ctx.sl464_norms,
        l,
        attn_all,
        &h,
        o_w,
        g0_w,
        prefetch_next,
    )
}
