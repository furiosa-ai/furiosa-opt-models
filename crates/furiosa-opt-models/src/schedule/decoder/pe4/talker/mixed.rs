//! Single-launch 28-layer mixed decode + chunked-prefill schedule (`FastTalkerPe4MixedLaunch`)
//! for the 4-PE Talker.

use super::super::common::*;
use super::attention::{
    OnlineAttnState, PrefillAttnCtx, PrefillTileSpan, PreparedKvOffsets, attend_decode_chunks,
    finalize_attend_dm, load_qkv_norm_rope, run_prefill_attn_tile, scatter_kv_full,
    scatter_kv_pair_prepared, store_attn_tile_waves,
};
use super::decode::finish_norm_and_head;
use super::norm::{
    PosBlocks, RopeBlocks, extract_pos_tile, hoist_rope_pos_dm, load_blk_norm_vrf_layer,
    load_rope_vrf, load_rope_vrf_tile, qkv_views, rms_norm_blk32_impl, rowmajor_to_blk32_impl,
    run_post_attn_mlp,
};
use super::prefill::run_prefill_tiles_loop;
use super::proj::QkvWeightDm32;
use super::weights::{
    AttnSlices32, FastTalkerPe4, HoistedAttnConsts, HoistedNorms, PrefillAttnSlices32, TalkKvPe4,
};
use super::{
    AttnAllHbm, Blk64, HalfHead, MaxKvChunks, MixedRowTiles32, PrefillQBatch32, TalkBatch32,
    TalkHidden, TalkKvHeads, TalkLayers, TalkQkv, TalkQueries, TalkedPad, WaveBounds,
};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::Tiles32;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

#[derive(DeviceSend)]
pub struct FastTalkerPe4MixedLaunch<'a, R: MixedRowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: MixedRowTiles32> !Op<X> for FastTalkerPe4MixedLaunch<'_, R> {}

struct MixedCtx<'a, R: MixedRowTiles32> {
    model: &'a FastTalkerPe4,
    cos_blocks: &'a RopeBlocks<'a, R>,
    sin_blocks: &'a RopeBlocks<'a, R>,
    pos_blocks: &'a PosBlocks<'a, R>,
    cos_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &'a Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    pf_consts: &'a HoistedAttnConsts<PrefillAttnSlices32>,
    norms: &'a HoistedNorms<PrefillAttnSlices32>,
    dec_kv_offsets: &'a PreparedKvOffsets<'a, TalkBatch32>,
    dec_active_chunks: usize,
    dec_active_waves: usize,
    pf_kv_writes: &'a Slice<Hbm1<i32, m![TalkKvHeads, PrefillQBatch32]>>,
    last_pf_kv_offsets: &'a PreparedKvOffsets<'a, PrefillQBatch32>,
    pf_slot_ts: &'a Slice<Hbm1<i32, m![1]>>,
    pf_chunk_ts: &'a Slice<Hbm1<i32, m![1]>>,
    last_pf_waves: usize,
}

impl<'x, R: MixedRowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4MixedLaunch<'_, R>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkedPad]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut TalkKvPe4,
        (
            input,
            positions,
            rope_offsets,
            dec_kv_write_offsets,
            dec_active_chunks_t,
            dec_active_waves_t,
            pf_kv_writes,
            pf_slot_ts,
            pf_chunk_ts,
            last_pf_waves_t,
        ): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let (cos_all, sin_all, cos_all_dm, sin_all_dm, pos_all_dm) =
            hoist_rope_pos_dm::<R>(self.model, device, rope_offsets, positions);
        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let cos_blocks: RopeBlocks<'_, R> = unsafe { cos_all.view().reshape() };
        let sin_blocks: RopeBlocks<'_, R> = unsafe { sin_all.view().reshape() };
        // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
        let pos_blocks: PosBlocks<'_, R> = unsafe { positions.view().reshape() };
        let pf_consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<PrefillAttnSlices32>::load(self.model, device);
        let dec_active_chunks = dec_active_chunks_t.extent::<m![MaxKvChunks]>();
        let dec_active_waves = dec_active_waves_t.extent::<m![5]>();
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let dec_kv_offsets =
            PreparedKvOffsets::prepare(device, dec_kv_write_offsets, dec_active_waves);
        let last_pf_kv_offsets =
            PreparedKvOffsets::prepare(device, &pf_kv_writes[R::LAST_TILE - 1], last_pf_waves);

        let mut h =
            rowmajor_to_blk32_impl::<R, true, true>(device, input, dec_active_waves, last_pf_waves);
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        let mctx = MixedCtx {
            model: self.model,
            cos_blocks: &cos_blocks,
            sin_blocks: &sin_blocks,
            pos_blocks: &pos_blocks,
            cos_all_dm: &cos_all_dm,
            sin_all_dm: &sin_all_dm,
            pos_all_dm: &pos_all_dm,
            pf_consts: &pf_consts,
            norms: &norms,
            dec_kv_offsets: &dec_kv_offsets,
            dec_active_chunks,
            dec_active_waves,
            pf_kv_writes,
            last_pf_kv_offsets: &last_pf_kv_offsets,
            pf_slot_ts,
            pf_chunk_ts,
            last_pf_waves,
        };
        for l in 0..TalkLayers::SIZE - 1 {
            let (h_next, next_qkv_w) =
                run_mixed_layer::<R, false, _>(&mctx, device, kv, l, h, qkv_w, |d| {
                    self.model.layers[l + 1].qkv_proj.stage_weight(d)
                });
            h = h_next;
            qkv_w = next_qkv_w;
        }
        let (h_last, codec_w) =
            run_mixed_layer::<R, true, _>(&mctx, device, kv, TalkLayers::SIZE - 1, h, qkv_w, |d| {
                self.model.codec_head.stage_weight(d)
            });

        finish_norm_and_head(self.model, device, &h_last, codec_w, dec_active_waves)
    }
}

fn run_mixed_layer<R: MixedRowTiles32, const FINAL_LAYER: bool, N>(
    c: &MixedCtx<'_, R>,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    l: usize,
    h: Hbm1<bf16, Blk64<R, TalkHidden>>,
    qkv_w: QkvWeightDm32<TalkHidden, TalkQkv>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
    let MixedCtx {
        model,
        cos_blocks,
        sin_blocks,
        pos_blocks,
        cos_all_dm,
        sin_all_dm,
        pos_all_dm,
        pf_consts,
        norms,
        dec_kv_offsets,
        dec_active_chunks: _,
        dec_active_waves,
        pf_kv_writes,
        last_pf_kv_offsets,
        pf_slot_ts,
        pf_chunk_ts,
        last_pf_waves,
    } = *c;
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, ()) = rms_norm_blk32_impl::<R, true, true, _>(
        device,
        h.view(),
        &in_w_vrf,
        dec_active_waves,
        last_pf_waves,
        |_| (),
    );
    drop(in_w_vrf);
    let (qkv, o_w0) = layer.qkv_proj.run_staged_impl::<R, true, true, _>(
        device,
        qkv_w,
        &normed,
        dec_active_waves,
        last_pf_waves,
        |d| layer.o_proj.stage_weight0(d),
    );

    let (qkv_q, qkv_kv) = qkv_views(&qkv);

    let q_w_pf = norms.q_view(l);
    let k_w_pf = norms.k_view(l);
    let attn_ctx = PrefillAttnCtx {
        qkv_q: &qkv_q,
        qkv_kv: &qkv_kv,
        q_w_dm: &q_w_pf,
        k_w_dm: &k_w_pf,
        cos_all_dm,
        sin_all_dm,
        pos_all_dm,
        consts: pf_consts,
    };

    let mut attn_all: AttnAllHbm<R> = HbmTensor::new();

    // 1) Prefill tiles (1..=LAST_TILE) FIRST so completing prompts' KV is live for decode tile 0.
    run_prefill_tiles_loop!(
        device,
        kv,
        l,
        attn_ctx,
        pf_kv_writes,
        last_pf_kv_offsets,
        pf_slot_ts,
        pf_chunk_ts,
        last_pf_waves,
        attn_all,
        R::for_each_middle_tile,
        1,
        R::LAST_TILE
    );

    // 2) Decode tile 0 SECOND (sees freshly scattered prefill KV from step 1), then O-proj + MLP.
    // On the unrolled final layer (`FINAL_LAYER`), reload the small attention constants, norms,
    // and tile-0 RoPE/pos from HBM after prefill attention so hoisted DM tensors whose lifetime
    // ends at layer 27 cannot be reclaimed across the prefill chunk loop.
    let finish_decode_and_mlp = |device: &mut Device,
                                 kv: &mut TalkKvPe4,
                                 mut attn_all: AttnAllHbm<R>,
                                 dec_consts: &HoistedAttnConsts<PrefillAttnSlices32>,
                                 dec_norms: &HoistedNorms<PrefillAttnSlices32>,
                                 cos_vrf: Vrf1<f32, PrefillAttnSlices32, m![HalfHead]>,
                                 sin_vrf: Vrf1<f32, PrefillAttnSlices32, m![HalfHead]>,
                                 dec_pos_dm: Dm1<i32, PrefillAttnSlices32, m![1 # 8]>|
     -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
        let q_w_dec = dec_norms.q_view(l);
        let k_w_dec = dec_norms.k_view(l);
        let (q_dm, k_dm, v_dm_1d) = load_qkv_norm_rope::<R, PrefillAttnSlices32, false>(
            device,
            (&qkv_q, &qkv_kv),
            (&q_w_dec, &k_w_dec),
            (cos_vrf, sin_vrf),
            0,
            dec_active_waves,
        );

        // SAFETY: `PrefillQBatch32 == TalkBatch32`.
        let k_dm_dec: DmV1<'_, bf16, AttnSlices32, m![Head]> = unsafe { k_dm.view().reshape() };
        let v_dm_dec: DmV1<'_, bf16, AttnSlices32, m![Head]> = unsafe { v_dm_1d.view().reshape() };
        scatter_kv_pair_prepared::<TalkBatch32>(
            device,
            &mut kv.k[l],
            &mut kv.v[l],
            k_dm_dec,
            v_dm_dec,
            dec_kv_offsets,
            dec_active_waves,
        );

        let (mut attn_state, mut chunk_base_dm) =
            OnlineAttnState::from_consts(dec_consts, device, &dec_pos_dm);
        attend_decode_chunks(
            device,
            (&kv.k[l], &kv.v[l]),
            &q_dm,
            (&dec_pos_dm, dec_consts),
            (0, c.dec_active_chunks, dec_active_waves),
            &mut attn_state,
            &mut chunk_base_dm,
        );
        let out_dm = finalize_attend_dm(device, &attn_state.running_sum, &attn_state.acc);
        store_attn_tile_waves::<R, false>(device, out_dm, &mut attn_all, 0, dec_active_waves);

        // SAFETY: `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`, `Waves4 * Wave8 == Tile32`.
        let attn_out: Hbm1<bf16, Blk64<R, TalkQueries>> = unsafe { attn_all.reshape() };
        run_post_attn_mlp::<R, true, true, N>(
            layer,
            device,
            o_w0,
            (&attn_out, &h),
            &dec_norms.post_norm_all_dm,
            (
                l,
                WaveBounds {
                    tile0: dec_active_waves,
                    last: c.last_pf_waves,
                },
            ),
            prefetch_next,
        )
    };

    if const { FINAL_LAYER } {
        let l27_consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(model, device);
        let l27_norms = HoistedNorms::<PrefillAttnSlices32>::load(model, device);
        let cos0_dm: Dm1<bf16, PrefillAttnSlices32, m![HalfHead]> =
            tile32!(ro cos_blocks, R, 0, PrefillQBatch32, HalfHead).to_dm(&mut device.tdma);
        let sin0_dm: Dm1<bf16, PrefillAttnSlices32, m![HalfHead]> =
            tile32!(ro sin_blocks, R, 0, PrefillQBatch32, HalfHead).to_dm(&mut device.tdma);
        let pos0_dm: Dm1<i32, PrefillAttnSlices32, m![1 # 8]> =
            tile32!(ro pos_blocks, R, 0, PrefillQBatch32).to_dm(&mut device.tdma);
        let cos_vrf = load_rope_vrf(device, &cos0_dm);
        let sin_vrf = load_rope_vrf(device, &sin0_dm);
        finish_decode_and_mlp(
            device,
            kv,
            attn_all,
            &l27_consts,
            &l27_norms,
            cos_vrf,
            sin_vrf,
            pos0_dm,
        )
    } else {
        let cos_vrf = load_rope_vrf_tile(device, cos_all_dm, 0);
        let sin_vrf = load_rope_vrf_tile(device, sin_all_dm, 0);
        let dec_pos_dm = extract_pos_tile(device, pos_all_dm, 0);
        finish_decode_and_mlp(
            device, kv, attn_all, pf_consts, norms, cos_vrf, sin_vrf, dec_pos_dm,
        )
    }
}
