//! Single-launch 28-layer decode schedule (`FastTalkerPe4DecodeLaunch`) for the 4-PE Talker.

use super::super::common::*;
use super::attention::{
    OnlineAttnState, PreparedKvOffsets, attend_chunk, attend_decode_chunks, finalize_attend_waves,
    load_decode_kv_chunk_waves, load_qkv_norm_rope, scatter_kv_pair_prepared,
};
use super::fused::SingleDenseSwiGlu;
use super::norm::{
    blk64_to_rowmajor_hidden_waves, load_blk_norm_vrf_layer, load_rope_vrf, qkv_views,
    rms_norm_blk32_impl, rms_norm_blk32_tile0_waves, rowmajor_to_blk32_impl,
};
use super::proj::{CodecHeadWeightDm32, QkvWeightDm32};
use super::weights::{AttnSlices32, FastTalkerPe4, HoistedAttnConsts, HoistedNorms, TalkKvPe4};
use super::{
    Blk64, HalfHead, MaxKvChunks, RowTiles32, TalkBatch32, TalkHidden, TalkKvHeads, TalkLayers,
    TalkQkv, TalkedPad, WaveBounds, Waves4,
};
use crate::models::decoder::attention::Head;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::GatherPe4;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

/// Borrowed per-launch constants and hoisted norms shared across all 28 decode layers.
struct DecodeCtx<'a> {
    cos_dm: &'a Dm1<bf16, AttnSlices32, m![HalfHead]>,
    sin_dm: &'a Dm1<bf16, AttnSlices32, m![HalfHead]>,
    pos_dm: &'a Dm1<i32, AttnSlices32, m![1 # 8]>,
    consts: &'a HoistedAttnConsts<AttnSlices32>,
    norms: &'a HoistedNorms<AttnSlices32>,
    kv_offsets: &'a PreparedKvOffsets<'a, TalkBatch32>,
    active_chunks: usize,
    active_waves: usize,
}

#[derive(DeviceSend)]
pub struct FastTalkerPe4DecodeLaunch<'a> {
    pub model: &'a FastTalkerPe4,
}

impl<X> !Op<X> for FastTalkerPe4DecodeLaunch<'_> {}

impl<'x, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut TalkKvPe4,
    > for FastTalkerPe4DecodeLaunch<'_>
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
        (input, positions, rope_offsets, kv_write_offsets, active_chunks_t, active_waves_t): (
            &'x HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let cos_rows: Hbm1<bf16, m![TalkBatch32, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_cos, rope_offsets),
        );
        let sin_rows: Hbm1<bf16, m![TalkBatch32, HalfHead]> = Op::forward(
            &GatherPe4,
            &mut *device,
            (&self.model.rope_sin, rope_offsets),
        );
        let cos_dm: Dm1<bf16, AttnSlices32, m![HalfHead]> = cos_rows.to_dm(&mut device.tdma);
        let sin_dm: Dm1<bf16, AttnSlices32, m![HalfHead]> = sin_rows.to_dm(&mut device.tdma);
        let pos_dm: Dm1<i32, AttnSlices32, m![1 # 8]> = positions.to_dm(&mut device.tdma);
        let consts = HoistedAttnConsts::<AttnSlices32>::load(self.model, device);
        let norms = HoistedNorms::<AttnSlices32>::load(self.model, device);
        let active_chunks = active_chunks_t.extent::<m![MaxKvChunks]>();
        let active_waves = active_waves_t.extent::<m![5]>();
        let kv_offsets = PreparedKvOffsets::prepare(device, kv_write_offsets, active_waves);

        let ctx = DecodeCtx {
            cos_dm: &cos_dm,
            sin_dm: &sin_dm,
            pos_dm: &pos_dm,
            consts: &consts,
            norms: &norms,
            kv_offsets: &kv_offsets,
            active_chunks,
            active_waves,
        };
        if active_waves <= 3 {
            run_decode_all::<true>(self.model, device, kv, input, &ctx)
        } else {
            run_decode_all::<false>(self.model, device, kv, input, &ctx)
        }
    }
}

fn run_decode_layer<const DMA_BOUND: bool, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    (l, h, qkv_w): (
        usize,
        Hbm1<bf16, Blk64<TalkBatch32, TalkHidden>>,
        QkvWeightDm32<TalkHidden, TalkQkv>,
    ),
    ctx: &DecodeCtx<'_>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<TalkBatch32, TalkHidden>>, N) {
    let DecodeCtx {
        cos_dm,
        sin_dm,
        pos_dm,
        consts,
        norms,
        kv_offsets,
        active_chunks,
        active_waves,
    } = *ctx;
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, o_w0) = rms_norm_blk32_impl::<TalkBatch32, true, false, _>(
        device,
        h.view(),
        &in_w_vrf,
        active_waves,
        Waves4::SIZE,
        |d| layer.o_proj.stage_weight0(d),
    );
    drop(in_w_vrf);
    let (qkv, o_w1) = layer
        .qkv_proj
        .run_staged_impl::<TalkBatch32, true, false, _>(
            device,
            qkv_w,
            &normed,
            active_waves,
            Waves4::SIZE,
            |d| layer.o_proj.stage_weight1(d),
        );
    let (qkv_q, qkv_kv) = qkv_views(&qkv);
    let (q_w_dm, k_w_dm) = (norms.q_view(l), norms.k_view(l));
    let (cos_vrf, sin_vrf) = (load_rope_vrf(device, cos_dm), load_rope_vrf(device, sin_dm));
    let (q_dm, k_dm, v_dm_1d) = load_qkv_norm_rope::<TalkBatch32, AttnSlices32, false>(
        device,
        (&qkv_q, &qkv_kv),
        (&q_w_dm, &k_w_dm),
        (cos_vrf, sin_vrf),
        0,
        active_waves,
    );
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    let k_dm_1d: DmV1<'_, bf16, AttnSlices32, m![Head]> = unsafe { k_dm.view().reshape() };
    scatter_kv_pair_prepared::<TalkBatch32>(
        device,
        &mut kv.k[l],
        &mut kv.v[l],
        k_dm_1d,
        v_dm_1d.view(),
        kv_offsets,
        active_waves,
    );

    let (mut attn_state, mut chunk_base_dm) = OnlineAttnState::from_consts(consts, device, pos_dm);
    let last_c = active_chunks - 1;
    attend_decode_chunks(
        device,
        (&kv.k[l], &kv.v[l]),
        &q_dm,
        (pos_dm, consts),
        (0, last_c, active_waves),
        &mut attn_state,
        &mut chunk_base_dm,
    );
    let k_last = load_decode_kv_chunk_waves(device, &kv.k[l], last_c, active_waves);
    let v_last = load_decode_kv_chunk_waves(device, &kv.v[l], last_c, active_waves);

    let dec_waves = WaveBounds {
        tile0: active_waves,
        last: Waves4::SIZE,
    };
    macro_rules! two_halves {
        ($proj:expr, $w0:expr, $w1:expr, $inp:expr, $res:expr, $pf:expr) => {{
            let (o, n, ()) = $proj.run_halves_impl::<TalkBatch32, true, false, true, _, ()>(
                device,
                $w0,
                ($inp, $res),
                dec_waves,
                |d| ($w1, ($pf)(d)),
                |_| (),
            );
            (o, n)
        }};
    }

    macro_rules! attend_and_post {
        ($o_pf:expr, $norm_pf:expr) => {{
            attend_chunk(
                device,
                &q_dm,
                (k_last, v_last),
                pos_dm,
                &chunk_base_dm,
                &consts.offsets_dm,
                &mut attn_state,
            );
            let attn_out = finalize_attend_waves(
                device,
                &attn_state.running_sum,
                &attn_state.acc,
                active_waves,
            );
            let (h_mid, o_tok) = two_halves!(layer.o_proj, o_w0, o_w1, &attn_out, &h, $o_pf);
            let post_w_vrf = load_blk_norm_vrf_layer(device, &norms.post_norm_all_dm, l);
            let (normed2, norm_tok) = rms_norm_blk32_impl::<TalkBatch32, true, false, _>(
                device,
                h_mid.view(),
                &post_w_vrf,
                active_waves,
                Waves4::SIZE,
                $norm_pf,
            );
            drop(post_w_vrf);
            (h_mid, normed2, o_tok, norm_tok)
        }};
    }
    if const { DMA_BOUND } {
        let g0_w = layer.gate_up[0].stage_weight(device);
        let (h_mid, normed2, g1_w, g2_w) =
            attend_and_post!(|d| layer.gate_up[1].stage_weight(d), |d| layer.gate_up[2]
                .stage_weight(d));
        let (act, down_w0, down_w1, ()) =
            SingleDenseSwiGlu::run_thirds_impl::<TalkBatch32, true, false, _, _, ()>(
                device,
                g0_w,
                &normed2,
                dec_waves,
                |d| (g1_w, layer.down_proj.stage_weight0(d)),
                |d| (g2_w, layer.down_proj.stage_weight1(d)),
                |_| (),
            );
        two_halves!(
            layer.down_proj,
            down_w0,
            down_w1,
            &act,
            &h_mid,
            prefetch_next
        )
    } else {
        let (h_mid, normed2, g0_w, ()) =
            attend_and_post!(|d| layer.gate_up[0].stage_weight(d), |_| ());
        let (act, (), (), down_w0) =
            SingleDenseSwiGlu::run_thirds_impl::<TalkBatch32, true, false, (), (), _>(
                device,
                g0_w,
                &normed2,
                dec_waves,
                |d| (layer.gate_up[1].stage_weight(d), ()),
                |d| (layer.gate_up[2].stage_weight(d), ()),
                |d| layer.down_proj.stage_weight0(d),
            );
        let (out, (), next) = layer
            .down_proj
            .run_halves_impl::<TalkBatch32, true, false, false, (), _>(
                device,
                down_w0,
                (&act, &h_mid),
                dec_waves,
                |d| (layer.down_proj.stage_weight1(d), ()),
                prefetch_next,
            );
        (out, next)
    }
}

pub(super) fn finish_norm_and_head<R: RowTiles32>(
    model: &FastTalkerPe4,
    device: &mut Device,
    h_last: &Hbm1<bf16, Blk64<R, TalkHidden>>,
    codec_w: CodecHeadWeightDm32,
    active_waves: usize,
) -> (
    Hbm1<bf16, m![TalkBatch32, TalkHidden]>,
    Hbm1<bf16, m![TalkBatch32, TalkedPad]>,
) {
    let h_norm_blk = rms_norm_blk32_tile0_waves(device, h_last, &model.norm, active_waves);
    let logits = model
        .codec_head
        .run_staged_waves(device, codec_w, &h_norm_blk, active_waves);
    let h_norm = blk64_to_rowmajor_hidden_waves(device, &h_norm_blk, active_waves);
    (h_norm, logits)
}

fn run_decode_all<const DMA_BOUND: bool>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    input: &Hbm1<bf16, m![TalkBatch32, TalkHidden]>,
    ctx: &DecodeCtx<'_>,
) -> (
    Hbm1<bf16, m![TalkBatch32, TalkHidden]>,
    Hbm1<bf16, m![TalkBatch32, TalkedPad]>,
) {
    let mut h = rowmajor_to_blk32_impl::<TalkBatch32, true, false>(
        device,
        input,
        ctx.active_waves,
        Waves4::SIZE,
    );
    let mut qkv_w = model.layers[0].qkv_proj.stage_weight(device);

    for l in 0..TalkLayers::SIZE - 1 {
        let (h_next, next_qkv_w) =
            run_decode_layer::<DMA_BOUND, _>(model, device, kv, (l, h, qkv_w), ctx, |d| {
                model.layers[l + 1].qkv_proj.stage_weight(d)
            });
        h = h_next;
        qkv_w = next_qkv_w;
    }
    let (h_last, codec_w) = run_decode_layer::<DMA_BOUND, _>(
        model,
        device,
        kv,
        (TalkLayers::SIZE - 1, h, qkv_w),
        ctx,
        |d| model.codec_head.stage_weight(d),
    );
    finish_norm_and_head(model, device, &h_last, codec_w, ctx.active_waves)
}
