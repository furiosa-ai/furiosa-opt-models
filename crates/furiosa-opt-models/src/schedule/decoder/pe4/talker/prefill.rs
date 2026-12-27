//! Single-launch 28-layer prefill schedules (`FastTalkerPe4PrefillLaunch` and
//! `FastTalkerPe4PrefillHeadLaunch`) for the 4-PE Talker.

use super::super::common::*;
use super::attention::{
    PrefillAttnCtx, PrefillTileSpan, PreparedKvOffsets, run_prefill_attn_tile, scatter_kv_full,
    scatter_kv_pair_prepared,
};
use super::decode::finish_norm_and_head;
use super::norm::{
    blk64_to_rowmajor_hidden_r, hoist_rope_pos_dm, load_blk_norm_vrf_layer, qkv_views,
    rms_norm_blk32_impl, rowmajor_to_blk32_impl, run_post_attn_mlp,
};
use super::proj::QkvWeightDm32;
use super::weights::{
    FastTalkerPe4, HoistedAttnConsts, HoistedNorms, PrefillAttnSlices32, TalkKvPe4,
};
use super::{
    AttnAllHbm, Blk64, HalfHead, MaxKvChunks, PrefillQBatch32, RowTiles32, TalkBatch32, TalkHidden,
    TalkKvHeads, TalkLayers, TalkQkv, TalkQueries, WaveBounds, Waves4,
};
use crate::models::decoder::attention::qwen3_tts::Talked;
use crate::models::decoder::attention::qwen3_tts::pe4::ops::{GatherPe4, Tiles32};
use crate::tensor::parallel::Chip;
use crate::{Module, Op};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

macro_rules! run_prefill_tiles_loop {
    ($device:expr, $kv:expr, $l:expr, $ctx:expr, $kv_writes:expr, $last_kv_offsets:expr, $slot_ts:expr, $chunk_ts:expr, $last_pf_waves:expr, $attn_all:expr, $iter:path, $off:expr, $last:expr) => {{
        $iter(|b| {
            let p = b - $off;
            let slot = $slot_ts[p].extent::<m![TalkBatch32]>();
            let active_chunks = $chunk_ts[p].extent::<m![MaxKvChunks]>();
            run_prefill_attn_tile::<_, true>(
                $device,
                (&mut $kv.k[$l], &mut $kv.v[$l]),
                &$ctx,
                PrefillTileSpan {
                    slot,
                    active_chunks,
                    tile: b,
                    active_waves: 4,
                },
                &mut $attn_all,
                |d, kl, vl, kd, vd| scatter_kv_full(d, kl, vl, kd, vd, &$kv_writes[p]),
            );
        });
        let p = $last - $off;
        let slot = $slot_ts[p].extent::<m![TalkBatch32]>();
        let active_chunks = $chunk_ts[p].extent::<m![MaxKvChunks]>();
        run_prefill_attn_tile::<_, false>(
            $device,
            (&mut $kv.k[$l], &mut $kv.v[$l]),
            &$ctx,
            PrefillTileSpan {
                slot,
                active_chunks,
                tile: $last,
                active_waves: $last_pf_waves,
            },
            &mut $attn_all,
            |d, kl, vl, kd, vd| {
                scatter_kv_pair_prepared::<PrefillQBatch32>(
                    d,
                    kl,
                    vl,
                    kd,
                    vd,
                    $last_kv_offsets,
                    $last_pf_waves,
                )
            },
        );
    }};
}

pub(super) use run_prefill_tiles_loop;

/// Borrowed prefill inputs forwarded into [`run_prefill_all`].
struct PrefillInputs<'a, R: AxisName> {
    input: &'a Hbm1<bf16, m![R, TalkHidden]>,
    rope_offsets: &'a Hbm1<i32, m![R]>,
    positions: &'a Hbm1<i32, m![R]>,
    kv_writes: &'a Slice<Hbm1<i32, m![TalkKvHeads, PrefillQBatch32]>>,
    slot_ts: &'a Slice<Hbm1<i32, m![1]>>,
    chunk_ts: &'a Slice<Hbm1<i32, m![1]>>,
    last_pf_waves: usize,
}

/// Hoisted per-launch buffers shared across all 28 prefill layers.
struct PrefillLayerCtx<'a, R: AxisName> {
    cos_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    sin_all_dm: &'a Dm1<bf16, PrefillAttnSlices32, m![{ Tiles32<R> }, HalfHead]>,
    pos_all_dm: &'a Dm1<i32, PrefillAttnSlices32, m![{ Tiles32<R> }, 1 # 8]>,
    consts: &'a HoistedAttnConsts<PrefillAttnSlices32>,
    norms: &'a HoistedNorms<PrefillAttnSlices32>,
    kv_writes: &'a Slice<Hbm1<i32, m![TalkKvHeads, PrefillQBatch32]>>,
    last_kv_offsets: &'a PreparedKvOffsets<'a, PrefillQBatch32>,
    slot_ts: &'a Slice<Hbm1<i32, m![1]>>,
    chunk_ts: &'a Slice<Hbm1<i32, m![1]>>,
    last_pf_waves: usize,
}

/// Generic single-launch 28-layer Talker prefill for `R / 32` blocks (`R = 32..=192`) with
/// dynamic `1/2/3/4`-wave tail execution on `R::LAST_TILE`.
#[derive(DeviceSend)]
pub struct FastTalkerPe4PrefillLaunch<'a, R: RowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: RowTiles32> !Op<X> for FastTalkerPe4PrefillLaunch<'_, R> {}

impl<'x, R: RowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &'x mut TalkKvPe4,
    > for FastTalkerPe4PrefillLaunch<'_, R>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &'x mut TalkKvPe4,
        (input, positions, rope_offsets, kv_writes, slot_ts, chunk_ts, last_pf_waves_t): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) {
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let (_h_last, ()) = run_prefill_all(
            self.model,
            device,
            kv,
            &PrefillInputs {
                input,
                rope_offsets,
                positions,
                kv_writes,
                slot_ts,
                chunk_ts,
                last_pf_waves,
            },
            |_| (),
        );
    }
}

/// Generic single-launch 28-layer Talker prefill + fused row-gather + final RMSNorm + `codec_head`
/// on up to 32 selected rows (`head_waves = 1..=4`, `last_pf_waves = 1..=4`), eliminating the
/// separate `GatherPe4` + `CodecHeadPe4Launch` round-trips when prompts finish in prefill.
#[derive(DeviceSend)]
pub struct FastTalkerPe4PrefillHeadLaunch<'a, R: RowTiles32> {
    pub model: &'a FastTalkerPe4,
    pub rows: PhantomData<R>,
}

impl<X, R: RowTiles32> !Op<X> for FastTalkerPe4PrefillHeadLaunch<'_, R> {}

impl<'x, R: RowTiles32, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &'x mut TalkKvPe4,
    > for FastTalkerPe4PrefillHeadLaunch<'_, R>
{
    type Output = (
        HbmTensor<bf16, Chip, m![TalkBatch32, TalkHidden]>,
        HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
    );

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &'x mut TalkKvPe4,
        (
            input,
            positions,
            rope_offsets,
            kv_writes,
            slot_ts,
            chunk_ts,
            head_offsets,
            head_waves_t,
            last_pf_waves_t,
        ): (
            &'x HbmTensor<bf16, Chip, m![R, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch32]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkBatch32]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let head_waves = head_waves_t.extent::<m![5]>();
        let last_pf_waves = last_pf_waves_t.extent::<m![5]>();
        let (h_last, codec_w) = run_prefill_all(
            self.model,
            device,
            kv,
            &PrefillInputs {
                input,
                rope_offsets,
                positions,
                kv_writes,
                slot_ts,
                chunk_ts,
                last_pf_waves,
            },
            |d| self.model.codec_head.stage_weight(d),
        );
        let h_rm = blk64_to_rowmajor_hidden_r(device, &h_last);
        let h_sel: Hbm1<bf16, m![TalkBatch32, TalkHidden]> =
            Op::forward(&GatherPe4, &mut *device, (&h_rm, head_offsets));
        let h_sel_blk = rowmajor_to_blk32_impl::<TalkBatch32, true, false>(
            device,
            &h_sel,
            head_waves,
            Waves4::SIZE,
        );
        finish_norm_and_head(self.model, device, &h_sel_blk, codec_w, head_waves)
    }
}

/// Single-launch 28-layer Talker packing up to `32` active decode rows (tile `0`, dynamic
/// `decode_waves`) + `32 / 64 / 96 / 128 / 160` prefill rows (tiles `1..`, dynamic
/// `last_pf_waves` on `R::LAST_TILE`) into ONE BF16 weight read.
/// Prefill tiles scatter and attend before decode tile `0` in every layer, so a completing
/// prompt's final token in tile `0` sees its own prefill KV immediately.
fn run_prefill_layer<R: RowTiles32, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    (l, h, qkv_w): (
        usize,
        Hbm1<bf16, Blk64<R, TalkHidden>>,
        QkvWeightDm32<TalkHidden, TalkQkv>,
    ),
    ctx: &PrefillLayerCtx<'_, R>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
    let PrefillLayerCtx {
        cos_all_dm,
        sin_all_dm,
        pos_all_dm,
        consts,
        norms,
        kv_writes,
        last_kv_offsets,
        slot_ts,
        chunk_ts,
        last_pf_waves,
    } = *ctx;
    let layer = &model.layers[l];
    let in_w_vrf = load_blk_norm_vrf_layer(device, &norms.in_norm_all_dm, l);
    let (normed, ()) = rms_norm_blk32_impl::<R, false, true, _>(
        device,
        h.view(),
        &in_w_vrf,
        Waves4::SIZE,
        last_pf_waves,
        |_| (),
    );
    drop(in_w_vrf);
    let (qkv, o_w0) = layer.qkv_proj.run_staged_impl::<R, false, true, _>(
        device,
        qkv_w,
        &normed,
        Waves4::SIZE,
        last_pf_waves,
        |d| layer.o_proj.stage_weight0(d),
    );

    // SAFETY: `Blk128<R, TalkQkv> == [Tiles32<R>, 32, 32, 128]`, `Tile32 == Waves4 * Wave8`.
    let (qkv_q, qkv_kv) = qkv_views(&qkv);

    let q_w_dm = norms.q_view(l);
    let k_w_dm = norms.k_view(l);
    let attn_ctx = PrefillAttnCtx {
        qkv_q: &qkv_q,
        qkv_kv: &qkv_kv,
        q_w_dm: &q_w_dm,
        k_w_dm: &k_w_dm,
        cos_all_dm,
        sin_all_dm,
        pos_all_dm,
        consts,
    };

    let mut attn_all: AttnAllHbm<R> = HbmTensor::new();

    run_prefill_tiles_loop!(
        device,
        kv,
        l,
        attn_ctx,
        kv_writes,
        last_kv_offsets,
        slot_ts,
        chunk_ts,
        last_pf_waves,
        attn_all,
        R::for_each_prefix_tile,
        0,
        R::LAST_TILE
    );

    // SAFETY: `TalkKvHeads * TalkGroups * TwoHalves == TalkQueries / 64`, `Waves4 * Wave8 == Tile32`.
    let attn_out: Hbm1<bf16, Blk64<R, TalkQueries>> = unsafe { attn_all.reshape() };

    run_post_attn_mlp::<R, false, true, N>(
        layer,
        device,
        o_w0,
        (&attn_out, &h),
        &norms.post_norm_all_dm,
        (
            l,
            WaveBounds {
                tile0: Waves4::SIZE,
                last: last_pf_waves,
            },
        ),
        prefetch_next,
    )
}

fn run_prefill_all<R: RowTiles32, N>(
    model: &FastTalkerPe4,
    device: &mut Device,
    kv: &mut TalkKvPe4,
    inputs: &PrefillInputs<'_, R>,
    prefetch_after_last: impl FnOnce(&mut Device) -> N,
) -> (Hbm1<bf16, Blk64<R, TalkHidden>>, N) {
    let (_cos_all, _sin_all, cos_all_dm, sin_all_dm, pos_all_dm) =
        hoist_rope_pos_dm::<R>(model, device, inputs.rope_offsets, inputs.positions);
    let consts = HoistedAttnConsts::<PrefillAttnSlices32>::load(model, device);
    let norms = HoistedNorms::<PrefillAttnSlices32>::load(model, device);
    let last_kv_offsets = PreparedKvOffsets::prepare(
        device,
        &inputs.kv_writes[R::LAST_TILE],
        inputs.last_pf_waves,
    );

    let mut h = rowmajor_to_blk32_impl::<R, false, true>(
        device,
        inputs.input,
        Waves4::SIZE,
        inputs.last_pf_waves,
    );
    let mut qkv_w = model.layers[0].qkv_proj.stage_weight(device);
    let ctx = PrefillLayerCtx {
        cos_all_dm: &cos_all_dm,
        sin_all_dm: &sin_all_dm,
        pos_all_dm: &pos_all_dm,
        consts: &consts,
        norms: &norms,
        kv_writes: inputs.kv_writes,
        last_kv_offsets: &last_kv_offsets,
        slot_ts: inputs.slot_ts,
        chunk_ts: inputs.chunk_ts,
        last_pf_waves: inputs.last_pf_waves,
    };

    for l in 0..TalkLayers::SIZE - 1 {
        let (h_next, next_qkv_w) = run_prefill_layer(model, device, kv, (l, h, qkv_w), &ctx, |d| {
            model.layers[l + 1].qkv_proj.stage_weight(d)
        });
        h = h_next;
        qkv_w = next_qkv_w;
    }
    run_prefill_layer(
        model,
        device,
        kv,
        (TalkLayers::SIZE - 1, h, qkv_w),
        &ctx,
        prefetch_after_last,
    )
}
