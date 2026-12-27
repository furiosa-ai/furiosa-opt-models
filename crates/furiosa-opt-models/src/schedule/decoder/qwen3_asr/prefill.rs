//! Single-launch 28-layer multi-clip tightly packed Qwen3-ASR prefill (`R in {64..768}`)
//! with on-device audio splicing, grouped switch-broadcast causal attention, and fused step-0 argmax.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::ops::index::gather::Gather;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

use super::embed::{assemble_prefill, blk_to_rowmajor};
use super::kv_prefill::{
    store_kv_pair_128, store_kv_single_aligned, store_pair_to_attn_all, store_quad_to_attn_all,
    store_single_to_attn_all,
};
use super::norm::rms_norm_blk_waves;
use super::prefill_attn::{
    AttnGroup1, AttnGroup2, AttnGroup4, PrefillAttnBase, PrefillBlockFallback,
    attend_asr_prefill_block, hoist_prefill_rope_and_pos, load_and_rope_prefill_kv,
    run_group_q_only, run_prefill_post_attn,
};
use super::prefill_proj::prefill_qkv_staged;
use super::rope::{head_norm_rope_dm_hoisted, load_rope_vrf_8pe_view};
use super::weights::{FastAsrDecoder, HoistedAsrAttnConsts, HoistedHeadNorms, HoistedSl464Norms};
use super::{
    AsrAudioBufCap, AsrBatch, AsrKv, AsrKvSlots, AsrQkvWeightDm, AsrWave8, AsrWaves8, AttnCluster,
    AttnG1, AttnG2, AttnG2Heads, AttnG4, AttnG4Heads, Blk, Blk32, HalfHead, KvSplitAllView,
    MaxAsrKvChunks, PrefillAttnAllHbm, PrefillAttnSlices, PrefillKeep, PrefillMaskDm, PrefillPosDm,
    PrefillQBatch, PrefillRopeDm, PrefillShape, QkvHalves, QkvKvView, QkvQView, TalkGroups,
    TalkHidden, TalkKvHeads, TalkLayers, Tiles64, TwoHalves, hoist_extents,
};

type PrefillDm<E> = DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, E>;

pub(crate) type PrefillInput<'x, R> = (
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![R]>,
    &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x Slice<HbmTensor<i32, Chip, m![1]>>,
    &'x HbmTensor<f32, Chip, m![R]>,
    &'x HbmTensor<i32, Chip, m![PrefillKeep]>,
    &'x HbmTensor<i32, Chip, m![1]>,
);

/// Single-launch 28-layer multi-clip packed Qwen3-ASR prefill (`R in {64, 128, 256, 384, 512, 640, 768}`).
#[derive(DeviceSend)]
pub struct FastAsrPrefillLaunch<'a, R: PrefillShape> {
    pub model: &'a FastAsrDecoder,
    pub _rows: PhantomData<R>,
}

impl<R: PrefillShape, X> !Op<X> for FastAsrPrefillLaunch<'_, R> {}

impl<'x, R: PrefillShape, E> Module<PrefillInput<'x, R>, E, &mut AsrKv>
    for FastAsrPrefillLaunch<'_, R>
{
    type Output = HbmTensor<i32, Chip, m![PrefillKeep]>;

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
            kv_writes,
            slot_ts,
            chunk_ts,
            kv_read_offsets,
            aligned_chunk_ts,
            pair_slot_ts,
            _quad_slot_ts,
            mixed_slot_a_ts,
            mixed_slot_b_ts,
            mixed_chunk_a_ts,
            mixed_chunk_b_ts,
            mixed_is_b,
            keep_row_offsets,
            keep_waves_t,
        ): PrefillInput<'x, R>,
    ) -> Self::Output {
        let (cos_all_dm, sin_all_dm, pos_all_dm) =
            hoist_prefill_rope_and_pos::<R>(device, self.model, positions, rope_offsets);
        // SAFETY: `R == Tiles64<R> * PrefillQBatch`.
        let mixed_is_b_b: HbmTensorView<'_, f32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { mixed_is_b.view().reshape() };
        let mut mixed_is_b_all_dm: PrefillMaskDm<R> = DmTensor::new();
        #[unroll]
        for b in 0..R::BLOCKS {
            let is_b_dm_b: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> =
                mixed_is_b_b
                    .tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        PrefillQBatch
                    ]>(b)
                    .to_dm(&mut device.tdma);
            device
                .main
                .begin(is_b_dm_b.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit_view(
                    mixed_is_b_all_dm
                        .view_mut()
                        .tile::<m![{ Tiles64<R> }], 1, m![
                            { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                            1 # 8
                        ]>(b),
                );
        }
        let mixed_is_a_all_dm: PrefillMaskDm<R> = device
            .main
            .begin(mixed_is_b_all_dm.view())
            .fetch::<m![{ Tiles64<R> }], m![1 # 8]>()
            .collect::<m![{ Tiles64<R> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let meta = HoistedPrefillMeta {
            slots: hoist_extents!(slot_ts, m![65], AsrBatch::SIZE, R::BLOCKS; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            chunks: hoist_extents!(chunk_ts, m![17], 1usize, R::BLOCKS; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            aligned_chunks: hoist_extents!(aligned_chunk_ts, m![17], MaxAsrKvChunks::SIZE, R::BLOCKS; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
            aligned_base: aligned_chunk_ts[R::BLOCKS].extent::<m![17]>(),
            flags: aligned_chunk_ts[R::BLOCKS + 1].extent::<m![64]>(),
            pair_slots: hoist_extents!(
                pair_slot_ts,
                m![65],
                AsrBatch::SIZE,
                if R::BLOCKS <= 8 { R::BLOCKS / 2 } else { 0 };
                0, 1, 2, 3
            ),
        };

        let consts = HoistedAsrAttnConsts::<PrefillAttnSlices>::load(self.model, device);
        let sl464_norms = HoistedSl464Norms::load(self.model, device);
        let head_norms = HoistedHeadNorms::<PrefillAttnSlices>::load(self.model, device);
        let ctx = PrefillLaunchCtx {
            cos_all_dm: &cos_all_dm,
            sin_all_dm: &sin_all_dm,
            pos_all_dm: &pos_all_dm,
            mixed_is_a_all_dm: &mixed_is_a_all_dm,
            mixed_is_b_all_dm: &mixed_is_b_all_dm,
            consts: &consts,
            sl464_norms: &sl464_norms,
            head_norms: &head_norms,
            meta: &meta,
            kv_writes,
            mixed_slot_a_ts,
            mixed_slot_b_ts,
            mixed_chunk_a_ts,
            mixed_chunk_b_ts,
            kv_read_offsets,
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
                run_prefill_layer(self.model, device, kv, l, h, qkv_w, &ctx, |d| {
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

        let keep_waves = keep_waves_t.extent::<m![3]>();
        let mut out_keep: HbmTensor<i32, Chip, m![PrefillKeep]> = HbmTensor::new();
        if keep_waves > 0 {
            let h_rm = blk_to_rowmajor(device, &h);
            let kept_rm: HbmTensor<bf16, Chip, m![PrefillKeep, TalkHidden]> =
                Op::forward(&Gather, &mut *device, (&h_rm, keep_row_offsets));
            // SAFETY: `PrefillKeep == 2 * AsrWave8` and `TalkHidden == (TalkHidden / 64) * 64`.
            let kept_w: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![AsrWaves8 = 2, AsrWave8, TalkHidden / 64, TalkHidden % 64],
            > = unsafe { kept_rm.view().reshape() };
            let mut blk_w: HbmTensor<
                bf16,
                Chip,
                m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
            > = HbmTensor::new();
            let kept_dm: DmTensor<
                bf16,
                Chip,
                m![AsrWaves8 = 2],
                m![[AsrWave8, TalkHidden / 64] # 256],
                m![TalkHidden % 64],
            > = kept_w.to_dm(&mut device.tdma);
            kept_dm.view().to_hbm_view(
                &mut device.tdma,
                blk_w.view_mut().tile::<m![AsrWaves8], 2, m![
                    TalkHidden / 64,
                    AsrWaves8 = 2 #{!} 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0),
            );
            // SAFETY: `AsrWaves8 * AsrWave8 == Tile64` and `Tiles64<AsrBatch> == 1`.
            let kept_blk: HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> =
                unsafe { blk_w.reshape() };
            let pass0_w = self.model.lm_head.stage_pass(device, 0);
            let tok_64 = if keep_waves <= 1 {
                let h_norm_blk = rms_norm_blk_waves::<1>(device, &kept_blk, &self.model.norm);
                self.model
                    .lm_head
                    .run_waves_staged::<1>(device, pass0_w, &h_norm_blk)
            } else {
                let h_norm_blk = rms_norm_blk_waves::<2>(device, &kept_blk, &self.model.norm);
                self.model
                    .lm_head
                    .run_waves_staged::<2>(device, pass0_w, &h_norm_blk)
            };
            // SAFETY: `AsrBatch == 8 * 8` and `PrefillKeep == 2 * 8`.
            let tok_w: HbmTensorView<'_, i32, Chip, m![AsrWaves8, AsrWave8]> =
                unsafe { tok_64.view().reshape() };
            let out_2d: HbmTensorViewMut<'_, i32, Chip, m![AsrWaves8 = 2, AsrWave8]> =
                unsafe { out_keep.view_mut().reshape() };
            tok_w
                .tile::<m![AsrWaves8], 2, m![AsrWaves8 = 2 # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, out_2d);
        }
        out_keep
    }
}

struct HoistedPrefillMeta {
    slots: [usize; 12],
    chunks: [usize; 12],
    aligned_chunks: [usize; 12],
    aligned_base: usize,
    flags: usize,
    pair_slots: [usize; 4],
}

struct PrefillLaunchCtx<'a, R: PrefillShape> {
    cos_all_dm: &'a PrefillRopeDm<R>,
    sin_all_dm: &'a PrefillRopeDm<R>,
    pos_all_dm: &'a PrefillPosDm<R>,
    mixed_is_a_all_dm: &'a PrefillMaskDm<R>,
    mixed_is_b_all_dm: &'a PrefillMaskDm<R>,
    consts: &'a HoistedAsrAttnConsts<PrefillAttnSlices>,
    sl464_norms: &'a HoistedSl464Norms,
    head_norms: &'a HoistedHeadNorms<PrefillAttnSlices>,
    meta: &'a HoistedPrefillMeta,
    kv_writes: &'a Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
    mixed_slot_a_ts: &'a Slice<HbmTensor<i32, Chip, m![1]>>,
    mixed_slot_b_ts: &'a Slice<HbmTensor<i32, Chip, m![1]>>,
    mixed_chunk_a_ts: &'a Slice<HbmTensor<i32, Chip, m![1]>>,
    mixed_chunk_b_ts: &'a Slice<HbmTensor<i32, Chip, m![1]>>,
    kv_read_offsets: &'a Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
}

#[inline(always)]
fn copy_dm_to_group<G: AxisName, Outer: M>(
    device: &mut Device,
    src: &PrefillDm<m![{ Outer }, Head]>,
    dst: &mut PrefillDm<m![G, { Outer }, Head]>,
    g: usize,
) {
    device
        .main
        .begin(src.view())
        .fetch::<m![{ Outer }, Head / 8], m![Head % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, Head / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit_view(
            dst.view_mut()
                .tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), { Outer }, Head]>(g),
        );
}

#[inline(always)]
fn run_single_q_only<R: PrefillShape, P>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    ctx: &PrefillLaunchCtx<'_, R>,
    b: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (PrefillDm<m![TalkGroups, Head]>, P) {
    let q_split: PrefillDm<m![TalkGroups, TwoHalves, HalfHead]> = base
        .qkv_q
        .tile::<m![{ Tiles64<R> }], 1, m![
            { Tiles64<R> } = 1 # ({ Tiles64<R> }),
            TalkKvHeads / 4,
            QkvHalves,
            TalkKvHeads % 4,
            TalkGroups,
            TwoHalves,
            PrefillQBatch,
            HalfHead
        ]>(b)
        .tile::<m![QkvHalves], 1, m![
            { Tiles64<R> } = 1 # ({ Tiles64<R> }),
            TalkKvHeads / 4,
            QkvHalves = 1 # 2,
            TalkKvHeads % 4,
            TalkGroups,
            TwoHalves,
            PrefillQBatch,
            HalfHead
        ]>(0)
        .to_dm(&mut device.tdma);

    macro_rules! load_rope_b {
        ($src:expr) => {
            load_rope_vrf_8pe_view(
                device,
                $src.view().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    HalfHead
                ]>(b),
            )
        };
    }
    let cos_vrf = load_rope_b!(base.cos_all_dm);
    let sin_vrf = load_rope_b!(base.sin_all_dm);
    // SAFETY: `TwoHalves * HalfHead == Head`.
    let q_in: PrefillDm<m![TalkGroups, Head]> = unsafe { q_split.reshape() };
    let q_dm = head_norm_rope_dm_hoisted::<m![TalkGroups], PrefillAttnSlices>(
        device,
        q_in,
        base.q_w_dm,
        &cos_vrf,
        &sin_vrf,
    );
    drop(cos_vrf);
    drop(sin_vrf);
    let fb = PrefillBlockFallback {
        block_idx: b,
        mixed_is_a_all_dm: ctx.mixed_is_a_all_dm,
        mixed_is_b_all_dm: ctx.mixed_is_b_all_dm,
        mixed_slot_a: ctx.mixed_slot_a_ts[b].extent::<m![65]>(),
        mixed_slot_b: ctx.mixed_slot_b_ts[b].extent::<m![65]>(),
        mixed_chunks_a: ctx.mixed_chunk_a_ts[b].extent::<m![MaxAsrKvChunks]>(),
        mixed_chunks_b: ctx.mixed_chunk_b_ts[b].extent::<m![MaxAsrKvChunks]>(),
        kv_read_offsets: ctx.kv_read_offsets,
        read_base: b * MaxAsrKvChunks::SIZE,
    };
    attend_asr_prefill_block::<R, _>(
        device,
        base,
        &q_dm,
        &fb,
        ctx.meta.slots[b],
        ctx.meta.chunks[b],
        prefetch,
    )
}

#[inline(always)]
fn run_pair_q<R: PrefillShape, P>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    ctx: &PrefillLaunchCtx<'_, R>,
    p_slot: usize,
    b0: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (PrefillDm<m![AttnG2, TalkGroups, Head]>, P) {
    if p_slot < AsrBatch::SIZE {
        run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
            device,
            base,
            b0,
            p_slot,
            ctx.meta.chunks[b0 + 1],
            prefetch,
        )
    } else {
        let (o0, ()) = run_single_q_only(device, base, ctx, b0, |_| ());
        let (o1, next) = run_single_q_only(device, base, ctx, b0 + 1, prefetch);
        let mut out: PrefillDm<m![AttnG2, TalkGroups, Head]> = DmTensor::new();
        copy_dm_to_group::<AttnG2, m![TalkGroups]>(device, &o0, &mut out, 0);
        copy_dm_to_group::<AttnG2, m![TalkGroups]>(device, &o1, &mut out, 1);
        (out, next)
    }
}

#[inline(always)]
fn run_quad_q<R: PrefillShape, P>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    ctx: &PrefillLaunchCtx<'_, R>,
    q_ok: bool,
    pair_slots: (usize, usize),
    b0: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (PrefillDm<m![AttnG4, TalkGroups, Head]>, P) {
    if q_ok {
        run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
            device,
            base,
            b0,
            ctx.meta.slots[b0],
            ctx.meta.chunks[b0 + 3],
            prefetch,
        )
    } else {
        let (p0, ()) = run_pair_q(device, base, ctx, pair_slots.0, b0, |_| ());
        let (p1, next) = run_pair_q(device, base, ctx, pair_slots.1, b0 + 2, prefetch);
        // SAFETY: `AttnG2 * TalkGroups == AttnG2Heads` and `AttnG2 * AttnG2Heads == AttnG4 * TalkGroups`.
        let p0_f: PrefillDm<m![AttnG2Heads, Head]> = unsafe { p0.reshape() };
        let p1_f: PrefillDm<m![AttnG2Heads, Head]> = unsafe { p1.reshape() };
        let mut out_2x2: PrefillDm<m![AttnG2, AttnG2Heads, Head]> = DmTensor::new();
        copy_dm_to_group::<AttnG2, m![AttnG2Heads]>(device, &p0_f, &mut out_2x2, 0);
        copy_dm_to_group::<AttnG2, m![AttnG2Heads]>(device, &p1_f, &mut out_2x2, 1);
        (unsafe { out_2x2.reshape() }, next)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_layer<R: PrefillShape, N>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    l: usize,
    h: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    qkv_w: AsrQkvWeightDm,
    ctx: &PrefillLaunchCtx<'_, R>,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
    let layer = &model.layers[l];
    let in_norm_w = ctx.sl464_norms.in_view(l);
    let (qkv, o_w) = prefill_qkv_staged(device, qkv_w, &h, &in_norm_w, |d| {
        layer.o_proj.stage_weight(d)
    });

    // SAFETY: Cluster-interleaved QKV layout matches `QkvQView` and `QkvKvView`.
    let qkv_q: QkvQView<'_, R> = unsafe { qkv.view().reshape() };
    let qkv_kv: QkvKvView<'_, R> = unsafe { qkv.view().reshape() };
    let q_w_dm = ctx.head_norms.q_view(l);
    let k_w_dm = ctx.head_norms.k_view(l);
    let mut attn_all: PrefillAttnAllHbm<R> = HbmTensor::new();

    // Loop 1: batched K RoPE over all `R::BLOCKS` + aligned/scattered KV store.
    let (k_all_2d, v_all_2d) =
        load_and_rope_prefill_kv::<R>(device, &qkv_kv, &k_w_dm, ctx.cos_all_dm, ctx.sin_all_dm);
    // SAFETY: `PrefillAttnSlices` and `KvSplitSlices` both map `[4, 64]` slices.
    let k_split_all: KvSplitAllView<'_, R> = unsafe { k_all_2d.view().reshape() };
    let v_split_all: KvSplitAllView<'_, R> = unsafe { v_all_2d.view().reshape() };

    if ctx.meta.aligned_base < MaxAsrKvChunks::SIZE {
        R::store_kv_all_aligned(
            device,
            k_split_all,
            v_split_all,
            kv,
            l,
            ctx.meta.slots[0],
            ctx.meta.aligned_base,
        );
    } else {
        let store_single_blk =
            |dev: &mut Device, kv_m: &mut AsrKv, b: usize, s: usize, ac: usize| {
                if const { R::BLOCKS >= 10 } || (s < AsrBatch::SIZE && ac < MaxAsrKvChunks::SIZE) {
                    store_kv_single_aligned::<R>(
                        dev,
                        k_split_all.clone(),
                        v_split_all.clone(),
                        kv_m,
                        l,
                        b,
                        s,
                        ac,
                    );
                } else {
                    macro_rules! scatter_one {
                        ($src:expr, $dst:expr) => {{
                            // SAFETY: Dropping singleton tiled block axis leaves `[Head]`;
                            // `TalkKvHeads * AsrBatch * MaxAsrKvChunks * KvChunk == AsrKvSlots`.
                            let blk: DmTensorView<
                                '_,
                                bf16,
                                Chip,
                                AttnCluster,
                                PrefillAttnSlices,
                                m![Head],
                            > = unsafe {
                                $src.view()
                                    .tile::<m![{ Tiles64<R> }], 1, m![
                                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                        Head
                                    ]>(b)
                                    .reshape()
                            };
                            let flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                                unsafe { $dst.view_mut().reshape() };
                            flat.scatter::<m![AsrKvSlots], m![Head]>()
                                .by_byte_offsets(ctx.kv_writes[b].view())
                                .from_dm_view(&mut dev.tdma, blk);
                        }};
                    }
                    scatter_one!(k_all_2d, kv_m.k[l]);
                    scatter_one!(v_all_2d, kv_m.v[l]);
                }
            };

        if const { R::BLOCKS >= 10 } {
            if ctx.meta.flags.is_multiple_of(2) {
                #[unroll]
                for p in 0..R::BLOCKS / 2 {
                    let b0 = 2 * p;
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
                }
            } else {
                #[unroll]
                for b in 0..R::BLOCKS {
                    store_single_blk(device, kv, b, ctx.meta.slots[b], ctx.meta.aligned_chunks[b]);
                }
            }
        } else if const { R::BLOCKS >= 2 } {
            #[unroll]
            for p in 0..R::BLOCKS / 2 {
                let b0 = 2 * p;
                let s0 = ctx.meta.slots[b0];
                let s1 = ctx.meta.slots[b0 + 1];
                let ac0 = ctx.meta.aligned_chunks[b0];
                let ac1 = ctx.meta.aligned_chunks[b0 + 1];
                if (ctx.meta.flags / (1usize << p)) % 2 == 1 {
                    store_kv_pair_128::<R>(
                        device,
                        k_split_all.clone(),
                        v_split_all.clone(),
                        kv,
                        l,
                        b0,
                        s0,
                        ac0 / 2,
                    );
                } else {
                    store_single_blk(device, kv, b0, s0, ac0);
                    store_single_blk(device, kv, b0 + 1, s1, ac1);
                }
            }
        } else {
            store_single_blk(device, kv, 0, ctx.meta.slots[0], ctx.meta.aligned_chunks[0]);
        }
    }
    drop(k_all_2d);
    drop(v_all_2d);

    // Loop 2: read-only `&kv` grouped attention overlapping `g0_w` prefetch with the final group.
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
    macro_rules! pair_q_store {
        ($pslot:expr, $b0:expr, $pref:expr) => {{
            let (out, res) = run_pair_q(device, &base, ctx, $pslot, $b0, $pref);
            store_pair_to_attn_all::<R>(device, out, &mut attn_all, $b0);
            res
        }};
    }
    macro_rules! quad_q_store {
        ($q_ok:expr, $p0:expr, $p1:expr, $b0:expr, $pref:expr) => {{
            let (out, res) = run_quad_q(device, &base, ctx, $q_ok, ($p0, $p1), $b0, $pref);
            store_quad_to_attn_all::<R>(device, out, &mut attn_all, $b0);
            res
        }};
    }
    let stage_g0 = |d: &mut Device| layer.gate_up[0].stage_weight(d);

    let g0_w = if const { R::BLOCKS == 1 } {
        let (o0, g0_w) = run_single_q_only(device, &base, ctx, 0, stage_g0);
        // SAFETY: Prepending singleton `AttnG1` matches `store_single_to_attn_all`.
        let o0_g1: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![AttnG1, TalkGroups, Head],
        > = unsafe { o0.reshape() };
        store_single_to_attn_all::<R>(device, o0_g1, &mut attn_all, 0);
        g0_w
    } else if const { R::BLOCKS == 2 } {
        pair_q_store!(ctx.meta.pair_slots[0], 0, stage_g0)
    } else if const { R::BLOCKS == 4 } {
        let q0_ok = (ctx.meta.flags / 16) % 2 == 1;
        quad_q_store!(
            q0_ok,
            ctx.meta.pair_slots[0],
            ctx.meta.pair_slots[1],
            0,
            stage_g0
        )
    } else if const { R::BLOCKS == 6 } {
        pair_q_store!(ctx.meta.pair_slots[0], 0, |_| ());
        let q0_ok = (ctx.meta.flags / 16) % 2 == 1;
        quad_q_store!(
            q0_ok,
            ctx.meta.pair_slots[1],
            ctx.meta.pair_slots[2],
            2,
            stage_g0
        )
    } else if const { R::BLOCKS == 8 } {
        let q0_ok = (ctx.meta.flags / 16) % 2 == 1;
        quad_q_store!(
            q0_ok,
            ctx.meta.pair_slots[0],
            ctx.meta.pair_slots[1],
            0,
            |_| ()
        );
        quad_q_store!(
            ctx.meta.flags >= 32,
            ctx.meta.pair_slots[2],
            ctx.meta.pair_slots[3],
            4,
            stage_g0
        )
    } else {
        macro_rules! run_g2_pair {
            ($p:expr, $pref:expr) => {{
                let b0 = 2 * $p;
                let (op, res) = run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                    device,
                    &base,
                    b0,
                    ctx.meta.slots[b0],
                    ctx.meta.chunks[b0 + 1],
                    $pref,
                );
                store_pair_to_attn_all::<R>(device, op, &mut attn_all, b0);
                res
            }};
        }
        macro_rules! run_g1_blk {
            ($b:expr, $pref:expr) => {{
                let (ob, res) = run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                    device,
                    &base,
                    $b,
                    ctx.meta.slots[$b],
                    ctx.meta.chunks[$b],
                    $pref,
                );
                store_single_to_attn_all::<R>(device, ob, &mut attn_all, $b);
                res
            }};
        }
        if (ctx.meta.flags / 2).is_multiple_of(2) {
            run_g2_pair!(0, |_| ());
            run_g2_pair!(1, |_| ());
            run_g2_pair!(2, |_| ());
        } else {
            run_g1_blk!(0, |_| ());
            run_g1_blk!(1, |_| ());
            run_g1_blk!(2, |_| ());
            run_g1_blk!(3, |_| ());
            run_g1_blk!(4, |_| ());
            run_g1_blk!(5, |_| ());
        }
        if ctx.meta.flags < 4 {
            run_g2_pair!(3, |_| ());
            if const { R::BLOCKS == 10 } {
                run_g2_pair!(4, stage_g0)
            } else {
                run_g2_pair!(4, |_| ());
                run_g2_pair!(5, stage_g0)
            }
        } else {
            run_g1_blk!(6, |_| ());
            run_g1_blk!(7, |_| ());
            run_g1_blk!(8, |_| ());
            if const { R::BLOCKS == 10 } {
                run_g1_blk!(9, stage_g0)
            } else {
                run_g1_blk!(9, |_| ());
                run_g1_blk!(10, |_| ());
                run_g1_blk!(11, stage_g0)
            }
        }
    };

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
