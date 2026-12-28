//! Shared prefill & mixed-launch attention helpers: `AttnGroup` (`G in {1, 2, 4}`), hoisted
//! RoPE/position staging, batched K/V RoPE, grouped switch-broadcast attention, and layer tail.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::attn_ops::{attend_chunk_first, attend_chunk_next, finalize_attend_dm_g};
use super::attn_split_g::{
    attend_chunk_first_split_g, attend_chunk_first_split_g_k, attend_chunk_next_split_g_k,
};
use super::embed::gather_prefill_rope;
use super::prefill_proj::{prefill_residual_out4in64_staged, prefill_swiglu_all_thirds_staged};
use super::rope::head_norm_rope_dm_batched;
use super::weights::{AsrLayer, FastAsrDecoder, HoistedAsrAttnConsts, HoistedSl464Norms};
use super::{
    AsrBatch, AsrDenseOut4In64WeightDm, AsrKvChunksTotal, AsrSwiGluWeightDm, AttnCluster, AttnG1,
    AttnG2, AttnG2Heads, AttnG4, AttnG4Heads, Blk32, HalfHead, HeadNormDmView, KvChunk, KvChunk128,
    KvHbm, KvSplitSlices, MaxAsrKvChunks, MaxAsrKvChunks128, PrefillAttnAllHbm, PrefillAttnSlices,
    PrefillMaskDm, PrefillPosDm, PrefillQBatch, PrefillRopeDm, PrefillShape, QTrf, QkvHalves,
    QkvKvView, QkvQView, QkvQuarters, TalkGroups, TalkHidden, TalkInter, TalkKvHeads, TalkQueries,
    Tiles64, TwoChunks, TwoHalves,
};

pub(crate) struct PrefillAttnBase<'a, R: PrefillShape> {
    pub(crate) k_layer: &'a KvHbm,
    pub(crate) v_layer: &'a KvHbm,
    pub(crate) qkv_q: &'a QkvQView<'a, R>,
    pub(crate) q_w_dm: &'a HeadNormDmView<'a, PrefillAttnSlices>,
    pub(crate) cos_all_dm: &'a PrefillRopeDm<R>,
    pub(crate) sin_all_dm: &'a PrefillRopeDm<R>,
    pub(crate) pos_all_dm: &'a PrefillPosDm<R>,
    pub(crate) consts: &'a HoistedAsrAttnConsts<PrefillAttnSlices>,
}

pub(crate) struct PrefillBlockFallback<'a, R: PrefillShape> {
    pub(crate) block_idx: usize,
    pub(crate) mixed_is_a_all_dm: &'a PrefillMaskDm<R>,
    pub(crate) mixed_is_b_all_dm: &'a PrefillMaskDm<R>,
    pub(crate) mixed_slot_a: usize,
    pub(crate) mixed_slot_b: usize,
    pub(crate) mixed_chunks_a: usize,
    pub(crate) mixed_chunks_b: usize,
    pub(crate) kv_read_offsets: &'a Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
    pub(crate) read_base: usize,
}

pub(crate) trait AttnGroup<G: AxisName, GHeads: AxisName>: Sized {
    const COUNT: usize;

    fn load_and_rope_q_group<R: PrefillShape>(
        device: &mut Device,
        qkv_q: &QkvQView<'_, R>,
        q_w_dm: &HeadNormDmView<'_, PrefillAttnSlices>,
        cos_all_dm: &PrefillRopeDm<R>,
        sin_all_dm: &PrefillRopeDm<R>,
        b0: usize,
    ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![G, TalkGroups, Head]>;
}

macro_rules! impl_attn_group {
    ($struct_name:ident, $g:ty, $gheads:ty, $n:literal, $raw_elem:ty, $in_blk:ty) => {
        pub(crate) struct $struct_name;

        impl AttnGroup<$g, $gheads> for $struct_name {
            const COUNT: usize = $n;

            fn load_and_rope_q_group<R: PrefillShape>(
                device: &mut Device,
                qkv_q: &QkvQView<'_, R>,
                q_w_dm: &HeadNormDmView<'_, PrefillAttnSlices>,
                cos_all_dm: &PrefillRopeDm<R>,
                sin_all_dm: &PrefillRopeDm<R>,
                b0: usize,
            ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![$g, TalkGroups, Head]>
            {
                let raw: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, $raw_elem> = qkv_q
                    .tile::<m![{ Tiles64<R> }], $n, m![
                        { Tiles64<R> } = $n # ({ Tiles64<R> }),
                        TalkKvHeads / 4,
                        QkvHalves,
                        TalkKvHeads % 4,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(b0)
                    .tile::<m![QkvHalves], 1, m![
                        { Tiles64<R> } = $n # ({ Tiles64<R> }),
                        TalkKvHeads / 4,
                        QkvHalves = 1 # 2,
                        TalkKvHeads % 4,
                        TalkGroups,
                        TwoHalves,
                        PrefillQBatch,
                        HalfHead
                    ]>(0)
                    .to_dm(&mut device.tdma);
                // SAFETY: `TwoHalves * HalfHead == Head` and block axis matches `$n`.
                let q_in: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![{ $in_blk }, TalkGroups, Head],
                > = unsafe { raw.reshape() };
                let cos_g = cos_all_dm.view().tile::<m![{ Tiles64<R> }], $n, m![
                    { Tiles64<R> } = $n # ({ Tiles64<R> }),
                    HalfHead
                ]>(b0);
                let sin_g = sin_all_dm.view().tile::<m![{ Tiles64<R> }], $n, m![
                    { Tiles64<R> } = $n # ({ Tiles64<R> }),
                    HalfHead
                ]>(b0);
                let out = head_norm_rope_dm_batched::<
                    $in_blk,
                    m![TalkGroups],
                    PrefillAttnSlices,
                    m![{ Tiles64<R> } = $n # ({ Tiles64<R> }), HalfHead],
                >(device, q_in, q_w_dm, cos_g, sin_g);
                // SAFETY: `$in_blk` has size `$n == <$g>::SIZE`.
                unsafe { out.reshape() }
            }
        }
    };
}

impl_attn_group!(
    AttnGroup1,
    AttnG1,
    TalkGroups,
    1,
    m![TalkGroups, TwoHalves, HalfHead],
    m![1]
);
impl_attn_group!(
    AttnGroup2,
    AttnG2,
    AttnG2Heads,
    2,
    m![{ Tiles64<R> } = 2, TalkGroups, TwoHalves, HalfHead],
    m![{ Tiles64<R> } = 2]
);
impl_attn_group!(
    AttnGroup4,
    AttnG4,
    AttnG4Heads,
    4,
    m![{ Tiles64<R> } = 4, TalkGroups, TwoHalves, HalfHead],
    m![{ Tiles64<R> } = 4]
);

/// Gather RoPE `cos`/`sin` and hoist `cos_all_dm`, `sin_all_dm`, `pos_all_dm` once per launch.
#[inline(always)]
pub(crate) fn hoist_prefill_rope_and_pos<R: PrefillShape>(
    device: &mut Device,
    model: &FastAsrDecoder,
    positions: &HbmTensor<i32, Chip, m![R]>,
    rope_offsets: &HbmTensor<i32, Chip, m![R]>,
) -> (PrefillRopeDm<R>, PrefillRopeDm<R>, PrefillPosDm<R>) {
    let (cos_all, sin_all) = gather_prefill_rope(device, model, rope_offsets);
    // SAFETY: `R == Tiles64<R> * PrefillQBatch`.
    let cos_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
        unsafe { cos_all.view().reshape() };
    let sin_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
        unsafe { sin_all.view().reshape() };
    let pos_b: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
        unsafe { positions.view().reshape() };

    let cos_all_dm: PrefillRopeDm<R> = cos_b.to_dm(&mut device.tdma);
    let sin_all_dm: PrefillRopeDm<R> = sin_b.to_dm(&mut device.tdma);
    let mut pos_all_dm: PrefillPosDm<R> = DmTensor::new();
    #[unroll]
    for b in 0..R::BLOCKS {
        let pos_dm_b: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_b
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                PrefillQBatch
            ]>(b)
            .to_dm(&mut device.tdma);
        device
            .main
            .begin(pos_dm_b.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit_view(pos_all_dm.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                1 # 8
            ]>(b));
    }
    (cos_all_dm, sin_all_dm, pos_all_dm)
}

/// Load K and V for all `R::BLOCKS` from `qkv_kv` and apply batched head RMSNorm + RoPE to K.
#[inline(always)]
pub(crate) fn load_and_rope_prefill_kv<R: PrefillShape>(
    device: &mut Device,
    qkv_kv: &QkvKvView<'_, R>,
    k_w_dm: &HeadNormDmView<'_, PrefillAttnSlices>,
    cos_all_dm: &PrefillRopeDm<R>,
    sin_all_dm: &PrefillRopeDm<R>,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, Head]>,
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, Head]>,
) {
    macro_rules! load_quarter {
        ($q:literal) => {
            qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    { Tiles64<R> },
                    TalkKvHeads / 4,
                    QkvQuarters = 1 # 4,
                    TalkKvHeads % 4,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>($q)
                .to_dm::<AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, TwoHalves, HalfHead]>(
                    &mut device.tdma,
                )
        };
    }
    let k_all_split = load_quarter!(2);
    let v_all_split = load_quarter!(3);
    // SAFETY: `TwoHalves * HalfHead == Head` and singleton outer axis `1` preserves layout.
    let k_all_in: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![{ Tiles64<R> }, 1, Head],
    > = unsafe { k_all_split.reshape() };
    let k_all_dm = head_norm_rope_dm_batched::<
        m![{ Tiles64<R> }],
        m![1],
        PrefillAttnSlices,
        m![{ Tiles64<R> }, HalfHead],
    >(
        device,
        k_all_in,
        k_w_dm,
        cos_all_dm.view(),
        sin_all_dm.view(),
    );
    // SAFETY: Dropping singleton axis `1` and flattening `TwoHalves * HalfHead == Head`.
    (unsafe { k_all_dm.reshape() }, unsafe {
        v_all_split.reshape()
    })
}

/// Shared post-attention prefill/mixed layer tail: `o_proj + residual -> SwiGLU -> down_proj + residual`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn run_prefill_post_attn<R: PrefillShape, N>(
    device: &mut Device,
    layer: &AsrLayer,
    sl464_norms: &HoistedSl464Norms,
    l: usize,
    attn_all: PrefillAttnAllHbm<R>,
    h: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    o_w: AsrDenseOut4In64WeightDm<TalkQueries, TalkHidden>,
    g0_w: AsrSwiGluWeightDm,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
    // SAFETY: `TalkKvHeads * TalkGroups * (Head / 32) == TalkQueries / 32`.
    let attn_blk32: HbmTensor<bf16, Chip, Blk32<R, TalkQueries>> = unsafe { attn_all.reshape() };
    let (h_mid, g1_w) =
        prefill_residual_out4in64_staged::<TalkQueries, R, _>(device, o_w, &attn_blk32, h, |d| {
            layer.gate_up[1].stage_weight(d)
        });
    let post_norm_w = sl464_norms.post_view(l);
    let (act, down_w) = prefill_swiglu_all_thirds_staged(
        device,
        &layer.gate_up,
        g0_w,
        g1_w,
        &h_mid,
        &post_norm_w,
        |d| layer.down_proj.stage_weight(d),
    );
    prefill_residual_out4in64_staged::<TalkInter, R, _>(device, down_w, &act, &h_mid, prefetch_next)
}

/// Multi-block (`G in {1, 2, 4}`) homogeneous switch-broadcast prefill attention.
pub(crate) fn attend_asr_prefill_group<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    P,
>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    q_flat: DmTensorView<'_, bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    b0: usize,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    P,
) {
    let q_trf: QTrf<PrefillAttnSlices, GHeads> = device
        .sub
        .begin(q_flat)
        .fetch::<m![GHeads # 8, Head / 16], m![Head % 16]>()
        .collect::<m![GHeads # 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();
    attend_asr_prefill_group_trf::<R, G, GHeads, Gr, _>(
        device,
        base,
        &q_trf,
        b0,
        slot,
        active_chunks,
        prefetch,
    )
}

pub(crate) fn attend_asr_prefill_group_trf<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    P,
>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    q_trf: &QTrf<PrefillAttnSlices, GHeads>,
    b0: usize,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    P,
) {
    let (k_layer, v_layer, pos_all_dm, consts) =
        (base.k_layer, base.v_layer, base.pos_all_dm, base.consts);
    macro_rules! load_slot_64 {
        ($dev:expr, $layer:expr, $c:expr) => {{
            let out: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]> = $layer
                .view()
                .tile::<m![AsrBatch], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 # 64,
                    MaxAsrKvChunks,
                    KvChunk,
                    Head
                ]>(slot)
                .tile::<m![MaxAsrKvChunks], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 # 64,
                    MaxAsrKvChunks = 1 # 16,
                    KvChunk,
                    Head
                ]>($c)
                .to_dm(&mut $dev.tdma);
            out
        }};
    }
    macro_rules! load_slot_128 {
        ($dev:expr, $layer:expr, $c128:expr) => {{
            // SAFETY: `MaxAsrKvChunks == MaxAsrKvChunks128 * TwoChunks`.
            let v128: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    AsrBatch,
                    MaxAsrKvChunks128,
                    TwoChunks,
                    KvChunk,
                    Head
                ],
            > = unsafe { $layer.view().reshape() };
            let out: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![TwoChunks, Head]> = v128
                .tile::<m![AsrBatch], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 # 64,
                    MaxAsrKvChunks128,
                    TwoChunks,
                    KvChunk,
                    Head
                ]>(slot)
                .tile::<m![MaxAsrKvChunks128], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 # 64,
                    MaxAsrKvChunks128 = 1 # 8,
                    TwoChunks,
                    KvChunk,
                    Head
                ]>($c128)
                .to_dm(&mut $dev.tdma);
            out
        }};
    }

    if active_chunks <= 1 {
        let k0 = load_slot_64!(device, k_layer, 0);
        let v0 = load_slot_64!(device, v_layer, 0);
        let next = prefetch(device);
        let (_r_max, r_sum, acc, _diff_dm) = attend_chunk_first_split_g::<R, G, GHeads, Gr>(
            device,
            q_trf,
            k0,
            v0,
            pos_all_dm,
            b0,
            &consts.offsets_dm,
        );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else if active_chunks <= 2 {
        let k0 = load_slot_128!(device, k_layer, 0);
        let v0 = load_slot_128!(device, v_layer, 0);
        let next = prefetch(device);
        let (_r_max, r_sum, acc, _diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else if active_chunks <= 4 {
        let k0 = load_slot_128!(device, k_layer, 0);
        let v0 = load_slot_128!(device, v_layer, 0);
        let k1 = load_slot_128!(device, k_layer, 1);
        let v1 = load_slot_128!(device, v_layer, 1);
        let next = prefetch(device);
        let (r_max, r_sum, acc, diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        let (_diff_dm, _r_max, r_sum, acc) =
            attend_chunk_next_split_g_k::<G, GHeads, TwoChunks, KvChunk128>(
                device, q_trf, k1, v1, diff_dm, r_max, r_sum, acc,
            );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else {
        let k0 = load_slot_128!(device, k_layer, 0);
        let v0 = load_slot_128!(device, v_layer, 0);
        let mut k_cur = load_slot_128!(device, k_layer, 1);
        let mut v_cur = load_slot_128!(device, v_layer, 1);
        let (mut r_max, mut r_sum, mut acc, mut diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        let last_c128 = (active_chunks - 1) / 2;
        for c128 in 1..last_c128 {
            let k_next = load_slot_128!(device, k_layer, c128 + 1);
            let v_next = load_slot_128!(device, v_layer, c128 + 1);
            (diff_dm, r_max, r_sum, acc) =
                attend_chunk_next_split_g_k::<G, GHeads, TwoChunks, KvChunk128>(
                    device, q_trf, k_cur, v_cur, diff_dm, r_max, r_sum, acc,
                );
            k_cur = k_next;
            v_cur = v_next;
        }
        let next = prefetch(device);
        (_, _, r_sum, acc) = attend_chunk_next_split_g_k::<G, GHeads, TwoChunks, KvChunk128>(
            device, q_trf, k_cur, v_cur, diff_dm, r_max, r_sum, acc,
        );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    }
}

#[inline(always)]
pub(crate) fn run_group_q_only<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    P,
>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    b0: usize,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![G, TalkGroups, Head]>,
    P,
) {
    let q_group = Gr::load_and_rope_q_group::<R>(
        device,
        base.qkv_q,
        base.q_w_dm,
        base.cos_all_dm,
        base.sin_all_dm,
        b0,
    );
    // SAFETY: `G * TalkGroups == GHeads`.
    let q_flat: DmTensorView<'_, bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]> =
        unsafe { q_group.view().reshape() };
    let (out_flat, next) = attend_asr_prefill_group::<R, G, GHeads, Gr, _>(
        device,
        base,
        q_flat,
        b0,
        slot,
        active_chunks,
        prefetch,
    );
    // SAFETY: `GHeads == G * TalkGroups`.
    (unsafe { out_flat.reshape() }, next)
}

/// Attend one 64-row prefill block against `AsrKv`:
/// - `slot < AsrBatch::SIZE`: 1-slot homogeneous `KvSplitSlices` broadcast.
/// - `slot >= AsrBatch::SIZE && mixed_slot_b < AsrBatch::SIZE`: 2-clip mixed-block broadcast
///   blended bit-exactly in DM by `mixed_is_a`/`mixed_is_b`.
/// - Otherwise (3+ clips in one 64-row block): double-buffered per-row `gather` fallback.
pub(crate) fn attend_asr_prefill_block<R: PrefillShape, N>(
    device: &mut Device,
    base: &PrefillAttnBase<'_, R>,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
    fb: &PrefillBlockFallback<'_, R>,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
    N,
) {
    if slot < AsrBatch::SIZE {
        attend_asr_prefill_group::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            base,
            q_dm.view(),
            fb.block_idx,
            slot,
            active_chunks,
            prefetch,
        )
    } else if fb.mixed_slot_b < AsrBatch::SIZE {
        let q_trf: QTrf<PrefillAttnSlices, TalkGroups> = device
            .sub
            .begin(q_dm.view())
            .fetch::<m![TalkGroups # 8, Head / 16], m![Head % 16]>()
            .collect::<m![TalkGroups # 8, Head / 16], m![Head % 16 # 16]>()
            .to_trf();
        let (out_a, ()) = attend_asr_prefill_group_trf::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            base,
            &q_trf,
            fb.block_idx,
            fb.mixed_slot_a,
            fb.mixed_chunks_a,
            |_| (),
        );
        let (out_b, next) = attend_asr_prefill_group_trf::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            base,
            &q_trf,
            fb.block_idx,
            fb.mixed_slot_b,
            fb.mixed_chunks_b,
            prefetch,
        );
        drop(q_trf);
        macro_rules! load_mix_mask {
            ($src:expr) => {{
                let v: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
                    .sub
                    .begin($src.view().tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        1 # 8
                    ]>(fb.block_idx))
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                v
            }};
        }
        let is_a_vrf = load_mix_mask!(fb.mixed_is_a_all_dm);
        let is_b_vrf = load_mix_mask!(fb.mixed_is_b_all_dm);
        let a_scaled_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]> =
            device
                .main
                .begin(out_a.view())
                .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![TalkGroups, Head / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &is_a_vrf)
                .vector_widen_concat::<m![TalkGroups, Head / 8], m![Head % 8]>()
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit();
        drop(is_a_vrf);
        let a_scaled_vrf: VrfTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkGroups, Head],
        > = device
            .sub
            .begin(a_scaled_dm.view())
            .fetch::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .to_vrf();
        let blended = device
            .main
            .begin(out_b.view())
            .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TalkGroups, Head / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &is_b_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &a_scaled_vrf)
            .vector_widen_concat::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        (blended, next)
    } else {
        let pos_tile = base.pos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
            { Tiles64<R> } = 1 # ({ Tiles64<R> }),
            1 # 8
        ]>(fb.block_idx);
        // SAFETY: `TalkKvHeads * AsrBatch * MaxAsrKvChunks == AsrKvChunksTotal`.
        let k_chunks: HbmTensorView<'_, bf16, Chip, m![AsrKvChunksTotal, KvChunk, Head]> =
            unsafe { base.k_layer.view().reshape() };
        let v_chunks: HbmTensorView<'_, bf16, Chip, m![AsrKvChunksTotal, KvChunk, Head]> =
            unsafe { base.v_layer.view().reshape() };
        macro_rules! gather_kv {
            ($chunks:expr, $c:expr) => {{
                let out: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk, Head]> =
                    $chunks
                        .clone()
                        .gather::<m![AsrKvChunksTotal], m![KvChunk, Head]>()
                        .by_byte_offsets(&fb.kv_read_offsets[fb.read_base + $c])
                        .to_dm(&mut device.tdma);
                out
            }};
        }
        let k0 = gather_kv!(k_chunks, 0);
        let v0 = gather_kv!(v_chunks, 0);
        if active_chunks <= 1 {
            let next = prefetch(device);
            let (_r_max, r_sum, acc, _diff_dm) =
                attend_chunk_first(device, q_dm, k0, v0, pos_tile, &base.consts.offsets_dm);
            (
                finalize_attend_dm_g::<TalkGroups, _>(device, &r_sum, &acc),
                next,
            )
        } else {
            let mut k_cur = gather_kv!(k_chunks, 1);
            let mut v_cur = gather_kv!(v_chunks, 1);
            let (mut r_max, mut r_sum, mut acc, mut diff_dm) =
                attend_chunk_first(device, q_dm, k0, v0, pos_tile, &base.consts.offsets_dm);
            let last_c = active_chunks - 1;
            for c in 1..last_c {
                let k_next = gather_kv!(k_chunks, c + 1);
                let v_next = gather_kv!(v_chunks, c + 1);
                (diff_dm, r_max, r_sum, acc) =
                    attend_chunk_next(device, q_dm, k_cur, v_cur, diff_dm, r_max, r_sum, acc);
                k_cur = k_next;
                v_cur = v_next;
            }
            let next = prefetch(device);
            (_, _, r_sum, acc) =
                attend_chunk_next(device, q_dm, k_cur, v_cur, diff_dm, r_max, r_sum, acc);
            (
                finalize_attend_dm_g::<TalkGroups, _>(device, &r_sum, &acc),
                next,
            )
        }
    }
}
