//! Prefill aligned KV cache stores and grouped attention output HBM stores.

use furiosa_opt_std::prelude::*;

use crate::models::decoder::attention::Head;
use crate::tensor::parallel::Chip;

use super::{
    AsrBatch, AsrKv, AttnCluster, AttnG1, AttnG2, AttnG4, AttnStoreSlices32, KvChunk,
    KvSplitAllView, MaxAsrKvChunks, MaxAsrKvChunks128, PrefillAttnAllHbm, PrefillAttnSlices,
    PrefillQBatch, PrefillShape, TalkGroups, TalkKvHeads, Tiles64,
};

macro_rules! def_store_attn_all {
    ($name:ident, $g:ty, $n:literal, [$($prefix:tt)*]) => {
        #[inline(always)]
        pub(crate) fn $name<R: PrefillShape>(
            device: &mut Device,
            out_g: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![$g, TalkGroups, Head]>,
            attn_all: &mut PrefillAttnAllHbm<R>,
            b0: usize,
        ) {
            // SAFETY: `Head == 2 * 2 * 32` and `$g` matches `$n` 64-row blocks.
            let out_r: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![$($prefix)* TalkGroups, Head / 64, Head % 64 / 32, Head % 32],
            > = unsafe { out_g.reshape() };
            let mut out_store: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                AttnStoreSlices32,
                m![$($prefix)* Head % 64 / 32, PrefillQBatch % 4, Head % 32],
            > = DmTensor::new();
            out_r.view().to_dm_view(&mut device.tdma, out_store.view_mut());
            out_store.view().to_hbm_view(
                &mut device.tdma,
                attn_all.view_mut().tile::<m![{ Tiles64<R> }], $n, m![
                    { Tiles64<R> } = $n #{!} ({ Tiles64<R> }),
                    TalkKvHeads,
                    TalkGroups,
                    Head / 64,
                    Head % 64 / 32,
                    PrefillQBatch,
                    Head % 32
                ]>(b0),
            );
        }
    };
}

/// Write one 64-token aligned block `b` from `k_split_all`/`v_split_all` to `kv.{k,v}[l]` at
/// `(slot, chunk)`.
#[inline(always)]
pub(crate) fn store_kv_single_aligned<R: PrefillShape>(
    device: &mut Device,
    k_split_all: KvSplitAllView<'_, R>,
    v_split_all: KvSplitAllView<'_, R>,
    kv: &mut AsrKv,
    l: usize,
    b: usize,
    slot: usize,
    chunk: usize,
) {
    macro_rules! write_one {
        ($src:expr, $dst:expr) => {
            $src.tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), Head]>(b)
                .to_hbm_view(
                    &mut device.tdma,
                    $dst.view_mut()
                        .tile::<m![AsrBatch], 1, m![
                            TalkKvHeads,
                            AsrBatch = 1 #{!} 64,
                            MaxAsrKvChunks,
                            KvChunk,
                            Head
                        ]>(slot)
                        .tile::<m![MaxAsrKvChunks], 1, m![
                            TalkKvHeads,
                            AsrBatch = 1 #{!} 64,
                            MaxAsrKvChunks = 1 #{!} 16,
                            KvChunk,
                            Head
                        ]>(chunk),
                );
        };
    }
    write_one!(k_split_all, kv.k[l]);
    write_one!(v_split_all, kv.v[l]);
}

/// Remap an aligned 128-token pair (`b0..b0+2`) in DM and write K and V in 2 contiguous HBM bursts.
#[inline(always)]
pub(crate) fn store_kv_pair_128<R: PrefillShape>(
    device: &mut Device,
    k_split_all: KvSplitAllView<'_, R>,
    v_split_all: KvSplitAllView<'_, R>,
    kv: &mut AsrKv,
    l: usize,
    b0: usize,
    slot: usize,
    c128: usize,
) {
    type SlPair<R> = m![TalkKvHeads % 4, { Tiles64<R> } = 2, KvChunk / 2];
    macro_rules! write_pair {
        ($src:expr, $dst:expr) => {{
            let pair = $src.tile::<m![{ Tiles64<R> }], 2, m![
                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                Head
            ]>(b0);
            let mut contig: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                SlPair<R>,
                m![KvChunk % 2, Head],
            > = DmTensor::new();
            pair.to_dm_view(&mut device.tdma, contig.view_mut());
            // SAFETY: `MaxAsrKvChunks == MaxAsrKvChunks128 * 2`.
            let grp: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    AsrBatch,
                    MaxAsrKvChunks128,
                    { Tiles64<R> } = 2,
                    KvChunk,
                    Head
                ],
            > = unsafe { $dst.view_mut().reshape() };
            contig.view().to_hbm_view(
                &mut device.tdma,
                grp.tile::<m![AsrBatch], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks128,
                    { Tiles64<R> } = 2,
                    KvChunk,
                    Head
                ]>(slot)
                .tile::<m![MaxAsrKvChunks128], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks128 = 1 #{!} 8,
                    { Tiles64<R> } = 2,
                    KvChunk,
                    Head
                ]>(c128),
            );
            drop(contig);
        }};
    }
    write_pair!(k_split_all, kv.k[l]);
    write_pair!(v_split_all, kv.v[l]);
}

#[inline(always)]
pub(crate) fn store_kv_all_aligned_per_block<R: PrefillShape>(
    device: &mut Device,
    k_split_all: KvSplitAllView<'_, R>,
    v_split_all: KvSplitAllView<'_, R>,
    kv: &mut AsrKv,
    l: usize,
    base_slot: usize,
    base_chunk: usize,
) {
    let mut write_blk = |b: usize| {
        store_kv_single_aligned::<R>(
            device,
            k_split_all.clone(),
            v_split_all.clone(),
            kv,
            l,
            b,
            base_slot,
            base_chunk + b,
        );
    };
    R::for_each_prefix_tile(&mut write_blk);
    write_blk(R::LAST_TILE);
}

#[inline(always)]
pub(crate) fn store_kv_all_aligned_by_pairs<R: PrefillShape>(
    device: &mut Device,
    k_split_all: KvSplitAllView<'_, R>,
    v_split_all: KvSplitAllView<'_, R>,
    kv: &mut AsrKv,
    l: usize,
    base_slot: usize,
    base_chunk: usize,
) {
    if base_chunk.is_multiple_of(2) {
        for p in 0..R::BLOCKS / 2 {
            store_kv_pair_128::<R>(
                device,
                k_split_all.clone(),
                v_split_all.clone(),
                kv,
                l,
                2 * p,
                base_slot,
                base_chunk / 2 + p,
            );
        }
    } else {
        store_kv_all_aligned_per_block::<R>(
            device,
            k_split_all,
            v_split_all,
            kv,
            l,
            base_slot,
            base_chunk,
        );
    }
}

def_store_attn_all!(store_single_to_attn_all, AttnG1, 1, []);
def_store_attn_all!(store_pair_to_attn_all, AttnG2, 2, [{ Tiles64<R> } = 2,]);
def_store_attn_all!(store_quad_to_attn_all, AttnG4, 4, [{ Tiles64<R> } = 4,]);
